#!/usr/bin/env python3
"""Export stripped inference weights (fp32 & fp16) + SHA256SUMS + numerical parity verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tilereader.data import RAW_BOARD_CHANNELS, STEP_GLOBAL_DIM  # noqa: E402
from tilereader.model import TileReaderNetV2  # noqa: E402


def _extract_bench_summary(benchmarks_dir: str) -> dict:
    summary = {}
    for key, fname in (("ego", "eval_final_ego.json"), ("public", "eval_final_public.json")):
        p = os.path.join(benchmarks_dir, fname)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        summary[key] = {
            "val_hands": d["val_hands"],
            "val_steps": d["val_steps"],
            "val_loss_total": d["val_loss"]["total"],
            "table_danger_roc_auc": d["head6_table_danger"]["roc_auc"],
            "table_danger_pr_auc": d["head6_table_danger"]["pr_auc"],
            "table_danger_ece": d["head6_table_danger"]["ece"],
            "tenpai_roc_auc": d["head2_tenpai"]["all_non_riichi"]["roc_auc"],
            "tenpai_ece": d["head2_tenpai"]["all_non_riichi"]["ece"],
            "ron_waits_roc_auc": d["head6_ron_waits"]["roc_auc"],
            "hand_waits_roc_auc": d["head5_hand_waits"]["roc_auc"],
            "shanten_acc": d["head1_shanten"]["acc"],
            "han_acc": d["head7_han"]["acc"],
            "yaku_macro_roc_auc": d["head8_yaku"]["macro_roc_auc"],
            "hand_hold_roc_auc": d["head9_hand_hold"]["roc_auc"],
        }
    return summary


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_clean_ckpt(
    src_ckpt: dict,
    out_path: str,
    precision: str,
    source_stage: str,
    bench_summary: dict,
) -> None:
    raw_state = src_ckpt["model"]
    dtype = torch.float16 if precision == "fp16" else torch.float32
    clean_state = {
        k: (v.detach().cpu().to(dtype) if torch.is_floating_point(v) else v.detach().cpu())
        for k, v in raw_state.items()
    }
    payload = {
        "model": clean_state,
        "arch_cfg": src_ckpt["arch_cfg"],
        "format_version": "tr2_infer_v1",
        "precision": precision,
        "source_stage": source_stage,
        "benchmarks_summary": bench_summary,
    }
    tmp = f"{out_path}.{os.getpid()}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)


@torch.no_grad()
def _verify_parity(ref_ckpt_path: str, exported_path: str, is_fp16: bool) -> float:
    ck_ref = torch.load(ref_ckpt_path, map_location="cpu", weights_only=False)
    ck_exp = torch.load(exported_path, map_location="cpu", weights_only=False)
    cfg = ck_ref["arch_cfg"]
    mk = {
        k: cfg[k]
        for k in ("d_model", "nhead", "seq_layers", "ffn_dim", "spatial_c", "spatial_blocks", "query_layers", "max_seq_len")
        if k in cfg
    }

    m_ref = TileReaderNetV2(**mk).eval()
    m_ref.load_state_dict({k: v.float() if torch.is_floating_point(v) else v for k, v in ck_ref["model"].items()}, strict=True)

    m_exp = TileReaderNetV2(**mk).eval()
    m_exp.load_state_dict({k: v.float() if torch.is_floating_point(v) else v for k, v in ck_exp["model"].items()}, strict=True)

    g = torch.Generator().manual_seed(202612)
    B, L, K = 4, 32, 8
    seq = torch.zeros((B, L, 12), dtype=torch.long)
    seq[:, :, 0] = torch.randint(1, 12, (B, L), generator=g)
    seq[:, :, 1] = torch.randint(0, 4, (B, L), generator=g)
    seq[:, :, 2] = torch.randint(0, 34, (B, L), generator=g)
    seq[:, :, 10] = torch.randint(0, 18, (B, L), generator=g)
    seq[:, :, 11] = torch.randint(1, 70, (B, L), generator=g)
    sb = torch.arange(B).repeat_interleave(K)
    sp = torch.arange(2, 2 + K).repeat(B)
    brd = torch.zeros((B * K, RAW_BOARD_CHANNELS, 34), dtype=torch.uint8)
    brd[:, 0, :10] = 1
    glb = torch.zeros((B * K, STEP_GLOBAL_DIM), dtype=torch.float32)
    glb[:, 2] = 1.0
    glb[:, 5] = 1.0

    p_ref = m_ref.probs_from_out(m_ref(seq, sb, sp, brd, glb))
    p_exp = m_exp.probs_from_out(m_exp(seq, sb, sp, brd, glb))
    max_diff = 0.0
    for k in ("table_risk", "p_tenpai", "p_shanten", "p_furiten", "p_shape", "p_hand_wait", "p_ron_wait", "p_han", "p_yaku", "p_hold"):
        d = float((p_ref[k] - p_exp[k]).abs().max().item())
        if d > max_diff:
            max_diff = d

    tol = 5e-3 if is_fp16 else 0.0
    assert max_diff <= tol, f"Parity check failed for {exported_path}: max_abs_diff={max_diff:.6e} > {tol}"
    return max_diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anneal-ckpt", default="/root/tile_reader_v2/ckpts_anneal/best.pth")
    ap.add_argument("--stage1-ckpt", default="/root/tile_reader_v2/ckpts/best.pth")
    ap.add_argument("--benchmarks-dir", default=os.path.join(_ROOT, "benchmarks"))
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "release_assets"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    bench_summary = _extract_bench_summary(args.benchmarks_dir)

    ck_anneal = torch.load(args.anneal_ckpt, map_location="cpu", weights_only=False)
    ck_stage1 = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)

    targets = [
        ("tilereader_v2_anneal_fp32.pt", ck_anneal, args.anneal_ckpt, "fp32", "stage2_anneal_2023_2026"),
        ("tilereader_v2_anneal_fp16.pt", ck_anneal, args.anneal_ckpt, "fp16", "stage2_anneal_2023_2026"),
        ("tilereader_v2_stage1_fp16.pt", ck_stage1, args.stage1_ckpt, "fp16", "stage1_full_2018_2026"),
    ]

    checksum_lines = []
    for fname, ck, src_path, prec, stage_name in targets:
        out_p = os.path.join(args.out_dir, fname)
        _save_clean_ckpt(ck, out_p, prec, stage_name, bench_summary)
        max_diff = _verify_parity(src_path, out_p, is_fp16=(prec == "fp16"))
        digest = _sha256_file(out_p)
        size_mb = os.path.getsize(out_p) / (1024.0 * 1024.0)
        checksum_lines.append(f"{digest}  {fname}")
        print(
            f"[EXPORT OK] {fname} | size={size_mb:.2f} MB | parity_max_diff={max_diff:.6e} | sha256={digest}",
            flush=True,
        )

    sums_path = os.path.join(args.out_dir, "SHA256SUMS.txt")
    with open(sums_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(checksum_lines) + "\n")
    print(f"[DONE] Wrote {sums_path}", flush=True)


if __name__ == "__main__":
    main()
