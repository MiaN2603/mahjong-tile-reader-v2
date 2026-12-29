#!/usr/bin/env python3
"""Trainer & Comprehensive O(1)-RAM Streaming Evaluator for TileReaderNetV2.

Features:
  - True global cross-game hand shuffling across all binary shards (eliminates v1
    single-shard short-term memorization overfitting!).
  - Perspective rotation per epoch (`epoch_seat_offset = epoch - 1`) + 10% self-hand
    modality dropout (single model excels in both egocentric & public-only modes).
  - Native bf16 autocast on RX 7800 XT (no GradScaler needed), zero GPU-CPU sync
    inside the training loop, and mid-epoch checkpoint saving (`--save-every-steps`).
  - Supports `--min-year 2023 --init-ckpt ...` for late-stage modern annealing.
  - Full 9-head streaming evaluation: ROC-AUC, PR-AUC, ECE, LogLoss, Brier,
    best-threshold F1, meld-stratified tenpai metrics, and exact Bayesian table danger.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tilereader.model import (  # noqa: E402
    TileReaderNetV2,
    compute_v2_loss,
    param_breakdown_v2,
)
from tilereader.data import (  # noqa: E402
    DEFAULT_MAX_SEQ_LEN,
    HAN_TIER_NAMES,
    N_HAN_TIERS,
    N_SHAPES,
    N_YAKU,
    SHAPE_NAMES,
    TR2HandDataset,
    YAKU_NAMES,
    collate_tr2_hands,
)


class StreamingBinaryMetrics:
    """Exact LogLoss/Brier/ECE + 2000-bin streaming ROC-AUC, PR-AUC & best-F1."""

    def __init__(self, n_bins: int = 2000, ece_bins: int = 10):
        self.n_bins = int(n_bins)
        self.ece_bins = int(ece_bins)
        self.pos_hist = np.zeros(self.n_bins, dtype=np.int64)
        self.neg_hist = np.zeros(self.n_bins, dtype=np.int64)
        self.ece_n = np.zeros(self.ece_bins, dtype=np.int64)
        self.ece_p_sum = np.zeros(self.ece_bins, dtype=np.float64)
        self.ece_y_sum = np.zeros(self.ece_bins, dtype=np.float64)
        self.n = 0
        self.pos = 0
        self.logloss_sum = 0.0
        self.brier_sum = 0.0

    def update(self, prob: np.ndarray, target: np.ndarray) -> None:
        if prob.size == 0:
            return
        p = np.asarray(prob, dtype=np.float64).reshape(-1)
        y = np.asarray(target, dtype=np.float64).reshape(-1)
        p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)

        self.n += int(p.size)
        y_pos = y > 0.5
        self.pos += int(y_pos.sum())
        self.logloss_sum += float(-(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)).sum())
        self.brier_sum += float(((p - y) ** 2).sum())

        b = np.clip((p * self.n_bins).astype(np.int64), 0, self.n_bins - 1)
        if bool(y_pos.any()):
            self.pos_hist += np.bincount(b[y_pos], minlength=self.n_bins)
        if bool((~y_pos).any()):
            self.neg_hist += np.bincount(b[~y_pos], minlength=self.n_bins)

        eb = np.clip((p * self.ece_bins).astype(np.int64), 0, self.ece_bins - 1)
        self.ece_n += np.bincount(eb, minlength=self.ece_bins)
        self.ece_p_sum += np.bincount(eb, weights=p, minlength=self.ece_bins)
        self.ece_y_sum += np.bincount(eb, weights=y, minlength=self.ece_bins)

    def summarize(self, include_best_f1: bool = False) -> dict:
        if self.n == 0:
            d = {"n": 0, "pos_rate": 0.0, "logloss": 0.0, "brier": 0.0,
                 "ece": 0.0, "roc_auc": 0.0, "pr_auc": 0.0}
            if include_best_f1:
                d["f1_05"] = 0.0
                d["best_f1"] = 0.0
            return d
        neg = self.n - self.pos
        logloss = self.logloss_sum / self.n
        brier = self.brier_sum / self.n
        ece = 0.0
        for k in range(self.ece_bins):
            if self.ece_n[k] > 0:
                ece += abs(self.ece_p_sum[k] - self.ece_y_sum[k]) / self.n

        roc_auc = 0.0
        pr_auc = 0.0
        f1_05 = 0.0
        best_f1 = 0.0
        if self.pos > 0 and neg > 0:
            tp = np.cumsum(self.pos_hist[::-1]).astype(np.float64)
            fp = np.cumsum(self.neg_hist[::-1]).astype(np.float64)
            tpr = np.concatenate(([0.0], tp / float(self.pos)))
            fpr = np.concatenate(([0.0], fp / float(neg)))
            roc_auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))

            prec = tp / np.maximum(tp + fp, 1.0)
            rec = tp / float(self.pos)
            rec_prev = np.concatenate(([0.0], rec[:-1]))
            pr_auc = float(np.sum((rec - rec_prev) * prec))

            if include_best_f1:
                fn = float(self.pos) - tp
                f1s = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
                best_f1 = float(f1s.max())
                mid_idx = self.n_bins // 2 - 1
                f1_05 = float(f1s[mid_idx])

        out = {
            "n": int(self.n),
            "pos_rate": round(self.pos / self.n, 6),
            "logloss": round(logloss, 6),
            "brier": round(brier, 6),
            "ece": round(ece, 6),
            "roc_auc": round(roc_auc, 6),
            "pr_auc": round(pr_auc, 6),
        }
        if include_best_f1:
            out["f1_05"] = round(f1_05, 4)
            out["best_f1"] = round(best_f1, 4)
        return out


def make_cosine_sched(opt, total_steps: int, warmup_frac: float, min_lr_ratio: float, last_epoch: int = -1):
    warm = max(1, min(int(round(total_steps * warmup_frac)), max(1, total_steps - 1)))

    def lr_lambda(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, max(0.0, float(step - warm) / float(max(1, total_steps - warm))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=last_epoch)


def atomic_save(obj: dict, path: str) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class _LengthBucketedResumeBatchSampler:
    """Memory-compact deterministic length-bucketed batch sampler with exact step skip.

    Shuffles globally, sorts within local windows (`bucket_window`, e.g. 4096 hands)
    by hand length to minimize sequence padding, then globally shuffles batch order.
    """

    def __init__(
        self,
        n_items: int,
        batch_size: int,
        seed: int,
        skip_batches: int = 0,
        lengths: np.ndarray | None = None,
        bucket_window: int = 4096,
    ):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_items).astype(np.int32)
        bs = int(batch_size)
        win = int(bucket_window)
        if lengths is not None and win > bs:
            # Align window to multiple of batch_size so every full batch stays inside one bucket
            win = max(bs, (win // bs) * bs)
            for start in range(0, n_items, win):
                end = min(start + win, n_items)
                chunk = perm[start:end]
                order = np.argsort(lengths[chunk], kind="stable")
                perm[start:end] = chunk[order]

        self.perm = perm
        self.batch_size = bs
        self.skip_batches = int(skip_batches)
        self.total_batches = (n_items + bs - 1) // bs
        # Shuffle batch execution order globally so short/long batches mix uniformly
        self.batch_order = rng.permutation(self.total_batches).astype(np.int32)

    def __len__(self) -> int:
        return max(0, self.total_batches - self.skip_batches)

    def __iter__(self):
        bs = self.batch_size
        n = len(self.perm)
        for idx in range(self.skip_batches, self.total_batches):
            b = int(self.batch_order[idx])
            lo = b * bs
            yield self.perm[lo : min(lo + bs, n)].tolist()


def _cm_macro_f1(cm: np.ndarray) -> tuple[float, float, list[float]]:
    n_cls = cm.shape[0]
    acc = float(np.trace(cm) / max(1, int(cm.sum())))
    f1s = []
    for c in range(n_cls):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return acc, float(np.mean(f1s)), f1s


@torch.no_grad()
def evaluate_v2(
    model: TileReaderNetV2,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype,
) -> dict:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()

    tp_all = StreamingBinaryMetrics()
    tp_by_meld = [StreamingBinaryMetrics() for _ in range(4)]
    fur_m = StreamingBinaryMetrics()
    hw_m = StreamingBinaryMetrics()
    rw_m = StreamingBinaryMetrics()
    tbl_m = StreamingBinaryMetrics()
    hold_m = StreamingBinaryMetrics()
    shape_ms = [StreamingBinaryMetrics(n_bins=500) for _ in range(N_SHAPES)]
    yaku_ms = [StreamingBinaryMetrics(n_bins=500) for _ in range(N_YAKU)]

    sh_cm = np.zeros((4, 4), dtype=np.int64)
    han_cm = np.zeros((N_HAN_TIERS, N_HAN_TIERS), dtype=np.int64)

    loss_keys = ("total", "shanten", "tenpai", "furiten", "shape", "hand_waits", "ron_waits", "han", "yaku", "hand_hold")
    loss_sums = {k: 0.0 for k in loss_keys}
    total_steps = 0
    total_hands = 0

    for batch in val_loader:
        if batch["sup_batch_idx"].numel() == 0:
            continue
        seq = batch["seq_tokens"].to(device, non_blocking=True)
        sb = batch["sup_batch_idx"].to(device, non_blocking=True)
        sp = batch["sup_seq_pos"].to(device, non_blocking=True)
        brd = batch["sup_board"].to(device, non_blocking=True)
        glb = batch["sup_global"].to(device, non_blocking=True)
        tgt = {k: v.to(device, non_blocking=True) for k, v in batch["targets"].items()}

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(seq, sb, sp, brd, glb)
            losses = compute_v2_loss(out, tgt)
        probs = model.probs_from_out(out)

        ns = int(sb.shape[0])
        total_steps += ns
        total_hands += int(seq.shape[0])
        for k in loss_keys:
            loss_sums[k] += float(losses[k].item()) * ns

        # Move compact arrays to CPU once
        r_decl = out["opp_riichi"].cpu().numpy()                 # (N, 3) bool
        nr = ~r_decl
        nmeld = np.clip(np.rint(glb[:, 19:22].cpu().numpy() * 4.0).astype(np.int64), 0, 3)

        y_sh = batch["targets"]["shanten"].numpy()               # (N, 3)
        y_tp = batch["targets"]["tenpai"].numpy()                # (N, 3)
        y_fur = batch["targets"]["furiten"].numpy()              # (N, 3)
        y_shp = batch["targets"]["shape"].numpy()                # (N, 3, 7)
        y_hw = batch["targets"]["hand_waits"].numpy()            # (N, 3, 34)
        y_rw = batch["targets"]["ron_waits"].numpy()             # (N, 3, 34)
        y_han = batch["targets"]["han"].numpy()                  # (N, 3)
        y_yk = batch["targets"]["yaku"].numpy()                  # (N, 3, 12)
        y_hold = batch["targets"]["hand_hold"].numpy()           # (N, 3, 34)

        # 1) Shanten (non-riichi)
        p_sh_pred = out["shanten"].float().argmax(dim=-1).cpu().numpy()
        if bool(nr.any()):
            np.add.at(sh_cm, (y_sh[nr], p_sh_pred[nr]), 1)

        # 2) Tenpai (non-riichi, raw sigmoid)
        p_tp_raw = torch.sigmoid(out["tenpai"].float()).cpu().numpy()
        tp_all.update(p_tp_raw[nr], y_tp[nr])
        for m in range(4):
            mm = nr & (nmeld == m)
            if bool(mm.any()):
                tp_by_meld[m].update(p_tp_raw[mm], y_tp[mm])

        # 3) Furiten, Shape, Hand Waits (tenpai opponents)
        tp_b = y_tp > 0.5
        if bool(tp_b.any()):
            p_fur = probs["p_furiten"].cpu().numpy()
            fur_m.update(p_fur[tp_b], y_fur[tp_b])

            p_shp = probs["p_shape"].cpu().numpy()[tp_b]
            yt_shp = y_shp[tp_b]
            for j in range(N_SHAPES):
                shape_ms[j].update(p_shp[:, j], yt_shp[:, j])

            p_hw = probs["p_hand_wait"].cpu().numpy()[tp_b]
            hw_m.update(p_hw, y_hw[tp_b])

        # 4) Ron Waits (tenpai & !furiten & live non-genbutsu non-pub-dead tiles)
        valid_ron = probs["valid_ron"].cpu().numpy()             # (N, 3, 34) bool
        nf_tp = tp_b & (y_fur < 0.5)
        rw_mask = nf_tp[:, :, None] & valid_ron
        if bool(rw_mask.any()):
            p_rw_raw = torch.sigmoid(out["ron_waits"].float()).cpu().numpy()
            rw_m.update(p_rw_raw[rw_mask], y_rw[rw_mask])

        # 5) Exact Bayesian Table Danger vs ground-truth table yaku-ron dealin
        y_tbl = (y_rw.max(axis=1) > 0.5).astype(np.float32)      # (N, 34)
        p_tbl = probs["table_risk"].cpu().numpy()                # (N, 34)
        tbl_m.update(p_tbl, y_tbl)

        # 6) Exact Han & Core Yaku (tenpai & valid yaku ron)
        hv = tp_b & (y_han < N_HAN_TIERS)
        if bool(hv.any()):
            p_han_pred = out["han"].float().argmax(dim=-1).cpu().numpy()
            np.add.at(han_cm, (y_han[hv], p_han_pred[hv]), 1)
            p_yk = probs["p_yaku"].cpu().numpy()[hv]
            yt_yk = y_yk[hv]
            for j in range(N_YAKU):
                yaku_ms[j].update(p_yk[:, j], yt_yk[:, j])

        # 7) Dense Opponent Tile Holding (all steps, live tiles tot_seen < 4)
        live_hold = (~out["tot_dead_4"]).cpu().numpy()           # (N, 1, 34)
        live_hold_3 = np.broadcast_to(live_hold, y_hold.shape)
        p_hold = probs["p_hold"].cpu().numpy()
        hold_m.update(p_hold[live_hold_3], y_hold[live_hold_3])

    sh_acc, sh_mf1, sh_per = _cm_macro_f1(sh_cm)
    han_acc, han_mf1, han_per = _cm_macro_f1(han_cm)

    shape_per = {SHAPE_NAMES[j]: shape_ms[j].summarize(include_best_f1=True) for j in range(N_SHAPES)}
    yaku_per = {YAKU_NAMES[j]: yaku_ms[j].summarize(include_best_f1=True) for j in range(N_YAKU)}

    return {
        "val_hands": total_hands,
        "val_steps": total_steps,
        "val_loss": {k: round(v / max(1, total_steps), 6) for k, v in loss_sums.items()},
        "head1_shanten": {
            "acc": round(sh_acc, 4),
            "macro_f1": round(sh_mf1, 4),
            "per_class_f1": {f"sh{c if c < 3 else '3+'}": round(sh_per[c], 4) for c in range(4)},
        },
        "head2_tenpai": {
            "all_non_riichi": tp_all.summarize(),
            "by_meld": {f"meld{m if m < 3 else '3+'}": tp_by_meld[m].summarize() for m in range(4)},
        },
        "head3_furiten": fur_m.summarize(),
        "head4_shape": {
            "macro_roc_auc": round(float(np.mean([v["roc_auc"] for v in shape_per.values()])), 4),
            "macro_pr_auc": round(float(np.mean([v["pr_auc"] for v in shape_per.values()])), 4),
            "macro_f1_05": round(float(np.mean([v["f1_05"] for v in shape_per.values()])), 4),
            "macro_best_f1": round(float(np.mean([v["best_f1"] for v in shape_per.values()])), 4),
            "per_shape": {k: {"roc_auc": v["roc_auc"], "pr_auc": v["pr_auc"], "f1_05": v["f1_05"], "best_f1": v["best_f1"]} for k, v in shape_per.items()},
        },
        "head5_hand_waits": hw_m.summarize(),
        "head6_ron_waits": rw_m.summarize(),
        "head6_table_danger": tbl_m.summarize(),
        "head7_han": {
            "acc": round(han_acc, 4),
            "macro_f1": round(han_mf1, 4),
            "per_tier_f1": {HAN_TIER_NAMES[c]: round(han_per[c], 4) for c in range(N_HAN_TIERS)},
        },
        "head8_yaku": {
            "macro_roc_auc": round(float(np.mean([v["roc_auc"] for v in yaku_per.values()])), 4),
            "macro_pr_auc": round(float(np.mean([v["pr_auc"] for v in yaku_per.values()])), 4),
            "macro_best_f1": round(float(np.mean([v["best_f1"] for v in yaku_per.values()])), 4),
            "per_yaku": {k: {"roc_auc": v["roc_auc"], "pr_auc": v["pr_auc"], "best_f1": v["best_f1"]} for k, v in yaku_per.items()},
        },
        "head9_hand_hold": hold_m.summarize(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64, help="hands per batch")
    ap.add_argument("--val-batch-size", type=int, default=64, help="hands per batch during validation / eval-only (prevents 16GB OOM with full-hand val_sup_steps=0)")
    ap.add_argument("--max-sup-steps", type=int, default=32, help="sampled supervised steps per hand during train")
    ap.add_argument("--val-sup-steps", type=int, default=0, help="0 = evaluate ALL public action steps in val")
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ap.add_argument("--self-hand-dropout", type=float, default=0.10)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--nhead", type=int, default=6)
    ap.add_argument("--seq-layers", type=int, default=10)
    ap.add_argument("--ffn-dim", type=int, default=1024)
    ap.add_argument("--spatial-c", type=int, default=192)
    ap.add_argument("--spatial-blocks", type=int, default=2)
    ap.add_argument("--query-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--min-year", type=int, default=0, help="filter train hands by year >= min-year (for modern annealing)")
    ap.add_argument("--max-train-hands", type=int, default=0)
    ap.add_argument("--max-val-hands", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early after N optimizer steps (for smoke tests)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every-steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-ckpt", default="", help="warm-start weights only (for annealing)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-public-only", action="store_true")
    ap.add_argument("--compile", action="store_true", help="enable torch.compile(dynamic=True) with auto eager fallback")
    ap.add_argument("--sup-sample-mode", choices=("uniform", "mid_late"), default="uniform",
                    help="supervision step sampling mode during training (use uniform for annealing/eval)")
    ap.add_argument("--bucket-window", type=int, default=4096,
                    help="local length-bucketing window size in hands (0 disables bucketing)")
    ap.add_argument("--gcs-dir", default="", help="gs://... dir; latest.pth is async-synced here")
    ap.add_argument("--gcs-sync-every-steps", type=int, default=2000)
    ap.add_argument("--max-wall-sec", type=int, default=0, help="save+sync+exit cleanly after N seconds (Colab CU guard)")
    ap.add_argument("--heartbeat-sec", type=int, default=120)
    ap.add_argument("--max-val-hands-epoch", type=int, default=25000, help="val subset per epoch (full val at --eval-only)")
    args = ap.parse_args()
    t_start_wall = time.time()
    import threading, subprocess

    def _hb():
        while True:
            time.sleep(max(10, args.heartbeat_sec))
            try:
                with open(os.path.join(args.out_dir, "heartbeat.json"), "w") as fh:
                    json.dump({"t": time.time(), "uptime_sec": round(time.time() - t_start_wall)}, fh)
                print(f"[heartbeat] alive uptime={time.time()-t_start_wall:.0f}s", file=sys.stderr, flush=True)
            except Exception:
                pass

    threading.Thread(target=_hb, daemon=True).start()

    def gcs_sync(path: str):
        if not args.gcs_dir:
            return
        dst = args.gcs_dir.rstrip("/") + "/" + os.path.basename(path)
        subprocess.Popen(["gcloud", "storage", "cp", path, dst],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        if args.amp == "bf16":
            amp_dtype = torch.bfloat16
        elif args.amp == "fp16":
            amp_dtype = torch.float16
    use_scaler = (device.type == "cuda" and args.amp == "fp16")

    model = TileReaderNetV2(
        d_model=args.d_model,
        nhead=args.nhead,
        seq_layers=args.seq_layers,
        ffn_dim=args.ffn_dim,
        spatial_c=args.spatial_c,
        spatial_blocks=args.spatial_blocks,
        query_layers=args.query_layers,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    ).to(device)
    pb = param_breakdown_v2(model)

    val_ds = TR2HandDataset(
        args.val_dir,
        max_seq_len=args.max_seq_len,
        max_sup_steps=args.val_sup_steps,
        self_hand_dropout=(1.0 if args.eval_public_only else 0.0),
        epoch_seat_offset=0,
        max_hands=args.max_val_hands,
        seed=args.seed + 999,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 4),
        collate_fn=collate_tr2_hands,
        pin_memory=False,
    )

    def _unwrap(m):
        return m._orig_mod if hasattr(m, "_orig_mod") else m

    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        _unwrap(model).load_state_dict(ck["model"], strict=True)
        print(f"Loaded init weights from {args.init_ckpt}", file=(sys.stderr if args.eval_only else sys.stdout), flush=True)

    val_ds_ep = TR2HandDataset(
        args.val_dir,
        max_seq_len=args.max_seq_len,
        max_sup_steps=args.val_sup_steps,
        self_hand_dropout=(1.0 if args.eval_public_only else 0.0),
        epoch_seat_offset=0,
        max_hands=(args.max_val_hands or args.max_val_hands_epoch),
        seed=args.seed + 999,
    )
    val_loader_ep = DataLoader(
        val_ds_ep, batch_size=args.val_batch_size, shuffle=False,
        num_workers=min(args.num_workers, 4), collate_fn=collate_tr2_hands,
        pin_memory=False,
    )

    if args.eval_only:
        t0 = time.time()
        val_m = evaluate_v2(model, val_loader, device, amp_dtype)
        val_m["eval_sec"] = round(time.time() - t0, 1)
        print(json.dumps(val_m, indent=2, ensure_ascii=False), flush=True)
        return

    train_probe = TR2HandDataset(
        args.train_dir,
        max_seq_len=args.max_seq_len,
        max_sup_steps=args.max_sup_steps,
        self_hand_dropout=args.self_hand_dropout,
        epoch_seat_offset=0,
        min_year=args.min_year,
        max_hands=args.max_train_hands,
        seed=args.seed,
    )
    n_train_hands = len(train_probe)
    steps_per_epoch = max(1, (n_train_hands + args.batch_size - 1) // args.batch_size)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    # Separate weight decay (no decay on biases / norms / embeddings)
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "emb" in name or "pos" in name or "queries" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    param_groups = [
        {"params": decay_p, "weight_decay": args.weight_decay},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]
    if device.type == "cuda":
        try:
            opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=True)
            print("[opt] AdamW fused=True enabled", flush=True)
        except Exception as exc:
            opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), foreach=True)
            print(f"[opt] AdamW fused unsupported ({exc}); using foreach=True", flush=True)
    else:
        opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    sched = make_cosine_sched(opt, total_steps, args.warmup_frac, args.min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    global_step = 0
    resume_skip = 0
    best_val_loss = float("inf")
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        _unwrap(model).load_state_dict(ck["model"], strict=True)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        ckpt_bs = int(ck.get("train_args", {}).get("batch_size", args.batch_size))
        ckpt_step_in_ep = int(ck.get("step_in_epoch", 0))
        ckpt_hands_in_ep = int(ck.get("hands_in_epoch", ckpt_step_in_ep * ckpt_bs))
        ckpt_hands_total = int(ck.get("hands_total", int(ck.get("global_step", 0)) * ckpt_bs))

        if ckpt_bs == args.batch_size and "sched" in ck:
            sched.load_state_dict(ck["sched"])
            global_step = int(ck.get("global_step", 0))
            resume_skip = ckpt_step_in_ep
            print(
                f"Resumed from {args.resume} -> start_epoch={start_epoch}, step={global_step}, "
                f"skip_batches={resume_skip} (bs={args.batch_size})",
                flush=True,
            )
        else:
            # Cross-batch-size seamless resume: preserve exact hands_seen & cosine LR progress
            resume_skip = min(steps_per_epoch, ckpt_hands_in_ep // args.batch_size)
            global_step = ckpt_hands_total // args.batch_size
            for pg in opt.param_groups:
                pg["lr"] = args.lr
                pg["initial_lr"] = args.lr
            sched = make_cosine_sched(
                opt, total_steps, args.warmup_frac, args.min_lr_ratio, last_epoch=global_step
            )
            print(
                f"Cross-BS Resumed from {args.resume} (old_bs={ckpt_bs} -> new_bs={args.batch_size}): "
                f"hands_in_ep={ckpt_hands_in_ep:,} -> skip_batches={resume_skip:,}/{steps_per_epoch:,}, "
                f"hands_total={ckpt_hands_total:,} -> global_step={global_step:,}/{total_steps:,}, "
                f"resumed_lr={opt.param_groups[0]['lr']:.2e}",
                flush=True,
            )

    compiled_active = False
    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model, dynamic=True)
            compiled_active = True
            print("[compile] torch.compile(dynamic=True) enabled", flush=True)
        except Exception as exc:
            print(f"[compile] WARNING: torch.compile failed ({exc}); falling back to eager", flush=True)
            compiled_active = False

    print(
        f"TileReaderNetV2 | device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) "
        f"| params={pb['total']/1e6:.2f}M (bb={pb['backbone']/1e6:.2f}M sp={pb['spatial']/1e6:.2f}M "
        f"q={pb['queries']/1e6:.2f}M hd={pb['heads']/1e6:.2f}M) "
        f"| train_hands={n_train_hands:,} val_hands={len(val_ds):,} "
        f"| bs={args.batch_size} hands x <= {args.max_sup_steps} steps | amp={args.amp} | total_steps={total_steps:,}",
        flush=True,
    )

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    loss_keys = ("total", "shanten", "tenpai", "furiten", "shape", "hand_waits", "ron_waits", "han", "yaku", "hand_hold")
    t_run = time.time()

    for ep in range(start_epoch, args.epochs + 1):
        train_ds = TR2HandDataset(
            args.train_dir,
            max_seq_len=args.max_seq_len,
            max_sup_steps=args.max_sup_steps,
            self_hand_dropout=args.self_hand_dropout,
            epoch_seat_offset=ep - 1,
            min_year=args.min_year,
            max_hands=args.max_train_hands,
            seed=args.seed,
            sup_sample_mode=args.sup_sample_mode,
        )
        skip = resume_skip if ep == start_epoch else 0
        step_in_epoch = skip
        if skip:
            print(f"  [resume] epoch {ep}: skipping first {skip} batches (exact continuation)", flush=True)
        hand_lengths = train_ds.get_hand_lengths() if args.bucket_window > 0 else None
        sampler = _LengthBucketedResumeBatchSampler(
            len(train_ds),
            args.batch_size,
            args.seed + ep * 10007,
            skip_batches=skip,
            lengths=hand_lengths,
            bucket_window=args.bucket_window,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate_tr2_hands,
            pin_memory=False,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=(2 if args.num_workers > 0 else None),
        )

        model.train()
        ep_sums_gpu = torch.zeros(len(loss_keys), device=device, dtype=torch.float64)
        ep_steps_n = 0
        ep_hands_n = 0
        t_ep = time.time()
        t_win = t_ep
        win_hands = 0
        win_data_s = 0.0
        stopped_early = False
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_iter_start = time.perf_counter()
        for batch in train_loader:
            win_data_s += time.perf_counter() - t_iter_start
            if batch["sup_batch_idx"].numel() == 0:
                t_iter_start = time.perf_counter()
                continue
            seq = batch["seq_tokens"].to(device, non_blocking=True)
            sb = batch["sup_batch_idx"].to(device, non_blocking=True)
            sp = batch["sup_seq_pos"].to(device, non_blocking=True)
            brd = batch["sup_board"].to(device, non_blocking=True)
            glb = batch["sup_global"].to(device, non_blocking=True)
            tgt = {k: v.to(device, non_blocking=True) for k, v in batch["targets"].items()}

            opt.zero_grad(set_to_none=True)
            try:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    out = model(seq, sb, sp, brd, glb)
                    losses = compute_v2_loss(out, tgt)
                    loss = losses["total"]
            except Exception as exc:
                if compiled_active:
                    print(f"[compile] WARNING: runtime compile error ({exc}); falling back to eager!", flush=True)
                    model = _unwrap(model)
                    compiled_active = False
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                        out = model(seq, sb, sp, brd, glb)
                        losses = compute_v2_loss(out, tgt)
                        loss = losses["total"]
                else:
                    raise

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            global_step += 1
            step_in_epoch += 1

            ns = int(sb.shape[0])
            nh = int(seq.shape[0])
            ep_steps_n += ns
            ep_hands_n += nh
            win_hands += nh
            # Zero GPU->CPU sync in inner loop: accumulate on GPU 1D tensor
            loss_vec = torch.stack([losses[k].detach() for k in loss_keys]).to(torch.float64)
            ep_sums_gpu.add_(loss_vec, alpha=float(ns))

            if global_step % args.log_every == 0 or (args.max_steps > 0 and global_step == args.max_steps):
                ep_sums_list = ep_sums_gpu.cpu().tolist()
                ep_sums = {k: ep_sums_list[i] for i, k in enumerate(loss_keys)}
                now = time.time()
                dt = max(now - t_ep, 1e-6)
                dt_win = max(now - t_win, 1e-6)
                cur_lr = opt.param_groups[0]["lr"]
                data_pct = min(100.0, 100.0 * win_data_s / dt_win)
                peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                print(
                    f"  ep {ep} step {global_step}/{total_steps} "
                    f"tot={ep_sums['total']/ep_steps_n:.4f} ("
                    f"sh={ep_sums['shanten']/ep_steps_n:.3f} tp={ep_sums['tenpai']/ep_steps_n:.3f} "
                    f"fur={ep_sums['furiten']/ep_steps_n:.3f} shp={ep_sums['shape']/ep_steps_n:.3f} "
                    f"rw={ep_sums['ron_waits']/ep_steps_n:.3f} han={ep_sums['han']/ep_steps_n:.3f} "
                    f"yk={ep_sums['yaku']/ep_steps_n:.3f} hld={ep_sums['hand_hold']/ep_steps_n:.3f}) "
                    f"lr={cur_lr:.2e} {win_hands/dt_win:.0f} h/s (avg {ep_hands_n/dt:.0f} h/s) "
                    f"data={data_pct:.1f}% mem={peak_gb:.2f}GB",
                    flush=True,
                )
                t_win = now
                win_hands = 0
                win_data_s = 0.0

            wall_hit = args.max_wall_sec > 0 and (time.time() - t_start_wall) >= args.max_wall_sec
            if (args.save_every_steps > 0 and global_step % args.save_every_steps == 0) or wall_hit:
                lp = os.path.join(args.out_dir, "latest.pth")
                atomic_save(
                    {
                        "model": _unwrap(model).state_dict(),
                        "arch_cfg": _unwrap(model).arch_cfg(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "epoch": ep - 1,
                        "step_in_epoch": step_in_epoch,
                        "hands_in_epoch": step_in_epoch * args.batch_size,
                        "hands_total": global_step * args.batch_size,
                        "global_step": global_step,
                        "best_val_loss": best_val_loss,
                        "train_args": vars(args),
                    },
                    lp,
                )
                if wall_hit or (args.gcs_dir and global_step % args.gcs_sync_every_steps == 0):
                    if wall_hit:
                        subprocess.run(["gcloud", "storage", "cp", lp, args.gcs_dir.rstrip("/") + "/latest.pth"]) if args.gcs_dir else None
                    else:
                        gcs_sync(lp)
            if wall_hit:
                print(f"[wall-limit] saved latest.pth at step {global_step} (epoch {ep}, step_in_epoch {step_in_epoch}); exiting for CU guard", flush=True)
                sys.exit(0)

            if args.max_steps > 0 and global_step >= args.max_steps:
                stopped_early = True
                break
            t_iter_start = time.perf_counter()

        ep_sums_list = ep_sums_gpu.cpu().tolist()
        ep_sums = {k: ep_sums_list[i] for i, k in enumerate(loss_keys)}
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_m = evaluate_v2(_unwrap(model), val_loader_ep, device, amp_dtype)
        ep_sec = time.time() - t_ep
        train_avg = {k: round(v / max(1, ep_steps_n), 6) for k, v in ep_sums.items()}
        rec = {
            "epoch": ep,
            "global_step": global_step,
            "train_hands": ep_hands_n,
            "train_steps": ep_steps_n,
            "train_loss": train_avg,
            "epoch_sec": round(ep_sec, 1),
            "hands_per_sec": round(ep_hands_n / max(ep_sec, 1e-6), 1),
            **val_m,
        }
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        tp_s = val_m["head2_tenpai"]["all_non_riichi"]
        rw_s = val_m["head6_ron_waits"]
        tb_s = val_m["head6_table_danger"]
        hld_s = val_m["head9_hand_hold"]
        print(
            f"[Epoch {ep}/{args.epochs}] val_tot={val_m['val_loss']['total']:.4f} | "
            f"sh_acc={val_m['head1_shanten']['acc']:.4f} | "
            f"tp_AUC={tp_s['roc_auc']:.4f} ECE={tp_s['ece']:.4f} | "
            f"fur_AUC={val_m['head3_furiten']['roc_auc']:.4f} | "
            f"shp_mPR={val_m['head4_shape']['macro_pr_auc']:.4f} bF1={val_m['head4_shape']['macro_best_f1']:.4f} | "
            f"rw_AUC={rw_s['roc_auc']:.4f} tbl_AUC={tb_s['roc_auc']:.4f} | "
            f"han_acc={val_m['head7_han']['acc']:.4f} yk_mPR={val_m['head8_yaku']['macro_pr_auc']:.4f} | "
            f"hold_AUC={hld_s['roc_auc']:.4f} ({ep_sec:.1f}s)",
            flush=True,
        )

        cur_vl = val_m["val_loss"]["total"]
        is_best = cur_vl < best_val_loss
        if is_best:
            best_val_loss = cur_vl
        payload = {
            "model": _unwrap(model).state_dict(),
            "arch_cfg": _unwrap(model).arch_cfg(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "epoch": ep,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "val_metrics": val_m,
            "train_args": vars(args),
        }
        atomic_save(payload, os.path.join(args.out_dir, f"epoch_{ep}.pth"))
        if is_best:
            atomic_save(payload, os.path.join(args.out_dir, "best.pth"))
        payload["step_in_epoch"] = 0
        payload["hands_in_epoch"] = 0
        payload["hands_total"] = global_step * args.batch_size
        atomic_save(payload, os.path.join(args.out_dir, "latest.pth"))
        for _f in ("latest.pth", f"epoch_{ep}.pth", "best.pth"):
            if os.path.isfile(os.path.join(args.out_dir, _f)) and args.gcs_dir:
                subprocess.run(["gcloud", "storage", "cp", os.path.join(args.out_dir, _f), args.gcs_dir.rstrip("/") + "/" + _f])

        if stopped_early:
            break

    print(f"DONE in {time.time() - t_run:.1f}s | best val_tot={best_val_loss:.4f} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
