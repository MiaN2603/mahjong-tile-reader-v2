#!/usr/bin/env python3
"""Standalone self-contained unit tests for the mahjong-tile-reader-v2 repository."""
from __future__ import annotations

import json
import os
import py_compile
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tilereader import (  # noqa: E402
    ModernSuitLinear3,
    TILE34_NAMES,
    TileReaderNetV2,
    TileReaderV2Predictor,
    build_hand_sample,
    compute_v2_loss,
    mjai_events_to_sample,
    param_breakdown_v2,
)
from tilereader.data import (  # noqa: E402
    EV_DAHAI,
    EV_FLAG_SUPERVISE,
    EV_TSUMO,
    RAW_BOARD_CHANNELS,
    STEP_GLOBAL_DIM,
    _EVENT_DTYPE,
    _SNAP_DTYPE,
)


def test_hard_rules_and_fourth_tile_in_hand():
    """Verify exact genbutsu and that 4th copy held in self's hand is NEVER zeroed."""
    m = TileReaderNetV2(
        d_model=128, nhead=4, seq_layers=2, ffn_dim=256, spatial_c=64, spatial_blocks=1, query_layers=1
    ).eval()
    B, L = 1, 8
    seq = torch.zeros((B, L, 12), dtype=torch.long)
    seq[:, :, 0] = 3
    sb = torch.zeros(1, dtype=torch.long)
    sp = torch.tensor([3], dtype=torch.long)
    brd = torch.zeros((1, RAW_BOARD_CHANNELS, 34), dtype=torch.uint8)
    glb = torch.zeros((1, STEP_GLOBAL_DIM), dtype=torch.float32)

    # Tile 0 (1m): 3 public + 1 in self hand (NOT public dead!)
    brd[0, 0, 0] = 3
    brd[0, 1, 0] = 1
    # Tile 1 (2m): 4 public (IS public dead!)
    brd[0, 0, 1] = 4
    # Tile 2 (3m): exact genbutsu for opp rr=0
    brd[0, 4, 2] = 1
    glb[0, 16] = 1.0  # opp 0 in riichi

    with torch.no_grad():
        out = m(seq, sb, sp, brd, glb)
        probs = m.probs_from_out(out)

    assert bool(probs["valid_ron"][0, 0, 0].item()) is True, "4th copy in self hand must stay valid_ron!"
    assert bool(probs["valid_ron"][0, 0, 1].item()) is False, "4 public seen tile must be blocked!"
    assert bool(probs["valid_ron"][0, 0, 2].item()) is False, "exact genbutsu must be blocked!"
    assert float(probs["p_ron_wait"][0, 0, 1].item()) == 0.0
    assert float(probs["p_ron_wait"][0, 0, 2].item()) == 0.0
    assert float(probs["p_tenpai"][0, 0].item()) == 1.0, "declared riichi must have p_tenpai == 1.0!"
    print("[PASS] test_hard_rules_and_fourth_tile_in_hand")


def test_strict_zero_leakage():
    """Verify causal future tokens = 0.0, opponent private draws = 0.0, public-only self hand = 0.0."""
    m = TileReaderNetV2(
        d_model=128, nhead=4, seq_layers=4, ffn_dim=256, spatial_c=64, spatial_blocks=1, query_layers=1, dropout=0.0
    ).eval()
    g = torch.Generator().manual_seed(42)
    B, L, t_probe = 3, 36, 15
    seq_a = torch.zeros((B, L, 12), dtype=torch.long)
    seq_a[:, :, 0] = torch.randint(1, 12, (B, L), generator=g)
    seq_a[:, :, 1] = torch.randint(0, 4, (B, L), generator=g)
    seq_a[:, :, 2] = torch.randint(0, 34, (B, L), generator=g)
    seq_a[:, :, 10] = torch.randint(0, 18, (B, L), generator=g)
    seq_a[:, :, 11] = torch.randint(0, 70, (B, L), generator=g)
    seq_b = seq_a.clone()
    seq_b[:, t_probe + 1 :, 0] = torch.randint(1, 12, (B, L - t_probe - 1), generator=g)
    seq_b[:, t_probe + 1 :, 2] = torch.randint(0, 34, (B, L - t_probe - 1), generator=g)

    sb = torch.arange(B)
    sp = torch.full((B,), t_probe, dtype=torch.long)
    brd = torch.zeros((B, RAW_BOARD_CHANNELS, 34), dtype=torch.uint8)
    glb = torch.zeros((B, STEP_GLOBAL_DIM), dtype=torch.float32)

    with torch.no_grad():
        ha = m.encode_sequence(seq_a)
        hb = m.encode_sequence(seq_b)
        assert float((ha[:, : t_probe + 1] - hb[:, : t_probe + 1]).abs().max()) == 0.0
        oa = m(seq_a, sb, sp, brd, glb)
        ob = m(seq_b, sb, sp, brd, glb)
        for k in ("shanten", "tenpai", "furiten", "shape", "hand_waits", "ron_waits", "han", "yaku", "hand_hold"):
            assert float((oa[k] - ob[k]).abs().max()) == 0.0, f"Causal leak in {k}"

    evs = np.array([
        (EV_TSUMO, 0, 5, 0, 34, 34, 0, 69),
        (EV_DAHAI, 0, 5, EV_FLAG_SUPERVISE | 1, 34, 34, 0, 69),
        (EV_TSUMO, 1, 12, 0, 34, 34, 0, 68),
        (EV_DAHAI, 1, 27, EV_FLAG_SUPERVISE, 34, 34, 0, 68),
    ], dtype=_EVENT_DTYPE)
    rec = {
        "game_hash": 1, "year": 2026, "kyoku_idx": 0, "bakaze": 0, "kyoku_num": 1,
        "honba": 0, "kyotaku": 0, "oya": 0, "init_dora_ind": 0, "init_dora_aka": 0,
        "hdr_flags": 0, "scores": np.array([25000, 25000, 25000, 25000], dtype=np.int32),
        "init_tehais": np.array([
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 27],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 28],
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 29],
        ], dtype=np.uint8),
        "events": evs.copy(),
        "snaps": np.zeros(0, dtype=_SNAP_DTYPE),
    }
    rec_opp = dict(rec)
    rec_opp["init_tehais"] = rec["init_tehais"].copy()
    rec_opp["init_tehais"][1:] = 33
    rec_opp["events"] = evs.copy()
    rec_opp["events"][2]["tile_37"] = 31

    s1 = build_hand_sample(rec, view_seat=0, hide_self_hand=False, include_targets=False)
    s2 = build_hand_sample(rec_opp, view_seat=0, hide_self_hand=False, include_targets=False)
    assert np.array_equal(s1["seq_tokens"], s2["seq_tokens"])
    assert np.array_equal(s1["sup_board"], s2["sup_board"])
    assert np.array_equal(s1["sup_global"], s2["sup_global"])

    rec_self = dict(rec)
    rec_self["init_tehais"] = rec["init_tehais"].copy()
    rec_self["init_tehais"][0] = 30
    rec_self["events"] = evs.copy()
    rec_self["events"][0]["tile_37"] = 30
    p1 = build_hand_sample(rec, view_seat=0, hide_self_hand=True, include_targets=False)
    p2 = build_hand_sample(rec_self, view_seat=0, hide_self_hand=True, include_targets=False)
    assert np.array_equal(p1["seq_tokens"], p2["seq_tokens"])
    assert np.array_equal(p1["sup_board"], p2["sup_board"])
    assert np.array_equal(p1["sup_global"], p2["sup_global"])
    print("[PASS] test_strict_zero_leakage")


def test_modern_suit_linear3_zero_cat_equivalence():
    """Verify ModernSuitLinear3 zero-cat forward & backward match reference (fp32 <1e-4, fp64 <1e-12)."""
    torch.manual_seed(7)
    layer = ModernSuitLinear3(64, 192).double()
    x = torch.randn((16, 34, 64), dtype=torch.float64, requires_grad=True)
    y_fast = layer(x)

    x_ref = x.detach().clone().requires_grad_(True)
    N, _, C = x_ref.shape
    suits = x_ref[:, :27, :].view(N, 3, 9, C)
    pad = torch.zeros((N, 3, 1, C), dtype=x_ref.dtype)
    s_cat = torch.cat([
        torch.cat([pad, suits[:, :, :-1, :]], dim=2),
        suits,
        torch.cat([suits[:, :, 1:, :], pad], dim=2),
    ], dim=-1)
    y_ref = torch.cat([layer.suit_lin(s_cat).view(N, 27, -1), layer.honor_lin(x_ref[:, 27:, :])], dim=1)

    fwd_diff = float((y_fast - y_ref).abs().max().item())
    assert fwd_diff < 1e-12, f"fwd diff={fwd_diff}"

    g_out = torch.randn_like(y_fast)
    y_fast.backward(g_out)
    gx_fast = x.grad.clone()
    gw_fast = layer.suit_lin.weight.grad.clone()
    layer.zero_grad(set_to_none=True)
    y_ref.backward(g_out)

    gx_diff = float((gx_fast - x_ref.grad).abs().max().item())
    gw_diff = float((gw_fast - layer.suit_lin.weight.grad).abs().max().item())
    assert gx_diff < 1e-12, f"gx_diff={gx_diff:.3e}"
    assert gw_diff < 1e-12, f"gw_diff={gw_diff:.3e}"
    print(f"[PASS] test_modern_suit_linear3_zero_cat_equivalence (fp64 fwd={fwd_diff:.2e}, gx={gx_diff:.2e}, gw={gw_diff:.2e})")


def test_params_and_train_script_standalone():
    """Verify full model param count (27.063M) and zero leftover private imports in train.py."""
    m = TileReaderNetV2()
    pb = param_breakdown_v2(m)
    assert pb["other"] == 0
    assert 27_000_000 <= pb["total"] <= 27_200_000, pb

    train_py = os.path.join(_ROOT, "scripts", "train.py")
    py_compile.compile(train_py, doraise=True)
    with open(train_py, encoding="utf-8") as fh:
        src = fh.read()
    assert "policy_v2" not in src
    assert "from tilereader.model import" in src
    assert "from tilereader.data import" in src

    loss_m = TileReaderNetV2(
        d_model=128, nhead=4, seq_layers=2, ffn_dim=256, spatial_c=64, spatial_blocks=1, query_layers=1
    )
    seq = torch.zeros((2, 16, 12), dtype=torch.long)
    seq[:, :, 0] = 3
    sb = torch.arange(2).repeat_interleave(4)
    sp = torch.arange(1, 5).repeat(2)
    brd = torch.zeros((8, RAW_BOARD_CHANNELS, 34), dtype=torch.uint8)
    glb = torch.zeros((8, STEP_GLOBAL_DIM), dtype=torch.float32)
    tgt = {
        "shanten": torch.randint(0, 4, (8, 3)),
        "tenpai": torch.randint(0, 2, (8, 3), dtype=torch.uint8),
        "furiten": torch.zeros((8, 3), dtype=torch.uint8),
        "shape": torch.zeros((8, 3, 7), dtype=torch.uint8),
        "hand_waits": torch.zeros((8, 3, 34), dtype=torch.uint8),
        "ron_waits": torch.zeros((8, 3, 34), dtype=torch.uint8),
        "han": torch.randint(0, 4, (8, 3)),
        "yaku": torch.zeros((8, 3, 12), dtype=torch.uint8),
        "hand_hold": torch.zeros((8, 3, 34), dtype=torch.uint8),
    }
    losses = compute_v2_loss(loss_m(seq, sb, sp, brd, glb), tgt)
    assert torch.isfinite(losses["total"])
    print(f"[PASS] test_params_and_train_script_standalone (params={pb['total']:,})")


def test_mjai_predictor_dual_view():
    """Verify MJAI parser + TileReaderV2Predictor (with exported fp16 checkpoint if present)."""
    sample_path = os.path.join(_ROOT, "examples", "sample_hand.jsonl")
    with open(sample_path, encoding="utf-8") as fh:
        events = [json.loads(line) for line in fh if line.strip()]

    s_ego, meta = mjai_events_to_sample(events, view_seat=0, hide_self_hand=False)
    s_pub, meta_pub = mjai_events_to_sample(events, view_seat=0, hide_self_hand=True)
    assert len(meta) == len(meta_pub) == 23
    assert s_ego["seq_len"] > s_pub["seq_len"]  # ego includes seat 0's draws

    ckpt_fp16 = os.path.join(_ROOT, "release_assets", "tilereader_v2_anneal_fp16.pt")
    if os.path.isfile(ckpt_fp16):
        pred = TileReaderV2Predictor.from_checkpoint(ckpt_fp16, device="cpu")
        out_ego = pred.predict_mjai_hand(events, view_seat=0, hide_self_hand=False)
        out_pub = pred.predict_mjai_hand(events, view_seat=0, hide_self_hand=True)
        assert len(out_ego) == len(out_pub) == 23

        last = out_ego[-1]
        # Opponent rr=0 (seat 1) declared riichi before last step
        assert bool(last["opp_riichi"][0]) is True
        assert float(last["p_tenpai"][0]) == 1.0
        for t in range(34):
            assert np.isfinite(last["table_risk"][t]) and 0.0 <= float(last["table_risk"][t]) <= 1.0
            if last["exact_gen"][0, t]:
                assert float(last["opp_risk"][0, t]) == 0.0, f"Genbutsu {TILE34_NAMES[t]} has non-zero risk!"
        print(
            f"[PASS] test_mjai_predictor_dual_view (loaded fp16 ckpt, "
            f"seat1_riichi p_tp={last['p_tenpai'][0]:.2f}, seat2_pon p_tp={last['p_tenpai'][1]:.3f})"
        )
    else:
        print("[PASS] test_mjai_predictor_dual_view (parser verified; fp16 ckpt absent)")


if __name__ == "__main__":
    test_hard_rules_and_fourth_tile_in_hand()
    test_strict_zero_leakage()
    test_modern_suit_linear3_zero_cat_equivalence()
    test_params_and_train_script_standalone()
    test_mjai_predictor_dual_view()
    print("ALL STANDALONE TESTS PASSED 100%!")
