#!/usr/bin/env python3
"""Example CLI: Run full 9-head opponent reading on an MJAI JSONL hand."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tilereader import (  # noqa: E402
    HAN_TIER_NAMES,
    SHAPE_NAMES,
    TILE34_NAMES,
    TileReaderV2Predictor,
    YAKU_NAMES,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TileReaderNetV2 inference on an MJAI JSONL hand.")
    ap.add_argument("--ckpt", required=True, help="Path to tilereader_v2_anneal_fp16.pt / fp32.pt / best.pth")
    ap.add_argument("--mjai", default=os.path.join(_ROOT, "examples", "sample_hand.jsonl"))
    ap.add_argument("--view-seat", type=int, default=0, help="Observer seat (0..3)")
    ap.add_argument("--public-only", action="store_true", help="Hide observer private hand (spectator mode)")
    ap.add_argument("--step", type=int, default=-1, help="Step index to display (-1 = last step)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = ap.parse_args()

    events = []
    with open(args.mjai, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    predictor = TileReaderV2Predictor.from_checkpoint(args.ckpt, device=args.device)
    preds = predictor.predict_mjai_hand(
        events,
        view_seat=args.view_seat,
        hide_self_hand=args.public_only,
    )
    if not preds:
        print("No supervised public steps found in MJAI stream.")
        return

    s = preds[args.step]
    mode = "Public-Only Spectator" if args.public_only else f"Egocentric Seat {args.view_seat}"
    print(
        f"=== TileReaderNetV2 Inference ({mode}) | step={s['step_idx']}/{len(preds)-1} "
        f"| turn={s['turn']} tiles_left={s['tiles_left']} | last={s['ev_type']}(seat {s['actor']}, {s['pai']}) ==="
    )

    opp_labels = ("Shimocha (+1)", "Toimen   (+2)", "Kamicha  (+3)")
    for rr, name in enumerate(opp_labels):
        abs_seat = (args.view_seat + rr + 1) % 4
        r_tag = " [RIICHI]" if s["opp_riichi"][rr] else ""
        sh_idx = int(np.argmax(s["p_shanten"][rr]))
        han_idx = int(np.argmax(s["p_han"][rr]))
        shp_top = sorted(
            [(SHAPE_NAMES[i], float(s["p_shape"][rr, i])) for i in range(len(SHAPE_NAMES))],
            key=lambda x: -x[1],
        )[:3]
        yk_top = sorted(
            [(YAKU_NAMES[i], float(s["p_yaku"][rr, i])) for i in range(len(YAKU_NAMES))],
            key=lambda x: -x[1],
        )[:3]
        rw_top = sorted(
            [(TILE34_NAMES[t], float(s["opp_risk"][rr, t])) for t in range(34)],
            key=lambda x: -x[1],
        )[:5]
        gen_tiles = [TILE34_NAMES[t] for t in range(34) if s["exact_gen"][rr, t]]

        print(f"\n[{name} | seat {abs_seat}{r_tag}]")
        print(
            f"  tenpai={s['p_tenpai'][rr]:.3f}  furiten={s['p_furiten'][rr]:.3f}  "
            f"shanten_mode={'0' if sh_idx == 0 else ('3+' if sh_idx == 3 else str(sh_idx))} "
            f"({s['p_shanten'][rr, sh_idx]:.2f})  "
            f"han={HAN_TIER_NAMES[han_idx]} ({s['p_han'][rr, han_idx]:.2f})"
        )
        print("  top_shapes : " + ", ".join(f"{k}={v:.2f}" for k, v in shp_top))
        print("  top_yaku   : " + ", ".join(f"{k}={v:.2f}" for k, v in yk_top))
        print("  top_danger : " + ", ".join(f"{k}:{v*100:.2f}%" for k, v in rw_top))
        print(f"  genbutsu   : {', '.join(gen_tiles[:14])}{' ...' if len(gen_tiles) > 14 else ''}")

    tbl = [(TILE34_NAMES[t], float(s["table_risk"][t])) for t in range(34)]
    tbl_danger = sorted(tbl, key=lambda x: -x[1])[:10]
    tbl_safe = [x for x in sorted(tbl, key=lambda x: x[1])[:10]]
    print("\n[Table Joint Danger (3 Opponents)]")
    print("  Top-10 dangerous : " + ", ".join(f"{t}:{p*100:.2f}%" for t, p in tbl_danger))
    print("  Top-10 safest    : " + ", ".join(f"{t}:{p*100:.2f}%" for t, p in tbl_safe))


if __name__ == "__main__":
    main()
