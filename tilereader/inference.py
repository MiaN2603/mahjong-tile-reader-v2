"""High-level MJAI inference API for TileReaderNetV2."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .data import (
    DEFAULT_MAX_SEQ_LEN,
    EV_ANKAN,
    EV_CHI,
    EV_DAHAI,
    EV_DAIMINKAN,
    EV_DORA,
    EV_FLAG_C1_AKA,
    EV_FLAG_C2_AKA,
    EV_FLAG_RIICHI_DISC,
    EV_FLAG_SUPERVISE,
    EV_FLAG_TARGET_SHIFT,
    EV_FLAG_TSUMOGIRI,
    EV_KAKAN,
    EV_PON,
    EV_REACH,
    EV_REACH_ACCEPTED,
    EV_TSUMO,
    HAN_TIER_NAMES,
    SHAPE_NAMES,
    TILE34_NONE,
    TILE37_NONE,
    YAKU_NAMES,
    _EVENT_DTYPE,
    _SNAP_DTYPE,
    _TILE37_TO_34,
    build_hand_sample,
)
from .model import TileReaderNetV2

TILE34_NAMES: tuple[str, ...] = (
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "E", "S", "W", "N", "P", "F", "C",
)

_HONOR_MAP: dict[str, int] = {
    "E": 27, "S": 28, "W": 29, "N": 30,
    "P": 31, "F": 32, "C": 33,
    "1z": 27, "2z": 28, "3z": 29, "4z": 30,
    "5z": 31, "6z": 32, "7z": 33,
}
_SUIT_OFFSET: dict[str, int] = {"m": 0, "p": 9, "s": 18}
_AKA_37: dict[str, int] = {"5mr": 34, "5pr": 35, "5sr": 36, "0m": 34, "0p": 35, "0s": 36}
_WIND_03: dict[str, int] = {"E": 0, "S": 1, "W": 2, "N": 3}


def parse_mjai_tile37(pai: str | None) -> int:
    """Convert an MJAI tile string (e.g. '5mr', '7s', 'E', 'C') into tile37 id (0..37)."""
    if not pai or pai == "?":
        return TILE37_NONE
    s = pai.strip()
    if s in _AKA_37:
        return _AKA_37[s]
    if s in _HONOR_MAP:
        return _HONOR_MAP[s]
    if len(s) == 2 and s[1] in _SUIT_OFFSET and "1" <= s[0] <= "9":
        return _SUIT_OFFSET[s[1]] + (ord(s[0]) - ord("1"))
    raise ValueError(f"Unsupported MJAI tile string: {pai!r}")


def _tile37_is_aka(t37: int) -> bool:
    return 34 <= t37 <= 36


def _tile37_to_34(t37: int) -> int:
    return int(_TILE37_TO_34[t37]) if 0 <= t37 <= 37 else TILE34_NONE


def mjai_events_to_sample(
    events: list[dict[str, Any]],
    view_seat: int = 0,
    hide_self_hand: bool = False,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse one kyoku of MJAI event dicts via the exact single-source-of-truth state machine.

    Zero-leakage contract:
      - Opponent `tsumo` draws never enter `seq_tokens` or `ExactReadingStateMachine`.
      - When `hide_self_hand=True`, `view_seat`'s starting hand & draws are completely ignored.
    """
    vs = int(view_seat) % 4
    start_ev = None
    for ev in events:
        if ev.get("type") == "start_kyoku":
            start_ev = ev
            break
    if start_ev is None:
        raise ValueError("MJAI event stream must contain a 'start_kyoku' event.")

    bakaze = _WIND_03.get(str(start_ev.get("bakaze", "E")), 0)
    kyoku_num = int(start_ev.get("kyoku", 1))
    honba = int(start_ev.get("honba", 0))
    kyotaku = int(start_ev.get("kyotaku", 0))
    oya = int(start_ev.get("oya", 0)) & 3
    scores_raw = start_ev.get("scores") or [25000, 25000, 25000, 25000]
    scores = np.array([int(scores_raw[s]) for s in range(4)], dtype=np.int32)

    dm37 = parse_mjai_tile37(start_ev.get("dora_marker", "1m"))
    if dm37 == TILE37_NONE:
        raise ValueError("Invalid initial 'dora_marker' in start_kyoku.")
    init_dora_ind = _tile37_to_34(dm37)
    init_dora_aka = 1 if _tile37_is_aka(dm37) else 0

    init_tehais = np.full((4, 13), TILE37_NONE, dtype=np.uint8)
    tehais_raw = start_ev.get("tehais") or []
    for s in range(min(4, len(tehais_raw))):
        for j, t_str in enumerate(tehais_raw[s][:13]):
            init_tehais[s, j] = parse_mjai_tile37(t_str)

    # Auto-detect masked/unknown self hand in spectator logs
    if np.any(init_tehais[vs] == TILE37_NONE):
        hide_self_hand = True

    turns = [0, 0, 0, 0]
    tiles_left = 70
    pending_riichi = [False, False, False, False]
    pending_tsumo: list[int | None] = [None, None, None, None]
    parsed_evs: list[tuple[int, int, int, int, int, int, int, int]] = []
    step_meta: list[dict[str, Any]] = []

    for ev in events:
        et_str = ev.get("type")
        if et_str in (None, "start_game", "start_kyoku"):
            continue
        if et_str in ("end_kyoku", "hora", "ryukyoku", "end_game"):
            break

        if et_str == "dora":
            t37 = parse_mjai_tile37(ev.get("dora_marker"))
            if t37 != TILE37_NONE:
                parsed_evs.append((EV_DORA, 4, t37, 0, TILE34_NONE, TILE34_NONE, max(turns), tiles_left))
            continue

        actor = ev.get("actor")
        if actor is None or not (0 <= int(actor) < 4):
            continue
        a = int(actor)

        if et_str == "tsumo":
            t37 = parse_mjai_tile37(ev.get("pai"))
            pending_tsumo[a] = t37 if t37 != TILE37_NONE else None
            t_cur = min(turns[a], 31)
            turns[a] += 1
            tiles_left = max(0, tiles_left - 1)
            # Zero-leakage: opponent private tile id is never exposed to build_hand_sample
            safe_t37 = t37 if (a == vs and not hide_self_hand) else TILE37_NONE
            parsed_evs.append((EV_TSUMO, a, safe_t37, 0, TILE34_NONE, TILE34_NONE, t_cur, tiles_left))
            continue

        if et_str == "reach":
            pending_riichi[a] = True
            t_cur = min(max(0, turns[a] - 1), 31)
            parsed_evs.append((EV_REACH, a, TILE37_NONE, 0, TILE34_NONE, TILE34_NONE, t_cur, tiles_left))
            continue

        if et_str == "reach_accepted":
            t_cur = min(max(0, turns[a] - 1), 31)
            parsed_evs.append((EV_REACH_ACCEPTED, a, TILE37_NONE, 0, TILE34_NONE, TILE34_NONE, t_cur, tiles_left))
            continue

        if et_str == "dahai":
            pai = str(ev.get("pai", ""))
            t37 = parse_mjai_tile37(pai)
            drawn = pending_tsumo[a]
            pending_tsumo[a] = None
            is_tsumo = ev.get("tsumogiri")
            if is_tsumo is None:
                is_tsumo = (drawn is not None and drawn == t37)
            fl = EV_FLAG_SUPERVISE
            if bool(is_tsumo):
                fl |= EV_FLAG_TSUMOGIRI
            if pending_riichi[a]:
                fl |= EV_FLAG_RIICHI_DISC
                pending_riichi[a] = False
            t_cur = min(max(0, turns[a] - 1), 31)
            parsed_evs.append((EV_DAHAI, a, t37, fl, TILE34_NONE, TILE34_NONE, t_cur, tiles_left))
            step_meta.append({
                "step_idx": len(step_meta),
                "ev_type": "dahai",
                "actor": a,
                "rel_actor": (a - vs) % 4,
                "pai": pai,
                "tsumogiri": bool(is_tsumo),
                "riichi_disc": bool(fl & EV_FLAG_RIICHI_DISC),
                "turn": t_cur,
                "tiles_left": tiles_left,
            })
            continue

        if et_str in ("chi", "pon", "daiminkan"):
            pending_tsumo[a] = None
            pai = str(ev.get("pai", ""))
            called37 = parse_mjai_tile37(pai)
            target = int(ev.get("target", (a + 3) % 4)) & 3
            cons = [parse_mjai_tile37(x) for x in (ev.get("consumed") or [])]
            c37s = cons[:2]
            if len(c37s) == 2 and _tile37_to_34(c37s[0]) > _tile37_to_34(c37s[1]):
                c37s[0], c37s[1] = c37s[1], c37s[0]
            c1_37 = c37s[0] if len(c37s) >= 1 else TILE37_NONE
            c2_37 = c37s[1] if len(c37s) >= 2 else TILE37_NONE
            fl = EV_FLAG_SUPERVISE | (target << EV_FLAG_TARGET_SHIFT)
            if _tile37_is_aka(c1_37):
                fl |= EV_FLAG_C1_AKA
            if _tile37_is_aka(c2_37):
                fl |= EV_FLAG_C2_AKA
            ev_code = EV_CHI if et_str == "chi" else (EV_PON if et_str == "pon" else EV_DAIMINKAN)
            t_cur = min(max(0, turns[a] - 1), 31)
            parsed_evs.append((
                ev_code, a, called37, fl,
                _tile37_to_34(c1_37), _tile37_to_34(c2_37), t_cur, tiles_left,
            ))
            step_meta.append({
                "step_idx": len(step_meta),
                "ev_type": et_str,
                "actor": a,
                "rel_actor": (a - vs) % 4,
                "pai": pai,
                "tsumogiri": False,
                "riichi_disc": False,
                "turn": t_cur,
                "tiles_left": tiles_left,
            })
            continue

        if et_str == "ankan":
            pending_tsumo[a] = None
            cons = [parse_mjai_tile37(x) for x in (ev.get("consumed") or [])]
            quad34 = _tile37_to_34(cons[0]) if cons else TILE34_NONE
            has_aka = any(_tile37_is_aka(c) for c in cons)
            t37 = {4: 34, 13: 35, 22: 36}.get(quad34, quad34) if has_aka else quad34
            t_cur = min(max(0, turns[a] - 1), 31)
            parsed_evs.append((EV_ANKAN, a, t37, EV_FLAG_SUPERVISE, quad34, TILE34_NONE, t_cur, tiles_left))
            step_meta.append({
                "step_idx": len(step_meta),
                "ev_type": "ankan",
                "actor": a,
                "rel_actor": (a - vs) % 4,
                "pai": TILE34_NAMES[quad34] if quad34 < 34 else "?",
                "tsumogiri": False,
                "riichi_disc": False,
                "turn": t_cur,
                "tiles_left": tiles_left,
            })
            continue

        if et_str == "kakan":
            pending_tsumo[a] = None
            pai = str(ev.get("pai", ""))
            t37 = parse_mjai_tile37(pai)
            t_cur = min(max(0, turns[a] - 1), 31)
            parsed_evs.append((EV_KAKAN, a, t37, EV_FLAG_SUPERVISE, TILE34_NONE, TILE34_NONE, t_cur, tiles_left))
            step_meta.append({
                "step_idx": len(step_meta),
                "ev_type": "kakan",
                "actor": a,
                "rel_actor": (a - vs) % 4,
                "pai": pai,
                "tsumogiri": False,
                "riichi_disc": False,
                "turn": t_cur,
                "tiles_left": tiles_left,
            })

    ev_arr = np.array(parsed_evs, dtype=_EVENT_DTYPE) if parsed_evs else np.zeros(0, dtype=_EVENT_DTYPE)
    rec = {
        "game_hash": 0,
        "year": 2026,
        "kyoku_idx": 0,
        "bakaze": bakaze,
        "kyoku_num": kyoku_num,
        "honba": honba,
        "kyotaku": kyotaku,
        "oya": oya,
        "init_dora_ind": init_dora_ind,
        "init_dora_aka": init_dora_aka,
        "hdr_flags": 0,
        "scores": scores,
        "init_tehais": init_tehais,
        "events": ev_arr,
        "snaps": np.zeros(0, dtype=_SNAP_DTYPE),
    }
    sample = build_hand_sample(
        rec,
        view_seat=vs,
        max_seq_len=max_seq_len,
        max_sup_steps=0,
        hide_self_hand=hide_self_hand,
        rng=None,
        include_targets=False,
    )
    step_meta = step_meta[: len(sample["sup_pos"])]
    return sample, step_meta


class TileReaderV2Predictor:
    """Zero-leakage single-pass predictor for full-hand MJAI streams."""

    def __init__(self, model: TileReaderNetV2, device: torch.device, use_bf16: bool = False):
        self.model = model.to(device).eval()
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        device: str = "auto",
        use_bf16: bool | None = None,
    ) -> "TileReaderV2Predictor":
        if device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck.get("arch_cfg", {}) if isinstance(ck, dict) else {}
        model_kwargs = {
            k: cfg[k]
            for k in (
                "d_model",
                "nhead",
                "seq_layers",
                "ffn_dim",
                "spatial_c",
                "spatial_blocks",
                "query_layers",
                "max_seq_len",
            )
            if k in cfg
        }
        model = TileReaderNetV2(**model_kwargs)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        state_fp32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in state.items()}
        model.load_state_dict(state_fp32, strict=True)
        if use_bf16 is None:
            use_bf16 = dev.type == "cuda"
        return cls(model, dev, use_bf16=use_bf16)

    @torch.no_grad()
    def predict_sample(self, sample: dict[str, Any]) -> dict[str, np.ndarray]:
        n_sup = len(sample["sup_pos"])
        if n_sup == 0:
            return {}
        seq = torch.from_numpy(sample["seq_tokens"]).long().unsqueeze(0).to(self.device)
        sb = torch.zeros(n_sup, dtype=torch.long, device=self.device)
        sp = torch.from_numpy(sample["sup_pos"]).long().to(self.device)
        brd = torch.from_numpy(sample["sup_board"]).to(self.device)
        glb = torch.from_numpy(sample["sup_global"]).to(self.device)

        amp_dtype = torch.bfloat16 if self.use_bf16 else None
        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = self.model(seq, sb, sp, brd, glb)
        probs = self.model.probs_from_out(out)
        res = {k: v.cpu().numpy() for k, v in probs.items()}
        res["exact_gen"] = out["exact_gen"].cpu().numpy()
        res["pub_dead_4"] = out["pub_dead_4"].cpu().numpy()
        res["opp_riichi"] = out["opp_riichi"].cpu().numpy()
        return res

    @torch.no_grad()
    def predict_mjai_hand(
        self,
        events: list[dict[str, Any]],
        view_seat: int = 0,
        hide_self_hand: bool = False,
    ) -> list[dict[str, Any]]:
        sample, step_meta = mjai_events_to_sample(
            events,
            view_seat=view_seat,
            hide_self_hand=hide_self_hand,
            max_seq_len=self.model.max_seq_len,
        )
        arrs = self.predict_sample(sample)
        if not arrs:
            return []

        results: list[dict[str, Any]] = []
        for idx, meta in enumerate(step_meta):
            results.append({
                **meta,
                "table_risk": arrs["table_risk"][idx],
                "opp_risk": arrs["opp_risk"][idx],
                "p_tenpai": arrs["p_tenpai"][idx],
                "p_shanten": arrs["p_shanten"][idx],
                "p_furiten": arrs["p_furiten"][idx],
                "p_shape": arrs["p_shape"][idx],
                "p_hand_wait": arrs["p_hand_wait"][idx],
                "p_ron_wait": arrs["p_ron_wait"][idx],
                "p_han": arrs["p_han"][idx],
                "p_yaku": arrs["p_yaku"][idx],
                "p_hold": arrs["p_hold"][idx],
                "valid_ron": arrs["valid_ron"][idx],
                "exact_gen": arrs["exact_gen"][idx],
                "opp_riichi": arrs["opp_riichi"][idx],
            })
        return results


__all__ = [
    "HAN_TIER_NAMES",
    "SHAPE_NAMES",
    "TILE34_NAMES",
    "TileReaderV2Predictor",
    "YAKU_NAMES",
    "mjai_events_to_sample",
    "parse_mjai_tile37",
]
