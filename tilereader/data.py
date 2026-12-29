#!/usr/bin/env python3
"""TileReaderNet v2: Compact binary dataset reader + single-source-of-truth
exact event-level Riichi state machine (shared identically by training & inference).

Zero-leakage & zero-genbutsu-drift guarantees:
  - Matches Rust `tr2_builder/src/format.rs` & `src/state.rs` byte-for-byte.
  - Exact genbutsu = `own_disc | riichi_gen (incl. kakan) | temp_gen (incl. kakan)`.
  - Strictly separates `pub_seen_cnt` (public table ONLY) from `own_hand_cnt`:
    only `pub_seen_cnt >= 4` is a dead tile; 4th copy held in self's hand is NEVER zeroed!
  - Opponent draws (`EV_TSUMO` with `actor != view_seat`) are NEVER fed to the model;
    they are used solely to reconstruct ground-truth `hand_hold` targets offline.
  - Supports `hide_self_hand=True` (10% modality dropout during training + public spectator mode).
"""
from __future__ import annotations

import glob
import json
import os
import struct
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# ---- Binary contract (1:1 with Rust format.rs) ----------------------------
MAGIC = b"TR2V0001"
HAND_HEADER_FMT = "<QHBBBBBBBBHHH4i52B"
HAND_HEADER_BYTES = struct.calcsize(HAND_HEADER_FMT)
assert HAND_HEADER_BYTES == 92, HAND_HEADER_BYTES

EVENT_REC_BYTES = 8
TRUTH_SNAP_BYTES = 16

EV_TSUMO = 0
EV_DAHAI = 1
EV_REACH = 2
EV_REACH_ACCEPTED = 3
EV_CHI = 4
EV_PON = 5
EV_DAIMINKAN = 6
EV_ANKAN = 7
EV_KAKAN = 8
EV_DORA = 9

# Model sequence event vocabulary (12 tokens)
SEQ_EV_PAD = 0
SEQ_EV_BOS = 1
SEQ_EV_SELF_TSUMO = 2
SEQ_EV_DAHAI = 3
SEQ_EV_REACH = 4
SEQ_EV_REACH_ACCEPTED = 5
SEQ_EV_CHI = 6
SEQ_EV_PON = 7
SEQ_EV_DAIMINKAN = 8
SEQ_EV_ANKAN = 9
SEQ_EV_KAKAN = 10
SEQ_EV_DORA = 11
N_SEQ_EV_TYPES = 12

_RAW_TO_SEQ_EV = {
    EV_TSUMO: SEQ_EV_SELF_TSUMO,
    EV_DAHAI: SEQ_EV_DAHAI,
    EV_REACH: SEQ_EV_REACH,
    EV_REACH_ACCEPTED: SEQ_EV_REACH_ACCEPTED,
    EV_CHI: SEQ_EV_CHI,
    EV_PON: SEQ_EV_PON,
    EV_DAIMINKAN: SEQ_EV_DAIMINKAN,
    EV_ANKAN: SEQ_EV_ANKAN,
    EV_KAKAN: SEQ_EV_KAKAN,
    EV_DORA: SEQ_EV_DORA,
}

TILE37_NONE = 37
TILE34_NONE = 34

EV_FLAG_TSUMOGIRI = 1 << 0
EV_FLAG_RIICHI_DISC = 1 << 1
EV_FLAG_TARGET_SHIFT = 2
EV_FLAG_C1_AKA = 1 << 4
EV_FLAG_C2_AKA = 1 << 5
EV_FLAG_SUPERVISE = 1 << 6

SNAP_FLAG_TENPAI = 1 << 0
SNAP_FLAG_FURITEN = 1 << 1
SNAP_FLAG_HAS_YAKU_RON = 1 << 2
SNAP_FLAG_HAN_VALID = 1 << 3
SNAP_FLAG_HAN_SHIFT = 4

SHAPE_NAMES = (
    "ryanmen", "kanchan", "penchan", "shanpon",
    "tanki", "chiitoi", "multi_3plus",
)
HAN_TIER_NAMES = ("1-2han", "3han", "4-5han", "6+han")
YAKU_NAMES = (
    "riichi", "tanyao", "pinfu", "yakuhai",
    "honitsu", "chinitsu", "toitoi", "chiitoi",
    "sanshoku_ittsu", "chanta_honrou", "ipeikou_sanankou", "mangan_plus",
)
N_SHAPES = len(SHAPE_NAMES)
N_HAN_TIERS = len(HAN_TIER_NAMES)
N_YAKU = len(YAKU_NAMES)

# Sequence token columns (12 ints per token; tiles_left stored as int 0..70)
# 0: seq_ev_type (0..11)
# 1: rel_actor (0..3, 4=none/pad)
# 2: tile_34 (0..33, 34=none/pad)
# 3: is_aka (0/1)
# 4: is_tsumogiri (0=tedashi, 1=tsumogiri, 2=na)
# 5: is_riichi_disc (0/1)
# 6: consumed_1 (0..33, 34=none)
# 7: consumed_2 (0..33, 34=none)
# 8: consumed_aka_mask (0..3)
# 9: rel_target (0..3, 4=none)
# 10: turn (0..31)
# 11: tiles_left (0..70)
SEQ_DIM = 12
DEFAULT_MAX_SEQ_LEN = 192

# Raw board state channels sent to GPU as uint8 (expanded on GPU to 40 float channels):
#   0: pub_seen_cnt (0..4)
#   1: own_hand_cnt (0..4, 0 when hide_self_hand)
#   2: dora_mult (0..4)
#   3: flags_tile bitmask: bit0=pub_aka_seen, bit1=own_aka_held, bit2=self_hand_present
#   4..6:   opp exact_genbutsu (0/1) for rr=0,1,2
#   7..9:   opp own_disc (0/1) for rr=0,1,2
#   10..12: opp own_tedashi (0/1) for rr=0,1,2
#   13..15: opp fuuro_cnt (0..4) for rr=0,1,2
#   16..18: opp riichi_disc (0/1) for rr=0,1,2
RAW_BOARD_CHANNELS = 19

# Per-step global context vector (24 floats):
#   0: tiles_left / 70.0
#   1: max_turn / 18.0
#   2..4: bakaze one-hot (E/S/W)
#   5..8: self_wind one-hot (E/S/W/N)
#   9: honba / 5.0
#   10: kyotaku / 4.0
#   11: n_dora_ind / 4.0
#   12..15: rel_scores[0..3] (score - 25000) / 25000.0
#   16..18: opp_riichi_decl[0..2] (0/1)
#   19..21: opp_nmeld[0..2] / 4.0
#   22: self_hand_present (1.0 or 0.0)
#   23: self_riichi_decl (0/1)
STEP_GLOBAL_DIM = 24

# Static lookup tables
DORA_NEXT = np.zeros(34, dtype=np.int64)
for _s in range(3):
    for _r in range(9):
        DORA_NEXT[_s * 9 + _r] = _s * 9 + (_r + 1) % 9
for _r in range(4):
    DORA_NEXT[27 + _r] = 27 + (_r + 1) % 4
for _r in range(3):
    DORA_NEXT[31 + _r] = 31 + (_r + 1) % 3

_TILE37_TO_34 = np.arange(38, dtype=np.int64)
_TILE37_TO_34[34] = 4
_TILE37_TO_34[35] = 13
_TILE37_TO_34[36] = 22
_TILE37_TO_34[37] = TILE34_NONE

_AKA_BASE34 = (4, 13, 22)

_EVENT_DTYPE = np.dtype([
    ("ev_type", np.uint8),
    ("actor", np.uint8),
    ("tile_37", np.uint8),
    ("flags", np.uint8),
    ("consumed_1", np.uint8),
    ("consumed_2", np.uint8),
    ("turn", np.uint8),
    ("tiles_left", np.uint8),
])
assert _EVENT_DTYPE.itemsize == EVENT_REC_BYTES

_SNAP_DTYPE = np.dtype([
    ("ev_idx", "<u2"),
    ("seat", np.uint8),
    ("shanten", np.uint8),
    ("flags", np.uint8),
    ("shape", np.uint8),
    ("yaku_and_hi", "<u2"),
    ("hw_lo", "<u4"),
    ("rw_lo", "<u4"),
])
assert _SNAP_DTYPE.itemsize == TRUTH_SNAP_BYTES


def parse_hand_bytes(buf: memoryview | bytes) -> dict[str, Any]:
    """Decode one binary hand record into structured numpy views."""
    hdr = struct.unpack_from(HAND_HEADER_FMT, buf, 0)
    game_hash = int(hdr[0])
    year = int(hdr[1])
    kyoku_idx = int(hdr[2])
    bakaze = int(hdr[3])
    kyoku_num = int(hdr[4])
    honba = int(hdr[5])
    kyotaku = int(hdr[6])
    oya = int(hdr[7])
    init_dora_ind = int(hdr[8])
    init_dora_aka = int(hdr[9])
    n_events = int(hdr[10])
    n_snaps = int(hdr[11])
    hdr_flags = int(hdr[12])
    scores = np.array(hdr[13:17], dtype=np.int32)
    init_tehais = np.array(hdr[17:69], dtype=np.uint8).reshape(4, 13)

    ev_off = HAND_HEADER_BYTES
    sn_off = ev_off + n_events * EVENT_REC_BYTES
    events = np.frombuffer(buf, dtype=_EVENT_DTYPE, count=n_events, offset=ev_off)
    snaps = np.frombuffer(buf, dtype=_SNAP_DTYPE, count=n_snaps, offset=sn_off)
    return {
        "game_hash": game_hash,
        "year": year,
        "kyoku_idx": kyoku_idx,
        "bakaze": bakaze,
        "kyoku_num": kyoku_num,
        "honba": honba,
        "kyotaku": kyotaku,
        "oya": oya,
        "init_dora_ind": init_dora_ind,
        "init_dora_aka": init_dora_aka,
        "hdr_flags": hdr_flags,
        "scores": scores,
        "init_tehais": init_tehais,
        "events": events,
        "snaps": snaps,
    }


def unpack_snap_fields(sn: np.void) -> tuple[int, int, int, int, int, int]:
    """Return (shanten, flags, shape, yaku_12, hand_waits_34, ron_waits_34)."""
    yh = int(sn["yaku_and_hi"])
    yaku_12 = yh & 0x0FFF
    hw = int(sn["hw_lo"]) | (((yh >> 12) & 0b11) << 32)
    rw = int(sn["rw_lo"]) | (((yh >> 14) & 0b11) << 32)
    return int(sn["shanten"]), int(sn["flags"]), int(sn["shape"]), yaku_12, hw, rw


def _bitmask34_to_arr(mask: int) -> np.ndarray:
    out = np.zeros(34, dtype=np.uint8)
    m = int(mask)
    while m:
        lsb = m & -m
        out[lsb.bit_length() - 1] = 1
        m ^= lsb
    return out


def _bitmask_to_arr(mask: int, n_bits: int) -> np.ndarray:
    return np.array([(mask >> i) & 1 for i in range(n_bits)], dtype=np.uint8)


class ExactReadingStateMachine:
    """Single-source-of-truth event-level public (+ optional self-hand) state machine.

    Strictly zero god's-eye inputs: opponent private hands NEVER enter this class.
    Shared identically by dataset decoding and online inference (`mahjong-review-studio`).
    """

    def __init__(
        self,
        view_seat: int,
        bakaze: int,
        oya: int,
        honba: int,
        kyotaku: int,
        scores: np.ndarray,
        init_dora_ind: int,
        init_dora_aka: int = 0,
        self_init_tehai_37: np.ndarray | None = None,
        hide_self_hand: bool = False,
    ) -> None:
        self.view_seat = int(view_seat)
        self.bakaze = int(bakaze)
        self.oya = int(oya)
        self.honba = int(honba)
        self.kyotaku = int(kyotaku)
        self.scores = np.array(scores, dtype=np.int32).copy()
        self.hide_self_hand = bool(hide_self_hand or self_init_tehai_37 is None)

        self.pub_seen = np.zeros(34, dtype=np.uint8)
        self.pub_seen[int(init_dora_ind)] = 1
        self.pub_aka_seen = np.zeros(3, dtype=np.uint8)
        if init_dora_aka:
            for ak_i, base_t in enumerate(_AKA_BASE34):
                if int(init_dora_ind) == base_t:
                    self.pub_aka_seen[ak_i] = 1

        self.dora_mult = np.zeros(34, dtype=np.uint8)
        self.dora_mult[int(DORA_NEXT[int(init_dora_ind)])] = 1
        self.n_dora_ind = 1

        self.own_hand = np.zeros(34, dtype=np.uint8)
        self.own_aka_held = np.zeros(3, dtype=np.uint8)
        if not self.hide_self_hand and self_init_tehai_37 is not None:
            for t37 in self_init_tehai_37:
                t37_i = int(t37)
                t34 = int(_TILE37_TO_34[t37_i])
                if t34 < 34:
                    self.own_hand[t34] += 1
                if 34 <= t37_i <= 36:
                    self.own_aka_held[t37_i - 34] = 1

        # Indexed by absolute seat 0..3
        self.own_disc = np.zeros((4, 34), dtype=np.uint8)
        self.own_tedashi = np.zeros((4, 34), dtype=np.uint8)
        self.riichi_gen = np.zeros((4, 34), dtype=np.uint8)
        self.temp_gen = np.zeros((4, 34), dtype=np.uint8)
        self.riichi_decl = np.zeros(4, dtype=np.uint8)
        self.riichi_disc_tile = np.zeros((4, 34), dtype=np.uint8)
        self.fuuro_cnt = np.zeros((4, 34), dtype=np.uint8)
        self.nmeld = np.zeros(4, dtype=np.uint8)
        self.max_turn = 0
        self.tiles_left = 70

    def step(
        self,
        ev_type: int,
        actor: int,
        tile_37: int,
        flags: int,
        consumed_1: int,
        consumed_2: int,
        turn: int,
        tiles_left: int,
    ) -> None:
        self.tiles_left = int(tiles_left)
        if turn > self.max_turn:
            self.max_turn = int(turn)

        if ev_type == EV_TSUMO:
            if not self.riichi_decl[actor]:
                self.temp_gen[actor].fill(0)
            if actor == self.view_seat and not self.hide_self_hand:
                t34 = int(_TILE37_TO_34[tile_37])
                if t34 < 34:
                    self.own_hand[t34] += 1
                if 34 <= tile_37 <= 36:
                    self.own_aka_held[tile_37 - 34] = 1
            return

        if ev_type == EV_REACH:
            self.riichi_decl[actor] = 1
            return

        if ev_type == EV_REACH_ACCEPTED:
            self.scores[actor] -= 1000
            self.kyotaku += 1
            return

        if ev_type == EV_DAHAI:
            t34 = int(_TILE37_TO_34[tile_37])
            self.pub_seen[t34] = min(4, int(self.pub_seen[t34]) + 1)
            if 34 <= tile_37 <= 36:
                self.pub_aka_seen[tile_37 - 34] = 1
            if actor == self.view_seat and not self.hide_self_hand:
                if self.own_hand[t34] > 0:
                    self.own_hand[t34] -= 1
                if 34 <= tile_37 <= 36:
                    self.own_aka_held[tile_37 - 34] = 0

            self.own_disc[actor, t34] = 1
            if (flags & EV_FLAG_TSUMOGIRI) == 0:
                self.own_tedashi[actor, t34] = 1
            if (flags & EV_FLAG_RIICHI_DISC) != 0:
                self.riichi_disc_tile[actor, t34] = 1

            for s in range(4):
                if s == actor:
                    continue
                if self.riichi_decl[s]:
                    self.riichi_gen[s, t34] = 1
                else:
                    self.temp_gen[s, t34] = 1
            return

        if ev_type in (EV_CHI, EV_PON, EV_DAIMINKAN):
            if not self.riichi_decl[actor]:
                self.temp_gen[actor].fill(0)
            called34 = int(_TILE37_TO_34[tile_37])
            self.nmeld[actor] = min(4, int(self.nmeld[actor]) + 1)
            self.fuuro_cnt[actor, called34] = min(4, int(self.fuuro_cnt[actor, called34]) + 1)

            if ev_type == EV_DAIMINKAN:
                # 3 identical consumed tiles
                c = int(consumed_1)
                if c < 34:
                    self.pub_seen[c] = min(4, int(self.pub_seen[c]) + 3)
                    self.fuuro_cnt[actor, c] = min(4, int(self.fuuro_cnt[actor, c]) + 3)
                    if actor == self.view_seat and not self.hide_self_hand:
                        self.own_hand[c] = max(0, int(self.own_hand[c]) - 3)
                    if (flags & (EV_FLAG_C1_AKA | EV_FLAG_C2_AKA)) != 0:
                        for ak_i, base_t in enumerate(_AKA_BASE34):
                            if c == base_t:
                                self.pub_aka_seen[ak_i] = 1
                                if actor == self.view_seat and not self.hide_self_hand:
                                    self.own_aka_held[ak_i] = 0
            else:
                for c_val, aka_bit in ((consumed_1, EV_FLAG_C1_AKA), (consumed_2, EV_FLAG_C2_AKA)):
                    c = int(c_val)
                    if c < 34:
                        self.pub_seen[c] = min(4, int(self.pub_seen[c]) + 1)
                        self.fuuro_cnt[actor, c] = min(4, int(self.fuuro_cnt[actor, c]) + 1)
                        if actor == self.view_seat and not self.hide_self_hand:
                            if self.own_hand[c] > 0:
                                self.own_hand[c] -= 1
                        if (flags & aka_bit) != 0:
                            for ak_i, base_t in enumerate(_AKA_BASE34):
                                if c == base_t:
                                    self.pub_aka_seen[ak_i] = 1
                                    if actor == self.view_seat and not self.hide_self_hand:
                                        self.own_aka_held[ak_i] = 0
            return

        if ev_type == EV_ANKAN:
            q34 = int(consumed_1)
            if q34 < 34:
                self.pub_seen[q34] = min(4, int(self.pub_seen[q34]) + 4)
                self.fuuro_cnt[actor, q34] = 4
                self.nmeld[actor] = min(4, int(self.nmeld[actor]) + 1)
                if actor == self.view_seat and not self.hide_self_hand:
                    self.own_hand[q34] = 0
                if 34 <= tile_37 <= 36:
                    self.pub_aka_seen[tile_37 - 34] = 1
                    if actor == self.view_seat and not self.hide_self_hand:
                        self.own_aka_held[tile_37 - 34] = 0
            return

        if ev_type == EV_KAKAN:
            t34 = int(_TILE37_TO_34[tile_37])
            self.pub_seen[t34] = min(4, int(self.pub_seen[t34]) + 1)
            self.fuuro_cnt[actor, t34] = min(4, int(self.fuuro_cnt[actor, t34]) + 1)
            if 34 <= tile_37 <= 36:
                self.pub_aka_seen[tile_37 - 34] = 1
            if actor == self.view_seat and not self.hide_self_hand:
                if self.own_hand[t34] > 0:
                    self.own_hand[t34] -= 1
                if 34 <= tile_37 <= 36:
                    self.own_aka_held[tile_37 - 34] = 0
            # Exact chankan genbutsu rule
            for s in range(4):
                if s == actor:
                    continue
                if self.riichi_decl[s]:
                    self.riichi_gen[s, t34] = 1
                else:
                    self.temp_gen[s, t34] = 1
            return

        if ev_type == EV_DORA:
            dm34 = int(_TILE37_TO_34[tile_37])
            if dm34 < 34:
                self.pub_seen[dm34] = min(4, int(self.pub_seen[dm34]) + 1)
                self.dora_mult[int(DORA_NEXT[dm34])] = min(4, int(self.dora_mult[int(DORA_NEXT[dm34])]) + 1)
                self.n_dora_ind = min(5, self.n_dora_ind + 1)
                if 34 <= tile_37 <= 36:
                    self.pub_aka_seen[tile_37 - 34] = 1

    def snapshot_board_and_global(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_board (19, 34) uint8, step_global (24,) float32) in relative frame."""
        vs = self.view_seat
        rb = np.zeros((RAW_BOARD_CHANNELS, 34), dtype=np.uint8)
        rb[0] = self.pub_seen
        rb[1] = self.own_hand
        rb[2] = self.dora_mult
        if not self.hide_self_hand:
            rb[3] |= 4  # bit2 = self_hand_present
        for ak_i, base_t in enumerate(_AKA_BASE34):
            if self.pub_aka_seen[ak_i]:
                rb[3, base_t] |= 1
            if self.own_aka_held[ak_i]:
                rb[3, base_t] |= 2

        opps = ((vs + 1) % 4, (vs + 2) % 4, (vs + 3) % 4)
        for rr, opp in enumerate(opps):
            rb[4 + rr] = self.own_disc[opp] | self.riichi_gen[opp] | self.temp_gen[opp]
            rb[7 + rr] = self.own_disc[opp]
            rb[10 + rr] = self.own_tedashi[opp]
            rb[13 + rr] = self.fuuro_cnt[opp]
            rb[16 + rr] = self.riichi_disc_tile[opp]

        g = np.zeros(STEP_GLOBAL_DIM, dtype=np.float32)
        g[0] = self.tiles_left / 70.0
        g[1] = min(self.max_turn, 24) / 18.0
        g[2 + min(self.bakaze, 2)] = 1.0
        self_wind = (vs - self.oya) % 4
        g[5 + self_wind] = 1.0
        g[9] = min(self.honba, 10) / 5.0
        g[10] = min(self.kyotaku, 8) / 4.0
        g[11] = self.n_dora_ind / 4.0
        for rel in range(4):
            s = (vs + rel) % 4
            g[12 + rel] = float(self.scores[s] - 25000) / 25000.0
        for rr, opp in enumerate(opps):
            g[16 + rr] = float(self.riichi_decl[opp])
            g[19 + rr] = float(self.nmeld[opp]) / 4.0
        g[22] = 0.0 if self.hide_self_hand else 1.0
        g[23] = float(self.riichi_decl[vs])
        return rb, g


def build_hand_sample(
    rec: dict[str, Any],
    view_seat: int,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_sup_steps: int = 32,
    hide_self_hand: bool = False,
    rng: np.random.Generator | None = None,
    include_targets: bool = True,
    sup_sample_mode: str = "uniform",
) -> dict[str, Any]:
    """Convert one decoded hand record into model inputs + (optional) aligned multi-head targets.

    ZERO-LEAKAGE CONTRACT:
      - `seq_tokens` ONLY contains public events + (if not hide_self_hand) `view_seat`'s own draws.
      - Opponent draws (`actor != view_seat`) NEVER enter `seq_tokens` or `ExactReadingStateMachine`.
      - When `include_targets=True`, true opponent hands are tracked in a completely separate
        array solely to build ground-truth `hand_hold` targets.
    """
    vs = int(view_seat)
    events = rec["events"]
    snaps = rec["snaps"]
    n_ev = len(events)

    sm = ExactReadingStateMachine(
        view_seat=vs,
        bakaze=rec["bakaze"],
        oya=rec["oya"],
        honba=rec["honba"],
        kyotaku=rec["kyotaku"],
        scores=rec["scores"],
        init_dora_ind=rec["init_dora_ind"],
        init_dora_aka=rec["init_dora_aka"],
        self_init_tehai_37=rec["init_tehais"][vs],
        hide_self_hand=hide_self_hand,
    )

    # Separate offline truth tracker (NEVER feeds any model input!)
    true_tehai = None
    snap_ptr = 0
    cur_truth = None
    if include_targets:
        true_tehai = np.zeros((4, 34), dtype=np.uint8)
        for s in range(4):
            for t37 in rec["init_tehais"][s]:
                t34 = int(_TILE37_TO_34[int(t37)])
                if t34 < 34:
                    true_tehai[s, t34] += 1
        cur_truth = [(3, 0, 0, 0, 0, 0) for _ in range(4)]
        while snap_ptr < len(snaps) and int(snaps[snap_ptr]["ev_idx"]) == 0xFFFF:
            sn = snaps[snap_ptr]
            cur_truth[int(sn["seat"])] = unpack_snap_fields(sn)
            snap_ptr += 1

    seq_tokens = np.zeros((max_seq_len, SEQ_DIM), dtype=np.int16)
    # Default pad values
    seq_tokens[:, 0] = SEQ_EV_PAD
    seq_tokens[:, 1] = 4
    seq_tokens[:, 2] = TILE34_NONE
    seq_tokens[:, 4] = 2
    seq_tokens[:, 6] = TILE34_NONE
    seq_tokens[:, 7] = TILE34_NONE
    seq_tokens[:, 9] = 4

    # Slot 0 = BOS token carrying initial dora & dealer info
    seq_tokens[0, 0] = SEQ_EV_BOS
    seq_tokens[0, 1] = (rec["oya"] - vs) % 4
    seq_tokens[0, 2] = rec["init_dora_ind"]
    seq_tokens[0, 3] = rec["init_dora_aka"]
    seq_tokens[0, 4] = 2
    seq_tokens[0, 5] = 0
    seq_tokens[0, 6] = TILE34_NONE
    seq_tokens[0, 7] = TILE34_NONE
    seq_tokens[0, 8] = 0
    seq_tokens[0, 9] = 4
    seq_tokens[0, 10] = 0
    seq_tokens[0, 11] = 70
    seq_len = 1

    # Step 1: Decide which raw events are supervised (public action boundaries that fit in max_seq_len)
    # First pass to map raw events -> seq positions (fast linear scan)
    sup_raw_indices: list[tuple[int, int, int, bool]] = []  # (raw_ev_idx, seq_pos, turn, is_active_stage)
    tmp_seq_len = 1
    any_riichi_or_meld = False
    for i in range(n_ev):
        ev = events[i]
        et = int(ev["ev_type"])
        act = int(ev["actor"])
        if et in (EV_REACH, EV_REACH_ACCEPTED, EV_CHI, EV_PON, EV_DAIMINKAN, EV_ANKAN, EV_KAKAN):
            any_riichi_or_meld = True
        if et == EV_TSUMO:
            if act == vs and not hide_self_hand and tmp_seq_len < max_seq_len:
                tmp_seq_len += 1
        else:
            if tmp_seq_len < max_seq_len:
                if (int(ev["flags"]) & EV_FLAG_SUPERVISE) != 0:
                    sup_raw_indices.append((i, tmp_seq_len, int(ev["turn"]), any_riichi_or_meld))
                tmp_seq_len += 1

    # Subsample supervision steps if training (`max_sup_steps > 0`), else keep all (eval/inference)
    if max_sup_steps > 0 and len(sup_raw_indices) > max_sup_steps:
        if rng is not None:
            if sup_sample_mode == "mid_late":
                w = np.empty(len(sup_raw_indices), dtype=np.float64)
                for idx_c, (_, _, trn_c, act_stage) in enumerate(sup_raw_indices):
                    if act_stage:
                        w[idx_c] = 1.5
                    elif trn_c >= 4:
                        w[idx_c] = 1.0
                    else:
                        w[idx_c] = 0.25
                w /= w.sum()
                chosen_idx = np.sort(rng.choice(len(sup_raw_indices), size=max_sup_steps, replace=False, p=w))
            else:
                chosen_idx = np.sort(rng.choice(len(sup_raw_indices), size=max_sup_steps, replace=False))
        else:
            chosen_idx = np.linspace(0, len(sup_raw_indices) - 1, max_sup_steps, dtype=np.int64)
        selected_sup = {sup_raw_indices[int(k)][0]: sup_raw_indices[int(k)][1] for k in chosen_idx}
    else:
        selected_sup = {r: p for r, p, _, _ in sup_raw_indices}

    n_sup = len(selected_sup)
    sup_pos_arr = np.zeros(n_sup, dtype=np.int16)
    sup_board = np.zeros((n_sup, RAW_BOARD_CHANNELS, 34), dtype=np.uint8)
    sup_global = np.zeros((n_sup, STEP_GLOBAL_DIM), dtype=np.float32)

    if include_targets:
        t_shanten = np.zeros((n_sup, 3), dtype=np.uint8)
        t_tenpai = np.zeros((n_sup, 3), dtype=np.uint8)
        t_furiten = np.zeros((n_sup, 3), dtype=np.uint8)
        t_shape = np.zeros((n_sup, 3, N_SHAPES), dtype=np.uint8)
        t_hand_waits = np.zeros((n_sup, 3, 34), dtype=np.uint8)
        t_ron_waits = np.zeros((n_sup, 3, 34), dtype=np.uint8)
        t_han = np.full((n_sup, 3), 255, dtype=np.uint8)
        t_yaku = np.zeros((n_sup, 3, N_YAKU), dtype=np.uint8)
        t_hand_hold = np.zeros((n_sup, 3, 34), dtype=np.uint8)
        t_opp_riichi = np.zeros((n_sup, 3), dtype=np.uint8)

    opps = ((vs + 1) % 4, (vs + 2) % 4, (vs + 3) % 4)
    sup_k = 0

    for i in range(n_ev):
        ev = events[i]
        et = int(ev["ev_type"])
        act = int(ev["actor"])
        t37 = int(ev["tile_37"])
        fl = int(ev["flags"])
        c1 = int(ev["consumed_1"])
        c2 = int(ev["consumed_2"])
        trn = int(ev["turn"])
        tleft = int(ev["tiles_left"])

        # Update model-visible exact state machine
        sm.step(et, act, t37, fl, c1, c2, trn, tleft)

        # Update separate offline true_tehai & truth snaps (training targets only)
        if include_targets:
            assert true_tehai is not None and cur_truth is not None
            if et == EV_TSUMO:
                t34 = int(_TILE37_TO_34[t37])
                if t34 < 34:
                    true_tehai[act, t34] += 1
            elif et in (EV_DAHAI, EV_KAKAN):
                t34 = int(_TILE37_TO_34[t37])
                if t34 < 34 and true_tehai[act, t34] > 0:
                    true_tehai[act, t34] -= 1
            elif et == EV_DAIMINKAN:
                if c1 < 34:
                    true_tehai[act, c1] = max(0, int(true_tehai[act, c1]) - 3)
            elif et in (EV_CHI, EV_PON):
                if c1 < 34 and true_tehai[act, c1] > 0:
                    true_tehai[act, c1] -= 1
                if c2 < 34 and true_tehai[act, c2] > 0:
                    true_tehai[act, c2] -= 1
            elif et == EV_ANKAN:
                if c1 < 34:
                    true_tehai[act, c1] = 0

            while snap_ptr < len(snaps) and int(snaps[snap_ptr]["ev_idx"]) == i:
                sn = snaps[snap_ptr]
                cur_truth[int(sn["seat"])] = unpack_snap_fields(sn)
                snap_ptr += 1

        # Emit sequence token (strictly zero opponent private draws!)
        emit_seq = False
        if et == EV_TSUMO:
            if act == vs and not hide_self_hand and seq_len < max_seq_len:
                emit_seq = True
        elif seq_len < max_seq_len:
            emit_seq = True

        if emit_seq:
            seq_pos = seq_len
            t34 = int(_TILE37_TO_34[t37]) if t37 <= 37 else TILE34_NONE
            is_aka = 1 if (34 <= t37 <= 36) else 0
            rel_act = (act - vs) % 4 if act < 4 else 4
            if et == EV_DAHAI:
                is_tsumo_v = 1 if (fl & EV_FLAG_TSUMOGIRI) else 0
                is_r_disc = 1 if (fl & EV_FLAG_RIICHI_DISC) else 0
            else:
                is_tsumo_v = 2
                is_r_disc = 0
            if et in (EV_CHI, EV_PON, EV_DAIMINKAN):
                rel_tgt = (((fl >> EV_FLAG_TARGET_SHIFT) & 3) - vs) % 4
                c_aka = ((fl >> 4) & 0b11)
            else:
                rel_tgt = 4
                c_aka = 0

            seq_tokens[seq_pos, 0] = _RAW_TO_SEQ_EV[et]
            seq_tokens[seq_pos, 1] = rel_act
            seq_tokens[seq_pos, 2] = t34
            seq_tokens[seq_pos, 3] = is_aka
            seq_tokens[seq_pos, 4] = is_tsumo_v
            seq_tokens[seq_pos, 5] = is_r_disc
            seq_tokens[seq_pos, 6] = c1 if c1 < 34 else TILE34_NONE
            seq_tokens[seq_pos, 7] = c2 if c2 < 34 else TILE34_NONE
            seq_tokens[seq_pos, 8] = c_aka
            seq_tokens[seq_pos, 9] = rel_tgt
            seq_tokens[seq_pos, 10] = min(trn, 31)
            seq_tokens[seq_pos, 11] = min(tleft, 70)
            seq_len += 1

            if i in selected_sup:
                assert selected_sup[i] == seq_pos
                sup_pos_arr[sup_k] = seq_pos
                rb, sg = sm.snapshot_board_and_global()
                sup_board[sup_k] = rb
                sup_global[sup_k] = sg
                if include_targets:
                    assert true_tehai is not None and cur_truth is not None
                    for rr, opp in enumerate(opps):
                        sh, sfl, shp, yk12, hw, rw = cur_truth[opp]
                        t_shanten[sup_k, rr] = sh
                        t_tenpai[sup_k, rr] = 1 if (sfl & SNAP_FLAG_TENPAI) else 0
                        t_furiten[sup_k, rr] = 1 if (sfl & SNAP_FLAG_FURITEN) else 0
                        if sfl & SNAP_FLAG_TENPAI:
                            t_shape[sup_k, rr] = _bitmask_to_arr(shp, N_SHAPES)
                            t_hand_waits[sup_k, rr] = _bitmask34_to_arr(hw)
                            t_ron_waits[sup_k, rr] = _bitmask34_to_arr(rw)
                            if sfl & SNAP_FLAG_HAN_VALID:
                                t_han[sup_k, rr] = (sfl >> SNAP_FLAG_HAN_SHIFT) & 0b11
                                t_yaku[sup_k, rr] = _bitmask_to_arr(yk12, N_YAKU)
                        t_hand_hold[sup_k, rr] = (true_tehai[opp] > 0).astype(np.uint8)
                        t_opp_riichi[sup_k, rr] = sm.riichi_decl[opp]
                sup_k += 1

    out: dict[str, Any] = {
        "seq_tokens": seq_tokens[:seq_len],   # (L_actual, 12) int16
        "seq_len": seq_len,
        "sup_pos": sup_pos_arr[:sup_k],       # (K,) int16
        "sup_board": sup_board[:sup_k],       # (K, 19, 34) uint8
        "sup_global": sup_global[:sup_k],     # (K, 24) float32
        "year": rec["year"],
        "game_hash": rec["game_hash"],
    }
    if include_targets:
        out["targets"] = {
            "shanten": t_shanten[:sup_k],
            "tenpai": t_tenpai[:sup_k],
            "furiten": t_furiten[:sup_k],
            "shape": t_shape[:sup_k],
            "hand_waits": t_hand_waits[:sup_k],
            "ron_waits": t_ron_waits[:sup_k],
            "han": t_han[:sup_k],
            "yaku": t_yaku[:sup_k],
            "hand_hold": t_hand_hold[:sup_k],
            "opp_riichi": t_opp_riichi[:sup_k],
        }
    return out


class TR2HandDataset(Dataset):
    """os.pread-backed random-access hand dataset across all compact binary shards.

    Each epoch can rotate `view_seat` deterministically (`(base + epoch_offset) % 4`)
    so 2 epochs cover 2 distinct non-overlapping seat perspectives per hand across
    all 15.7M hands without ever repeating the same perspective!
    """

    def __init__(
        self,
        data_dir: str,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        max_sup_steps: int = 32,
        self_hand_dropout: float = 0.10,
        epoch_seat_offset: int = 0,
        min_year: int = 0,
        max_shards: int = 0,
        max_hands: int = 0,
        fixed_view_seat: int = -1,
        seed: int = 2026,
        sup_sample_mode: str = "uniform",
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.max_seq_len = int(max_seq_len)
        self.max_sup_steps = int(max_sup_steps)
        self.self_hand_dropout = float(self_hand_dropout)
        self.epoch_seat_offset = int(epoch_seat_offset)
        self.min_year = int(min_year)
        self.fixed_view_seat = int(fixed_view_seat)
        self.seed = int(seed)
        self.sup_sample_mode = str(sup_sample_mode)

        bin_files = sorted(glob.glob(os.path.join(data_dir, "shard_*.bin")))
        if max_shards > 0:
            bin_files = bin_files[:max_shards]
        if not bin_files:
            raise FileNotFoundError(f"No shard_*.bin found in {data_dir}")

        self.bin_paths: list[str] = []
        self.offsets_list: list[np.ndarray] = []
        self.cum_hands: list[int] = [0]

        for bp in bin_files:
            ip = bp[:-4] + ".idx"
            offs = np.fromfile(ip, dtype="<u8")
            n_h = max(0, len(offs) - 1)
            if n_h == 0:
                continue
            self.bin_paths.append(bp)
            self.offsets_list.append(offs)
            self.cum_hands.append(self.cum_hands[-1] + n_h)

        self.total_raw_hands = self.cum_hands[-1]
        self.cum_arr = np.asarray(self.cum_hands, dtype=np.int64)

        # Optional year filter (for 2023-2026 modern annealing phase; uses os.pread, zero mmap)
        self.active_indices: np.ndarray | None = None
        if self.min_year > 0:
            keep = []
            for s_i, bp in enumerate(self.bin_paths):
                offs = self.offsets_list[s_i]
                base_idx = self.cum_hands[s_i]
                fd = os.open(bp, os.O_RDONLY)
                try:
                    for j in range(len(offs) - 1):
                        yr = struct.unpack_from("<H", os.pread(fd, 2, int(offs[j]) + 8), 0)[0]
                        if yr >= self.min_year:
                            keep.append(base_idx + j)
                finally:
                    os.close(fd)
            self.active_indices = np.asarray(keep, dtype=np.int64)

        if max_hands > 0:
            if self.active_indices is not None:
                self.active_indices = self.active_indices[:max_hands]
            else:
                self.active_indices = np.arange(min(max_hands, self.total_raw_hands), dtype=np.int64)

        # Lazily opened per-worker raw file descriptors (os.pread: zero mmap SIGBUS risk in WSL2)
        self._fds: list[int] | None = None

    def get_hand_lengths(self) -> np.ndarray:
        """O(1) zero-I/O per-hand byte lengths (strongly correlated with seq_len, r > 0.99)."""
        all_lens = np.concatenate(
            [(offs[1:] - offs[:-1]).astype(np.int32) for offs in self.offsets_list]
        )
        if self.active_indices is not None:
            return all_lens[self.active_indices]
        return all_lens

    def _ensure_open(self) -> None:
        if self._fds is not None:
            return
        self._fds = [os.open(bp, os.O_RDONLY) for bp in self.bin_paths]

    def __len__(self) -> int:
        return len(self.active_indices) if self.active_indices is not None else self.total_raw_hands

    def read_raw_record(self, raw_idx: int) -> dict[str, Any]:
        self._ensure_open()
        assert self._fds is not None
        s_i = int(np.searchsorted(self.cum_arr, raw_idx, side="right")) - 1
        local_i = raw_idx - int(self.cum_arr[s_i])
        offs = self.offsets_list[s_i]
        lo = int(offs[local_i])
        hi = int(offs[local_i + 1])
        buf = os.pread(self._fds[s_i], hi - lo, lo)
        return parse_hand_bytes(buf)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw_idx = int(self.active_indices[idx]) if self.active_indices is not None else int(idx)
        rec = self.read_raw_record(raw_idx)

        # Deterministic per-(hand, epoch) RNG for reproducible perspective rotation & dropout
        rng = np.random.default_rng((self.seed * 1_000_003 + raw_idx * 97 + self.epoch_seat_offset * 31337) & 0xFFFFFFFF)
        if self.fixed_view_seat >= 0:
            vs = self.fixed_view_seat % 4
        else:
            vs = (int(rec["game_hash"] + rec["kyoku_idx"]) + self.epoch_seat_offset) % 4
        hide = bool(self.self_hand_dropout > 0.0 and rng.random() < self.self_hand_dropout)
        return build_hand_sample(
            rec,
            view_seat=vs,
            max_seq_len=self.max_seq_len,
            max_sup_steps=self.max_sup_steps,
            hide_self_hand=hide,
            rng=rng,
            include_targets=True,
            sup_sample_mode=self.sup_sample_mode,
        )


def collate_tr2_hands(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length hands into packed batch tensors (zero wasted decoder compute!).

    Backbone receives padded `(B, L_max_batch, 12)` sequences;
    Decoder receives FLAT packed supervised steps `(N_sup_tot, ...)` indexed by
    `(sup_batch_idx, sup_seq_pos)` so zero padding tokens ever enter the 34-tile decoder!
    """
    B = len(batch)
    L_max = max(item["seq_len"] for item in batch)
    # Pad L_max up to multiple of 8 for optimal TensorCore / SDPA alignment
    L_pad = ((L_max + 7) // 8) * 8

    seq_tokens = np.zeros((B, L_pad, SEQ_DIM), dtype=np.int16)
    seq_tokens[:, :, 0] = SEQ_EV_PAD
    seq_tokens[:, :, 1] = 4
    seq_tokens[:, :, 2] = TILE34_NONE
    seq_tokens[:, :, 4] = 2
    seq_tokens[:, :, 6] = TILE34_NONE
    seq_tokens[:, :, 7] = TILE34_NONE
    seq_tokens[:, :, 9] = 4

    seq_lens = np.zeros(B, dtype=np.int64)
    sup_b_list = []
    sup_p_list = []
    sup_board_list = []
    sup_global_list = []

    has_targets = "targets" in batch[0]
    tgt_lists: dict[str, list[np.ndarray]] = {}
    if has_targets:
        for k in batch[0]["targets"]:
            tgt_lists[k] = []

    for b_i, item in enumerate(batch):
        L = item["seq_len"]
        seq_tokens[b_i, :L] = item["seq_tokens"]
        seq_lens[b_i] = L
        K = len(item["sup_pos"])
        if K > 0:
            sup_b_list.append(np.full(K, b_i, dtype=np.int64))
            sup_p_list.append(item["sup_pos"].astype(np.int64))
            sup_board_list.append(item["sup_board"])
            sup_global_list.append(item["sup_global"])
            if has_targets:
                for k, v in item["targets"].items():
                    tgt_lists[k].append(v)

    if sup_b_list:
        sup_batch_idx = torch.from_numpy(np.concatenate(sup_b_list, axis=0))
        sup_seq_pos = torch.from_numpy(np.concatenate(sup_p_list, axis=0))
        sup_board = torch.from_numpy(np.concatenate(sup_board_list, axis=0))
        sup_global = torch.from_numpy(np.concatenate(sup_global_list, axis=0))
    else:
        sup_batch_idx = torch.zeros(0, dtype=torch.long)
        sup_seq_pos = torch.zeros(0, dtype=torch.long)
        sup_board = torch.zeros((0, RAW_BOARD_CHANNELS, 34), dtype=torch.uint8)
        sup_global = torch.zeros((0, STEP_GLOBAL_DIM), dtype=torch.float32)

    out: dict[str, Any] = {
        "seq_tokens": torch.from_numpy(seq_tokens).long(),
        "seq_lens": torch.from_numpy(seq_lens),
        "sup_batch_idx": sup_batch_idx,
        "sup_seq_pos": sup_seq_pos,
        "sup_board": sup_board,
        "sup_global": sup_global,
    }
    if has_targets:
        if sup_b_list:
            out["targets"] = {
                k: torch.from_numpy(np.concatenate(vs, axis=0))
                for k, vs in tgt_lists.items()
            }
        else:
            out["targets"] = {}
    return out
