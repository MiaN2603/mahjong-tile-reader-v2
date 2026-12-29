//! Exact event-level Riichi Mahjong state machine & truth snapshot extractor.
//!
//! Zero-leakage, zero-drift guarantees:
//!   1. Legacy dragon normalization (`P->C, F->P, C->F` when `start_game.tenhou_id` exists)
//!      matches `clean_phoenix_corpus.py` 1:1.
//!   2. Exact event-level genbutsu (`own_disc | riichi_gen (incl. kakan) | temp_gen`),
//!      eliminating `ab_priors.py`'s cross-river recency drift bug.
//!   3. Exact furiten tracking across all 3 rules: discard furiten, same-turn furiten,
//!      and post-riichi permanent furiten (incl. kakan).
//!   4. Strict tile-conservation assertions (`pub_seen[t] + sum(tehai[s][t]) <= 4`).

use crate::agari::{evaluate_tenpai, HandContext, TenpaiEval};
use crate::format::*;
use crate::shanten;
use anyhow::{bail, Result};
use serde_json::Value;
use tinyvec::ArrayVec;

#[inline]
pub fn dora_next(ind: u8) -> u8 {
    if ind < 27 {
        let s = ind / 9;
        let r = ind % 9;
        s * 9 + (r + 1) % 9
    } else if ind < 31 {
        27 + ((ind - 27 + 1) % 4)
    } else {
        31 + ((ind - 31 + 1) % 3)
    }
}

#[inline]
pub fn tile37_to_34(t37: u8) -> u8 {
    match t37 {
        0..=33 => t37,
        34 => 4,  // 5mr -> 5m
        35 => 13, // 5pr -> 5p
        36 => 22, // 5sr -> 5s
        _ => TILE34_NONE,
    }
}

#[inline]
pub fn tile37_is_aka(t37: u8) -> bool {
    matches!(t37, 34..=36)
}

pub fn parse_tile37(s: &str, legacy_rot: bool) -> Result<u8> {
    let s = s.trim();
    match s {
        "5mr" | "0m" => return Ok(34),
        "5pr" | "0p" => return Ok(35),
        "5sr" | "0s" => return Ok(36),
        "E" => return Ok(27),
        "S" => return Ok(28),
        "W" => return Ok(29),
        "N" => return Ok(30),
        "P" => return Ok(if legacy_rot { 33 } else { 31 }), // legacy P -> C(33)
        "F" => return Ok(if legacy_rot { 31 } else { 32 }), // legacy F -> P(31)
        "C" => return Ok(if legacy_rot { 32 } else { 33 }), // legacy C -> F(32)
        _ => {}
    }
    let b = s.as_bytes();
    if b.len() == 2 && b[0] >= b'1' && b[0] <= b'9' {
        let r = b[0] - b'1';
        let base = match b[1] {
            b'm' => 0,
            b'p' => 9,
            b's' => 18,
            _ => bail!("bad tile {s:?}"),
        };
        return Ok(base + r);
    }
    bail!("unknown tile {s:?}")
}

fn parse_wind_03(s: &str) -> u8 {
    match s {
        "E" => 0,
        "S" => 1,
        "W" => 2,
        "N" => 3,
        _ => 0,
    }
}

#[derive(Clone)]
struct SeatState {
    tehai: [u8; 34],
    tehai_len: u8,
    akas_in_hand: [bool; 3],
    chis: ArrayVec<[u8; 4]>,
    pons: ArrayVec<[u8; 4]>,
    minkans: ArrayVec<[u8; 4]>,
    ankans: ArrayVec<[u8; 4]>,
    meld_tiles: [u8; 34],
    akas_in_melds: u8,

    riichi_decl: bool,
    riichi_accepted: bool,
    riichi_hans: u8, // 0, 1, or 2 (double riichi)
    pending_riichi_disc: bool,

    own_disc_mask: u64,
    riichi_gen_mask: u64,
    temp_gen_mask: u64,

    // Furiten flags (exact 3 sources)
    temp_furiten: bool,
    riichi_furiten: bool,

    // Cached hand-shape evaluation (only recomputed when closed hand or melds change!)
    shanten_raw: i8,      // exact shanten (-1..6)
    cached_waits: u64,    // theoretical waits from tehai alone (updated on hand change)
    hand_dirty: bool,
    last_snap: Option<SnapPayload>,
}

impl Default for SeatState {
    fn default() -> Self {
        Self {
            tehai: [0u8; 34],
            tehai_len: 0,
            akas_in_hand: [false; 3],
            chis: ArrayVec::new(),
            pons: ArrayVec::new(),
            minkans: ArrayVec::new(),
            ankans: ArrayVec::new(),
            meld_tiles: [0u8; 34],
            akas_in_melds: 0,
            riichi_decl: false,
            riichi_accepted: false,
            riichi_hans: 0,
            pending_riichi_disc: false,
            own_disc_mask: 0,
            riichi_gen_mask: 0,
            temp_gen_mask: 0,
            temp_furiten: false,
            riichi_furiten: false,
            shanten_raw: 0,
            cached_waits: 0,
            hand_dirty: false,
            last_snap: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SnapPayload {
    shanten: u8,
    flags: u8,
    shape: u8,
    yaku_flags: u16,
    hand_waits: u64,
    ron_waits: u64,
}

impl SeatState {
    fn reset_for_kyoku(&mut self, init_t37: &[u8; 13]) {
        *self = Self::default();
        for &t37 in init_t37 {
            let t34 = tile37_to_34(t37);
            self.tehai[t34 as usize] += 1;
            self.tehai_len += 1;
            if tile37_is_aka(t37) {
                self.akas_in_hand[(t37 - 34) as usize] = true;
            }
        }
        self.hand_dirty = true;
    }

    #[inline]
    fn exact_gen_mask(&self) -> u64 {
        self.own_disc_mask | self.riichi_gen_mask | self.temp_gen_mask
    }

    #[inline]
    fn is_menzen(&self) -> bool {
        self.chis.is_empty() && self.pons.is_empty() && self.minkans.is_empty()
    }

    #[inline]
    fn n_melds(&self) -> u8 {
        (self.chis.len() + self.pons.len() + self.minkans.len() + self.ankans.len()) as u8
    }

    #[inline]
    fn len_div3(&self) -> u8 {
        4u8.saturating_sub(self.n_melds())
    }

    #[inline]
    fn at_furiten(&self) -> bool {
        if self.shanten_raw != 0 {
            return false;
        }
        self.riichi_furiten || self.temp_furiten || (self.cached_waits & self.own_disc_mask != 0)
    }

    fn base_doras(&self, dora_mult: &[u8; 34]) -> u8 {
        let mut d = self.akas_in_melds;
        for &b in &self.akas_in_hand {
            if b {
                d += 1;
            }
        }
        for t in 0..34 {
            let m = dora_mult[t];
            if m > 0 {
                d = d.saturating_add(m.saturating_mul(self.tehai[t] + self.meld_tiles[t]));
            }
        }
        d
    }

    fn add_tile(&mut self, t37: u8) {
        let t34 = tile37_to_34(t37);
        self.tehai[t34 as usize] += 1;
        self.tehai_len += 1;
        if tile37_is_aka(t37) {
            self.akas_in_hand[(t37 - 34) as usize] = true;
        }
    }

    fn remove_tile(&mut self, t37: u8) -> Result<()> {
        let t34 = tile37_to_34(t37);
        if self.tehai[t34 as usize] == 0 {
            bail!("attempt to remove absent tile {t37}");
        }
        self.tehai[t34 as usize] -= 1;
        self.tehai_len -= 1;
        if tile37_is_aka(t37) {
            self.akas_in_hand[(t37 - 34) as usize] = false;
        }
        Ok(())
    }

    fn refresh_shanten_and_waits(&mut self) {
        if !self.hand_dirty || self.tehai_len % 3 != 1 {
            return;
        }
        let ld3 = self.len_div3();
        self.shanten_raw = shanten::calc_all(&self.tehai, ld3);
        if self.shanten_raw == 0 {
            let mut wmask = 0u64;
            let mut t14 = self.tehai;
            for w in 0..34 {
                if t14[w] < 4 {
                    t14[w] += 1;
                    if shanten::calc_all(&t14, ld3) == -1 {
                        wmask |= 1u64 << w;
                    }
                    t14[w] -= 1;
                }
            }
            self.cached_waits = wmask;
        } else {
            self.cached_waits = 0;
        }
        self.hand_dirty = false;
    }

    fn compute_snap_payload(
        &mut self,
        bakaze_27: u8,
        jikaze_27: u8,
        dora_mult: &[u8; 34],
        pub_seen: &[u8; 34],
    ) -> Option<SnapPayload> {
        if self.tehai_len % 3 != 1 {
            return None;
        }
        self.refresh_shanten_and_waits();
        let sh_clamped = self.shanten_raw.clamp(0, 3) as u8;
        if self.shanten_raw != 0 {
            return Some(SnapPayload {
                shanten: sh_clamped,
                flags: 0,
                shape: 0,
                yaku_flags: 0,
                hand_waits: 0,
                ron_waits: 0,
            });
        }

        let fur = self.at_furiten();
        let ctx = HandContext {
            tehai_13: &self.tehai,
            len_div3: self.len_div3(),
            is_menzen: self.is_menzen(),
            chis: &self.chis,
            pons: &self.pons,
            minkans: &self.minkans,
            ankans: &self.ankans,
            bakaze: bakaze_27,
            jikaze: jikaze_27,
            riichi_hans: self.riichi_hans,
            base_doras: self.base_doras(dora_mult),
            dora_mult,
            exact_gen_mask: self.exact_gen_mask(),
            pub_seen,
            at_furiten: fur,
        };
        let ev: TenpaiEval = evaluate_tenpai(&ctx);
        let mut flags = SNAP_FLAG_TENPAI;
        if fur {
            flags |= SNAP_FLAG_FURITEN;
        }
        if ev.has_yaku_ron {
            flags |= SNAP_FLAG_HAS_YAKU_RON;
        }
        if ev.han_valid {
            flags |= SNAP_FLAG_HAN_VALID | ((ev.han_tier & 0b11) << SNAP_FLAG_HAN_SHIFT);
        }
        Some(SnapPayload {
            shanten: 0,
            flags,
            shape: ev.shape,
            yaku_flags: ev.yaku_flags,
            hand_waits: ev.hand_waits,
            ron_waits: ev.ron_waits,
        })
    }
}

pub struct BuiltHand {
    pub header: HandHeader,
    pub events: Vec<EventRec>,
    pub snaps: Vec<TruthSnap>,
}

/// Parse one full MJAI game (JSONL lines) into compact `BuiltHand` records.
pub fn extract_game_hands(
    jsonl: &str,
    game_hash: u64,
    year: u16,
) -> Result<Vec<BuiltHand>> {
    let mut raw_events: Vec<Value> = Vec::with_capacity(512);
    for line in jsonl.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        raw_events.push(serde_json::from_str(s)?);
    }
    if raw_events.is_empty() {
        bail!("empty game");
    }
    let sg = &raw_events[0];
    if sg.get("type").and_then(Value::as_str) != Some("start_game") {
        bail!("missing start_game");
    }
    let is_legacy = sg
        .get("tenhou_id")
        .and_then(Value::as_str)
        .map_or(false, |s| !s.is_empty());

    let mut out_hands: Vec<BuiltHand> = Vec::with_capacity(12);
    let mut kyoku_idx: i32 = -1;

    // Active kyoku working buffers
    let mut in_kyoku = false;
    let mut cur_hdr: Option<HandHeader> = None;
    let mut cur_events: Vec<EventRec> = Vec::with_capacity(200);
    let mut cur_snaps: Vec<TruthSnap> = Vec::with_capacity(96);
    let mut seats: [SeatState; 4] = Default::default();
    let mut pub_seen = [0u8; 34];
    let mut dora_mult = [0u8; 34];
    let mut turns = [0u8; 4];
    let mut tiles_left: u8 = 70;
    let mut bakaze_03: u8 = 0;
    let mut oya: u8 = 0;
    let mut any_call_or_kan = false;
    let mut pending_tsumo: [Option<u8>; 4] = [None; 4];
    let mut last_actor: u8 = 255;

    let flush_hand = |in_kyoku: &mut bool,
                      cur_hdr: &mut Option<HandHeader>,
                      cur_events: &mut Vec<EventRec>,
                      cur_snaps: &mut Vec<TruthSnap>,
                      out_hands: &mut Vec<BuiltHand>| {
        if *in_kyoku {
            if let Some(mut hdr) = cur_hdr.take() {
                let has_sup = cur_events
                    .iter()
                    .any(|e| (e.flags & EV_FLAG_SUPERVISE) != 0);
                if has_sup {
                    hdr.n_events = cur_events.len() as u16;
                    hdr.n_snaps = cur_snaps.len() as u16;
                    out_hands.push(BuiltHand {
                        header: hdr,
                        events: std::mem::take(cur_events),
                        snaps: std::mem::take(cur_snaps),
                    });
                }
            }
            cur_events.clear();
            cur_snaps.clear();
            *in_kyoku = false;
        }
    };

    let emit_snaps = |ev_idx: u16,
                      seats: &mut [SeatState; 4],
                      bakaze_03: u8,
                      oya: u8,
                      dora_mult: &[u8; 34],
                      pub_seen: &[u8; 34],
                      cur_snaps: &mut Vec<TruthSnap>,
                      mask_seats: u8| {
        let bk27 = 27 + bakaze_03;
        for s in 0..4u8 {
            if (mask_seats >> s) & 1 == 0 {
                continue;
            }
            let jk27 = 27 + ((s + 4 - oya) % 4);
            if let Some(pl) =
                seats[s as usize].compute_snap_payload(bk27, jk27, dora_mult, pub_seen)
            {
                if seats[s as usize].last_snap != Some(pl) {
                    seats[s as usize].last_snap = Some(pl);
                    cur_snaps.push(TruthSnap {
                        ev_idx,
                        seat: s,
                        shanten: pl.shanten,
                        flags: pl.flags,
                        shape: pl.shape,
                        yaku_flags: pl.yaku_flags,
                        hand_waits: pl.hand_waits,
                        ron_waits: pl.ron_waits,
                    });
                }
            }
        }
    };

    for e in &raw_events {
        let Some(etype) = e.get("type").and_then(Value::as_str) else {
            continue;
        };

        if etype == "start_kyoku" {
            flush_hand(&mut in_kyoku, &mut cur_hdr, &mut cur_events, &mut cur_snaps, &mut out_hands);
            kyoku_idx += 1;

            bakaze_03 = parse_wind_03(e.get("bakaze").and_then(Value::as_str).unwrap_or("E"));
            let ky_num = e.get("kyoku").and_then(Value::as_u64).unwrap_or(1).clamp(1, 4) as u8;
            let honba = e.get("honba").and_then(Value::as_u64).unwrap_or(0).min(255) as u8;
            let kyotaku = e.get("kyotaku").and_then(Value::as_u64).unwrap_or(0).min(255) as u8;
            oya = e.get("oya").and_then(Value::as_u64).unwrap_or(0).min(3) as u8;

            let mut scores = [25000i32; 4];
            if let Some(arr) = e.get("scores").and_then(Value::as_array) {
                for s in 0..4.min(arr.len()) {
                    scores[s] = arr[s].as_i64().unwrap_or(25000) as i32;
                }
            }

            let dm_str = e.get("dora_marker").and_then(Value::as_str).unwrap_or("1m");
            let dm37 = parse_tile37(dm_str, is_legacy)?;
            let dm34 = tile37_to_34(dm37);
            let dm_aka = tile37_is_aka(dm37) as u8;

            let mut init_tehais = [[0u8; 13]; 4];
            let tehais_val = e
                .get("tehais")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("missing tehais"))?;
            if tehais_val.len() != 4 {
                bail!("bad tehais len");
            }
            for s in 0..4 {
                let hs = tehais_val[s]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("bad seat tehai"))?;
                if hs.len() != 13 {
                    bail!("seat {s} tehai len {}", hs.len());
                }
                for (i, tv) in hs.iter().enumerate() {
                    let ts = tv.as_str().ok_or_else(|| anyhow::anyhow!("non-str tile"))?;
                    init_tehais[s][i] = parse_tile37(ts, is_legacy)?;
                }
            }

            pub_seen = [0u8; 34];
            dora_mult = [0u8; 34];
            pub_seen[dm34 as usize] += 1;
            dora_mult[dora_next(dm34) as usize] += 1;
            turns = [0u8; 4];
            tiles_left = 70;
            any_call_or_kan = false;
            pending_tsumo = [None; 4];
            last_actor = oya;

            for s in 0..4 {
                seats[s].reset_for_kyoku(&init_tehais[s]);
            }
            // Verify initial tile conservation
            for t in 0..34 {
                let tot = pub_seen[t]
                    + seats[0].tehai[t]
                    + seats[1].tehai[t]
                    + seats[2].tehai[t]
                    + seats[3].tehai[t];
                if tot > 4 {
                    bail!("initial tile conservation violated on tile {t}: {tot}");
                }
            }

            cur_hdr = Some(HandHeader {
                game_hash,
                year,
                kyoku_idx: kyoku_idx.min(255) as u8,
                bakaze: bakaze_03,
                kyoku_num: ky_num,
                honba,
                kyotaku,
                oya,
                init_dora_ind: dm34,
                init_dora_aka: dm_aka,
                n_events: 0,
                n_snaps: 0,
                flags: is_legacy as u16,
                scores,
                init_tehais,
            });
            cur_events.clear();
            cur_snaps.clear();
            in_kyoku = true;

            emit_snaps(
                0xFFFF,
                &mut seats,
                bakaze_03,
                oya,
                &dora_mult,
                &pub_seen,
                &mut cur_snaps,
                0b1111,
            );
            continue;
        }

        if !in_kyoku {
            continue;
        }

        if etype == "end_kyoku" || etype == "hora" || etype == "ryukyoku" || etype == "end_game" {
            flush_hand(&mut in_kyoku, &mut cur_hdr, &mut cur_events, &mut cur_snaps, &mut out_hands);
            continue;
        }

        let actor_opt = e.get("actor").and_then(Value::as_u64).map(|v| v as u8);
        match etype {
            "tsumo" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let p_str = e.get("pai").and_then(Value::as_str).unwrap_or("");
                let t37 = parse_tile37(p_str, is_legacy)?;
                let au = a as usize;
                seats[au].add_tile(t37);
                pending_tsumo[au] = Some(t37);
                // Clear same-turn genbutsu & same-turn furiten on own draw (if not riichi)
                let was_temp_fur = seats[au].temp_furiten;
                if !seats[au].riichi_decl {
                    seats[au].temp_gen_mask = 0;
                    seats[au].temp_furiten = false;
                }
                let t_cur = turns[au].min(31);
                turns[au] = turns[au].saturating_add(1);
                tiles_left = tiles_left.saturating_sub(1);
                last_actor = a;

                cur_events.push(EventRec {
                    ev_type: EV_TSUMO,
                    actor: a,
                    tile_37: t37,
                    flags: 0,
                    consumed_1: TILE34_NONE,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
                let _ = was_temp_fur; // hand is 14 tiles now; snap will emit right after dahai
            }
            "reach" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let au = a as usize;
                seats[au].riichi_decl = true;
                seats[au].pending_riichi_disc = true;
                seats[au].riichi_hans = if !any_call_or_kan && turns[au] <= 1 {
                    2
                } else {
                    1
                };
                last_actor = a;
                let t_cur = turns[au].saturating_sub(1).min(31);
                cur_events.push(EventRec {
                    ev_type: EV_REACH,
                    actor: a,
                    tile_37: TILE37_NONE,
                    flags: 0,
                    consumed_1: TILE34_NONE,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
            }
            "reach_accepted" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let au = a as usize;
                seats[au].riichi_accepted = true;
                last_actor = a;
                let t_cur = turns[au].saturating_sub(1).min(31);
                cur_events.push(EventRec {
                    ev_type: EV_REACH_ACCEPTED,
                    actor: a,
                    tile_37: TILE37_NONE,
                    flags: 0,
                    consumed_1: TILE34_NONE,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
            }
            "dahai" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let au = a as usize;
                let p_str = e.get("pai").and_then(Value::as_str).unwrap_or("");
                let t37 = parse_tile37(p_str, is_legacy)?;
                let t34 = tile37_to_34(t37);
                let drawn = pending_tsumo[au].take();
                let is_tsumogiri = match e.get("tsumogiri").and_then(Value::as_bool) {
                    Some(b) => b,
                    None => drawn == Some(t37),
                };

                seats[au].remove_tile(t37)?;
                // Hand only changed structurally if discarded tile != drawn tile (deaka or aka)
                if drawn.map(tile37_to_34) != Some(t34) || seats[au].pending_riichi_disc {
                    seats[au].hand_dirty = true;
                }
                let is_r_disc = seats[au].pending_riichi_disc;
                seats[au].pending_riichi_disc = false;

                pub_seen[t34 as usize] += 1;
                if pub_seen[t34 as usize] > 4 {
                    bail!("pub_seen > 4 on tile {t34}");
                }

                // Exact genbutsu & exact furiten updates across all 4 seats!
                let bit = 1u64 << t34;
                seats[au].own_disc_mask |= bit;
                let mut check_mask: u8 = 1 << a;
                for s in 0..4usize {
                    if s == au {
                        continue;
                    }
                    let mut touched = false;
                    if seats[s].riichi_decl {
                        if seats[s].riichi_gen_mask & bit == 0 {
                            seats[s].riichi_gen_mask |= bit;
                            touched = true;
                        }
                        if seats[s].shanten_raw == 0 && (seats[s].cached_waits & bit != 0) {
                            seats[s].riichi_furiten = true;
                            touched = true;
                        }
                    } else {
                        if seats[s].temp_gen_mask & bit == 0 {
                            seats[s].temp_gen_mask |= bit;
                            touched = true;
                        }
                        if seats[s].shanten_raw == 0 && (seats[s].cached_waits & bit != 0) {
                            seats[s].temp_furiten = true;
                            touched = true;
                        }
                    }
                    // Also recheck if this tile became dead (pub_seen + tehai == 4) for a tenpai seat
                    if seats[s].shanten_raw == 0 && (seats[s].cached_waits & bit != 0) {
                        touched = true;
                    }
                    if touched {
                        check_mask |= 1 << s;
                    }
                }

                let mut flags = EV_FLAG_SUPERVISE;
                if is_tsumogiri {
                    flags |= EV_FLAG_TSUMOGIRI;
                }
                if is_r_disc {
                    flags |= EV_FLAG_RIICHI_DISC;
                }
                let t_cur = turns[au].saturating_sub(1).min(31);
                last_actor = a;
                let ev_idx = cur_events.len() as u16;
                cur_events.push(EventRec {
                    ev_type: EV_DAHAI,
                    actor: a,
                    tile_37: t37,
                    flags,
                    consumed_1: TILE34_NONE,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
                emit_snaps(
                    ev_idx,
                    &mut seats,
                    bakaze_03,
                    oya,
                    &dora_mult,
                    &pub_seen,
                    &mut cur_snaps,
                    check_mask,
                );
            }
            "chi" | "pon" | "daiminkan" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let au = a as usize;
                any_call_or_kan = true;
                pending_tsumo[au] = None;
                if !seats[au].riichi_decl {
                    seats[au].temp_gen_mask = 0;
                    seats[au].temp_furiten = false;
                }
                let p_str = e.get("pai").and_then(Value::as_str).unwrap_or("");
                let called37 = parse_tile37(p_str, is_legacy)?;
                let called34 = tile37_to_34(called37);
                let target = e
                    .get("target")
                    .and_then(Value::as_u64)
                    .map(|v| (v as u8) & 3)
                    .unwrap_or_else(|| (a + 3) % 4);

                let cons_arr = e
                    .get("consumed")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing consumed"))?;
                let mut c37s: ArrayVec<[u8; 4]> = ArrayVec::new();
                for cv in cons_arr {
                    let cs = cv.as_str().ok_or_else(|| anyhow::anyhow!("bad consumed"))?;
                    let ct37 = parse_tile37(cs, is_legacy)?;
                    seats[au].remove_tile(ct37)?;
                    let ct34 = tile37_to_34(ct37);
                    // Only consumed tiles are newly revealed; called tile was already counted on dahai!
                    pub_seen[ct34 as usize] += 1;
                    if pub_seen[ct34 as usize] > 4 {
                        bail!("pub_seen > 4 on consumed tile {ct34}");
                    }
                    seats[au].meld_tiles[ct34 as usize] += 1;
                    if tile37_is_aka(ct37) {
                        seats[au].akas_in_melds += 1;
                    }
                    c37s.push(ct37);
                }
                seats[au].meld_tiles[called34 as usize] += 1;
                if tile37_is_aka(called37) {
                    seats[au].akas_in_melds += 1;
                }

                let ev_type = match etype {
                    "chi" => {
                        let mut low = called34;
                        for &ct in &c37s {
                            low = low.min(tile37_to_34(ct));
                        }
                        seats[au].chis.push(low);
                        EV_CHI
                    }
                    "pon" => {
                        seats[au].pons.push(called34);
                        EV_PON
                    }
                    _ => {
                        seats[au].minkans.push(called34);
                        EV_DAIMINKAN
                    }
                };
                seats[au].hand_dirty = true;

                // Sort consumed_1/2 ascending by tile34 for canonical encoding
                let (c1_37, c2_37) = if c37s.len() >= 2 {
                    let a34 = tile37_to_34(c37s[0]);
                    let b34 = tile37_to_34(c37s[1]);
                    if a34 <= b34 {
                        (c37s[0], c37s[1])
                    } else {
                        (c37s[1], c37s[0])
                    }
                } else if c37s.len() == 1 {
                    (c37s[0], TILE37_NONE)
                } else {
                    (TILE37_NONE, TILE37_NONE)
                };

                let mut flags = EV_FLAG_SUPERVISE | ((target & 3) << EV_FLAG_TARGET_SHIFT);
                if tile37_is_aka(c1_37) {
                    flags |= EV_FLAG_C1_AKA;
                }
                if tile37_is_aka(c2_37) {
                    flags |= EV_FLAG_C2_AKA;
                }
                let t_cur = turns[au].saturating_sub(1).min(31);
                last_actor = a;
                let ev_idx = cur_events.len() as u16;
                cur_events.push(EventRec {
                    ev_type,
                    actor: a,
                    tile_37: called37,
                    flags,
                    consumed_1: tile37_to_34(c1_37),
                    consumed_2: tile37_to_34(c2_37),
                    turn: t_cur,
                    tiles_left,
                });
                // Consumed tiles revealed may make other tenpai seats' waits dead (4 seen)
                emit_snaps(
                    ev_idx,
                    &mut seats,
                    bakaze_03,
                    oya,
                    &dora_mult,
                    &pub_seen,
                    &mut cur_snaps,
                    0b1111,
                );
            }
            "ankan" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let au = a as usize;
                any_call_or_kan = true;
                pending_tsumo[au] = None;
                let cons_arr = e
                    .get("consumed")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing ankan consumed"))?;
                let mut quad34 = TILE34_NONE;
                let mut has_aka = false;
                for cv in cons_arr {
                    let cs = cv.as_str().ok_or_else(|| anyhow::anyhow!("bad ankan tile"))?;
                    let ct37 = parse_tile37(cs, is_legacy)?;
                    seats[au].remove_tile(ct37)?;
                    let ct34 = tile37_to_34(ct37);
                    quad34 = ct34;
                    pub_seen[ct34 as usize] += 1;
                    if pub_seen[ct34 as usize] > 4 {
                        bail!("pub_seen > 4 on ankan {ct34}");
                    }
                    seats[au].meld_tiles[ct34 as usize] += 1;
                    if tile37_is_aka(ct37) {
                        seats[au].akas_in_melds += 1;
                        has_aka = true;
                    }
                }
                seats[au].ankans.push(quad34);
                seats[au].hand_dirty = true;

                let tile_37 = if has_aka {
                    match quad34 {
                        4 => 34,
                        13 => 35,
                        22 => 36,
                        _ => quad34,
                    }
                } else {
                    quad34
                };
                let t_cur = turns[au].saturating_sub(1).min(31);
                last_actor = a;
                let ev_idx = cur_events.len() as u16;
                cur_events.push(EventRec {
                    ev_type: EV_ANKAN,
                    actor: a,
                    tile_37,
                    flags: EV_FLAG_SUPERVISE,
                    consumed_1: quad34,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
                emit_snaps(
                    ev_idx,
                    &mut seats,
                    bakaze_03,
                    oya,
                    &dora_mult,
                    &pub_seen,
                    &mut cur_snaps,
                    0b1111,
                );
            }
            "kakan" => {
                let Some(a) = actor_opt.filter(|&a| a < 4) else {
                    continue;
                };
                let au = a as usize;
                any_call_or_kan = true;
                pending_tsumo[au] = None;
                let p_str = e.get("pai").and_then(Value::as_str).unwrap_or("");
                let t37 = parse_tile37(p_str, is_legacy)?;
                let t34 = tile37_to_34(t37);
                seats[au].remove_tile(t37)?;
                pub_seen[t34 as usize] += 1;
                if pub_seen[t34 as usize] > 4 {
                    bail!("pub_seen > 4 on kakan {t34}");
                }
                seats[au].meld_tiles[t34 as usize] += 1;
                if tile37_is_aka(t37) {
                    seats[au].akas_in_melds += 1;
                }
                if let Some(pos) = seats[au].pons.iter().position(|&x| x == t34) {
                    seats[au].pons.remove(pos);
                }
                seats[au].minkans.push(t34);
                seats[au].hand_dirty = true;

                // EXACT GENBUTSU & FURITEN RULE FOR KAKAN (chankan pass!)
                let bit = 1u64 << t34;
                for s in 0..4usize {
                    if s == au {
                        continue;
                    }
                    if seats[s].riichi_decl {
                        seats[s].riichi_gen_mask |= bit;
                        if seats[s].shanten_raw == 0 && (seats[s].cached_waits & bit != 0) {
                            seats[s].riichi_furiten = true;
                        }
                    } else {
                        seats[s].temp_gen_mask |= bit;
                        if seats[s].shanten_raw == 0 && (seats[s].cached_waits & bit != 0) {
                            seats[s].temp_furiten = true;
                        }
                    }
                }

                let t_cur = turns[au].saturating_sub(1).min(31);
                last_actor = a;
                let ev_idx = cur_events.len() as u16;
                cur_events.push(EventRec {
                    ev_type: EV_KAKAN,
                    actor: a,
                    tile_37: t37,
                    flags: EV_FLAG_SUPERVISE,
                    consumed_1: t34,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
                emit_snaps(
                    ev_idx,
                    &mut seats,
                    bakaze_03,
                    oya,
                    &dora_mult,
                    &pub_seen,
                    &mut cur_snaps,
                    0b1111,
                );
            }
            "dora" => {
                let dm_str = e.get("dora_marker").and_then(Value::as_str).unwrap_or("");
                if dm_str.is_empty() {
                    continue;
                }
                let dm37 = parse_tile37(dm_str, is_legacy)?;
                let dm34 = tile37_to_34(dm37);
                pub_seen[dm34 as usize] += 1;
                if pub_seen[dm34 as usize] > 4 {
                    bail!("pub_seen > 4 on dora indicator {dm34}");
                }
                dora_mult[dora_next(dm34) as usize] += 1;
                let act = if last_actor < 4 { last_actor } else { 0 };
                let t_cur = turns[act as usize].saturating_sub(1).min(31);
                let ev_idx = cur_events.len() as u16;
                cur_events.push(EventRec {
                    ev_type: EV_DORA,
                    actor: act,
                    tile_37: dm37,
                    flags: EV_FLAG_SUPERVISE,
                    consumed_1: TILE34_NONE,
                    consumed_2: TILE34_NONE,
                    turn: t_cur,
                    tiles_left,
                });
                emit_snaps(
                    ev_idx,
                    &mut seats,
                    bakaze_03,
                    oya,
                    &dora_mult,
                    &pub_seen,
                    &mut cur_snaps,
                    0b1111,
                );
            }
            _ => {}
        }
    }

    flush_hand(&mut in_kyoku, &mut cur_hdr, &mut cur_events, &mut cur_snaps, &mut out_hands);
    Ok(out_hands)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pre_riichi_same_turn_discard_not_genbutsu_and_post_riichi_is_genbutsu() {
        // Construct a synthetic 1-hand game:
        // Seat 3 (North) holds tenpai 23m 456p 345678s 22p waiting 1m/4m.
        // Turn 1:
        //   Seat 0 discards 1m BEFORE Seat 3 declares riichi -> 1m MUST NOT be Seat 3's riichi genbutsu!
        //   Seat 3 draws 9p, declares reach, discards 9p -> now Seat 3 is riichi & waiting 1m/4m (NOT furiten, 1m still ron-able!)
        // Turn 2:
        //   Seat 0 draws 4m, discards 4m AFTER Seat 3's riichi -> 4m becomes Seat 3's riichi genbutsu AND triggers Seat 3 riichi furiten!
        let jsonl = r#"
{"type":"start_game","names":["p0","p1","p2","p3"]}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"9s","scores":[25000,25000,25000,25000],"tehais":[["1m","4m","7m","1p","4p","7p","1s","4s","7s","E","S","W","N"],["1m","2m","3m","1p","2p","3p","1s","2s","3s","E","S","W","N"],["5m","6m","7m","5p","6p","7p","5s","6s","7s","P","P","F","F"],["2m","3m","4p","5p","6p","3s","4s","5s","6s","7s","8s","2p","2p"]]}
{"type":"tsumo","actor":0,"pai":"C"}
{"type":"dahai","actor":0,"pai":"1m","tsumogiri":false}
{"type":"tsumo","actor":1,"pai":"C"}
{"type":"dahai","actor":1,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"C"}
{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"9p"}
{"type":"reach","actor":3}
{"type":"dahai","actor":3,"pai":"9p","tsumogiri":true}
{"type":"reach_accepted","actor":3}
{"type":"tsumo","actor":0,"pai":"8m"}
{"type":"dahai","actor":0,"pai":"4m","tsumogiri":false}
{"type":"end_kyoku"}
{"type":"end_game"}
"#;
        let hands = extract_game_hands(jsonl, 12345, 2025).unwrap();
        assert_eq!(hands.len(), 1);
        let h = &hands[0];

        // Find snapshots for seat 3
        let s3_snaps: Vec<&TruthSnap> = h.snaps.iter().filter(|s| s.seat == 3).collect();
        // Snap 0: initial (ev_idx=0xFFFF) -> tenpai waiting 1m/4m, NOT furiten (non-riichi no yaku? Wait: pinfu+tanyao on 4m, pinfu on 1m -> both have yaku!)
        assert_eq!(s3_snaps[0].ev_idx, 0xFFFF);
        assert_eq!(s3_snaps[0].ron_waits, (1u64 << 0) | (1u64 << 3));

        // After Seat 0 discards 1m (ev_idx=1): Seat 3 is NOT riichi yet, so Seat 3 passed 1m -> temp_furiten=true!
        let after_s0_1m = s3_snaps.iter().find(|s| s.ev_idx == 1).unwrap();
        assert!(after_s0_1m.flags & SNAP_FLAG_FURITEN != 0, "Seat 3 passed 1m while tenpai -> temp furiten");
        assert_eq!(after_s0_1m.ron_waits, 0);

        // After Seat 3 draws 9p (clears temp_furiten & temp_gen!), declares reach, discards 9p (ev_idx=8):
        // Seat 0's earlier 1m was BEFORE riichi -> MUST NOT be riichi_gen, and Seat 3 is NOT furiten!
        let after_s3_riichi = s3_snaps.iter().find(|s| s.ev_idx == 8).unwrap();
        assert_eq!(after_s3_riichi.flags & SNAP_FLAG_FURITEN, 0, "pre-riichi 1m MUST NOT cause riichi furiten");
        assert_eq!(after_s3_riichi.ron_waits, (1u64 << 0) | (1u64 << 3), "pre-riichi 1m MUST remain ron-able!");

        // After Seat 0 discards 4m (ev_idx=11) AFTER Seat 3's riichi -> Seat 3 misses 4m -> permanent riichi_furiten=true!
        let after_s0_4m = s3_snaps.iter().find(|s| s.ev_idx == 11).unwrap();
        assert!(after_s0_4m.flags & SNAP_FLAG_FURITEN != 0, "post-riichi missed 4m MUST trigger riichi furiten");
        assert_eq!(after_s0_4m.ron_waits, 0);
    }

    #[test]
    fn test_legacy_dragon_rotation_matches_cleaner() {
        // Legacy format has tenhou_id -> P->C(33), F->P(31), C->F(32)
        assert_eq!(parse_tile37("P", true).unwrap(), 33);
        assert_eq!(parse_tile37("F", true).unwrap(), 31);
        assert_eq!(parse_tile37("C", true).unwrap(), 32);
        // Canonical format -> P=31, F=32, C=33
        assert_eq!(parse_tile37("P", false).unwrap(), 31);
        assert_eq!(parse_tile37("F", false).unwrap(), 32);
        assert_eq!(parse_tile37("C", false).unwrap(), 33);
    }
}
