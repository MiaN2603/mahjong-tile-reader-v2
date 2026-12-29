//! Exact agari decomposition, yaku bitmask, han/fu calculation, and wait-shape classifier.
//!
//! Uses Yamaoka's exact `agari.bin.gz` lookup table (identical to libriichi) so every
//! closed-hand mentsu decomposition is enumerated without heuristic approximations.

use crate::format::*;
use crate::shanten;
use boomphf::hashmap::BoomHashMap;
use byteorder::{LittleEndian, ReadBytesExt};
use flate2::read::GzDecoder;
use std::cmp::Ordering;
use std::iter;
use std::sync::LazyLock;
use tinyvec::ArrayVec;

const AGARI_TABLE_SIZE: usize = 9_362;

static AGARI_TABLE: LazyLock<BoomHashMap<u32, ArrayVec<[Div; 4]>>> = LazyLock::new(|| {
    let mut raw = GzDecoder::new(include_bytes!("data/agari.bin.gz").as_slice());
    let (keys, values): (Vec<_>, Vec<_>) = (0..AGARI_TABLE_SIZE)
        .map(|_| {
            let key = raw.read_u32::<LittleEndian>().unwrap();
            let v_size = raw.read_u8().unwrap();
            let value: ArrayVec<[Div; 4]> = (0..v_size)
                .map(|_| raw.read_u32::<LittleEndian>().unwrap())
                .map(Div::from)
                .collect();
            (key, value)
        })
        .unzip();
    BoomHashMap::new(keys, values)
});

pub fn ensure_init() {
    assert_eq!(AGARI_TABLE.len(), AGARI_TABLE_SIZE);
}

#[derive(Debug, Default, Clone, Copy)]
struct Div {
    pair_idx: u8,
    kotsu_idxs: ArrayVec<[u8; 4]>,
    shuntsu_idxs: ArrayVec<[u8; 4]>,
    has_chitoi: bool,
    has_chuuren: bool,
    has_ittsuu: bool,
    has_ryanpeikou: bool,
    has_ipeikou: bool,
}

impl From<u32> for Div {
    fn from(v: u32) -> Self {
        let pair_idx = ((v >> 6) & 0b1111) as u8;
        let kotsu_count = v & 0b111;
        let kotsu_idxs = (0..kotsu_count)
            .map(|i| ((v >> (10 + i * 4)) & 0b1111) as u8)
            .collect();
        let shuntsu_count = (v >> 3) & 0b111;
        let shuntsu_idxs = (kotsu_count..kotsu_count + shuntsu_count)
            .map(|i| ((v >> (10 + i * 4)) & 0b1111) as u8)
            .collect();
        Self {
            pair_idx,
            kotsu_idxs,
            shuntsu_idxs,
            has_chitoi: (v >> 26) & 1 == 1,
            has_chuuren: (v >> 27) & 1 == 1,
            has_ittsuu: (v >> 28) & 1 == 1,
            has_ryanpeikou: (v >> 29) & 1 == 1,
            has_ipeikou: (v >> 30) & 1 == 1,
        }
    }
}

#[inline]
fn is_yaochu(t: u8) -> bool {
    t >= 27 || (t % 9 == 0) || (t % 9 == 8)
}

#[inline]
fn is_dragon(t: u8) -> bool {
    t >= 31 && t <= 33
}

#[inline]
fn is_wind(t: u8) -> bool {
    t >= 27 && t <= 30
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct RonEval {
    pub is_yakuman: bool,
    pub han: u8,         // total han incl. riichi + doras (13 for yakuman)
    pub fu: u8,          // 0 if han >= 5 or yakuman
    pub yaku_flags: u16, // 12-bit core yaku mask (without MANGAN_PLUS yet)
}

impl Ord for RonEval {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_yakuman, other.is_yakuman) {
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => self.han.cmp(&other.han).then_with(|| self.fu.cmp(&other.fu)),
        }
    }
}

impl PartialOrd for RonEval {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct HandContext<'a> {
    pub tehai_13: &'a [u8; 34], // 3n+1 tiles
    pub len_div3: u8,           // 4 - total melds
    pub is_menzen: bool,
    pub chis: &'a [u8],         // lowest tile of each chi (0..24)
    pub pons: &'a [u8],
    pub minkans: &'a [u8],
    pub ankans: &'a [u8],
    pub bakaze: u8,             // 27..30
    pub jikaze: u8,             // 27..30
    pub riichi_hans: u8,        // 0, 1 (riichi), or 2 (double riichi)
    pub base_doras: u8,         // dora in hand + melds + aka in hand + melds
    pub dora_mult: &'a [u8; 34],
    pub exact_gen_mask: u64,
    pub pub_seen: &'a [u8; 34],
    pub at_furiten: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TenpaiEval {
    pub hand_waits: u64,
    pub ron_waits: u64,
    pub shape: u8,
    pub yaku_flags: u16,
    pub has_yaku_ron: bool,
    pub han_valid: bool,
    pub han_tier: u8, // 0..3
}

fn get_tile14_and_key(tiles: &[u8; 34]) -> ([u8; 14], u32) {
    let mut tile14 = [0u8; 14];
    let mut out_idx = 0usize;
    let mut key = 0u32;
    let mut bit_idx: i32 = -1;
    let mut prev_in_hand = false;

    for kind in 0..3 {
        for num in 0..9 {
            let c = tiles[kind * 9 + num];
            if c > 0 {
                prev_in_hand = true;
                tile14[out_idx] = (kind * 9 + num) as u8;
                out_idx += 1;
                bit_idx += 1;
                match c {
                    2 => {
                        key |= 0b11 << bit_idx;
                        bit_idx += 2;
                    }
                    3 => {
                        key |= 0b1111 << bit_idx;
                        bit_idx += 4;
                    }
                    4 => {
                        key |= 0b11_1111 << bit_idx;
                        bit_idx += 6;
                    }
                    _ => {}
                }
            } else if prev_in_hand {
                prev_in_hand = false;
                key |= 0b1 << bit_idx;
                bit_idx += 1;
            }
        }
        if prev_in_hand {
            prev_in_hand = false;
            key |= 0b1 << bit_idx;
            bit_idx += 1;
        }
    }

    for tile_id in 27..34 {
        let c = tiles[tile_id];
        if c > 0 {
            tile14[out_idx] = tile_id as u8;
            out_idx += 1;
            bit_idx += 1;
            match c {
                2 => {
                    key |= 0b11 << bit_idx;
                    bit_idx += 2;
                }
                3 => {
                    key |= 0b1111 << bit_idx;
                    bit_idx += 4;
                }
                4 => {
                    key |= 0b11_1111 << bit_idx;
                    bit_idx += 6;
                }
                _ => {}
            }
            key |= 0b1 << bit_idx;
            bit_idx += 1;
        }
    }

    (tile14, key)
}

fn eval_div_ron(
    ctx: &HandContext<'_>,
    tile14: &[u8; 14],
    div: &Div,
    w: u8,
    doras_with_w: u8,
) -> (u8, Option<RonEval>) {
    // 1) Exact wait shape for this decomposition on winning tile `w`
    let pair_tile = tile14[div.pair_idx as usize];
    let mut menzen_kotsu: ArrayVec<[u8; 4]> = ArrayVec::new();
    for &idx in &div.kotsu_idxs {
        menzen_kotsu.push(tile14[idx as usize]);
    }
    let mut menzen_shuntsu: ArrayVec<[u8; 4]> = ArrayVec::new();
    for &idx in &div.shuntsu_idxs {
        menzen_shuntsu.push(tile14[idx as usize]);
    }

    let mut shape = 0u8;
    if div.has_chitoi {
        shape |= SHAPE_CHIITOI;
    } else {
        if pair_tile == w {
            shape |= SHAPE_TANKI;
        }
        if menzen_kotsu.contains(&w) {
            shape |= SHAPE_SHANPON;
        }
        if w < 27 {
            for &s in &menzen_shuntsu {
                if s / 9 == w / 9 && w >= s && w <= s + 2 {
                    let r = s % 9;
                    if w == s + 1 {
                        shape |= SHAPE_KANCHAN;
                    } else if (r == 0 && w == s + 2) || (r == 6 && w == s) {
                        shape |= SHAPE_PENCHAN;
                    } else {
                        shape |= SHAPE_RYANMEN;
                    }
                }
            }
        }
    }

    // 2) Exact yaku & fu calculation (ron)
    let winning_tile_makes_minkou = if !menzen_kotsu.contains(&w) {
        false
    } else if w >= 27 {
        true
    } else {
        let kind = w / 9;
        let num = w % 9;
        let low = kind * 9 + num.saturating_sub(2);
        let high = kind * 9 + num.min(6);
        !(low..=high).any(|t| menzen_shuntsu.contains(&t))
    };

    let mut han = 0u8;
    let mut yakuman = 0u8;
    let mut yflags = 0u16;

    let has_pinfu = ctx.is_menzen
        && !div.has_chitoi
        && menzen_shuntsu.len() == 4
        && !is_dragon(pair_tile)
        && pair_tile != ctx.bakaze
        && pair_tile != ctx.jikaze
        && menzen_shuntsu.iter().any(|&s| {
            let num = s % 9 + 1;
            (num <= 6 && s == w) || (num >= 2 && s + 2 == w)
        });
    if has_pinfu {
        han += 1;
        yflags |= YAKU_PINFU;
    }
    if div.has_chitoi {
        han += 2;
        yflags |= YAKU_CHIITOI;
    }
    if div.has_ryanpeikou {
        han += 3;
        yflags |= YAKU_IPEIKOU_SANANKOU;
    }
    if div.has_chuuren {
        yakuman += 1;
        yflags |= YAKU_CHINITSU;
    }

    let all_kotsu_kantsu = || {
        menzen_kotsu
            .iter()
            .chain(ctx.pons.iter())
            .chain(ctx.minkans.iter())
            .chain(ctx.ankans.iter())
            .copied()
    };
    let all_shuntsu = || menzen_shuntsu.iter().chain(ctx.chis.iter()).copied();

    // Tanyao
    let has_tanyao = if div.has_chitoi {
        tile14.iter().take(7).all(|&t| !is_yaochu(t))
    } else {
        all_shuntsu().all(|s| {
            let n = s % 9;
            n > 0 && n < 6
        }) && all_kotsu_kantsu()
            .chain(iter::once(pair_tile))
            .all(|k| !is_yaochu(k))
    };
    if has_tanyao {
        han += 1;
        yflags |= YAKU_TANYAO;
    }

    // Toitoi
    let has_toitoi = !div.has_chitoi && menzen_shuntsu.is_empty() && ctx.chis.is_empty();
    if has_toitoi {
        han += 2;
        yflags |= YAKU_TOITOI;
    }

    // Flush / Tsuuiisou
    let mut isou_kind: Option<u8> = None;
    let mut has_jihai = false;
    let mut is_flush = true;
    let mut check_flush = |m: u8| {
        let kind = m / 9;
        if kind >= 3 {
            has_jihai = true;
        } else if let Some(prev) = isou_kind {
            if prev != kind {
                is_flush = false;
            }
        } else {
            isou_kind = Some(kind);
        }
    };
    if div.has_chitoi {
        for &t in tile14.iter().take(7) {
            check_flush(t);
        }
    } else {
        for m in all_kotsu_kantsu()
            .chain(all_shuntsu())
            .chain(iter::once(pair_tile))
        {
            check_flush(m);
        }
    }
    if isou_kind.is_none() {
        yakuman += 1;
        yflags |= YAKU_HONITSU;
    } else if is_flush {
        if has_jihai {
            han += 2 + ctx.is_menzen as u8;
            yflags |= YAKU_HONITSU;
        } else {
            han += 5 + ctx.is_menzen as u8;
            yflags |= YAKU_CHINITSU;
        }
    }

    if !div.has_chitoi {
        // Ipeikou
        if div.has_ipeikou {
            han += 1;
            yflags |= YAKU_IPEIKOU_SANANKOU;
        } else if !ctx.ankans.is_empty() && ctx.is_menzen && menzen_shuntsu.len() >= 2 {
            let mut marks = [0u8; 3];
            let mut has_ip = false;
            for &t in &menzen_shuntsu {
                let k = (t / 9) as usize;
                let n = t % 9;
                if (marks[k] >> n) & 1 == 1 {
                    has_ip = true;
                    break;
                }
                marks[k] |= 1 << n;
            }
            if has_ip {
                han += 1;
                yflags |= YAKU_IPEIKOU_SANANKOU;
            }
        }

        // Ittsuu
        let mut ittsuu_han = 0u8;
        if ctx.is_menzen && div.has_ittsuu {
            ittsuu_han = 2;
        } else if ctx.chis.is_empty() && div.has_ittsuu {
            ittsuu_han = 1;
        } else if menzen_shuntsu.len() + ctx.chis.len() >= 3 {
            let mut kinds = [0u8; 3];
            for s in all_shuntsu() {
                let k = (s / 9) as usize;
                match s % 9 {
                    0 => kinds[k] |= 0b001,
                    3 => kinds[k] |= 0b010,
                    6 => kinds[k] |= 0b100,
                    _ => {}
                }
            }
            if kinds.contains(&0b111) {
                ittsuu_han = 1;
            }
        }
        if ittsuu_han > 0 {
            han += ittsuu_han;
            yflags |= YAKU_SANSHOKU_ITTSU;
        }

        // Sanshoku doujun / doukou
        let mut s_cnt = [0u8; 9];
        for s in all_shuntsu() {
            s_cnt[(s % 9) as usize] |= 1 << (s / 9);
        }
        if s_cnt.contains(&0b111) {
            han += if ctx.is_menzen { 2 } else { 1 };
            yflags |= YAKU_SANSHOKU_ITTSU;
        } else {
            let mut k_cnt = [0u8; 9];
            for k in all_kotsu_kantsu() {
                if k < 27 {
                    k_cnt[(k % 9) as usize] |= 1 << (k / 9);
                }
            }
            if k_cnt.contains(&0b111) {
                han += 2;
                yflags |= YAKU_SANSHOKU_ITTSU;
            }
        }

        // Sanankou / Suuankou
        let ankous = ctx.ankans.len() + menzen_kotsu.len() - winning_tile_makes_minkou as usize;
        match ankous {
            4 => {
                yakuman += 1;
                yflags |= YAKU_IPEIKOU_SANANKOU;
            }
            3 => {
                han += 2;
                yflags |= YAKU_IPEIKOU_SANANKOU;
            }
            _ => {}
        }

        // Sankantsu / Suukantsu
        match ctx.ankans.len() + ctx.minkans.len() {
            4 => yakuman += 1,
            3 => han += 2,
            _ => {}
        }

        // Ryuuiisou
        let has_ryu = all_kotsu_kantsu()
            .chain(iter::once(pair_tile))
            .all(|k| matches!(k, 19 | 20 | 21 | 23 | 25 | 32))
            && all_shuntsu().all(|s| s == 19);
        if has_ryu {
            yakuman += 1;
            yflags |= YAKU_HONITSU;
        }

        // Yakuhai + Sangen + Suushi
        if !has_tanyao {
            let mut jih = [false; 7];
            for k in all_kotsu_kantsu() {
                if k >= 27 {
                    jih[(k - 27) as usize] = true;
                }
            }
            let mut yh = 0u8;
            if ctx.bakaze >= 27 && jih[(ctx.bakaze - 27) as usize] {
                yh += 1;
            }
            if ctx.jikaze >= 27 && jih[(ctx.jikaze - 27) as usize] {
                yh += 1;
            }
            let dragons = (4..7).filter(|&i| jih[i]).count() as u8;
            yh += dragons;
            if yh > 0 {
                han += yh;
                yflags |= YAKU_YAKUHAI;
            }
            if dragons == 3 {
                yakuman += 1;
            } else if dragons == 2 && is_dragon(pair_tile) {
                han += 2;
                yflags |= YAKU_YAKUHAI;
            }
            let winds = (0..4).filter(|&i| jih[i]).count();
            if winds == 4 || (winds == 3 && is_wind(pair_tile)) {
                yakuman += 1;
            }
        }
    }

    // Chanta / Junchan / Honroutou / Chinroutou
    if !has_tanyao {
        let mut has_j = false;
        let mut all_yc = true;
        let mut check_yc = |k: u8| {
            if k >= 27 {
                has_j = true;
            } else if k % 9 != 0 && k % 9 != 8 {
                all_yc = false;
            }
        };
        if div.has_chitoi {
            for &t in tile14.iter().take(7) {
                check_yc(t);
            }
        } else {
            for k in all_kotsu_kantsu().chain(iter::once(pair_tile)) {
                check_yc(k);
            }
        }
        if all_yc {
            if div.has_chitoi || has_toitoi {
                if has_j {
                    han += 2;
                    yflags |= YAKU_CHANTA_HONROU;
                } else {
                    yakuman += 1;
                    yflags |= YAKU_CHANTA_HONROU;
                }
            } else if all_shuntsu().all(|s| s % 9 == 0 || s % 9 == 6) {
                han += (if has_j { 1 } else { 2 }) + ctx.is_menzen as u8;
                yflags |= YAKU_CHANTA_HONROU;
            }
        }
    }

    // Must have at least 1 yaku (hand yaku or riichi)
    let has_any_yaku = yakuman > 0 || han > 0 || ctx.riichi_hans > 0;
    if !has_any_yaku {
        return (shape, None);
    }

    if ctx.riichi_hans > 0 {
        yflags |= YAKU_RIICHI;
    }

    if yakuman > 0 {
        return (
            shape,
            Some(RonEval {
                is_yakuman: true,
                han: 13,
                fu: 0,
                yaku_flags: yflags,
            }),
        );
    }

    let total_han = han.saturating_add(ctx.riichi_hans).saturating_add(doras_with_w);
    let fu = if total_han >= 5 {
        0
    } else if div.has_chitoi {
        25
    } else {
        calc_ron_fu(
            ctx,
            pair_tile,
            &menzen_kotsu,
            &menzen_shuntsu,
            w,
            winning_tile_makes_minkou,
            has_pinfu,
        )
    };

    (
        shape,
        Some(RonEval {
            is_yakuman: false,
            han: total_han,
            fu,
            yaku_flags: yflags,
        }),
    )
}

fn calc_ron_fu(
    ctx: &HandContext<'_>,
    pair_tile: u8,
    menzen_kotsu: &[u8],
    menzen_shuntsu: &[u8],
    w: u8,
    winning_tile_makes_minkou: bool,
    has_pinfu: bool,
) -> u8 {
    let mut fu = 20u8;
    for &t in menzen_kotsu {
        let is_minkou = winning_tile_makes_minkou && t == w;
        fu += match (is_minkou, is_yaochu(t)) {
            (false, true) => 8,
            (false, false) | (true, true) => 4,
            (true, false) => 2,
        };
    }
    for &t in ctx.pons {
        fu += if is_yaochu(t) { 4 } else { 2 };
    }
    for &t in ctx.ankans {
        fu += if is_yaochu(t) { 32 } else { 16 };
    }
    for &t in ctx.minkans {
        fu += if is_yaochu(t) { 16 } else { 8 };
    }
    if is_dragon(pair_tile) {
        fu += 2;
    } else {
        if pair_tile == ctx.bakaze {
            fu += 2;
        }
        if pair_tile == ctx.jikaze {
            fu += 2;
        }
    }
    if fu == 20 {
        return if !ctx.is_menzen {
            30
        } else if has_pinfu {
            30
        } else {
            40
        };
    }
    if ctx.is_menzen {
        fu += 10;
    }
    if !winning_tile_makes_minkou {
        if pair_tile == w {
            fu += 2;
        } else {
            let kp = menzen_shuntsu.iter().any(|&s| {
                s + 1 == w || (s % 9 == 0 && s + 2 == w) || (s % 9 == 6 && s == w)
            });
            if kp {
                fu += 2;
            }
        }
    }
    ((fu - 1) / 10 + 1) * 10
}

#[inline]
fn is_mangan_plus(ev: &RonEval) -> bool {
    ev.is_yakuman
        || ev.han >= 5
        || (ev.han == 4 && ev.fu >= 40)
        || (ev.han == 3 && ev.fu >= 70)
}

#[inline]
fn han_to_tier(han_rounded: u8) -> u8 {
    if han_rounded <= 2 {
        0
    } else if han_rounded == 3 {
        1
    } else if han_rounded <= 5 {
        2
    } else {
        3
    }
}

/// Evaluate all theoretical waits, ron-able yaku waits, exact wait shapes,
/// core yaku flags, and live-copy weighted expected han tier for a tenpai hand.
pub fn evaluate_tenpai(ctx: &HandContext<'_>) -> TenpaiEval {
    let mut out = TenpaiEval::default();
    let mut t14 = *ctx.tehai_13;

    // Accumulate live-copy weighted han across ron-able waits (fallback: all yaku waits if furiten)
    let mut ron_han_num: u32 = 0;
    let mut ron_han_den: u32 = 0;
    let mut any_han_num: u32 = 0;
    let mut any_han_den: u32 = 0;

    for w in 0u8..34 {
        if t14[w as usize] >= 4 {
            continue;
        }
        t14[w as usize] += 1;
        let is_agari = shanten::calc_all(&t14, ctx.len_div3) == -1;
        if !is_agari {
            t14[w as usize] -= 1;
            continue;
        }

        out.hand_waits |= 1u64 << w;

        // Kokushi special case
        let mut best_ron: Option<RonEval> = None;
        if ctx.is_menzen && shanten::calc_kokushi(&t14) == -1 {
            out.shape |= SHAPE_TANKI;
            let mut yf = 0u16;
            if ctx.riichi_hans > 0 {
                yf |= YAKU_RIICHI;
            }
            best_ron = Some(RonEval {
                is_yakuman: true,
                han: 13,
                fu: 0,
                yaku_flags: yf,
            });
        }

        let doras_with_w = ctx.base_doras.saturating_add(ctx.dora_mult[w as usize]);
        let (tile14, key) = get_tile14_and_key(&t14);
        if let Some(divs) = AGARI_TABLE.get(&key) {
            for div in divs {
                let (sh_bits, ron_opt) = eval_div_ron(ctx, &tile14, div, w, doras_with_w);
                out.shape |= sh_bits;
                if let Some(re) = ron_opt {
                    if best_ron.map_or(true, |cur| re > cur) {
                        best_ron = Some(re);
                    }
                }
            }
        }

        t14[w as usize] -= 1;

        if let Some(re) = best_ron {
            out.has_yaku_ron = true;
            out.yaku_flags |= re.yaku_flags;
            if is_mangan_plus(&re) {
                out.yaku_flags |= YAKU_MANGAN_PLUS;
            }

            let seen_by_opp_and_pub = ctx.pub_seen[w as usize].saturating_add(ctx.tehai_13[w as usize]);
            let live_rem = 4u8.saturating_sub(seen_by_opp_and_pub) as u32;
            let wt = live_rem.max(1);
            any_han_num += (re.han as u32) * wt;
            any_han_den += wt;

            let is_gen = ((ctx.exact_gen_mask >> w) & 1) != 0;
            if !ctx.at_furiten && !is_gen && seen_by_opp_and_pub < 4 {
                out.ron_waits |= 1u64 << w;
                ron_han_num += (re.han as u32) * live_rem;
                ron_han_den += live_rem;
            }
        }
    }

    if out.hand_waits.count_ones() >= 3 {
        out.shape |= SHAPE_MULTI3;
    }

    if ron_han_den > 0 {
        let avg = ((ron_han_num + ron_han_den / 2) / ron_han_den).min(255) as u8;
        out.han_valid = true;
        out.han_tier = han_to_tier(avg);
    } else if any_han_den > 0 {
        let avg = ((any_han_num + any_han_den / 2) / any_han_den).min(255) as u8;
        out.han_valid = true;
        out.han_tier = han_to_tier(avg);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_hand(s: &str) -> [u8; 34] {
        let mut h = [0u8; 34];
        let mut nums = Vec::new();
        for ch in s.chars() {
            if let Some(d) = ch.to_digit(10) {
                nums.push((d as usize) - 1);
            } else {
                let base = match ch {
                    'm' => 0,
                    'p' => 9,
                    's' => 18,
                    'z' => 27,
                    _ => continue,
                };
                for &n in &nums {
                    h[base + n] += 1;
                }
                nums.clear();
            }
        }
        h
    }

    #[test]
    fn test_pinfu_and_ryanmen_and_dora_wait() {
        // 23m 456p 345s 678s 22p -> waits 1m, 4m (both ryanmen; 4m is tanyao+pinfu, 1m is pinfu only)
        let h = parse_hand("23m 456p 345678s 22p");
        let mut dora_mult = [0u8; 34];
        dora_mult[3] = 1; // 4m is dora
        let ctx = HandContext {
            tehai_13: &h,
            len_div3: 4,
            is_menzen: true,
            chis: &[],
            pons: &[],
            minkans: &[],
            ankans: &[],
            bakaze: 27,
            jikaze: 28,
            riichi_hans: 1,
            base_doras: 0,
            dora_mult: &dora_mult,
            exact_gen_mask: 0,
            pub_seen: &[0u8; 34],
            at_furiten: false,
        };
        let ev = evaluate_tenpai(&ctx);
        assert_eq!(ev.hand_waits, (1u64 << 0) | (1u64 << 3));
        assert_eq!(ev.ron_waits, (1u64 << 0) | (1u64 << 3));
        assert_eq!(ev.shape, SHAPE_RYANMEN);
        assert!(ev.yaku_flags & YAKU_PINFU != 0);
        assert!(ev.yaku_flags & YAKU_TANYAO != 0);
        assert!(ev.yaku_flags & YAKU_RIICHI != 0);
        // 1m: riichi(1)+pinfu(1)=2 han; 4m: riichi(1)+pinfu(1)+tanyao(1)+dora(1)=4 han -> avg 3 -> tier 1
        assert!(ev.han_valid);
        assert_eq!(ev.han_tier, 1);
    }

    #[test]
    fn test_open_katanashi_tanyao_filter() {
        // Open chi 456p, hand 23m 345s 678s 55p -> waits 1m (NO YAKU!) and 4m (tanyao!)
        let h = parse_hand("23m 345678s 55p");
        let ctx = HandContext {
            tehai_13: &h,
            len_div3: 3,
            is_menzen: false,
            chis: &[12], // 456p
            pons: &[],
            minkans: &[],
            ankans: &[],
            bakaze: 27,
            jikaze: 28,
            riichi_hans: 0,
            base_doras: 2, // doras alone do NOT give yaku!
            dora_mult: &[0u8; 34],
            exact_gen_mask: 0,
            pub_seen: &[0u8; 34],
            at_furiten: false,
        };
        let ev = evaluate_tenpai(&ctx);
        // Theoretical waits: 1m and 4m
        assert_eq!(ev.hand_waits, (1u64 << 0) | (1u64 << 3));
        // Ron-able yaku wait: ONLY 4m (1m has no yaku!)
        assert_eq!(ev.ron_waits, 1u64 << 3);
        assert!(ev.has_yaku_ron);
        assert_eq!(ev.han_tier, 1); // 1(tanyao)+2(dora)=3 han
    }

    #[test]
    fn test_shanpon_yakuhai_double_wind_and_tanki_toitoi() {
        // Double east shanpon: 11z 22p (with 3 open pons) -> E gives +2 han (bakaze+jikaze)!
        let h = parse_hand("11z 22p");
        let ctx = HandContext {
            tehai_13: &h,
            len_div3: 1,
            is_menzen: false,
            chis: &[],
            pons: &[0, 9, 18], // 1m, 1p, 1s
            minkans: &[],
            ankans: &[],
            bakaze: 27,
            jikaze: 27, // Double East!
            riichi_hans: 0,
            base_doras: 0,
            dora_mult: &[0u8; 34],
            exact_gen_mask: 0,
            pub_seen: &[0u8; 34],
            at_furiten: false,
        };
        let ev = evaluate_tenpai(&ctx);
        assert_eq!(ev.hand_waits, (1u64 << 27) | (1u64 << 10));
        assert_eq!(ev.shape, SHAPE_SHANPON);
        assert!(ev.yaku_flags & YAKU_TOITOI != 0);
        assert!(ev.yaku_flags & YAKU_YAKUHAI != 0);
        // E: toitoi(2)+double east(2)=4 han (mangan!), 2p: toitoi(2)=2 han -> avg 3 -> tier 1
        assert!(ev.yaku_flags & YAKU_MANGAN_PLUS != 0);

        // Tanki toitoi + sanshoku doukou + honroutou + bakaze E = 2+2+2+1 = 7 han (tier 3)
        let h2 = parse_hand("5z");
        let ctx2 = HandContext {
            tehai_13: &h2,
            len_div3: 0,
            is_menzen: false,
            chis: &[],
            pons: &[0, 9, 18, 27],
            minkans: &[],
            ankans: &[],
            bakaze: 27,
            jikaze: 28,
            riichi_hans: 0,
            base_doras: 0,
            dora_mult: &[0u8; 34],
            exact_gen_mask: 0,
            pub_seen: &[0u8; 34],
            at_furiten: false,
        };
        let ev2 = evaluate_tenpai(&ctx2);
        assert_eq!(ev2.hand_waits, 1u64 << 31);
        assert_eq!(ev2.shape, SHAPE_TANKI);
        assert!(ev2.yaku_flags & YAKU_TOITOI != 0);
        assert!(ev2.yaku_flags & YAKU_YAKUHAI != 0);
        assert!(ev2.yaku_flags & YAKU_SANSHOKU_ITTSU != 0);
        assert!(ev2.yaku_flags & YAKU_CHANTA_HONROU != 0);
        assert_eq!(ev2.han_tier, 3); // 7 han -> 6+ han tier!

        // Pure 3-han tanki toitoi: pons 2m, 5p, 8s, E + tanki P = toitoi(2) + bakaze E(1) = 3 han
        let ctx3 = HandContext {
            pons: &[1, 13, 25, 27],
            ..ctx2
        };
        let ev3 = evaluate_tenpai(&ctx3);
        assert_eq!(ev3.shape, SHAPE_TANKI);
        assert!(ev3.yaku_flags & YAKU_TOITOI != 0);
        assert!(ev3.yaku_flags & YAKU_YAKUHAI != 0);
        assert_eq!(ev3.han_tier, 1);
    }

    #[test]
    fn test_own_hand_4th_copy_not_dead_for_opp_ron() {
        // Opponent holds 23m (tehai[4m]=0), pub_seen[4m]=3 (4th copy is in self's hand!)
        // Opponent MUST still have 4m in ron_waits!
        let h = parse_hand("23m 456p 345678s 22p");
        let mut pub_seen = [0u8; 34];
        pub_seen[3] = 3; // 3 public copies, 4th in self's hand
        let ctx = HandContext {
            tehai_13: &h,
            len_div3: 4,
            is_menzen: true,
            chis: &[],
            pons: &[],
            minkans: &[],
            ankans: &[],
            bakaze: 27,
            jikaze: 28,
            riichi_hans: 1,
            base_doras: 0,
            dora_mult: &[0u8; 34],
            exact_gen_mask: 0,
            pub_seen: &pub_seen,
            at_furiten: false,
        };
        let ev = evaluate_tenpai(&ctx);
        assert!(ev.ron_waits & (1u64 << 3) != 0, "4th copy in self hand MUST remain ron-able!");

        // Now if pub_seen[4m]=4 (all 4 public dead), 4m MUST NOT be in ron_waits
        let mut pub_seen4 = [0u8; 34];
        pub_seen4[3] = 4;
        let ctx4 = HandContext { pub_seen: &pub_seen4, ..ctx };
        let ev4 = evaluate_tenpai(&ctx4);
        assert_eq!(ev4.ron_waits & (1u64 << 3), 0, "4 public copies MUST be excluded from ron_waits");
    }
}
