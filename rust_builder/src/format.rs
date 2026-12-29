//! Compact binary shard format for TileReaderNet v2 (shared 1:1 with Python).
//!
//! Layout of each hand record inside `shard_XXXX.bin`:
//!   1. `HandHeader` (92 bytes, little-endian)
//!   2. `n_events` * `EventRec` (8 bytes each)
//!   3. `n_snaps`  * `TruthSnap` (16 bytes each)
//!
//! Index file `shard_XXXX.idx`:
//!   - Packed `u64` byte offsets into `shard_XXXX.bin`, length `n_hands + 1`.
//!   - Allows O(1) mmap random access to any hand in any shard.

use byteorder::{LittleEndian, WriteBytesExt};
use std::io::{self, Write};

pub const MAGIC: &[u8; 8] = b"TR2V0001";

// Event types
pub const EV_TSUMO: u8 = 0;
pub const EV_DAHAI: u8 = 1;
pub const EV_REACH: u8 = 2;
pub const EV_REACH_ACCEPTED: u8 = 3;
pub const EV_CHI: u8 = 4;
pub const EV_PON: u8 = 5;
pub const EV_DAIMINKAN: u8 = 6;
pub const EV_ANKAN: u8 = 7;
pub const EV_KAKAN: u8 = 8;
pub const EV_DORA: u8 = 9;

pub const TILE37_NONE: u8 = 37;
pub const TILE34_NONE: u8 = 34;

// EventRec::flags bit definitions
pub const EV_FLAG_TSUMOGIRI: u8 = 1 << 0;
pub const EV_FLAG_RIICHI_DISC: u8 = 1 << 1;
pub const EV_FLAG_TARGET_SHIFT: u8 = 2; // bits 2..3 = abs target seat (0..3)
pub const EV_FLAG_C1_AKA: u8 = 1 << 4;
pub const EV_FLAG_C2_AKA: u8 = 1 << 5;
pub const EV_FLAG_SUPERVISE: u8 = 1 << 6; // public action boundary suitable for reading supervision

// TruthSnap::flags bit definitions
pub const SNAP_FLAG_TENPAI: u8 = 1 << 0;
pub const SNAP_FLAG_FURITEN: u8 = 1 << 1;
pub const SNAP_FLAG_HAS_YAKU_RON: u8 = 1 << 2;
pub const SNAP_FLAG_HAN_VALID: u8 = 1 << 3;
pub const SNAP_FLAG_HAN_SHIFT: u8 = 4; // bits 4..5 = han_tier (0..3)

// Shape bitmask (7 bits, matches v1 SHAPE_NAMES order)
pub const SHAPE_RYANMEN: u8 = 1 << 0;
pub const SHAPE_KANCHAN: u8 = 1 << 1;
pub const SHAPE_PENCHAN: u8 = 1 << 2;
pub const SHAPE_SHANPON: u8 = 1 << 3;
pub const SHAPE_TANKI: u8 = 1 << 4;
pub const SHAPE_CHIITOI: u8 = 1 << 5;
pub const SHAPE_MULTI3: u8 = 1 << 6;

// Core yaku bitmask (12 bits)
pub const YAKU_RIICHI: u16 = 1 << 0;
pub const YAKU_TANYAO: u16 = 1 << 1;
pub const YAKU_PINFU: u16 = 1 << 2;
pub const YAKU_YAKUHAI: u16 = 1 << 3;
pub const YAKU_HONITSU: u16 = 1 << 4;
pub const YAKU_CHINITSU: u16 = 1 << 5;
pub const YAKU_TOITOI: u16 = 1 << 6;
pub const YAKU_CHIITOI: u16 = 1 << 7;
pub const YAKU_SANSHOKU_ITTSU: u16 = 1 << 8;
pub const YAKU_CHANTA_HONROU: u16 = 1 << 9;
pub const YAKU_IPEIKOU_SANANKOU: u16 = 1 << 10;
pub const YAKU_MANGAN_PLUS: u16 = 1 << 11;

pub const HAND_HEADER_BYTES: usize = 92;
pub const EVENT_REC_BYTES: usize = 8;
pub const TRUTH_SNAP_BYTES: usize = 16;

#[derive(Debug, Clone)]
pub struct HandHeader {
    pub game_hash: u64,
    pub year: u16,
    pub kyoku_idx: u8,
    pub bakaze: u8,
    pub kyoku_num: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub oya: u8,
    pub init_dora_ind: u8, // 0..33
    pub init_dora_aka: u8, // 0/1
    pub n_events: u16,
    pub n_snaps: u16,
    pub flags: u16, // bit 0 = is_legacy_tsumogiri_reconstructed
    pub scores: [i32; 4],
    pub init_tehais: [[u8; 13]; 4], // tile37 (0..33 plain, 34=5mr, 35=5pr, 36=5sr)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventRec {
    pub ev_type: u8,
    pub actor: u8,
    pub tile_37: u8,
    pub flags: u8,
    pub consumed_1: u8, // 0..33 or 34 (none)
    pub consumed_2: u8, // 0..33 or 34 (none)
    pub turn: u8,       // 0..31
    pub tiles_left: u8, // 0..70
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TruthSnap {
    pub ev_idx: u16, // 0xFFFF = start_kyoku initial state; else after event[ev_idx]
    pub seat: u8,    // 0..3
    pub shanten: u8, // 0, 1, 2, 3 (3 = 3+)
    pub flags: u8,
    pub shape: u8,
    pub yaku_flags: u16,
    pub hand_waits: u64, // lower 34 bits used
    pub ron_waits: u64,  // lower 34 bits used
}

impl HandHeader {
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_u64::<LittleEndian>(self.game_hash)?;
        w.write_u16::<LittleEndian>(self.year)?;
        w.write_u8(self.kyoku_idx)?;
        w.write_u8(self.bakaze)?;
        w.write_u8(self.kyoku_num)?;
        w.write_u8(self.honba)?;
        w.write_u8(self.kyotaku)?;
        w.write_u8(self.oya)?;
        w.write_u8(self.init_dora_ind)?;
        w.write_u8(self.init_dora_aka)?;
        w.write_u16::<LittleEndian>(self.n_events)?;
        w.write_u16::<LittleEndian>(self.n_snaps)?;
        w.write_u16::<LittleEndian>(self.flags)?;
        for s in 0..4 {
            w.write_i32::<LittleEndian>(self.scores[s])?;
        }
        for s in 0..4 {
            w.write_all(&self.init_tehais[s])?;
        }
        Ok(())
    }
}

impl EventRec {
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let buf = [
            self.ev_type,
            self.actor,
            self.tile_37,
            self.flags,
            self.consumed_1,
            self.consumed_2,
            self.turn,
            self.tiles_left,
        ];
        w.write_all(&buf)
    }
}

impl TruthSnap {
    pub fn write_packed<W: Write>(&self, w: &mut W) -> io::Result<()> {
        debug_assert!(self.yaku_flags < (1 << 12));
        debug_assert!(self.hand_waits < (1u64 << 34));
        debug_assert!(self.ron_waits < (1u64 << 34));
        let hw_hi = ((self.hand_waits >> 32) & 0b11) as u16;
        let rw_hi = ((self.ron_waits >> 32) & 0b11) as u16;
        let yaku_and_hi = (self.yaku_flags & 0x0FFF) | (hw_hi << 12) | (rw_hi << 14);

        w.write_u16::<LittleEndian>(self.ev_idx)?;
        w.write_u8(self.seat)?;
        w.write_u8(self.shanten)?;
        w.write_u8(self.flags)?;
        w.write_u8(self.shape)?;
        w.write_u16::<LittleEndian>(yaku_and_hi)?;
        w.write_u32::<LittleEndian>((self.hand_waits & 0xFFFF_FFFF) as u32)?;
        w.write_u32::<LittleEndian>((self.ron_waits & 0xFFFF_FFFF) as u32)?;
        Ok(())
    }
}

pub fn encode_hand_record(
    hdr: &HandHeader,
    events: &[EventRec],
    snaps: &[TruthSnap],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    debug_assert_eq!(hdr.n_events as usize, events.len());
    debug_assert_eq!(hdr.n_snaps as usize, snaps.len());
    let start = out.len();
    hdr.write_to(out)?;
    debug_assert_eq!(out.len() - start, HAND_HEADER_BYTES);
    for ev in events {
        ev.write_to(out)?;
    }
    for sn in snaps {
        sn.write_packed(out)?;
    }
    debug_assert_eq!(
        out.len() - start,
        HAND_HEADER_BYTES + events.len() * EVENT_REC_BYTES + snaps.len() * TRUTH_SNAP_BYTES
    );
    Ok(())
}
