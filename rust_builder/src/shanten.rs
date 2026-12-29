//! Table-driven O(1) shanten calculator (standard / chiitoi / kokushi).
use flate2::read::GzDecoder;
use std::io::Read;
use std::sync::LazyLock;

const JIHAI_TABLE_SIZE: usize = 78_032;
const SUHAI_TABLE_SIZE: usize = 1_940_777;

static JIHAI_TABLE: LazyLock<Vec<[u8; 10]>> = LazyLock::new(|| {
    read_table(
        include_bytes!("data/shanten_jihai.bin.gz"),
        JIHAI_TABLE_SIZE,
    )
});
static SUHAI_TABLE: LazyLock<Vec<[u8; 10]>> = LazyLock::new(|| {
    read_table(
        include_bytes!("data/shanten_suhai.bin.gz"),
        SUHAI_TABLE_SIZE,
    )
});

fn read_table(gzipped: &[u8], length: usize) -> Vec<[u8; 10]> {
    let mut gz = GzDecoder::new(gzipped);
    let mut raw = Vec::new();
    gz.read_to_end(&mut raw).expect("decompress shanten table");

    let mut ret = Vec::with_capacity(length);
    let mut entry = [0u8; 10];
    for (i, b) in raw.into_iter().enumerate() {
        entry[i * 2 % 10] = b & 0b1111;
        entry[i * 2 % 10 + 1] = (b >> 4) & 0b1111;
        if (i + 1) % 5 == 0 {
            ret.push(entry);
        }
    }
    assert_eq!(ret.len(), length);
    ret
}

pub fn ensure_init() {
    assert_eq!(JIHAI_TABLE.len(), JIHAI_TABLE_SIZE);
    assert_eq!(SUHAI_TABLE.len(), SUHAI_TABLE_SIZE);
}

#[inline]
fn add_suhai(lhs: &mut [u8; 10], index: usize, m: usize) {
    let tab = SUHAI_TABLE.get(index).copied().unwrap_or_default();
    for j in (5..=(5 + m)).rev() {
        let mut sht = (lhs[j] + tab[0]).min(lhs[0] + tab[j]);
        for k in 5..j {
            sht = sht.min(lhs[k] + tab[j - k]).min(lhs[j - k] + tab[k]);
        }
        lhs[j] = sht;
    }
    for j in (0..=m).rev() {
        let mut sht = lhs[j] + tab[0];
        for k in 0..j {
            sht = sht.min(lhs[k] + tab[j - k]);
        }
        lhs[j] = sht;
    }
}

#[inline]
fn add_jihai(lhs: &mut [u8; 10], index: usize, m: usize) {
    let tab = JIHAI_TABLE.get(index).copied().unwrap_or_default();
    let j = m + 5;
    let mut sht = (lhs[j] + tab[0]).min(lhs[0] + tab[j]);
    for k in 5..j {
        sht = sht.min(lhs[k] + tab[j - k]).min(lhs[j - k] + tab[k]);
    }
    lhs[j] = sht;
}

#[inline]
fn sum_tiles(tiles: &[u8]) -> usize {
    tiles.iter().fold(0usize, |acc, &x| acc * 5 + x as usize)
}

/// `len_div3` must be within [0, 4] (= number of closed mentsu needed).
#[inline]
pub fn calc_normal(tiles: &[u8; 34], len_div3: u8) -> i8 {
    let m = len_div3 as usize;
    let mut ret = SUHAI_TABLE
        .get(sum_tiles(&tiles[..9]))
        .copied()
        .unwrap_or_default();
    add_suhai(&mut ret, sum_tiles(&tiles[9..18]), m);
    add_suhai(&mut ret, sum_tiles(&tiles[18..27]), m);
    add_jihai(&mut ret, sum_tiles(&tiles[27..34]), m);
    (ret[5 + m] as i8) - 1
}

#[inline]
pub fn calc_chitoi(tiles: &[u8; 34]) -> i8 {
    let mut pairs = 0i8;
    let mut kinds = 0u8;
    for &c in tiles {
        if c > 0 {
            kinds += 1;
            if c >= 2 {
                pairs += 1;
            }
        }
    }
    let redunct = 7u8.saturating_sub(kinds) as i8;
    7 - pairs + redunct - 1
}

const YAOCHU_IDX: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

#[inline]
pub fn calc_kokushi(tiles: &[u8; 34]) -> i8 {
    let mut pairs = 0u8;
    let mut kinds = 0i8;
    for &i in &YAOCHU_IDX {
        let c = tiles[i];
        if c > 0 {
            kinds += 1;
            if c >= 2 {
                pairs += 1;
            }
        }
    }
    let redunct = (pairs > 0) as i8;
    14 - kinds - redunct - 1
}

#[inline]
pub fn calc_all(tiles: &[u8; 34], len_div3: u8) -> i8 {
    let mut shanten = calc_normal(tiles, len_div3);
    if shanten <= 0 || len_div3 < 4 {
        return shanten;
    }
    shanten = shanten.min(calc_chitoi(tiles));
    if shanten > 0 {
        shanten.min(calc_kokushi(tiles))
    } else {
        shanten
    }
}
