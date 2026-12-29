//! Multi-core compact binary dataset builder for TileReaderNet v2.
//!
//! Reads directly from `manifest_2018_2026_{train_weighted,val}.tsv` + cached `tar_index/*.idx.tsv`
//! using pread/seek on `.tar` archives (zstd via system `libzstd.so`) and `.json.gz` (flate2),
//! shuffles hands globally across games into `num_shards` compact binary shards, and emits a
//! full build & verification summary JSON.

mod agari;
mod format;
mod shanten;
mod state;

use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, WriteBytesExt};
use flate2::read::GzDecoder;
use format::{encode_hand_record, HandHeader, MAGIC};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

// Direct FFI to system libzstd.so (zero external crate download required)
#[link(name = "zstd")]
extern "C" {
    fn ZSTD_getFrameContentSize(src: *const u8, src_size: usize) -> u64;
    fn ZSTD_decompress(
        dst: *mut u8,
        dst_capacity: usize,
        src: *const u8,
        compressed_size: usize,
    ) -> usize;
    fn ZSTD_isError(code: usize) -> u32;
}

// Per <zstd.h>: UNKNOWN = (0ULL - 1), ERROR = (0ULL - 2)
const ZSTD_CONTENTSIZE_UNKNOWN: u64 = 0xFFFF_FFFF_FFFF_FFFF;
const ZSTD_CONTENTSIZE_ERROR: u64 = 0xFFFF_FFFF_FFFF_FFFE;

fn zstd_decompress(src: &[u8]) -> Result<Vec<u8>> {
    unsafe {
        let fsize = ZSTD_getFrameContentSize(src.as_ptr(), src.len());
        if fsize == ZSTD_CONTENTSIZE_ERROR {
            bail!("not a valid zstd frame");
        }
        let mut cap = if fsize != ZSTD_CONTENTSIZE_UNKNOWN && fsize <= (64 << 20) {
            (fsize as usize).max(4096)
        } else {
            (src.len() * 12).max(65536)
        };
        loop {
            let mut dst = vec![0u8; cap];
            let res = ZSTD_decompress(dst.as_mut_ptr(), cap, src.as_ptr(), src.len());
            if ZSTD_isError(res) == 0 {
                dst.truncate(res);
                return Ok(dst);
            }
            if cap >= (64 << 20) {
                bail!("zstd decompress error code {res}");
            }
            cap *= 2;
        }
    }
}

#[inline]
fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Clone)]
struct GameJob {
    game_id: String,
    game_hash: u64,
    path: String,
    year: u16,
}

type TarIdxMap = HashMap<String, (u64, u64)>;

fn load_tar_index(tar_path: &str, index_dir: &str) -> Result<TarIdxMap> {
    let base = Path::new(tar_path)
        .file_name()
        .and_then(|s| s.to_str())
        .context("bad tar filename")?;
    let idx_path = Path::new(index_dir).join(format!("{base}.idx.tsv"));
    let f = File::open(&idx_path)
        .with_context(|| format!("cannot open tar index {}", idx_path.display()))?;
    let br = BufReader::with_capacity(1 << 20, f);
    let mut map = HashMap::with_capacity(220_000);
    for (ln, line) in br.lines().enumerate() {
        let line = line?;
        if ln == 0 && line.starts_with("tar\t") {
            continue;
        }
        let mut it = line.split('\t');
        let (Some(name), Some(off), Some(sz)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        if let (Ok(o), Ok(s)) = (off.parse::<u64>(), sz.parse::<u64>()) {
            map.insert(name.to_string(), (o, s));
        }
    }
    Ok(map)
}

fn read_manifest(path: &str, limit_games: usize, seed: u64) -> Result<Vec<GameJob>> {
    let f = File::open(path).with_context(|| format!("open manifest {path}"))?;
    let br = BufReader::with_capacity(1 << 20, f);
    let mut jobs = Vec::with_capacity(1_600_000);
    for line in br.lines() {
        let line = line?;
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut it = s.split('\t');
        let (Some(gid), Some(p), Some(yr)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let year = yr.parse::<u16>().unwrap_or(2020);
        jobs.push(GameJob {
            game_hash: fnv1a_64(gid),
            game_id: gid.to_string(),
            path: p.to_string(),
            year,
        });
    }
    if limit_games > 0 && limit_games < jobs.len() {
        // Deterministic stratified-like hash selection (reproducible across runs)
        jobs.sort_by_key(|j| splitmix64(j.game_hash ^ seed));
        jobs.truncate(limit_games);
    }
    Ok(jobs)
}

struct ShardSink {
    bin: BufWriter<File>,
    offsets: Vec<u64>,
    pos: u64,
    hands: u64,
    events: u64,
    snaps: u64,
    tenpai_snaps: u64,
    ron_waits_sum: u64,
    year_counts: [u64; 16], // 2015..2030
}

impl ShardSink {
    fn create(out_dir: &Path, shard_id: usize) -> Result<Self> {
        let p = out_dir.join(format!("shard_{shard_id:04}.bin"));
        let mut bin = BufWriter::with_capacity(2 << 20, File::create(&p)?);
        bin.write_all(MAGIC)?;
        let pos = MAGIC.len() as u64;
        Ok(Self {
            bin,
            offsets: vec![pos],
            pos,
            hands: 0,
            events: 0,
            snaps: 0,
            tenpai_snaps: 0,
            ron_waits_sum: 0,
            year_counts: [0; 16],
        })
    }

    fn push_record(
        &mut self,
        buf: &[u8],
        hdr: &HandHeader,
        n_ev: u64,
        n_sn: u64,
        n_tp: u64,
        n_rw: u64,
    ) -> Result<()> {
        self.bin.write_all(buf)?;
        self.pos += buf.len() as u64;
        self.offsets.push(self.pos);
        self.hands += 1;
        self.events += n_ev;
        self.snaps += n_sn;
        self.tenpai_snaps += n_tp;
        self.ron_waits_sum += n_rw;
        if hdr.year >= 2015 && hdr.year < 2031 {
            self.year_counts[(hdr.year - 2015) as usize] += 1;
        }
        Ok(())
    }

    fn finish(mut self, out_dir: &Path, shard_id: usize) -> Result<ShardMeta> {
        self.bin.flush()?;
        drop(self.bin);
        let idx_path = out_dir.join(format!("shard_{shard_id:04}.idx"));
        let mut idx_w = BufWriter::with_capacity(1 << 20, File::create(&idx_path)?);
        for &off in &self.offsets {
            idx_w.write_u64::<LittleEndian>(off)?;
        }
        idx_w.flush()?;

        let mut year_map = HashMap::new();
        for (i, &c) in self.year_counts.iter().enumerate() {
            if c > 0 {
                year_map.insert(2015 + i as u16, c);
            }
        }
        Ok(ShardMeta {
            shard_id,
            hands: self.hands,
            bytes: self.pos,
            events: self.events,
            snaps: self.snaps,
            tenpai_snaps: self.tenpai_snaps,
            ron_waits_sum: self.ron_waits_sum,
            years: year_map,
        })
    }
}

#[derive(Serialize)]
struct ShardMeta {
    shard_id: usize,
    hands: u64,
    bytes: u64,
    events: u64,
    snaps: u64,
    tenpai_snaps: u64,
    ron_waits_sum: u64,
    years: HashMap<u16, u64>,
}

#[derive(Serialize)]
struct BuildSummary {
    manifest: String,
    out_dir: String,
    games_requested: usize,
    games_ok: u64,
    games_failed: u64,
    hands_total: u64,
    bytes_total: u64,
    avg_bytes_per_hand: f64,
    avg_events_per_hand: f64,
    avg_snaps_per_hand: f64,
    max_events_in_hand: u64,
    hands_gt_192_events: u64,
    elapsed_sec: f64,
    games_per_sec: f64,
    shards: Vec<ShardMeta>,
    failure_samples: Vec<String>,
}

fn read_game_jsonl(
    path: &str,
    tar_indices: &HashMap<String, TarIdxMap>,
    tar_handles: &mut HashMap<String, File>,
) -> Result<String> {
    if let Some((tar_path, member)) = path.split_once("::") {
        let idx = tar_indices
            .get(tar_path)
            .with_context(|| format!("missing tar index for {tar_path}"))?;
        let &(off, sz) = idx
            .get(member)
            .with_context(|| format!("missing member {member} in {tar_path}"))?;
        let fh = if let Some(f) = tar_handles.get_mut(tar_path) {
            f
        } else {
            let f = File::open(tar_path).with_context(|| format!("open tar {tar_path}"))?;
            tar_handles.insert(tar_path.to_string(), f);
            tar_handles.get_mut(tar_path).unwrap()
        };
        fh.seek(SeekFrom::Start(off))?;
        let mut blob = vec![0u8; sz as usize];
        fh.read_exact(&mut blob)?;
        let raw = if member.ends_with(".zst") {
            zstd_decompress(&blob)?
        } else if member.ends_with(".gz") {
            let mut d = GzDecoder::new(blob.as_slice());
            let mut out = Vec::new();
            d.read_to_end(&mut out)?;
            out
        } else {
            blob
        };
        Ok(String::from_utf8(raw)?)
    } else {
        let blob = fs::read(path).with_context(|| format!("read file {path}"))?;
        let raw = if path.ends_with(".gz") {
            let mut d = GzDecoder::new(blob.as_slice());
            let mut out = Vec::new();
            d.read_to_end(&mut out)?;
            out
        } else if path.ends_with(".zst") {
            zstd_decompress(&blob)?
        } else {
            blob
        };
        Ok(String::from_utf8(raw)?)
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut manifest = String::new();
    let mut out_dir = String::new();
    let mut index_dir = String::from("tar_index");
    let mut num_shards: usize = 64;
    let mut limit_games: usize = 0;
    let mut workers: usize = 10;
    let mut seed: u64 = 2026;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                manifest = args[i].clone();
            }
            "--out-dir" => {
                i += 1;
                out_dir = args[i].clone();
            }
            "--index-dir" => {
                i += 1;
                index_dir = args[i].clone();
            }
            "--num-shards" => {
                i += 1;
                num_shards = args[i].parse()?;
            }
            "--limit-games" => {
                i += 1;
                limit_games = args[i].parse()?;
            }
            "--workers" => {
                i += 1;
                workers = args[i].parse()?;
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse()?;
            }
            other => bail!("unknown arg {other}"),
        }
        i += 1;
    }
    if manifest.is_empty() || out_dir.is_empty() {
        bail!("Usage: tr2_builder --manifest <tsv> --out-dir <dir> [--num-shards N] [--limit-games N] [--workers W] [--index-dir DIR]");
    }

    let t0 = Instant::now();
    eprintln!("[tr2_builder] initializing lookup tables...");
    shanten::ensure_init();
    agari::ensure_init();

    let mut jobs = read_manifest(&manifest, limit_games, seed)?;
    let n_jobs = jobs.len();
    // Shuffle games deterministically before processing so every shard receives a uniform mix of years/games
    jobs.sort_by_key(|j| splitmix64(j.game_hash ^ seed ^ 0x55AA_55AA));

    // Discover & load tar indices
    let mut tar_paths: Vec<String> = jobs
        .iter()
        .filter_map(|j| j.path.split_once("::").map(|(t, _)| t.to_string()))
        .collect();
    tar_paths.sort();
    tar_paths.dedup();
    eprintln!(
        "[tr2_builder] manifest={} games={} shards={} workers={} tars={}",
        manifest,
        n_jobs,
        num_shards,
        workers,
        tar_paths.len()
    );

    let mut tar_indices: HashMap<String, TarIdxMap> = HashMap::new();
    for tp in &tar_paths {
        let idx = load_tar_index(tp, &index_dir)?;
        eprintln!("  loaded tar index {} ({} members)", tp, idx.len());
        tar_indices.insert(tp.clone(), idx);
    }

    let out_path = PathBuf::from(&out_dir);
    fs::create_dir_all(&out_path)?;

    let sinks: Vec<Mutex<ShardSink>> = (0..num_shards)
        .map(|sid| Ok(Mutex::new(ShardSink::create(&out_path, sid)?)))
        .collect::<Result<Vec<_>>>()?;

    let games_ok = AtomicU64::new(0);
    let games_failed = AtomicU64::new(0);
    let hands_done = AtomicU64::new(0);
    let max_events = AtomicU64::new(0);
    let gt_192 = AtomicU64::new(0);
    let fail_samples: Mutex<Vec<String>> = Mutex::new(Vec::new());

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;

    let chunk_size = 256;
    pool.install(|| {
        jobs.par_chunks(chunk_size).for_each(|chunk| {
            let mut tar_handles: HashMap<String, File> = HashMap::new();
            let mut rec_buf: Vec<u8> = Vec::with_capacity(4096);
            // Local per-shard staging buffer to minimize mutex contention
            let mut staged: Vec<Vec<(Vec<u8>, HandHeader, u64, u64, u64, u64)>> =
                (0..num_shards).map(|_| Vec::new()).collect();

            for job in chunk {
                match read_game_jsonl(&job.path, &tar_indices, &mut tar_handles)
                    .and_then(|txt| state::extract_game_hands(&txt, job.game_hash, job.year))
                {
                    Ok(hands) => {
                        for h in hands {
                            let n_ev = h.events.len() as u64;
                            let n_sn = h.snaps.len() as u64;
                            let n_tp = h
                                .snaps
                                .iter()
                                .filter(|s| s.flags & format::SNAP_FLAG_TENPAI != 0)
                                .count() as u64;
                            let n_rw: u64 = h
                                .snaps
                                .iter()
                                .map(|s| s.ron_waits.count_ones() as u64)
                                .sum();
                            max_events.fetch_max(n_ev, Ordering::Relaxed);
                            if n_ev > 192 {
                                gt_192.fetch_add(1, Ordering::Relaxed);
                            }
                            rec_buf.clear();
                            if encode_hand_record(&h.header, &h.events, &h.snaps, &mut rec_buf)
                                .is_ok()
                            {
                                let shard_id = (splitmix64(
                                    h.header.game_hash ^ ((h.header.kyoku_idx as u64) << 48) ^ seed,
                                ) as usize)
                                    % num_shards;
                                staged[shard_id].push((
                                    rec_buf.clone(),
                                    h.header,
                                    n_ev,
                                    n_sn,
                                    n_tp,
                                    n_rw,
                                ));
                                hands_done.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let ok = games_ok.fetch_add(1, Ordering::Relaxed) + 1;
                        if ok % 25_000 == 0 {
                            let dt = t0.elapsed().as_secs_f64();
                            eprintln!(
                                "[tr2_builder] {}/{} games ({:.0} g/s) hands={} failed={} ({:.1}s)",
                                ok,
                                n_jobs,
                                ok as f64 / dt.max(1e-6),
                                hands_done.load(Ordering::Relaxed),
                                games_failed.load(Ordering::Relaxed),
                                dt
                            );
                        }
                    }
                    Err(err) => {
                        games_failed.fetch_add(1, Ordering::Relaxed);
                        let mut fs_lock = fail_samples.lock().unwrap();
                        if fs_lock.len() < 20 {
                            fs_lock.push(format!("{}: {}", job.game_id, err));
                        }
                    }
                }
            }

            // Flush staged hands to shards
            for (sid, batch) in staged.into_iter().enumerate() {
                if batch.is_empty() {
                    continue;
                }
                let mut sink = sinks[sid].lock().unwrap();
                for (buf, hdr, nev, nsn, ntp, nrw) in batch {
                    sink.push_record(&buf, &hdr, nev, nsn, ntp, nrw)
                        .expect("write shard");
                }
            }
        });
    });

    let mut metas = Vec::with_capacity(num_shards);
    for (sid, m) in sinks.into_iter().enumerate() {
        let sink = m.into_inner().unwrap();
        metas.push(sink.finish(&out_path, sid)?);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let ok_g = games_ok.load(Ordering::Relaxed);
    let fail_g = games_failed.load(Ordering::Relaxed);
    let h_tot: u64 = metas.iter().map(|m| m.hands).sum();
    let b_tot: u64 = metas.iter().map(|m| m.bytes).sum();
    let ev_tot: u64 = metas.iter().map(|m| m.events).sum();
    let sn_tot: u64 = metas.iter().map(|m| m.snaps).sum();

    let summary = BuildSummary {
        manifest,
        out_dir: out_dir.clone(),
        games_requested: n_jobs,
        games_ok: ok_g,
        games_failed: fail_g,
        hands_total: h_tot,
        bytes_total: b_tot,
        avg_bytes_per_hand: b_tot as f64 / h_tot.max(1) as f64,
        avg_events_per_hand: ev_tot as f64 / h_tot.max(1) as f64,
        avg_snaps_per_hand: sn_tot as f64 / h_tot.max(1) as f64,
        max_events_in_hand: max_events.load(Ordering::Relaxed),
        hands_gt_192_events: gt_192.load(Ordering::Relaxed),
        elapsed_sec: (elapsed * 10.0).round() / 10.0,
        games_per_sec: ((ok_g as f64 / elapsed.max(1e-6)) * 10.0).round() / 10.0,
        shards: metas,
        failure_samples: fail_samples.into_inner().unwrap(),
    };

    let sum_path = out_path.join("build_summary.json");
    let json = serde_json::to_string_pretty(&summary)?;
    fs::write(&sum_path, &json)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "games_ok": summary.games_ok,
            "games_failed": summary.games_failed,
            "hands_total": summary.hands_total,
            "bytes_total_gb": (summary.bytes_total as f64 / 1e9 * 100.0).round() / 100.0,
            "avg_bytes_per_hand": (summary.avg_bytes_per_hand * 10.0).round() / 10.0,
            "avg_events_per_hand": (summary.avg_events_per_hand * 10.0).round() / 10.0,
            "avg_snaps_per_hand": (summary.avg_snaps_per_hand * 10.0).round() / 10.0,
            "max_events_in_hand": summary.max_events_in_hand,
            "hands_gt_192_events": summary.hands_gt_192_events,
            "elapsed_sec": summary.elapsed_sec,
            "games_per_sec": summary.games_per_sec,
            "failure_samples": summary.failure_samples,
        }))?
    );
    Ok(())
}
