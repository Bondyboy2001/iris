use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, RgbImage};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use serde::Deserialize;
use sha2::{Digest, Sha256};

pub const CARD_RATIO: f64 = 86.0 / 59.0;
pub const CROP_MARGIN: f64 = 0.055;
pub const DISPLAY_CROP_MARGIN: f64 = 0.085;
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub fn norm_image_chw(img: &RgbImage, side: u32, out: &mut Vec<f32>) {
    let resized_owned;
    let src = if img.width() == side && img.height() == side {
        img
    } else {
        resized_owned = image::imageops::resize(img, side, side, FilterType::Triangle);
        &resized_owned
    };
    let n = (side * side) as usize;
    let base = out.len();
    out.resize(base + 3 * n, 0.0);
    for y in 0..side {
        for x in 0..side {
            let p = src.get_pixel(x, y);
            let idx = (y * side + x) as usize;
            out[base + idx] = (p[0] as f32 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
            out[base + n + idx] = (p[1] as f32 / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
            out[base + 2 * n + idx] = (p[2] as f32 / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        }
    }
}

use crate::store::Store;

#[inline]
fn skeleton(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if (ch as u32) < 128 {
            out.push(SAME[ch as usize] as char);
        } else {
            out.push(ch);
        }
    }
    out
}

const MAX_COST: f64 = 1.5;
const LOOKALIKE: f64 = 0.3;

const LOOKALIKES: &[&[u8]] = &[
    b"0ODQU",
    b"1ILTJ",
    b"2Z",
    b"5S",
    b"6G",
    b"8B",
    b"RPK",
    b"MN",
    b"VY",
    b"4A",
];

const fn build_same_table() -> [u8; 128] {
    let mut table = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        table[i] = i as u8;
        i += 1;
    }
    let mut g = 0usize;
    while g < LOOKALIKES.len() {
        let group = LOOKALIKES[g];
        let rep = group[0];
        let mut j = 0usize;
        while j < group.len() {
            table[group[j] as usize] = rep;
            j += 1;
        }
        g += 1;
    }
    table
}

const fn build_close_table() -> [[bool; 128]; 128] {
    let mut table = [[false; 128]; 128];
    let mut g = 0usize;
    while g < LOOKALIKES.len() {
        let group = LOOKALIKES[g];
        let mut i = 0usize;
        while i < group.len() {
            let mut j = 0usize;
            while j < group.len() {
                if i != j {
                    table[group[i] as usize][group[j] as usize] = true;
                }
                j += 1;
            }
            i += 1;
        }
        g += 1;
    }
    table
}

static SAME: [u8; 128] = build_same_table();
static CLOSE: [[bool; 128]; 128] = build_close_table();

#[inline]
fn is_close(a: u8, b: u8) -> bool {
    a < 128 && b < 128 && CLOSE[a as usize][b as usize]
}

#[inline]
fn edit_cost_bytes(a: &[u8], b: &[u8]) -> f64 {
    if a == b {
        return 0.0;
    }
    let la = a.len();
    let lb = b.len();
    if la.abs_diff(lb) > 1 {
        return MAX_COST + 1.0;
    }
    let mut prev = [0.0f64; 64];
    let mut cur = [0.0f64; 64];
    if lb < 64 {
        for j in 0..=lb {
            prev[j] = j as f64;
        }
        for (i, &ca) in a.iter().enumerate() {
            cur[0] = (i + 1) as f64;
            let mut row_min = cur[0];
            for (j, &cb) in b.iter().enumerate() {
                let swap = if ca == cb {
                    0.0
                } else if is_close(ca, cb) {
                    LOOKALIKE
                } else {
                    1.0
                };
                let v = (prev[j + 1] + 1.0)
                    .min(cur[j] + 1.0)
                    .min(prev[j] + swap);
                cur[j + 1] = v;
                if v < row_min {
                    row_min = v;
                }
            }
            if row_min > MAX_COST {
                return MAX_COST + 1.0;
            }
            prev[..=lb].copy_from_slice(&cur[..=lb]);
        }
        prev[lb]
    } else {
        MAX_COST + 1.0
    }
}

struct RestIndex {
    exact: HashMap<String, Vec<String>>,
    del1: HashMap<String, Vec<String>>,
}

impl RestIndex {
    fn build(known: &HashSet<String>) -> Self {
        let mut exact: HashMap<String, Vec<String>> = HashMap::with_capacity(known.len());
        let mut del1: HashMap<String, Vec<String>> = HashMap::with_capacity(known.len() * 4);
        let mut seen_d: HashSet<String> = HashSet::new();
        for k in known {
            let sk = skeleton(k);
            exact.entry(sk.clone()).or_default().push(k.clone());
            seen_d.clear();
            let sb = sk.as_bytes();
            for i in 0..sb.len() {
                if sk.is_char_boundary(i) && sk.is_char_boundary(i + 1) {
                    let mut d = String::with_capacity(sk.len() - 1);
                    d.push_str(&sk[..i]);
                    d.push_str(&sk[i + 1..]);
                    if seen_d.insert(d.clone()) {
                        del1.entry(d).or_default().push(k.clone());
                    }
                }
            }
        }
        Self { exact, del1 }
    }

    fn near_rest(&self, read: &str, limit: f64) -> Vec<(f64, String)> {
        let sk = skeleton(read);
        let rb = read.as_bytes();
        if let Some(pool) = self.exact.get(&sk) {
            let mut out = Vec::new();
            for k in pool {
                let c = edit_cost_bytes(rb, k.as_bytes());
                if c <= limit {
                    out.push((c, k.clone()));
                }
            }
            return out;
        }
        if limit < 1.0 {
            return Vec::new();
        }
        let mut cands: HashSet<&str> = HashSet::new();
        if let Some(hit) = self.del1.get(&sk) {
            for k in hit {
                cands.insert(k.as_str());
            }
        }
        let sb = sk.as_bytes();
        let mut d = String::with_capacity(sk.len());
        for i in 0..sb.len() {
            if sk.is_char_boundary(i) && sk.is_char_boundary(i + 1) {
                d.clear();
                d.push_str(&sk[..i]);
                d.push_str(&sk[i + 1..]);
                if let Some(hit) = self.exact.get(&d) {
                    for k in hit {
                        cands.insert(k.as_str());
                    }
                }
                if let Some(hit) = self.del1.get(&d) {
                    for k in hit {
                        cands.insert(k.as_str());
                    }
                }
            }
        }
        let mut out = Vec::new();
        for k in cands {
            let c = edit_cost_bytes(rb, k.as_bytes());
            if c <= limit {
                out.push((c, k.to_string()));
            }
        }
        out
    }
}

pub struct NumberIndex {
    rests: HashMap<String, HashSet<String>>,
    code_skels: HashMap<String, Vec<String>>,
    rest_skels: RwLock<HashMap<String, RestIndex>>,
}

impl NumberIndex {
    pub fn new(numbers: Vec<String>) -> Self {
        let mut rests: HashMap<String, HashSet<String>> = HashMap::new();
        for raw in numbers {
            let upper = raw.to_ascii_uppercase();
            if let Some((code, rest)) = upper.split_once('-') {
                if !rest.is_empty() {
                    rests
                        .entry(code.to_string())
                        .or_default()
                        .insert(rest.to_string());
                }
            }
        }
        let mut code_skels: HashMap<String, Vec<String>> = HashMap::with_capacity(rests.len());
        for code in rests.keys() {
            code_skels
                .entry(skeleton(code))
                .or_default()
                .push(code.clone());
        }
        Self {
            rests,
            code_skels,
            rest_skels: RwLock::new(HashMap::new()),
        }
    }

    pub fn match_read(&self, read: &str, owned: &HashSet<String>) -> Vec<(f64, String)> {
        let (code, rest) = read.split_once('-').unwrap_or((read, ""));
        let mut near_codes: Vec<(f64, String)> = Vec::new();
        if let Some(pool) = self.code_skels.get(&skeleton(code)) {
            for k in pool {
                let c = edit_cost_bytes(code.as_bytes(), k.as_bytes());
                if c <= MAX_COST {
                    near_codes.push((c, k.clone()));
                }
            }
        } else {
            let clen = code.len();
            for k in owned {
                if self.rests.contains_key(k) && k.len().abs_diff(clen) <= 1 {
                    let c = edit_cost_bytes(code.as_bytes(), k.as_bytes());
                    if c <= MAX_COST {
                        near_codes.push((c, k.clone()));
                    }
                }
            }
        }
        let mut found: Vec<(f64, String)> = Vec::new();
        for (code_cost, known_code) in near_codes {
            if code_cost >= 1.0 && !owned.contains(&known_code) {
                continue;
            }
            {
                let map = self.rest_skels.read().unwrap();
                if !map.contains_key(&known_code) {
                    drop(map);
                    let built = RestIndex::build(&self.rests[&known_code]);
                    let mut wmap = self.rest_skels.write().unwrap();
                    wmap.entry(known_code.clone()).or_insert(built);
                }
            }
            let budget = MAX_COST - code_cost + 1e-9;
            let map = self.rest_skels.read().unwrap();
            let r_idx = &map[&known_code];
            for (rest_cost, known_rest) in r_idx.near_rest(rest, budget) {
                let total = code_cost + rest_cost;
                if total <= MAX_COST {
                    found.push((total, format!("{known_code}-{known_rest}")));
                }
            }
        }
        found.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        found
    }
}

mod ctc;
pub(crate) use ctc::{beam_search, ctc_log_probs_batch};
use ctc::{beam_search_within, char_to_id, DASH_ID, NEG};

// --- Homography perspective warp ---

#[path = "geometry.rs"]
mod geometry;
#[path = "edges.rs"]
pub(crate) mod edges;
pub(crate) use edges::valid_ml_quad;
use edges::refine_ml_quad_lab;
#[path = "bands.rs"]
mod bands;
use bands::{
    warp_band, BAND_H, BAND_W, NUMBER_BAND, NUMBER_REGION, PENDULUM_BAND, PENDULUM_REGION, REGION_H, REGION_W,
};
#[path = "straighten.rs"]
mod straighten;
use straighten::Straightened;

fn warp_quad_with_margin(img: &RgbImage, quad: [(f64, f64); 4], margin_frac: f64) -> Option<RgbImage> {
    let card = Straightened::new(quad, margin_frac)?;
    let row_len = card.w as usize * 3;
    let mut out = vec![0u8; row_len * card.h as usize];
    // This loop was most of a read's time on the NAS, so the rows are shared out between its cores.
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
    let band = (card.h as usize).div_ceil(cores);
    std::thread::scope(|s| {
        for (i, rows) in out.chunks_mut(band * row_len).enumerate() {
            let card = &card;
            s.spawn(move || {
                for (j, row) in rows.chunks_exact_mut(row_len).enumerate() {
                    card.row::<3>(img.as_raw(), img.dimensions(), 0, (i * band + j) as u32, row);
                }
            });
        }
    });
    RgbImage::from_raw(card.w, card.h, out)
}

/// Orders 4 points clockwise (TL, TR, BR, BL) around their centroid so tilted cards never duplicate corners,
/// then rotates into portrait orientation (short side first).
pub(crate) fn order_corners(pts: [(f64, f64); 4]) -> [(f64, f64); 4] {
    let mut q = geometry::order_corners_cw(pts);
    let side_a = (geometry::edge_len(q[0], q[1]) + geometry::edge_len(q[2], q[3])) / 2.0;
    let side_b = (geometry::edge_len(q[1], q[2]) + geometry::edge_len(q[3], q[0])) / 2.0;
    if side_a > side_b {
        q.rotate_left(1);
    }
    q
}
fn find_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(entries) = std::fs::read_dir(".venv/lib") {
        for entry in entries.flatten() {
            let capi = entry.path().join("site-packages/onnxruntime/capi");
            if let Ok(files) = std::fs::read_dir(capi) {
                for f in files.flatten() {
                    let name = f.file_name();
                    let s = name.to_string_lossy();
                    if s.starts_with("libonnxruntime.") && s.ends_with(".dylib") {
                        return Some(f.path());
                    }
                }
            }
        }
    }
    for c in ["/usr/lib/libonnxruntime.so", "/usr/local/lib/libonnxruntime.so"] {
        let pb = PathBuf::from(c);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn ort_env() -> Option<&'static ort::environment::Environment> {
    static ENV: OnceLock<Option<ort::environment::Environment>> = OnceLock::new();
    ENV.get_or_init(|| {
        if let Some(dylib) = find_ort_dylib() {
            return ort::init_from(dylib).ok()?.build().ok();
        }
        ort::init().build().ok()
    })
    .as_ref()
}

fn open_session(path: &Path, threads: usize) -> Option<Session> {
    if !path.is_file() {
        return None;
    }
    let env = ort_env()?;
    Session::builder(env)
        .ok()?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .ok()?
        .with_intra_threads(threads)
        .ok()?
        .with_inter_threads(1)
        .ok()?
        // The NAS's 4 cores are shared with other apps. Threads that busy-wait for work fight them for the cores,
        // which made a card read take several times as long whenever the NAS was busy (2026-12-03).
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .ok()?
        .commit_from_file(path)
        .ok()
}

// --- Reading the set number ---


const ART_REGION: (f64, f64, f64, f64) = (0.12, 0.18, 0.88, 0.71);
const ART_INNER_REGION: (f64, f64, f64, f64) = (0.17, 0.22, 0.83, 0.67);
// Artwork less like a card's than this, or this far behind the closest card's, isn't that card's.
const ART_MIN_OWN: f32 = 0.45;
const ART_MAX_BEHIND: f32 = 0.28;
const ART_ROTATE_BELOW: f32 = 0.68;
const ART_NEAR: f32 = 0.05;
const ART_SURE: f32 = 0.82;
const ART_SURE_MARGIN: f32 = 0.15;

pub(crate) struct LogProbs {
    pub(crate) data: Vec<f32>,
    pub(crate) t_len: usize,
    pub(crate) c_len: usize,
}

/// Averages CTC log-probabilities across multiple shifted bands (TTA) and re-normalizes per timestep.
pub(crate) fn avg_log_probs(lps: &[&LogProbs]) -> Option<LogProbs> {
    let first = *lps.first()?;
    let (t_len, c_len) = (first.t_len, first.c_len);
    if lps.iter().any(|lp| lp.t_len != t_len || lp.c_len != c_len) {
        return None;
    }
    let inv_n = 1.0 / (lps.len() as f64);
    let mut data = vec![0.0f32; t_len * c_len];
    for t in 0..t_len {
        let base = t * c_len;
        let mut max_v = f64::NEG_INFINITY;
        let mut row = [0.0f64; 64];
        let cols = c_len.min(64);
        for c in 0..cols {
            let mut sum = 0.0f64;
            for lp in lps {
                sum += lp.data[base + c] as f64;
            }
            let avg = sum * inv_n;
            row[c] = avg;
            if avg > max_v {
                max_v = avg;
            }
        }
        let lse = max_v + row[..cols].iter().map(|&v| (v - max_v).exp()).sum::<f64>().ln();
        for c in 0..cols {
            data[base + c] = (row[c] - lse) as f32;
        }
    }
    Some(LogProbs { data, t_len, c_len })
}

pub(crate) struct Decoded {
    pub(crate) number: Option<String>,
    /// Log-probability per character.
    pub(crate) sure: f64,
    /// Lead in log-probability over the next candidate.
    pub(crate) gap: f64,
}

impl Decoded {
    /// A number before none, then the surer.
    fn beats(&self, other: &Decoded) -> bool {
        (self.number.is_some(), self.sure) > (other.number.is_some(), other.sure)
    }
}

pub(crate) fn score_candidates(lp: &LogProbs, candidates: &[String]) -> Decoded {
    let mut seen = HashSet::new();
    let valid: Vec<String> = candidates
        .iter()
        .filter(|c| !c.is_empty() && c.bytes().all(|b| char_to_id(b).is_some()) && seen.insert(c.as_str()))
        .cloned()
        .collect();
    let none = Decoded { number: None, sure: NEG, gap: 0.0 };
    let scores = ctc_log_probs_batch(&lp.data, lp.t_len, lp.c_len, &valid);
    let mut ranked: Vec<(f64, &String)> = scores.into_iter().zip(&valid).collect();
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    match ranked.first() {
        Some(&(score, number)) if score > NEG / 2.0 => Decoded {
            number: Some(number.clone()),
            sure: score / number.len() as f64,
            gap: ranked.get(1).map_or(20.0, |next| score - next.0),
        },
        _ => none,
    }
}

fn decode(
    lp: &LogProbs,
    index: &NumberIndex,
    owned: &HashSet<String>,
    min_sure: f64,
    min_gap: f64,
) -> Decoded {
    let mut candidates = Vec::new();
    let mut add = |beams: Vec<(String, f64)>| {
        for (text, _) in beams.iter().filter(|b| !b.0.is_empty()) {
            candidates.extend(index.match_read(text, owned).into_iter().take(5).map(|m| m.1));
        }
        score_candidates(lp, &candidates)
    };
    let read = add(beam_search(&lp.data, lp.t_len, lp.c_len, 8));
    if (read.number.is_some() && read.sure >= min_sure && read.gap >= min_gap) || owned.is_empty() {
        return read;
    }
    let mut prefixes: HashSet<Vec<u8>> = HashSet::from([Vec::new()]);
    for code in owned.iter().filter(|c| index.rests.contains_key(*c)) {
        let Some(mut ids) = code.bytes().map(|b| char_to_id(b).map(|i| i as u8)).collect::<Option<Vec<u8>>>() else {
            continue;
        };
        for k in 1..=ids.len() {
            prefixes.insert(ids[..k].to_vec());
        }
        ids.push(DASH_ID);
        prefixes.insert(ids);
    }
    add(beam_search_within::<false>(&lp.data, lp.t_len, lp.c_len, 8, Some(&prefixes)))
}

fn number_region(card: &DynamicImage, r: (f64, f64, f64, f64)) -> RgbImage {
    let (w, h) = card.dimensions();
    let (x0, y0) = ((r.0 * w as f64).round() as u32, (r.1 * h as f64).round() as u32);
    let (x1, y1) = ((r.2 * w as f64).round() as u32, (r.3 * h as f64).round() as u32);
    card.crop_imm(x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
        .resize_exact(REGION_W, REGION_H, FilterType::Lanczos3)
        .to_rgb8()
}

#[derive(Deserialize)]
struct NumreadMeta {
    #[serde(default = "def_min_sure")]
    min_sure: f64,
    #[serde(default = "def_min_gap")]
    min_gap: f64,
    // Surer than this, a read is taken without asking the artwork.
    #[serde(default = "def_ultra_sure")]
    ultra_sure: f64,
    #[serde(default = "def_ultra_gap")]
    ultra_gap: f64,
    // Fainter than min_sure but over this, a read is taken only when the artwork agrees.
    #[serde(default = "def_art_sure")]
    art_sure: f64,
    #[serde(default = "def_art_gap")]
    art_gap: f64,
}
fn def_ultra_sure() -> f64 { -0.003 }
fn def_ultra_gap() -> f64 { 5.0 }
fn def_art_sure() -> f64 { -0.3 }
fn def_art_gap() -> f64 { 1.5 }
fn def_min_sure() -> f64 { -0.05 }
fn def_min_gap() -> f64 { 1.5 }

#[derive(Deserialize)]
struct EditionMeta {
    #[serde(default = "def_hi")]
    hi_prob: f64,
    #[serde(default = "def_lo")]
    lo_prob: f64,
    #[serde(default = "def_temp")]
    temp: f64,
}
fn def_hi() -> f64 { 0.85 }
fn def_lo() -> f64 { 0.15 }
fn def_temp() -> f64 { 1.0 }

#[derive(Deserialize)]
pub struct RarityHead {
    pub classes: Vec<String>,
    pub weight: Vec<Vec<f32>>,
    pub bias: Vec<f32>,
}

// --- Pure-Rust artindex.npz loader (float16 vectors + UTF-32 titles) ---

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

fn parse_npy_header(buf: &[u8]) -> Option<(String, Vec<usize>, usize)> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        return None;
    }
    let major = buf[6];
    let (hdr_len, start) = if major == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&buf[start..start + hdr_len]).ok()?;
    let descr = header
        .split("'descr':")
        .nth(1)?
        .split('\'')
        .nth(1)?
        .to_string();
    let shape_str = header.split("'shape':").nth(1)?.split('(').nth(1)?.split(')').next()?;
    let shape: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    Some((descr, shape, start + hdr_len))
}

pub struct ArtIndex {
    vectors: Vec<f32>,
    dim: usize,
    titles: Vec<String>,
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        sum += x * y;
    }
    sum
}

impl ArtIndex {
    pub fn load(path: &Path) -> Option<Self> {
        let f = File::open(path).ok()?;
        let mut zip = zip::ZipArchive::new(f).ok()?;
        let mut vec_buf = Vec::new();
        zip.by_name("vectors.npy").ok()?.read_to_end(&mut vec_buf).ok()?;
        let (v_descr, v_shape, v_off) = parse_npy_header(&vec_buf)?;
        if v_shape.len() != 2 {
            return None;
        }
        let n = v_shape[0];
        let dim = v_shape[1];
        let mut vectors = Vec::with_capacity(n * dim);
        let raw_v = &vec_buf[v_off..];
        if v_descr.contains("f2") {
            for chunk in raw_v.chunks_exact(2).take(n * dim) {
                vectors.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        } else if v_descr.contains("f4") {
            for chunk in raw_v.chunks_exact(4).take(n * dim) {
                vectors.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        } else if v_descr.contains("i1") {
            for &b in raw_v.iter().take(n * dim) {
                vectors.push((b as i8) as f32);
            }
        } else {
            return None;
        }
        // L2-normalise each row
        for row in vectors.chunks_exact_mut(dim) {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
            for v in row {
                *v /= norm;
            }
        }

        let mut tit_buf = Vec::new();
        zip.by_name("titles.npy").ok()?.read_to_end(&mut tit_buf).ok()?;
        let (t_descr, t_shape, t_off) = parse_npy_header(&tit_buf)?;
        let char_len: usize = t_descr.trim_start_matches(|c: char| !c.is_ascii_digit()).parse().ok()?;
        let n_titles = t_shape.first().copied().unwrap_or(0);
        let raw_t = &tit_buf[t_off..];
        let stride = char_len * 4;
        let mut titles = Vec::with_capacity(n_titles);
        for i in 0..n_titles {
            let slice = &raw_t[i * stride..(i + 1) * stride];
            let mut s = String::new();
            for ch in slice.chunks_exact(4) {
                let code = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if code == 0 {
                    break;
                }
                if let Some(c) = char::from_u32(code) {
                    s.push(c);
                }
            }
            titles.push(s);
        }
        Some(Self { vectors, dim, titles })
    }

    pub fn read_embedder(path: &Path) -> Option<String> {
        let f = File::open(path).ok()?;
        let mut zip = zip::ZipArchive::new(f).ok()?;
        let mut buf = Vec::new();
        zip.by_name("embedder.npy").ok()?.read_to_end(&mut buf).ok()?;
        let (descr, _, off) = parse_npy_header(&buf)?;
        let raw = &buf[off..];
        if descr.contains('U') {
            let mut s = String::new();
            for ch in raw.chunks_exact(4) {
                let code = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if code == 0 {
                    break;
                }
                if let Some(c) = char::from_u32(code) {
                    s.push(c);
                }
            }
            Some(s)
        } else {
            let s = String::from_utf8_lossy(raw).trim_end_matches('\0').to_string();
            (!s.is_empty()).then_some(s)
        }
    }

    pub fn load_raw(path: &Path) -> Option<(Vec<Vec<f32>>, Vec<String>)> {
        let idx = Self::load(path)?;
        let vecs = idx.vectors.chunks_exact(idx.dim).map(|c| c.to_vec()).collect();
        Some((vecs, idx.titles))
    }

    /// Whether the artwork could be the title's: false when it's far less like the title's artworks than the nearest
    /// card's, true when it's close or the title has no artwork indexed to tell by.
    fn fits(&self, q: &[f32], title: &str) -> bool {
        if q.len() != self.dim {
            return true;
        }
        let qn = q.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
        let q_norm: Vec<f32> = q.iter().map(|v| v / qn).collect();
        let (mut best, mut own) = (f32::MIN, None::<f32>);
        for (row, t) in self.vectors.chunks_exact(self.dim).zip(&self.titles) {
            let sim = dot_f32(row, &q_norm);
            best = best.max(sim);
            if t == title {
                own = Some(own.map_or(sim, |o| o.max(sim)));
            }
        }
        own.map_or(true, |own| own >= ART_MIN_OWN && best - own <= ART_MAX_BEHIND)
    }

    pub fn search(&self, q: &[f32], top_k: usize) -> Vec<(String, f32)> {
        if q.len() != self.dim || self.titles.is_empty() {
            return Vec::new();
        }
        let qn = q.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
        let q_norm: Vec<f32> = q.iter().map(|v| v / qn).collect();
        let mut scored: Vec<(f32, usize)> = self
            .vectors
            .chunks_exact(self.dim)
            .enumerate()
            .map(|(i, row)| (dot_f32(row, &q_norm), i))
            .collect();
        let probe = scored.len().min((top_k * 4).max(32));
        scored.select_nth_unstable_by(probe - 1, |a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(probe);
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(top_k);
        for (sim, idx) in scored {
            let t = &self.titles[idx];
            if seen.insert(t.as_str()) {
                out.push((t.clone(), sim));
                if out.len() >= top_k {
                    break;
                }
            }
        }
        out
    }
}

pub struct VisionEngine {
    models_dir: PathBuf,
    data_dir: PathBuf,
    store: Arc<Store>,
    crop_sess: Mutex<Option<Session>>,
    num_sess: Mutex<Option<Session>>,
    ed_sess: Mutex<Option<Session>>,
    art_sess: Mutex<Option<Session>>,
    rar_sess: Mutex<Option<Session>>,
    art_index: Mutex<Option<Arc<ArtIndex>>>,
    num_meta: NumreadMeta,
    ed_meta: EditionMeta,
    rar_head: parking_lot::RwLock<Option<RarityHead>>,
    number_index: Mutex<Option<(u64, Arc<NumberIndex>)>>,
    last_used: AtomicU64,
}

fn file_sha256_prefix(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let digest = Sha256::digest(&bytes);
    Some(hex::encode(&digest[..8]))
}

fn load_head_with_override<T: for<'de> Deserialize<'de>>(
    data_dir: &Path,
    models_dir: &Path,
    json_name: &str,
    onnx_name: &str,
) -> Option<T> {
    let expected_hash = file_sha256_prefix(&models_dir.join(onnx_name));
    let learned_path = data_dir.join("models").join(json_name);
    if let Ok(raw) = std::fs::read_to_string(&learned_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            let hash_ok = match (&expected_hash, val.get("backbone").and_then(|v| v.as_str())) {
                (Some(exp), Some(got)) => exp == got,
                _ => true,
            };
            if hash_ok {
                if let Ok(head) = serde_json::from_value::<T>(val) {
                    return Some(head);
                }
            }
        }
    }
    if let Ok(raw) = std::fs::read_to_string(models_dir.join(json_name)) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let (Some(exp), Some(got)) = (&expected_hash, val.get("backbone").and_then(|v| v.as_str())) {
                if exp != got {
                    eprintln!(
                        "[iris-vision] warning: shipped {json_name} targets backbone {got}, but {onnx_name} is {exp}"
                    );
                }
            }
            if let Ok(head) = serde_json::from_value::<T>(val) {
                return Some(head);
            }
        }
    }
    None
}

impl VisionEngine {
    pub fn new(models_dir: PathBuf, data_dir: PathBuf, store: Arc<Store>) -> Self {
        let num_meta: NumreadMeta = std::fs::read_to_string(models_dir.join("numread.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::from_str("{}").expect("every field has a default"));
        let ed_meta: EditionMeta = std::fs::read_to_string(models_dir.join("edition.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(EditionMeta { hi_prob: 0.85, lo_prob: 0.15, temp: 1.0 });
        let rar_head: Option<RarityHead> =
            load_head_with_override(&data_dir, &models_dir, "rarity.json", "rarity.onnx");
        Self {
            models_dir,
            data_dir,
            store,
            crop_sess: Mutex::new(None),
            num_sess: Mutex::new(None),
            ed_sess: Mutex::new(None),
            art_sess: Mutex::new(None),
            rar_sess: Mutex::new(None),
            art_index: Mutex::new(None),
            num_meta,
            ed_meta,
            rar_head: parking_lot::RwLock::new(rar_head),
            number_index: Mutex::new(None),
            last_used: AtomicU64::new(0),
        }
    }

    pub fn standalone(models_dir: PathBuf) -> Result<Self, String> {
        let store = Arc::new(Store::open_in_memory().map_err(|e| format!("in-memory store: {e}"))?);
        Ok(Self::new(models_dir.clone(), models_dir, store))
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn backbone_hash(&self, onnx_name: &str) -> Option<String> {
        file_sha256_prefix(&self.models_dir.join(onnx_name))
    }

    pub fn set_rarity_head(&self, head: RarityHead) {
        *self.rar_head.write() = Some(head);
    }

    pub fn embed_art_image(&self, img: &DynamicImage) -> Option<Vec<f32>> {
        self.touch();
        self.art_vector(img)
    }

    fn touch(&self) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.last_used.store(now, Ordering::Relaxed);
    }

    /// Drops loaded ONNX sessions after `max_idle_secs` of inactivity to keep NAS RAM low when idle.
    pub fn unload_idle(&self, max_idle_secs: u64) {
        let last = self.last_used.load(Ordering::Relaxed);
        if last == 0 {
            return;
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if now.saturating_sub(last) < max_idle_secs {
            return;
        }
        for m in [
            &self.crop_sess,
            &self.num_sess,
            &self.ed_sess,
            &self.art_sess,
            &self.rar_sess,
        ] {
            if let Some(mut g) = m.try_lock() {
                *g = None;
            }
        }
        if let Some(mut g) = self.art_index.try_lock() {
            *g = None;
        }
        self.last_used.store(0, Ordering::Relaxed);
    }

    fn get_index(&self) -> Arc<NumberIndex> {
        let v = self.store.catalog_version();
        let mut guard = self.number_index.lock();
        if let Some((cv, ref idx)) = *guard {
            if cv == v {
                return Arc::clone(idx);
            }
        }
        let idx = Arc::new(NumberIndex::new(self.store.known_card_numbers()));
        *guard = Some((v, Arc::clone(&idx)));
        idx
    }

    fn ensure_session<'a>(&self, guard: &'a mut Option<Session>, name: &str) -> Option<&'a mut Session> {
        if guard.is_none() {
            let threads = std::env::var("IRIS_ONNX_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(2)
                        .clamp(2, 4)
                });
            *guard = open_session(&self.models_dir.join(name), threads);
        }
        guard.as_mut()
    }

    fn detect_card_quad(&self, rgb: &RgbImage) -> Option<[(f64, f64); 4]> {
        let (w, h) = rgb.dimensions();
        let ml_size = 256u32;
        let scale = (ml_size as f64) / (w.max(h) as f64);
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        let resized = image::imageops::resize(rgb, nw, nh, FilterType::Triangle);
        let pad_x = (ml_size - nw) / 2;
        let pad_y = (ml_size - nh) / 2;
        let mut canvas = vec![114u8; (ml_size * ml_size * 3) as usize];
        for y in 0..nh {
            for x in 0..nw {
                let p = resized.get_pixel(x, y).0;
                let idx = (((y + pad_y) * ml_size + (x + pad_x)) * 3) as usize;
                canvas[idx] = p[0];
                canvas[idx + 1] = p[1];
                canvas[idx + 2] = p[2];
            }
        }
        let plane = (ml_size * ml_size) as usize;
        let mut input = vec![0.0f32; 3 * plane];
        for i in 0..plane {
            for c in 0..3 {
                input[c * plane + i] = (canvas[i * 3 + c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        let tensor = Tensor::from_array(([1usize, 3, 256, 256], input)).ok()?;
        let out_vals: [f32; 9] = {
            let mut guard = self.crop_sess.lock();
            let sess = self.ensure_session(&mut guard, "cardcrop-web.onnx")?;
            let outputs = sess.run(ort::inputs!["image" => tensor]).ok()?;
            let (_, slice) = outputs[0].try_extract_tensor::<f32>().ok()?;
            if slice.len() < 9 {
                return None;
            }
            let mut arr = [0.0f32; 9];
            arr.copy_from_slice(&slice[..9]);
            arr
        };
        let logit = (out_vals[8] as f64).clamp(-20.0, 20.0);
        let prob = 1.0 / (1.0 + (-logit).exp());
        if prob < 0.7 {
            return None;
        }
        let mut pts = [(0.0f64, 0.0f64); 4];
        for i in 0..4 {
            let x = ((out_vals[2 * i] as f64 * ml_size as f64) - pad_x as f64) / scale;
            let y = ((out_vals[2 * i + 1] as f64 * ml_size as f64) - pad_y as f64) / scale;
            pts[i] = (x.clamp(0.0, (w - 1) as f64), y.clamp(0.0, (h - 1) as f64));
        }
        let valid = valid_ml_quad(pts, w, h)?;
        Some(refine_ml_quad_lab(w, h, |x, y| rgb.get_pixel(x, y).0, valid))
    }

    fn crop_card_with_margin(&self, img: &DynamicImage, margin_frac: f64) -> Option<DynamicImage> {
        let rgb_owned;
        let rgb: &RgbImage = match img.as_rgb8() {
            Some(r) => r,
            None => {
                rgb_owned = img.to_rgb8();
                &rgb_owned
            }
        };
        let quad = self.detect_card_quad(rgb)?;
        warp_quad_with_margin(rgb, quad, margin_frac).map(DynamicImage::ImageRgb8)
    }

    /// Straightens a card with the standard ML margin (`CROP_MARGIN = 0.055`) matching all trained recognition bands.
    pub fn crop_card(&self, img: &DynamicImage) -> Option<DynamicImage> {
        self.crop_card_with_margin(img, CROP_MARGIN)
    }

    /// Straightens a card with a generous display margin (`DISPLAY_CROP_MARGIN = 0.085`) so the whole card
    /// and all four rounded corners are always cleanly visible.
    pub fn crop_card_display(&self, img: &DynamicImage) -> Option<DynamicImage> {
        self.crop_card_with_margin(img, DISPLAY_CROP_MARGIN)
    }

    /// Straightens a card with `DISPLAY_CROP_MARGIN` using an already-detected quad (skips `cardcrop-web.onnx`).
    pub fn crop_card_display_from_quad(
        &self,
        img: &DynamicImage,
        quad: [(f64, f64); 4],
    ) -> Option<DynamicImage> {
        let rgb_owned;
        let rgb: &RgbImage = match img.as_rgb8() {
            Some(r) => r,
            None => {
                rgb_owned = img.to_rgb8();
                &rgb_owned
            }
        };
        warp_quad_with_margin(rgb, quad, DISPLAY_CROP_MARGIN).map(DynamicImage::ImageRgb8)
    }

    fn extract_band(card: &DynamicImage, box_frac: (f64, f64, f64, f64), w_out: u32, h_out: u32) -> Vec<f32> {
        let (w, h) = card.dimensions();
        let x0 = (box_frac.0 * w as f64).round().clamp(0.0, w as f64) as u32;
        let y0 = (box_frac.1 * h as f64).round().clamp(0.0, h as f64) as u32;
        let x1 = (box_frac.2 * w as f64).round().clamp(x0 as f64 + 1.0, w as f64) as u32;
        let y1 = (box_frac.3 * h as f64).round().clamp(y0 as f64 + 1.0, h as f64) as u32;
        let cropped = card
            .crop_imm(x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
            .resize_exact(w_out, h_out, FilterType::Lanczos3)
            .to_rgb8();
        let plane = (w_out * h_out) as usize;
        let mut out = vec![0.0f32; 3 * plane];
        for y in 0..h_out {
            for x in 0..w_out {
                let p = cropped.get_pixel(x, y).0;
                let idx = (y * w_out + x) as usize;
                out[idx] = p[0] as f32;
                out[plane + idx] = p[1] as f32;
                out[2 * plane + idx] = p[2] as f32;
            }
        }
        out
    }

    fn run_numread(&self, bands: &[Vec<f32>]) -> Option<Vec<LogProbs>> {
        let mut guard = self.num_sess.lock();
        let sess = self.ensure_session(&mut guard, "numread.onnx")?;
        let tensor = Tensor::from_array(([bands.len(), 3, BAND_H as usize, BAND_W as usize], bands.concat())).ok()?;
        let outputs = sess.run(ort::inputs!["bands" => tensor]).ok()?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>().ok()?;
        let (t_len, c_len) = (shape[1] as usize, shape[2] as usize);
        Some(
            data.chunks_exact(t_len * c_len)
                .map(|d| LogProbs { data: d.to_vec(), t_len, c_len })
                .collect(),
        )
    }

    fn art_vector(&self, card: &DynamicImage) -> Option<Vec<f32>> {
        self.art_vector_region(card, ART_REGION)
    }

    fn art_vector_region(&self, card: &DynamicImage, region: (f64, f64, f64, f64)) -> Option<Vec<f32>> {
        let crop = Self::norm_crop(card, region, 224);
        let tensor = Tensor::from_array(([1usize, 3, 224, 224], crop)).ok()?;
        let mut guard = self.art_sess.lock();
        let sess = self.ensure_session(&mut guard, "art.onnx")?;
        let outputs = sess.run(ort::inputs!["crops" => tensor]).ok()?;
        let (_, slice) = outputs[0].try_extract_tensor::<f32>().ok()?;
        Some(slice.to_vec())
    }

    /// Searches art index using an already-computed outer artwork vector; when top-1 similarity is
    /// borderline (< 0.78), averages with a tighter inner art crop to rescue glare-washed borders.
    fn search_art_with_vec(
        &self,
        idx: &ArtIndex,
        card: &DynamicImage,
        v1: &[f32],
        top_k: usize,
    ) -> Vec<(String, f32)> {
        let hits = idx.search(v1, top_k);
        if hits.first().is_some_and(|h| h.1 >= 0.78) {
            return hits;
        }
        let Some(v2) = self.art_vector_region(card, ART_INNER_REGION) else {
            return hits;
        };
        if v1.len() != v2.len() {
            return hits;
        }
        let n1 = v1.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-8;
        let n2 = v2.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-8;
        let avg: Vec<f32> = v1.iter().zip(v2.iter()).map(|(a, b)| a / n1 + b / n2).collect();
        let hits2 = idx.search(&avg, top_k);
        if hits2.first().is_some_and(|h2| hits.first().map_or(true, |h1| h2.1 > h1.1)) {
            hits2
        } else {
            hits
        }
    }

    fn search_art_with_fallback(&self, idx: &ArtIndex, card: &DynamicImage, top_k: usize) -> Option<Vec<(String, f32)>> {
        let v1 = self.art_vector_region(card, ART_REGION)?;
        Some(self.search_art_with_vec(idx, card, &v1, top_k))
    }

    fn get_art_index(&self) -> Option<Arc<ArtIndex>> {
        let mut guard = self.art_index.lock();
        if guard.is_none() {
            let override_path = self.data_dir.join("models").join("artindex.npz");
            let loaded = if override_path.is_file() {
                ArtIndex::load(&override_path)
            } else {
                None
            }
            .or_else(|| ArtIndex::load(&self.models_dir.join("artindex.npz")));
            *guard = loaded.map(Arc::new);
        }
        guard.clone()
    }

    pub fn reload_art_index(&self) {
        *self.art_index.lock() = None;
    }

    /// Whether a read can be taken: outright when it's ultra sure, else only if the card's artwork agrees.
    /// Caches upright/turned artwork vectors in `art_up`/`art_down` so `art.onnx` is never run twice per side.
    fn accept(
        &self,
        card: &DynamicImage,
        turned_card: Option<&DynamicImage>,
        read: &Decoded,
        rotated: bool,
        art_up: &mut Option<Option<Vec<f32>>>,
        art_down: &mut Option<Option<Vec<f32>>>,
    ) -> bool {
        let Some(ref number) = read.number else {
            return false;
        };
        let meta = &self.num_meta;
        let confident = read.sure >= meta.min_sure && read.gap >= meta.min_gap;
        if confident && read.sure >= meta.ultra_sure && read.gap >= meta.ultra_gap {
            return true;
        }
        if !confident && !(read.sure >= meta.art_sure && read.gap >= meta.art_gap) {
            return false;
        }
        let (Some(index), Some(title)) = (self.get_art_index(), self.store.title_of(number)) else {
            return true;
        };
        let vec_opt = if rotated {
            art_down.get_or_insert_with(|| {
                let owned_rot;
                let img = match turned_card {
                    Some(t) => t,
                    None => {
                        owned_rot = card.rotate180();
                        &owned_rot
                    }
                };
                self.art_vector(img)
            })
        } else {
            art_up.get_or_insert_with(|| self.art_vector(card))
        };
        match vec_opt.as_deref() {
            Some(vec) => index.fits(vec, &title),
            None => true,
        }
    }

    /// When no read can be taken on its own: the numbers of the cards whose artwork this is, scored against what the
    /// number reader saw (standard and Pendulum bands), reusing cached artwork vectors.
    #[allow(clippy::too_many_arguments)]
    fn recover_by_art(
        &self,
        card: &DynamicImage,
        turned_card: &DynamicImage,
        upright: &LogProbs,
        turned: &LogProbs,
        pendulum: Option<(&LogProbs, &LogProbs)>,
        art_up: &mut Option<Option<Vec<f32>>>,
        art_down: &mut Option<Option<Vec<f32>>>,
    ) -> Option<(String, bool)> {
        let index = self.get_art_index()?;
        let v_up = art_up.get_or_insert_with(|| self.art_vector(card)).as_deref()?;
        let mut hits = self.search_art_with_vec(&index, card, v_up, 40);
        if hits.first().map_or(true, |h| h.1 < ART_ROTATE_BELOW) {
            if let Some(v_down) = art_down.get_or_insert_with(|| self.art_vector(turned_card)).as_deref() {
                let other = self.search_art_with_vec(&index, turned_card, v_down, 40);
                if other.first().is_some_and(|o| hits.first().map_or(true, |h| o.1 > h.1)) {
                    hits = other;
                }
            }
        }
        let top = hits.first()?.1;
        let second = hits.get(1).map_or(0.0, |h| h.1);
        let art_is_sure = top >= ART_SURE && top - second >= ART_SURE_MARGIN;
        // Only the cards whose artwork matches about as well as the best: the rest's numbers are just lookalikes.
        let titles: Vec<String> = hits.iter().filter(|h| h.1 >= top - ART_NEAR).map(|h| h.0.clone()).collect();
        let candidates = self.store.numbers_for_titles(&titles);
        if candidates.is_empty() {
            return None;
        }
        let (min_sure, min_gap) = if art_is_sure { (-0.5, 1.5) } else { (-0.35, 1.0) };
        let accept_cand = |read: &Decoded| {
            (read.sure >= min_sure && read.gap >= min_gap)
                || (art_is_sure && read.sure >= -0.85 && (read.gap >= 6.0 || candidates.len() == 1))
        };

        let (up, down) = (score_candidates(upright, &candidates), score_candidates(turned, &candidates));
        let rotated = down.beats(&up);
        let read = if rotated { down } else { up };
        if accept_cand(&read) {
            return read.number.map(|n| (n, rotated));
        }

        // Also try Pendulum bottom-left bands when standard bands didn't pass.
        if let Some((p_up, p_down)) = pendulum {
            let (pu, pd) = (score_candidates(p_up, &candidates), score_candidates(p_down, &candidates));
            let p_rot = pd.beats(&pu);
            let p_read = if p_rot { pd } else { pu };
            if accept_cand(&p_read) {
                return p_read.number.map(|n| (n, p_rot));
            }
        }
        None
    }

    /// The number read off a straightened card, whether the card was upside down, and the likeliest raw read.
    fn find_number(&self, card: &DynamicImage) -> Option<(Option<(String, bool)>, Option<String>)> {
        let index = self.get_index();
        let owned = self.store.owned_set_codes();
        let region = number_region(card, NUMBER_REGION);
        let up_band = warp_band(&region, NUMBER_REGION, NUMBER_BAND, 0.0);
        let lp_up = self.run_numread(std::slice::from_ref(&up_band))?.pop()?;
        let raw = beam_search(&lp_up.data, lp_up.t_len, lp_up.c_len, 8)
            .first()
            .map(|b| b.0.clone())
            .filter(|s| !s.is_empty());
        let (min_sure, min_gap) = (self.num_meta.min_sure, self.num_meta.min_gap);
        let confident = |d: &Decoded| d.number.is_some() && d.sure >= min_sure && d.gap >= min_gap;
        let mut art_up: Option<Option<Vec<f32>>> = None;
        let mut art_down: Option<Option<Vec<f32>>> = None;

        let upright = decode(&lp_up, &index, &owned, min_sure, min_gap);
        if confident(&upright) && self.accept(card, None, &upright, false, &mut art_up, &mut art_down) {
            return Some((upright.number.map(|n| (n, false)), raw));
        }
        // Look again with the band a little higher and lower (a card cut slightly off), and upside down.
        let turned_card = card.rotate180();
        let turned_region = number_region(&turned_card, NUMBER_REGION);
        let mut extra = self.run_numread(&[
            warp_band(&region, NUMBER_REGION, NUMBER_BAND, -0.015),
            warp_band(&region, NUMBER_REGION, NUMBER_BAND, 0.015),
            warp_band(&turned_region, NUMBER_REGION, NUMBER_BAND, 0.0),
        ])?;
        let lp_turned = extra.pop()?;
        let tta_lp = if extra.len() == 2 {
            avg_log_probs(&[&lp_up, &extra[0], &extra[1]])
        } else {
            None
        };
        let (mut best, mut best_lp) = (upright, lp_up);
        for lp in extra {
            let read = decode(&lp, &index, &owned, min_sure, min_gap);
            if read.beats(&best) {
                (best, best_lp) = (read, lp);
            }
        }
        if let Some(ens_lp) = tta_lp {
            let ens_read = decode(&ens_lp, &index, &owned, min_sure, min_gap);
            if ens_read.beats(&best) {
                (best, best_lp) = (ens_read, ens_lp);
            }
        }
        let mut rotated = false;
        if !confident(&best) {
            let other = decode(&lp_turned, &index, &owned, min_sure, min_gap);
            if other.beats(&best) {
                (best, rotated) = (other, true);
            }
        }
        if self.accept(card, Some(&turned_card), &best, rotated, &mut art_up, &mut art_down) {
            return Some((best.number.map(|n| (n, rotated)), raw));
        }

        // Pendulum monsters print their number at the bottom left.
        let pendulum = self.run_numread(&[
            warp_band(&number_region(card, PENDULUM_REGION), PENDULUM_REGION, PENDULUM_BAND, 0.0),
            warp_band(&number_region(&turned_card, PENDULUM_REGION), PENDULUM_REGION, PENDULUM_BAND, 0.0),
        ])?;
        let (up, down) = (
            decode(&pendulum[0], &index, &owned, min_sure, min_gap),
            decode(&pendulum[1], &index, &owned, min_sure, min_gap),
        );
        let rotated = down.beats(&up);
        let read = if rotated { down } else { up };
        if self.accept(card, Some(&turned_card), &read, rotated, &mut art_up, &mut art_down) {
            return Some((read.number.map(|n| (n, rotated)), raw));
        }

        Some((
            self.recover_by_art(
                card,
                &turned_card,
                &best_lp,
                &lp_turned,
                Some((&pendulum[0], &pendulum[1])),
                &mut art_up,
                &mut art_down,
            ),
            raw,
        ))
    }

    pub fn read_number_with_quad(
        &self,
        img: &DynamicImage,
    ) -> (serde_json::Value, Option<[(f64, f64); 4]>) {
        self.touch();
        let rgb_owned;
        let rgb: &RgbImage = match img.as_rgb8() {
            Some(r) => r,
            None => {
                rgb_owned = img.to_rgb8();
                &rgb_owned
            }
        };
        let quad = self.detect_card_quad(rgb);
        let cropped = quad
            .and_then(|q| warp_quad_with_margin(rgb, q, CROP_MARGIN))
            .map(DynamicImage::ImageRgb8);
        let (out, _) = self.read_number_from_cropped(img, cropped.as_ref());
        (out, quad)
    }

    pub fn read_number(&self, img: &DynamicImage) -> (serde_json::Value, Option<DynamicImage>) {
        self.touch();
        let cropped = self.crop_card(img);
        self.read_number_from_cropped(img, cropped.as_ref())
            .pipe_with_crop(cropped)
    }

    fn read_number_from_cropped(
        &self,
        img: &DynamicImage,
        cropped: Option<&DynamicImage>,
    ) -> (serde_json::Value, bool) {
        let view = cropped.unwrap_or(img);
        let (found, raw) = self.find_number(view).unwrap_or((None, None));
        let (best_number, rotated) = match found {
            Some((n, r)) => (Some(n), r),
            None => (None, false),
        };

        let mut out = serde_json::json!({
            "number": best_number,
            "read": if best_number.is_some() { serde_json::Value::Null } else { raw.into() },
            "rarities": serde_json::Value::Null,
        });

        let Some(ref num) = best_number else {
            return (out, cropped.is_some());
        };

        let rotated_img = rotated.then(|| view.rotate180());
        let upright = rotated_img.as_ref().unwrap_or(view);
        let known_rarities = self.store.rarities_of(num);

        // When a card only exists in one rarity, skip rarity.onnx completely and return it directly.
        let (ed_res, rar_res) = if known_rarities.len() == 1 {
            let mut single = BTreeMap::new();
            single.insert(known_rarities[0].clone(), 1.0);
            (self.classify_edition(upright), Some(single))
        } else {
            // Run edition (365 KB) and rarity concurrently on separate sessions.
            std::thread::scope(|s| {
                let ed_handle = s.spawn(|| self.classify_edition(upright));
                let rar = self.score_rarity(upright);
                let ed = ed_handle.join().ok().flatten();
                (ed, rar)
            })
        };

        if let Some((is_first, prob)) = ed_res {
            if is_first == Some(true) {
                out["edition"] = serde_json::Value::String("first".to_string());
            }
            out["edition_score"] = serde_json::json!((prob * 10000.0).round() / 10000.0);
        }
        if let Some(scores) = rar_res {
            let masked = if known_rarities.len() > 1 {
                mask_rarity_scores(&scores, &known_rarities)
            } else {
                scores
            };
            out["rarities"] = serde_json::to_value(masked).unwrap();
        }
        (out, cropped.is_some())
    }

    pub fn classify_edition(&self, card: &DynamicImage) -> Option<(Option<bool>, f64)> {
        let upper = Self::extract_band(card, (0.04, 0.64, 0.52, 0.78), 192, 48);
        let lower = Self::extract_band(card, (0.04, 0.885, 0.54, 0.985), 192, 48);
        let half = 48 * 192;
        let mut stacked = vec![0.0f32; 3 * 2 * half];
        for c in 0..3 {
            let dst_base = c * 2 * half;
            stacked[dst_base..dst_base + half].copy_from_slice(&upper[c * half..(c + 1) * half]);
            stacked[dst_base + half..dst_base + 2 * half]
                .copy_from_slice(&lower[c * half..(c + 1) * half]);
        }
        let tensor = Tensor::from_array(([1usize, 3, 96, 192], stacked)).ok()?;
        let raw_logit = {
            let mut guard = self.ed_sess.lock();
            let sess = self.ensure_session(&mut guard, "edition.onnx")?;
            let outputs = sess.run(ort::inputs!["bands" => tensor]).ok()?;
            let (_, slice) = outputs[0].try_extract_tensor::<f32>().ok()?;
            slice[0] as f64
        };
        let logit = raw_logit / self.ed_meta.temp.max(0.05);
        let p = 1.0 / (1.0 + (-logit.clamp(-20.0, 20.0)).exp());
        let verdict = if p >= self.ed_meta.hi_prob {
            Some(true)
        } else if p <= self.ed_meta.lo_prob {
            Some(false)
        } else {
            None
        };
        Some((verdict, p))
    }

    fn norm_crop(card: &DynamicImage, region: (f64, f64, f64, f64), side: u32) -> Vec<f32> {
        let (w, h) = card.dimensions();
        let x0 = (region.0 * w as f64).round().clamp(0.0, w as f64) as u32;
        let y0 = (region.1 * h as f64).round().clamp(0.0, h as f64) as u32;
        let x1 = (region.2 * w as f64).round().clamp(x0 as f64 + 1.0, w as f64) as u32;
        let y1 = (region.3 * h as f64).round().clamp(y0 as f64 + 1.0, h as f64) as u32;
        let crop = card
            .crop_imm(x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
            .resize_exact(side, side, FilterType::Triangle)
            .to_rgb8();
        let mut out = Vec::with_capacity(3 * (side * side) as usize);
        norm_image_chw(&crop, side, &mut out);
        out
    }
}

/// Masks rarity probability map to only the rarities known for a card's printing and renormalizes.
pub fn mask_rarity_scores(
    scores: &BTreeMap<String, f64>,
    allowed: &[String],
) -> BTreeMap<String, f64> {
    if allowed.is_empty() {
        return scores.clone();
    }
    let allow_set: HashSet<&str> = allowed.iter().map(|s| s.as_str()).collect();
    let sum: f64 = scores
        .iter()
        .filter(|(k, _)| allow_set.contains(k.as_str()))
        .map(|(_, &v)| v.max(0.0))
        .sum();
    if sum <= 1e-12 {
        return scores.clone();
    }
    let mut out = BTreeMap::new();
    for (k, &v) in scores {
        if allow_set.contains(k.as_str()) {
            out.insert(k.clone(), ((v.max(0.0) / sum) * 10000.0).round() / 10000.0);
        } else {
            out.insert(k.clone(), 0.0);
        }
    }
    out
}

fn rgb_to_cv_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;
    let max_c = rf.max(gf).max(bf);
    let min_c = rf.min(gf).min(bf);
    let delta = max_c - min_c;
    let h = if delta == 0.0 {
        0.0
    } else if max_c == rf {
        30.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if max_c == gf {
        30.0 * (((bf - rf) / delta) + 2.0)
    } else {
        30.0 * (((rf - gf) / delta) + 4.0)
    };
    let s = if max_c > 0.0 { 255.0 * delta / max_c } else { 0.0 };
    (h, s, max_c)
}

fn percentile_f32(vals: &mut [f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let pos = (q / 100.0) * (vals.len().saturating_sub(1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(vals.len() - 1);
    let frac = (pos - lo as f64) as f32;
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

fn crop_resize_rgb(rgb: &RgbImage, region: (f64, f64, f64, f64), out_w: u32, out_h: u32) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let x0 = ((region.0 * w as f64).round() as i64).clamp(0, w as i64 - 1) as u32;
    let y0 = ((region.1 * h as f64).round() as i64).clamp(0, h as i64 - 1) as u32;
    let x1 = ((region.2 * w as f64).round() as i64).clamp(x0 as i64 + 1, w as i64) as u32;
    let y1 = ((region.3 * h as f64).round() as i64).clamp(y0 as i64 + 1, h as i64) as u32;
    let sub = image::imageops::crop_imm(rgb, x0, y0, x1 - x0, y1 - y0).to_image();
    image::imageops::resize(&sub, out_w, out_h, FilterType::Triangle)
}

fn gray_plane(img: &RgbImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let mut g = Vec::with_capacity((w * h) as usize);
    for p in img.pixels() {
        g.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
    }
    g
}

fn sobel_laplacian(g: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut gx = vec![0.0f32; n];
    let mut gy = vec![0.0f32; n];
    let mut lap = vec![0.0f32; n];
    let at = |y: isize, x: isize| -> f32 {
        let yy = y.clamp(0, h as isize - 1) as usize;
        let xx = x.clamp(0, w as isize - 1) as usize;
        g[yy * w + xx]
    };
    for y in 0..h {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let tl = at(yi - 1, xi - 1);
            let tc = at(yi - 1, xi);
            let tr = at(yi - 1, xi + 1);
            let ml = at(yi, xi - 1);
            let mc = at(yi, xi);
            let mr = at(yi, xi + 1);
            let bl = at(yi + 1, xi - 1);
            let bc = at(yi + 1, xi);
            let br = at(yi + 1, xi + 1);
            let idx = y * w + x;
            gx[idx] = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            gy[idx] = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            lap[idx] = tc + bc + ml + mr - 4.0 * mc;
        }
    }
    (gx, gy, lap)
}

fn mean_std(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let m = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    let v = vals.iter().map(|&x| { let d = x as f64 - m; d * d }).sum::<f64>() / n;
    (m as f32, v.max(0.0).sqrt() as f32)
}

fn foil_features(card: &DynamicImage) -> Vec<f32> {
    let rgb = card.to_rgb8();
    let mut out = Vec::with_capacity(29);

    // 1. Name strip (8 dims)
    let name = crop_resize_rgb(&rgb, (0.06, 0.04, 0.82, 0.115), 160, 28);
    let n_pix = (160 * 28) as f32;
    let (mut gold, mut silver, mut dark, mut bright) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut ns = Vec::with_capacity(160 * 28);
    let mut nv = Vec::with_capacity(160 * 28);
    for p in name.pixels() {
        let (h, s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        if h >= 14.0 && h <= 40.0 && s > 55.0 && v > 100.0 { gold += 1.0; }
        if s < 40.0 && v > 170.0 { silver += 1.0; }
        if v < 65.0 { dark += 1.0; }
        if v > 210.0 { bright += 1.0; }
        ns.push(s);
        nv.push(v);
    }
    let (ns_m, ns_s) = mean_std(&ns);
    let (nv_m, nv_s) = mean_std(&nv);
    out.extend_from_slice(&[
        gold / n_pix, silver / n_pix, dark / n_pix, bright / n_pix,
        ns_m / 255.0, ns_s / 255.0, nv_m / 255.0, nv_s / 255.0,
    ]);

    // 2. Artwork (12 dims)
    let art = crop_resize_rgb(&rgb, (0.12, 0.18, 0.88, 0.71), 160, 160);
    let ag = gray_plane(&art);
    let (gx, gy, lap) = sobel_laplacian(&ag, 160, 160);
    let (mut diag_sum, mut diag_n, mut axis_sum, mut axis_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    let (mut gd1_sum, mut gd2_sum) = (0.0f64, 0.0f64);
    let mut mags = Vec::with_capacity(160 * 160);
    let pi = std::f32::consts::PI;
    for i in 0..ag.len() {
        let x = gx[i];
        let y = gy[i];
        let mag = x.hypot(y);
        let ang = y.atan2(x).abs();
        mags.push(mag);
        gd1_sum += ((x + y) * 0.7071).abs() as f64;
        gd2_sum += ((x - y) * 0.7071).abs() as f64;
        if (ang - pi / 4.0).abs() < 0.25 || (ang - 3.0 * pi / 4.0).abs() < 0.25 {
            diag_sum += mag as f64;
            diag_n += 1;
        }
        if ang < 0.25 || (ang - pi / 2.0).abs() < 0.25 || (ang - pi).abs() < 0.25 {
            axis_sum += mag as f64;
            axis_n += 1;
        }
    }
    let diag_ratio = if diag_n > 0 && axis_n > 0 {
        ((diag_sum / diag_n as f64) / ((axis_sum / axis_n as f64) + 1e-4)) as f32
    } else {
        1.0
    };
    let gd_ratio = ((gd1_sum / ag.len() as f64) / ((gd2_sum / ag.len() as f64) + 1e-4)) as f32;
    let lap_abs_mean = lap.iter().map(|v| v.abs() as f64).sum::<f64>() as f32 / (ag.len() as f32);
    let (_, lap_std) = mean_std(&lap);
    let mag_p90 = percentile_f32(&mut mags, 90.0);
    let mag_p98 = percentile_f32(&mut mags, 98.0);
    let mut as_v = Vec::with_capacity(160 * 160);
    let mut av_v = Vec::with_capacity(160 * 160);
    let (mut low_s, mut hi_v) = (0.0f32, 0.0f32);
    for p in art.pixels() {
        let (_, s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        if s < 35.0 { low_s += 1.0; }
        if v > 235.0 { hi_v += 1.0; }
        as_v.push(s);
        av_v.push(v);
    }
    let (as_m, as_s) = mean_std(&as_v);
    let (av_m, av_s) = mean_std(&av_v);
    let a_pix = (160 * 160) as f32;
    out.extend_from_slice(&[
        diag_ratio, gd_ratio, lap_abs_mean / 255.0, lap_std / 255.0,
        mag_p90 / 255.0, mag_p98 / 255.0,
        as_m / 255.0, as_s / 255.0, av_m / 255.0, av_s / 255.0,
        low_s / a_pix, hi_v / a_pix,
    ]);

    // 3. Stars + attribute strip (5 dims)
    let stars = crop_resize_rgb(&rgb, (0.08, 0.115, 0.92, 0.185), 160, 24);
    let sg = gray_plane(&stars);
    let (_, _, slap) = sobel_laplacian(&sg, 160, 24);
    let slap_abs_mean = slap.iter().map(|v| v.abs() as f64).sum::<f64>() as f32 / (sg.len() as f32);
    let (_, slap_std) = mean_std(&slap);
    let (mut ss_sum, mut sv_sum, mut sv_hi) = (0.0f64, 0.0f64, 0.0f32);
    for p in stars.pixels() {
        let (_, s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        ss_sum += s as f64;
        sv_sum += v as f64;
        if v > 220.0 { sv_hi += 1.0; }
    }
    let s_pix = (160 * 24) as f32;
    out.extend_from_slice(&[
        slap_abs_mean / 255.0, slap_std / 255.0,
        (ss_sum as f32 / s_pix) / 255.0, (sv_sum as f32 / s_pix) / 255.0, sv_hi / s_pix,
    ]);

    // 4. Outer top border (4 dims)
    let border = crop_resize_rgb(&rgb, (0.06, 0.02, 0.94, 0.055), 120, 16);
    let (mut bgold, mut bs_sum) = (0.0f32, 0.0f64);
    let mut bv_v = Vec::with_capacity(120 * 16);
    for p in border.pixels() {
        let (h, s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        if h >= 14.0 && h <= 40.0 && s > 60.0 { bgold += 1.0; }
        bs_sum += s as f64;
        bv_v.push(v);
    }
    let b_pix = (120 * 16) as f32;
    let (bv_m, bv_s) = mean_std(&bv_v);
    out.extend_from_slice(&[bgold / b_pix, (bs_sum as f32 / b_pix) / 255.0, bv_m / 255.0, bv_s / 255.0]);

    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
    for v in &mut out {
        *v /= norm;
    }
    out
}

fn fft1d_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / (len as f32);
        let (wlen_r, wlen_i) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let (mut wr, mut wi) = (1.0f32, 0.0f32);
            for k in 0..(len / 2) {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
                let v_i = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + len / 2] = u_r - v_r;
                im[i + k + len / 2] = u_i - v_i;
                let next_r = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_r;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn fft2d_shifted_mag_128(plane: &[f32]) -> Vec<f32> {
    const N: usize = 128;
    let mut re = vec![0.0f32; N * N];
    let mut im = vec![0.0f32; N * N];
    let mean = plane.iter().map(|&v| v as f64).sum::<f64>() as f32 / (N * N) as f32;
    let hann: Vec<f32> = (0..N)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (N - 1) as f32).cos())
        .collect();
    for y in 0..N {
        for x in 0..N {
            re[y * N + x] = (plane[y * N + x] - mean) * hann[y] * hann[x];
        }
    }
    for y in 0..N {
        fft1d_radix2(&mut re[y * N..(y + 1) * N], &mut im[y * N..(y + 1) * N]);
    }
    let mut col_r = [0.0f32; N];
    let mut col_i = [0.0f32; N];
    for x in 0..N {
        for y in 0..N {
            col_r[y] = re[y * N + x];
            col_i[y] = im[y * N + x];
        }
        fft1d_radix2(&mut col_r, &mut col_i);
        for y in 0..N {
            re[y * N + x] = col_r[y];
            im[y * N + x] = col_i[y];
        }
    }
    let mut spec = vec![0.0f32; N * N];
    for y in 0..N {
        let sy = (y + N / 2) % N;
        for x in 0..N {
            let sx = (x + N / 2) % N;
            spec[sy * N + sx] = re[y * N + x].hypot(im[y * N + x]);
        }
    }
    spec
}

fn fft_foil_features(card: &DynamicImage) -> Vec<f32> {
    const N: usize = 128;
    let rgb = card.to_rgb8();
    let art = crop_resize_rgb(&rgb, (0.12, 0.18, 0.88, 0.71), N as u32, N as u32);
    let ag = gray_plane(&art);
    let asat: Vec<f32> = art.pixels().map(|p| rgb_to_cv_hsv(p[0], p[1], p[2]).1).collect();
    let spec = fft2d_shifted_mag_128(&ag);
    let sspec = fft2d_shifted_mag_128(&asat);

    let pi = std::f32::consts::PI;
    let (mut total, mut stotal) = (1e-6f64, 1e-6f64);
    let (mut mid_sum, mut hi_sum, mut hi_diag_sum, mut hi_axis_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut mid_diag_sum, mut mid_diag_n, mut mid_axis_sum, mut mid_axis_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    let (mut hi_diag_n, mut hi_axis_n) = (0usize, 0usize);
    let (mut e45_sum, mut e45_n, mut e135_sum, mut e135_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    let (mut smid_sum, mut shi_sum, mut smid_diag_sum, mut smid_axis_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut mid_vals = Vec::with_capacity(4096);
    let mut hi_vals = Vec::with_capacity(8192);

    for y in 0..N {
        let dy = y as f32 - 64.0;
        for x in 0..N {
            let dx = x as f32 - 64.0;
            let rad = dx.hypot(dy);
            if rad < 4.0 { continue; }
            let idx = y * N + x;
            let v = spec[idx];
            let sv = sspec[idx];
            total += v as f64;
            stotal += sv as f64;
            let ang = dy.atan2(dx);
            let aang = ang.abs();
            let is_diag = (aang - pi / 4.0).abs() < 0.22 || (aang - 3.0 * pi / 4.0).abs() < 0.22;
            let is_axis = aang < 0.22 || (aang - pi / 2.0).abs() < 0.22 || (aang - pi).abs() < 0.22;
            if rad >= 8.0 && rad < 28.0 {
                mid_sum += v as f64;
                smid_sum += sv as f64;
                mid_vals.push(v);
                if is_diag { mid_diag_sum += v as f64; smid_diag_sum += sv as f64; mid_diag_n += 1; }
                if is_axis { mid_axis_sum += v as f64; smid_axis_sum += sv as f64; mid_axis_n += 1; }
                if (ang - pi / 4.0).abs() < 0.22 { e45_sum += v as f64; e45_n += 1; }
                if (ang + pi / 4.0).abs() < 0.22 { e135_sum += v as f64; e135_n += 1; }
            } else if rad >= 28.0 && rad < 58.0 {
                hi_sum += v as f64;
                shi_sum += sv as f64;
                hi_vals.push(v);
                if is_diag { hi_diag_sum += v as f64; hi_diag_n += 1; }
                if is_axis { hi_axis_sum += v as f64; hi_axis_n += 1; }
            }
        }
    }
    let avg = |s: f64, n: usize| if n > 0 { s / n as f64 } else { 0.0 };
    let mid_diag = avg(mid_diag_sum, mid_diag_n);
    let mid_axis = avg(mid_axis_sum, mid_axis_n);
    let hi_diag = avg(hi_diag_sum, hi_diag_n);
    let hi_axis = avg(hi_axis_sum, hi_axis_n);
    let e45 = avg(e45_sum, e45_n);
    let e135 = avg(e135_sum, e135_n);
    let smid_diag = avg(smid_diag_sum, mid_diag_n);
    let smid_axis = avg(smid_axis_sum, mid_axis_n);
    let mid_mean = avg(mid_sum, mid_vals.len()) as f32;
    let hi_mean = avg(hi_sum, hi_vals.len()) as f32;
    let mid_p99 = percentile_f32(&mut mid_vals, 99.0);
    let hi_p99 = percentile_f32(&mut hi_vals, 99.0);

    let mut out = vec![
        (mid_diag / (mid_axis + 1e-4)) as f32,
        (hi_diag / (hi_axis + 1e-4)) as f32,
        (e45 / (e135 + 1e-4)) as f32,
        (mid_sum / total) as f32,
        (hi_sum / total) as f32,
        (hi_diag_sum / total) as f32,
        (hi_axis_sum / total) as f32,
        mid_p99 / (mid_mean + 1e-4),
        hi_p99 / (hi_mean + 1e-4),
        (smid_sum / stotal) as f32,
        (shi_sum / stotal) as f32,
        (smid_diag / (smid_axis + 1e-4)) as f32,
    ];
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
    for v in &mut out {
        *v /= norm;
    }
    out
}

impl VisionEngine {
    pub fn extract_rarity_features(&self, card: &DynamicImage) -> Option<Vec<f32>> {
        self.touch();
        let regions = [
            (0.06, 0.04, 0.82, 0.115),
            ART_REGION,
            (0.0, 0.0, 1.0, 1.0),
            (0.06, 0.11, 0.94, 0.20),
        ];
        let mut batch = Vec::with_capacity(4 * 3 * 224 * 224);
        for r in regions {
            batch.extend_from_slice(&Self::norm_crop(card, r, 224));
        }
        let tensor = Tensor::from_array(([4usize, 3, 224, 224], batch)).ok()?;
        let (dim, data_owned) = {
            let mut guard = self.rar_sess.lock();
            let sess = self.ensure_session(&mut guard, "rarity.onnx")?;
            let outputs = sess.run(ort::inputs!["crops" => tensor]).ok()?;
            let (shape, data) = outputs[0].try_extract_tensor::<f32>().ok()?;
            (shape[1] as usize, data.to_vec())
        };
        let mut feat = Vec::with_capacity(4 * dim + 41);
        for i in 0..4 {
            let row = &data_owned[i * dim..(i + 1) * dim];
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
            for &v in row {
                feat.push(v / norm);
            }
        }
        feat.extend_from_slice(&foil_features(card));
        feat.extend_from_slice(&fft_foil_features(card));
        Some(feat)
    }

    pub fn search_art(&self, card: &DynamicImage, top_k: usize) -> Option<Vec<(String, f32)>> {
        self.touch();
        let idx = self.get_art_index()?;
        self.search_art_with_fallback(&idx, card, top_k)
    }

    /// Reads the raw CTC card number without a database lexicon (for standalone CLI / Hugging Face inference).
    pub fn raw_number_read(&self, card: &DynamicImage) -> Option<(String, f64, bool)> {
        self.touch();
        let region = number_region(card, NUMBER_REGION);
        let bands = vec![
            warp_band(&region, NUMBER_REGION, NUMBER_BAND, 0.0),
            warp_band(&region, NUMBER_REGION, NUMBER_BAND, -0.015),
            warp_band(&region, NUMBER_REGION, NUMBER_BAND, 0.015),
        ];
        let lps = self.run_numread(&bands)?;
        let ens = avg_log_probs(&[&lps[0], &lps[1], &lps[2]])?;
        let mut best = beam_search(&ens.data, ens.t_len, ens.c_len, 8)
            .into_iter()
            .next()
            .map(|(s, sc)| (s, sc, false))
            .unwrap_or_default();

        let looks_like_num = |s: &str| {
            s.contains('-') && s.len() >= 5 && s.chars().any(|c| c.is_ascii_digit())
        };
        if !looks_like_num(&best.0) {
            let turned = card.rotate180();
            let turned_reg = number_region(&turned, NUMBER_REGION);
            let pend_up = number_region(card, PENDULUM_REGION);
            let pend_dn = number_region(&turned, PENDULUM_REGION);
            let extra = self.run_numread(&[
                warp_band(&turned_reg, NUMBER_REGION, NUMBER_BAND, 0.0),
                warp_band(&pend_up, PENDULUM_REGION, PENDULUM_BAND, 0.0),
                warp_band(&pend_dn, PENDULUM_REGION, PENDULUM_BAND, 0.0),
            ])?;
            for (lp, rot) in [(&extra[0], true), (&extra[1], false), (&extra[2], true)] {
                if let Some((s, sc)) = beam_search(&lp.data, lp.t_len, lp.c_len, 8).into_iter().next() {
                    if (looks_like_num(&s) && !looks_like_num(&best.0))
                        || (looks_like_num(&s) == looks_like_num(&best.0) && sc > best.1)
                    {
                        best = (s, sc, rot);
                    }
                }
            }
        }
        (!best.0.is_empty()).then_some(best)
    }

    pub fn bench_model(&self, onnx_name: &str, input_name: &str, shape: &[usize], runs: usize) -> Result<f64, String> {
        self.touch();
        let n_elems: usize = shape.iter().product();
        let data = vec![0.0f32; n_elems];
        let path = self.models_dir.join(onnx_name);
        if !path.is_file() {
            return Err(format!("missing {}", path.display()));
        }
        let threads = std::env::var("IRIS_ONNX_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(2);
        let mut sess = open_session(&path, threads)
            .ok_or_else(|| format!("failed to load {}", path.display()))?;
        for _ in 0..2 {
            let t = Tensor::from_array((shape.to_vec(), data.clone())).map_err(|e| e.to_string())?;
            sess.run(ort::inputs![input_name => t]).map_err(|e| e.to_string())?;
        }
        let mut times = Vec::with_capacity(runs.max(1));
        for _ in 0..runs.max(1) {
            let t = Tensor::from_array((shape.to_vec(), data.clone())).map_err(|e| e.to_string())?;
            let t0 = std::time::Instant::now();
            sess.run(ort::inputs![input_name => t]).map_err(|e| e.to_string())?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        Ok(times[times.len() / 2])
    }

    fn score_rarity_from_features(&self, mut feat: Vec<f32>) -> Option<BTreeMap<String, f64>> {
        let head_guard = self.rar_head.read();
        let head = head_guard.as_ref()?;
        let expected = head.weight.first().map(|w| w.len()).unwrap_or(0);
        if expected > 0 && feat.len() > expected {
            feat.truncate(expected);
        } else if feat.len() < expected {
            feat.resize(expected, 0.0);
        }
        let mut logits = Vec::with_capacity(head.classes.len());
        let mut max_l = f64::NEG_INFINITY;
        for (i, w_row) in head.weight.iter().enumerate() {
            let mut s = head.bias.get(i).copied().unwrap_or(0.0) as f64;
            for (a, b) in w_row.iter().zip(feat.iter()) {
                s += (*a as f64) * (*b as f64);
            }
            if s > max_l {
                max_l = s;
            }
            logits.push(s);
        }
        let exp_sum: f64 = logits.iter().map(|l| (l - max_l).exp()).sum();
        let mut out = BTreeMap::new();
        for (cls, l) in head.classes.iter().zip(logits.iter()) {
            let p = ((l - max_l).exp() / exp_sum * 10000.0).round() / 10000.0;
            out.insert(cls.clone(), p);
        }
        Some(out)
    }

    pub fn score_rarity(&self, card: &DynamicImage) -> Option<BTreeMap<String, f64>> {
        let feat = self.extract_rarity_features(card)?;
        self.score_rarity_from_features(feat)
    }

    /// Pools rarity feature vectors across multiple frames (e.g. tilted under light) before scoring,
    /// reducing single-frame holo glare ambiguity with zero retraining.
    pub fn score_rarity_multi(&self, cards: &[DynamicImage]) -> Option<BTreeMap<String, f64>> {
        if cards.is_empty() {
            return None;
        }
        if cards.len() == 1 {
            return self.score_rarity(&cards[0]);
        }
        let mut sum: Vec<f32> = Vec::new();
        let mut count = 0usize;
        for card in cards {
            if let Some(f) = self.extract_rarity_features(card) {
                if sum.is_empty() {
                    sum = f;
                } else if sum.len() == f.len() {
                    for (a, b) in sum.iter_mut().zip(f.iter()) {
                        *a += *b;
                    }
                }
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let inv = 1.0 / count as f32;
        for v in &mut sum {
            *v *= inv;
        }
        Self::renorm_rarity_blocks(&mut sum);
        self.score_rarity_from_features(sum)
    }

    pub(crate) fn renorm_rarity_blocks(feat: &mut [f32]) {
        let l2_block = |slice: &mut [f32]| {
            let norm = slice.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-8;
            for v in slice {
                *v /= norm;
            }
        };
        let total = feat.len();
        let (crop_dim, foil_dims) = if total > 41 && (total - 41) % 16 == 0 {
            ((total - 41) / 4, (29usize, 12usize))
        } else if total > 29 && (total - 29) % 16 == 0 {
            ((total - 29) / 4, (29usize, 0usize))
        } else {
            return;
        };
        for i in 0..4 {
            l2_block(&mut feat[i * crop_dim..(i + 1) * crop_dim]);
        }
        let base = 4 * crop_dim;
        l2_block(&mut feat[base..base + foil_dims.0]);
        if foil_dims.1 > 0 {
            l2_block(&mut feat[base + foil_dims.0..base + foil_dims.0 + foil_dims.1]);
        }
    }

    pub fn sure_art_title(&self, img: &DynamicImage) -> Option<String> {
        self.touch();
        let idx = self.get_art_index()?;
        let cropped = self.crop_card(img);
        let view = cropped.as_ref().unwrap_or(img);
        let hits = self.search_art_with_fallback(&idx, view, 2)?;
        let (top_t, top_s) = hits.first()?;
        let second_s = hits.get(1).map(|x| x.1).unwrap_or(0.0);
        if *top_s >= 0.76 && (*top_s - second_s) >= 0.08 {
            Some(top_t.clone())
        } else {
            None
        }
    }

    /// Runs number, edition, and (when relevant) rarity models on a saved card photo without mutating the card.
    pub fn check_card_photo(
        &self,
        img: &DynamicImage,
        saved_number: &str,
        listed_rarities: &[String],
    ) -> CardPhotoCheck {
        self.touch();
        let cropped = trim_display_to_ml_crop(img).or_else(|| self.crop_card(img));
        let view = cropped.as_ref().unwrap_or(img);
        let (found, _) = self.find_number(view).unwrap_or((None, None));
        let (number, rotated) = match found {
            Some((n, r)) => (Some(n), r),
            None => (None, false),
        };
        let rotated_img = rotated.then(|| view.rotate180());
        let upright = rotated_img.as_ref().unwrap_or(view);
        let number_matches = number.as_deref().map_or(true, |n| {
            let norm = |s: &str| {
                s.chars()
                    .filter(|c| *c != '-')
                    .map(|c| c.to_ascii_uppercase())
                    .collect::<String>()
            };
            norm(n) == norm(saved_number)
        });
        let (ed_res, rar_res) = if number_matches && listed_rarities.len() > 1 {
            std::thread::scope(|s| {
                let ed_handle = s.spawn(|| self.classify_edition(upright));
                let rar = self.score_rarity(upright);
                (ed_handle.join().ok().flatten(), rar)
            })
        } else {
            (self.classify_edition(upright), None)
        };
        let edition = ed_res.and_then(|(verdict, _)| match verdict {
            Some(true) => Some("first".to_string()),
            Some(false) => Some("unlimited".to_string()),
            None => None,
        });
        let rarity = rar_res.and_then(|scores| {
            listed_rarities
                .iter()
                .filter_map(|r| scores.get(r).map(|&s| (r, s)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(r, _)| r.clone())
        });
        CardPhotoCheck { number, edition, rarity }
    }
}

trait PipeCrop {
    fn pipe_with_crop(self, cropped: Option<DynamicImage>) -> (serde_json::Value, Option<DynamicImage>);
}

impl PipeCrop for (serde_json::Value, bool) {
    fn pipe_with_crop(self, cropped: Option<DynamicImage>) -> (serde_json::Value, Option<DynamicImage>) {
        (self.0, cropped)
    }
}

/// If a saved photo already matches `DISPLAY_CROP_MARGIN`, center-trims it to `CROP_MARGIN` without running `cardcrop-web.onnx`.
fn trim_display_to_ml_crop(img: &DynamicImage) -> Option<DynamicImage> {
    const DISPLAY_RATIO: f64 =
        (CARD_RATIO + 2.0 * DISPLAY_CROP_MARGIN) / (1.0 + 2.0 * DISPLAY_CROP_MARGIN);
    const TRIM_FRAC: f64 =
        (DISPLAY_CROP_MARGIN - CROP_MARGIN) / (1.0 + 2.0 * DISPLAY_CROP_MARGIN);
    let (w, h) = img.dimensions();
    if w < 200 || h < 280 {
        return None;
    }
    if ((h as f64 / w as f64) - DISPLAY_RATIO).abs() > 0.012 {
        return None;
    }
    let trim = (w as f64 * TRIM_FRAC).round() as u32;
    if trim * 2 >= w || trim * 2 >= h {
        return None;
    }
    Some(img.crop_imm(trim, trim, w - 2 * trim, h - 2 * trim))
}

#[derive(Debug, Clone, Default)]
pub struct CardPhotoCheck {
    pub number: Option<String>,
    pub edition: Option<String>,
    pub rarity: Option<String>,
}
