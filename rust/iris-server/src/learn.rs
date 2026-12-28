//! Pure-Rust online head learning (rarity) and artindex.npz builder.
//!
//! Mirrors `app/raritylearn.py` and `tools/build_artindex.py` using
//! the exact same feature extraction and ONNX backbones as production inference in `vision.rs`.
//! Learned heads are written atomically under `<data_dir>/models/` so they
//! work even when `/srv/models` is mounted read-only on the NAS.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::Utc;
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::photos::decode_photo;
use crate::store::Store;
use crate::vision::{RarityHead, VisionEngine};

// --- Rarity learner constants (matching app/raritylearn.py) ---

pub const RARITY_C: f64 = 0.05;
pub const RARITY_FOIL_DIM: usize = 29;
pub const RARITY_FFT_FOIL_DIM: usize = 12;
pub const RARITY_FOIL_BOOST: f32 = 2.0;
pub const RARITY_PRIOR_ALPHA: f32 = 0.35;
pub const RARITY_STEPS: usize = 600;
pub const RARITY_FOLDS: usize = 5;

pub(crate) fn round7(v: f32) -> f32 {
    (v as f64 * 1e7).round() as f32 / 1e7
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|s| s.to_str()).unwrap_or("tmp"),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Deterministic fold index in `0..folds` from a card key.
fn card_fold(key: &str, folds: usize) -> usize {
    let digest = Sha256::digest(key.as_bytes());
    let v = u64::from_be_bytes(digest[..8].try_into().unwrap());
    (v as usize) % folds
}

// --- Rarity multinomial logistic regression (app/raritylearn.py) ---

#[derive(Clone, Debug)]
pub struct RarityPrior {
    pub classes: Vec<String>,
    pub weight: Vec<Vec<f32>>,
    pub bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct FittedRarity {
    pub classes: Vec<String>,
    pub weight: Vec<Vec<f32>>,
    pub bias: Vec<f32>,
}

pub fn foil_feature_scale(d: usize) -> Option<Vec<f32>> {
    let total_foil = RARITY_FOIL_DIM + RARITY_FFT_FOIL_DIM;
    let foil_dims = if d > total_foil * 2 && (d - total_foil) % 16 == 0 {
        total_foil
    } else if d > RARITY_FOIL_DIM * 2 && (d - RARITY_FOIL_DIM) % 16 == 0 {
        RARITY_FOIL_DIM
    } else if d > RARITY_FOIL_DIM * 2 {
        RARITY_FOIL_DIM
    } else {
        return None;
    };
    if (RARITY_FOIL_BOOST - 1.0).abs() < 1e-6 {
        return None;
    }
    let mut fs = vec![1.0f32; d];
    for v in &mut fs[d - foil_dims..] {
        *v = RARITY_FOIL_BOOST;
    }
    Some(fs)
}

/// Multinomial logistic regression on standardised features with optional prior shrinkage,
/// folded back to raw feature space. Uses the dual `(n x n)` Gram formulation when `n < d`.
pub fn fit_rarity(
    x: &[Vec<f32>],
    y: &[String],
    weight: f64,
    prior: Option<&RarityPrior>,
    prior_alpha: f32,
    feature_scale: Option<&[f32]>,
) -> Result<FittedRarity, String> {
    let n = x.len();
    if n == 0 || y.len() != n {
        return Err("empty or mismatched rarity dataset".into());
    }
    let d = x[0].len();
    if d == 0 || x.iter().any(|r| r.len() != d) {
        return Err("inconsistent rarity feature dimensions".into());
    }

    let mut classes: Vec<String> = y.iter().cloned().collect::<HashSet<_>>().into_iter().collect();
    classes.sort();
    let c_len = classes.len();
    if c_len < 2 {
        return Err("need at least 2 distinct rarities to fit head".into());
    }
    let cls_idx: HashMap<&str, usize> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();

    // Mean & std per feature
    let mut mean = vec![0.0f64; d];
    for row in x {
        for (j, &v) in row.iter().enumerate() {
            mean[j] += v as f64;
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let mut var = vec![0.0f64; d];
    for row in x {
        for (j, &v) in row.iter().enumerate() {
            let diff = v as f64 - mean[j];
            var[j] += diff * diff;
        }
    }
    let mut eff_scale = vec![1.0f32; d];
    for j in 0..d {
        let mut s = (var[j] / n as f64).sqrt() as f32;
        if s == 0.0 || !s.is_finite() {
            s = 1.0;
        }
        let fs = feature_scale.and_then(|f| f.get(j).copied()).unwrap_or(1.0);
        eff_scale[j] = s / fs;
    }
    let mean_f: Vec<f32> = mean.iter().map(|&v| v as f32).collect();

    // Standardised flat matrix Z (n x d)
    let mut z = vec![0.0f32; n * d];
    for i in 0..n {
        let off = i * d;
        for j in 0..d {
            z[off + j] = (x[i][j] - mean_f[j]) / eff_scale[j];
        }
    }

    // One-hot targets Y (n x c_len)
    let mut y_oh = vec![0.0f32; n * c_len];
    for (i, label) in y.iter().enumerate() {
        y_oh[i * c_len + cls_idx[label.as_str()]] = 1.0;
    }

    // Prior mapping
    let mut w_prior = vec![0.0f32; d * c_len];
    let mut b_prior = vec![0.0f32; c_len];
    let mut prior_map: BTreeMap<String, (&[f32], f32)> = BTreeMap::new();
    if let Some(p) = prior {
        if prior_alpha > 0.0 && p.weight.first().map(|r| r.len()) == Some(d) {
            for (idx, c) in p.classes.iter().enumerate() {
                if let (Some(w_row), Some(&b_val)) = (p.weight.get(idx), p.bias.get(idx)) {
                    prior_map.insert(c.clone(), (w_row.as_slice(), b_val));
                }
            }
            for (j, c) in classes.iter().enumerate() {
                if let Some(&(w_raw, b_raw)) = prior_map.get(c) {
                    let mut wm = 0.0f64;
                    for k in 0..d {
                        w_prior[k * c_len + j] = prior_alpha * w_raw[k] * eff_scale[k];
                        wm += (w_raw[k] as f64) * (mean_f[k] as f64);
                    }
                    b_prior[j] = prior_alpha * (b_raw + wm as f32);
                }
            }
        }
    }

    let l2 = (weight / n as f64) as f32;
    let inv_n = 1.0f32 / n as f32;

    // Solve for standardised W (d x c_len) and b (c_len)
    let z_view = ArrayView2::from_shape((n, d), &z).unwrap();
    let (w_std, b_std) = if n < d {
        // Gram matrix K = Z @ Z.T (n x n) via SIMD GEMM
        let mut k_mat = vec![0.0f32; n * n];
        {
            let mut k_view = ArrayViewMut2::from_shape((n, n), &mut k_mat).unwrap();
            general_mat_mul(1.0, &z_view, &z_view.t(), 0.0, &mut k_view);
        }
        // base_logits = Z @ W_prior (n x c_len)
        let mut base_logits = vec![0.0f32; n * c_len];
        if !prior_map.is_empty() {
            let wp_view = ArrayView2::from_shape((d, c_len), &w_prior).unwrap();
            let mut bl_view = ArrayViewMut2::from_shape((n, c_len), &mut base_logits).unwrap();
            general_mat_mul(1.0, &z_view, &wp_view, 0.0, &mut bl_view);
        }
        let k_view = ArrayView2::from_shape((n, n), &k_mat).unwrap();
        // Power iteration for largest eigenvalue of K
        let mut u = vec![1.0f32; n];
        let mut ku = vec![0.0f32; n];
        for _ in 0..30 {
            for i in 0..n {
                let row = &k_mat[i * n..(i + 1) * n];
                let mut s = 0.0f32;
                for j in 0..n {
                    s += row[j] * u[j];
                }
                ku[i] = s;
            }
            let norm = ku.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
            for i in 0..n {
                u[i] = ku[i] / norm;
            }
        }
        let mut uku = 0.0f64;
        for i in 0..n {
            let row = &k_mat[i * n..(i + 1) * n];
            let mut s = 0.0f64;
            for j in 0..n {
                s += (row[j] as f64) * (u[j] as f64);
            }
            uku += (u[i] as f64) * s;
        }
        let step = (1.0 / (0.5 * uku / n as f64 + l2 as f64)) as f32;

        let mut a = vec![0.0f32; n * c_len];
        let mut ap = vec![0.0f32; n * c_len];
        let mut al = vec![0.0f32; n * c_len];
        let mut b = b_prior.clone();
        let mut bp = b_prior.clone();
        let mut bl = vec![0.0f32; c_len];
        let mut p = vec![0.0f32; n * c_len];

        for t in 1..=RARITY_STEPS {
            let mom = (t - 1) as f32 / (t + 2) as f32;
            for idx in 0..a.len() {
                al[idx] = a[idx] + mom * (a[idx] - ap[idx]);
            }
            for c in 0..c_len {
                bl[c] = b[c] + mom * (b[c] - bp[c]);
            }
            // P = K @ Al via SIMD GEMM
            {
                let al_view = ArrayView2::from_shape((n, c_len), &al).unwrap();
                let mut p_view = ArrayViewMut2::from_shape((n, c_len), &mut p).unwrap();
                general_mat_mul(1.0, &k_view, &al_view, 0.0, &mut p_view);
            }
            for i in 0..n {
                let pout = &mut p[i * c_len..(i + 1) * c_len];
                let base = &base_logits[i * c_len..(i + 1) * c_len];
                let mut mx = f32::NEG_INFINITY;
                for c in 0..c_len {
                    let val = pout[c] + base[c] + bl[c];
                    pout[c] = val;
                    if val > mx {
                        mx = val;
                    }
                }
                let mut esum = 0.0f32;
                for v in pout.iter_mut() {
                    *v = (*v - mx).exp();
                    esum += *v;
                }
                let inv_esum = 1.0 / esum;
                let yi = &y_oh[i * c_len..(i + 1) * c_len];
                for c in 0..c_len {
                    pout[c] = (pout[c] * inv_esum - yi[c]) * inv_n;
                }
            }
            ap.copy_from_slice(&a);
            bp.copy_from_slice(&b);
            let mut p_sum = vec![0.0f32; c_len];
            for i in 0..n {
                let pi = &p[i * c_len..(i + 1) * c_len];
                for c in 0..c_len {
                    p_sum[c] += pi[c];
                }
            }
            for c in 0..c_len {
                b[c] = bl[c] - step * p_sum[c];
            }
            for idx in 0..a.len() {
                a[idx] = al[idx] - step * (p[idx] + l2 * al[idx]);
            }
        }

        // W = W_prior + Z.T @ A via SIMD GEMM
        let mut w = w_prior;
        {
            let a_view = ArrayView2::from_shape((n, c_len), &a).unwrap();
            let mut w_view = ArrayViewMut2::from_shape((d, c_len), &mut w).unwrap();
            general_mat_mul(1.0, &z_view.t(), &a_view, 1.0, &mut w_view);
        }
        (w, b)
    } else {
        // Primal power iteration for largest singular value squared of Z
        let mut v = vec![1.0f32; d];
        let mut zv = vec![0.0f32; n];
        for _ in 0..30 {
            for i in 0..n {
                let zi = &z[i * d..(i + 1) * d];
                let mut s = 0.0f32;
                for k in 0..d {
                    s += zi[k] * v[k];
                }
                zv[i] = s;
            }
            v.fill(0.0);
            for i in 0..n {
                let zi = &z[i * d..(i + 1) * d];
                let zvi = zv[i];
                for k in 0..d {
                    v[k] += zi[k] * zvi;
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
        }
        let mut zv_norm2 = 0.0f64;
        for i in 0..n {
            let zi = &z[i * d..(i + 1) * d];
            let mut s = 0.0f64;
            for k in 0..d {
                s += (zi[k] as f64) * (v[k] as f64);
            }
            zv_norm2 += s * s;
        }
        let step = (1.0 / (0.5 * zv_norm2 / n as f64 + l2 as f64)) as f32;

        let mut w = w_prior.clone();
        let mut wp = w_prior.clone();
        let mut wl = vec![0.0f32; d * c_len];
        let mut b = b_prior.clone();
        let mut bp = b_prior.clone();
        let mut bl = vec![0.0f32; c_len];
        let mut p = vec![0.0f32; n * c_len];
        let mut grad = vec![0.0f32; d * c_len];

        for t in 1..=RARITY_STEPS {
            let mom = (t - 1) as f32 / (t + 2) as f32;
            for idx in 0..w.len() {
                wl[idx] = w[idx] + mom * (w[idx] - wp[idx]);
            }
            for c in 0..c_len {
                bl[c] = b[c] + mom * (b[c] - bp[c]);
            }
            {
                let wl_view = ArrayView2::from_shape((d, c_len), &wl).unwrap();
                let mut p_view = ArrayViewMut2::from_shape((n, c_len), &mut p).unwrap();
                general_mat_mul(1.0, &z_view, &wl_view, 0.0, &mut p_view);
            }
            for i in 0..n {
                let pout = &mut p[i * c_len..(i + 1) * c_len];
                let mut mx = f32::NEG_INFINITY;
                for c in 0..c_len {
                    let val = pout[c] + bl[c];
                    pout[c] = val;
                    if val > mx {
                        mx = val;
                    }
                }
                let mut esum = 0.0f32;
                for val in pout.iter_mut() {
                    *val = (*val - mx).exp();
                    esum += *val;
                }
                let inv_esum = 1.0 / esum;
                let yi = &y_oh[i * c_len..(i + 1) * c_len];
                for c in 0..c_len {
                    pout[c] = (pout[c] * inv_esum - yi[c]) * inv_n;
                }
            }
            {
                let p_view = ArrayView2::from_shape((n, c_len), &p).unwrap();
                let mut g_view = ArrayViewMut2::from_shape((d, c_len), &mut grad).unwrap();
                general_mat_mul(1.0, &z_view.t(), &p_view, 0.0, &mut g_view);
            }
            let mut p_sum = vec![0.0f32; c_len];
            for i in 0..n {
                let pi = &p[i * c_len..(i + 1) * c_len];
                for c in 0..c_len {
                    p_sum[c] += pi[c];
                }
            }
            wp.copy_from_slice(&w);
            bp.copy_from_slice(&b);
            for idx in 0..w.len() {
                w[idx] = wl[idx] - step * (grad[idx] + l2 * (wl[idx] - w_prior[idx]));
            }
            for c in 0..c_len {
                b[c] = bl[c] - step * p_sum[c];
            }
        }
        (w, b)
    };

    // Fold back to raw feature space
    let mut w_out = vec![vec![0.0f32; d]; c_len];
    let mut b_out = vec![0.0f32; c_len];
    for c in 0..c_len {
        let mut dot_m = 0.0f64;
        for j in 0..d {
            let wv = w_std[j * c_len + c] / eff_scale[j];
            w_out[c][j] = wv;
            dot_m += (wv as f64) * (mean_f[j] as f64);
        }
        b_out[c] = b_std[c] - dot_m as f32;
    }

    // Merge unseen prior classes for zero-shot prediction
    let seen_set: HashSet<&str> = classes.iter().map(|s| s.as_str()).collect();
    let unseen: Vec<String> = prior_map
        .keys()
        .filter(|c| !seen_set.contains(c.as_str()))
        .cloned()
        .collect();
    if unseen.is_empty() {
        return Ok(FittedRarity { classes, weight: w_out, bias: b_out });
    }

    let mut all_classes = classes.clone();
    all_classes.extend(unseen.iter().cloned());
    all_classes.sort();
    let mut full_w = vec![vec![0.0f32; d]; all_classes.len()];
    let mut full_b = vec![0.0f32; all_classes.len()];
    for (i, c) in classes.iter().enumerate() {
        let k = all_classes.binary_search(c).unwrap();
        full_w[k] = std::mem::take(&mut w_out[i]);
        full_b[k] = b_out[i];
    }
    for c in unseen {
        let k = all_classes.binary_search(&c).unwrap();
        let (pw, pb) = prior_map[&c];
        full_w[k] = pw.iter().map(|&v| prior_alpha * v).collect();
        full_b[k] = prior_alpha * pb;
    }
    Ok(FittedRarity {
        classes: all_classes,
        weight: full_w,
        bias: full_b,
    })
}

pub fn choose_rarity<'a>(head: &'a FittedRarity, feat: &[f32], listed: &[String]) -> Option<&'a str> {
    let mut best: Option<(&'a str, f64)> = None;
    for (i, cls) in head.classes.iter().enumerate() {
        if !listed.iter().any(|l| l == cls) {
            continue;
        }
        let mut s = head.bias[i] as f64;
        for (&w, &x) in head.weight[i].iter().zip(feat.iter()) {
            s += (w as f64) * (x as f64);
        }
        if best.map_or(true, |(_, bs)| s > bs) {
            best = Some((cls.as_str(), s));
        }
    }
    best.map(|(c, _)| c)
}

pub struct RarityItem {
    pub card_key: String,
    pub rarity: String,
    pub listed: Vec<String>,
}

/// 5-fold card-grouped cross-validation over multi-rarity cards.
pub fn held_out_rarity(
    x: &[Vec<f32>],
    items: &[RarityItem],
    prior: Option<&RarityPrior>,
) -> (usize, usize) {
    if x.is_empty() {
        return (0, 0);
    }
    let fscale = foil_feature_scale(x[0].len());
    let folds: Vec<usize> = items
        .iter()
        .map(|it| card_fold(&it.card_key, RARITY_FOLDS))
        .collect();
    let mut right = 0usize;
    let mut total = 0usize;
    for k in 0..RARITY_FOLDS {
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        let mut test_idx = Vec::new();
        for (i, &f) in folds.iter().enumerate() {
            if f == k {
                test_idx.push(i);
            } else {
                train_x.push(x[i].clone());
                train_y.push(items[i].rarity.clone());
            }
        }
        if test_idx.is_empty() {
            continue;
        }
        let Ok(model) = fit_rarity(
            &train_x,
            &train_y,
            1.0 / RARITY_C,
            prior,
            RARITY_PRIOR_ALPHA,
            fscale.as_deref(),
        ) else {
            continue;
        };
        for i in test_idx {
            if items[i].listed.len() < 2 {
                continue;
            }
            total += 1;
            if choose_rarity(&model, &x[i], &items[i].listed) == Some(items[i].rarity.as_str()) {
                right += 1;
            }
        }
    }
    (right, total)
}

// --- Pure-Rust .npy / artindex.npz writer ---

fn build_npy_bytes(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Pad header so total preamble (10 + header_len) is a multiple of 64 bytes, ending with '\n'
    let rem = (10 + dict.len() + 1) % 64;
    if rem != 0 {
        for _ in 0..(64 - rem) {
            dict.push(' ');
        }
    }
    dict.push('\n');
    let hdr_bytes = dict.as_bytes();
    let mut out = Vec::with_capacity(10 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(hdr_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(payload);
    out
}

fn encode_utf32_strings(strings: &[String]) -> (usize, Vec<u8>) {
    let max_chars = strings
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut buf = vec![0u8; strings.len() * max_chars * 4];
    for (i, s) in strings.iter().enumerate() {
        let base = i * max_chars * 4;
        for (j, ch) in s.chars().enumerate() {
            let off = base + j * 4;
            buf[off..off + 4].copy_from_slice(&(ch as u32).to_le_bytes());
        }
    }
    (max_chars, buf)
}

/// Writes `artindex.npz` with int8-quantized L2-normalised vectors, UTF-32 titles, and embedder tag.
/// Readable by both `vision::ArtIndex::load` and Python `numpy.load`.
pub fn write_artindex_npz(
    path: &Path,
    vectors: &[Vec<f32>],
    titles: &[String],
    embedder: &str,
) -> Result<(), String> {
    if vectors.len() != titles.len() || vectors.is_empty() {
        return Err("vectors and titles must be non-empty and same length".into());
    }
    let dim = vectors[0].len();
    if dim == 0 || vectors.iter().any(|v| v.len() != dim) {
        return Err("inconsistent vector dimensions".into());
    }

    let mut q_bytes = Vec::with_capacity(vectors.len() * dim);
    for v in vectors {
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-8;
        for &x in v {
            let q = ((x / norm) * 127.0).round().clamp(-127.0, 127.0) as i8;
            q_bytes.push(q as u8);
        }
    }
    let vec_npy = build_npy_bytes("|i1", &[vectors.len(), dim], &q_bytes);

    let (max_t, tit_bytes) = encode_utf32_strings(titles);
    let tit_npy = build_npy_bytes(&format!("<U{max_t}"), &[titles.len()], &tit_bytes);

    let emb_vec = vec![embedder.to_string()];
    let (max_e, emb_bytes) = encode_utf32_strings(&emb_vec);
    let emb_npy = build_npy_bytes(&format!("<U{max_e}"), &[], &emb_bytes);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("npz.tmp.{}", std::process::id()));
    let file = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, data) in [
        ("vectors.npy", &vec_npy),
        ("titles.npy", &tit_npy),
        ("embedder.npy", &emb_npy),
    ] {
        zip.start_file(name, opts)
            .map_err(|e| format!("zip start {name}: {e}"))?;
        zip.write_all(data)
            .map_err(|e| format!("zip write {name}: {e}"))?;
    }
    zip.finish().map_err(|e| format!("zip finish: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {}: {e}", path.display())
    })
}

/// Greedy cosine-similarity prototype clustering (mirrors `tools/build_artindex.py::cluster_card_vectors`).
pub fn cluster_card_vectors(vecs: &[Vec<f32>], sim_thresh: f32) -> Vec<Vec<f32>> {
    let mut clusters: Vec<(Vec<f32>, usize)> = Vec::new();
    for v in vecs {
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-8;
        let vn: Vec<f32> = v.iter().map(|&x| x / norm).collect();
        let mut best: Option<(usize, f32)> = None;
        for (idx, (centroid, _)) in clusters.iter().enumerate() {
            let dot: f32 = centroid.iter().zip(&vn).map(|(a, b)| a * b).sum();
            if dot >= sim_thresh && best.map_or(true, |(_, bs)| dot > bs) {
                best = Some((idx, dot));
            }
        }
        if let Some((idx, _)) = best {
            let (ref mut c, ref mut cnt) = clusters[idx];
            let n = *cnt as f32;
            for (cv, &vv) in c.iter_mut().zip(&vn) {
                *cv = (*cv * n + vv) / (n + 1.0);
            }
            let cn = c.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-8;
            for cv in c.iter_mut() {
                *cv /= cn;
            }
            *cnt += 1;
        } else {
            clusters.push((vn, 1));
        }
    }
    clusters.into_iter().map(|(c, _)| c).collect()
}

// --- Incremental feature cache for fast NAS retrains ---

#[derive(Serialize, Deserialize, Default)]
struct FeatureCache {
    backbone: String,
    features: HashMap<String, Vec<f32>>,
}

fn load_feature_cache(path: &Path, backbone: &str) -> FeatureCache {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<FeatureCache>(&s).ok())
        .filter(|c| c.backbone == backbone)
        .unwrap_or_else(|| FeatureCache {
            backbone: backbone.to_string(),
            features: HashMap::new(),
        })
}

fn save_feature_cache(path: &Path, cache: &FeatureCache) {
    if let Ok(bytes) = serde_json::to_vec(cache) {
        let _ = atomic_write(path, &bytes);
    }
}

// --- End-to-end online / CLI training entrypoints ---

#[derive(Clone, Debug, Serialize)]
pub struct RarityLearnReport {
    pub photos: usize,
    pub classes: usize,
    pub held_out_right: usize,
    pub held_out_total: usize,
    pub output: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ArtIndexReport {
    pub cards: usize,
    pub prototypes: usize,
    pub added: usize,
    pub output: String,
}

fn load_rarity_prior(models_dir: &Path, backbone: &str) -> Option<RarityPrior> {
    #[derive(Deserialize)]
    struct PriorDoc {
        backbone: Option<String>,
        classes: Vec<String>,
        weight: Vec<Vec<f32>>,
        bias: Vec<f32>,
    }
    let doc: PriorDoc =
        serde_json::from_str(&std::fs::read_to_string(models_dir.join("rarity-prior.json")).ok()?)
            .ok()?;
    if doc.backbone.as_deref() != Some(backbone) {
        return None;
    }
    Some(RarityPrior {
        classes: doc.classes,
        weight: doc.weight,
        bias: doc.bias,
    })
}

fn resolve_photo_file(data_dir: &Path, filename: &str) -> Option<PathBuf> {
    let cropped = data_dir.join("photos").join(filename);
    if cropped.is_file() {
        return Some(cropped);
    }
    let orig = data_dir.join("photos").join("originals").join(filename);
    if orig.is_file() {
        return Some(orig);
    }
    None
}

/// Read-only 5-fold card-grouped cross-validation of rarity accuracy using cached features when available.
pub fn eval_rarity_held_out(
    data_dir: &Path,
    models_dir: &Path,
    store: &Store,
    vision: &VisionEngine,
) -> Option<(usize, usize)> {
    let backbone = vision.backbone_hash("rarity.onnx")?;
    let rows = store.rarity_training_rows();
    if rows.is_empty() {
        return None;
    }
    let cache_path = data_dir.join("models").join("rarity-features-cache.json");
    let cache = load_feature_cache(&cache_path, &backbone);
    let mut x = Vec::with_capacity(rows.len());
    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        let feat = if let Some(cached) = cache.features.get(&row.photo) {
            cached.clone()
        } else {
            let path = resolve_photo_file(data_dir, &row.photo)?;
            let bytes = std::fs::read(&path).ok()?;
            let img = decode_photo(&bytes).ok()?;
            vision.extract_rarity_features(&img)?
        };
        x.push(feat);
        items.push(RarityItem {
            card_key: row.card_key,
            rarity: row.rarity,
            listed: row.listed,
        });
    }
    if x.len() < 4 {
        return None;
    }
    let prior = load_rarity_prior(models_dir, &backbone);
    Some(held_out_rarity(&x, &items, prior.as_ref()))
}

/// Refits `rarity.json` from all confirmed binder front photos, saves it atomically, and hot-reloads `VisionEngine`.
pub fn retrain_rarity(
    data_dir: &Path,
    models_dir: &Path,
    store: &Store,
    vision: &VisionEngine,
    out_override: Option<&Path>,
) -> Result<RarityLearnReport, String> {
    let backbone = vision
        .backbone_hash("rarity.onnx")
        .ok_or_else(|| "rarity.onnx not found".to_string())?;
    let rows = store.rarity_training_rows();
    if rows.is_empty() {
        return Err("no labelled front photos found in database".into());
    }

    let cache_path = data_dir.join("models").join("rarity-features-cache.json");
    let mut cache = load_feature_cache(&cache_path, &backbone);
    let mut dirty = false;

    let mut x = Vec::with_capacity(rows.len());
    let mut y = Vec::with_capacity(rows.len());
    let mut items = Vec::with_capacity(rows.len());

    for row in rows {
        let feat = if let Some(cached) = cache.features.get(&row.photo) {
            cached.clone()
        } else {
            let Some(path) = resolve_photo_file(data_dir, &row.photo) else {
                continue;
            };
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(img) = decode_photo(&bytes) else {
                continue;
            };
            let Some(f) = vision.extract_rarity_features(&img) else {
                continue;
            };
            cache.features.insert(row.photo.clone(), f.clone());
            dirty = true;
            f
        };
        x.push(feat);
        y.push(row.rarity.clone());
        items.push(RarityItem {
            card_key: row.card_key,
            rarity: row.rarity,
            listed: row.listed,
        });
    }
    if dirty {
        save_feature_cache(&cache_path, &cache);
    }
    if x.len() < 4 {
        return Err(format!("only {} usable photos (need at least 4)", x.len()));
    }

    let prior = load_rarity_prior(models_dir, &backbone);
    let fscale = foil_feature_scale(x[0].len());
    let fitted = fit_rarity(
        &x,
        &y,
        1.0 / RARITY_C,
        prior.as_ref(),
        RARITY_PRIOR_ALPHA,
        fscale.as_deref(),
    )?;
    let (right, total) = held_out_rarity(&x, &items, prior.as_ref());

    let weight_rounded: Vec<Vec<f32>> = fitted
        .weight
        .iter()
        .map(|row| row.iter().map(|&v| round7(v)).collect())
        .collect();
    let bias_rounded: Vec<f32> = fitted.bias.iter().map(|&v| round7(v)).collect();

    let doc = serde_json::json!({
        "classes": fitted.classes,
        "weight": weight_rounded,
        "bias": bias_rounded,
        "backbone": backbone,
        "photos": x.len(),
        "held_out": { "right": right, "of": total },
        "trained_at": Utc::now().to_rfc3339(),
    });
    let out_path = out_override
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("models").join("rarity.json"));
    let bytes = serde_json::to_vec(&doc).map_err(|e| format!("serialize rarity.json: {e}"))?;
    atomic_write(&out_path, &bytes)?;

    if out_override.is_none() {
        vision.set_rarity_head(RarityHead {
            classes: fitted.classes.clone(),
            weight: fitted.weight,
            bias: fitted.bias,
        });
    }

    Ok(RarityLearnReport {
        photos: x.len(),
        classes: fitted.classes.len(),
        held_out_right: right,
        held_out_total: total,
        output: out_path.display().to_string(),
    })
}

/// Builds or extends `artindex.npz` from local cached card scans using `art.onnx` directly in Rust.
pub fn build_artindex(
    data_dir: &Path,
    models_dir: &Path,
    store: &Store,
    vision: &VisionEngine,
    extend_existing: bool,
    out_path: &Path,
) -> Result<ArtIndexReport, String> {
    let art_hash = vision
        .backbone_hash("art.onnx")
        .ok_or_else(|| "art.onnx not found".to_string())?;
    let embedder = format!("art:{art_hash}");

    let mut vectors: Vec<Vec<f32>> = Vec::new();
    let mut titles: Vec<String> = Vec::new();
    let mut existing_titles: HashSet<String> = HashSet::new();

    if extend_existing {
        let existing_path = if out_path.is_file() {
            out_path.to_path_buf()
        } else {
            models_dir.join("artindex.npz")
        };
        if let Some((ev, et)) = crate::vision::ArtIndex::load_raw(&existing_path) {
            for t in &et {
                existing_titles.insert(t.clone());
            }
            vectors = ev;
            titles = et;
        }
    }

    // Collect (card_title, local_image_path) pairs from Iris's cached card images
    let img_dir = data_dir.join("images").join("large");
    let mut by_title: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for (title, filename) in store.card_image_files() {
        if extend_existing && existing_titles.contains(&title) {
            continue;
        }
        let p = img_dir.join(&filename);
        if p.is_file() {
            by_title.entry(title).or_default().push(p);
        }
    }

    let mut added = 0usize;
    for (title, paths) in by_title {
        let mut card_vecs = Vec::new();
        for p in paths {
            let Ok(bytes) = std::fs::read(&p) else {
                continue;
            };
            let Ok(img) = decode_photo(&bytes) else {
                continue;
            };
            if let Some(v) = vision.embed_art_image(&img) {
                card_vecs.push(v);
            }
        }
        if card_vecs.is_empty() {
            continue;
        }
        for proto in cluster_card_vectors(&card_vecs, 0.90) {
            vectors.push(proto);
            titles.push(title.clone());
            added += 1;
        }
    }

    if vectors.is_empty() {
        return Err("no card scan images available to index".into());
    }
    write_artindex_npz(out_path, &vectors, &titles, &embedder)?;
    vision.reload_art_index();
    let unique_cards = titles.iter().collect::<HashSet<_>>().len();
    Ok(ArtIndexReport {
        cards: unique_cards,
        prototypes: vectors.len(),
        added,
        output: out_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::ArtIndex;

    #[test]
    fn rarity_fit_dual_and_primal_with_prior() {
        // Dual path: n = 6 < d = 12
        let mut x_dual = Vec::new();
        let mut y_dual = Vec::new();
        for i in 0..6 {
            let mut row = vec![0.0f32; 12];
            if i < 3 {
                row[0] = 2.0 + 0.1 * i as f32;
                row[1] = -1.5;
                y_dual.push("Common".to_string());
            } else {
                row[0] = -2.0 - 0.1 * i as f32;
                row[1] = 1.5;
                y_dual.push("Ultra Rare".to_string());
            }
            x_dual.push(row);
        }
        let prior = RarityPrior {
            classes: vec!["Common".into(), "Secret Rare".into(), "Ultra Rare".into()],
            weight: vec![vec![0.5; 12], vec![0.2; 12], vec![-0.5; 12]],
            bias: vec![0.1, 0.3, -0.1],
        };
        let fitted = fit_rarity(&x_dual, &y_dual, 1.0 / RARITY_C, Some(&prior), 0.35, None).unwrap();
        assert_eq!(fitted.classes, vec!["Common", "Secret Rare", "Ultra Rare"]);
        let listed = vec!["Common".to_string(), "Ultra Rare".to_string()];
        for (row, expected) in x_dual.iter().zip(&y_dual) {
            assert_eq!(choose_rarity(&fitted, row, &listed), Some(expected.as_str()));
        }

        // Primal path: n = 12 >= d = 4
        let mut x_primal = Vec::new();
        let mut y_primal = Vec::new();
        for i in 0..12 {
            let cls = i % 3;
            let mut row = vec![0.0f32; 4];
            row[cls] = 3.0;
            row[3] = (i as f32) * 0.01;
            x_primal.push(row);
            y_primal.push(match cls {
                0 => "Common".to_string(),
                1 => "Super Rare".to_string(),
                _ => "Ultra Rare".to_string(),
            });
        }
        let fitted_p = fit_rarity(&x_primal, &y_primal, 1.0, None, 0.0, None).unwrap();
        let listed_all = vec!["Common".into(), "Super Rare".into(), "Ultra Rare".into()];
        for (row, expected) in x_primal.iter().zip(&y_primal) {
            assert_eq!(choose_rarity(&fitted_p, row, &listed_all), Some(expected.as_str()));
        }
    }

    #[test]
    fn artindex_npz_roundtrip_loads_in_vision() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("artindex.npz");
        let vecs = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        ];
        let titles = vec![
            "Dark Magician".to_string(),
            "Blue-Eyes White Dragon".to_string(),
            "青眼の白龍".to_string(),
        ];
        write_artindex_npz(&path, &vecs, &titles, "art:test1234").unwrap();
        let idx = ArtIndex::load(&path).expect("ArtIndex::load should read Rust-written npz");
        let hits = idx.search(&[0.0, 0.0, 0.99, 0.05], 2);
        assert_eq!(hits[0].0, "青眼の白龍");
        assert!(hits[0].1 > 0.95);
    }

    #[test]
    fn cluster_merges_similar_vectors() {
        let vecs = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.99, 0.1, 0.0],
            vec![0.0, 1.0, 0.0],
        ];
        let protos = cluster_card_vectors(&vecs, 0.90);
        assert_eq!(protos.len(), 2);
    }

    #[test]
    #[ignore]
    fn bench_learn() {
        use std::time::Instant;
        let mut seed = 42u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        let x_r: Vec<Vec<f32>> = (0..400).map(|_| (0..5161).map(|_| next_f32()).collect()).collect();
        let y_r: Vec<String> = (0..400).map(|i| format!("R{:02}", i % 19)).collect();
        let mut ts = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let _ = fit_rarity(&x_r, &y_r, 1.0 / RARITY_C, None, 0.0, None).unwrap();
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        println!("rust rarity fit (n=400, d=5161, C=19):     median={:7.1} ms", median(ts));

        let vecs: Vec<Vec<f32>> = (0..11213).map(|_| (0..384).map(|_| next_f32()).collect()).collect();
        let titles: Vec<String> = (0..11213).map(|i| format!("Card Name Number {i:05}")).collect();
        let dir = tempfile::tempdir().unwrap();
        let mut ts = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            write_artindex_npz(&dir.path().join("artindex.npz"), &vecs, &titles, "art:test").unwrap();
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        println!("rust artindex.npz write (11213x384 int8):  median={:7.1} ms", median(ts));
    }
}
