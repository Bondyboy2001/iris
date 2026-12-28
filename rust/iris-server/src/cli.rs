//! Standalone zero-SQLite CLI subcommands (`bench`, `scan`, `build-artindex`) ported from Python tools.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::Utc;
use image::{DynamicImage, ImageBuffer, Rgb};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::learn::{
    atomic_write, cluster_card_vectors, fit_rarity, foil_feature_scale, round7,
    write_artindex_npz, RARITY_C,
};
use crate::photos::{decode_photo, photo_path};
use crate::store::{Store, DB_FILENAME};
use crate::vision::{ArtIndex, VisionEngine};

const CROP_MARGIN: f64 = 0.055;

fn default_models_dir() -> PathBuf {
    if let Ok(v) = std::env::var("IRIS_MODELS") {
        return PathBuf::from(v);
    }
    if Path::new("models").is_dir() {
        PathBuf::from("models")
    } else {
        PathBuf::from("app/models")
    }
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn sha256_prefix(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let digest = Sha256::digest(&bytes);
    Some(hex::encode(&digest[..8]))
}

pub fn try_run(args: &[String]) -> Option<i32> {
    let cmd = args.get(1)?.as_str();
    match cmd {
        "bench" => Some(run_bench(&args[2..])),
        "scan" => Some(run_scan(&args[2..])),
        "build-artindex" => Some(run_build_artindex(&args[2..])),
        "learn-rarity-prior" => Some(run_learn_rarity_prior(&args[2..])),
        "eval" => Some(run_eval(&args[2..])),
        _ => None,
    }
}

fn run_bench(args: &[String]) -> i32 {
    let models_dir = arg_value(args, "--models")
        .map(PathBuf::from)
        .unwrap_or_else(default_models_dir);
    let engine = match VisionEngine::standalone(models_dir.clone()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to initialize VisionEngine: {e}");
            return 1;
        }
    };

    println!("=== ONNX Models ({}) ===", models_dir.display());
    let specs: &[(&str, &str, &[usize])] = &[
        ("art.onnx", "crops", &[1, 3, 224, 224]),
        ("cardcrop-web.onnx", "image", &[1, 3, 256, 256]),
        ("edition.onnx", "bands", &[1, 3, 96, 192]),
        ("numread.onnx", "bands", &[1, 3, 96, 224]),
        ("rarity.onnx", "crops", &[4, 3, 224, 224]),
    ];

    let mut hashes: BTreeMap<&str, String> = BTreeMap::new();
    for &(name, input_name, shape) in specs {
        let p = models_dir.join(name);
        let size_mb = std::fs::metadata(&p).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
        let hash = sha256_prefix(&p).unwrap_or_else(|| "missing".to_string());
        if hash != "missing" {
            hashes.insert(name, hash.clone());
        }
        match engine.bench_model(name, input_name, shape, 5) {
            Ok(p50_ms) => {
                println!(
                    "{name:<16} {size_mb:6.2} MB  sha={hash}  shape={shape:?}  p50={p50_ms:6.1} ms"
                );
            }
            Err(e) => {
                println!("{name:<16} {size_mb:6.2} MB  sha={hash}  ERR: {e}");
            }
        }
    }

    println!("\n=== Head / Index Alignment ===");
    let mut mismatches = 0usize;
    for (json_name, onnx_name) in [
        ("rarity.json", "rarity.onnx"),
        ("rarity-prior.json", "rarity.onnx"),
    ] {
        let jp = models_dir.join(json_name);
        let expected = hashes.get(onnx_name).map(|s| s.as_str());
        match std::fs::read_to_string(&jp)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        {
            None => println!("{json_name:<22} missing or invalid JSON"),
            Some(val) => {
                let got = val.get("backbone").and_then(|v| v.as_str());
                let cols = val
                    .get("weight")
                    .and_then(|w| w.as_array())
                    .and_then(|rows| rows.first())
                    .and_then(|r| r.as_array())
                    .map(|r| r.len())
                    .unwrap_or(0);
                match (expected, got) {
                    (Some(exp), Some(g)) if exp == g => {
                        println!("{json_name:<22} OK       backbone={g}  in_dim={cols}");
                    }
                    (Some(exp), Some(g)) => {
                        mismatches += 1;
                        println!(
                            "{json_name:<22} MISMATCH head={g} != {onnx_name}={exp}  in_dim={cols}"
                        );
                    }
                    _ => println!("{json_name:<22} UNKNOWN  backbone={got:?}  in_dim={cols}"),
                }
            }
        }
    }

    let idx_path = models_dir.join("artindex.npz");
    let got_emb = ArtIndex::read_embedder(&idx_path);
    let exp_emb = hashes.get("art.onnx").map(|h| format!("art:{h}"));
    match (exp_emb.as_deref(), got_emb.as_deref()) {
        (Some(exp), Some(got)) if exp == got => {
            println!("{:<22} OK       embedder={got}", "artindex.npz");
        }
        (Some(exp), Some(got)) => {
            mismatches += 1;
            println!("{:<22} MISMATCH index={got} != {exp}", "artindex.npz");
        }
        _ => println!("{:<22} UNKNOWN  embedder={got_emb:?}", "artindex.npz"),
    }

    if mismatches > 0 {
        println!("\nDetected {mismatches} backbone/embedder mismatch(es).");
    }
    0
}

#[derive(Serialize)]
struct ScanArtHit {
    title: String,
    score: f32,
}

#[derive(Serialize)]
struct ScanRarityHit {
    rarity: String,
    probability: f64,
}

#[derive(Serialize)]
struct ScanReport {
    cropped: bool,
    number_raw: Option<String>,
    number_score: Option<f64>,
    rotated: bool,
    edition: Option<String>,
    edition_score: Option<f64>,
    art_top5: Vec<ScanArtHit>,
    rarity_top5: Vec<ScanRarityHit>,
}

fn run_scan(args: &[String]) -> i32 {
    let models_dir = arg_value(args, "--models")
        .map(PathBuf::from)
        .unwrap_or_else(default_models_dir);
    let _want_json = args.iter().any(|a| a == "--json");

    let mut front_paths: Vec<PathBuf> = Vec::new();
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--models" {
            skip_next = true;
            continue;
        }
        if a.starts_with("--") {
            continue;
        }
        front_paths.push(PathBuf::from(a));
    }

    if front_paths.is_empty() {
        eprintln!("usage: iris-server scan <front_photo> [extra_front_photos...] [--models <dir>] [--json]");
        return 2;
    }

    let mut front_views: Vec<DynamicImage> = Vec::new();
    let mut primary_cropped = false;
    let engine = match VisionEngine::standalone(models_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to initialize VisionEngine: {e}");
            return 1;
        }
    };

    for (idx, fp) in front_paths.iter().enumerate() {
        let bytes = match std::fs::read(fp) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("read {}: {e}", fp.display());
                return 1;
            }
        };
        let img = match decode_photo(&bytes) {
            Ok(im) => im,
            Err(e) => {
                eprintln!("decode {}: {e}", fp.display());
                return 1;
            }
        };
        let cropped = engine.crop_card(&img);
        if idx == 0 {
            primary_cropped = cropped.is_some();
        }
        front_views.push(cropped.unwrap_or(img));
    }

    let is_cropped = primary_cropped;
    let view = &front_views[0];

    let (number_raw, number_score, rotated) = match engine.raw_number_read(view) {
        Some((s, sc, rot)) => (Some(s), Some((sc * 10000.0).round() / 10000.0), rot),
        None => (None, None, false),
    };
    let upright_views: Vec<DynamicImage> = front_views
        .iter()
        .map(|v| if rotated { v.rotate180() } else { v.clone() })
        .collect();
    let upright = &upright_views[0];

    let art_top5 = engine
        .search_art(upright, 5)
        .unwrap_or_default()
        .into_iter()
        .map(|(title, score)| ScanArtHit {
            title,
            score: (score * 10000.0).round() / 10000.0,
        })
        .collect();

    let (edition, edition_score) = match engine.classify_edition(upright) {
        Some((verdict, p)) => (
            verdict.map(|v| if v { "first" } else { "unlimited" }.to_string()),
            Some((p * 10000.0).round() / 10000.0),
        ),
        None => (None, None),
    };

    let mut rarity_top5: Vec<ScanRarityHit> = engine
        .score_rarity_multi(&upright_views)
        .unwrap_or_default()
        .into_iter()
        .map(|(rarity, probability)| ScanRarityHit { rarity, probability })
        .collect();
    rarity_top5.sort_by(|a, b| b.probability.total_cmp(&a.probability));
    rarity_top5.truncate(5);

    let report = ScanReport {
        cropped: is_cropped,
        number_raw,
        number_score,
        rotated,
        edition,
        edition_score,
        art_top5,
        rarity_top5,
    };
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    0
}

fn pad_scan_with_margin(img: &DynamicImage) -> DynamicImage {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let m = (w as f64 * CROP_MARGIN).round() as u32;
    let mut canvas: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(w + 2 * m, h + 2 * m, Rgb([40, 40, 40]));
    image::imageops::replace(&mut canvas, &rgb, m as i64, m as i64);
    DynamicImage::ImageRgb8(canvas)
}

fn title_from_scan_filename(stem: &str) -> String {
    let head = stem.split('-').next().unwrap_or(stem);
    if head.is_empty() {
        stem.to_string()
    } else {
        head.to_string()
    }
}

fn run_build_artindex(args: &[String]) -> i32 {
    let models_dir = arg_value(args, "--models")
        .map(PathBuf::from)
        .unwrap_or_else(default_models_dir);
    let out_path = arg_value(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| models_dir.join("artindex.npz"));

    let mut scans_dir: Option<PathBuf> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--models" || a == "--out" {
            skip_next = true;
            continue;
        }
        if a.starts_with("--") {
            continue;
        }
        scans_dir = Some(PathBuf::from(a));
        break;
    }

    let Some(scans_dir) = scans_dir else {
        eprintln!("usage: iris-server build-artindex <scans_dir> [--models <dir>] [--out <path>]");
        return 2;
    };
    if !scans_dir.is_dir() {
        eprintln!("scans directory not found: {}", scans_dir.display());
        return 1;
    }

    let engine = match VisionEngine::standalone(models_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to initialize VisionEngine: {e}");
            return 1;
        }
    };
    let Some(art_hash) = engine.backbone_hash("art.onnx") else {
        eprintln!("art.onnx not found in {}", engine.models_dir().display());
        return 1;
    };
    let embedder = format!("art:{art_hash}");

    let mut by_title: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    let Ok(rd) = std::fs::read_dir(&scans_dir) else {
        eprintln!("failed to read {}", scans_dir.display());
        return 1;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(ext.as_str(), "webp" | "png" | "jpg" | "jpeg") {
            continue;
        }
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        by_title.entry(title_from_scan_filename(stem)).or_default().push(p);
    }

    let mut vectors = Vec::new();
    let mut titles = Vec::new();
    for (title, paths) in by_title {
        let mut vecs = Vec::new();
        for p in paths {
            let Ok(bytes) = std::fs::read(&p) else {
                continue;
            };
            let Ok(img) = decode_photo(&bytes) else {
                continue;
            };
            let padded = pad_scan_with_margin(&img);
            if let Some(v) = engine.embed_art_image(&padded) {
                vecs.push(v);
            }
        }
        if vecs.is_empty() {
            continue;
        }
        for proto in cluster_card_vectors(&vecs, 0.90) {
            vectors.push(proto);
            titles.push(title.clone());
        }
    }

    if vectors.is_empty() {
        eprintln!("no valid scan images found in {}", scans_dir.display());
        return 1;
    }
    if let Err(e) = write_artindex_npz(&out_path, &vectors, &titles, &embedder) {
        eprintln!("failed to write {}: {e}", out_path.display());
        return 1;
    }
    let unique_cards = titles.iter().collect::<HashSet<_>>().len();
    println!(
        "Wrote {} ({} cards, {} prototypes, embedder={})",
        out_path.display(),
        unique_cards,
        vectors.len(),
        embedder
    );
    0
}

const PRIOR_RARITIES: &[&str] = &[
    "C", "R", "SR", "UR", "ScR", "UtR", "PScR", "QCScR", "GR", "StR", "PGR",
    "GUR", "GScR", "PlScR", "CR", "EScR", "HGR", "NPR", "MLR", "UPR", "SPR",
    "UScR", "20ScR", "MSR", "SFR", "ShR", "KCR", "ScPR",
];

pub(crate) fn parse_rarity_from_filename(filename: &str) -> Option<&'static str> {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".png") && !lower.ends_with(".jpg") && !lower.ends_with(".jpeg") && !lower.ends_with(".webp") {
        return None;
    }
    let stem = filename.rsplit_once('.').map(|(s, _)| s).unwrap_or(filename);
    let parts: Vec<&str> = stem.split('-').collect();
    if parts.len() < 4 {
        return None;
    }
    for part in parts.iter().skip(3).take(2) {
        if let Some(&rar) = PRIOR_RARITIES.iter().find(|&&r| r == *part) {
            return Some(rar);
        }
    }
    None
}

fn pad_scan_with_rgb(img: &DynamicImage, bg: [u8; 3]) -> DynamicImage {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let m = (w as f64 * CROP_MARGIN).round() as u32;
    let mut canvas: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(w + 2 * m, h + 2 * m, Rgb(bg));
    image::imageops::replace(&mut canvas, &rgb, m as i64, m as i64);
    DynamicImage::ImageRgb8(canvas)
}

fn run_learn_rarity_prior(args: &[String]) -> i32 {
    let models_dir = arg_value(args, "--models")
        .map(PathBuf::from)
        .unwrap_or_else(default_models_dir);
    let out_path = arg_value(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| models_dir.join("rarity-prior.json"));
    let per_rarity: usize = arg_value(args, "--per-rarity")
        .and_then(|s| s.parse().ok())
        .unwrap_or(160);

    let mut scans_dir: Option<PathBuf> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--models" || a == "--out" || a == "--per-rarity" {
            skip_next = true;
            continue;
        }
        if a.starts_with("--") {
            continue;
        }
        scans_dir = Some(PathBuf::from(a));
        break;
    }

    let Some(scans_dir) = scans_dir else {
        eprintln!("usage: iris-server learn-rarity-prior <scans_dir> [--per-rarity 160] [--models <dir>] [--out <path>]");
        return 2;
    };
    if !scans_dir.is_dir() {
        eprintln!("scans directory not found: {}", scans_dir.display());
        return 1;
    }

    let engine = match VisionEngine::standalone(models_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to initialize VisionEngine: {e}");
            return 1;
        }
    };
    let Some(backbone) = engine.backbone_hash("rarity.onnx") else {
        eprintln!("rarity.onnx not found in {}", engine.models_dir().display());
        return 1;
    };

    let Ok(rd) = std::fs::read_dir(&scans_dir) else {
        eprintln!("failed to read {}", scans_dir.display());
        return 1;
    };
    let mut by_rar: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for ent in rd.flatten() {
        let p = ent.path();
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(rar) = parse_rarity_from_filename(fname) {
            by_rar.entry(rar.to_string()).or_default().push(p);
        }
    }

    let mut rng = StdRng::seed_from_u64(0);
    let mut jobs: Vec<(String, PathBuf)> = Vec::new();
    for (rar, mut pool) in by_rar {
        pool.sort();
        pool.shuffle(&mut rng);
        for p in pool.into_iter().take(per_rarity) {
            jobs.push((rar.clone(), p));
        }
    }
    jobs.shuffle(&mut rng);
    println!("Embedding {} stratified scans for rarity-prior...", jobs.len());

    let t0 = std::time::Instant::now();
    let mut raw_x: Vec<Vec<f32>> = Vec::with_capacity(jobs.len());
    let mut raw_y: Vec<String> = Vec::with_capacity(jobs.len());
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (i, (rar, p)) in jobs.iter().enumerate() {
        let Ok(bytes) = std::fs::read(p) else {
            continue;
        };
        let Ok(img) = decode_photo(&bytes) else {
            continue;
        };
        let padded = pad_scan_with_rgb(&img, [45, 45, 48]);
        if let Some(feat) = engine.extract_rarity_features(&padded) {
            *counts.entry(rar.clone()).or_insert(0) += 1;
            raw_x.push(feat);
            raw_y.push(rar.clone());
        }
        if (i + 1) % 250 == 0 {
            println!("  embedded {}/{} ({:.1}s)", i + 1, jobs.len(), t0.elapsed().as_secs_f64());
        }
    }

    let mut x: Vec<Vec<f32>> = Vec::new();
    let mut y: Vec<String> = Vec::new();
    for (feat, rar) in raw_x.into_iter().zip(raw_y.into_iter()) {
        if counts.get(&rar).copied().unwrap_or(0) >= 8 {
            x.push(feat);
            y.push(rar);
        }
    }
    if x.is_empty() {
        eprintln!("no rarities had >= 8 valid scans");
        return 1;
    }

    let fscale = foil_feature_scale(x[0].len());
    let fitted = match fit_rarity(&x, &y, 1.0 / RARITY_C, None, 0.0, fscale.as_deref()) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("fit_rarity failed: {e}");
            return 1;
        }
    };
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
        "scans": y.len(),
        "trained_at": Utc::now().to_rfc3339(),
    });
    let bytes = match serde_json::to_vec(&doc) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("serialize rarity-prior.json: {e}");
            return 1;
        }
    };
    if let Err(e) = atomic_write(&out_path, &bytes) {
        eprintln!("write {}: {e}", out_path.display());
        return 1;
    }
    println!(
        "Wrote {} ({} scans, {} rarities, in_dim={}, backbone={})",
        out_path.display(),
        y.len(),
        fitted.classes.len(),
        x[0].len(),
        backbone
    );
    0
}

fn norm_num(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '-')
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

fn run_eval(args: &[String]) -> i32 {
    let data_dir = arg_value(args, "--data")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("IRIS_DATA").unwrap_or_else(|_| "data".into())));
    let models_dir = arg_value(args, "--models")
        .map(PathBuf::from)
        .unwrap_or_else(default_models_dir);
    let since_id: Option<i64> = arg_value(args, "--since-id").and_then(|s| s.parse().ok());
    let limit: Option<usize> = arg_value(args, "--limit").and_then(|s| s.parse().ok());
    let out_path = arg_value(args, "--out").map(PathBuf::from);

    let db_path = data_dir.join(DB_FILENAME);
    let store = match Store::open(&db_path) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("failed to open {}: {e}", db_path.display());
            return 1;
        }
    };
    let vision = VisionEngine::new(models_dir.clone(), data_dir.clone(), Arc::clone(&store));

    let mut rows = store.eval_rows();
    if let Some(id) = since_id {
        rows.retain(|r| r.copy_id > id);
    }
    if let Some(lim) = limit {
        rows.truncate(lim);
    }
    if rows.is_empty() {
        eprintln!("no copies with front_photo found in {}", db_path.display());
        return 1;
    }
    println!(
        "Evaluating {} copies (data={}, models={})...",
        rows.len(),
        data_dir.display(),
        models_dir.display()
    );

    let mut num_total = 0usize;
    let mut num_ok = 0usize;
    let mut num_miss = 0usize;
    let mut rar_total = 0usize;
    let mut rar_ok = 0usize;
    let mut ed_total = 0usize;
    let mut ed_ok = 0usize;
    let mut read_ms: Vec<f64> = Vec::with_capacity(rows.len());
    let mut misses: Vec<serde_json::Value> = Vec::new();

    for (idx, row) in rows.iter().enumerate() {
        let orig_path = data_dir.join("photos").join("originals").join(&row.front_photo);
        let front_path = if orig_path.is_file() {
            Some(orig_path)
        } else {
            photo_path(&data_dir, &row.front_photo)
        };
        let Some(fpath) = front_path else {
            continue;
        };
        let Ok(bytes) = std::fs::read(&fpath) else {
            continue;
        };
        let Ok(img) = decode_photo(&bytes) else {
            continue;
        };

        let t0 = std::time::Instant::now();
        let (res, _) = vision.read_number(&img);
        read_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let pred_num = res.get("number").and_then(|v| v.as_str()).map(|s| s.to_string());
        num_total += 1;
        let num_matched = pred_num
            .as_deref()
            .is_some_and(|p| norm_num(p) == norm_num(&row.number));
        if num_matched {
            num_ok += 1;
        } else {
            if pred_num.is_none() {
                num_miss += 1;
            }
            if misses.len() < 40 {
                misses.push(serde_json::json!({
                    "copy_id": row.copy_id,
                    "true_number": row.number,
                    "pred_number": pred_num,
                    "raw_read": res.get("read").and_then(|v| v.as_str()),
                }));
            }
        }

        if num_matched && row.listed_rarities.len() > 1 && row.rarity != "Unknown" && !row.rarity.is_empty() {
            if let Some(obj) = res.get("rarities").and_then(|v| v.as_object()) {
                if let Some((best_r, _)) = obj
                    .iter()
                    .max_by(|a, b| {
                        a.1.as_f64()
                            .unwrap_or(0.0)
                            .total_cmp(&b.1.as_f64().unwrap_or(0.0))
                    })
                {
                    rar_total += 1;
                    if best_r == &row.rarity {
                        rar_ok += 1;
                    }
                }
            }
        }

        if num_matched
            && row.two_editions
            && matches!(row.edition.as_str(), "first" | "unlimited")
            && res.get("edition_score").is_some()
        {
            let pred_ed = if res.get("edition").and_then(|v| v.as_str()) == Some("first") {
                "first"
            } else {
                "unlimited"
            };
            ed_total += 1;
            if pred_ed == row.edition {
                ed_ok += 1;
            }
        }

        if (idx + 1) % 100 == 0 {
            println!("  evaluated {}/{}", idx + 1, rows.len());
        }
    }

    read_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = read_ms.get(read_ms.len() / 2).copied().unwrap_or(0.0);
    let p95 = read_ms
        .get((read_ms.len() * 95) / 100)
        .copied()
        .unwrap_or(p50);
    let pct = |ok: usize, tot: usize| -> f64 {
        if tot == 0 { 0.0 } else { (ok as f64 / tot as f64) * 100.0 }
    };

    let rarity_held_out = if since_id.is_none() {
        crate::learn::eval_rarity_held_out(&data_dir, &models_dir, &store, &vision)
    } else {
        None
    };

    println!("\n=== Production Rust Eval ({} photos) ===", num_total);
    println!(
        "Number:                      {num_ok}/{num_total} ({:.2}%)  [no-read={num_miss}, wrong={}]",
        pct(num_ok, num_total),
        num_total.saturating_sub(num_ok + num_miss)
    );
    if let Some((ho_ok, ho_tot)) = rarity_held_out {
        println!(
            "Rarity (unseen 5-fold CV):   {ho_ok}/{ho_tot} ({:.2}%)  [grouped by card title]",
            pct(ho_ok, ho_tot)
        );
        println!(
            "Rarity (in-sample):          {rar_ok}/{rar_total} ({:.2}%)  [live rarity.json on binder]",
            pct(rar_ok, rar_total)
        );
    } else {
        println!(
            "Rarity:                      {rar_ok}/{rar_total} ({:.2}%)  [multi-rarity cards]",
            pct(rar_ok, rar_total)
        );
    }
    println!(
        "Edition:                     {ed_ok}/{ed_total} ({:.2}%)  [two-edition sets]",
        pct(ed_ok, ed_total)
    );
    println!("Latency:                     p50={p50:.1} ms  p95={p95:.1} ms");

    if let Some(op) = out_path {
        let mut report = serde_json::json!({
            "photos": num_total,
            "number": { "ok": num_ok, "total": num_total, "acc": pct(num_ok, num_total), "no_read": num_miss },
            "rarity": { "ok": rar_ok, "total": rar_total, "acc": pct(rar_ok, rar_total) },
            "edition": { "ok": ed_ok, "total": ed_total, "acc": pct(ed_ok, ed_total) },
            "latency_ms": { "p50": (p50 * 10.0).round() / 10.0, "p95": (p95 * 10.0).round() / 10.0 },
            "sample_misses": misses,
        });
        if let Some((ho_ok, ho_tot)) = rarity_held_out {
            report["rarity_held_out"] = serde_json::json!({
                "ok": ho_ok,
                "total": ho_tot,
                "acc": pct(ho_ok, ho_tot),
            });
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&report) {
            if let Err(e) = atomic_write(&op, &bytes) {
                eprintln!("failed to write {}: {e}", op.display());
            } else {
                println!("Saved report to {}", op.display());
            }
        }
    }
    0
}
