use std::collections::HashSet;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use axum::http::{header, HeaderMap, HeaderValue};
use image::{DynamicImage, RgbImage};

use crate::backups::Backups;
use crate::catalog::Catalog;
use crate::ebay::{is_one_copy, is_rarity, Seller};
use crate::http::{etag_matches, is_compressible, send_bodies, Bodies};
use crate::numbers::{
    in_open_set, is_ocg_language, parse_number, printed_code, printed_number, region_language,
    short_parts,
};
use crate::photos::{photo_path, remove_photo, save_photo, sized_photo};
use crate::rarities::{by_rank, is_plain, rarity_code, rarity_name};
use crate::store::{Store, DB_FILENAME};
use crate::vision::{beam_search, ctc_log_probs_batch, NumberIndex};
use crate::wikitext::{
    parse_image_filename, parse_set_list, parse_set_page, pick_picture, set_cover_candidates, Entry,
};
use crate::yugipedia::{parse_set_list_title, Yugipedia};

#[test]
fn test_numbers_parsing_and_formatting() {
    let n = parse_number("qcdb-jp019").unwrap();
    assert_eq!(n.set_code, "QCDB");
    assert_eq!(n.region.as_deref(), Some("JP"));
    assert_eq!(n.num, "019");
    assert_eq!(n.text(), "QCDB-JP019");

    let n2 = parse_number("LOB001").unwrap();
    assert_eq!(n2.set_code, "LOB");
    assert_eq!(n2.region, None);
    assert_eq!(n2.num, "001");

    let fc = parse_number("SDK-FC001").unwrap();
    assert_eq!(fc.region.as_deref(), Some("FC"));
    assert_eq!(region_language("FC"), Some("fr"));
    assert!(is_ocg_language("ja"));
    assert!(!is_ocg_language("en"));

    assert_eq!(printed_number("QCDB-JPT01", "JP"), "T01");
    assert_eq!(printed_code("FOTB-KR001", "KR"), "FOTB-KR");
    assert_eq!(short_parts("t24"), Some(("T".into(), "24".into())));
    assert_eq!(in_open_set("jp007", "QCDB", false), Some("QCDB-JP007".into()));
}

#[test]
fn test_rarities() {
    assert_eq!(rarity_code("Ultra Rare"), "UR");
    assert_eq!(rarity_code("qcscr"), "QCScR");
    assert_eq!(rarity_name("UR"), "Ultra rare");
    assert!(is_plain(&["C".into(), "R".into()]));
    assert!(!is_plain(&["C".into(), "SR".into()]));
    assert_eq!(
        by_rank(vec!["ScR".into(), "C".into(), "UR".into()]),
        vec!["C", "UR", "ScR"]
    );
}

#[test]
fn test_wikitext_and_images() {
    let sample = "{{Set list|rarities=Common\nLOB-EN001; [[Blue-Eyes White Dragon]]; Ultra Rare\nLOB-EN002; Dark Magician // note\n}}";
    let entries = parse_set_list(sample);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].number, "LOB-EN001");
    assert_eq!(entries[0].rarities, vec!["UR"]);
    assert_eq!(entries[1].rarities, vec!["C"]);

    assert_eq!(
        parse_set_page("| image = LOB-Booster EN.png\n| other = x\n").as_deref(),
        Some("LOB-Booster_EN.png")
    );
    assert_eq!(
        parse_set_list_title("Set Card Lists:Legend of Blue Eyes (TCG-EN)"),
        Some(("Legend of Blue Eyes", "TCG", "EN"))
    );

    let m = parse_image_filename("BlueEyesWhiteDragon-LOB-EN-UR-1E.png", "BlueEyesWhiteDragon")
        .unwrap();
    assert_eq!(m.set_code, "LOB");
    assert_eq!(m.region, "EN");
    assert_eq!(m.rarity, "UR");
    assert_eq!(m.edition, Some("1E"));

    let picked = pick_picture(
        &[
            "BlueEyesWhiteDragon-LOB-EN-UR-UE.png".into(),
            "BlueEyesWhiteDragon-LOB-EN-UR-1E.png".into(),
        ],
        "Blue-Eyes White Dragon",
        "BlueEyesWhiteDragon",
        "LOB",
        "en",
        Some("UR"),
        "first",
    );
    assert_eq!(picked.as_deref(), Some("BlueEyesWhiteDragon-LOB-EN-UR-1E.png"));
    assert_eq!(set_cover_candidates("LOB-BoosterEN.png", "KR")[0], "LOB-BoosterKR.png");
}

#[test]
fn test_ebay_matching_and_settings() {
    assert!(is_one_copy(
        "Blue-Eyes White Dragon LOB-EN001 Ultra Rare 1st Ed",
        "LOB-EN001"
    ));
    assert!(!is_one_copy("Blue-Eyes White Dragon LOB-EN001 PSA 10", "LOB-EN001"));
    assert!(!is_one_copy(
        "3x Blue-Eyes White Dragon LOB-EN001 Playset",
        "LOB-EN001"
    ));
    assert!(is_rarity(
        "Ash Blossom RA01-EN008 Prismatic Secret Rare",
        "PScR",
        &["ScR".into(), "PScR".into()]
    ));
    assert!(!is_rarity(
        "Ash Blossom RA01-EN008 Prismatic Secret Rare",
        "ScR",
        &["ScR".into(), "PScR".into()]
    ));

    let tmp = tempfile::tempdir().unwrap();
    let store = Arc::new(Store::open(&tmp.path().join(DB_FILENAME)).unwrap());
    let seller = Seller::new(Arc::clone(&store), tmp.path().to_path_buf());
    let saved = seller.save_settings(&serde_json::json!({ "auto": true, "price_plain": 1.25 }));
    assert!(saved.auto);
    assert!((saved.price_plain - 1.25).abs() < 1e-9);
    let patched = seller.save_settings(&serde_json::json!({ "price_shiny": 3.5 }));
    assert!(patched.auto);
    assert!((patched.price_plain - 1.25).abs() < 1e-9);
    assert!((patched.price_shiny - 3.5).abs() < 1e-9);

    assert!(store.claim_ebay_listing(42, false));
    assert!(!store.claim_ebay_listing(42, false));
}

#[test]
fn test_store_photos_and_backups_roundtrip() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Arc::new(Store::open(&tmp.path().join(DB_FILENAME)).unwrap());
    let lid = store.add_list(
        "LOB",
        "EN",
        "en",
        "Legend of Blue Eyes",
        "Set Card Lists:Legend of Blue Eyes (TCG-EN)",
        &[Entry {
            number: "LOB-EN001".into(),
            name: "Blue-Eyes White Dragon".into(),
            card_title: "Blue-Eyes White Dragon".into(),
            rarities: vec!["UR".into()],
        }],
    );
    let cid = store.add_copy(lid, "LOB-EN001", "UR", "first", None, None, None);
    assert_eq!(store.copy_count(), 1);

    let mut jpg = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::new(400, 580))
        .write_to(&mut jpg, image::ImageFormat::Jpeg)
        .unwrap();
    let fname = save_photo(tmp.path(), cid, "front", &jpg.into_inner(), None, true).unwrap();
    store.set_copy_photo(cid, "front", Some(&fname));
    assert!(photo_path(tmp.path(), &fname).is_some());
    assert!(sized_photo(tmp.path(), &fname, Some("thumb")).is_some());

    let backups = Backups::new(tmp.path().to_path_buf(), Arc::clone(&store));
    let saved = backups.save(true).unwrap().unwrap();
    assert_eq!(backups.saved().len(), 1);

    let removed = store.remove_one(lid, "LOB-EN001", "UR", Some("first"));
    assert!(removed.is_some());
    remove_photo(tmp.path(), Some(&fname));
    assert_eq!(store.copy_count(), 0);

    let restored_count = backups.restore(&saved).unwrap();
    assert_eq!(restored_count, 1);
    assert!(photo_path(tmp.path(), &fname).is_some());
}

#[test]
fn test_number_index_and_ctc() {
    let idx = NumberIndex::new(vec!["LOB-EN001".into(), "QCDB-JP019".into()]);
    let owned: HashSet<String> = ["LOB".into()].into_iter().collect();
    let hits = idx.match_read("L0B-EN001", &owned);
    assert_eq!(hits[0].1, "LOB-EN001");

    let c_len = 38usize;
    let t_len = 4usize;
    let mut lp = vec![-10.0f32; t_len * c_len];
    lp[0] = -0.01;
    lp[c_len + 12] = -0.01;
    lp[2 * c_len] = -0.01;
    lp[3 * c_len] = -0.01;
    let beams = beam_search(&lp, t_len, c_len, 4);
    assert_eq!(beams[0].0, "A");
    let scores = ctc_log_probs_batch(&lp, t_len, c_len, &["A".into(), "B".into()]);
    assert!(scores[0] > scores[1]);
}

#[test]
fn test_http_compression_and_etag() {
    assert!(is_compressible(Path::new("app.css")));
    assert!(is_compressible(Path::new("js/main.js")));
    assert!(is_compressible(Path::new("ort.wasm")));
    assert!(!is_compressible(Path::new("font.woff2")));
    assert!(!is_compressible(Path::new("card.webp")));

    assert!(etag_matches(Some("\"abc\""), "\"abc\""));
    assert!(etag_matches(Some("W/\"abc\""), "\"abc\""));
    assert!(etag_matches(Some("\"x\", \"abc\""), "\"abc\""));
    assert!(etag_matches(Some("*"), "\"abc\""));
    assert!(!etag_matches(Some("\"other\""), "\"abc\""));

    let payload = "body { color: #18181d; }\n".repeat(40);
    let bodies = Bodies::new(payload.as_bytes().to_vec());
    assert!(bodies.get_brotli().len() < bodies.plain.len());
    assert!(bodies.get_gzip().len() < bodies.plain.len());

    let dir = tempfile::tempdir().unwrap();
    let wasm = dir.path().join("ort.wasm");
    std::fs::write(dir.path().join("ort.wasm.br"), b"prebuilt").unwrap();
    let ready = Bodies::new(payload.as_bytes().to_vec());
    ready.use_prebuilt_brotli(&wasm);
    assert_eq!(&ready.get_brotli()[..], b"prebuilt");

    let mut br_hdrs = HeaderMap::new();
    br_hdrs.insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip, br"));
    let res = send_bodies(
        &br_hdrs,
        &bodies,
        "text/css; charset=utf-8",
        "public, max-age=31536000, immutable",
        Some("\"abc\""),
    );
    assert_eq!(res.headers().get(header::CONTENT_ENCODING).unwrap(), "br");
    assert_eq!(res.headers().get(header::ETAG).unwrap(), "\"abc\"");

    let mut gz_hdrs = HeaderMap::new();
    gz_hdrs.insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
    let res_gz = send_bodies(&gz_hdrs, &bodies, "application/json", "no-cache", None);
    assert_eq!(res_gz.headers().get(header::CONTENT_ENCODING).unwrap(), "gzip");

    let res_plain = send_bodies(&HeaderMap::new(), &bodies, "application/json", "no-cache", None);
    assert!(res_plain.headers().get(header::CONTENT_ENCODING).is_none());
}

#[test]
fn test_decode_photo_turns_it_upright() {
    let mut jpg = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::new(40, 20))
        .write_to(&mut jpg, image::ImageFormat::Jpeg)
        .unwrap();
    let mut bytes = jpg.into_inner();
    // EXIF orientation 6 (90 deg clockwise), straight after the JPEG SOI marker.
    let exif: &[u8] = &[
        0xFF, 0xE1, 0x00, 0x22, b'E', b'x', b'i', b'f', 0, 0, b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0,
        0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    ];
    bytes.splice(2..2, exif.iter().copied());
    let img = crate::photos::decode_photo(&bytes).unwrap();
    assert_eq!((img.width(), img.height()), (20, 40));
}

#[test]
fn test_catalog_lookup_result_rarities_shape() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(Store::open(&dir.path().join(DB_FILENAME)).unwrap());
    let entries = vec![Entry {
        number: "QCDB-JP012".into(),
        name: "Palladium Oracle Mahad".into(),
        card_title: "Palladium Oracle Mahad".into(),
        rarities: vec!["UR".into(), "ScR".into(), "QCScR".into()],
    }];
    let lid = store.add_list(
        "QCDB",
        "JP",
        "ja",
        "Quarter Century Duelist Box",
        "Set Card Lists:Quarter Century Duelist Box (OCG-JP)",
        &entries,
    );
    let catalog = Catalog::new(Arc::clone(&store), Arc::new(Yugipedia::new()));
    let res = catalog.lookup("QCDB-JP012", Some(lid));
    assert_eq!(res["ok"], true);
    let rarities = res["card"]["rarities"].as_array().unwrap();
    assert_eq!(rarities.len(), 3);
    assert_eq!(rarities[0]["code"], "UR");
    assert_eq!(rarities[0]["plain"], false);
    assert_eq!(rarities[1]["code"], "ScR");
    assert_eq!(rarities[2]["code"], "QCScR");
    assert!(res["card"]["owned"]["unlimited"].is_object());
    assert!(res["card"]["owned"]["first"].is_object());
    assert!(res["list"]["editions"].is_array());
}

#[test]
fn test_remove_by_id() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(&tmp.path().join(DB_FILENAME)).unwrap();
    let lid = store.add_list(
        "LOB",
        "EN",
        "en",
        "Legend of Blue Eyes White Dragon",
        "Set Card Lists:Legend of Blue Eyes White Dragon (TCG-EN)",
        &[Entry {
            number: "LOB-EN001".into(),
            name: "Blue-Eyes White Dragon".into(),
            card_title: "Blue-Eyes White Dragon".into(),
            rarities: vec!["UR".into()],
        }],
    );
    let c1 = store.add_copy(lid, "LOB-EN001", "UR", "unlimited", None, None, None);
    let c2 = store.add_copy(lid, "LOB-EN001", "UR", "unlimited", None, None, None);
    store.set_copy_photo(c2, "front", Some("keep-me.jpg"));

    let taken = store.remove_by_id(c1, lid, "LOB-EN001").unwrap();
    assert_eq!(taken["id"].as_i64(), Some(c1));
    assert!(store.get_copy(c1).is_none());
    let kept = store.get_copy(c2).unwrap();
    assert_eq!(kept.front_photo.as_deref(), Some("keep-me.jpg"));
}

#[test]
fn test_photo_check_mismatches() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(&tmp.path().join(DB_FILENAME)).unwrap();
    let lid = store.add_list(
        "LOB",
        "EN",
        "en",
        "Legend of Blue Eyes White Dragon",
        "Set Card Lists:Legend of Blue Eyes White Dragon (TCG-EN)",
        &[Entry {
            number: "LOB-EN001".into(),
            name: "Blue-Eyes White Dragon".into(),
            card_title: "Blue-Eyes White Dragon".into(),
            rarities: vec!["UR".into(), "ScR".into()],
        }],
    );
    let c1 = store.add_copy(lid, "LOB-EN001", "UR", "unlimited", None, None, None);
    store.set_copy_photo(c1, "front", Some("c1-front.webp"));

    // Photo check disagrees on rarity & edition -> reports mismatch without mutating the copy.
    let flagged = store.save_photo_check(
        c1,
        "c1-front.webp",
        Some("LOB-EN001"),
        Some("ScR"),
        Some("first"),
    );
    assert!(flagged);
    let saved = store.get_copy(c1).unwrap();
    assert_eq!(saved.number, "LOB-EN001");
    assert_eq!(saved.rarity, "UR");
    assert_eq!(saved.edition, "unlimited");

    let (_, reads) = store.all_copies_and_mismatches();
    let m = reads.get(&c1).unwrap();
    assert_eq!(m.get("rarity").and_then(|v| v.as_str()), Some("ScR"));
    assert_eq!(m.get("edition").and_then(|v| v.as_str()), Some("first"));
    assert!(m.get("number").is_none());

    // Dismissing the mismatch keeps it dismissed if a re-run produces the exact same disagreement.
    store.check_read(c1);
    let flagged_again = store.save_photo_check(
        c1,
        "c1-front.webp",
        Some("LOB-EN001"),
        Some("ScR"),
        Some("first"),
    );
    assert!(!flagged_again);
    assert!(store.all_copies_and_mismatches().1.is_empty());

    // A different disagreement (e.g. number changed) re-surfaces the mismatch.
    let flagged_new = store.save_photo_check(
        c1,
        "c1-front.webp",
        Some("LOB-EN005"),
        None,
        Some("unlimited"),
    );
    assert!(flagged_new);
    let (_, reads2) = store.all_copies_and_mismatches();
    let m2 = reads2.get(&c1).unwrap();
    assert_eq!(m2.get("number").and_then(|v| v.as_str()), Some("LOB-EN005"));

    // When AI agrees with saved copy, mismatch clears cleanly.
    let agreed = store.save_photo_check(
        c1,
        "c1-front.webp",
        Some("LOB-EN001"),
        Some("UR"),
        Some("unlimited"),
    );
    assert!(!agreed);
    assert!(store.all_copies_and_mismatches().1.is_empty());

    // Store::rarities_of + mask_rarity_scores restrict probabilities to catalog-valid rarities.
    let known = store.rarities_of("LOB-EN001");
    assert_eq!(known.len(), 2);
    let mut raw_scores = std::collections::BTreeMap::new();
    raw_scores.insert("C".into(), 0.6);
    raw_scores.insert("UR".into(), 0.3);
    raw_scores.insert("ScR".into(), 0.1);
    let masked = crate::vision::mask_rarity_scores(&raw_scores, &known);
    assert_eq!(masked.get("C").copied(), Some(0.0));
    assert_eq!(masked.get("UR").copied(), Some(0.75));
    assert_eq!(masked.get("ScR").copied(), Some(0.25));
}

#[test]
fn crop_quad_ordering_and_validation() {
    // 45-degree rotated card (59x86 scaled by 4 -> 236x344) inside a 1000x1000 image.
    let cx = 500.0f64;
    let cy = 500.0f64;
    let hw = 118.0f64;
    let hh = 172.0f64;
    let ang = 45.0f64.to_radians();
    let (c, s) = (ang.cos(), ang.sin());
    let raw = [
        (cx + (-hw * c - -hh * s), cy + (-hw * s + -hh * c)),
        (cx + (hw * c - -hh * s), cy + (hw * s + -hh * c)),
        (cx + (hw * c - hh * s), cy + (hw * s + hh * c)),
        (cx + (-hw * c - hh * s), cy + (-hw * s + hh * c)),
    ];
    let ordered = crate::vision::order_corners(raw);
    // All 4 points must remain distinct (no duplicate corner bug at 45 degrees).
    for i in 0..4 {
        for j in (i + 1)..4 {
            let d = (ordered[i].0 - ordered[j].0).hypot(ordered[i].1 - ordered[j].1);
            assert!(d > 100.0, "duplicate or collapsed corners: {ordered:?}");
        }
    }
    assert!(crate::vision::valid_ml_quad(raw, 1000, 1000).is_some());

    // Reject a square (wrong aspect ratio) and a bowtie (non-convex).
    let square = [(200.0, 200.0), (600.0, 200.0), (600.0, 600.0), (200.0, 600.0)];
    assert!(crate::vision::valid_ml_quad(square, 1000, 1000).is_none());
    let tiny = [(10.0, 10.0), (20.0, 10.0), (20.0, 25.0), (10.0, 25.0)];
    assert!(crate::vision::valid_ml_quad(tiny, 1000, 1000).is_none());
}

#[test]
fn avg_log_probs_normalizes_rows() {
    use crate::vision::{avg_log_probs, LogProbs};
    let a = LogProbs {
        data: vec![-0.1, -2.5, -2.5, -0.2],
        t_len: 2,
        c_len: 2,
    };
    let b = LogProbs {
        data: vec![-0.3, -1.5, -1.5, -0.4],
        t_len: 2,
        c_len: 2,
    };
    let ens = avg_log_probs(&[&a, &b]).unwrap();
    for t in 0..2 {
        let p0 = (ens.data[t * 2] as f64).exp();
        let p1 = (ens.data[t * 2 + 1] as f64).exp();
        assert!((p0 + p1 - 1.0).abs() < 1e-5, "row {t} did not sum to 1: {}", p0 + p1);
    }
}

#[test]
fn foil_feature_scale_handles_legacy_and_fft_dims() {
    use crate::learn::{foil_feature_scale, RARITY_FFT_FOIL_DIM, RARITY_FOIL_BOOST, RARITY_FOIL_DIM};

    let legacy_d = 4 * 1280 + RARITY_FOIL_DIM; // 5149
    let fs_legacy = foil_feature_scale(legacy_d).unwrap();
    assert_eq!(fs_legacy.len(), legacy_d);
    assert!((fs_legacy[legacy_d - RARITY_FOIL_DIM - 1] - 1.0).abs() < 1e-6);
    assert!((fs_legacy[legacy_d - RARITY_FOIL_DIM] - RARITY_FOIL_BOOST).abs() < 1e-6);

    let fft_d = 4 * 1280 + RARITY_FOIL_DIM + RARITY_FFT_FOIL_DIM; // 5161
    let fs_fft = foil_feature_scale(fft_d).unwrap();
    assert_eq!(fs_fft.len(), fft_d);
    let total_foil = RARITY_FOIL_DIM + RARITY_FFT_FOIL_DIM;
    assert!((fs_fft[fft_d - total_foil - 1] - 1.0).abs() < 1e-6);
    assert!((fs_fft[fft_d - total_foil] - RARITY_FOIL_BOOST).abs() < 1e-6);
    assert!((fs_fft[fft_d - 1] - RARITY_FOIL_BOOST).abs() < 1e-6);
}

#[test]
fn renorm_rarity_blocks_re_normalizes_each_block() {
    use crate::vision::VisionEngine;
    let mut feat = vec![2.0f32; 4 * 16 + 29 + 12];
    VisionEngine::renorm_rarity_blocks(&mut feat);
    let block0_norm: f32 = feat[..16].iter().map(|v| v * v).sum::<f32>().sqrt();
    let foil_norm: f32 = feat[64..64 + 29].iter().map(|v| v * v).sum::<f32>().sqrt();
    let fft_norm: f32 = feat[64 + 29..].iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((block0_norm - 1.0).abs() < 1e-5);
    assert!((foil_norm - 1.0).abs() < 1e-5);
    assert!((fft_norm - 1.0).abs() < 1e-5);
}

#[test]
fn artindex_npz_reads_embedder_tag() {
    use crate::learn::write_artindex_npz;
    use crate::vision::ArtIndex;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("artindex.npz");
    let vecs = vec![vec![1.0, 0.0, 0.0, 0.0]];
    let titles = vec!["Dark Magician".to_string()];
    write_artindex_npz(&path, &vecs, &titles, "art:deadbeef12345678").unwrap();
    assert_eq!(ArtIndex::read_embedder(&path).as_deref(), Some("art:deadbeef12345678"));
}

#[test]
fn parse_rarity_from_scan_filename_works() {
    use crate::cli::parse_rarity_from_filename;
    assert_eq!(parse_rarity_from_filename("3HumpLacooda-AST-KR-C-1E.webp"), Some("C"));
    assert_eq!(parse_rarity_from_filename("AAssaultCore-LCKC-EN-ScR-1E.webp"), Some("ScR"));
    assert_eq!(parse_rarity_from_filename("ABaoAQutheLightlessShadow-MAMO-EN-UR-1E.webp"), Some("UR"));
    assert_eq!(parse_rarity_from_filename("20THC-BoosterKR.webp"), None);
}

#[test]
fn parse_multi_frames_decodes_valid_and_rejects_bad() {
    use crate::parse_multi_frames;
    let mut buf = Vec::new();
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&[1, 2, 3]);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&[9, 8]);
    let frames = parse_multi_frames(&buf).unwrap();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0], &[1, 2, 3]);
    assert_eq!(frames[1], &[9, 8]);

    assert!(parse_multi_frames(&[0, 0, 0, 0]).is_err());
    assert!(parse_multi_frames(&[1, 0, 0, 0, 10, 0, 0, 0, 1]).is_err());
}

