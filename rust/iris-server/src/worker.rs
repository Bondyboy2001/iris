use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};

use crate::backups::Backups;
use crate::catalog::Catalog;
use crate::ebay::Seller;
use crate::images::ImageCache;
use crate::numbers::{parse_number, region_language};
use crate::store::{Store, CUSTOM_SET_CODE};
use crate::vision::VisionEngine;
use crate::wikitext::{parse_set_list, parse_set_page, set_cover_candidates};
use crate::yugipedia::parse_set_list_title;

fn fetch_covers(catalog: &Catalog, cache: &ImageCache) -> usize {
    let store = &catalog.store;
    let missing: Vec<_> = store
        .started_list_ids()
        .into_iter()
        .filter(|&id| !store.has_set_cover(id))
        .filter_map(|id| store.get_list(id))
        .filter(|l| l.set_code != CUSTOM_SET_CODE)
        .collect();
    let mut done = 0;
    for lst in missing {
        let Ok(text_opt) = catalog.wiki.page_text(&lst.set_name, true) else {
            return done;
        };
        let default = text_opt.as_deref().and_then(parse_set_page);
        let Some(default_name) = default else {
            store.set_cover(lst.id, None, None);
            done += 1;
            continue;
        };
        let candidates = set_cover_candidates(&default_name, &lst.region);
        let Ok(urls) = catalog.wiki.file_urls(&candidates, true) else {
            return done;
        };
        let mut saved = false;
        for name in candidates {
            if let Some(url) = urls.get(&name) {
                store.set_cover(lst.id, Some(&name), Some(url));
                let _ = cache.path(&name, "thumb", true);
                saved = true;
                break;
            }
        }
        if !saved {
            store.set_cover(lst.id, None, None);
        }
        done += 1;
    }
    done
}

fn catalog_sync_due(store: &Store) -> bool {
    let Some(raw) = store.get_meta("catalog_synced_at") else {
        return true;
    };
    let Ok(dt) = DateTime::parse_from_rfc3339(&raw) else {
        return true;
    };
    Utc::now()
        .signed_duration_since(dt.with_timezone(&Utc))
        .num_days()
        >= 7
}

fn sync_catalog_step(catalog: &Catalog) -> usize {
    let store = &catalog.store;
    if !catalog_sync_due(store) {
        return 0;
    }
    let pending: Vec<String> = store
        .get_meta("catalog_pending")
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    if pending.is_empty() {
        let cursor = store.get_meta("catalog_apcontinue");
        if cursor.as_deref() == Some("DONE") {
            store.set_meta("catalog_synced_at", &Utc::now().to_rfc3339());
            store.delete_meta("catalog_apcontinue");
            store.delete_meta("catalog_pending");
            return 0;
        }
        let Ok((titles, next_cursor)) = catalog.wiki.list_catalog_page(cursor.as_deref(), 500, true)
        else {
            return 0;
        };
        let discovered: Vec<String> = titles
            .into_iter()
            .filter(|t| {
                parse_set_list_title(t)
                    .and_then(|(_, _, region)| region_language(region))
                    .is_some()
            })
            .collect();
        store.set_meta(
            "catalog_pending",
            &serde_json::to_string(&discovered).unwrap(),
        );
        store.set_meta("catalog_apcontinue", next_cursor.as_deref().unwrap_or("DONE"));
        return discovered.len().max(1);
    }
    let batch: Vec<String> = pending.iter().take(50).cloned().collect();
    let rest: Vec<String> = pending.into_iter().skip(50).collect();
    let Ok(texts) = catalog.wiki.page_texts(&batch, true) else {
        return 0;
    };
    for title in &batch {
        if let Some(text) = texts.get(title) {
            if let Some((set_name, _, region)) = parse_set_list_title(title) {
                if let Some(lang) = region_language(region) {
                    let entries = parse_set_list(text);
                    if !entries.is_empty() {
                        let set_code = entries
                            .iter()
                            .find_map(|e| parse_number(&e.number).map(|n| n.set_code))
                            .or_else(|| {
                                entries[0]
                                    .number
                                    .split_once('-')
                                    .map(|(a, _)| a.to_string())
                            });
                        if let Some(code) = set_code {
                            store.add_list(&code, region, lang, set_name, title, &entries);
                        }
                    }
                }
            }
        }
    }
    store.set_meta("catalog_pending", &serde_json::to_string(&rest).unwrap());
    batch.len()
}

fn auto_learn_due(store: &Store, meta_key: &str, head_path: &Path, current_rows: usize, min_rows: usize) -> bool {
    if current_rows < min_rows {
        return false;
    }
    if !head_path.is_file() {
        return true;
    }
    let last_count: usize = store
        .get_meta(meta_key)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    current_rows >= last_count + 25
}

fn run_auto_learn_step(data_dir: &Path, models_dir: &Path, store: &Store, vision: &VisionEngine) {
    if std::env::var("IRIS_AUTO_LEARN").as_deref() == Ok("0") {
        return;
    }
    let rar_rows = store.rarity_training_rows().len();
    let rar_path = data_dir.join("models").join("rarity.json");
    if auto_learn_due(store, "auto_learn_rarity_rows", &rar_path, rar_rows, 20) {
        if let Ok(rep) = crate::learn::retrain_rarity(data_dir, models_dir, store, vision, None) {
            store.set_meta("auto_learn_rarity_rows", &rar_rows.to_string());
            eprintln!(
                "auto-learn rarity: {} photos, {} classes, held-out {}/{}",
                rep.photos, rep.classes, rep.held_out_right, rep.held_out_total
            );
        }
    }
}

pub fn start_background(
    data_dir: PathBuf,
    models_dir: PathBuf,
    catalog: Arc<Catalog>,
    images: Arc<ImageCache>,
    backups: Arc<Backups>,
    seller: Arc<Seller>,
    vision: Arc<VisionEngine>,
) {
    std::thread::Builder::new()
        .name("iris-backups".into())
        .spawn(move || loop {
            if backups.saved().is_empty() {
                let _ = backups.save(false);
            }
            std::thread::sleep(Duration::from_secs(3600));
            let _ = backups.save(false);
        })
        .ok();

    let learn_store = Arc::clone(&catalog.store);
    let learn_vision = Arc::clone(&vision);
    std::thread::Builder::new()
        .name("iris-worker".into())
        .spawn(move || {
            let mut tried: HashSet<String> = HashSet::new();
            let mut settled: HashSet<i64> = HashSet::new();
            loop {
                let mut busy = 0usize;
                let mut offline = false;
                for list_id in catalog.store.started_list_ids() {
                    if settled.contains(&list_id) {
                        continue;
                    }
                    if let Some(lst) = catalog.store.get_list(list_id) {
                        if lst.set_code != CUSTOM_SET_CODE {
                            let cards = catalog.store.cards(list_id);
                            for c in cards.iter().take(24) {
                                if let Some(ref base) = c.image_base {
                                    let pref = crate::catalog::prefix_for(base, &lst.set_code);
                                    if let Some(names) =
                                        catalog.store.image_filenames_for(&c.card_title, &pref)
                                    {
                                        if let Some(f) = crate::wikitext::pick_picture(
                                            &names,
                                            &c.card_title,
                                            base,
                                            &lst.set_code,
                                            &lst.language,
                                            c.rarities.first().map(|s| s.as_str()),
                                            "unlimited",
                                        ) {
                                            if !tried.contains(&f)
                                                && !(images.has(&f, "thumb")
                                                    && images.has(&f, "large"))
                                            {
                                                if images.prepare(&f, true).is_err() {
                                                    offline = true;
                                                    break;
                                                }
                                                tried.insert(f);
                                                busy += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if offline {
                        break;
                    }
                    settled.insert(list_id);
                    if busy > 0 {
                        break;
                    }
                }
                if busy == 0 {
                    busy = fetch_covers(&catalog, &images);
                }
                if busy == 0 {
                    busy = sync_catalog_step(&catalog);
                }
                if busy == 0 {
                    vision.unload_idle(300);
                    std::thread::sleep(Duration::from_secs(30));
                }
            }
        })
        .ok();

    let hours: u64 = std::env::var("EBAY_AUTO_HOURS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    std::thread::Builder::new()
        .name("iris-auto-learn".into())
        .spawn(move || {
            // Wait briefly after startup so initial requests stay snappy.
            std::thread::sleep(Duration::from_secs(120));
            loop {
                run_auto_learn_step(&data_dir, &models_dir, &learn_store, &learn_vision);
                std::thread::sleep(Duration::from_secs(6 * 3600));
            }
        })
        .ok();
    std::thread::Builder::new()
        .name("iris-ebay-auto".into())
        .spawn(move || {
            std::thread::sleep(Duration::from_secs(300));
            loop {
                if seller.settings().auto && seller.setup_missing().is_empty() {
                    seller.run_in_background(false);
                }
                std::thread::sleep(Duration::from_secs(hours.max(1) * 3600));
            }
        })
        .ok();
}
