mod backups;
mod catalog;
mod cli;
mod ebay;
mod http;
mod images;
mod learn;
mod numbers;
mod photos;
mod rarities;
mod store;
mod store_ops;
mod views;
mod vision;
mod wikitext;
mod worker;
mod yugipedia;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{get, patch, post, put};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::{Local, Utc};
use image::DynamicImage;
use parking_lot::Mutex;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::backups::Backups;
use crate::catalog::Catalog;
use crate::ebay::Seller;
use crate::http::{
    etag_matches, file_etag, is_compressible, json_err, json_ok, mime_for, models_version,
    not_modified, page_version, safe_web_path, send_bodies, send_cached, serve_file_cached,
    versioned_page, Bodies, CLIENT_MODELS,
};
use crate::images::ImageCache;
use crate::numbers::LANGUAGES;
use crate::photos::{
    decode_photo, photo_path, remove_photo, sized_photo,
};
use crate::rarities::{rarity_name, UNKNOWN_RARITY};
use crate::store::{Store, DB_FILENAME};
use crate::views::{build_binder, build_cards_bytes, build_list_body, build_suggest};
use crate::vision::VisionEngine;
use crate::yugipedia::Yugipedia;

const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

#[derive(Hash, Eq, PartialEq, Clone)]
enum CacheKey {
    Binder(bool),
    Page(bool),
    Cards,
    SetCodes,
    Rarities,
    Model(String),
    List(i64, String),
    Asset(String),
}

#[derive(Clone, Default, Serialize)]
struct MismatchCheckStatus {
    running: bool,
    total: usize,
    done: usize,
    failed: usize,
    mismatches: usize,
    finished_at: Option<String>,
}

#[derive(Clone, Default, Serialize)]
struct LearnStatus {
    running: bool,
    rarity: Option<learn::RarityLearnReport>,
    error: Option<String>,
    finished_at: Option<String>,
}

const SCAN_CACHE_MAX: usize = 6;
const SCAN_CACHE_TTL: Duration = Duration::from_secs(300);

struct CachedScan {
    id: String,
    raw: Bytes,
    decoded: Arc<DynamicImage>,
    quad: Option<[(f64, f64); 4]>,
    at: Instant,
}

struct AppState {
    data_dir: PathBuf,
    web_dir: PathBuf,
    models_dir: PathBuf,
    store: Arc<Store>,
    catalog: Arc<Catalog>,
    images: Arc<ImageCache>,
    backups: Arc<Backups>,
    seller: Arc<Seller>,
    vision: Arc<VisionEngine>,
    mismatch_check: Arc<Mutex<MismatchCheckStatus>>,
    learn: Arc<Mutex<LearnStatus>>,
    scans: Mutex<VecDeque<CachedScan>>,
    version: String,
    started: String,
    html_head: Vec<u8>,
    html_rest: Vec<u8>,
    cache: Mutex<HashMap<CacheKey, (u64, Arc<Bodies>)>>,
}

fn get_or_build(
    state: &AppState,
    key: CacheKey,
    ver: u64,
    build: impl FnOnce() -> Vec<u8>,
) -> Arc<Bodies> {
    {
        let cache = state.cache.lock();
        if let Some((cv, bodies)) = cache.get(&key) {
            if *cv == ver {
                return Arc::clone(bodies);
            }
        }
    }
    let bodies = Bodies::new(build());
    let mut cache = state.cache.lock();
    cache.insert(key, (ver, Arc::clone(&bodies)));
    bodies
}

async fn get_version(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")],
        state.version.clone(),
    )
}

async fn get_set_codes(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let ver = state.store.version();
    let etag = format!("\"{}-{}-sc\"", state.started, ver);
    if etag_matches(headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()), &etag) {
        return not_modified(&etag, "no-cache");
    }
    let bodies = get_or_build(&state, CacheKey::SetCodes, ver, || {
        let codes = state.store.known_set_codes();
        serde_json::to_vec(&serde_json::json!({ "codes": codes })).unwrap()
    });
    send_cached(&headers, &bodies, "application/json", Some(&etag))
}

#[derive(Deserialize)]
struct BinderQuery {
    #[serde(default)]
    empty: bool,
}

async fn get_binder(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BinderQuery>,
    headers: HeaderMap,
) -> Response {
    let ver = state.store.version();
    let etag = format!("\"{}-{}-b{}\"", state.started, ver, q.empty as u8);
    if etag_matches(headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()), &etag) {
        return not_modified(&etag, "no-cache");
    }
    let bodies = get_or_build(&state, CacheKey::Binder(q.empty), ver, || {
        serde_json::to_vec(&build_binder(&state.store, q.empty)).unwrap()
    });
    send_cached(&headers, &bodies, "application/json", Some(&etag))
}

async fn get_index(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let empty = headers
        .get(header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .map(|c| c.split(';').any(|p| p.trim() == "iris_empty=1"))
        .unwrap_or(false);
    let ver = state.store.version();
    let etag = format!("\"{}-{}-{}-{}\"", state.version, state.started, ver, empty as u8);
    if etag_matches(headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()), &etag) {
        return not_modified(&etag, "no-cache");
    }
    let bodies = get_or_build(&state, CacheKey::Page(empty), ver, || {
        let binder = get_or_build(&state, CacheKey::Binder(empty), ver, || {
            serde_json::to_vec(&build_binder(&state.store, empty)).unwrap()
        });
        let escaped = String::from_utf8_lossy(&binder.plain).replace('<', "\\u003c");
        let tag = format!(
            "<script type=\"application/json\" id=\"binder-data\" data-empty=\"{empty}\">"
        );
        let mut page =
            Vec::with_capacity(state.html_head.len() + tag.len() + escaped.len() + 18 + state.html_rest.len());
        page.extend_from_slice(&state.html_head);
        page.extend_from_slice(tag.as_bytes());
        page.extend_from_slice(escaped.as_bytes());
        page.extend_from_slice(b"</script>\n</head>");
        page.extend_from_slice(&state.html_rest);
        page
    });
    send_cached(&headers, &bodies, "text/html; charset=utf-8", Some(&etag))
}

async fn get_cards(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let ver = state.store.version();
    let etag = format!("\"{}-{}-0\"", state.started, ver);
    if etag_matches(headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()), &etag) {
        return not_modified(&etag, "no-cache");
    }
    let bodies = get_or_build(&state, CacheKey::Cards, ver, || {
        build_cards_bytes(&state.store)
    });
    send_cached(&headers, &bodies, "application/json", Some(&etag))
}

#[derive(Deserialize)]
struct ListQuery {
    #[serde(default = "default_unlimited")]
    edition: String,
}
fn default_unlimited() -> String {
    "unlimited".to_string()
}

async fn get_list(
    State(state): State<Arc<AppState>>,
    AxumPath(list_id): AxumPath<i64>,
    Query(q): Query<ListQuery>,
    headers: HeaderMap,
) -> Response {
    let Some(lst) = state.store.get_list(list_id) else {
        return json_err(StatusCode::NOT_FOUND, "That set isn't in the binder.");
    };
    let ver = state.store.version();
    let ed = q.edition.clone();
    let etag = format!("\"{}-{}-l{}-{}\"", state.started, ver, list_id, ed);
    if etag_matches(headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()), &etag) {
        return not_modified(&etag, "no-cache");
    }
    let bodies = get_or_build(&state, CacheKey::List(list_id, ed.clone()), ver, || {
        serde_json::to_vec(&build_list_body(&state.store, &lst, &ed)).unwrap()
    });
    send_cached(&headers, &bodies, "application/json", Some(&etag))
}

#[derive(Deserialize)]
struct LookupQuery {
    q: String,
    list_id: Option<i64>,
}

async fn get_lookup(State(state): State<Arc<AppState>>, Query(q): Query<LookupQuery>) -> Response {
    let catalog = Arc::clone(&state.catalog);
    let res = tokio::task::spawn_blocking(move || catalog.lookup(&q.q, q.list_id))
        .await
        .unwrap();
    json_ok(&res)
}

async fn get_suggest(State(state): State<Arc<AppState>>, Query(q): Query<LookupQuery>) -> Response {
    let suggestions = build_suggest(&state.store, &q.q, q.list_id, 8);
    json_ok(&serde_json::json!({ "suggestions": suggestions }))
}

async fn get_rarities(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let ver = state.store.version();
    let bodies = get_or_build(&state, CacheKey::Rarities, ver, || {
        serde_json::to_vec(&state.catalog.rarity_guide()).unwrap()
    });
    send_cached(&headers, &bodies, "application/json", None)
}

#[derive(Deserialize)]
struct CopyIn {
    list_id: i64,
    number: String,
    rarity: String,
    #[serde(default = "default_unlimited")]
    edition: String,
    #[serde(default)]
    copy_id: Option<i64>,
    guessed_rarity: Option<String>,
    guessed_edition: Option<String>,
    guessed_number: Option<String>,
}

async fn post_copy(State(state): State<Arc<AppState>>, Json(body): Json<CopyIn>) -> Response {
    let Some(card) = state.store.find_card(body.list_id, &body.number) else {
        return json_err(StatusCode::NOT_FOUND, "No such card.");
    };
    let allowed: Vec<&str> = if card.rarities.is_empty() {
        vec![UNKNOWN_RARITY]
    } else {
        card.rarities.iter().map(|s| s.as_str()).collect()
    };
    if !allowed.contains(&body.rarity.as_str()) {
        return json_err(StatusCode::BAD_REQUEST, "That rarity isn't listed for this card.");
    }
    let copy_id = state.store.add_copy(
        body.list_id,
        &body.number,
        &body.rarity,
        &body.edition,
        body.guessed_rarity.as_deref(),
        body.guessed_edition.as_deref(),
        body.guessed_number.as_deref(),
    );
    let owned = state
        .store
        .owned(body.list_id, &body.number, Some(&body.edition));
    json_ok(&serde_json::json!({ "copy_id": copy_id, "owned": owned }))
}

async fn post_remove_copy(State(state): State<Arc<AppState>>, Json(body): Json<CopyIn>) -> Response {
    if state.store.find_card(body.list_id, &body.number).is_none() {
        return json_err(StatusCode::NOT_FOUND, "No such card.");
    }
    let taken = if let Some(copy_id) = body.copy_id {
        state.store.remove_by_id(copy_id, body.list_id, &body.number)
    } else {
        state
            .store
            .remove_one(body.list_id, &body.number, &body.rarity, Some(&body.edition))
    };
    if let Some(ref t) = taken {
        remove_photo(&state.data_dir, t.get("front_photo").and_then(|v| v.as_str()));
        remove_photo(&state.data_dir, t.get("back_photo").and_then(|v| v.as_str()));
    }
    let owned = state
        .store
        .owned(body.list_id, &body.number, Some(&body.edition));
    json_ok(&serde_json::json!({ "owned": owned, "removed": taken }))
}

#[derive(Deserialize)]
struct CustomCardIn {
    name: String,
    #[serde(default = "default_ko")]
    language: String,
    #[serde(default)]
    number: String,
    #[serde(default = "default_ur")]
    rarity: String,
}
fn default_ko() -> String {
    "ko".to_string()
}
fn default_ur() -> String {
    "UR".to_string()
}

async fn post_custom_card(
    State(state): State<Arc<AppState>>,
    Json(body): Json<CustomCardIn>,
) -> Response {
    let name = body.name.trim();
    if name.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "Card name is required.");
    }
    if !LANGUAGES.iter().any(|(c, _)| *c == body.language) {
        return json_err(StatusCode::BAD_REQUEST, "Unknown language.");
    }
    let rarity = if body.rarity.trim().is_empty() {
        UNKNOWN_RARITY
    } else {
        body.rarity.trim()
    };
    let (lst, number, copy_id) = state
        .store
        .add_custom_card(&body.language, name, &body.number, rarity);
    json_ok(&serde_json::json!({
        "list_id": lst.id,
        "edition": "unlimited",
        "number": number,
        "copy_id": copy_id,
    }))
}

#[derive(Deserialize)]
struct CopyEdit {
    rarity: Option<String>,
    edition: Option<String>,
    card: Option<String>,
    card_list_id: Option<i64>,
}

async fn patch_copy(
    State(state): State<Arc<AppState>>,
    AxumPath(copy_id): AxumPath<i64>,
    Json(body): Json<CopyEdit>,
) -> Response {
    let Some(copy) = state.store.get_copy(copy_id) else {
        return json_err(StatusCode::NOT_FOUND, "No such copy.");
    };
    if let Some(ref card_q) = body.card {
        let catalog = Arc::clone(&state.catalog);
        let q = card_q.clone();
        let list_id = body.card_list_id;
        let found = tokio::task::spawn_blocking(move || catalog.lookup(&q, list_id))
            .await
            .unwrap();
        if !found.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            let msg = found
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Card not found.");
            return json_err(StatusCode::BAD_REQUEST, msg);
        }
        let lid = found["list"]["id"].as_i64().unwrap();
        let num = found["card"]["number"].as_str().unwrap().to_string();
        let Some(target) = state.store.find_card(lid, &num) else {
            return json_err(StatusCode::NOT_FOUND, "No such card.");
        };
        let rars: Vec<String> = if target.rarities.is_empty() {
            vec![UNKNOWN_RARITY.to_string()]
        } else {
            target.rarities
        };
        let rarity = body
            .rarity
            .filter(|r| rars.contains(r))
            .or_else(|| if rars.contains(&copy.rarity) { Some(copy.rarity.clone()) } else { None })
            .unwrap_or_else(|| rars[0].clone());
        state.store.update_copy(
            copy_id,
            &rarity,
            body.edition.as_deref().unwrap_or(&copy.edition),
            Some(lid),
            Some(&num),
        );
    } else {
        let rarity = body.rarity.unwrap_or_else(|| copy.rarity.clone());
        if rarity != copy.rarity {
            if let Some(card) = state.store.find_card(copy.list_id, &copy.number) {
                let allowed: Vec<&str> = if card.rarities.is_empty() {
                    vec![UNKNOWN_RARITY]
                } else {
                    card.rarities.iter().map(|s| s.as_str()).collect()
                };
                if !allowed.contains(&rarity.as_str()) {
                    return json_err(StatusCode::BAD_REQUEST, "That rarity isn't listed for this card.");
                }
            }
        }
        state.store.update_copy(
            copy_id,
            &rarity,
            body.edition.as_deref().unwrap_or(&copy.edition),
            None,
            None,
        );
    }
    let updated = state.store.get_copy(copy_id).unwrap();
    json_ok(&serde_json::to_value(updated).unwrap())
}

async fn post_read_checked(
    State(state): State<Arc<AppState>>,
    AxumPath(copy_id): AxumPath<i64>,
) -> Response {
    if state.store.get_copy(copy_id).is_none() {
        return json_err(StatusCode::NOT_FOUND, "No such copy.");
    }
    state.store.check_read(copy_id);
    json_ok(&serde_json::json!({ "ok": true }))
}

#[derive(Deserialize)]
struct CopyPhotosQuery {
    list_id: i64,
    number: String,
    edition: Option<String>,
}

async fn get_copy_photos(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CopyPhotosQuery>,
) -> Response {
    let rows = state
        .store
        .copy_photos_rows(q.list_id, &q.number, q.edition.as_deref());
    let copies: Vec<serde_json::Map<String, serde_json::Value>> = rows
        .into_iter()
        .map(|(mut c, ebay)| {
            c.insert("ebay".into(), state.seller.listing_view(ebay.as_ref()));
            c
        })
        .collect();
    json_ok(&serde_json::json!({ "copies": copies }))
}

// --- eBay routes ---

async fn get_ebay_status(State(state): State<Arc<AppState>>) -> Response {
    json_ok(&state.seller.status())
}

async fn get_ebay_connect(State(state): State<Arc<AppState>>) -> Response {
    let missing = state.seller.config.missing();
    if !missing.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("Set {} on the server first.", missing.join(", ")),
        );
    }
    Redirect::to(&state.seller.consent_url()).into_response()
}

#[derive(Deserialize)]
struct EbayCallbackQuery {
    code: Option<String>,
    #[serde(default)]
    state: String,
    error: Option<String>,
}

async fn get_ebay_callback(
    State(state): State<Arc<AppState>>,
    Query(q): Query<EbayCallbackQuery>,
) -> Response {
    if let Some(code) = q.code {
        let seller = Arc::clone(&state.seller);
        let st = q.state.clone();
        let res = tokio::task::spawn_blocking(move || seller.finish_consent(&code, &st))
            .await
            .unwrap();
        if let Err(err) = res {
            state.store.set_meta("ebay_connect_error", &err);
        }
    } else {
        let msg = match q.error {
            Some(e) => format!("eBay said: {e}"),
            None => "eBay sign-in was cancelled.".to_string(),
        };
        state.store.set_meta("ebay_connect_error", &msg);
    }
    Redirect::to("/#/settings").into_response()
}

async fn post_ebay_disconnect(State(state): State<Arc<AppState>>) -> Response {
    state.seller.disconnect();
    json_ok(&state.seller.status())
}

async fn put_ebay_settings(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    state.seller.save_settings(&body);
    json_ok(&state.seller.status())
}

async fn get_ebay_options(State(state): State<Arc<AppState>>) -> Response {
    let seller = Arc::clone(&state.seller);
    match tokio::task::spawn_blocking(move || seller.options()).await.unwrap() {
        Ok(v) => json_ok(&v),
        Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
    }
}

#[derive(Deserialize)]
struct EbayLocationIn {
    postcode: String,
    #[serde(default = "default_gb")]
    country: String,
    #[serde(default)]
    city: String,
}
fn default_gb() -> String {
    "GB".to_string()
}

async fn post_ebay_location(
    State(state): State<Arc<AppState>>,
    Json(body): Json<EbayLocationIn>,
) -> Response {
    let pc = body.postcode.trim().to_string();
    if pc.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "Type the postcode cards ship from.");
    }
    let country = {
        let c = body.country.trim().to_ascii_uppercase();
        if c.is_empty() { "GB".to_string() } else { c }
    };
    let city = body.city.trim().to_string();
    let seller = Arc::clone(&state.seller);
    match tokio::task::spawn_blocking(move || seller.create_location("iris", &pc, &country, &city))
        .await
        .unwrap()
    {
        Ok(()) => {
            state
                .seller
                .save_settings(&serde_json::json!({ "location_key": "iris" }));
            json_ok(&state.seller.status())
        }
        Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
    }
}

async fn get_ebay_duplicates(State(state): State<Arc<AppState>>) -> Response {
    let rows = state.seller.duplicates_preview();
    let mut rnames = BTreeMap::new();
    for r in &rows {
        if let Some(code) = r.get("rarity").and_then(|v| v.as_str()) {
            rnames.insert(code.to_string(), rarity_name(code));
        }
    }
    json_ok(&serde_json::json!({ "duplicates": rows, "rarity_names": rnames }))
}

#[derive(Deserialize)]
struct EbayRunIn {
    #[serde(default)]
    retry_failed: bool,
}

async fn post_ebay_run(
    State(state): State<Arc<AppState>>,
    Json(body): Json<EbayRunIn>,
) -> Response {
    let todo = state.seller.setup_missing();
    if !todo.is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("eBay selling isn't set up yet: {}.", todo[0].to_lowercase()),
        );
    }
    let started = state.seller.run_in_background(body.retry_failed);
    json_ok(&serde_json::json!({ "started": started }))
}

fn ebay_copy_body(state: &AppState, copy_id: i64) -> Result<serde_json::Value, Response> {
    let Some(copy) = state.store.sale_candidate(copy_id) else {
        return Err(json_err(StatusCode::NOT_FOUND, "No such copy."));
    };
    let listing = state.store.ebay_listing(copy_id);
    let reason = state.seller.why_not(&copy);
    let (price, source) = if reason.is_some() {
        (None, None)
    } else {
        let (p, s) = state.seller.suggested_price(&copy, true);
        (Some(p), Some(s))
    };
    let todo = state.seller.setup_missing();
    let final_reason = reason.clone().or_else(|| todo.first().cloned());
    Ok(serde_json::json!({
        "listing": state.seller.listing_view(listing.as_ref()),
        "price": price,
        "price_source": source,
        "reason": final_reason,
        "currency": state.seller.config.currency(),
        "ready": reason.is_none() && todo.is_empty(),
    }))
}

async fn get_ebay_copy(
    State(state): State<Arc<AppState>>,
    AxumPath(copy_id): AxumPath<i64>,
) -> Response {
    let st = Arc::clone(&state);
    match tokio::task::spawn_blocking(move || ebay_copy_body(&st, copy_id)).await.unwrap() {
        Ok(v) => json_ok(&v),
        Err(r) => r,
    }
}

#[derive(Deserialize)]
struct EbayListIn {
    price: Option<f64>,
}

async fn post_ebay_copy(
    State(state): State<Arc<AppState>>,
    AxumPath(copy_id): AxumPath<i64>,
    Json(body): Json<EbayListIn>,
) -> Response {
    if state.store.get_copy(copy_id).is_none() {
        return json_err(StatusCode::NOT_FOUND, "No such copy.");
    }
    let seller = Arc::clone(&state.seller);
    let res = tokio::task::spawn_blocking(move || seller.list_copy(copy_id, body.price, false))
        .await
        .unwrap();
    if let Err(e) = res {
        return json_err(StatusCode::BAD_REQUEST, e);
    }
    let st = Arc::clone(&state);
    match tokio::task::spawn_blocking(move || ebay_copy_body(&st, copy_id)).await.unwrap() {
        Ok(v) => json_ok(&v),
        Err(r) => r,
    }
}

async fn delete_ebay_copy(
    State(state): State<Arc<AppState>>,
    AxumPath(copy_id): AxumPath<i64>,
) -> Response {
    if state.store.get_copy(copy_id).is_none() {
        return json_err(StatusCode::NOT_FOUND, "No such copy.");
    }
    let seller = Arc::clone(&state.seller);
    let res = tokio::task::spawn_blocking(move || seller.end_listing(copy_id))
        .await
        .unwrap();
    if let Err(e) = res {
        return json_err(StatusCode::BAD_GATEWAY, e);
    }
    let st = Arc::clone(&state);
    match tokio::task::spawn_blocking(move || ebay_copy_body(&st, copy_id)).await.unwrap() {
        Ok(v) => json_ok(&v),
        Err(r) => r,
    }
}

#[derive(Deserialize, Default)]
struct PhotoUploadQuery {
    #[serde(default)]
    scan_id: Option<String>,
}

async fn post_copy_photo(
    State(state): State<Arc<AppState>>,
    AxumPath((copy_id, side)): AxumPath<(i64, String)>,
    Query(q): Query<PhotoUploadQuery>,
    body: Bytes,
) -> Response {
    if !matches!(side.as_str(), "front" | "back") {
        return json_err(StatusCode::BAD_REQUEST, "Side must be 'front' or 'back'.");
    }
    if state.store.get_copy(copy_id).is_none() {
        return json_err(StatusCode::NOT_FOUND, "No such copy.");
    }
    let cached = if body.is_empty() {
        let Some(ref scan_id) = q.scan_id else {
            return json_err(StatusCode::BAD_REQUEST, "Empty image upload.");
        };
        let now = Instant::now();
        let mut scans = state.scans.lock();
        scans.retain(|s| now.duration_since(s.at) < SCAN_CACHE_TTL);
        let Some(hit) = scans.iter().find(|s| &s.id == scan_id) else {
            return json_err(StatusCode::GONE, "Scan expired; re-upload the photo.");
        };
        Some((hit.raw.clone(), Arc::clone(&hit.decoded), hit.quad))
    } else {
        None
    };
    let data_dir = state.data_dir.clone();
    let side_cl = side.clone();
    let vision = Arc::clone(&state.vision);
    let res = tokio::task::spawn_blocking(move || {
        if let Some((raw, decoded, quad)) = cached {
            let cropped = quad
                .and_then(|q| vision.crop_card_display_from_quad(&decoded, q))
                .unwrap_or_else(|| (*decoded).clone());
            photos::save_photo_with_image(&data_dir, copy_id, &side_cl, &raw, Some(cropped), false)
        } else {
            let decoded = photos::decode_photo(&body)?;
            let cropped = vision.crop_card_display(&decoded).unwrap_or(decoded);
            photos::save_photo_with_image(&data_dir, copy_id, &side_cl, &body, Some(cropped), false)
        }
    })
    .await
    .unwrap();
    let (filename, saved_img) = match res {
        Ok(pair) => pair,
        Err(msg) => return json_err(StatusCode::BAD_REQUEST, msg),
    };
    let prev = state.store.set_copy_photo(copy_id, &side, Some(&filename));
    if let Some(p) = prev {
        if p != filename {
            remove_photo(&state.data_dir, Some(&p));
        }
    }
    let bg_dir = state.data_dir.clone();
    let bg_file = filename.clone();
    let bg_img = Arc::new(saved_img);
    let prep_img = Arc::clone(&bg_img);
    tokio::task::spawn_blocking(move || photos::prepare_photo_with_image(&bg_dir, &bg_file, &prep_img));

    json_ok(&serde_json::json!({
        "copy_id": copy_id,
        "side": side,
        "filename": filename,
    }))
}

async fn delete_copy_photo(
    State(state): State<Arc<AppState>>,
    AxumPath((copy_id, side)): AxumPath<(i64, String)>,
) -> Response {
    if !matches!(side.as_str(), "front" | "back") {
        return json_err(StatusCode::BAD_REQUEST, "Side must be 'front' or 'back'.");
    }
    if state.store.get_copy(copy_id).is_none() {
        return json_err(StatusCode::NOT_FOUND, "No such copy.");
    }
    let prev = state.store.set_copy_photo(copy_id, &side, None);
    remove_photo(&state.data_dir, prev.as_deref());
    json_ok(&serde_json::json!({ "copy_id": copy_id, "side": side }))
}

async fn post_read_number(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let vision = Arc::clone(&state.vision);
    let raw = body.clone();
    let res = tokio::task::spawn_blocking(move || {
        let img = decode_photo(&body)?;
        let (val, quad) = vision.read_number_with_quad(&img);
        Ok::<_, String>((val, img, quad))
    })
    .await
    .unwrap();
    match res {
        Ok((val, img, quad)) => {
            let mut id_bytes = [0u8; 8];
            rand::rng().fill_bytes(&mut id_bytes);
            let scan_id = hex::encode(id_bytes);
            let now = Instant::now();
            {
                let mut scans = state.scans.lock();
                scans.retain(|s| now.duration_since(s.at) < SCAN_CACHE_TTL);
                while scans.len() >= SCAN_CACHE_MAX {
                    scans.pop_front();
                }
                scans.push_back(CachedScan {
                    id: scan_id.clone(),
                    raw,
                    decoded: Arc::new(img),
                    quad,
                    at: now,
                });
            }
            let mut resp = json_ok(&val);
            if let Ok(hv) = HeaderValue::from_str(&scan_id) {
                resp.headers_mut().insert("x-scan-id", hv);
            }
            resp
        }
        Err(msg) => json_err(StatusCode::BAD_REQUEST, msg),
    }
}

async fn post_read_name(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let vision = Arc::clone(&state.vision);
    let res = tokio::task::spawn_blocking(move || -> Result<Option<String>, String> {
        let img = decode_photo(&body)?;
        Ok(vision.sure_art_title(&img))
    })
    .await
    .unwrap();
    match res {
        Ok(name) => json_ok(&serde_json::json!({ "name": name, "read": serde_json::Value::Null })),
        Err(msg) => json_err(StatusCode::BAD_REQUEST, msg),
    }
}

pub(crate) fn parse_multi_frames(body: &[u8]) -> Result<Vec<&[u8]>, String> {
    if body.len() < 4 {
        return Err("Missing frame count header.".into());
    }
    let count = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
    if count == 0 || count > 6 {
        return Err("Expected between 1 and 6 frames.".into());
    }
    let mut pos = 4usize;
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > body.len() {
            return Err("Truncated frame length.".into());
        }
        let len = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if len == 0 || pos + len > body.len() {
            return Err("Invalid or truncated frame payload.".into());
        }
        frames.push(&body[pos..pos + len]);
        pos += len;
    }
    Ok(frames)
}

async fn post_score_rarity_multi(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let vision = Arc::clone(&state.vision);
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let raw_frames = parse_multi_frames(&body)?;
        let mut views = Vec::with_capacity(raw_frames.len());
        for frame in raw_frames {
            let img = decode_photo(frame)?;
            views.push(vision.crop_card(&img).unwrap_or(img));
        }
        let count = views.len();
        let rarities = vision
            .score_rarity_multi(&views)
            .ok_or_else(|| "Rarity model unavailable.".to_string())?;
        Ok(serde_json::json!({ "rarities": rarities, "frames": count }))
    })
    .await
    .unwrap();
    match res {
        Ok(val) => json_ok(&val),
        Err(msg) => json_err(StatusCode::BAD_REQUEST, msg),
    }
}

#[derive(Deserialize, Default)]
struct LearnRequest {
    #[serde(default)]
    target: Option<String>,
}

async fn get_learn_status(State(state): State<Arc<AppState>>) -> Response {
    let status = state.learn.lock().clone();
    json_ok(&serde_json::to_value(&status).unwrap())
}

async fn post_learn(
    State(state): State<Arc<AppState>>,
    body: Option<Json<LearnRequest>>,
) -> Response {
    let target = body
        .and_then(|b| b.0.target)
        .unwrap_or_else(|| "all".to_string());
    let initial = {
        let mut st = state.learn.lock();
        if st.running {
            return json_ok(&serde_json::to_value(&*st).unwrap());
        }
        st.running = true;
        st.error = None;
        st.clone()
    };
    let data_dir = state.data_dir.clone();
    let models_dir = state.models_dir.clone();
    let store = Arc::clone(&state.store);
    let vision = Arc::clone(&state.vision);
    let status = Arc::clone(&state.learn);
    std::thread::Builder::new()
        .name("iris-learn".into())
        .spawn(move || {
            let mut errs = Vec::new();
            let rar = if target == "all" || target == "rarity" {
                match learn::retrain_rarity(&data_dir, &models_dir, &store, &vision, None) {
                    Ok(rep) => Some(rep),
                    Err(e) => {
                        errs.push(format!("rarity: {e}"));
                        None
                    }
                }
            } else {
                None
            };
            let mut st = status.lock();
            if rar.is_some() {
                st.rarity = rar;
            }
            st.error = if errs.is_empty() {
                None
            } else {
                Some(errs.join("; "))
            };
            st.running = false;
            st.finished_at = Some(Utc::now().to_rfc3339());
        })
        .ok();
    json_ok(&serde_json::to_value(&initial).unwrap())
}

// --- Check for mismatches ---

async fn get_check_mismatches_status(State(state): State<Arc<AppState>>) -> Response {
    let status = state.mismatch_check.lock().clone();
    json_ok(&serde_json::to_value(&status).unwrap())
}

async fn post_check_mismatches(State(state): State<Arc<AppState>>) -> Response {
    {
        let st = state.mismatch_check.lock();
        if st.running {
            return json_ok(&serde_json::to_value(&*st).unwrap());
        }
    }
    let pending: std::collections::VecDeque<i64> = state
        .store
        .copies_with_front_photo()
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    let job = MismatchCheckJob {
        total: pending.len(),
        done: 0,
        failed: 0,
        mismatches: 0,
        pending,
    };
    let initial = {
        let mut st = state.mismatch_check.lock();
        st.running = job.total > 0;
        st.total = job.total;
        st.done = 0;
        st.failed = 0;
        st.mismatches = 0;
        st.finished_at = (job.total == 0).then(|| Utc::now().to_rfc3339());
        st.clone()
    };
    if job.total > 0 {
        save_mismatch_job(&state.data_dir, &job);
        spawn_mismatch_check(
            state.data_dir.clone(),
            Arc::clone(&state.vision),
            Arc::clone(&state.store),
            Arc::clone(&state.mismatch_check),
            job,
        );
    }
    json_ok(&serde_json::to_value(&initial).unwrap())
}

#[derive(Serialize, Deserialize)]
struct MismatchCheckJob {
    total: usize,
    done: usize,
    failed: usize,
    mismatches: usize,
    pending: std::collections::VecDeque<i64>,
}

fn mismatch_job_path(data_dir: &Path) -> PathBuf {
    data_dir.join("mismatch_check.json")
}

fn save_mismatch_job(data_dir: &Path, job: &MismatchCheckJob) {
    let path = mismatch_job_path(data_dir);
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, serde_json::to_vec(job).unwrap()).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

fn load_mismatch_job(data_dir: &Path) -> Option<MismatchCheckJob> {
    let job: MismatchCheckJob =
        serde_json::from_slice(&std::fs::read(mismatch_job_path(data_dir)).ok()?).ok()?;
    (!job.pending.is_empty()).then_some(job)
}

fn spawn_mismatch_check(
    data_dir: PathBuf,
    vision: Arc<VisionEngine>,
    store: Arc<Store>,
    status: Arc<Mutex<MismatchCheckStatus>>,
    mut job: MismatchCheckJob,
) {
    {
        let mut st = status.lock();
        st.running = true;
        st.total = job.total;
        st.done = job.done;
        st.failed = job.failed;
        st.mismatches = job.mismatches;
        st.finished_at = None;
    }
    tokio::task::spawn_blocking(move || {
        const BATCH_SIZE: usize = 4;
        while !job.pending.is_empty() {
            let mut chunk = Vec::with_capacity(BATCH_SIZE);
            while chunk.len() < BATCH_SIZE {
                let Some(copy_id) = job.pending.pop_front() else { break };
                chunk.push(copy_id);
            }
            let targets: Vec<_> = chunk
                .into_iter()
                .map(|copy_id| {
                    let info = store.get_copy(copy_id).and_then(|c| {
                        let front_name = c.front_photo?;
                        let front_path = photo_path(&data_dir, &front_name)?;
                        let listed_rarities = store
                            .find_card(c.list_id, &c.number)
                            .map(|card| card.rarities)
                            .unwrap_or_default();
                        Some((front_name, front_path, c.number, listed_rarities))
                    });
                    (copy_id, info)
                })
                .collect();

            // Decode front photos for the batch in parallel.
            let decoded: Vec<_> = std::thread::scope(|s| {
                let handles: Vec<_> = targets
                    .into_iter()
                    .map(|(copy_id, info)| {
                        s.spawn(move || {
                            let loaded = info.and_then(|(name, path, number, rarities)| {
                                let img = image::open(&path).ok()?;
                                Some((name, img, number, rarities))
                            });
                            (copy_id, loaded)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut batch_checks = Vec::with_capacity(decoded.len());
            for (copy_id, loaded) in decoded {
                let Some((front_name, front_img, saved_number, listed_rarities)) = loaded else {
                    job.failed += 1;
                    continue;
                };
                let check = vision.check_card_photo(&front_img, &saved_number, &listed_rarities);
                batch_checks.push((copy_id, front_name, check.number, check.rarity, check.edition));
                job.done += 1;
            }
            job.mismatches += store.save_photo_checks_batch(&batch_checks);

            save_mismatch_job(&data_dir, &job);
            let mut st = status.lock();
            st.done = job.done;
            st.failed = job.failed;
            st.mismatches = job.mismatches;
        }
        let _ = std::fs::remove_file(mismatch_job_path(&data_dir));
        let mut st = status.lock();
        st.running = false;
        st.finished_at = Some(Utc::now().to_rfc3339());
    });
}

// --- Backups ---

async fn get_backup(State(state): State<Arc<AppState>>) -> Response {
    let backups = Arc::clone(&state.backups);
    let res = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let tmp = tempfile::Builder::new()
            .prefix("iris-backup-")
            .tempdir()
            .map_err(|e| e.to_string())?;
        let archive = tmp.path().join("iris-backup.zip");
        backups.write(&archive)?;
        std::fs::read(&archive).map_err(|e| e.to_string())
    })
    .await
    .unwrap();
    match res {
        Ok(bytes) => {
            let name = format!("iris-backup-{}.zip", Local::now().format("%Y-%m-%d"));
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/zip")
                .header(header::CONTENT_DISPOSITION, format!("attachment; filename=\"{name}\""))
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn get_backups(State(state): State<Arc<AppState>>) -> Response {
    let items = state.backups.saved();
    json_ok(&serde_json::json!({ "backups": items }))
}

async fn get_backup_file(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let Some(p) = state.backups.path(&name) else {
        return json_err(StatusCode::NOT_FOUND, "That backup isn't there any more.");
    };
    tokio::task::spawn_blocking(move || serve_file_cached(&p, None, "no-cache", Some(&name)))
        .await
        .unwrap()
}

async fn post_restore_saved(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let Some(p) = state.backups.path(&name) else {
        return json_err(StatusCode::NOT_FOUND, "That backup isn't there any more.");
    };
    let backups = Arc::clone(&state.backups);
    match tokio::task::spawn_blocking(move || backups.restore(&p)).await.unwrap() {
        Ok(copies) => json_ok(&serde_json::json!({ "copies": copies })),
        Err(e) => json_err(StatusCode::BAD_REQUEST, e),
    }
}

async fn post_restore_upload(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let backups = Arc::clone(&state.backups);
    let res = tokio::task::spawn_blocking(move || -> Result<i64, String> {
        let tmp = tempfile::Builder::new()
            .prefix("iris-upload-")
            .suffix(".zip")
            .tempfile()
            .map_err(|e| e.to_string())?;
        std::fs::write(tmp.path(), &body).map_err(|e| e.to_string())?;
        backups.restore(tmp.path())
    })
    .await
    .unwrap();
    match res {
        Ok(copies) => json_ok(&serde_json::json!({ "copies": copies })),
        Err(e) => json_err(StatusCode::BAD_REQUEST, e),
    }
}

// --- Static, Images, Photos, Client Models ---

#[derive(Deserialize)]
struct SizeQuery {
    size: Option<String>,
}

async fn get_img(
    State(state): State<Arc<AppState>>,
    AxumPath(filename): AxumPath<String>,
    Query(q): Query<SizeQuery>,
    headers: HeaderMap,
) -> Response {
    let images = Arc::clone(&state.images);
    let sz = q.size.unwrap_or_else(|| "full".to_string());
    let inm = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    tokio::task::spawn_blocking(move || match images.path(&filename, &sz, false) {
        Ok(Some(p)) => serve_file_cached(&p, inm.as_deref(), "public, max-age=31536000, immutable", None),
        Ok(None) => json_err(StatusCode::NOT_FOUND, "No such picture."),
        Err(_) => json_err(StatusCode::SERVICE_UNAVAILABLE, "Can't fetch this picture without a connection."),
    })
    .await
    .unwrap()
}

async fn get_photo(
    State(state): State<Arc<AppState>>,
    AxumPath(filename): AxumPath<String>,
    Query(q): Query<SizeQuery>,
    headers: HeaderMap,
) -> Response {
    let data_dir = state.data_dir.clone();
    let inm = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    tokio::task::spawn_blocking(move || match sized_photo(&data_dir, &filename, q.size.as_deref()) {
        Some(p) => serve_file_cached(&p, inm.as_deref(), "public, max-age=31536000, immutable", None),
        None => json_err(StatusCode::NOT_FOUND, "No such photo."),
    })
    .await
    .unwrap()
}

// Compressed once and kept.
async fn serve_client_model(state: Arc<AppState>, name: String, headers: HeaderMap) -> Response {
    if !CLIENT_MODELS.contains(&name.as_str()) {
        return json_err(StatusCode::NOT_FOUND, "No such model.");
    }
    let p = state.models_dir.join(&name);
    if !p.is_file() {
        return json_err(StatusCode::NOT_FOUND, "Model not installed.");
    }
    tokio::task::spawn_blocking(move || {
        let bodies = get_or_build(&state, CacheKey::Model(name), 0, || {
            std::fs::read(&p).unwrap_or_default()
        });
        send_bodies(&headers, &bodies, mime_for(&p), "public, max-age=31536000, immutable", None)
    })
    .await
    .unwrap()
}

async fn get_model_versioned(
    State(state): State<Arc<AppState>>,
    AxumPath((_ver, name)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    serve_client_model(state, name, headers).await
}

async fn get_model(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    serve_client_model(state, name, headers).await
}

async fn get_versioned_asset(
    State(state): State<Arc<AppState>>,
    AxumPath((_ver, rest)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let Some(p) = safe_web_path(&state.web_dir, &rest) else {
        return json_err(StatusCode::NOT_FOUND, "Not found.");
    };
    let cc = "public, max-age=31536000, immutable";
    let etag = format!("\"{}\"", state.version);
    if etag_matches(headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()), &etag) {
        return not_modified(&etag, cc);
    }
    tokio::task::spawn_blocking(move || {
        if is_compressible(&p) {
            let bodies = get_or_build(&state, CacheKey::Asset(rest), 0, || {
                std::fs::read(&p).unwrap_or_default()
            });
            if p.extension().is_some_and(|e| e == "wasm") {
                bodies.use_prebuilt_brotli(&p);
            }
            send_bodies(&headers, &bodies, mime_for(&p), cc, Some(&etag))
        } else {
            serve_file_cached(
                &p,
                headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()),
                cc,
                None,
            )
        }
    })
    .await
    .unwrap()
}

async fn get_static_fallback(
    State(state): State<Arc<AppState>>,
    AxumPath(rest): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let cc = if rest.starts_with("fonts/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    let Some(p) = safe_web_path(&state.web_dir, &rest) else {
        return json_err(StatusCode::NOT_FOUND, "Not found.");
    };
    tokio::task::spawn_blocking(move || {
        let inm = headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok());
        if is_compressible(&p) {
            let Ok(meta) = std::fs::metadata(&p) else {
                return json_err(StatusCode::NOT_FOUND, "Not found.");
            };
            let etag = file_etag(&meta);
            if etag_matches(inm, &etag) {
                return not_modified(&etag, cc);
            }
            let Ok(bytes) = std::fs::read(&p) else {
                return json_err(StatusCode::NOT_FOUND, "Not found.");
            };
            let bodies = Bodies::new(bytes);
            send_bodies(&headers, &bodies, mime_for(&p), cc, Some(&etag))
        } else {
            serve_file_cached(&p, inm, cc, None)
        }
    })
    .await
    .unwrap()
}

fn run_recrop_cli(data_dir: &Path, vision: &VisionEngine, all: bool, apply: bool) {
    let photos_dir = data_dir.join(photos::PHOTOS_DIR);
    let orig_dir = photos_dir.join(photos::ORIGINALS_DIR);
    let backup_dir = photos_dir.join("recrop-backup");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&photos_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("webp"))
        .collect();
    entries.sort();

    let mut fixed = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let orig = orig_dir.join(name);
        let src = if orig.is_file() { &orig } else { &path };
        if !all {
            if let Ok(im) = image::open(&path) {
                let (w, h) = (im.width() as f64, im.height() as f64);
                if w > 0.0 && ((h / w) - vision::CARD_RATIO).abs() <= 0.10 {
                    skipped += 1;
                    continue;
                }
            }
        }
        let Ok(raw) = std::fs::read(src) else {
            failed += 1;
            continue;
        };
        let Ok(decoded) = photos::decode_photo(&raw) else {
            failed += 1;
            continue;
        };
        let Some(cropped) = vision.crop_card_display(&decoded) else {
            println!("still no card: {name}");
            failed += 1;
            continue;
        };
        fixed += 1;
        let (cw, ch) = (cropped.width(), cropped.height());
        let verb = if apply { "recrop" } else { "would recrop" };
        println!("{verb}: {name} -> {cw}x{ch}");
        if apply {
            let _ = std::fs::create_dir_all(&backup_dir);
            let backup_path = backup_dir.join(name);
            if !backup_path.exists() {
                let _ = std::fs::copy(&path, &backup_path);
            }
            let resized = if cw > photos::MAX_WIDTH {
                let nh = ((ch as f64) * (photos::MAX_WIDTH as f64) / (cw as f64)).round().max(1.0) as u32;
                cropped.resize_exact(photos::MAX_WIDTH, nh, image::imageops::FilterType::Lanczos3)
            } else {
                cropped
            };
            let bytes = photos::encode_webp(&resized, photos::WEBP_QUALITY);
            let tmp = path.with_extension("webp.recrop");
            if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                for sz in ["thumb", "mid", "large"] {
                    let _ = std::fs::remove_file(photos_dir.join(sz).join(name));
                }
            }
        }
    }
    println!(
        "{fixed} {}, {skipped} skipped, {failed} left as they are",
        if apply { "re-cropped" } else { "to re-crop" }
    );
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(code) = cli::try_run(&args) {
        if code != 0 {
            std::process::exit(code);
        }
        return;
    }
    let data_dir = PathBuf::from(std::env::var("IRIS_DATA").unwrap_or_else(|_| "data".into()));
    let web_dir = PathBuf::from(std::env::var("IRIS_WEB").unwrap_or_else(|_| "web".into()));
    let models_dir = PathBuf::from(std::env::var("IRIS_MODELS").unwrap_or_else(|_| {
        if Path::new("models").is_dir() {
            "models".into()
        } else {
            "app/models".into()
        }
    }));
    let host = std::env::var("HOST").unwrap_or_else(|_| "0.0.0.0".into());
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);

    let store = Arc::new(Store::open(&data_dir.join(DB_FILENAME)).expect("failed to open iris.db"));
    let wiki = Arc::new(Yugipedia::new());
    let catalog = Arc::new(Catalog::new(Arc::clone(&store), Arc::clone(&wiki)));
    let images = Arc::new(ImageCache::new(data_dir.clone(), Arc::clone(&store), Arc::clone(&wiki)));
    let backups = Arc::new(Backups::new(data_dir.clone(), Arc::clone(&store)));
    let seller = Arc::new(Seller::new(Arc::clone(&store), data_dir.clone()));
    let vision = Arc::new(VisionEngine::new(
        models_dir.clone(),
        data_dir.clone(),
        Arc::clone(&store),
    ));

    if args.iter().any(|a| a == "--recrop") {
        let all = args.iter().any(|a| a == "--all");
        let apply = args.iter().any(|a| a == "--apply");
        run_recrop_cli(&data_dir, &vision, all, apply);
        return;
    }

    let out_arg = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| PathBuf::from(&w[1]));

    if args.iter().any(|a| a == "--learn-rarity") {
        match learn::retrain_rarity(&data_dir, &models_dir, &store, &vision, out_arg.as_deref()) {
            Ok(rep) => println!(
                "rarity.json written to {}: {} photos, {} classes, held-out {}/{}",
                rep.output, rep.photos, rep.classes, rep.held_out_right, rep.held_out_total
            ),
            Err(e) => {
                eprintln!("learn-rarity failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.iter().any(|a| a == "--build-artindex") {
        let extend = args.iter().any(|a| a == "--extend");
        let out_path = out_arg.unwrap_or_else(|| data_dir.join("models").join("artindex.npz"));
        match learn::build_artindex(&data_dir, &models_dir, &store, &vision, extend, &out_path) {
            Ok(rep) => println!(
                "artindex.npz written to {}: {} cards, {} prototypes (+{} added)",
                rep.output, rep.cards, rep.prototypes, rep.added
            ),
            Err(e) => {
                eprintln!("build-artindex failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if std::env::var("IRIS_WORKER").as_deref() != Ok("0") {
        worker::start_background(
            data_dir.clone(),
            models_dir.clone(),
            Arc::clone(&catalog),
            Arc::clone(&images),
            Arc::clone(&backups),
            Arc::clone(&seller),
            Arc::clone(&vision),
        );
    }

    let version = page_version(&web_dir);
    let models_ver = models_version(&models_dir);
    let (html_head, html_rest) = versioned_page(&web_dir, &version, &models_ver);
    let started = format!("{:08x}", std::process::id() ^ (Utc::now().timestamp() as u32));

    let state = Arc::new(AppState {
        data_dir,
        web_dir,
        models_dir,
        store,
        catalog,
        images,
        backups,
        seller,
        vision,
        mismatch_check: Arc::new(Mutex::new(MismatchCheckStatus::default())),
        learn: Arc::new(Mutex::new(LearnStatus::default())),
        scans: Mutex::new(VecDeque::new()),
        version,
        started,
        html_head,
        html_rest,
        cache: Mutex::new(HashMap::new()),
    });

    if let Some(job) = load_mismatch_job(&state.data_dir) {
        spawn_mismatch_check(
            state.data_dir.clone(),
            Arc::clone(&state.vision),
            Arc::clone(&state.store),
            Arc::clone(&state.mismatch_check),
            job,
        );
    }

    let app = Router::new()
        .route("/", get(get_index))
        .route("/api/version", get(get_version))
        .route("/api/set-codes", get(get_set_codes))
        .route("/api/binder", get(get_binder))
        .route("/api/cards", get(get_cards))
        .route("/api/lists/{list_id}", get(get_list))
        .route("/api/lookup", get(get_lookup))
        .route("/api/suggest", get(get_suggest))
        .route("/api/rarities", get(get_rarities))
        .route("/api/copies", post(post_copy))
        .route("/api/copies/remove", post(post_remove_copy))
        .route("/api/custom-cards", post(post_custom_card))
        .route("/api/copies/{copy_id}", patch(patch_copy))
        .route("/api/copies/{copy_id}/read-checked", post(post_read_checked))
        .route("/api/learn", get(get_learn_status).post(post_learn))
        .route(
            "/api/check-mismatches",
            get(get_check_mismatches_status).post(post_check_mismatches),
        )
        .route("/api/read-number", post(post_read_number))
        .route("/api/read-name", post(post_read_name))
        .route("/api/score-rarity-multi", post(post_score_rarity_multi))
        .route("/api/copies/photos", get(get_copy_photos))
        .route("/api/copies/{copy_id}/photos/{side}", post(post_copy_photo).delete(delete_copy_photo))
        .route("/api/ebay", get(get_ebay_status))
        .route("/api/ebay/connect", get(get_ebay_connect))
        .route("/api/ebay/callback", get(get_ebay_callback))
        .route("/api/ebay/disconnect", post(post_ebay_disconnect))
        .route("/api/ebay/settings", put(put_ebay_settings))
        .route("/api/ebay/options", get(get_ebay_options))
        .route("/api/ebay/locations", post(post_ebay_location))
        .route("/api/ebay/duplicates", get(get_ebay_duplicates))
        .route("/api/ebay/run", post(post_ebay_run))
        .route("/api/copies/{copy_id}/ebay", get(get_ebay_copy).post(post_ebay_copy).delete(delete_ebay_copy))
        .route("/api/backup", get(get_backup))
        .route("/api/backups", get(get_backups))
        .route("/api/backups/{name}", get(get_backup_file))
        .route("/api/backups/{name}/restore", post(post_restore_saved))
        .route("/api/restore", post(post_restore_upload))
        .route("/img/{filename}", get(get_img))
        .route("/photos/{filename}", get(get_photo))
        .route("/models/{ver}/{name}", get(get_model_versioned))
        .route("/models/{name}", get(get_model))
        .route("/v/{ver}/{*rest}", get(get_versioned_asset))
        .route("/{*rest}", get(get_static_fallback))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state);

    let ip: std::net::IpAddr = host.parse().unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let addr = SocketAddr::from((ip, port));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .unwrap_or_else(|error| panic!("Iris could not listen on {addr}: {error}"));
    axum::serve(listener, app).await.unwrap();
}
