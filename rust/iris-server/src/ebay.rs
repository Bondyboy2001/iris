use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use rand::Rng;
use regex::Regex;
use reqwest::blocking::{multipart, Client};
use serde::{Deserialize, Serialize};

use crate::numbers::{is_ocg_language, language_name};
use crate::photos::photo_path;
use crate::rarities::{is_plain, rarity_name};
use crate::store::Store;
use crate::store_ops::EbayListingRow;

const SCOPES: &[&str] = &[
    "https://api.ebay.com/oauth/api_scope",
    "https://api.ebay.com/oauth/api_scope/sell.inventory",
    "https://api.ebay.com/oauth/api_scope/sell.account.readonly",
];
const CATEGORY: &str = "183454";
const CARD_CONDITION: &str = "40001";

const MARKETPLACES: &[(&str, &str, &str, &str)] = &[
    ("EBAY_GB", "www.ebay.co.uk", "GBP", "en-GB"),
    ("EBAY_US", "www.ebay.com", "USD", "en-US"),
    ("EBAY_AU", "www.ebay.com.au", "AUD", "en-AU"),
    ("EBAY_CA", "www.ebay.ca", "CAD", "en-CA"),
    ("EBAY_IE", "www.ebay.ie", "EUR", "en-IE"),
];

fn marketplace_info(mp: &str) -> (&'static str, &'static str, &'static str) {
    MARKETPLACES
        .iter()
        .find(|&&(id, _, _, _)| id == mp)
        .or_else(|| MARKETPLACES.first())
        .map(|&(_, site, cur, lang)| (site, cur, lang))
        .unwrap()
}

fn is_active_status(status: &str) -> bool {
    matches!(status, "listing" | "listed" | "sold")
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

// --- ebaymatch ---

fn squash(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn words(text: &str) -> String {
    let cleaned: String = text
        .to_lowercase()
        .chars()
        .filter(|c| *c != '\'' && *c != '’')
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect();
    format!(" {} ", cleaned.split_whitespace().collect::<Vec<_>>().join(" "))
}

pub fn is_one_copy(title: &str, number: &str) -> bool {
    static NOT_ONE: OnceLock<Regex> = OnceLock::new();
    static GRADED: OnceLock<Regex> = OnceLock::new();
    let not_one = NOT_ONE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(lot|bundle|playset|proxy|orica|custom|fan ?made|replica|x[2-9]|[2-9]x|choose|pick)\b",
        )
        .unwrap()
    });
    let graded = GRADED.get_or_init(|| {
        Regex::new(
            r"(?i)\b(psa|cgc|bgs|beckett|cga|pca|pgs|sgc|ars|tag|ags)\s?\d|\b(psa|cgc|bgs|beckett|cga|pca|pgs|sgc|graded|grading|gem ?mint|slab(bed)?)\b|\bmint\s?(9\.5|10)\b",
        )
        .unwrap()
    });
    squash(title).contains(&squash(number)) && !not_one.is_match(title) && !graded.is_match(title)
}

pub fn is_rarity(title: &str, rarity: &str, rarities: &[String]) -> bool {
    let w = words(title);
    let names: HashMap<&str, String> = rarities
        .iter()
        .map(|r| (r.as_str(), words(&rarity_name(r))))
        .collect();
    let says = |r: &str| -> bool {
        let nm = names.get(r).map(|s| s.as_str()).unwrap_or("");
        (!nm.is_empty() && w.contains(nm)) || w.contains(&format!(" {} ", r.to_ascii_lowercase()))
    };
    if !says(rarity) {
        return false;
    }
    let my_name = names.get(rarity).map(|s| s.as_str()).unwrap_or("");
    !rarities.iter().any(|r| {
        r != rarity && names.get(r.as_str()).map_or(false, |n| n.contains(my_name)) && says(r)
    })
}

fn is_first_edition_title(title: &str) -> bool {
    static FIRST_ED: OnceLock<Regex> = OnceLock::new();
    FIRST_ED
        .get_or_init(|| Regex::new(r"(?i)\b(1st|first ed)").unwrap())
        .is_match(title)
}

#[derive(Debug, Clone)]
pub struct EbayConfig {
    pub app_id: String,
    pub cert_id: String,
    pub ru_name: String,
    pub sandbox: bool,
    pub marketplace: String,
}

impl EbayConfig {
    pub fn from_env() -> Self {
        let mp = std::env::var("EBAY_MARKETPLACE").unwrap_or_else(|_| "EBAY_GB".into());
        let marketplace = if MARKETPLACES.iter().any(|&(id, _, _, _)| id == mp) {
            mp
        } else {
            "EBAY_GB".to_string()
        };
        Self {
            app_id: std::env::var("EBAY_APP_ID").unwrap_or_default(),
            cert_id: std::env::var("EBAY_CERT_ID").unwrap_or_default(),
            ru_name: std::env::var("EBAY_RU_NAME").unwrap_or_default(),
            sandbox: std::env::var("EBAY_ENV")
                .map(|s| s.eq_ignore_ascii_case("sandbox"))
                .unwrap_or(false),
            marketplace,
        }
    }

    pub fn missing(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.app_id.is_empty() {
            out.push("EBAY_APP_ID".to_string());
        }
        if self.cert_id.is_empty() {
            out.push("EBAY_CERT_ID".to_string());
        }
        if self.ru_name.is_empty() {
            out.push("EBAY_RU_NAME".to_string());
        }
        out
    }

    pub fn api(&self) -> &'static str {
        if self.sandbox { "https://api.sandbox.ebay.com" } else { "https://api.ebay.com" }
    }
    pub fn media(&self) -> &'static str {
        if self.sandbox { "https://apim.sandbox.ebay.com" } else { "https://apim.ebay.com" }
    }
    pub fn auth(&self) -> &'static str {
        if self.sandbox { "https://auth.sandbox.ebay.com" } else { "https://auth.ebay.com" }
    }
    pub fn site(&self) -> &'static str {
        if self.sandbox { "www.sandbox.ebay.com" } else { marketplace_info(&self.marketplace).0 }
    }
    pub fn currency(&self) -> &'static str {
        marketplace_info(&self.marketplace).1
    }
    pub fn language(&self) -> &'static str {
        marketplace_info(&self.marketplace).2
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EbaySettings {
    pub auto: bool,
    pub fulfillment_policy_id: String,
    pub payment_policy_id: String,
    pub return_policy_id: String,
    pub location_key: String,
    pub price_plain: f64,
    pub price_shiny: f64,
    pub min_price: f64,
    pub market_price: bool,
    pub max_per_run: i64,
}

impl Default for EbaySettings {
    fn default() -> Self {
        Self {
            auto: false,
            fulfillment_policy_id: String::new(),
            payment_policy_id: String::new(),
            return_policy_id: String::new(),
            location_key: String::new(),
            price_plain: 0.99,
            price_shiny: 2.99,
            min_price: 0.99,
            market_price: true,
            max_per_run: 10,
        }
    }
}

fn error_text(status: u16, body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(arr) = v.get("errors").and_then(|e| e.as_array()) {
            let msgs: Vec<String> = arr
                .iter()
                .filter_map(|e| {
                    e.get("longMessage")
                        .or_else(|| e.get("message"))
                        .and_then(|s| s.as_str())
                        .map(String::from)
                })
                .collect();
            if !msgs.is_empty() {
                return msgs.join("; ");
            }
        }
        if let Some(desc) = v.get("error_description").and_then(|s| s.as_str()) {
            return desc.to_string();
        }
    }
    format!("eBay answered {status}.")
}

pub struct Seller {
    pub store: Arc<Store>,
    pub data: PathBuf,
    pub config: EbayConfig,
    client: Client,
    token_path: PathBuf,
    access: Mutex<Option<(String, f64)>>,
    app_token: Mutex<Option<(String, f64)>>,
    states: Mutex<HashMap<String, f64>>,
    running: Mutex<bool>,
    last_run: Mutex<Option<serde_json::Value>>,
    prices: Mutex<HashMap<(String, String, String), (Option<f64>, f64)>>,
}

impl Seller {
    pub fn new(store: Arc<Store>, data: PathBuf) -> Self {
        let token_path = data.join("ebay").join("token.json");
        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .expect("reqwest client");
        Self {
            store,
            data,
            config: EbayConfig::from_env(),
            client,
            token_path,
            access: Mutex::new(None),
            app_token: Mutex::new(None),
            states: Mutex::new(HashMap::new()),
            running: Mutex::new(false),
            last_run: Mutex::new(None),
            prices: Mutex::new(HashMap::new()),
        }
    }

    pub fn connected(&self) -> bool {
        self.token_path.is_file()
    }

    fn apply_settings_patch(s: &mut EbaySettings, v: &serde_json::Value) {
        if let Some(b) = v.get("auto").and_then(|x| x.as_bool()) { s.auto = b; }
        if let Some(x) = v.get("fulfillment_policy_id").and_then(|x| x.as_str()) { s.fulfillment_policy_id = x.into(); }
        if let Some(x) = v.get("payment_policy_id").and_then(|x| x.as_str()) { s.payment_policy_id = x.into(); }
        if let Some(x) = v.get("return_policy_id").and_then(|x| x.as_str()) { s.return_policy_id = x.into(); }
        if let Some(x) = v.get("location_key").and_then(|x| x.as_str()) { s.location_key = x.into(); }
        if let Some(x) = v.get("price_plain").and_then(|x| x.as_f64()) { s.price_plain = x; }
        if let Some(x) = v.get("price_shiny").and_then(|x| x.as_f64()) { s.price_shiny = x; }
        if let Some(x) = v.get("min_price").and_then(|x| x.as_f64()) { s.min_price = x; }
        if let Some(x) = v.get("market_price").and_then(|x| x.as_bool()) { s.market_price = x; }
        if let Some(x) = v.get("max_per_run").and_then(|x| x.as_i64()) { s.max_per_run = x; }
    }

    pub fn settings(&self) -> EbaySettings {
        let mut s = EbaySettings::default();
        if let Some(raw) = self.store.get_meta("ebay_settings") {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                Self::apply_settings_patch(&mut s, &v);
            }
        }
        s
    }

    pub fn save_settings(&self, patch: &serde_json::Value) -> EbaySettings {
        let mut s = self.settings();
        Self::apply_settings_patch(&mut s, patch);
        self.store
            .set_meta("ebay_settings", &serde_json::to_string(&s).unwrap());
        s
    }

    pub fn setup_missing(&self) -> Vec<String> {
        let missing = self.config.missing();
        if !missing.is_empty() {
            return vec![format!("Set {} on the server", missing.join(", "))];
        }
        if !self.connected() {
            return vec!["Connect your eBay account".to_string()];
        }
        let s = self.settings();
        let mut out = Vec::new();
        if s.fulfillment_policy_id.is_empty() { out.push("Pick a postage policy".to_string()); }
        if s.payment_policy_id.is_empty() { out.push("Pick a payment policy".to_string()); }
        if s.return_policy_id.is_empty() { out.push("Pick a returns policy".to_string()); }
        if s.location_key.is_empty() { out.push("Pick where cards ship from".to_string()); }
        out
    }

    pub fn status(&self) -> serde_json::Value {
        let error = self.store.get_meta("ebay_connect_error");
        if error.is_some() {
            self.store.delete_meta("ebay_connect_error");
        }
        let missing_env = self.config.missing();
        serde_json::json!({
            "connect_error": error,
            "configured": missing_env.is_empty(),
            "missing_env": missing_env,
            "connected": self.connected(),
            "sandbox": self.config.sandbox,
            "marketplace": self.config.marketplace,
            "currency": self.config.currency(),
            "settings": self.settings(),
            "todo": self.setup_missing(),
            "running": *self.running.lock(),
            "last_run": self.last_run.lock().clone(),
        })
    }

    pub fn consent_url(&self) -> String {
        let mut buf = [0u8; 24];
        rand::rng().fill_bytes(&mut buf);
        let state = hex::encode(buf);
        let now = now_secs();
        {
            let mut st = self.states.lock();
            st.retain(|_, t| now - *t < 900.0);
            st.insert(state.clone(), now);
        }
        let scope = SCOPES.join(" ");
        let req = self
            .client
            .get(format!("{}/oauth2/authorize", self.config.auth()))
            .query(&[
                ("client_id", self.config.app_id.as_str()),
                ("redirect_uri", self.config.ru_name.as_str()),
                ("response_type", "code"),
                ("scope", scope.as_str()),
                ("state", state.as_str()),
            ])
            .build()
            .unwrap();
        req.url().to_string()
    }

    fn token_call(&self, form: &[(&str, &str)]) -> Result<serde_json::Value, String> {
        let resp = self
            .client
            .post(format!("{}/identity/v1/oauth2/token", self.config.api()))
            .basic_auth(&self.config.app_id, Some(&self.config.cert_id))
            .form(form)
            .send()
            .map_err(|_| "Couldn't reach eBay to sign in.".to_string())?;
        let status = resp.status().as_u16();
        let text = resp.text().unwrap_or_default();
        if status != 200 {
            return Err(format!("eBay sign-in failed: {}", error_text(status, &text)));
        }
        serde_json::from_str(&text).map_err(|e| e.to_string())
    }

    pub fn finish_consent(&self, code: &str, state: &str) -> Result<(), String> {
        if self.states.lock().remove(state).is_none() {
            return Err("That eBay sign-in link has expired. Start again from Settings.".into());
        }
        let body = self.token_call(&[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("redirect_uri", self.config.ru_name.as_str()),
        ])?;
        let Some(rt) = body.get("refresh_token").and_then(|v| v.as_str()) else {
            return Err("eBay didn't give Iris a refresh token.".into());
        };
        if let Some(parent) = self.token_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let saved = serde_json::json!({
            "refresh_token": rt,
            "refresh_token_expires_in": body.get("refresh_token_expires_in"),
            "saved_at": now_secs() as i64,
        });
        std::fs::write(&self.token_path, saved.to_string()).map_err(|e| e.to_string())?;
        if let Some(at) = body.get("access_token").and_then(|v| v.as_str()) {
            let exp = body.get("expires_in").and_then(|v| v.as_f64()).unwrap_or(7200.0);
            *self.access.lock() = Some((at.to_string(), now_secs() + exp - 300.0));
        }
        Ok(())
    }

    pub fn disconnect(&self) {
        *self.access.lock() = None;
        let _ = std::fs::remove_file(&self.token_path);
    }

    fn cached_token(
        &self,
        slot: &Mutex<Option<(String, f64)>>,
        fetch: impl FnOnce() -> Result<serde_json::Value, String>,
    ) -> Result<String, String> {
        {
            let guard = slot.lock();
            if let Some((ref tok, exp)) = *guard {
                if now_secs() < exp {
                    return Ok(tok.clone());
                }
            }
        }
        let body = fetch()?;
        let at = body
            .get("access_token")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing access_token".to_string())?
            .to_string();
        let exp = body.get("expires_in").and_then(|v| v.as_f64()).unwrap_or(7200.0);
        *slot.lock() = Some((at.clone(), now_secs() + exp - 300.0));
        Ok(at)
    }

    fn user_token(&self) -> Result<String, String> {
        self.cached_token(&self.access, || {
            let raw = std::fs::read_to_string(&self.token_path)
                .map_err(|_| "Iris isn't signed in to eBay. Connect it in Settings.".to_string())?;
            let parsed: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|_| "Iris isn't signed in to eBay. Connect it in Settings.".to_string())?;
            let refresh = parsed
                .get("refresh_token")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Iris isn't signed in to eBay. Connect it in Settings.".to_string())?;
            let scope = SCOPES.join(" ");
            self.token_call(&[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh),
                ("scope", scope.as_str()),
            ])
        })
    }

    fn app_token(&self) -> Result<String, String> {
        self.cached_token(&self.app_token, || {
            self.token_call(&[
                ("grant_type", "client_credentials"),
                ("scope", SCOPES[0]),
            ])
        })
    }

    fn api_call(
        &self,
        method: reqwest::Method,
        url: &str,
        json_body: Option<&serde_json::Value>,
        ok_codes: &[u16],
    ) -> Result<(u16, String), String> {
        let tok = self.user_token()?;
        let mut req = self
            .client
            .request(method, url)
            .bearer_auth(tok)
            .header("Accept", "application/json")
            .header("Content-Language", self.config.language());
        if let Some(b) = json_body {
            req = req.json(b);
        }
        let resp = req.send().map_err(|_| "Couldn't reach eBay.".to_string())?;
        let status = resp.status().as_u16();
        let text = resp.text().unwrap_or_default();
        if !ok_codes.contains(&status) {
            return Err(error_text(status, &text));
        }
        Ok((status, text))
    }

    pub fn options(&self) -> Result<serde_json::Value, String> {
        let mut out = serde_json::Map::new();
        for (kind, key, out_key) in [
            ("fulfillment", "fulfillmentPolicies", "fulfillment"),
            ("payment", "paymentPolicies", "payment"),
            ("return", "returnPolicies", "returns"),
        ] {
            let url = format!(
                "{}/sell/account/v1/{kind}_policy?marketplace_id={}",
                self.config.api(),
                self.config.marketplace
            );
            let (_, text) = self.api_call(reqwest::Method::GET, &url, None, &[200])?;
            let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
            let id_key = format!("{kind}PolicyId");
            let items: Vec<serde_json::Value> = v
                .get(key)
                .and_then(|a| a.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|p| {
                            Some(serde_json::json!({
                                "id": p.get(&id_key)?.as_str()?,
                                "name": p.get("name").and_then(|s| s.as_str()).unwrap_or(""),
                            }))
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.insert(out_key.into(), serde_json::Value::Array(items));
        }
        let loc_url = format!("{}/sell/inventory/v1/location?limit=100", self.config.api());
        let (_, loc_text) = self.api_call(reqwest::Method::GET, &loc_url, None, &[200])?;
        let lv: serde_json::Value = serde_json::from_str(&loc_text).unwrap_or_default();
        let locs: Vec<serde_json::Value> = lv
            .get("locations")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|loc| {
                        let key = loc.get("merchantLocationKey")?.as_str()?;
                        let name = loc
                            .get("name")
                            .and_then(|s| s.as_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or(key);
                        Some(serde_json::json!({ "key": key, "name": name }))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.insert("locations".into(), serde_json::Value::Array(locs));
        Ok(serde_json::Value::Object(out))
    }

    pub fn create_location(&self, key: &str, postcode: &str, country: &str, city: &str) -> Result<(), String> {
        let mut addr = serde_json::json!({ "postalCode": postcode, "country": country });
        if !city.is_empty() {
            addr["city"] = serde_json::Value::String(city.to_string());
        }
        let body = serde_json::json!({
            "location": { "address": addr },
            "locationTypes": ["WAREHOUSE"],
            "name": "Iris",
            "merchantLocationStatus": "ENABLED",
        });
        let url = format!("{}/sell/inventory/v1/location/{key}", self.config.api());
        self.api_call(reqwest::Method::POST, &url, Some(&body), &[200, 201, 204])?;
        Ok(())
    }

    pub fn listing_view(&self, listing: Option<&EbayListingRow>) -> serde_json::Value {
        let Some(l) = listing else {
            return serde_json::Value::Null;
        };
        let url = l
            .listing_id
            .as_ref()
            .map(|id| format!("https://{}/itm/{id}", self.config.site()));
        serde_json::json!({
            "status": l.status,
            "price": l.price,
            "currency": l.currency,
            "listing_id": l.listing_id,
            "url": url,
            "error": l.error,
            "auto": l.auto,
        })
    }

    pub fn why_not(&self, copy: &serde_json::Value) -> Option<String> {
        let fp = copy.get("front_photo").and_then(|v| v.as_str()).unwrap_or("");
        if fp.is_empty() || photo_path(&self.data, fp).is_none() {
            return Some("Needs a front photo".into());
        }
        None
    }

    pub fn suggested_price(&self, copy: &serde_json::Value, fetch: bool) -> (f64, &'static str) {
        let s = self.settings();
        let rar = copy.get("rarity").and_then(|v| v.as_str()).unwrap_or("");
        let rars: Vec<String> = copy
            .get("card_rarities")
            .and_then(|v| v.as_str())
            .and_then(|raw| serde_json::from_str(raw).ok())
            .unwrap_or_default();
        let default = if is_plain(&[rar.to_string()]) {
            s.price_plain
        } else {
            s.price_shiny
        };
        let market = if s.market_price {
            self.market_price(copy, &rars, fetch)
        } else {
            None
        };
        if let Some(m) = market {
            let rounded = (m * 100.0).round() / 100.0;
            (s.min_price.max(rounded), "market")
        } else {
            (s.min_price.max(default), "default")
        }
    }

    fn market_price(&self, copy: &serde_json::Value, rars: &[String], fetch: bool) -> Option<f64> {
        let num = copy.get("number").and_then(|v| v.as_str()).unwrap_or("");
        let rar = copy.get("rarity").and_then(|v| v.as_str()).unwrap_or("");
        let ed = copy.get("edition").and_then(|v| v.as_str()).unwrap_or("unlimited");
        let key = (num.to_string(), rar.to_string(), ed.to_string());
        if let Some((price, ts)) = self.prices.lock().get(&key).copied() {
            if now_secs() - ts < 86400.0 {
                return price;
            }
        }
        if !self.config.missing().is_empty() || !fetch {
            return None;
        }
        let tok = self.app_token().ok()?;
        let q = if rars.len() > 1 {
            format!("{num} {}", rarity_name(rar))
        } else {
            num.to_string()
        };
        let resp = self
            .client
            .get(format!("{}/buy/browse/v1/item_summary/search", self.config.api()))
            .bearer_auth(tok)
            .header("X-EBAY-C-MARKETPLACE-ID", &self.config.marketplace)
            .query(&[
                ("q", q.as_str()),
                ("limit", "50"),
                ("sort", "price"),
                (
                    "filter",
                    &format!("buyingOptions:{{FIXED_PRICE}},priceCurrency:{}", self.config.currency()),
                ),
            ])
            .send()
            .ok()?;
        if resp.status().as_u16() != 200 {
            return None;
        }
        let body: serde_json::Value = resp.json().ok()?;
        let mut prices = Vec::new();
        if let Some(items) = body.get("itemSummaries").and_then(|v| v.as_array()) {
            for item in items {
                let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("");
                if !is_one_copy(title, num) {
                    continue;
                }
                if rars.len() > 1 && !is_rarity(title, rar, rars) {
                    continue;
                }
                if (ed == "first") != is_first_edition_title(title) {
                    continue;
                }
                let Some(val) = item
                    .get("price")
                    .and_then(|p| p.get("value"))
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse::<f64>().ok())
                else {
                    continue;
                };
                let ship = item
                    .get("shippingOptions")
                    .and_then(|a| a.as_array())
                    .and_then(|a| a.first())
                    .and_then(|o| o.get("shippingCost"))
                    .and_then(|c| c.get("value"))
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                prices.push(val + ship);
            }
        }
        prices.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = if prices.len() >= 3 {
            let mid = prices.len() / 2;
            Some(if prices.len() % 2 == 1 {
                prices[mid]
            } else {
                (prices[mid - 1] + prices[mid]) / 2.0
            })
        } else {
            None
        };
        self.prices.lock().insert(key, (med, now_secs()));
        med
    }

    pub fn duplicates_preview(&self) -> Vec<serde_json::Value> {
        let listings: HashMap<i64, EbayListingRow> = self
            .store
            .ebay_listings(None)
            .into_iter()
            .map(|l| (l.copy_id, l))
            .collect();
        let copies = self.store.sale_candidates();
        let mut groups: HashMap<(i64, String, String, String), Vec<&serde_json::Value>> = HashMap::new();
        for c in &copies {
            let id = c["id"].as_i64().unwrap_or(0);
            if let Some(l) = listings.get(&id) {
                if is_active_status(&l.status) {
                    continue;
                }
            }
            let key = (
                c["list_id"].as_i64().unwrap_or(0),
                c["number"].as_str().unwrap_or("").to_string(),
                c["rarity"].as_str().unwrap_or("").to_string(),
                c["edition"].as_str().unwrap_or("").to_string(),
            );
            groups.entry(key).or_default().push(c);
        }
        let mut spare: HashSet<i64> = HashSet::new();
        for mut grp in groups.into_values() {
            grp.sort_by_key(|c| c["id"].as_i64().unwrap_or(0));
            for c in grp.into_iter().skip(1) {
                spare.insert(c["id"].as_i64().unwrap_or(0));
            }
        }
        let mut rows = Vec::new();
        for c in &copies {
            let id = c["id"].as_i64().unwrap_or(0);
            let listing = listings.get(&id);
            if !spare.contains(&id) && listing.is_none() {
                continue;
            }
            let active = listing.map_or(false, |l| is_active_status(&l.status));
            let reason = if active { None } else { self.why_not(c) };
            let (price, source) = if active {
                (listing.and_then(|l| l.price), Some("listed"))
            } else if reason.is_some() {
                (None, None)
            } else {
                let (p, s) = self.suggested_price(c, false);
                (Some(p), Some(s))
            };
            rows.push(serde_json::json!({
                "copy_id": id,
                "list_id": c["list_id"],
                "number": c["number"],
                "name": c["name"],
                "rarity": c["rarity"],
                "edition": c["edition"],
                "photo": c["front_photo"],
                "duplicate": spare.contains(&id),
                "reason": reason,
                "price": price,
                "price_source": source,
                "listing": self.listing_view(listing),
            }));
        }
        rows
    }

    fn upload_image(&self, path: &Path) -> Result<String, String> {
        let img = image::open(path).map_err(|e| e.to_string())?.to_rgb8();
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Jpeg)
            .map_err(|e| e.to_string())?;
        let fname = format!(
            "{}.jpg",
            path.file_stem().and_then(|s| s.to_str()).unwrap_or("card")
        );
        let part = multipart::Part::bytes(buf.into_inner())
            .file_name(fname)
            .mime_str("image/jpeg")
            .unwrap();
        let form = multipart::Form::new().part("image", part);
        let tok = self.user_token()?;
        let resp = self
            .client
            .post(format!("{}/commerce/media/v1_beta/image/create_image_from_file", self.config.media()))
            .bearer_auth(tok)
            .header("Accept", "application/json")
            .multipart(form)
            .send()
            .map_err(|_| "Couldn't reach eBay.".to_string())?;
        let status = resp.status().as_u16();
        let loc = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .map(String::from);
        let text = resp.text().unwrap_or_default();
        if !matches!(status, 200 | 201 | 204) {
            return Err(error_text(status, &text));
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(u) = v.get("imageUrl").and_then(|s| s.as_str()) {
                return Ok(u.to_string());
            }
        }
        if let Some(loc_url) = loc {
            let (_, lt) = self.api_call(reqwest::Method::GET, &loc_url, None, &[200])?;
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&lt) {
                if let Some(u) = v.get("imageUrl").and_then(|s| s.as_str()) {
                    return Ok(u.to_string());
                }
            }
        }
        Err("eBay took the photo but didn't say where it is.".into())
    }

    pub fn list_copy(&self, copy_id: i64, price_opt: Option<f64>, auto: bool) -> Result<(), String> {
        let todo = self.setup_missing();
        if !todo.is_empty() {
            return Err(format!("eBay selling isn't set up yet: {}.", todo[0].to_lowercase()));
        }
        let Some(copy) = self.store.sale_candidate(copy_id) else {
            return Err("No such copy.".into());
        };
        if let Some(reason) = self.why_not(&copy) {
            return Err(format!("{reason} to list it on eBay."));
        }
        let price = price_opt.unwrap_or_else(|| self.suggested_price(&copy, true).0);
        if price <= 0.0 {
            return Err("The price has to be more than nothing.".into());
        }
        if !self.store.claim_ebay_listing(copy_id, auto) {
            return Err("This copy is already listed on eBay.".into());
        }
        let listing = self.store.ebay_listing(copy_id).unwrap();
        let sku = listing.sku.clone();
        let res = (|| -> Result<String, String> {
            let mut imgs = listing.images.clone();
            if imgs.is_empty() {
                for side in ["front_photo", "back_photo"] {
                    if let Some(f) = copy.get(side).and_then(|v| v.as_str()) {
                        if let Some(p) = photo_path(&self.data, f) {
                            imgs.push(self.upload_image(&p)?);
                        }
                    }
                }
                self.store.save_ebay_listing(copy_id, None, None, None, None, None, Some(&imgs), None, None);
            }
            let name = copy.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let number = copy.get("number").and_then(|v| v.as_str()).unwrap_or("");
            let rar = copy.get("rarity").and_then(|v| v.as_str()).unwrap_or("");
            let lang = copy.get("language").and_then(|v| v.as_str()).unwrap_or("en");
            let set_name = copy.get("set_name").and_then(|v| v.as_str()).unwrap_or("");
            let title = format!("{} {} {} Yu-Gi-Oh!", if name.is_empty() { number } else { name }, number, rarity_name(rar));
            let title: String = title.chars().take(80).collect();
            let desc = format!(
                "<p>{name}, one ungraded card.</p><ul><li><b>Number:</b> {number}</li><li><b>Set:</b> {set_name}</li><li><b>Rarity:</b> {}</li></ul><p>The photos are of the card you will receive.</p>",
                rarity_name(rar)
            );
            let item = serde_json::json!({
                "availability": { "shipToLocationAvailability": { "quantity": 1 } },
                "condition": "USED_VERY_GOOD",
                "conditionDescriptors": [{ "name": CARD_CONDITION, "values": ["400010"] }],
                "product": {
                    "title": title,
                    "description": desc,
                    "aspects": {
                        "Game": [if is_ocg_language(lang) { "Yu-Gi-Oh! OCG" } else { "Yu-Gi-Oh! TCG" }],
                        "Card Name": [name],
                        "Set": [set_name],
                        "Rarity": [rarity_name(rar)],
                        "Card Number": [number],
                        "Language": [language_name(lang)],
                        "Manufacturer": ["Konami"],
                        "Graded": ["No"],
                    },
                    "imageUrls": imgs,
                }
            });
            let item_url = format!("{}/sell/inventory/v1/inventory_item/{sku}", self.config.api());
            self.api_call(reqwest::Method::PUT, &item_url, Some(&item), &[200, 201, 204])?;

            let s = self.settings();
            let offer = serde_json::json!({
                "sku": sku,
                "marketplaceId": self.config.marketplace,
                "format": "FIXED_PRICE",
                "availableQuantity": 1,
                "categoryId": CATEGORY,
                "listingDescription": desc,
                "listingDuration": "GTC",
                "merchantLocationKey": s.location_key,
                "listingPolicies": {
                    "fulfillmentPolicyId": s.fulfillment_policy_id,
                    "paymentPolicyId": s.payment_policy_id,
                    "returnPolicyId": s.return_policy_id,
                },
                "pricingSummary": { "price": { "value": format!("{price:.2}"), "currency": self.config.currency() } },
            });
            let offer_url = format!("{}/sell/inventory/v1/offer", self.config.api());
            let (_, offer_text) = self.api_call(reqwest::Method::POST, &offer_url, Some(&offer), &[200, 201])?;
            let offer_v: serde_json::Value = serde_json::from_str(&offer_text).unwrap_or_default();
            let offer_id = offer_v
                .get("offerId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing offerId".to_string())?
                .to_string();
            self.store.save_ebay_listing(copy_id, None, Some(price), Some(self.config.currency()), Some(&offer_id), None, None, None, None);

            let pub_url = format!("{}/sell/inventory/v1/offer/{offer_id}/publish", self.config.api());
            let (_, pub_text) = self.api_call(reqwest::Method::POST, &pub_url, None, &[200, 201])?;
            let pub_v: serde_json::Value = serde_json::from_str(&pub_text).unwrap_or_default();
            let listing_id = pub_v
                .get("listingId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing listingId".to_string())?
                .to_string();
            Ok(listing_id)
        })();
        match res {
            Ok(listing_id) => {
                self.store.save_ebay_listing(copy_id, Some("listed"), None, None, None, Some(&listing_id), None, Some(None), None);
                Ok(())
            }
            Err(err) => {
                self.store.save_ebay_listing(copy_id, Some("failed"), None, None, None, None, None, Some(Some(&err)), None);
                Err(err)
            }
        }
    }

    pub fn end_listing(&self, copy_id: i64) -> Result<(), String> {
        let Some(l) = self.store.ebay_listing(copy_id) else {
            return Ok(());
        };
        if let Some(ref oid) = l.offer_id {
            if matches!(l.status.as_str(), "listing" | "listed") {
                let url = format!("{}/sell/inventory/v1/offer/{oid}/withdraw", self.config.api());
                self.api_call(reqwest::Method::POST, &url, None, &[200, 204, 404])?;
            }
        }
        self.store.save_ebay_listing(copy_id, Some("ended"), None, None, None, None, None, None, None);
        Ok(())
    }

    pub fn run_in_background(self: &Arc<Self>, retry_failed: bool) -> bool {
        let mut r = self.running.lock();
        if *r {
            return false;
        }
        *r = true;
        drop(r);
        let seller = Arc::clone(self);
        std::thread::spawn(move || {
            let mut listed = 0i64;
            let mut failed = 0i64;
            let mut skipped = 0i64;
            let limit = seller.settings().max_per_run;
            for row in seller.duplicates_preview() {
                if listed >= limit {
                    break;
                }
                if !row["duplicate"].as_bool().unwrap_or(false) || row["reason"].is_string() {
                    skipped += 1;
                    continue;
                }
                let st = row
                    .get("listing")
                    .and_then(|l| l.get("status"))
                    .and_then(|s| s.as_str());
                if st == Some("ended") || (st == Some("failed") && !retry_failed) {
                    skipped += 1;
                    continue;
                }
                let cid = row["copy_id"].as_i64().unwrap_or(0);
                match seller.list_copy(cid, None, true) {
                    Ok(()) => listed += 1,
                    Err(_) => failed += 1,
                }
            }
            let msg = if failed > 0 {
                format!("Listed {listed}, {failed} failed")
            } else {
                format!("Listed {listed}")
            };
            *seller.last_run.lock() = Some(serde_json::json!({
                "listed": listed,
                "failed": failed,
                "skipped": skipped,
                "message": msg,
                "at": now_secs() as i64,
            }));
            *seller.running.lock() = false;
        });
        true
    }
}
