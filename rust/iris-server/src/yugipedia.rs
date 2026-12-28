use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use regex::Regex;
use reqwest::blocking::Client;

pub const API: &str = "https://yugipedia.com/api.php";
pub const USER_AGENT: &str = "Iris card binder (personal collection app)";
pub const SET_LISTS_NAMESPACE: &str = "3006";

#[derive(Debug, Clone)]
pub struct Offline(pub String);

impl std::fmt::Display for Offline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

fn page_name(set_name: &str) -> (&str, Option<&str>) {
    if let Some(base) = set_name.strip_suffix(" (OCG)") {
        (base, Some("OCG"))
    } else if let Some(base) = set_name.strip_suffix(" (TCG)") {
        (base, Some("TCG"))
    } else {
        (set_name, None)
    }
}

pub fn parse_set_list_title(title: &str) -> Option<(&str, &str, &str)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"^Set Card Lists:(.+) \((OCG|TCG)-([A-Z]{1,2})\)$").unwrap()
    });
    let cap = re.captures(title)?;
    Some((
        cap.get(1)?.as_str(),
        cap.get(2)?.as_str(),
        cap.get(3)?.as_str(),
    ))
}

fn build_redirect_map(q: &serde_json::Value) -> HashMap<String, String> {
    let mut back: HashMap<String, String> = HashMap::new();
    for kind in ["normalized", "redirects"] {
        if let Some(arr) = q.get(kind).and_then(|v| v.as_array()) {
            for r in arr {
                if let (Some(from), Some(to)) = (
                    r.get("from").and_then(|v| v.as_str()),
                    r.get("to").and_then(|v| v.as_str()),
                ) {
                    let orig = back.get(from).cloned().unwrap_or_else(|| from.to_string());
                    back.insert(to.to_string(), orig);
                }
            }
        }
    }
    back
}

struct WaitingGuard<'a>(&'a Mutex<usize>, &'a Condvar);

impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        let mut count = self.0.lock();
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.1.notify_all();
        }
    }
}

struct Lane {
    interval: Duration,
    last: Option<Instant>,
}

pub struct Yugipedia {
    client: Client,
    api_lane: Mutex<Lane>,
    file_lane: Mutex<Lane>,
    waiting: Mutex<usize>,
    waiting_cv: Condvar,
}

impl Yugipedia {
    pub fn new() -> Self {
        let client = Client::builder()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(30))
            .build()
            .expect("reqwest client");
        Self {
            client,
            api_lane: Mutex::new(Lane {
                interval: Duration::from_secs(1),
                last: None,
            }),
            file_lane: Mutex::new(Lane {
                interval: Duration::from_millis(250),
                last: None,
            }),
            waiting: Mutex::new(0),
            waiting_cv: Condvar::new(),
        }
    }

    fn acquire_lane(lane_mutex: &Mutex<Lane>) {
        let mut lane = lane_mutex.lock();
        if let Some(last) = lane.last {
            let elapsed = last.elapsed();
            if elapsed < lane.interval {
                std::thread::sleep(lane.interval - elapsed);
            }
        }
        lane.last = Some(Instant::now());
    }

    fn get_bytes(
        &self,
        url: &str,
        params: Option<&[(&str, String)]>,
        file_lane: bool,
        background: bool,
    ) -> Result<Vec<u8>, Offline> {
        let _guard = if background {
            let mut count = self.waiting.lock();
            while *count > 0 {
                self.waiting_cv.wait(&mut count);
            }
            None
        } else {
            *self.waiting.lock() += 1;
            Some(WaitingGuard(&self.waiting, &self.waiting_cv))
        };

        Self::acquire_lane(if file_lane {
            &self.file_lane
        } else {
            &self.api_lane
        });
        self.send(url, params)
    }

    fn send(&self, url: &str, params: Option<&[(&str, String)]>) -> Result<Vec<u8>, Offline> {
        let mut req = self.client.get(url);
        if let Some(p) = params {
            req = req.query(p);
        }
        let resp = req.send().map_err(|e| Offline(e.to_string()))?;
        let status = resp.status().as_u16();
        if status >= 500 || status == 403 || status == 429 {
            return Err(Offline(format!("Yugipedia answered {status}")));
        }
        if !resp.status().is_success() {
            return Err(Offline(format!("HTTP {status}")));
        }
        resp.bytes()
            .map(|b| b.to_vec())
            .map_err(|e| Offline(e.to_string()))
    }

    fn get_json(
        &self,
        params: &[(&str, String)],
        background: bool,
    ) -> Result<serde_json::Value, Offline> {
        let bytes = self.get_bytes(API, Some(params), false, background)?;
        serde_json::from_slice(&bytes).map_err(|e| Offline(e.to_string()))
    }

    fn query_raw(
        &self,
        mut params: Vec<(&str, String)>,
        background: bool,
    ) -> Result<serde_json::Value, Offline> {
        params.push(("action", "query".into()));
        params.push(("format", "json".into()));
        params.push(("formatversion", "2".into()));
        self.get_json(&params, background)
    }

    fn query(
        &self,
        params: Vec<(&str, String)>,
        background: bool,
    ) -> Result<serde_json::Value, Offline> {
        let v = self.query_raw(params, background)?;
        Ok(v.get("query")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({})))
    }

    pub fn set_names(&self, code: &str, background: bool) -> Result<Vec<String>, Offline> {
        static DISAMBIG_RE: OnceLock<Regex> = OnceLock::new();
        let q = self.query(
            vec![
                ("titles", code.into()),
                ("redirects", "1".into()),
                ("prop", "templates".into()),
                ("tltemplates", "Template:Disambiguation".into()),
            ],
            background,
        )?;
        let Some(first) = q.get("pages").and_then(|v| v.as_array()).and_then(|a| a.first()) else {
            return Ok(Vec::new());
        };
        if first.get("missing").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Ok(Vec::new());
        }
        let title = first
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if first
            .get("templates")
            .and_then(|v| v.as_array())
            .map_or(true, |a| a.is_empty())
        {
            return Ok(vec![title]);
        }
        let text = self.page_text(&title, background)?.unwrap_or_default();
        let re = DISAMBIG_RE.get_or_init(|| Regex::new(r"(?m)^\*.*?\[\[([^\]|#]+)").unwrap());
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for cap in re.captures_iter(&text) {
            let t = cap[1].to_string();
            if seen.insert(t.clone()) {
                out.push(t);
            }
        }
        Ok(out)
    }

    pub fn list_catalog_page(
        &self,
        apcontinue: Option<&str>,
        limit: usize,
        background: bool,
    ) -> Result<(Vec<String>, Option<String>), Offline> {
        let mut params = vec![
            ("list", "allpages".into()),
            ("apnamespace", SET_LISTS_NAMESPACE.into()),
            ("apfilterredir", "nonredirects".into()),
            ("aplimit", limit.to_string()),
        ];
        if let Some(c) = apcontinue {
            params.push(("apcontinue", c.into()));
        }
        let ans = self.query_raw(params, background)?;
        let titles: Vec<String> = ans
            .get("query")
            .and_then(|q| q.get("allpages"))
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| p.get("title").and_then(|t| t.as_str()).map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let more = ans
            .get("continue")
            .and_then(|c| c.get("apcontinue"))
            .and_then(|v| v.as_str())
            .map(String::from);
        Ok((titles, more))
    }

    pub fn page_texts(
        &self,
        titles: &[String],
        background: bool,
    ) -> Result<HashMap<String, String>, Offline> {
        let mut out = HashMap::new();
        for chunk in titles.chunks(50) {
            let q = self.query(
                vec![
                    ("titles", chunk.join("|")),
                    ("redirects", "1".into()),
                    ("prop", "revisions".into()),
                    ("rvprop", "content".into()),
                    ("rvslots", "main".into()),
                ],
                background,
            )?;
            let back = build_redirect_map(&q);
            if let Some(pages) = q.get("pages").and_then(|v| v.as_array()) {
                for p in pages {
                    let Some(title) = p.get("title").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if let Some(content) = p
                        .get("revisions")
                        .and_then(|r| r.as_array())
                        .and_then(|a| a.first())
                        .and_then(|r| r.get("slots"))
                        .and_then(|s| s.get("main"))
                        .and_then(|m| m.get("content"))
                        .and_then(|c| c.as_str())
                    {
                        let orig = back
                            .get(title)
                            .cloned()
                            .unwrap_or_else(|| title.to_string());
                        out.insert(orig, content.to_string());
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn page_text(&self, title: &str, background: bool) -> Result<Option<String>, Offline> {
        let texts = self.page_texts(&[title.to_string()], background)?;
        Ok(texts.into_values().next())
    }

    pub fn list_pages(
        &self,
        set_name: &str,
        background: bool,
    ) -> Result<Vec<(String, String)>, Offline> {
        let (name, want_game) = page_name(set_name);
        let prefix = format!("Set Card Lists:{name} (");
        let q = self.query(
            vec![
                ("list", "prefixsearch".into()),
                ("pssearch", prefix),
                ("pslimit", "100".into()),
            ],
            background,
        )?;
        let out = q
            .get("prefixsearch")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| {
                        let t = p.get("title")?.as_str()?;
                        let (parsed_name, game, region) = parse_set_list_title(t)?;
                        if parsed_name != name {
                            return None;
                        }
                        if want_game.is_some_and(|g| g != game) {
                            return None;
                        }
                        Some((t.to_string(), region.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(out)
    }

    pub fn file_urls(
        &self,
        filenames: &[String],
        background: bool,
    ) -> Result<HashMap<String, String>, Offline> {
        if filenames.is_empty() {
            return Ok(HashMap::new());
        }
        let mut out = HashMap::new();
        for chunk in filenames.chunks(50) {
            let joined: String = chunk
                .iter()
                .map(|f| format!("File:{f}"))
                .collect::<Vec<_>>()
                .join("|");
            let q = self.query(
                vec![
                    ("titles", joined),
                    ("prop", "imageinfo".into()),
                    ("iiprop", "url".into()),
                ],
                background,
            )?;
            let back = build_redirect_map(&q);
            if let Some(pages) = q.get("pages").and_then(|v| v.as_array()) {
                for p in pages {
                    if let (Some(title), Some(url)) = (
                        p.get("title").and_then(|v| v.as_str()),
                        p.get("imageinfo")
                            .and_then(|i| i.as_array())
                            .and_then(|a| a.first())
                            .and_then(|x| x.get("url"))
                            .and_then(|u| u.as_str()),
                    ) {
                        let orig = back.get(title).map(|s| s.as_str()).unwrap_or(title);
                        out.insert(
                            orig.trim_start_matches("File:").to_string(),
                            url.to_string(),
                        );
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn download(&self, url: &str, background: bool) -> Result<Vec<u8>, Offline> {
        self.get_bytes(url, None, true, background)
    }
}
