use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Utc;
use parking_lot::{Mutex, RwLock};
use rusqlite::{params, Connection, OptionalExtension, ToSql};
use serde::Serialize;

use crate::rarities::{by_rank, is_plain, plain_sql};

pub const DB_FILENAME: &str = "iris.db";
pub const CUSTOM_SET_CODE: &str = "CUSTOM";

#[derive(Debug, Clone, Serialize)]
pub struct ListRow {
    pub id: i64,
    pub set_code: String,
    pub region: String,
    pub language: String,
    pub set_name: String,
    pub page_title: String,
    pub fetched_at: String,
    pub printings: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ListWithCopies {
    pub list: ListRow,
    pub edition: String,
    pub collected: i64,
    pub collected_shiny: i64,
    pub copies: i64,
    pub total: i64,
    pub total_shiny: i64,
}

#[derive(Debug, Clone)]
pub struct CardRow {
    pub list_id: i64,
    pub number: String,
    pub position: i64,
    pub label: String,
    pub name: String,
    pub card_title: String,
    pub rarities: Vec<String>,
    pub plain: bool,
    pub local_names: HashMap<String, String>,
    pub image_base: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CopyRow {
    pub id: i64,
    pub list_id: i64,
    pub edition: String,
    pub number: String,
    pub rarity: String,
    pub front_photo: Option<String>,
    pub back_photo: Option<String>,
    pub added_at: String,
}

#[derive(Debug, Clone)]
pub struct OwnedListRow {
    pub id: i64,
    pub set_code: String,
    pub region: String,
    pub language: String,
    pub set_name: String,
    pub edition: String,
}

#[derive(Debug, Clone)]
pub struct OwnedCardRow {
    pub list_id: i64,
    pub number: String,
    pub position: i64,
    pub label: String,
    pub name: String,
    pub card_title: String,
    pub image_base: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RecentCardRow {
    pub list_id: i64,
    pub number: String,
    pub rarity: String,
    pub edition: String,
    pub added_at: String,
    pub set_code: String,
    pub region: String,
    pub language: String,
    pub set_name: String,
    pub name: String,
    pub card_title: String,
    pub image_base: Option<String>,
    pub position: i64,
    pub label: String,
}

pub(crate) struct StoreInner {
    pub(crate) db: Connection,
    pub(crate) image_names: HashMap<String, Option<Vec<String>>>,
    pub(crate) saved_names: HashMap<String, HashMap<String, Vec<String>>>,
    pub(crate) cards_cache: HashMap<i64, Vec<CardRow>>,
    pub(crate) lwc: Option<(u64, Vec<ListWithCopies>)>,
    pub(crate) lwc_all: Option<(u64, Vec<ListWithCopies>)>,
    pub(crate) totals: HashMap<i64, (i64, i64)>,
    pub(crate) totals_all: bool,
    pub(crate) firsts_map: HashMap<i64, Option<String>>,
    pub(crate) firsts_all: bool,
    pub(crate) codes_cache: Option<(u64, Vec<String>)>,
    pub(crate) names_blob: Option<String>,
    pub(crate) name_titles: HashMap<String, Vec<String>>,
}

impl StoreInner {
    pub(crate) fn invalidate_list(&mut self, list_id: i64) {
        self.cards_cache.remove(&list_id);
        self.totals.remove(&list_id);
        self.firsts_map.remove(&list_id);
        self.names_blob = None;
    }
}

fn squash_number(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '-')
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

pub(crate) fn build_mismatch(
    number: &str,
    rarity: &str,
    edition: &str,
    front_photo: Option<&str>,
    gr: Option<String>,
    ge: Option<String>,
    gn: Option<String>,
    pr: Option<String>,
    prn: Option<String>,
    pre: Option<String>,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let later = pr.is_some() && pr.as_deref() == front_photo;
    let mut read = serde_json::Map::new();
    let picked_num = if later { prn.filter(|s| !s.is_empty()).or(gn) } else { gn };
    if let Some(n) = picked_num {
        if !n.is_empty() && squash_number(&n) != squash_number(number) {
            read.insert("number".to_string(), serde_json::Value::String(n));
        }
    }
    if let Some(g) = gr {
        if !g.is_empty() && g != rarity {
            read.insert("rarity".to_string(), serde_json::Value::String(g));
        }
    }
    let picked_ed = if later { pre.filter(|s| !s.is_empty()).or(ge) } else { ge };
    if let Some(e) = picked_ed {
        if !e.is_empty() && e != edition {
            read.insert("edition".to_string(), serde_json::Value::String(e));
        }
    }
    if read.is_empty() { None } else { Some(read) }
}

pub struct Store {
    pub(crate) inner: Mutex<StoreInner>,
    pub(crate) covers_set: RwLock<Option<HashSet<String>>>,
    pub(crate) ver: AtomicU64,
    pub(crate) catalog_ver: AtomicU64,
}

pub(crate) const CARD_COLUMNS: &str = "c.list_id, c.number, c.position, c.label, c.name, c.card_title, c.rarities, \
    i.local_names, i.image_base, i.name AS printed_name, i.printings IS NOT NULL AS has_printings";

pub(crate) fn map_card_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<CardRow> {
    let raw_name: String = r.get(4)?;
    let printed_name: Option<String> = r.get(9)?;
    let name = match printed_name {
        Some(p) if !p.is_empty() => p,
        _ => raw_name,
    };
    let raw_rars: String = r.get(6)?;
    let parsed_rars: Vec<String> = serde_json::from_str(&raw_rars).unwrap_or_default();
    let rarities = by_rank(parsed_rars);
    let plain = is_plain(&rarities);
    let raw_local: Option<String> = r.get(7)?;
    let local_names: HashMap<String, String> = raw_local
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();
    Ok(CardRow {
        list_id: r.get(0)?,
        number: r.get(1)?,
        position: r.get(2)?,
        label: r.get(3)?,
        name,
        card_title: r.get(5)?,
        rarities,
        plain,
        local_names,
        image_base: r.get(8)?,
    })
}

pub(crate) fn map_list_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ListRow> {
    Ok(ListRow {
        id: r.get("id")?,
        set_code: r.get("set_code")?,
        region: r.get("region")?,
        language: r.get("language")?,
        set_name: r.get("set_name")?,
        page_title: r.get("page_title")?,
        fetched_at: r.get("fetched_at")?,
        printings: r.get("printings")?,
    })
}

fn like_escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

pub(crate) fn now_iso() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
}

impl Store {
    fn from_connection(db: Connection) -> rusqlite::Result<Self> {
        let s = Self {
            inner: Mutex::new(StoreInner {
                db,
                image_names: HashMap::new(),
                saved_names: HashMap::new(),
                cards_cache: HashMap::new(),
                lwc: None,
                lwc_all: None,
                totals: HashMap::new(),
                totals_all: false,
                firsts_map: HashMap::new(),
                firsts_all: false,
                codes_cache: None,
                names_blob: None,
                name_titles: HashMap::new(),
            }),
            covers_set: RwLock::new(None),
            ver: AtomicU64::new(0),
            catalog_ver: AtomicU64::new(0),
        };
        s.ensure_schema()?;
        Ok(s)
    }

    pub fn open_in_memory() -> rusqlite::Result<Self> {
        let db = Connection::open_in_memory()?;
        Self::from_connection(db)
    }

    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let db = Connection::open(path)?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;
             PRAGMA mmap_size=268435456;
             PRAGMA temp_store=MEMORY;",
        )?;
        Self::from_connection(db)
    }

    pub fn version(&self) -> u64 {
        self.ver.load(Ordering::Acquire)
    }

    pub fn catalog_version(&self) -> u64 {
        self.catalog_ver.load(Ordering::Acquire)
    }

    pub fn known_set_codes(&self) -> Vec<String> {
        let v = self.catalog_version();
        let mut inner = self.inner.lock();
        if let Some((cv, ref codes)) = inner.codes_cache {
            if cv == v {
                return codes.clone();
            }
        }
        let codes: Vec<String> = {
            let mut stmt = inner
                .db
                .prepare(
                    "SELECT set_code AS code FROM lists WHERE set_code != 'CUSTOM' UNION \
                     SELECT code FROM set_codes WHERE set_names != '[]' ORDER BY code",
                )
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .filter_map(Result::ok)
                .collect()
        };
        inner.codes_cache = Some((v, codes.clone()));
        codes
    }

    fn ensure_totals(inner: &mut StoreInner, list_ids: Option<&[i64]>) {
        let missing: Vec<i64> = match list_ids {
            None => {
                if !inner.totals_all {
                    let mut stmt = inner
                        .db
                        .prepare("SELECT list_id, total, total_shiny FROM list_totals")
                        .unwrap();
                    let rows = stmt
                        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?)))
                        .unwrap();
                    for row in rows.flatten() {
                        inner.totals.entry(row.0).or_insert((row.1, row.2));
                    }
                    drop(stmt);
                    let mut stmt2 = inner.db.prepare("SELECT id FROM lists").unwrap();
                    let all_ids: Vec<i64> = stmt2
                        .query_map([], |r| r.get(0))
                        .unwrap()
                        .filter_map(Result::ok)
                        .collect();
                    inner.totals_all = true;
                    all_ids
                        .into_iter()
                        .filter(|id| !inner.totals.contains_key(id))
                        .collect()
                } else {
                    Vec::new()
                }
            }
            Some(ids) => {
                let mut seen = HashSet::new();
                ids.iter()
                    .copied()
                    .filter(|id| seen.insert(*id) && !inner.totals.contains_key(id))
                    .collect()
            }
        };

        if !missing.is_empty() {
            let tx = inner.db.unchecked_transaction().unwrap();
            for chunk in missing.chunks(500) {
                for &lid in chunk {
                    inner.totals.insert(lid, (0, 0));
                }
                let qs = vec!["?"; chunk.len()].join(",");
                let plain = plain_sql();
                let sql = format!(
                    "WITH listed AS (SELECT DISTINCT c.list_id, c.number, COALESCE(j.value, 'Unknown') AS rarity \
                     FROM cards c LEFT JOIN json_each(c.rarities) j WHERE c.list_id IN ({qs})) \
                     SELECT list_id, COUNT(*) AS total, COALESCE(SUM(rarity NOT IN ({plain})), 0) AS total_shiny \
                     FROM listed GROUP BY list_id"
                );
                let params_vec: Vec<&dyn ToSql> = chunk.iter().map(|id| id as &dyn ToSql).collect();
                let mut stmt = tx.prepare(&sql).unwrap();
                let rows = stmt
                    .query_map(params_vec.as_slice(), |r| {
                        Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?))
                    })
                    .unwrap();
                for row in rows.flatten() {
                    inner.totals.insert(row.0, (row.1, row.2));
                }
                drop(stmt);
                let mut ins = tx
                    .prepare("INSERT OR REPLACE INTO list_totals (list_id, total, total_shiny) VALUES (?, ?, ?)")
                    .unwrap();
                for &lid in chunk {
                    let (t, ts) = inner.totals[&lid];
                    let _ = ins.execute(params![lid, t, ts]);
                }
            }
            tx.commit().unwrap();
        }
    }

    pub fn lists_with_copies(&self, include_empty: bool) -> Vec<ListWithCopies> {
        let v = self.version();
        let mut inner = self.inner.lock();
        let hit = if include_empty { &inner.lwc_all } else { &inner.lwc };
        if let Some((cv, ref rows)) = hit {
            if *cv == v {
                return rows.clone();
            }
        }
        let extra = if include_empty {
            " UNION ALL SELECT id AS list_id, 'unlimited' AS edition, 0 AS copies \
             FROM lists WHERE id NOT IN (SELECT list_id FROM collections)"
        } else {
            ""
        };
        let plain = plain_sql();
        let sql = format!(
            "WITH n AS (SELECT k.list_id, k.edition, COUNT(p.id) AS copies FROM collections k \
                        LEFT JOIN copies p ON p.list_id = k.list_id AND p.edition = k.edition \
                        GROUP BY k.list_id, k.edition{extra}), \
                  listed AS (SELECT DISTINCT c.list_id, c.number, COALESCE(j.value, 'Unknown') AS rarity \
                             FROM (SELECT DISTINCT list_id, number FROM copies) u \
                             JOIN cards c ON c.list_id = u.list_id AND c.number = u.number \
                             LEFT JOIN json_each(c.rarities) j), \
                  got AS (SELECT h.list_id, h.edition, COUNT(*) AS collected, \
                                 COALESCE(SUM(h.rarity NOT IN ({plain})), 0) AS collected_shiny \
                          FROM (SELECT DISTINCT list_id, edition, number, rarity FROM copies) h \
                          JOIN listed r ON r.list_id = h.list_id AND r.number = h.number AND r.rarity = h.rarity \
                          GROUP BY h.list_id, h.edition) \
             SELECT l.id, l.set_code, l.region, l.language, l.set_name, l.page_title, l.fetched_at, l.printings, \
                    n.edition, COALESCE(g.collected, 0) AS collected, \
                    COALESCE(g.collected_shiny, 0) AS collected_shiny, n.copies \
             FROM lists l JOIN n ON n.list_id = l.id \
             LEFT JOIN got g ON g.list_id = l.id AND g.edition = n.edition \
             ORDER BY l.set_name, n.edition = 'first'"
        );
        let raw_rows: Vec<(ListRow, String, i64, i64, i64)> = {
            let mut stmt = inner.db.prepare(&sql).unwrap();
            stmt.query_map([], |r| {
                Ok((
                    map_list_row(r)?,
                    r.get("edition")?,
                    r.get("collected")?,
                    r.get("collected_shiny")?,
                    r.get("copies")?,
                ))
            })
            .unwrap()
            .filter_map(Result::ok)
            .collect()
        };
        if include_empty {
            Self::ensure_totals(&mut inner, None);
        } else {
            let ids: Vec<i64> = raw_rows.iter().map(|(l, ..)| l.id).collect();
            Self::ensure_totals(&mut inner, Some(&ids));
        }
        let rows: Vec<ListWithCopies> = raw_rows
            .into_iter()
            .map(|(list, edition, collected, collected_shiny, copies)| {
                let (total, total_shiny) = inner.totals.get(&list.id).copied().unwrap_or((0, 0));
                ListWithCopies {
                    list,
                    edition,
                    collected,
                    collected_shiny,
                    copies,
                    total,
                    total_shiny,
                }
            })
            .collect();
        if include_empty {
            inner.lwc_all = Some((v, rows.clone()));
        } else {
            inner.lwc = Some((v, rows.clone()));
        }
        rows
    }

    pub fn covers(&self) -> HashMap<i64, Option<String>> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT list_id, filename FROM set_covers")
            .unwrap();
        stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?)))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn first_numbers(&self, list_ids: Option<&[i64]>) -> HashMap<i64, String> {
        let mut inner = self.inner.lock();
        match list_ids {
            None => {
                if !inner.firsts_all {
                    let pairs: Vec<(i64, Option<String>)> = {
                        let mut stmt = inner
                            .db
                            .prepare(
                                "SELECT l.id AS list_id, \
                                 (SELECT c.number FROM cards c WHERE c.list_id = l.id ORDER BY c.position LIMIT 1) AS number \
                                 FROM lists l WHERE EXISTS (SELECT 1 FROM cards WHERE list_id = l.id)",
                            )
                            .unwrap();
                        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                            .unwrap()
                            .filter_map(Result::ok)
                            .collect()
                    };
                    inner.firsts_map.clear();
                    for (lid, num) in pairs {
                        inner.firsts_map.insert(lid, num);
                    }
                    inner.firsts_all = true;
                }
                inner
                    .firsts_map
                    .iter()
                    .filter_map(|(&k, v)| v.as_ref().map(|s| (k, s.clone())))
                    .collect()
            }
            Some(ids) => {
                let mut seen = HashSet::new();
                let missing: Vec<i64> = ids
                    .iter()
                    .copied()
                    .filter(|id| seen.insert(*id) && !inner.firsts_map.contains_key(id))
                    .collect();
                for chunk in missing.chunks(500) {
                    for &lid in chunk {
                        inner.firsts_map.insert(lid, None);
                    }
                    let qs = vec!["?"; chunk.len()].join(",");
                    let sql = format!(
                        "SELECT l.id AS list_id, \
                         (SELECT c.number FROM cards c WHERE c.list_id = l.id ORDER BY c.position LIMIT 1) AS number \
                         FROM lists l WHERE l.id IN ({qs})"
                    );
                    let params_vec: Vec<&dyn ToSql> = chunk.iter().map(|id| id as &dyn ToSql).collect();
                    let mut stmt = inner.db.prepare(&sql).unwrap();
                    let pairs: Vec<(i64, Option<String>)> = stmt
                        .query_map(params_vec.as_slice(), |r| Ok((r.get(0)?, r.get(1)?)))
                        .unwrap()
                        .filter_map(Result::ok)
                        .collect();
                    drop(stmt);
                    for (lid, num) in pairs {
                        inner.firsts_map.insert(lid, num);
                    }
                }
                ids.iter()
                    .filter_map(|id| {
                        inner
                            .firsts_map
                            .get(id)
                            .and_then(|o| o.as_ref())
                            .map(|s| (*id, s.clone()))
                    })
                    .collect()
            }
        }
    }

    pub fn recently_added_cards(&self, limit: i64) -> Vec<RecentCardRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT p.list_id, p.number, p.rarity, p.edition, p.added_at, \
                        l.set_code, l.region, l.language, l.set_name, \
                        COALESCE(i.name, c.name) AS name, c.card_title, i.image_base, c.position, c.label \
                 FROM (SELECT list_id, number, rarity, edition, added_at, id \
                       FROM copies ORDER BY id DESC LIMIT ?) p \
                 JOIN lists l ON l.id = p.list_id \
                 JOIN cards c ON c.list_id = p.list_id AND c.number = p.number \
                 LEFT JOIN card_info i ON i.card_title = c.card_title \
                 ORDER BY p.id DESC",
            )
            .unwrap();
        stmt.query_map([limit], |r| {
            Ok(RecentCardRow {
                list_id: r.get(0)?,
                number: r.get(1)?,
                rarity: r.get(2)?,
                edition: r.get(3)?,
                added_at: r.get(4)?,
                set_code: r.get(5)?,
                region: r.get(6)?,
                language: r.get(7)?,
                set_name: r.get(8)?,
                name: r.get(9)?,
                card_title: r.get(10)?,
                image_base: r.get(11)?,
                position: r.get(12)?,
                label: r.get(13)?,
            })
        })
        .unwrap()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn latest_photo(&self, list_id: i64, number: &str, edition: Option<&str>) -> Option<String> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row(
                "SELECT COALESCE(front_photo, back_photo) AS photo FROM copies \
                 WHERE list_id = ? AND number = ? AND edition = COALESCE(?, edition) \
                 AND COALESCE(front_photo, back_photo) IS NOT NULL ORDER BY id DESC LIMIT 1",
                params![list_id, number, edition],
                |r| r.get(0),
            )
            .optional()
            .unwrap()
    }

    pub fn latest_photos(&self, list_id: i64, edition: Option<&str>) -> HashMap<String, String> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT number, COALESCE(front_photo, back_photo) AS photo FROM copies \
                 WHERE list_id = ? AND edition = COALESCE(?, edition) \
                 AND COALESCE(front_photo, back_photo) IS NOT NULL ORDER BY id",
            )
            .unwrap();
        let mut out = HashMap::new();
        for row in stmt
            .query_map(params![list_id, edition], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .unwrap()
            .flatten()
        {
            out.insert(row.0, row.1);
        }
        out
    }

    pub fn get_list(&self, list_id: i64) -> Option<ListRow> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row("SELECT * FROM lists WHERE id = ?", [list_id], map_list_row)
            .optional()
            .unwrap()
    }

    pub fn get_lists(&self, ids: &[i64]) -> HashMap<i64, ListRow> {
        if ids.is_empty() {
            return HashMap::new();
        }
        let inner = self.inner.lock();
        let qs = vec!["?"; ids.len()].join(",");
        let sql = format!("SELECT * FROM lists WHERE id IN ({qs})");
        let params_vec: Vec<&dyn ToSql> = ids.iter().map(|id| id as &dyn ToSql).collect();
        let mut stmt = inner.db.prepare(&sql).unwrap();
        stmt.query_map(params_vec.as_slice(), map_list_row)
            .unwrap()
            .filter_map(Result::ok)
            .map(|l| (l.id, l))
            .collect()
    }

    pub fn cards(&self, list_id: i64) -> Vec<CardRow> {
        let mut inner = self.inner.lock();
        if let Some(cached) = inner.cards_cache.get(&list_id) {
            return cached.clone();
        }
        let sql = format!(
            "SELECT {CARD_COLUMNS} FROM cards c LEFT JOIN card_info i ON i.card_title = c.card_title \
             WHERE c.list_id = ? ORDER BY c.position"
        );
        let rows: Vec<CardRow> = {
            let mut stmt = inner.db.prepare(&sql).unwrap();
            stmt.query_map([list_id], map_card_row)
                .unwrap()
                .filter_map(Result::ok)
                .collect()
        };
        inner.cards_cache.insert(list_id, rows.clone());
        rows
    }

    pub fn find_card(&self, list_id: i64, number: &str) -> Option<CardRow> {
        let key: String = number
            .chars()
            .filter(|c| *c != '-')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        let inner = self.inner.lock();
        let sql = format!(
            "SELECT {CARD_COLUMNS} FROM cards c LEFT JOIN card_info i ON i.card_title = c.card_title \
             WHERE c.list_id = ? AND UPPER(REPLACE(c.number, '-', '')) = ?"
        );
        inner
            .db
            .query_row(&sql, params![list_id, key], map_card_row)
            .optional()
            .unwrap()
    }

    pub fn copy_state(&self, list_id: i64, edition: &str) -> (Vec<CopyRow>, Vec<String>) {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT p.id, p.list_id, p.number, p.rarity, p.added_at, p.edition, p.front_photo, p.back_photo, 1 AS copy_row \
                 FROM copies p WHERE p.list_id = ? AND p.edition = ? \
                 UNION ALL \
                 SELECT NULL, NULL, NULL, NULL, NULL, k.edition, NULL, NULL, 0 \
                 FROM collections k WHERE k.list_id = ? \
                 ORDER BY copy_row, id",
            )
            .unwrap();
        let mut copies = Vec::new();
        let mut editions = Vec::new();
        let rows = stmt
            .query_map(params![list_id, edition, list_id], |r| {
                let copy_row: i64 = r.get(8)?;
                if copy_row != 0 {
                    Ok((
                        Some(CopyRow {
                            id: r.get(0)?,
                            list_id: r.get(1)?,
                            number: r.get(2)?,
                            rarity: r.get(3)?,
                            added_at: r.get(4)?,
                            edition: r.get(5)?,
                            front_photo: r.get(6)?,
                            back_photo: r.get(7)?,
                        }),
                        None,
                    ))
                } else {
                    Ok((None, Some(r.get::<_, String>(5)?)))
                }
            })
            .unwrap();
        for item in rows.flatten() {
            if let Some(c) = item.0 {
                copies.push(c);
            } else if let Some(ed) = item.1 {
                editions.push(ed);
            }
        }
        (copies, editions)
    }

    pub fn pictures_pending(&self, list_id: i64) -> i64 {
        let inner = self.inner.lock();
        inner
            .db
            .query_row(
                "SELECT COUNT(*) FROM cards c JOIN lists l ON l.id = c.list_id \
                 LEFT JOIN card_info i ON i.card_title = c.card_title \
                 WHERE c.list_id = ? AND l.set_code != 'CUSTOM' \
                 AND c.card_title NOT IN (SELECT card_title FROM image_index) \
                 AND NOT EXISTS (SELECT 1 FROM card_images g WHERE g.card_title = c.card_title \
                     AND substr(g.filename, 1, length(i.image_base) + length(l.set_code) + 2) = i.image_base || '-' || l.set_code || '-')",
                [list_id],
                |r| r.get(0),
            )
            .unwrap_or(0)
    }

    pub fn all_copies_and_mismatches(
        &self,
    ) -> (Vec<CopyRow>, HashMap<i64, serde_json::Map<String, serde_json::Value>>) {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT id, list_id, edition, number, rarity, front_photo, back_photo, added_at, \
                        read_checked, guessed_rarity, guessed_edition, guessed_number, \
                        photo_read, photo_read_number, photo_read_edition \
                 FROM copies ORDER BY id",
            )
            .unwrap();
        let mut copies = Vec::new();
        let mut reads = HashMap::new();
        let rows = stmt
            .query_map([], |r| {
                let id: i64 = r.get(0)?;
                let list_id: i64 = r.get(1)?;
                let edition: String = r.get(2)?;
                let number: String = r.get(3)?;
                let rarity: String = r.get(4)?;
                let front_photo: Option<String> = r.get(5)?;
                let back_photo: Option<String> = r.get(6)?;
                let added_at: String = r.get(7)?;
                let read_checked: i64 = r.get(8)?;
                let mismatch = if read_checked == 0 {
                    build_mismatch(
                        &number,
                        &rarity,
                        &edition,
                        front_photo.as_deref(),
                        r.get(9)?,
                        r.get(10)?,
                        r.get(11)?,
                        r.get(12)?,
                        r.get(13)?,
                        r.get(14)?,
                    )
                } else {
                    None
                };
                Ok((
                    CopyRow {
                        id,
                        list_id,
                        edition,
                        number,
                        rarity,
                        front_photo,
                        back_photo,
                        added_at,
                    },
                    mismatch,
                ))
            })
            .unwrap();
        for (copy, mismatch) in rows.flatten() {
            if let Some(m) = mismatch {
                reads.insert(copy.id, m);
            }
            copies.push(copy);
        }
        (copies, reads)
    }

    pub fn owned_lists(&self) -> Vec<OwnedListRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT DISTINCT l.id, l.set_code, l.region, l.language, l.set_name, p.edition \
                 FROM copies p JOIN lists l ON l.id = p.list_id \
                 ORDER BY l.set_name, p.edition = 'first'",
            )
            .unwrap();
        stmt.query_map([], |r| {
            Ok(OwnedListRow {
                id: r.get(0)?,
                set_code: r.get(1)?,
                region: r.get(2)?,
                language: r.get(3)?,
                set_name: r.get(4)?,
                edition: r.get(5)?,
            })
        })
        .unwrap()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn owned_cards(&self) -> HashMap<i64, Vec<OwnedCardRow>> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT c.list_id, c.number, c.position, c.label, \
                        COALESCE(NULLIF(i.name, ''), c.name) AS name, c.card_title, i.image_base \
                 FROM (SELECT DISTINCT list_id, number FROM copies) u \
                 JOIN cards c ON c.list_id = u.list_id AND c.number = u.number \
                 LEFT JOIN card_info i ON i.card_title = c.card_title \
                 ORDER BY c.list_id, c.position",
            )
            .unwrap();
        let mut grouped: HashMap<i64, Vec<OwnedCardRow>> = HashMap::new();
        for row in stmt
            .query_map([], |r| {
                Ok(OwnedCardRow {
                    list_id: r.get(0)?,
                    number: r.get(1)?,
                    position: r.get(2)?,
                    label: r.get(3)?,
                    name: r.get(4)?,
                    card_title: r.get(5)?,
                    image_base: r.get(6)?,
                })
            })
            .unwrap()
            .flatten()
        {
            grouped.entry(row.list_id).or_default().push(row);
        }
        grouped
    }

    fn preload_image_names_locked(
        inner: &mut StoreInner,
        titles: &[String],
        prefixes: &[(String, String)],
    ) {
        let mut missing = Vec::new();
        let mut seen = HashSet::new();
        for t in titles {
            if !t.is_empty() && !inner.image_names.contains_key(t) && seen.insert(t.as_str()) {
                missing.push(t.clone());
            }
        }
        for chunk in missing.chunks(500) {
            let qs = vec!["?"; chunk.len()].join(",");
            let params_vec: Vec<&dyn ToSql> = chunk.iter().map(|s| s as &dyn ToSql).collect();
            let sql = format!("SELECT card_title FROM image_index WHERE card_title IN ({qs})");
            let indexed: Vec<String> = {
                let mut stmt = inner.db.prepare(&sql).unwrap();
                stmt.query_map(params_vec.as_slice(), |r| r.get(0))
                    .unwrap()
                    .filter_map(Result::ok)
                    .collect()
            };
            let mut found: HashMap<String, Vec<String>> =
                indexed.iter().map(|t| (t.clone(), Vec::new())).collect();
            if !indexed.is_empty() {
                let qs2 = vec!["?"; indexed.len()].join(",");
                let params2: Vec<&dyn ToSql> = indexed.iter().map(|s| s as &dyn ToSql).collect();
                let sql2 = format!(
                    "SELECT card_title, filename FROM card_images WHERE card_title IN ({qs2}) ORDER BY card_title, position"
                );
                let mut stmt2 = inner.db.prepare(&sql2).unwrap();
                for (t, f) in stmt2
                    .query_map(params2.as_slice(), |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
                    .unwrap()
                    .flatten()
                {
                    if let Some(v) = found.get_mut(&t) {
                        v.push(f);
                    }
                }
            }
            for t in chunk {
                let val = found.remove(t);
                inner.image_names.insert(t.clone(), val);
            }
        }

        let mut need_saved: HashMap<String, HashSet<String>> = HashMap::new();
        for (title, prefix) in prefixes {
            if !title.is_empty()
                && inner.image_names.get(title).and_then(|o| o.as_ref()).is_none()
                && !inner
                    .saved_names
                    .get(title)
                    .map_or(false, |m| m.contains_key(prefix))
            {
                need_saved
                    .entry(title.clone())
                    .or_default()
                    .insert(prefix.clone());
            }
        }
        if !need_saved.is_empty() {
            let saved_titles: Vec<String> = need_saved.keys().cloned().collect();
            for chunk in saved_titles.chunks(500) {
                let qs = vec!["?"; chunk.len()].join(",");
                let params_vec: Vec<&dyn ToSql> = chunk.iter().map(|s| s as &dyn ToSql).collect();
                let sql = format!(
                    "SELECT card_title, filename FROM card_images WHERE card_title IN ({qs}) ORDER BY card_title, position, filename"
                );
                let mut by_title: HashMap<String, Vec<String>> =
                    chunk.iter().map(|t| (t.clone(), Vec::new())).collect();
                {
                    let mut stmt = inner.db.prepare(&sql).unwrap();
                    for (t, f) in stmt
                        .query_map(params_vec.as_slice(), |r| {
                            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                        })
                        .unwrap()
                        .flatten()
                    {
                        if let Some(v) = by_title.get_mut(&t) {
                            v.push(f);
                        }
                    }
                }
                for t in chunk {
                    let rows = by_title.remove(t).unwrap_or_default();
                    let cache = inner.saved_names.entry(t.clone()).or_default();
                    if let Some(prefs) = need_saved.get(t) {
                        for p in prefs {
                            let matched: Vec<String> =
                                rows.iter().filter(|f| f.starts_with(p)).cloned().collect();
                            cache.insert(p.clone(), matched);
                        }
                    }
                }
            }
        }
    }

    pub fn preload_image_names(&self, titles: &[String], prefixes: &[(String, String)]) {
        let mut inner = self.inner.lock();
        Self::preload_image_names_locked(&mut inner, titles, prefixes);
    }

    pub fn image_filenames_for(&self, title: &str, prefix: &str) -> Option<Vec<String>> {
        self.with_image_filenames(title, prefix, |names| names.to_vec())
    }

    pub fn with_image_filenames<R>(
        &self,
        title: &str,
        prefix: &str,
        f: impl FnOnce(&[String]) -> R,
    ) -> Option<R> {
        if title.is_empty() {
            return None;
        }
        let mut inner = self.inner.lock();
        let cached = inner.image_names.contains_key(title)
            && (inner.image_names.get(title).and_then(|o| o.as_ref()).is_some()
                || inner
                    .saved_names
                    .get(title)
                    .map_or(false, |m| m.contains_key(prefix)));
        if !cached {
            let titles = [title.to_string()];
            let prefs = [(title.to_string(), prefix.to_string())];
            Self::preload_image_names_locked(&mut inner, &titles, &prefs);
        }
        if let Some(Some(names)) = inner.image_names.get(title) {
            return Some(f(names));
        }
        inner
            .saved_names
            .get(title)
            .and_then(|m| m.get(prefix))
            .map(|names| f(names))
    }

    pub fn has_na_list(&self, code: &str) -> Option<bool> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row("SELECT has_na FROM set_code_na WHERE code = ?", [code], |r| {
                Ok(r.get::<_, i64>(0)? != 0)
            })
            .optional()
            .unwrap()
    }

    pub fn lists_by_code(&self, code: &str) -> Vec<ListRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT * FROM lists WHERE set_code = ? ORDER BY id")
            .unwrap();
        stmt.query_map([code], map_list_row)
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn started_list_ids(&self) -> Vec<i64> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT k.list_id FROM collections k LEFT JOIN copies p ON p.list_id = k.list_id \
                 GROUP BY k.list_id ORDER BY MAX(p.id) DESC, k.list_id",
            )
            .unwrap();
        stmt.query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn copies_of(&self, cards: &[(i64, String)]) -> HashMap<(i64, String), (i64, String, String)> {
        if cards.is_empty() {
            return HashMap::new();
        }
        let inner = self.inner.lock();
        let vals = vec!["(?, ?)"; cards.len()].join(", ");
        let sql = format!(
            "SELECT list_id, number, rarity, edition FROM copies WHERE (list_id, number) IN (VALUES {vals}) ORDER BY id"
        );
        let mut params_vec: Vec<&dyn ToSql> = Vec::with_capacity(cards.len() * 2);
        for (lid, num) in cards {
            params_vec.push(lid);
            params_vec.push(num);
        }
        let mut stmt = inner.db.prepare(&sql).unwrap();
        let mut out: HashMap<(i64, String), (i64, String, String)> = HashMap::new();
        for (lid, num, rar, ed) in stmt
            .query_map(params_vec.as_slice(), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })
            .unwrap()
            .flatten()
        {
            let e = out.entry((lid, num)).or_insert((0, String::new(), String::new()));
            e.0 += 1;
            e.1 = rar;
            e.2 = ed;
        }
        out
    }

    fn matching_titles(inner: &mut StoreInner, words: &str) -> Option<Vec<String>> {
        if inner.names_blob.is_none() {
            let mut name_titles: HashMap<String, Vec<String>> = HashMap::new();
            let mut blob = String::from("\n");
            let mut add_pair = |name: &str, title: String| {
                let low = name.to_ascii_lowercase();
                let bucket = name_titles.entry(low.clone()).or_default();
                let is_new = bucket.is_empty();
                if !bucket.contains(&title) {
                    bucket.push(title);
                }
                if is_new {
                    blob.push_str(&low);
                    blob.push('\n');
                }
            };
            {
                let mut stmt = inner
                    .db
                    .prepare("SELECT DISTINCT card_title FROM cards WHERE card_title != ''")
                    .unwrap();
                for t in stmt
                    .query_map([], |r| r.get::<_, String>(0))
                    .unwrap()
                    .flatten()
                {
                    let name = t.strip_suffix(" (card)").unwrap_or(&t).to_string();
                    add_pair(&name, t);
                }
            }
            {
                let mut stmt = inner
                    .db
                    .prepare("SELECT DISTINCT name FROM cards WHERE card_title = ''")
                    .unwrap();
                for n in stmt
                    .query_map([], |r| r.get::<_, String>(0))
                    .unwrap()
                    .flatten()
                {
                    add_pair(&n, String::new());
                }
            }
            inner.name_titles = name_titles;
            inner.names_blob = Some(blob);
        }
        let blob = inner.names_blob.as_ref().unwrap();
        let needle = words.to_ascii_lowercase();
        let mut found = Vec::new();
        let mut seen = HashSet::new();
        let mut pos = 1usize;
        while let Some(rel) = blob[pos..].find(&needle) {
            let abs = pos + rel;
            let start = blob[..abs].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let Some(end_rel) = blob[abs..].find('\n') else {
                break;
            };
            let end = abs + end_rel;
            let line = &blob[start..end];
            if let Some(titles) = inner.name_titles.get(line) {
                for t in titles {
                    if seen.insert(t.as_str()) {
                        found.push(t.clone());
                        if found.len() > 450 {
                            return None;
                        }
                    }
                }
            }
            pos = end + 1;
            if pos >= blob.len() {
                break;
            }
        }
        Some(found)
    }

    pub fn search_cards(&self, query: &str, current_list_id: Option<i64>, limit: usize) -> Vec<CardRow> {
        let key: String = query
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '-')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if key.is_empty() {
            return Vec::new();
        }
        let words: String = query.split_whitespace().collect::<Vec<_>>().join(" ");
        let here = current_list_id.unwrap_or(0);
        let hi = format!("{key}\u{ffff}");
        let key_match = "UPPER(REPLACE(c.number, '-', '')) >= ? AND UPPER(REPLACE(c.number, '-', '')) < ?";
        let rank = "c.list_id = ? DESC, c.list_id IN (SELECT list_id FROM collections) DESC, c.list_id, c.position";
        let tail = "UPPER(SUBSTR(c.number, INSTR(c.number, '-') + 1))";
        let mine = "(c.list_id = ? OR c.list_id IN (SELECT list_id FROM collections))";

        let mut inner = self.inner.lock();
        let mut rows: Vec<CardRow> = Vec::new();

        // 1. Key prefix match
        {
            let sql = format!(
                "SELECT {CARD_COLUMNS} FROM (SELECT c.rowid AS r FROM cards c WHERE {key_match} ORDER BY {rank} LIMIT ?) x \
                 JOIN cards c ON c.rowid = x.r LEFT JOIN card_info i ON i.card_title = c.card_title ORDER BY {rank}"
            );
            let lim = (limit - rows.len()) as i64;
            let mut stmt = inner.db.prepare(&sql).unwrap();
            rows.extend(
                stmt.query_map(params![key, hi, here, lim, here], map_card_row)
                    .unwrap()
                    .filter_map(Result::ok),
            );
        }

        // 2. Tail match
        if rows.len() < limit && !query.contains('-') && key.bytes().any(|b| b.is_ascii_digit()) {
            let sql = format!(
                "SELECT {CARD_COLUMNS} FROM (SELECT c.rowid AS r FROM cards c WHERE {tail} >= ? AND {tail} < ? AND NOT ({key_match}) ORDER BY {rank} LIMIT ?) x \
                 JOIN cards c ON c.rowid = x.r LEFT JOIN card_info i ON i.card_title = c.card_title ORDER BY {rank}"
            );
            let lim = (limit - rows.len()) as i64;
            let mut stmt = inner.db.prepare(&sql).unwrap();
            rows.extend(
                stmt.query_map(params![key, hi, key, hi, here, lim, here], map_card_row)
                    .unwrap()
                    .filter_map(Result::ok),
            );
        }

        // 3. Name substring match
        if rows.len() < limit && words.chars().count() >= 3 {
            let pattern = format!("%{}%", like_escape(&words));
            let titles_opt = Self::matching_titles(&mut inner, &words);
            match titles_opt {
                None => {
                    let sql1 = format!(
                        "SELECT {CARD_COLUMNS} FROM (SELECT c.rowid AS r FROM cards c WHERE c.name LIKE ? ESCAPE '\\' AND NOT ({key_match}) AND {mine} ORDER BY {rank} LIMIT ?) x \
                         JOIN cards c ON c.rowid = x.r LEFT JOIN card_info i ON i.card_title = c.card_title ORDER BY {rank}"
                    );
                    let lim = (limit - rows.len()) as i64;
                    let mut stmt = inner.db.prepare(&sql1).unwrap();
                    rows.extend(
                        stmt.query_map(params![pattern, key, hi, here, here, lim, here], map_card_row)
                            .unwrap()
                            .filter_map(Result::ok),
                    );
                    if rows.len() < limit {
                        let sql2 = format!(
                            "SELECT {CARD_COLUMNS} FROM (SELECT c.rowid AS r FROM cards c INDEXED BY cards_order WHERE c.name LIKE ? ESCAPE '\\' AND NOT ({key_match}) AND NOT {mine} ORDER BY c.list_id, c.position LIMIT ?) x \
                             JOIN cards c ON c.rowid = x.r LEFT JOIN card_info i ON i.card_title = c.card_title ORDER BY c.list_id, c.position"
                        );
                        let lim2 = (limit - rows.len()) as i64;
                        let mut stmt2 = inner.db.prepare(&sql2).unwrap();
                        rows.extend(
                            stmt2
                                .query_map(params![pattern, key, hi, here, lim2], map_card_row)
                                .unwrap()
                                .filter_map(Result::ok),
                        );
                    }
                }
                Some(titles) if !titles.is_empty() => {
                    let qs = vec!["?"; titles.len()].join(",");
                    let sql = format!(
                        "SELECT {CARD_COLUMNS} FROM (SELECT c.rowid AS r FROM cards c WHERE c.card_title IN ({qs}) AND c.name LIKE ? ESCAPE '\\' AND NOT ({key_match}) ORDER BY {rank} LIMIT ?) x \
                         JOIN cards c ON c.rowid = x.r LEFT JOIN card_info i ON i.card_title = c.card_title ORDER BY {rank}"
                    );
                    let lim = (limit - rows.len()) as i64;
                    let mut params_vec: Vec<&dyn ToSql> = Vec::with_capacity(titles.len() + 6);
                    for t in &titles {
                        params_vec.push(t);
                    }
                    params_vec.push(&pattern);
                    params_vec.push(&key);
                    params_vec.push(&hi);
                    params_vec.push(&here);
                    params_vec.push(&lim);
                    params_vec.push(&here);
                    let mut stmt = inner.db.prepare(&sql).unwrap();
                    rows.extend(
                        stmt.query_map(params_vec.as_slice(), map_card_row)
                            .unwrap()
                            .filter_map(Result::ok),
                    );
                }
                Some(_) => {}
            }
        }
        rows
    }

    pub fn add_copy(
        &self,
        list_id: i64,
        number: &str,
        rarity: &str,
        edition: &str,
        guessed_rarity: Option<&str>,
        guessed_edition: Option<&str>,
        guessed_number: Option<&str>,
    ) -> i64 {
        let inner = self.inner.lock();
        inner
            .db
            .execute(
                "INSERT OR IGNORE INTO collections (list_id, edition) VALUES (?, ?)",
                params![list_id, edition],
            )
            .unwrap();
        inner
            .db
            .execute(
                "INSERT INTO copies (list_id, number, rarity, added_at, edition, guessed_rarity, guessed_edition, guessed_number) \
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    list_id,
                    number,
                    rarity,
                    now_iso(),
                    edition,
                    guessed_rarity,
                    guessed_edition,
                    guessed_number,
                ],
            )
            .unwrap();
        let id = inner.db.last_insert_rowid();
        self.ver.fetch_add(1, Ordering::AcqRel);
        id
    }

    pub fn owned(&self, list_id: i64, number: &str, edition: Option<&str>) -> BTreeMap<String, i64> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT rarity, COUNT(*) AS n FROM copies WHERE list_id = ? \
                 AND edition = COALESCE(?, edition) AND number = ? \
                 GROUP BY rarity ORDER BY MIN(id)",
            )
            .unwrap();
        stmt.query_map(params![list_id, edition, number], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })
        .unwrap()
        .filter_map(Result::ok)
        .collect()
    }
}
