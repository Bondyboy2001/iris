use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;

use rusqlite::backup::Backup;
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;

use crate::store::{
    build_mismatch, map_card_row, map_list_row, now_iso, CardRow, ListRow, Store, StoreInner,
    CARD_COLUMNS, CUSTOM_SET_CODE,
};
use crate::wikitext::Entry;

const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS lists (
    id INTEGER PRIMARY KEY, set_code TEXT NOT NULL, region TEXT NOT NULL, language TEXT NOT NULL,
    set_name TEXT NOT NULL, page_title TEXT NOT NULL UNIQUE, fetched_at TEXT NOT NULL, printings TEXT);
CREATE TABLE IF NOT EXISTS cards (
    list_id INTEGER NOT NULL REFERENCES lists(id), number TEXT NOT NULL, position INTEGER NOT NULL,
    label TEXT NOT NULL DEFAULT '', name TEXT NOT NULL, card_title TEXT NOT NULL, rarities TEXT NOT NULL,
    PRIMARY KEY (list_id, number));
CREATE TABLE IF NOT EXISTS card_info (
    card_title TEXT PRIMARY KEY, local_names TEXT NOT NULL, image_base TEXT, name TEXT, printings TEXT);
CREATE TABLE IF NOT EXISTS image_index (card_title TEXT PRIMARY KEY, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS card_images (
    card_title TEXT NOT NULL, filename TEXT NOT NULL, url TEXT NOT NULL, position INTEGER NOT NULL,
    PRIMARY KEY (card_title, filename));
CREATE INDEX IF NOT EXISTS card_images_filename ON card_images(filename);
CREATE INDEX IF NOT EXISTS cards_title ON cards(card_title);
CREATE INDEX IF NOT EXISTS cards_key ON cards(UPPER(REPLACE(number, '-', '')));
CREATE INDEX IF NOT EXISTS cards_tail ON cards(UPPER(SUBSTR(number, INSTR(number, '-') + 1)));
CREATE INDEX IF NOT EXISTS cards_order ON cards(list_id, position);
CREATE INDEX IF NOT EXISTS card_images_order ON card_images(card_title, position, filename, url);
CREATE INDEX IF NOT EXISTS lists_code_language ON lists(set_code, language);
CREATE TABLE IF NOT EXISTS copies (
    id INTEGER PRIMARY KEY AUTOINCREMENT, list_id INTEGER NOT NULL, number TEXT NOT NULL,
    rarity TEXT NOT NULL, added_at TEXT NOT NULL, edition TEXT NOT NULL DEFAULT 'unlimited',
    front_photo TEXT, back_photo TEXT, guessed_rarity TEXT, guessed_edition TEXT,
    guessed_number TEXT, read_checked INTEGER NOT NULL DEFAULT 0,
    photo_read TEXT, photo_read_at TEXT, photo_read_number TEXT, photo_read_edition TEXT,
    condition TEXT, guessed_condition TEXT, grade_info TEXT);
CREATE INDEX IF NOT EXISTS copies_card ON copies(list_id, number);
CREATE INDEX IF NOT EXISTS copies_collection ON copies(list_id, edition, number, rarity);
CREATE TABLE IF NOT EXISTS collections (
    list_id INTEGER NOT NULL, edition TEXT NOT NULL, PRIMARY KEY (list_id, edition));
CREATE TABLE IF NOT EXISTS galleries_read (list_id INTEGER PRIMARY KEY REFERENCES lists(id), fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS set_codes (code TEXT PRIMARY KEY, set_names TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS set_code_na (code TEXT PRIMARY KEY, has_na INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS set_covers (
    list_id INTEGER PRIMARY KEY REFERENCES lists(id), filename TEXT, url TEXT, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ebay_listings (
    copy_id INTEGER PRIMARY KEY, sku TEXT NOT NULL, status TEXT NOT NULL, price REAL, currency TEXT,
    offer_id TEXT, listing_id TEXT, images TEXT, error TEXT, auto INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS list_totals (list_id INTEGER PRIMARY KEY, total INTEGER NOT NULL,
    total_shiny INTEGER NOT NULL);
";

#[derive(Debug, Clone, Serialize)]
pub struct CopyDetail {
    pub id: i64,
    pub list_id: i64,
    pub number: String,
    pub rarity: String,
    pub added_at: String,
    pub edition: String,
    pub front_photo: Option<String>,
    pub back_photo: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EbayListingRow {
    pub copy_id: i64,
    pub sku: String,
    pub status: String,
    pub price: Option<f64>,
    pub currency: Option<String>,
    pub offer_id: Option<String>,
    pub listing_id: Option<String>,
    pub images: Vec<String>,
    pub error: Option<String>,
    pub auto: bool,
    pub updated_at: String,
}

const EBAY_LISTING_SELECT: &str = "SELECT copy_id, sku, status, price, currency, offer_id, listing_id, images, error, auto, updated_at FROM ebay_listings";

fn map_ebay_listing(r: &rusqlite::Row<'_>) -> rusqlite::Result<EbayListingRow> {
    let raw_imgs: Option<String> = r.get(7)?;
    Ok(EbayListingRow {
        copy_id: r.get(0)?,
        sku: r.get(1)?,
        status: r.get(2)?,
        price: r.get(3)?,
        currency: r.get(4)?,
        offer_id: r.get(5)?,
        listing_id: r.get(6)?,
        images: raw_imgs
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default(),
        error: r.get(8)?,
        auto: r.get::<_, i64>(9)? != 0,
        updated_at: r.get(10)?,
    })
}

const SALE_CANDIDATE_SELECT: &str = "SELECT p.id, p.list_id, p.number, p.rarity, p.edition, p.added_at, p.front_photo, p.back_photo, \
     COALESCE(NULLIF(i.name, ''), c.name) AS name, \
     c.rarities AS card_rarities, l.set_code, l.set_name, l.language \
     FROM copies p JOIN lists l ON l.id = p.list_id \
     LEFT JOIN cards c ON c.list_id = p.list_id AND c.number = p.number \
     LEFT JOIN card_info i ON i.card_title = c.card_title";

fn map_sale_candidate(r: &rusqlite::Row<'_>) -> rusqlite::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "id": r.get::<_, i64>(0)?,
        "list_id": r.get::<_, i64>(1)?,
        "number": r.get::<_, String>(2)?,
        "rarity": r.get::<_, String>(3)?,
        "edition": r.get::<_, String>(4)?,
        "added_at": r.get::<_, String>(5)?,
        "front_photo": r.get::<_, Option<String>>(6)?,
        "back_photo": r.get::<_, Option<String>>(7)?,
        "name": r.get::<_, Option<String>>(8)?,
        "card_rarities": r.get::<_, Option<String>>(9)?,
        "set_code": r.get::<_, String>(10)?,
        "set_name": r.get::<_, String>(11)?,
        "language": r.get::<_, String>(12)?,
    }))
}

fn forget_answers(inner: &mut StoreInner) {
    inner.image_names.clear();
    inner.saved_names.clear();
    inner.cards_cache.clear();
    inner.lwc = None;
    inner.lwc_all = None;
    inner.totals.clear();
    inner.totals_all = false;
    inner.firsts_map.clear();
    inner.firsts_all = false;
    inner.codes_cache = None;
    inner.names_blob = None;
    inner.name_titles.clear();
}

impl Store {
    pub fn ensure_schema(&self) -> rusqlite::Result<()> {
        let inner = self.inner.lock();
        inner.db.execute_batch(SCHEMA_SQL)?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Option<String> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row("SELECT value FROM meta WHERE key = ?", [key], |r| r.get(0))
            .optional()
            .unwrap()
    }

    pub fn set_meta(&self, key: &str, value: &str) {
        let inner = self.inner.lock();
        let _ = inner.db.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            params![key, value],
        );
    }

    pub fn delete_meta(&self, key: &str) {
        let inner = self.inner.lock();
        let _ = inner.db.execute("DELETE FROM meta WHERE key = ?", [key]);
    }

    pub fn copy_count(&self) -> i64 {
        let inner = self.inner.lock();
        inner
            .db
            .query_row("SELECT COUNT(*) FROM copies", [], |r| r.get(0))
            .unwrap_or(0)
    }

    pub fn copies_state(&self) -> String {
        let inner = self.inner.lock();
        let (cnt, max_id, sum_id, coll_cnt): (i64, i64, i64, i64) = inner
            .db
            .query_row(
                "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(SUM(id), 0), \
                 (SELECT COUNT(*) FROM collections) FROM copies",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap_or((0, 0, 0, 0));
        format!("{cnt}:{max_id}:{sum_id}:{coll_cnt}")
    }

    pub fn all_photos(&self) -> Vec<(i64, String, String)> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT id, front_photo, back_photo FROM copies ORDER BY id")
            .unwrap();
        let mut out = Vec::new();
        for (id, fp, bp) in stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })
            .unwrap()
            .flatten()
        {
            if let Some(f) = fp {
                out.push((id, "front".to_string(), f));
            }
            if let Some(b) = bp {
                out.push((id, "back".to_string(), b));
            }
        }
        out
    }

    pub fn backup(&self, dest: &Path) -> rusqlite::Result<()> {
        let inner = self.inner.lock();
        let mut target = Connection::open(dest)?;
        let bk = Backup::new(&inner.db, &mut target)?;
        bk.run_to_completion(100, Duration::from_millis(5), None)?;
        Ok(())
    }

    pub fn restore(&self, source: &Path) -> rusqlite::Result<()> {
        let mut inner = self.inner.lock();
        {
            let src = Connection::open(source)?;
            let bk = Backup::new(&src, &mut inner.db)?;
            bk.run_to_completion(100, Duration::from_millis(5), None)?;
        }
        inner.db.execute_batch(SCHEMA_SQL)?;
        forget_answers(&mut inner);
        *self.covers_set.write() = None;
        self.ver.fetch_add(1, Ordering::AcqRel);
        self.catalog_ver.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub fn get_copy(&self, copy_id: i64) -> Option<CopyDetail> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row(
                "SELECT id, list_id, number, rarity, added_at, edition, front_photo, back_photo \
                 FROM copies WHERE id = ?",
                [copy_id],
                |r| {
                    Ok(CopyDetail {
                        id: r.get(0)?,
                        list_id: r.get(1)?,
                        number: r.get(2)?,
                        rarity: r.get(3)?,
                        added_at: r.get(4)?,
                        edition: r.get(5)?,
                        front_photo: r.get(6)?,
                        back_photo: r.get(7)?,
                    })
                },
            )
            .optional()
            .unwrap()
    }

    pub fn copy_photos_rows(
        &self,
        list_id: i64,
        number: &str,
        edition: Option<&str>,
    ) -> Vec<(serde_json::Map<String, serde_json::Value>, Option<EbayListingRow>)> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT p.id, p.rarity, p.edition, p.added_at, p.front_photo, p.back_photo, \
                        p.read_checked, p.guessed_rarity, p.guessed_edition, p.guessed_number, \
                        p.photo_read, p.photo_read_number, p.photo_read_edition, \
                        e.copy_id, e.sku, e.status, e.price, e.currency, e.offer_id, e.listing_id, \
                        e.images, e.error, e.auto, e.updated_at \
                 FROM copies p \
                 LEFT JOIN ebay_listings e ON e.copy_id = p.id \
                 WHERE p.list_id = ? AND p.number = ? AND p.edition = COALESCE(?, p.edition) \
                 ORDER BY p.id DESC",
            )
            .unwrap();
        stmt.query_map(params![list_id, number, edition], |r| {
            let id: i64 = r.get(0)?;
            let rarity: String = r.get(1)?;
            let ed: String = r.get(2)?;
            let added_at: String = r.get(3)?;
            let fp: Option<String> = r.get(4)?;
            let bp: Option<String> = r.get(5)?;
            let read_checked: i64 = r.get(6)?;
            let read = if read_checked == 0 {
                build_mismatch(
                    number,
                    &rarity,
                    &ed,
                    fp.as_deref(),
                    r.get(7)?,
                    r.get(8)?,
                    r.get(9)?,
                    r.get(10)?,
                    r.get(11)?,
                    r.get(12)?,
                )
            } else {
                None
            };
            let ebay_copy_id: Option<i64> = r.get(13)?;
            let ebay = match ebay_copy_id {
                Some(copy_id) => {
                    let raw_imgs: Option<String> = r.get(20)?;
                    Some(EbayListingRow {
                        copy_id,
                        sku: r.get(14)?,
                        status: r.get(15)?,
                        price: r.get(16)?,
                        currency: r.get(17)?,
                        offer_id: r.get(18)?,
                        listing_id: r.get(19)?,
                        images: raw_imgs
                            .and_then(|s| serde_json::from_str(&s).ok())
                            .unwrap_or_default(),
                        error: r.get(21)?,
                        auto: r.get::<_, i64>(22)? != 0,
                        updated_at: r.get(23)?,
                    })
                }
                None => None,
            };
            let mut m = serde_json::Map::new();
            m.insert("id".into(), id.into());
            m.insert("rarity".into(), rarity.into());
            m.insert("edition".into(), ed.into());
            m.insert("added_at".into(), added_at.into());
            m.insert("front_photo".into(), fp.into());
            m.insert("back_photo".into(), bp.into());
            m.insert(
                "read".into(),
                read.map(serde_json::Value::Object)
                    .unwrap_or(serde_json::Value::Null),
            );
            Ok((m, ebay))
        })
        .unwrap()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn remove_by_id(
        &self,
        copy_id: i64,
        list_id: i64,
        number: &str,
    ) -> Option<serde_json::Value> {
        let inner = self.inner.lock();
        let taken = inner
            .db
            .query_row(
                "DELETE FROM copies WHERE id = ? AND list_id = ? AND number = ? \
                 RETURNING id, list_id, number, rarity, added_at, edition, front_photo, back_photo",
                params![copy_id, list_id, number],
                |r| {
                    Ok(serde_json::json!({
                        "id": r.get::<_, i64>(0)?,
                        "list_id": r.get::<_, i64>(1)?,
                        "number": r.get::<_, String>(2)?,
                        "rarity": r.get::<_, String>(3)?,
                        "added_at": r.get::<_, String>(4)?,
                        "edition": r.get::<_, String>(5)?,
                        "front_photo": r.get::<_, Option<String>>(6)?,
                        "back_photo": r.get::<_, Option<String>>(7)?,
                    }))
                },
            )
            .optional()
            .unwrap();
        if taken.is_some() {
            self.ver.fetch_add(1, Ordering::AcqRel);
        }
        taken
    }

    pub fn remove_one(
        &self,
        list_id: i64,
        number: &str,
        rarity: &str,
        edition: Option<&str>,
    ) -> Option<serde_json::Value> {
        let inner = self.inner.lock();
        let taken = inner
            .db
            .query_row(
                "DELETE FROM copies WHERE id = ( \
                    SELECT id FROM copies WHERE list_id = ? AND number = ? AND rarity = ? \
                    AND edition = COALESCE(?, edition) ORDER BY id DESC LIMIT 1) \
                 RETURNING id, list_id, number, rarity, added_at, edition, front_photo, back_photo",
                params![list_id, number, rarity, edition],
                |r| {
                    Ok(serde_json::json!({
                        "id": r.get::<_, i64>(0)?,
                        "list_id": r.get::<_, i64>(1)?,
                        "number": r.get::<_, String>(2)?,
                        "rarity": r.get::<_, String>(3)?,
                        "added_at": r.get::<_, String>(4)?,
                        "edition": r.get::<_, String>(5)?,
                        "front_photo": r.get::<_, Option<String>>(6)?,
                        "back_photo": r.get::<_, Option<String>>(7)?,
                    }))
                },
            )
            .optional()
            .unwrap();
        self.ver.fetch_add(1, Ordering::AcqRel);
        taken
    }

    pub fn update_copy(
        &self,
        copy_id: i64,
        rarity: &str,
        edition: &str,
        list_id: Option<i64>,
        number: Option<&str>,
    ) {
        let inner = self.inner.lock();
        let Some((old_lid, old_num)): Option<(i64, String)> = inner
            .db
            .query_row(
                "SELECT list_id, number FROM copies WHERE id = ?",
                [copy_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .unwrap()
        else {
            return;
        };
        let lid = list_id.unwrap_or(old_lid);
        let num = number.unwrap_or(&old_num);
        let _ = inner.db.execute(
            "INSERT OR IGNORE INTO collections (list_id, edition) VALUES (?, ?)",
            params![lid, edition],
        );
        let _ = inner.db.execute(
            "UPDATE copies SET list_id = ?, number = ?, rarity = ?, edition = ? WHERE id = ?",
            params![lid, num, rarity, edition, copy_id],
        );
        self.ver.fetch_add(1, Ordering::AcqRel);
    }

    pub fn set_copy_photo(&self, copy_id: i64, side: &str, filename: Option<&str>) -> Option<String> {
        let col = match side {
            "front" => "front_photo",
            "back" => "back_photo",
            _ => return None,
        };
        let inner = self.inner.lock();
        let prev: Option<Option<String>> = inner
            .db
            .query_row(&format!("SELECT {col} FROM copies WHERE id = ?"), [copy_id], |r| r.get(0))
            .optional()
            .unwrap();
        let prev = prev?;
        inner
            .db
            .execute(
                &format!("UPDATE copies SET {col} = ? WHERE id = ?"),
                params![filename, copy_id],
            )
            .unwrap();
        self.ver.fetch_add(1, Ordering::AcqRel);
        prev
    }

    pub fn check_read(&self, copy_id: i64) {
        let inner = self.inner.lock();
        let _ = inner
            .db
            .execute("UPDATE copies SET read_checked = 1 WHERE id = ?", [copy_id]);
        self.ver.fetch_add(1, Ordering::AcqRel);
    }

    /// Records a fresh AI photo read (number, rarity, edition) for mismatch reporting without
    /// modifying the copy's saved number, rarity, or edition.
    /// Returns `true` if the AI disagrees with the saved copy and it is an active mismatch.
    #[cfg(test)]
    pub fn save_photo_check(
        &self,
        copy_id: i64,
        front_photo: &str,
        read_number: Option<&str>,
        read_rarity: Option<&str>,
        read_edition: Option<&str>,
    ) -> bool {
        let inner = self.inner.lock();
        let row: Option<(
            String,
            String,
            String,
            Option<String>,
            i64,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        )> = inner
            .db
            .query_row(
                "SELECT number, rarity, edition, front_photo, read_checked, \
                        guessed_rarity, guessed_edition, guessed_number, \
                        photo_read, photo_read_number, photo_read_edition \
                 FROM copies WHERE id = ?",
                [copy_id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                    ))
                },
            )
            .optional()
            .unwrap();
        let Some((number, rarity, edition, fp, prev_checked, gr, ge, gn, pr, prn, pre)) = row else {
            return false;
        };
        let prev_mismatch = build_mismatch(
            &number,
            &rarity,
            &edition,
            fp.as_deref(),
            gr,
            ge,
            gn,
            pr,
            prn,
            pre,
        );
        let new_mismatch = build_mismatch(
            &number,
            &rarity,
            &edition,
            Some(front_photo),
            read_rarity.map(String::from),
            read_edition.map(String::from),
            read_number.map(String::from),
            Some(front_photo.to_string()),
            read_number.map(String::from),
            read_edition.map(String::from),
        );
        let keep_checked =
            prev_checked != 0 && new_mismatch.is_some() && new_mismatch == prev_mismatch;
        let next_checked: i64 = if keep_checked { 1 } else { 0 };
        let now = now_iso();
        let _ = inner.db.execute(
            "UPDATE copies SET guessed_number = ?, guessed_rarity = ?, guessed_edition = ?, \
                               photo_read = ?, photo_read_at = ?, photo_read_number = ?, \
                               photo_read_edition = ?, read_checked = ? \
             WHERE id = ?",
            params![
                read_number,
                read_rarity,
                read_edition,
                front_photo,
                now,
                read_number,
                read_edition,
                next_checked,
                copy_id,
            ],
        );
        self.ver.fetch_add(1, Ordering::AcqRel);
        !keep_checked && new_mismatch.is_some()
    }

    pub fn save_photo_checks_batch(
        &self,
        items: &[(i64, String, Option<String>, Option<String>, Option<String>)],
    ) -> usize {
        if items.is_empty() {
            return 0;
        }
        let mut inner = self.inner.lock();
        let Ok(tx) = inner.db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate) else {
            return 0;
        };
        let now = now_iso();
        let mut mismatches = 0usize;
        for (copy_id, front_photo, read_number, read_rarity, read_edition) in items {
            let row: Option<(
                String,
                String,
                String,
                Option<String>,
                i64,
                Option<String>,
                Option<String>,
                Option<String>,
                Option<String>,
                Option<String>,
                Option<String>,
            )> = tx
                .query_row(
                    "SELECT number, rarity, edition, front_photo, read_checked, \
                            guessed_rarity, guessed_edition, guessed_number, \
                            photo_read, photo_read_number, photo_read_edition \
                     FROM copies WHERE id = ?",
                    [copy_id],
                    |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                            r.get(7)?,
                            r.get(8)?,
                            r.get(9)?,
                            r.get(10)?,
                        ))
                    },
                )
                .optional()
                .unwrap();
            let Some((number, rarity, edition, fp, prev_checked, gr, ge, gn, pr, prn, pre)) = row else {
                continue;
            };
            let prev_mismatch = build_mismatch(
                &number,
                &rarity,
                &edition,
                fp.as_deref(),
                gr,
                ge,
                gn,
                pr,
                prn,
                pre,
            );
            let new_mismatch = build_mismatch(
                &number,
                &rarity,
                &edition,
                Some(front_photo.as_str()),
                read_rarity.clone(),
                read_edition.clone(),
                read_number.clone(),
                Some(front_photo.clone()),
                read_number.clone(),
                read_edition.clone(),
            );
            let keep_checked =
                prev_checked != 0 && new_mismatch.is_some() && new_mismatch == prev_mismatch;
            let next_checked: i64 = if keep_checked { 1 } else { 0 };
            let _ = tx.execute(
                "UPDATE copies SET guessed_number = ?, guessed_rarity = ?, guessed_edition = ?, \
                                   photo_read = ?, photo_read_at = ?, photo_read_number = ?, \
                                   photo_read_edition = ?, read_checked = ? \
                 WHERE id = ?",
                params![
                    read_number.as_deref(),
                    read_rarity.as_deref(),
                    read_edition.as_deref(),
                    front_photo.as_str(),
                    now,
                    read_number.as_deref(),
                    read_edition.as_deref(),
                    next_checked,
                    copy_id,
                ],
            );
            if !keep_checked && new_mismatch.is_some() {
                mismatches += 1;
            }
        }
        let _ = tx.commit();
        self.ver.fetch_add(1, Ordering::AcqRel);
        mismatches
    }

    pub fn copies_with_front_photo(&self) -> Vec<(i64, String, Option<String>)> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT id, front_photo, back_photo FROM copies \
                 WHERE front_photo IS NOT NULL AND front_photo != '' ORDER BY id",
            )
            .unwrap();
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    pub fn ensure_custom_list(&self, language: &str) -> ListRow {
        let page_title = format!("iris:custom:{language}");
        let inner = self.inner.lock();
        if let Some(row) = inner
            .db
            .query_row("SELECT * FROM lists WHERE page_title = ?", [&page_title], map_list_row)
            .optional()
            .unwrap()
        {
            return row;
        }
        inner
            .db
            .execute(
                "INSERT INTO lists (set_code, region, language, set_name, page_title, fetched_at, printings) \
                 VALUES ('CUSTOM', '', ?, 'Custom cards', ?, ?, 'unlimited')",
                params![language, page_title, now_iso()],
            )
            .unwrap();
        let lid = inner.db.last_insert_rowid();
        self.ver.fetch_add(1, Ordering::AcqRel);
        self.catalog_ver.fetch_add(1, Ordering::AcqRel);
        inner
            .db
            .query_row("SELECT * FROM lists WHERE id = ?", [lid], map_list_row)
            .unwrap()
    }

    pub fn add_custom_card(&self, language: &str, name: &str, number: &str, rarity: &str) -> (ListRow, String, i64) {
        let lst = self.ensure_custom_list(language);
        let mut inner = self.inner.lock();
        let pos: i64 = inner
            .db
            .query_row(
                "SELECT COALESCE(MAX(position), 0) + 1 FROM cards WHERE list_id = ?",
                [lst.id],
                |r| r.get(0),
            )
            .unwrap_or(1);
        let trimmed_num = number.trim();
        let base = if trimmed_num.is_empty() {
            format!("#{pos:03}")
        } else {
            trimmed_num.to_string()
        };
        let mut card_number = base.clone();
        let mut suffix = 2;
        while inner
            .db
            .query_row(
                "SELECT 1 FROM cards WHERE list_id = ? AND number = ?",
                params![lst.id, card_number],
                |_| Ok(()),
            )
            .optional()
            .unwrap()
            .is_some()
        {
            card_number = format!("{base}-{suffix}");
            suffix += 1;
        }
        let rars_json = serde_json::to_string(&vec![rarity]).unwrap();
        inner
            .db
            .execute(
                "INSERT INTO cards (list_id, position, number, label, name, card_title, rarities) \
                 VALUES (?, ?, ?, ?, ?, '', ?)",
                params![lst.id, pos, card_number, trimmed_num, name.trim(), rars_json],
            )
            .unwrap();
        let _ = inner.db.execute(
            "INSERT OR IGNORE INTO collections (list_id, edition) VALUES (?, 'unlimited')",
            [lst.id],
        );
        let _ = inner.db.execute("DELETE FROM list_totals WHERE list_id = ?", [lst.id]);
        inner.invalidate_list(lst.id);
        inner
            .db
            .execute(
                "INSERT INTO copies (list_id, number, rarity, added_at, edition) VALUES (?, ?, ?, ?, 'unlimited')",
                params![lst.id, card_number, rarity, now_iso()],
            )
            .unwrap();
        let copy_id = inner.db.last_insert_rowid();
        self.ver.fetch_add(1, Ordering::AcqRel);
        self.catalog_ver.fetch_add(1, Ordering::AcqRel);
        (lst, card_number, copy_id)
    }

    pub fn image_url(&self, filename: &str) -> Option<String> {
        let inner = self.inner.lock();
        if let Some(u) = inner
            .db
            .query_row(
                "SELECT url FROM card_images WHERE filename = ? LIMIT 1",
                [filename],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .unwrap()
        {
            return Some(u);
        }
        inner
            .db
            .query_row(
                "SELECT url FROM set_covers WHERE filename = ? LIMIT 1",
                [filename],
                |r| r.get::<_, Option<String>>(0),
            )
            .optional()
            .unwrap()
            .flatten()
    }

    pub fn is_cover(&self, filename: &str) -> bool {
        if let Some(ref set) = *self.covers_set.read() {
            return set.contains(filename);
        }
        let set: HashSet<String> = {
            let inner = self.inner.lock();
            let mut stmt = inner
                .db
                .prepare("SELECT filename FROM set_covers WHERE filename IS NOT NULL")
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .filter_map(Result::ok)
                .collect()
        };
        let found = set.contains(filename);
        *self.covers_set.write() = Some(set);
        found
    }

    pub fn has_set_cover(&self, list_id: i64) -> bool {
        let inner = self.inner.lock();
        inner
            .db
            .query_row("SELECT 1 FROM set_covers WHERE list_id = ?", [list_id], |_| Ok(()))
            .optional()
            .unwrap()
            .is_some()
    }

    pub fn set_cover(&self, list_id: i64, filename: Option<&str>, url: Option<&str>) {
        let inner = self.inner.lock();
        let _ = inner.db.execute(
            "INSERT OR REPLACE INTO set_covers (list_id, filename, url, fetched_at) VALUES (?, ?, ?, ?)",
            params![list_id, filename, url, now_iso()],
        );
        drop(inner);
        *self.covers_set.write() = None;
        self.ver.fetch_add(1, Ordering::AcqRel);
    }

    pub fn numbers_by_tail(&self, tail: &str) -> Vec<CardRow> {
        let key = tail.to_ascii_uppercase();
        let inner = self.inner.lock();
        let sql = format!(
            "SELECT {CARD_COLUMNS} FROM cards c LEFT JOIN card_info i ON i.card_title = c.card_title \
             WHERE UPPER(SUBSTR(c.number, INSTR(c.number, '-') + 1)) = ? \
             ORDER BY c.list_id IN (SELECT list_id FROM collections) DESC, c.list_id, c.position"
        );
        let mut stmt = inner.db.prepare(&sql).unwrap();
        stmt.query_map([key], map_card_row)
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn lists_for(&self, set_code: &str, language: &str) -> Vec<ListRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT * FROM lists WHERE set_code = ? AND language = ? ORDER BY id")
            .unwrap();
        stmt.query_map(params![set_code, language], map_list_row)
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn add_list(
        &self,
        set_code: &str,
        region: &str,
        language: &str,
        set_name: &str,
        page_title: &str,
        entries: &[Entry],
    ) -> i64 {
        let mut inner = self.inner.lock();
        let tx = inner.db.unchecked_transaction().unwrap();
        let existing: Option<i64> = tx
            .query_row("SELECT id FROM lists WHERE page_title = ?", [page_title], |r| r.get(0))
            .optional()
            .unwrap();
        let list_id = if let Some(id) = existing {
            tx.execute(
                "UPDATE lists SET set_code = ?, region = ?, language = ?, set_name = ?, fetched_at = ? WHERE id = ?",
                params![set_code, region, language, set_name, now_iso(), id],
            )
            .unwrap();
            tx.execute("DELETE FROM cards WHERE list_id = ?", [id]).unwrap();
            id
        } else {
            tx.execute(
                "INSERT INTO lists (set_code, region, language, set_name, page_title, fetched_at) VALUES (?, ?, ?, ?, ?, ?)",
                params![set_code, region, language, set_name, page_title, now_iso()],
            )
            .unwrap();
            tx.last_insert_rowid()
        };
        {
            let mut ins = tx
                .prepare(
                    "INSERT OR REPLACE INTO cards (list_id, number, position, name, card_title, rarities) \
                     VALUES (?, ?, ?, ?, ?, ?)",
                )
                .unwrap();
            for (pos, e) in entries.iter().enumerate() {
                let rars = serde_json::to_string(&e.rarities).unwrap();
                ins.execute(params![list_id, e.number, (pos + 1) as i64, e.name, e.card_title, rars])
                    .unwrap();
            }
        }
        tx.execute("DELETE FROM list_totals WHERE list_id = ?", [list_id]).unwrap();
        tx.commit().unwrap();
        inner.invalidate_list(list_id);
        self.ver.fetch_add(1, Ordering::AcqRel);
        self.catalog_ver.fetch_add(1, Ordering::AcqRel);
        list_id
    }

    pub fn save_set_names(&self, code: &str, names: &[String]) {
        let inner = self.inner.lock();
        let _ = inner.db.execute(
            "INSERT OR REPLACE INTO set_codes (code, set_names) VALUES (?, ?)",
            params![code, serde_json::to_string(names).unwrap()],
        );
        self.ver.fetch_add(1, Ordering::AcqRel);
        self.catalog_ver.fetch_add(1, Ordering::AcqRel);
    }

    pub fn set_names(&self, code: &str) -> Option<Vec<String>> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row("SELECT set_names FROM set_codes WHERE code = ?", [code], |r| {
                r.get::<_, String>(0)
            })
            .optional()
            .unwrap()
            .and_then(|s| serde_json::from_str(&s).ok())
    }

    pub fn editions_in(&self, list_id: i64) -> Vec<String> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT edition FROM collections WHERE list_id = ? ORDER BY edition = 'first'")
            .unwrap();
        stmt.query_map([list_id], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn ebay_listing(&self, copy_id: i64) -> Option<EbayListingRow> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row(
                &format!("{EBAY_LISTING_SELECT} WHERE copy_id = ?"),
                [copy_id],
                map_ebay_listing,
            )
            .optional()
            .unwrap()
    }

    pub fn rarity_example_inputs(&self) -> (Vec<(i64, String, String, String, String, String, String)>, HashSet<(i64, String, String)>) {
        let inner = self.inner.lock();
        let cards = {
            let mut stmt = inner
                .db
                .prepare(
                    "SELECT c.list_id, l.set_code, c.number, COALESCE(i.name, c.name), c.card_title, c.rarities, i.image_base \
                     FROM (SELECT DISTINCT list_id FROM collections) k \
                     JOIN lists l ON l.id = k.list_id \
                     JOIN cards c ON c.list_id = l.id \
                     JOIN card_info i ON i.card_title = c.card_title \
                     WHERE i.image_base IS NOT NULL \
                       AND EXISTS (SELECT 1 FROM card_images g WHERE g.card_title = c.card_title) \
                     ORDER BY l.id, c.position",
                )
                .unwrap();
            stmt.query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            })
            .unwrap()
            .filter_map(Result::ok)
            .collect()
        };
        let owned = {
            let mut stmt = inner
                .db
                .prepare("SELECT DISTINCT list_id, number, rarity FROM copies")
                .unwrap();
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .unwrap()
                .filter_map(Result::ok)
                .collect()
        };
        (cards, owned)
    }

    pub fn ebay_listings(&self, statuses: Option<&[&str]>) -> Vec<EbayListingRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(&format!("{EBAY_LISTING_SELECT} ORDER BY updated_at, copy_id"))
            .unwrap();
        stmt.query_map([], map_ebay_listing)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|row| statuses.map_or(true, |st| st.contains(&row.status.as_str())))
            .collect()
    }

    fn save_ebay_listing_locked(
        db: &Connection,
        copy_id: i64,
        status: Option<&str>,
        price: Option<f64>,
        currency: Option<&str>,
        offer_id: Option<&str>,
        listing_id: Option<&str>,
        images: Option<&[String]>,
        error: Option<Option<&str>>,
        auto: Option<bool>,
    ) {
        let tx = db.unchecked_transaction().unwrap();
        let exists: bool = tx
            .query_row("SELECT 1 FROM ebay_listings WHERE copy_id = ?", [copy_id], |_| Ok(()))
            .optional()
            .unwrap()
            .is_some();
        if !exists {
            let sku = format!("iris-{copy_id}");
            let imgs = images
                .map(|v| serde_json::to_string(v).unwrap())
                .unwrap_or_else(|| "[]".to_string());
            let _ = tx.execute(
                "INSERT INTO ebay_listings (copy_id, sku, status, price, currency, offer_id, listing_id, images, error, auto, updated_at) \
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    copy_id,
                    sku,
                    status.unwrap_or("listing"),
                    price,
                    currency,
                    offer_id,
                    listing_id,
                    imgs,
                    error.flatten(),
                    auto.unwrap_or(false) as i64,
                    now_iso()
                ],
            );
        } else {
            if let Some(s) = status {
                let _ = tx.execute("UPDATE ebay_listings SET status = ? WHERE copy_id = ?", params![s, copy_id]);
            }
            if let Some(p) = price {
                let _ = tx.execute("UPDATE ebay_listings SET price = ? WHERE copy_id = ?", params![p, copy_id]);
            }
            if let Some(c) = currency {
                let _ = tx.execute("UPDATE ebay_listings SET currency = ? WHERE copy_id = ?", params![c, copy_id]);
            }
            if let Some(o) = offer_id {
                let _ = tx.execute("UPDATE ebay_listings SET offer_id = ? WHERE copy_id = ?", params![o, copy_id]);
            }
            if let Some(l) = listing_id {
                let _ = tx.execute("UPDATE ebay_listings SET listing_id = ? WHERE copy_id = ?", params![l, copy_id]);
            }
            if let Some(imgs) = images {
                let _ = tx.execute(
                    "UPDATE ebay_listings SET images = ? WHERE copy_id = ?",
                    params![serde_json::to_string(imgs).unwrap(), copy_id],
                );
            }
            if let Some(e) = error {
                let _ = tx.execute("UPDATE ebay_listings SET error = ? WHERE copy_id = ?", params![e, copy_id]);
            }
            if let Some(a) = auto {
                let _ = tx.execute("UPDATE ebay_listings SET auto = ? WHERE copy_id = ?", params![a as i64, copy_id]);
            }
            let _ = tx.execute("UPDATE ebay_listings SET updated_at = ? WHERE copy_id = ?", params![now_iso(), copy_id]);
        }
        tx.commit().unwrap();
    }

    pub fn save_ebay_listing(
        &self,
        copy_id: i64,
        status: Option<&str>,
        price: Option<f64>,
        currency: Option<&str>,
        offer_id: Option<&str>,
        listing_id: Option<&str>,
        images: Option<&[String]>,
        error: Option<Option<&str>>,
        auto: Option<bool>,
    ) -> Option<EbayListingRow> {
        {
            let inner = self.inner.lock();
            Self::save_ebay_listing_locked(
                &inner.db, copy_id, status, price, currency, offer_id, listing_id, images, error,
                auto,
            );
        }
        self.ebay_listing(copy_id)
    }

    pub fn claim_ebay_listing(&self, copy_id: i64, auto: bool) -> bool {
        let inner = self.inner.lock();
        let cur: Option<String> = inner
            .db
            .query_row("SELECT status FROM ebay_listings WHERE copy_id = ?", [copy_id], |r| r.get(0))
            .optional()
            .unwrap();
        if let Some(s) = cur {
            if matches!(s.as_str(), "listing" | "listed" | "sold") {
                return false;
            }
        }
        Self::save_ebay_listing_locked(
            &inner.db,
            copy_id,
            Some("listing"),
            None,
            None,
            None,
            None,
            None,
            Some(None),
            Some(auto),
        );
        true
    }

    pub fn sale_candidates(&self) -> Vec<serde_json::Value> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(&format!("{SALE_CANDIDATE_SELECT} WHERE l.set_code != '{CUSTOM_SET_CODE}' ORDER BY p.id"))
            .unwrap();
        stmt.query_map([], map_sale_candidate)
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn sale_candidate(&self, copy_id: i64) -> Option<serde_json::Value> {
        let inner = self.inner.lock();
        inner
            .db
            .query_row(
                &format!("{SALE_CANDIDATE_SELECT} WHERE p.id = ?"),
                [copy_id],
                map_sale_candidate,
            )
            .optional()
            .unwrap()
    }

    pub fn known_card_numbers(&self) -> Vec<String> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT DISTINCT number FROM cards WHERE card_title != ''")
            .unwrap();
        stmt.query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    /// The card title of a known card number.
    pub fn title_of(&self, number: &str) -> Option<String> {
        let inner = self.inner.lock();
        let key = number.to_ascii_uppercase().replace('-', "");
        inner
            .db
            .query_row(
                "SELECT card_title FROM cards WHERE UPPER(REPLACE(number, '-', '')) = ? LIMIT 1",
                [key],
                |r| r.get(0),
            )
            .ok()
    }

    /// Distinct rarity codes known for a card number in the local catalog.
    pub fn rarities_of(&self, number: &str) -> Vec<String> {
        let inner = self.inner.lock();
        let key = number.to_ascii_uppercase().replace('-', "");
        let mut stmt = inner
            .db
            .prepare(
                "SELECT DISTINCT j.value FROM cards c, json_each(c.rarities) j \
                 WHERE UPPER(REPLACE(c.number, '-', '')) = ?",
            )
            .unwrap();
        stmt.query_map([key], |r| r.get::<_, String>(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    /// Every known card number (custom cards aside) of the cards with these titles.
    pub fn numbers_for_titles(&self, titles: &[String]) -> Vec<String> {
        if titles.is_empty() {
            return Vec::new();
        }
        let inner = self.inner.lock();
        let marks = vec!["?"; titles.len()].join(",");
        let sql = format!(
            "SELECT DISTINCT c.number FROM cards c JOIN lists l ON l.id = c.list_id \
             WHERE l.set_code != 'CUSTOM' AND c.card_title IN ({marks})"
        );
        let mut stmt = inner.db.prepare(&sql).unwrap();
        stmt.query_map(rusqlite::params_from_iter(titles), |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn owned_set_codes(&self) -> HashSet<String> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT DISTINCT l.set_code FROM copies c JOIN lists l ON l.id = c.list_id")
            .unwrap();
        stmt.query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    /// Labelled front photos with their card's listed rarities, for online rarity head training.
    pub fn rarity_training_rows(&self) -> Vec<RarityTrainingRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT cp.front_photo, COALESCE(c.card_title, cp.number), cp.rarity, COALESCE(c.rarities, '[]') \
                 FROM copies cp \
                 LEFT JOIN cards c ON c.list_id = cp.list_id AND c.number = cp.number \
                 WHERE cp.front_photo IS NOT NULL AND cp.front_photo != '' \
                   AND cp.rarity != '' AND cp.rarity != 'Unknown' \
                 ORDER BY cp.id",
            )
            .unwrap();
        stmt.query_map([], |r| {
            let photo: String = r.get(0)?;
            let card_key: String = r.get(1)?;
            let rarity: String = r.get(2)?;
            let rarities_json: String = r.get(3)?;
            let listed: Vec<String> = serde_json::from_str(&rarities_json).unwrap_or_default();
            Ok(RarityTrainingRow { photo, card_key, rarity, listed })
        })
        .unwrap()
        .filter_map(Result::ok)
        .collect()
    }

    /// Every `(card_title, filename)` pair recorded in `card_images`.
    pub fn card_image_files(&self) -> Vec<(String, String)> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare("SELECT card_title, filename FROM card_images ORDER BY card_title, position")
            .unwrap();
        stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .unwrap()
            .filter_map(Result::ok)
            .collect()
    }

    /// All copies with a saved front photo, joined with catalog rarities and set edition flags, for production `eval`.
    pub fn eval_rows(&self) -> Vec<EvalRow> {
        let inner = self.inner.lock();
        let mut stmt = inner
            .db
            .prepare(
                "SELECT cp.id, cp.number, cp.rarity, cp.edition, \
                        cp.front_photo, COALESCE(c.rarities, '[]'), \
                        COALESCE(l.printings, ''), COALESCE(l.language, 'en') \
                 FROM copies cp \
                 LEFT JOIN cards c ON c.list_id = cp.list_id AND c.number = cp.number \
                 LEFT JOIN lists l ON l.id = cp.list_id \
                 WHERE cp.front_photo IS NOT NULL AND cp.front_photo != '' \
                   AND COALESCE(l.set_code, '') != 'CUSTOM' \
                 ORDER BY cp.id",
            )
            .unwrap();
        stmt.query_map([], |r| {
            let rarities_json: String = r.get(5)?;
            let listed: Vec<String> = serde_json::from_str(&rarities_json).unwrap_or_default();
            let printings: String = r.get(6)?;
            let language: String = r.get(7)?;
            let two_editions = match printings.as_str() {
                "" | "unknown" | "unmarked" => crate::numbers::has_editions(&language),
                p => p.split(',').any(|s| s == "first") && p.split(',').any(|s| s == "unlimited"),
            };
            Ok(EvalRow {
                copy_id: r.get(0)?,
                number: r.get(1)?,
                rarity: r.get(2)?,
                edition: r.get(3)?,
                front_photo: r.get(4)?,
                listed_rarities: listed,
                two_editions,
            })
        })
        .unwrap()
        .filter_map(Result::ok)
        .collect()
    }
}

#[derive(Debug, Clone)]
pub struct EvalRow {
    pub copy_id: i64,
    pub number: String,
    pub rarity: String,
    pub edition: String,
    pub front_photo: String,
    pub listed_rarities: Vec<String>,
    pub two_editions: bool,
}

#[derive(Debug, Clone)]
pub struct RarityTrainingRow {
    pub photo: String,
    pub card_key: String,
    pub rarity: String,
    pub listed: Vec<String>,
}
