use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::numbers::{
    has_editions, in_open_set, local_parts, parse_number, region_language, short_parts,
};
use crate::rarities::{
    is_plain_code, rarity_hint, rarity_name, with_online, RarityExample, PER_RARITY, RARITIES,
};
use crate::store::{CardRow, ListRow, Store};
use crate::wikitext::{own_artwork, parse_image_filename, parse_set_list, pick_picture};
use crate::yugipedia::{Offline, Yugipedia};

pub const CHECK: &str = "Check the number printed under the artwork, on the right.";
pub const MSG_UNREADABLE: &str = "That doesn't look like a card number. It's printed under the artwork, on the right, like QCDB-JP019.";
pub const MSG_SHORT: &str = "Open a set first, or type the whole number, like QCDB-JP019.";
pub const MSG_OFFLINE: &str = "Can't look up new sets without a connection. Sets you've already opened still work.";

fn fail(msg: impl Into<String>) -> serde_json::Value {
    serde_json::json!({ "ok": false, "message": msg.into() })
}

fn not_found(number: &str) -> serde_json::Value {
    fail(format!("No card has the number {number}. {CHECK}"))
}

pub fn prefix_for(base: &str, set_code: &str) -> String {
    format!("{base}-{}-", set_code.replace('/', ""))
}

pub fn editions_info(lst: &ListRow, owned: &[String]) -> (bool, bool, &'static str) {
    let printed: Vec<&str> = match lst.printings.as_deref() {
        None | Some("unknown") | Some("unmarked") => {
            if has_editions(&lst.language) {
                vec!["unlimited", "first"]
            } else {
                vec![]
            }
        }
        Some(p) => p.split(',').filter(|s| !s.is_empty()).collect(),
    };
    let mut eds = Vec::new();
    for ed in ["unlimited", "first"] {
        if printed.contains(&ed) || owned.iter().any(|o| o == ed) {
            eds.push(ed);
        }
    }
    let default_ed = if eds.len() == 1 { eds[0] } else { "unlimited" };
    (eds.len() > 1, !eds.is_empty(), default_ed)
}

pub struct ShortIndex {
    pub with_parts: Vec<(CardRow, (String, String))>,
    pub main_letter: String,
}

impl ShortIndex {
    pub fn build(cards: Vec<CardRow>, region: &str) -> Self {
        let mut letter_counts: HashMap<String, usize> = HashMap::new();
        let mut with_parts = Vec::with_capacity(cards.len());
        for c in cards {
            if let Some(p) = local_parts(&c.number, region) {
                *letter_counts.entry(p.0.clone()).or_insert(0) += 1;
                with_parts.push((c, p));
            }
        }
        let main_letter = if letter_counts.is_empty() || letter_counts.contains_key("") {
            String::new()
        } else {
            letter_counts
                .into_iter()
                .max_by_key(|(_, cnt)| *cnt)
                .map(|(k, _)| k)
                .unwrap_or_default()
        };
        Self {
            with_parts,
            main_letter,
        }
    }

    pub fn wanted_letter<'a>(&'a self, letter: &'a str) -> &'a str {
        if letter.is_empty() {
            self.main_letter.as_str()
        } else {
            letter
        }
    }
}

pub struct Catalog {
    pub store: Arc<Store>,
    pub wiki: Arc<Yugipedia>,
}

impl Catalog {
    pub fn new(store: Arc<Store>, wiki: Arc<Yugipedia>) -> Self {
        Self { store, wiki }
    }

    pub fn lookup(&self, raw: &str, current_list_id: Option<i64>) -> serde_json::Value {
        let current = current_list_id.and_then(|id| self.store.get_list(id));
        if let Some(ref cur) = current {
            if let Some(card) = self.store.find_card(cur.id, raw.trim()) {
                return self.result(cur, &card);
            }
        }
        if let Some((letter, digits)) = short_parts(raw) {
            let Some(ref cur) = current else {
                return fail(MSG_SHORT);
            };
            let idx = ShortIndex::build(self.store.cards(cur.id), &cur.region);
            let want: i64 = digits.parse().unwrap_or(-1);
            let wanted = idx.wanted_letter(&letter);
            for (c, (gl, gd)) in &idx.with_parts {
                if gl == wanted && gd.parse::<i64>().unwrap_or(-2) == want {
                    return self.result(cur, c);
                }
            }
            let prefix = idx
                .with_parts
                .first()
                .map(|(c, (l, d))| {
                    c.number[..c.number.len().saturating_sub(l.len() + d.len())].to_string()
                })
                .unwrap_or_else(|| format!("{}-{}", cur.set_code, cur.region));
            let width = 3usize.saturating_sub(wanted.len());
            return not_found(&format!("{prefix}{wanted}{want:0width$}"));
        }

        let local = current
            .as_ref()
            .and_then(|cur| in_open_set(raw, &cur.set_code, false));

        if local.is_none() && !raw.contains('-') {
            let stripped: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
            let by_tail = self.store.numbers_by_tail(&stripped);
            let unique: HashSet<(&str, &str)> = by_tail
                .iter()
                .map(|c| (c.number.as_str(), c.name.as_str()))
                .collect();
            if unique.len() == 1 {
                let card = &by_tail[0];
                if let Some(lst) = self.store.get_list(card.list_id) {
                    return self.result(&lst, card);
                }
            }
        }

        let Some(num) = parse_number(local.as_deref().unwrap_or(raw)) else {
            return self.by_name(raw.trim(), current_list_id);
        };
        if let Some(ref cur) = current {
            if let Some(card) = self.store.find_card(cur.id, &num.text()) {
                return self.result(cur, &card);
            }
        }
        self.lookup_number(&num, current.as_ref())
    }

    fn by_name(&self, name: &str, current_list_id: Option<i64>) -> serde_json::Value {
        if name.chars().count() < 3 || name.chars().any(|c| c.is_ascii_digit()) {
            return fail(MSG_UNREADABLE);
        }
        let found = self.store.search_cards(name, current_list_id, 1);
        let Some(card) = found.first() else {
            return fail(format!(
                "No card called “{name}” in the sets Iris has. Try its number: it's under the artwork, on the right."
            ));
        };
        let Some(lst) = self.store.get_list(card.list_id) else {
            return fail(MSG_UNREADABLE);
        };
        self.result(&lst, card)
    }

    fn lookup_number(
        &self,
        num: &crate::numbers::CardNumber,
        current: Option<&ListRow>,
    ) -> serde_json::Value {
        let text = num.text();
        let langs: Vec<String> = if let Some(ref r) = num.region {
            region_language(r).map(|l| vec![l.to_string()]).unwrap_or_default()
        } else {
            let mut v = Vec::new();
            if let Some(cur) = current {
                v.push(cur.language.clone());
            }
            if !v.iter().any(|l| l == "en") {
                v.push("en".to_string());
            }
            v
        };
        for lang in &langs {
            for cached in self.store.lists_for(&num.set_code, lang) {
                if let Some(card) = self.store.find_card(cached.id, &text) {
                    return self.result(&cached, &card);
                }
            }
        }
        match self.fetch_from_wiki(num, &langs) {
            Ok(Some((lst, card))) => self.result(&lst, &card),
            Ok(None) => not_found(&text),
            Err(_) => fail(MSG_OFFLINE),
        }
    }

    fn fetch_from_wiki(
        &self,
        num: &crate::numbers::CardNumber,
        langs: &[String],
    ) -> Result<Option<(ListRow, CardRow)>, Offline> {
        let names = match self.store.set_names(&num.set_code) {
            Some(n) => n,
            None => {
                let n = self.wiki.set_names(&num.set_code, false)?;
                self.store.save_set_names(&num.set_code, &n);
                n
            }
        };
        for set_name in names {
            let pages = self.wiki.list_pages(&set_name, false)?;
            for (page_title, region) in pages {
                let Some(lang) = region_language(&region) else {
                    continue;
                };
                if !langs.iter().any(|l| l == lang) {
                    continue;
                }
                if let Some(body) = self.wiki.page_text(&page_title, false)? {
                    let entries = parse_set_list(&body);
                    if !entries.is_empty() {
                        let lid = self.store.add_list(
                            &num.set_code,
                            &region,
                            lang,
                            &set_name,
                            &page_title,
                            &entries,
                        );
                        if let (Some(lst), Some(card)) = (
                            self.store.get_list(lid),
                            self.store.find_card(lid, &num.text()),
                        ) {
                            return Ok(Some((lst, card)));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    pub fn result(&self, lst: &ListRow, card: &CardRow) -> serde_json::Value {
        let names = card.image_base.as_deref().and_then(|base| {
            let pref = prefix_for(base, &lst.set_code);
            self.store.image_filenames_for(&card.card_title, &pref)
        });
        let picture = |rarity: Option<&str>, edition: &str| -> Option<String> {
            let base = card.image_base.as_deref()?;
            let names = names.as_deref()?;
            pick_picture(
                names,
                &card.card_title,
                base,
                &lst.set_code,
                &lst.language,
                rarity,
                edition,
            )
        };
        let last = self.store.copies_of(&[(lst.id, card.number.clone())]);
        let last_entry = last.get(&(lst.id, card.number.clone()));
        let img_rar = last_entry
            .filter(|(_, r, _)| !r.is_empty())
            .map(|(_, r, _)| r.as_str())
            .or_else(|| card.rarities.first().map(|s| s.as_str()));
        let img_ed = last_entry
            .filter(|(_, _, e)| !e.is_empty())
            .map(|(_, _, e)| e.as_str())
            .unwrap_or("unlimited");
        let img = picture(img_rar, img_ed);
        let rarities: Vec<serde_json::Value> = card
            .rarities
            .iter()
            .map(|r| {
                serde_json::json!({
                    "code": r,
                    "name": rarity_name(r),
                    "hint": rarity_hint(r),
                    "image": picture(Some(r.as_str()), "unlimited"),
                    "image_first": picture(Some(r.as_str()), "first"),
                    "plain": is_plain_code(r),
                })
            })
            .collect();
        let owned = serde_json::json!({
            "unlimited": self.store.owned(lst.id, &card.number, Some("unlimited")),
            "first": self.store.owned(lst.id, &card.number, Some("first")),
        });
        let owned_editions = self.store.editions_in(lst.id);
        let (has_ed, ed_marked, default_ed) = editions_info(lst, &owned_editions);
        let mut list_val = serde_json::to_value(lst).unwrap();
        if let Some(m) = list_val.as_object_mut() {
            m.insert("has_editions".into(), has_ed.into());
            m.insert("edition_marked".into(), ed_marked.into());
            m.insert("default_edition".into(), default_ed.into());
            m.insert("editions".into(), serde_json::to_value(&owned_editions).unwrap());
        }
        let local_name = card.local_names.get(&lst.language).cloned();
        serde_json::json!({
            "ok": true,
            "list": list_val,
            "card": {
                "number": card.number,
                "name": card.name,
                "local_name": local_name,
                "card_title": card.card_title,
                "image": img,
                "rarities": rarities,
                "owned": owned,
            },
        })
    }

    pub fn rarity_guide(&self) -> serde_json::Value {
        let (cards, owned) = self.store.rarity_example_inputs();
        let titles: Vec<String> = cards.iter().map(|c| c.4.clone()).collect();
        let prefs: Vec<(String, String)> = cards
            .iter()
            .map(|c| (c.4.clone(), prefix_for(&c.6, &c.1)))
            .collect();
        self.store.preload_image_names(&titles, &prefs);

        type Rank = (bool, bool, bool, bool, bool);
        let mut best: HashMap<(String, String), (Rank, usize)> = HashMap::new();
        let mut found: HashMap<
            String,
            Vec<Option<(bool, bool, bool, bool, String, RarityExample)>>,
        > = HashMap::new();

        for (lid, set_code, number_raw, name, title, raw_rars, base) in cards {
            let rars: HashSet<String> = serde_json::from_str(&raw_rars).unwrap_or_default();
            if rars.is_empty() {
                continue;
            }
            let pref = prefix_for(&base, &set_code);
            let Some(filenames) = self.store.image_filenames_for(&title, &pref) else {
                continue;
            };
            let number_up = number_raw.to_ascii_uppercase();
            for fname in own_artwork(&filenames, &title) {
                let low = fname.to_ascii_lowercase();
                if low.contains("misprint")
                    || fname
                        .rsplit_once('.')
                        .map(|(s, _)| s)
                        .unwrap_or(fname)
                        .ends_with("-CT")
                {
                    continue;
                }
                let Some(m) = parse_image_filename(fname, &base) else {
                    continue;
                };
                if !rars.contains(m.rarity) {
                    continue;
                }
                let mine = owned.contains(&(lid, number_raw.clone(), m.rarity.to_string()));
                let plain = !m.variant;
                let scan = low.ends_with(".png");
                let english = m.lang == Some("en");
                let printing = format!("{}-{}", m.set_code, m.region).to_ascii_uppercase();
                let same_printing = number_up.starts_with(&printing);
                let rank: Rank = (!mine, !plain, !scan, !english, !same_printing);
                let key = (m.rarity.to_string(), title.clone());
                if let Some((prev_r, _)) = best.get(&key) {
                    if *prev_r <= rank {
                        continue;
                    }
                }
                let items = found.entry(m.rarity.to_string()).or_default();
                if let Some((_, prev_idx)) = best.get(&key) {
                    items[*prev_idx] = None;
                }
                let idx = items.len();
                best.insert(key, (rank, idx));
                items.push(Some((
                    mine,
                    plain,
                    scan,
                    english,
                    title.clone(),
                    RarityExample {
                        image: m.filename.to_string(),
                        name: name.clone(),
                        number: if same_printing {
                            Some(number_raw.clone())
                        } else {
                            None
                        },
                    },
                )));
            }
        }

        let mut rarities_of: HashMap<String, HashSet<String>> = HashMap::new();
        for (code, items) in &found {
            for item in items.iter().flatten() {
                rarities_of
                    .entry(item.4.clone())
                    .or_default()
                    .insert(code.clone());
            }
        }
        let mut examples_by_code: HashMap<String, Vec<RarityExample>> = HashMap::new();
        for (code, items) in found {
            let mut valid: Vec<_> = items.into_iter().flatten().collect();
            valid.sort_by_key(|t| {
                (
                    !t.0,
                    !t.1,
                    !t.2,
                    !t.3,
                    -(rarities_of.get(&t.4).map(|s| s.len()).unwrap_or(0) as isize),
                )
            });
            let mut seen_t = HashSet::new();
            let mut picked = Vec::new();
            for item in valid {
                if seen_t.insert(item.4) {
                    picked.push(item.5);
                    if picked.len() >= PER_RARITY {
                        break;
                    }
                }
            }
            examples_by_code.insert(code, picked);
        }

        let mut rows = Vec::new();
        for &(code, name, hint) in RARITIES {
            let yours_vec = examples_by_code.remove(code).unwrap_or_default();
            let yours = !yours_vec.is_empty();
            let examples = with_online(code, yours_vec);
            if hint.is_some() || !examples.is_empty() {
                rows.push(serde_json::json!({
                    "code": code,
                    "name": name,
                    "hint": hint,
                    "examples": examples,
                    "yours": yours,
                }));
            }
        }
        serde_json::json!({ "rarities": rows })
    }
}
