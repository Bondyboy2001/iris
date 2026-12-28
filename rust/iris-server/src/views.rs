use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::catalog::{editions_info, prefix_for, ShortIndex};
use crate::numbers::{
    has_editions, in_open_set, language_name, language_order, printed_code, printed_number,
    short_parts, without_region,
};
use crate::rarities::{is_plain_code, rank, rarity_name, unique_ordered, UNKNOWN_RARITY};
use crate::store::{CardRow, ListRow, Store, CUSTOM_SET_CODE};
use crate::wikitext::pick_picture;

fn shown_number(set_code: &str, region: &str, number: &str, position: i64) -> String {
    if set_code == CUSTOM_SET_CODE {
        position.to_string()
    } else {
        printed_number(number, region)
    }
}

fn shown_label(set_code: &str, label: &str) -> Option<String> {
    if set_code == CUSTOM_SET_CODE {
        Some(label.to_string())
    } else {
        None
    }
}

fn preload_for_items<'a>(
    store: &Store,
    items: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>,
) {
    let mut titles = Vec::new();
    let mut prefs = Vec::new();
    for (set_code, card_title, image_base) in items {
        if set_code == CUSTOM_SET_CODE {
            continue;
        }
        if let Some(base) = image_base.filter(|b| !b.is_empty()) {
            titles.push(card_title.to_string());
            prefs.push((card_title.to_string(), prefix_for(base, set_code)));
        }
    }
    store.preload_image_names(&titles, &prefs);
}

fn cached_picture(
    store: &Store,
    set_code: &str,
    language: &str,
    card_title: &str,
    image_base: Option<&str>,
    rarity: Option<&str>,
    edition: &str,
) -> Option<String> {
    let base = image_base.filter(|s| !s.is_empty())?;
    let pref = prefix_for(base, set_code);
    store
        .with_image_filenames(card_title, &pref, |filenames| {
            if filenames.is_empty() {
                None
            } else {
                pick_picture(filenames, card_title, base, set_code, language, rarity, edition)
            }
        })
        .flatten()
}

pub fn build_binder(store: &Store, empty: bool) -> serde_json::Value {
    let lists = store.lists_with_copies(empty);
    let covers = store.covers();
    let list_ids: Vec<i64> = lists.iter().map(|l| l.list.id).collect();
    let firsts = if empty {
        store.first_numbers(None)
    } else {
        store.first_numbers(Some(&list_ids))
    };

    let mut unique_sets: HashSet<(i64, &str, &str)> = HashSet::new();
    let mut owned_eds: HashMap<i64, Vec<String>> = HashMap::new();
    for l in &lists {
        unique_sets.insert((l.list.id, l.list.language.as_str(), l.list.set_code.as_str()));
        owned_eds
            .entry(l.list.id)
            .or_default()
            .push(l.edition.clone());
    }
    let mut code_counts: HashMap<(&str, &str), usize> = HashMap::new();
    for (_, lang, code) in unique_sets {
        *code_counts.entry((lang, code)).or_insert(0) += 1;
    }

    #[derive(Serialize)]
    struct BinderList {
        id: i64,
        edition: String,
        set_code: String,
        set_name: String,
        region: String,
        collected: i64,
        total: i64,
        collected_shiny: i64,
        total_shiny: i64,
        copies: i64,
        show_region: bool,
        code: String,
        cover: Option<String>,
        has_editions: bool,
    }

    #[derive(Serialize)]
    struct LangGroup {
        code: String,
        name: String,
        editions: bool,
        lists: Vec<BinderList>,
    }

    let mut groups: HashMap<String, LangGroup> = HashMap::new();
    for l in &lists {
        let lang = &l.list.language;
        let first = firsts.get(&l.list.id);
        let code = if let Some(f) = first {
            if l.list.set_code != CUSTOM_SET_CODE {
                printed_code(f, &l.list.region)
            } else {
                l.list.set_code.clone()
            }
        } else {
            l.list.set_code.clone()
        };
        let mut cover = covers.get(&l.list.id).and_then(|o| o.clone());
        if cover.is_none() && l.list.set_code == CUSTOM_SET_CODE {
            let photos = store.latest_photos(l.list.id, Some(&l.edition));
            if let Some(first_photo) = photos.values().next() {
                cover = Some(format!("photo:{first_photo}"));
            }
        }
        let show_region = code_counts
            .get(&(lang.as_str(), l.list.set_code.as_str()))
            .copied()
            .unwrap_or(0)
            > 1;
        let (has_ed, _, _) = editions_info(&l.list, &owned_eds[&l.list.id]);
        let group = groups.entry(lang.clone()).or_insert_with(|| LangGroup {
            code: lang.clone(),
            name: language_name(lang).to_string(),
            editions: has_editions(lang),
            lists: Vec::new(),
        });
        group.lists.push(BinderList {
            id: l.list.id,
            edition: l.edition.clone(),
            set_code: l.list.set_code.clone(),
            set_name: l.list.set_name.clone(),
            region: l.list.region.clone(),
            collected: l.collected,
            total: l.total,
            collected_shiny: l.collected_shiny,
            total_shiny: l.total_shiny,
            copies: l.copies,
            show_region,
            code,
            cover,
            has_editions: has_ed,
        });
    }
    let mut lang_list: Vec<LangGroup> = groups.into_values().collect();
    lang_list.sort_by_key(|g| language_order(&g.code));

    let recent = store.recently_added_cards(10);
    preload_for_items(
        store,
        recent
            .iter()
            .map(|r| (r.set_code.as_str(), r.card_title.as_str(), r.image_base.as_deref())),
    );

    let recently_added: Vec<serde_json::Value> = recent
        .into_iter()
        .map(|r| {
            let img = cached_picture(
                store,
                &r.set_code,
                &r.language,
                &r.card_title,
                r.image_base.as_deref(),
                Some(&r.rarity),
                &r.edition,
            )
            .or_else(|| {
                store
                    .latest_photo(r.list_id, &r.number, Some(&r.edition))
                    .map(|p| format!("photo:{p}"))
            });
            serde_json::json!({
                "list_id": r.list_id,
                "number": r.number,
                "rarity": r.rarity,
                "edition": r.edition,
                "added_at": r.added_at,
                "name": r.name,
                "short": shown_number(&r.set_code, &r.region, &r.number, r.position),
                "label": shown_label(&r.set_code, &r.label),
                "set_name": r.set_name,
                "image": img,
            })
        })
        .collect();

    serde_json::json!({
        "languages": lang_list,
        "recently_added": recently_added,
    })
}

pub fn build_cards_bytes(store: &Store) -> Vec<u8> {
    let (copies, reads) = store.all_copies_and_mismatches();
    if copies.is_empty() {
        return br#"{"cards":[]}"#.to_vec();
    }
    let lists = store.owned_lists();
    let ebay_ids: HashSet<i64> = store
        .ebay_listings(Some(&["listing", "listed", "sold"]))
        .into_iter()
        .map(|l| l.copy_id)
        .collect();

    struct RarityAcc {
        count: i64,
        has_front: bool,
        has_back: bool,
        on_ebay: bool,
        last_id: i64,
        first_photos: (Option<String>, Option<String>),
        read: Option<serde_json::Map<String, serde_json::Value>>,
    }

    struct OwnedCounts<'a>(&'a BTreeMap<String, RarityAcc>);
    impl Serialize for OwnedCounts<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeMap;
            let mut map = serializer.serialize_map(Some(self.0.len()))?;
            for (k, v) in self.0 {
                map.serialize_entry(k, &v.count)?;
            }
            map.end()
        }
    }

    let mut by_coll: HashMap<
        (i64, String),
        (HashMap<String, BTreeMap<String, RarityAcc>>, HashMap<String, String>),
    > = HashMap::new();
    for c in copies {
        let (mine, photos) = by_coll
            .entry((c.list_id, c.edition))
            .or_insert_with(|| (HashMap::new(), HashMap::new()));
        let card_map = mine.entry(c.number.clone()).or_default();
        let has_front = c.front_photo.is_some();
        let has_back = c.back_photo.is_some();
        let acc = card_map.entry(c.rarity).or_insert_with(|| RarityAcc {
            count: 0,
            has_front: false,
            has_back: false,
            on_ebay: false,
            last_id: c.id,
            first_photos: (c.front_photo.clone(), c.back_photo.clone()),
            read: None,
        });
        acc.count += 1;
        acc.last_id = c.id;
        acc.has_front |= has_front;
        acc.has_back |= has_back;
        acc.on_ebay |= ebay_ids.contains(&c.id);
        if acc.read.is_none() {
            if let Some(r) = reads.get(&c.id) {
                acc.read = Some(r.clone());
            }
        }
        if let Some(p) = c.front_photo.or(c.back_photo) {
            photos.insert(c.number, p);
        }
    }

    let cards_by_list = store.owned_cards();
    let mut seen_list = HashSet::new();
    preload_for_items(
        store,
        lists
            .iter()
            .filter(|lst| seen_list.insert(lst.id))
            .flat_map(|lst| {
                cards_by_list
                    .get(&lst.id)
                    .into_iter()
                    .flat_map(move |cards| {
                        cards.iter().map(move |card| {
                            (
                                lst.set_code.as_str(),
                                card.card_title.as_str(),
                                card.image_base.as_deref(),
                            )
                        })
                    })
            }),
    );

    #[derive(Serialize)]
    struct CardEntry<'a> {
        list_id: i64,
        edition: &'a str,
        set_name: &'a str,
        language: &'a str,
        number: &'a str,
        name: &'a str,
        short: String,
        label: Option<String>,
        owned: OwnedCounts<'a>,
        rarity: &'a str,
        count: i64,
        has_photos: bool,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        on_ebay: bool,
        read: Option<&'a serde_json::Map<String, serde_json::Value>>,
        image: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        front_photo: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        back_photo: Option<&'a str>,
    }

    #[derive(Serialize)]
    struct CardsOut<'a> {
        cards: Vec<CardEntry<'a>>,
        rarity_names: BTreeMap<&'a str, String>,
    }

    let mut out: Vec<(i64, CardEntry<'_>)> = Vec::with_capacity(lists.len() * 16);
    let mut codes: HashSet<&str> = HashSet::new();
    for lst in &lists {
        let Some((mine, photos)) = by_coll.get(&(lst.id, lst.edition.clone())) else {
            continue;
        };
        let Some(cards) = cards_by_list.get(&lst.id) else {
            continue;
        };
        for card in cards {
            let Some(got) = mine.get(&card.number) else {
                continue;
            };
            for (rar, acc) in got {
                codes.insert(rar.as_str());
                let read_ref = acc.read.as_ref();
                if let Some(m) = read_ref {
                    if let Some(serde_json::Value::String(rr)) = m.get("rarity") {
                        codes.insert(rr.as_str());
                    }
                }
                let img = cached_picture(
                    store,
                    &lst.set_code,
                    &lst.language,
                    &card.card_title,
                    card.image_base.as_deref(),
                    Some(rar),
                    &lst.edition,
                )
                .or_else(|| photos.get(&card.number).map(|p| format!("photo:{p}")));
                out.push((
                    acc.last_id,
                    CardEntry {
                        list_id: lst.id,
                        edition: &lst.edition,
                        set_name: &lst.set_name,
                        language: &lst.language,
                        number: &card.number,
                        name: &card.name,
                        short: shown_number(&lst.set_code, &lst.region, &card.number, card.position),
                        label: shown_label(&lst.set_code, &card.label),
                        owned: OwnedCounts(got),
                        rarity: rar,
                        count: acc.count,
                        has_photos: acc.has_front && acc.has_back,
                        on_ebay: acc.on_ebay,
                        read: read_ref,
                        image: img,
                        front_photo: acc.first_photos.0.as_deref(),
                        back_photo: acc.first_photos.1.as_deref(),
                    },
                ));
            }
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0));
    let cards_out: Vec<CardEntry<'_>> = out.into_iter().map(|(_, v)| v).collect();
    let mut rarity_names = BTreeMap::new();
    for c in codes {
        rarity_names.insert(c, rarity_name(c));
    }
    serde_json::to_vec(&CardsOut {
        cards: cards_out,
        rarity_names,
    })
    .unwrap()
}

pub fn build_list_body(store: &Store, lst: &ListRow, edition: &str) -> serde_json::Value {
    let (copy_rows, owned_editions) = store.copy_state(lst.id, edition);
    let mut owned: HashMap<String, BTreeMap<String, i64>> = HashMap::new();
    let mut lasts: HashMap<String, String> = HashMap::new();
    let mut photos: HashMap<String, String> = HashMap::new();
    let mut first_photos: HashMap<(String, String), (Option<String>, Option<String>)> = HashMap::new();
    let mut have: HashSet<(String, String)> = HashSet::new();
    let mut last_added: Option<serde_json::Value> = None;

    for row in copy_rows {
        *owned
            .entry(row.number.clone())
            .or_default()
            .entry(row.rarity.clone())
            .or_insert(0) += 1;
        lasts.insert(row.number.clone(), row.rarity.clone());
        first_photos
            .entry((row.number.clone(), row.rarity.clone()))
            .or_insert_with(|| (row.front_photo.clone(), row.back_photo.clone()));
        if let Some(p) = row.front_photo.or(row.back_photo) {
            photos.insert(row.number.clone(), p);
        }
        have.insert((row.number.clone(), row.rarity.clone()));
        last_added = Some(serde_json::json!({
            "list_id": row.list_id,
            "number": row.number,
            "rarity": row.rarity,
            "edition": row.edition,
            "added_at": row.added_at,
        }));
    }

    let cards = store.cards(lst.id);
    preload_for_items(
        store,
        cards
            .iter()
            .map(|c| (lst.set_code.as_str(), c.card_title.as_str(), c.image_base.as_deref())),
    );

    let mut pockets = Vec::with_capacity(cards.len());
    let mut codes: HashSet<String> = HashSet::new();
    for mine in owned.values() {
        for c in mine.keys() {
            codes.insert(c.clone());
        }
    }

    let mut total = 0i64;
    let mut total_shiny = 0i64;
    let mut collected = 0i64;
    let mut collected_shiny = 0i64;

    for card in &cards {
        let mine = owned.get(&card.number);
        let rarity = lasts
            .get(&card.number)
            .cloned()
            .or_else(|| card.rarities.first().cloned());
        let rars: Vec<String> = if card.rarities.is_empty() {
            vec![UNKNOWN_RARITY.to_string()]
        } else {
            card.rarities.clone()
        };
        for r in &rars {
            codes.insert(r.clone());
        }
        let img = cached_picture(
            store,
            &lst.set_code,
            &lst.language,
            &card.card_title,
            card.image_base.as_deref(),
            rarity.as_deref(),
            edition,
        )
        .or_else(|| photos.get(&card.number).map(|p| format!("photo:{p}")));

        let mut pocket = serde_json::Map::new();
        pocket.insert("number".into(), card.number.clone().into());
        pocket.insert(
            "short".into(),
            shown_number(&lst.set_code, &lst.region, &card.number, card.position).into(),
        );
        pocket.insert("label".into(), shown_label(&lst.set_code, &card.label).into());
        pocket.insert("name".into(), card.name.clone().into());
        pocket.insert(
            "owned".into(),
            match mine {
                Some(m) => serde_json::to_value(m).unwrap(),
                None => serde_json::json!({}),
            },
        );
        pocket.insert("rarity".into(), rarity.clone().into());
        pocket.insert("rarities".into(), serde_json::to_value(&rars).unwrap());
        pocket.insert("plain".into(), card.plain.into());
        pocket.insert("image".into(), img.into());
        if let Some(ref r) = rarity {
            if let Some((fp, bp)) = first_photos.get(&(card.number.clone(), r.clone())) {
                if let Some(f) = fp {
                    pocket.insert("front_photo".into(), f.clone().into());
                }
                if let Some(b) = bp {
                    pocket.insert("back_photo".into(), b.clone().into());
                }
            }
        }
        pockets.push(serde_json::Value::Object(pocket));

        for r in unique_ordered(&rars) {
            let is_shiny = !is_plain_code(&r);
            let got = have.contains(&(card.number.clone(), r));
            total += 1;
            if is_shiny {
                total_shiny += 1;
            }
            if got {
                collected += 1;
                if is_shiny {
                    collected_shiny += 1;
                }
            }
        }
    }

    let mut every: Vec<String> = codes
        .iter()
        .filter(|c| c.as_str() != UNKNOWN_RARITY)
        .cloned()
        .collect();
    every.sort_by_key(|c| rank(c));
    let shiny: Vec<String> = every.iter().filter(|c| !is_plain_code(c)).cloned().collect();
    let mut rarity_names = BTreeMap::new();
    for c in codes {
        rarity_names.insert(c.clone(), rarity_name(&c));
    }
    let (has_ed, ed_marked, default_ed) = editions_info(lst, &owned_editions);
    let mut list_obj = serde_json::to_value(lst).unwrap();
    if let Some(map) = list_obj.as_object_mut() {
        map.insert("language_name".into(), language_name(&lst.language).into());
        map.insert("edition".into(), edition.into());
        map.insert("has_editions".into(), has_ed.into());
        map.insert("edition_marked".into(), ed_marked.into());
        map.insert("default_edition".into(), default_ed.into());
    }
    serde_json::json!({
        "list": list_obj,
        "pockets": pockets,
        "rarity_names": rarity_names,
        "shiny_rarities": shiny,
        "all_rarities": every,
        "last_added": last_added,
        "progress": {
            "collected": collected,
            "total": total,
            "collected_shiny": collected_shiny,
            "total_shiny": total_shiny,
        },
        "pictures_pending": store.pictures_pending(lst.id),
    })
}

fn short_matches(
    store: &Store,
    lists: &[ListRow],
    letter: &str,
    digits: &str,
) -> (Vec<CardRow>, Vec<CardRow>) {
    let want: i64 = digits.parse().unwrap_or(-1);
    let mut exact = Vec::new();
    let mut starts = Vec::new();
    for lst in lists {
        let idx = ShortIndex::build(store.cards(lst.id), &lst.region);
        let wanted = idx.wanted_letter(letter).to_string();
        for (card, (got_letter, got_digits)) in idx.with_parts {
            if got_letter != wanted {
                continue;
            }
            if got_digits.parse::<i64>().unwrap_or(-2) == want {
                exact.push(card);
            } else if got_digits.starts_with(digits) {
                starts.push(card);
            }
        }
    }
    (exact, starts)
}

pub fn build_suggest(
    store: &Store,
    raw: &str,
    current_list_id: Option<i64>,
    limit: usize,
) -> Vec<serde_json::Value> {
    let q = raw.trim();
    if q.is_empty() {
        return Vec::new();
    }
    let current = current_list_id.and_then(|id| store.get_list(id));
    let mut lists: HashMap<i64, ListRow> = HashMap::new();
    if let Some(ref cur) = current {
        lists.insert(cur.id, cur.clone());
    }
    let local = current
        .as_ref()
        .and_then(|cur| in_open_set(q, &cur.set_code, true));

    let cards = if let Some((letter, digits)) = short_parts(q) {
        let Some(ref cur) = current else {
            return Vec::new();
        };
        let (mut exact, starts) = short_matches(store, std::slice::from_ref(cur), &letter, &digits);
        exact.extend(starts);
        exact
    } else if local.is_none() {
        if let Some((code, letter, digits)) = without_region(q) {
            if store.has_na_list(&code) == Some(false) {
                let mut found: Vec<ListRow> = store
                    .lists_by_code(&code)
                    .into_iter()
                    .filter(|l| l.language != "en")
                    .collect();
                if found.len() >= 2 {
                    let started_map: HashMap<i64, usize> = store
                        .started_list_ids()
                        .into_iter()
                        .enumerate()
                        .map(|(i, id)| (id, i))
                        .collect();
                    let open_id = current.as_ref().map(|c| c.id);
                    let fallback = started_map.len();
                    found.sort_by_key(|l| {
                        (
                            Some(l.id) != open_id,
                            started_map.get(&l.id).copied().unwrap_or(fallback),
                        )
                    });
                }
                for l in &found {
                    lists.insert(l.id, l.clone());
                }
                let (mut exact, starts) = short_matches(store, &found, &letter, &digits);
                exact.extend(starts);
                if exact.is_empty() {
                    store.search_cards(q, current_list_id, 2 * limit)
                } else {
                    exact
                }
            } else {
                store.search_cards(q, current_list_id, 2 * limit)
            }
        } else {
            store.search_cards(q, current_list_id, 2 * limit)
        }
    } else {
        store.search_cards(local.as_deref().unwrap_or(q), current_list_id, 2 * limit)
    };

    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut deduped: Vec<CardRow> = Vec::with_capacity(limit);
    for c in cards {
        if seen.insert((c.number.clone(), c.name.clone())) {
            deduped.push(c);
            if deduped.len() == limit {
                break;
            }
        }
    }
    let pairs: Vec<(i64, String)> = deduped
        .iter()
        .map(|c| (c.list_id, c.number.clone()))
        .collect();
    let copies = store.copies_of(&pairs);
    let missing_lists: Vec<i64> = deduped
        .iter()
        .map(|c| c.list_id)
        .filter(|id| !lists.contains_key(id))
        .collect();
    if !missing_lists.is_empty() {
        lists.extend(store.get_lists(&missing_lists));
    }
    preload_for_items(
        store,
        deduped.iter().filter_map(|c| {
            lists
                .get(&c.list_id)
                .map(|lst| (lst.set_code.as_str(), c.card_title.as_str(), c.image_base.as_deref()))
        }),
    );

    deduped
        .into_iter()
        .map(|card| {
            let lst = &lists[&card.list_id];
            let (owned_cnt, last_rar, last_ed) = copies
                .get(&(lst.id, card.number.clone()))
                .map(|(n, r, e)| (*n, Some(r.as_str()), e.as_str()))
                .unwrap_or((0, None, "unlimited"));
            let rarity = last_rar.or_else(|| card.rarities.first().map(|s| s.as_str()));
            let img = cached_picture(
                store,
                &lst.set_code,
                &lst.language,
                &card.card_title,
                card.image_base.as_deref(),
                rarity,
                last_ed,
            );
            serde_json::json!({
                "list_id": lst.id,
                "number": card.number,
                "name": card.name,
                "set_name": lst.set_name,
                "region": lst.region,
                "image": img,
                "rarities": card.rarities,
                "owned": owned_cnt,
            })
        })
        .collect()
}
