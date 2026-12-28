use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;

use crate::numbers::{region_codes, region_language};
use crate::rarities::{merged, rarity_code};

#[derive(Debug, Clone)]
pub struct Entry {
    pub number: String,
    pub name: String,
    pub card_title: String,
    pub rarities: Vec<String>,
}

fn block_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)\{\{Set list\|(.*?)\n\}\}").unwrap())
}

fn link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]").unwrap())
}

fn set_img_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:File:|Image:)?([^;|\[\]\n]+?\.(?:png|jpg|jpeg|webp))").unwrap()
    })
}

fn parse_rarities_field(text: &str) -> Vec<String> {
    text.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(rarity_code)
        .collect()
}

fn parse_row(line: &str) -> Vec<&str> {
    let body = line.split_once("//").map(|(a, _)| a).unwrap_or(line);
    body.split(';').map(|p| p.trim()).collect()
}

pub fn parse_set_list(text: &str) -> Vec<Entry> {
    let block_re = block_re();
    let link_re = link_re();
    let mut order: Vec<String> = Vec::new();
    let mut entries: HashMap<String, Entry> = HashMap::new();
    for cap in block_re.captures_iter(text) {
        let block = &cap[1];
        let (header, body) = block.split_once('\n').unwrap_or((block, ""));
        let mut default_rars = Vec::new();
        for p in header.split('|') {
            if let Some((k, v)) = p.split_once('=') {
                if k == "rarities" {
                    default_rars = parse_rarities_field(v);
                }
            }
        }
        for line in body.lines() {
            let parts = parse_row(line);
            if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
                continue;
            }
            let rars = if parts.len() > 2 && !parts[2].is_empty() {
                parse_rarities_field(parts[2])
            } else {
                default_rars.clone()
            };
            let title = link_re.replace_all(parts[1], "$1").into_owned();
            let number = parts[0].to_string();
            if let Some(e) = entries.get_mut(&number) {
                e.rarities = merged(std::mem::take(&mut e.rarities), &rars);
            } else {
                let name = title.strip_suffix(" (card)").unwrap_or(&title).to_string();
                order.push(number.clone());
                entries.insert(
                    number.clone(),
                    Entry {
                        number,
                        name,
                        card_title: title,
                        rarities: rars,
                    },
                );
            }
        }
    }
    order.into_iter().filter_map(|k| entries.remove(&k)).collect()
}

fn extract_field(text: &str, name: &str) -> Option<String> {
    let mut lines = text.lines();
    let mut value = String::new();
    let mut found = false;
    while let Some(line) = lines.next() {
        if !found {
            if let Some(after_bar) = line.strip_prefix('|') {
                if let Some((k, v)) = after_bar.split_once('=') {
                    if k.trim() == name {
                        found = true;
                        value.push_str(v);
                    }
                }
            }
        } else if line.starts_with('|') {
            break;
        } else {
            value.push('\n');
            value.push_str(line);
        }
    }
    if found {
        Some(value.trim().to_string())
    } else {
        None
    }
}

pub fn parse_set_page(text: &str) -> Option<String> {
    let val = extract_field(text, "image")?;
    set_img_re()
        .captures(&val)
        .map(|c| c[1].trim().replace(' ', "_"))
}

pub fn set_cover_candidates(filename: &str, region: &str) -> Vec<String> {
    let (stem, ext) = match filename.rsplit_once('.') {
        Some((s, e)) => (s, e),
        None => return vec![filename.to_string()],
    };
    for r in region_codes() {
        if let Some(prefix) = stem.strip_suffix(r) {
            if !prefix.is_empty() && !prefix.ends_with(|c: char| c.is_ascii_uppercase()) && r != region {
                return vec![format!("{prefix}{region}.{ext}"), filename.to_string()];
            }
        }
    }
    vec![filename.to_string()]
}

#[derive(Debug, Clone)]
pub struct ImageMeta<'a> {
    pub filename: &'a str,
    pub set_code: &'a str,
    pub region: &'a str,
    pub rarity: &'a str,
    pub edition: Option<&'a str>,
    pub lang: Option<&'static str>,
    pub rush: bool,
    pub variant: bool,
}

pub fn is_rush_duel(set_code: &str) -> bool {
    let mut bytes = set_code.bytes().filter(|&b| b != b'/');
    let b0 = bytes.next().map(|b| b.to_ascii_uppercase());
    let b1 = bytes.next().map(|b| b.to_ascii_uppercase());
    b0 == Some(b'R') && b1 == Some(b'D') && bytes.nth(1).is_some()
}

pub fn artwork_tag(card_title: &str) -> Option<String> {
    if !card_title.ends_with(')') {
        return None;
    }
    let open = card_title.rfind('(')?;
    let inner = &card_title[open + 1..card_title.len() - 1];
    if inner.contains('(') || inner.contains(')') || inner == "card" {
        return None;
    }
    let tag: String = inner.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if tag.is_empty() { None } else { Some(tag) }
}

fn stem_has_tag(filename: &str, suffix: &str) -> bool {
    let stem = filename.rsplit_once('.').map(|(a, _)| a).unwrap_or(filename);
    stem.ends_with(suffix)
}

pub fn own_artwork<'a>(filenames: &'a [String], card_title: &str) -> Vec<&'a str> {
    let Some(tag) = artwork_tag(card_title) else {
        return filenames.iter().map(|s| s.as_str()).collect();
    };
    let suffix = format!("-{tag}");
    let filtered: Vec<&str> = filenames
        .iter()
        .map(|s| s.as_str())
        .filter(|f| stem_has_tag(f, &suffix))
        .collect();
    if filtered.is_empty() {
        filenames.iter().map(|s| s.as_str()).collect()
    } else {
        filtered
    }
}

pub fn parse_image_filename<'a>(filename: &'a str, base: &str) -> Option<ImageMeta<'a>> {
    let stem = filename.rsplit_once('.').map(|(a, _)| a).unwrap_or(filename);
    let rest = stem.strip_prefix(base)?.strip_prefix('-')?;
    let mut parts = rest.split('-');
    let set_code = parts.next()?;
    let region = parts.next()?;
    let rarity = parts.next()?;
    let lang = region_language(region)?;
    if matches!(rarity, "VG" | "OW" | "artwork") {
        return None;
    }
    let fourth = parts.next();
    let edition = fourth.filter(|p| matches!(*p, "1E" | "UE"));
    if fourth == Some("artwork") || parts.any(|p| p == "artwork") {
        return None;
    }
    let last_seg = stem.rsplit_once('-').map(|(_, b)| b).unwrap_or(stem);
    let variant = last_seg != rarity && edition != Some(last_seg);
    Some(ImageMeta {
        filename,
        set_code,
        region,
        rarity,
        edition,
        lang: Some(lang),
        rush: is_rush_duel(set_code),
        variant,
    })
}

fn edition_rank(m_edition: Option<&str>, edition: &str) -> u8 {
    let code = if edition == "first" { "1E" } else { "UE" };
    if m_edition == Some(code) {
        0
    } else if m_edition.is_none() {
        1
    } else {
        2
    }
}

fn choose_image<'a>(
    filenames: impl Iterator<Item = &'a str>,
    image_base: &str,
    set_code: &str,
    language: &str,
    rarity: Option<&str>,
    edition: &str,
) -> Option<String> {
    let rush = is_rush_duel(set_code);
    let code_owned;
    let code = if set_code.contains('/') {
        code_owned = set_code.replace('/', "");
        code_owned.as_str()
    } else {
        set_code
    };
    let mut best: Option<((u8, bool, u8, bool), &'a str)> = None;
    let mut fb_rar: [Option<&'a str>; 3] = [None; 3];
    let mut fb_any: [Option<&'a str>; 3] = [None; 3];

    for fname in filenames {
        let Some(m) = parse_image_filename(fname, image_base) else {
            continue;
        };
        if m.rush != rush {
            continue;
        }
        let ed_rank = edition_rank(m.edition, edition);
        let in_set = m.set_code == code;
        let has_rarity = rarity.map_or(true, |r| m.rarity == r);
        if best.is_none() {
            let er = ed_rank as usize;
            if has_rarity && fb_rar[er].is_none() {
                fb_rar[er] = Some(m.filename);
            }
            if fb_any[er].is_none() {
                fb_any[er] = Some(m.filename);
            }
        }
        let (tier, english) = if m.lang == Some(language) {
            let t = if in_set {
                if has_rarity { 0 } else { 1 }
            } else if has_rarity {
                3
            } else {
                4
            };
            (t, true)
        } else if rarity.is_some() && in_set && has_rarity {
            (2, m.lang == Some("en"))
        } else {
            continue;
        };
        let key = (tier, !english, ed_rank, m.variant);
        if best.map_or(true, |(bk, _)| key < bk) {
            best = Some((key, m.filename));
            if key == (0, false, 0, false) {
                break;
            }
        }
    }
    if let Some((_, fname)) = best {
        return Some(fname.to_string());
    }
    for slot in fb_rar.into_iter().chain(fb_any.into_iter()) {
        if let Some(fname) = slot {
            return Some(fname.to_string());
        }
    }
    None
}

pub fn pick_picture(
    filenames: &[String],
    card_title: &str,
    image_base: &str,
    set_code: &str,
    language: &str,
    rarity: Option<&str>,
    edition: &str,
) -> Option<String> {
    if let Some(tag) = artwork_tag(card_title) {
        let suffix = format!("-{tag}");
        if filenames.iter().any(|f| stem_has_tag(f, &suffix)) {
            return choose_image(
                filenames.iter().map(|s| s.as_str()).filter(|f| stem_has_tag(f, &suffix)),
                image_base,
                set_code,
                language,
                rarity,
                edition,
            );
        }
    }
    choose_image(
        filenames.iter().map(|s| s.as_str()),
        image_base,
        set_code,
        language,
        rarity,
        edition,
    )
}
