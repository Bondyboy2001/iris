// Two-letter codes precede one-letter prefixes so greedy strip_prefix matches the longest code.
const REGION_LANGUAGES: &[(&str, &str)] = &[
    ("JP", "ja"),
    ("EN", "en"),
    ("KR", "ko"),
    ("AE", "ae"),
    ("FR", "fr"),
    ("DE", "de"),
    ("IT", "it"),
    ("PT", "pt"),
    ("SP", "es"),
    ("SC", "zh-hans"),
    ("TC", "zh-hant"),
    ("NA", "en"),
    ("EU", "en"),
    ("AU", "en"),
    ("JA", "ja"),
    ("FC", "fr"),
    ("E", "en"),
    ("G", "de"),
    ("F", "fr"),
    ("I", "it"),
    ("S", "es"),
    ("P", "pt"),
    ("K", "ko"),
];

pub const LANGUAGES: &[(&str, &str)] = &[
    ("ja", "Japanese"),
    ("en", "English"),
    ("ko", "Korean"),
    ("ae", "Asian English"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("es", "Spanish"),
    ("zh-hans", "Simplified Chinese"),
    ("zh-hant", "Traditional Chinese"),
];

pub fn language_name(code: &str) -> &str {
    LANGUAGES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, n)| *n)
        .unwrap_or(code)
}

pub fn language_order(code: &str) -> usize {
    LANGUAGES
        .iter()
        .position(|(c, _)| *c == code)
        .unwrap_or(99)
}

pub fn has_editions(language: &str) -> bool {
    !matches!(language, "ja" | "zh-hans" | "zh-hant")
}

pub fn is_ocg_language(language: &str) -> bool {
    matches!(language, "ja" | "ko" | "ae" | "zh-hans" | "zh-hant")
}

pub fn region_codes() -> impl Iterator<Item = &'static str> {
    REGION_LANGUAGES.iter().map(|&(r, _)| r)
}

pub fn region_language(region: &str) -> Option<&'static str> {
    REGION_LANGUAGES
        .iter()
        .find(|(r, _)| r.eq_ignore_ascii_case(region))
        .map(|(_, lang)| *lang)
}

fn strip_region(s: &str) -> (Option<&'static str>, &str) {
    REGION_LANGUAGES
        .iter()
        .find_map(|&(r, _)| s.strip_prefix(r).map(|tail| (Some(r), tail)))
        .unwrap_or((None, s))
}

pub fn tidy(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

pub fn is_valid_set_code(s: &str) -> bool {
    (2..=6).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

pub fn short_parts(raw: &str) -> Option<(String, String)> {
    let s = tidy(raw);
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let (letter, rest) = if bytes[0].is_ascii_uppercase() {
        (&s[..1], &s[1..])
    } else {
        ("", s.as_str())
    };
    if (1..=3).contains(&rest.len()) && rest.bytes().all(|b| b.is_ascii_digit()) {
        Some((letter.to_string(), rest.to_string()))
    } else {
        None
    }
}

pub fn in_open_set(raw: &str, set_code: &str, partial: bool) -> Option<String> {
    let s = tidy(raw);
    let s = s.trim_start_matches('-');
    for &(reg, _) in REGION_LANGUAGES {
        if let Some(after) = s.strip_prefix(reg) {
            let after = after.strip_prefix('-').unwrap_or(after);
            let bytes = after.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let (letter, digits) = if bytes[0].is_ascii_uppercase() {
                (&after[..1], &after[1..])
            } else {
                ("", after)
            };
            let min_len = if partial { 1 } else { 2 };
            if (min_len..=3).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit()) {
                return Some(format!("{set_code}-{reg}{letter}{digits}"));
            }
        }
    }
    None
}

pub fn without_region(raw: &str) -> Option<(String, String, String)> {
    let s = tidy(raw);
    let (code, rest) = s.split_once('-')?;
    if !is_valid_set_code(code) {
        return None;
    }
    let (letter, digits) = short_parts(rest)?;
    Some((code.to_string(), letter, digits))
}

pub fn local_parts(number: &str, region: &str) -> Option<(String, String)> {
    let mut rest = match number.split_once('-') {
        Some((_, r)) => r,
        None => number,
    };
    let lang = region_language(region);
    for &(r, r_lang) in REGION_LANGUAGES {
        if r == region || Some(r_lang) == lang {
            if let Some(after) = rest.strip_prefix(r) {
                rest = after;
                break;
            }
        }
    }
    let bytes = rest.as_bytes();
    let mut letter_len = 0;
    while letter_len < bytes.len() && letter_len < 2 && bytes[letter_len].is_ascii_uppercase() {
        letter_len += 1;
    }
    let digits = &rest[letter_len..];
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        Some((rest[..letter_len].to_string(), digits.to_string()))
    } else {
        None
    }
}

pub fn printed_number(number: &str, region: &str) -> String {
    if let Some((l, d)) = local_parts(number, region) {
        format!("{l}{d}")
    } else {
        number.rsplit('-').next().unwrap_or(number).to_string()
    }
}

pub fn printed_code(number: &str, region: &str) -> String {
    let short = printed_number(number, region);
    if number.ends_with(&short) {
        number[..number.len() - short.len()]
            .trim_end_matches('-')
            .to_string()
    } else {
        number.split('-').next().unwrap_or(number).to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardNumber {
    pub set_code: String,
    pub region: Option<String>,
    pub num: String,
}

impl CardNumber {
    pub fn text(&self) -> String {
        format!("{}-{}{}", self.set_code, self.region.as_deref().unwrap_or(""), self.num)
    }
}

fn match_suffix(rest: &str) -> Option<(Option<String>, String)> {
    let (region, tail) = strip_region(rest);
    let region = region.map(str::to_string);
    if tail == "TKN" {
        return Some((region, tail.to_string()));
    }
    let bytes = tail.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut letters = 0;
    while letters < bytes.len() && bytes[letters].is_ascii_uppercase() {
        letters += 1;
    }
    let digits = &tail[letters..];
    let ok = match letters {
        0 | 1 => (2..=3).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit()),
        2 => (1..=2).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit()),
        _ => false,
    };
    if ok {
        Some((region, tail.to_string()))
    } else {
        None
    }
}

pub fn parse_number(raw: &str) -> Option<CardNumber> {
    let s = tidy(raw);
    if let Some((set_code, rest)) = s.split_once('-') {
        if !is_valid_set_code(set_code) {
            return None;
        }
        let (region, num) = match_suffix(rest)?;
        return Some(CardNumber {
            set_code: set_code.to_string(),
            region,
            num,
        });
    }
    for allow_letter in [false, true] {
        for split in 2..=5.min(s.len()) {
            let set_code = &s[..split];
            if !set_code.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                || !set_code.bytes().any(|b| b.is_ascii_uppercase())
            {
                continue;
            }
            let (region, tail) = strip_region(&s[split..]);
            let bytes = tail.as_bytes();
            let ok = if !allow_letter {
                (2..=3).contains(&bytes.len()) && bytes.iter().all(|b| b.is_ascii_digit())
            } else {
                bytes.len() >= 3
                    && bytes.len() <= 4
                    && bytes[0].is_ascii_uppercase()
                    && bytes[1..].iter().all(|b| b.is_ascii_digit())
            };
            if ok {
                return Some(CardNumber {
                    set_code: set_code.to_string(),
                    region: region.map(str::to_string),
                    num: tail.to_string(),
                });
            }
        }
    }
    None
}
