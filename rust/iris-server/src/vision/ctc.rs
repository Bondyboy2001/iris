use std::collections::{HashMap, HashSet};

pub(crate) const NEG: f64 = -1e30;
pub(crate) const ALPHABET: &[u8] = b"-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub(crate) const DASH_ID: u8 = 1;

#[inline]
fn logadd(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if lo <= NEG {
        hi
    } else {
        hi + (lo - hi).exp().ln_1p()
    }
}

#[inline]
pub(crate) fn char_to_id(b: u8) -> Option<usize> {
    match b {
        b'-' => Some(1),
        b'0'..=b'9' => Some(2 + (b - b'0') as usize),
        b'A'..=b'Z' => Some(12 + (b - b'A') as usize),
        _ => None,
    }
}

pub fn beam_search(
    log_probs: &[f32],
    t_len: usize,
    c_len: usize,
    width: usize,
) -> Vec<(String, f64)> {
    beam_search_within::<false>(log_probs, t_len, c_len, width, None)
}

/// With `codes`, a beam that hasn't written its "-" yet must be on the way to one of those set codes, so a faint or
/// glared character in a known code isn't dropped before the lookup.
pub(crate) fn beam_search_within<const PRESERVE_PYTHON_TIES: bool>(
    log_probs: &[f32],
    t_len: usize,
    c_len: usize,
    width: usize,
    codes: Option<&HashSet<Vec<u8>>>,
) -> Vec<(String, f64)> {
    let k = if codes.is_some() { 10usize } else { 6 }.min(c_len);
    let mut beams: HashMap<Vec<u8>, (f64, f64)> = HashMap::with_capacity(width * 2);
    beams.insert(Vec::new(), (0.0, NEG));
    let mut top_idx: Vec<usize> = (0..c_len).collect();

    for t in 0..t_len {
        let row = &log_probs[t * c_len..(t + 1) * c_len];
        top_idx.select_nth_unstable_by(k - 1, |&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top = &top_idx[..k];
        let mut nxt: HashMap<Vec<u8>, (f64, f64)> = HashMap::with_capacity(beams.len() * k);
        let blank_lp = row[0] as f64;
        for (text, &(pb, pnb)) in &beams {
            let total = logadd(pb, pnb);
            let e = nxt.entry(text.clone()).or_insert((NEG, NEG));
            e.0 = logadd(e.0, total + blank_lp);
            for &c in top {
                if c == 0 {
                    continue;
                }
                let c_lp = row[c] as f64;
                let cu = c as u8;
                let mut longer = Vec::with_capacity(text.len() + 1);
                longer.extend_from_slice(text);
                longer.push(cu);
                let held = codes.filter(|_| !text.contains(&DASH_ID));
                let allowed = held.map_or(true, |c| c.contains(&longer));
                if text.last() == Some(&cu) {
                    if allowed {
                        let e2 = nxt.entry(longer).or_insert((NEG, NEG));
                        e2.1 = logadd(e2.1, pb + c_lp);
                    }
                    let e3 = nxt.entry(text.clone()).or_insert((NEG, NEG));
                    e3.1 = logadd(e3.1, pnb + c_lp);
                } else if allowed {
                    let e2 = nxt.entry(longer).or_insert((NEG, NEG));
                    e2.1 = logadd(e2.1, total + c_lp);
                }
            }
        }
        let mut ranked: Vec<(Vec<u8>, (f64, f64))> = nxt.into_iter().collect();
        ranked.sort_by(|a, b| {
            let sa = logadd(a.1 .0, a.1 .1);
            let sb = logadd(b.1 .0, b.1 .1);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        // Python's stable sort chooses by insertion order when a tie straddles the cut.
        if PRESERVE_PYTHON_TIES && ranked.len() > width && width > 0 {
            let score = |i: usize| logadd(ranked[i].1 .0, ranked[i].1 .1);
            if score(width - 1) == score(width) {
                return Vec::new();
            }
        }
        ranked.truncate(width);
        beams = ranked.into_iter().collect();
    }

    let mut out: Vec<(String, f64)> = beams
        .into_iter()
        .map(|(text, (pb, pnb))| {
            let s: String = text
                .into_iter()
                .map(|c| ALPHABET[(c - 1) as usize] as char)
                .collect();
            (s, logadd(pb, pnb))
        })
        .collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

pub fn ctc_log_probs_batch(
    log_probs: &[f32],
    t_len: usize,
    c_len: usize,
    texts: &[String],
) -> Vec<f64> {
    let mut results = Vec::with_capacity(texts.len());
    let mut ext = Vec::new();
    let mut skip = Vec::new();
    let mut alpha = Vec::new();
    let mut next_alpha = Vec::new();

    for text in texts {
        let bytes = text.as_bytes();
        let s_len = 2 * bytes.len() + 1;
        ext.clear();
        ext.resize(s_len, 0usize);
        let mut valid = true;
        for (idx, &b) in bytes.iter().enumerate() {
            if let Some(cid) = char_to_id(b) {
                ext[2 * idx + 1] = cid;
            } else {
                valid = false;
                break;
            }
        }
        if !valid || s_len < 3 {
            results.push(NEG);
            continue;
        }
        skip.clear();
        skip.resize(s_len, false);
        for i in 2..s_len {
            if ext[i] != 0 && ext[i] != ext[i - 2] {
                skip[i] = true;
            }
        }
        alpha.clear();
        alpha.resize(s_len, NEG);
        next_alpha.clear();
        next_alpha.resize(s_len, NEG);
        alpha[0] = log_probs[0] as f64;
        alpha[1] = log_probs[ext[1]] as f64;
        for t in 1..t_len {
            let row = &log_probs[t * c_len..(t + 1) * c_len];
            next_alpha[0] = alpha[0] + row[0] as f64;
            for i in 1..s_len {
                let mut best = logadd(alpha[i], alpha[i - 1]);
                if skip[i] {
                    best = logadd(best, alpha[i - 2]);
                }
                next_alpha[i] = best + row[ext[i]] as f64;
            }
            std::mem::swap(&mut alpha, &mut next_alpha);
        }
        results.push(logadd(alpha[s_len - 1], alpha[s_len - 2]));
    }
    results
}
