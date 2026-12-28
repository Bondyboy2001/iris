//! Set numbers, such as LOB-EN001.
const LETTERS: &[u8] = b"-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const LOOKALIKES: [&str; 10] = ["0ODQU", "1ILTJ", "2Z", "5S", "6G", "8B", "RPK", "MN", "VY", "4A"];

#[derive(Clone, Debug, PartialEq)]
pub struct Number {
    pub text: String,
    /// The letters' average log probability.
    pub sure: f32,
    /// How far ahead of its runner-up the closest call was.
    pub gap: f32,
}

/// The likeliest text in the reader's scores: a row per step, with "no letter" first and repeats run together.
pub(crate) fn decode(scores: &[f32], letters: usize) -> Option<Number> {
    let (mut text, mut total, mut gap, mut last) = (String::new(), 0.0, f32::INFINITY, 0);
    for row in scores.chunks_exact(letters) {
        let (mut best, mut top, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (letter, &score) in row.iter().enumerate() {
            if score > top {
                (second, top, best) = (top, score, letter);
            } else if score > second {
                second = score;
            }
        }
        if best != 0 && best != last {
            text.push(char::from(*LETTERS.get(best - 1)?));
            total += top;
            gap = gap.min(top - second);
        }
        last = best;
    }
    (!text.is_empty()).then(|| Number { sure: total / text.len() as f32, text, gap })
}

impl Number {
    /// Two to five letters or digits, a dash, then two to six more, with a digit somewhere.
    pub(crate) fn is_set_number(&self) -> bool {
        self.text.split_once('-').is_some_and(|(set, card)| {
            (2..=5).contains(&set.len()) && (2..=6).contains(&card.len()) && !card.contains('-')
        }) && self.text.contains(|c: char| c.is_ascii_digit())
    }
}

/// Corrects one glare-damaged letter in the set code, when exactly one of the known codes (one per line) fits.
pub fn snap_set_code(number: &str, known: &str) -> String {
    let unchanged = || number.to_owned();
    let Some((set, card)) = number.split_once('-') else { return unchanged() };
    let mut fits: Option<String> = None;
    for code in known.lines().map(str::to_uppercase) {
        if code == set {
            return unchanged();
        }
        if code.len() != set.len() {
            continue;
        }
        let mut wrong = code.chars().zip(set.chars()).filter(|(a, b)| a != b);
        let (Some((a, b)), None) = (wrong.next(), wrong.next()) else { continue };
        if !LOOKALIKES.iter().any(|group| group.contains(a) && group.contains(b)) {
            continue;
        }
        if fits.as_ref().is_some_and(|other| *other != code) {
            return unchanged();
        }
        fits = Some(code);
    }
    fits.map_or_else(unchanged, |set| format!("{set}-{card}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_runs_and_gaps() {
        // "A", "A" again after a blank, then "-" twice in a row.
        let mut scores = vec![-9.0; 5 * 38];
        for (step, letter) in [12, 0, 12, 1, 1].into_iter().enumerate() {
            scores[step * 38 + letter] = -0.5;
        }
        let number = decode(&scores, 38).unwrap();
        assert_eq!((number.text.as_str(), number.sure, number.gap), ("AA-", -0.5, 8.5));
        assert_eq!(decode(&[0.0; 38], 38), None);
    }

    #[test]
    fn knows_a_set_number() {
        let valid = |text: &str| Number { text: text.into(), sure: 0.0, gap: 0.0 }.is_set_number();
        assert!(["LOB-EN001", "SDK-001", "RA01-EN001"].into_iter().all(valid));
        assert!(!["LOB", "L-EN001", "LOB-ENABC", "LOB-EN-01", "TOOLONG-EN001", "LOB-1", "-LOB-01"].into_iter().any(valid));
    }

    #[test]
    fn snaps_one_lookalike_letter() {
        assert_eq!(snap_set_code("L0B-EN001", "LOB\nMRD"), "LOB-EN001");
        assert_eq!(snap_set_code("LOB-EN001", "L0B\nLOB"), "LOB-EN001");
        assert_eq!(snap_set_code("LXB-EN001", "LOB"), "LXB-EN001");
        assert_eq!(snap_set_code("L0B-EN001", "LOB\nLDB"), "L0B-EN001");
        assert_eq!(snap_set_code("L0B-EN001", "lob\nLOB"), "LOB-EN001");
        assert_eq!(snap_set_code("L08-EN001", "LOB"), "L08-EN001");
        assert_eq!(snap_set_code("LOB-EN001", ""), "LOB-EN001");
    }
}
