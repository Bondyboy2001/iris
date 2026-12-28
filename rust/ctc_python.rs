// Native Python adapter. The server and offline evaluator use the same decoder.
#[path = "iris-server/src/vision/ctc.rs"]
pub mod ctc;

use std::collections::HashSet;
use std::slice;

// Python owns contiguous arrays for the duration of each synchronous call.
// Each beam has at most one output character per timestep.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn beams(
    lp: *const f32,
    steps: usize,
    width: usize,
    codes: *const u8,
    len: usize,
    text: *mut u8,
    scores: *mut f64,
) -> usize {
    let probs = unsafe { slice::from_raw_parts(lp, steps * 38) };
    let found = if codes.is_null() {
        ctc::beam_search_within::<true>(probs, steps, 38, width, None)
    } else {
        let prefixes: HashSet<Vec<u8>> = unsafe { slice::from_raw_parts(codes, len) }
            .split(|&b| b == 0)
            .map(<[u8]>::to_vec)
            .collect();
        ctc::beam_search_within::<true>(probs, steps, 38, width, Some(&prefixes))
    };
    let bytes = unsafe { slice::from_raw_parts_mut(text, width * (steps + 1)) };
    let out = unsafe { slice::from_raw_parts_mut(scores, width) };
    for (i, (label, score)) in found.iter().enumerate() {
        let start = i * (steps + 1);
        bytes[start..start + label.len()].copy_from_slice(label.as_bytes());
        bytes[start + label.len()] = 0;
        out[i] = *score;
    }
    found.len()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn likelihoods(
    lp: *const f32,
    steps: usize,
    labels: *const u8,
    len: usize,
    count: usize,
    out: *mut f64,
) -> bool {
    let probs = unsafe { slice::from_raw_parts(lp, steps * 38) };
    let Ok(names) = std::str::from_utf8(unsafe { slice::from_raw_parts(labels, len) }) else {
        return false;
    };
    let texts: Vec<_> = names.split('\0').map(str::to_owned).collect();
    if texts.len() != count {
        return false;
    }
    let scores = ctc::ctc_log_probs_batch(probs, steps, 38, &texts);
    unsafe { slice::from_raw_parts_mut(out, count) }.copy_from_slice(&scores);
    true
}
