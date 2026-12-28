//! What the page calls. JavaScript writes into the buffer, then calls a function that takes it.
use std::sync::{Mutex, MutexGuard, PoisonError};

use rten::Model;

use crate::{FIND_SIZE, Found, Limits, Scanner, letterbox, model};

struct State {
    buffer: Vec<u8>,
    models: Vec<Model>,
    scanner: Option<Scanner>,
    set_codes: String,
    found: Option<Found>,
    area: [usize; 4],
}

static STATE: Mutex<State> = Mutex::new(State {
    buffer: Vec::new(),
    models: Vec::new(),
    scanner: None,
    set_codes: String::new(),
    found: None,
    area: [0; 4],
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Makes room for this many bytes and says where they go.
#[unsafe(no_mangle)]
pub extern "C" fn buffer(size: usize) -> *mut u8 {
    let mut state = state();
    state.buffer.resize(size, 0);
    state.buffer.as_mut_ptr()
}

/// Takes a model from the buffer: the card finder, the number reader, then the edition reader.
#[unsafe(no_mangle)]
pub extern "C" fn add_model() -> bool {
    let mut state = state();
    let data = std::mem::take(&mut state.buffer);
    let Ok(model) = model(data) else { return false };
    state.models.push(model);
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn start(sure: f32, gap: f32, first: f32, unlimited: f32, temperature: f32) -> bool {
    let mut state = state();
    let Ok([find, number, edition]) = <[Model; 3]>::try_from(std::mem::take(&mut state.models)) else { return false };
    let limits = Limits { sure, gap, first, unlimited, temperature };
    state.scanner = Some(Scanner::new(find, number, edition, limits));
    true
}

/// Takes the known set codes from the buffer, one per line.
#[unsafe(no_mangle)]
pub extern "C" fn set_codes() {
    let mut state = state();
    state.set_codes = String::from_utf8_lossy(&state.buffer).into_owned();
}

/// Where to draw a w by h photo in the square: x, y, width and height.
#[unsafe(no_mangle)]
pub extern "C" fn place(w: usize, h: usize) -> *const usize {
    let mut state = state();
    state.area = letterbox(w, h).1;
    state.area.as_ptr()
}

/// Finds the card, given the square's pixels in the buffer, and says which area of the photo it needs next.
#[unsafe(no_mangle)]
pub extern "C" fn find_card(w: usize, h: usize) -> *const usize {
    let mut state = state();
    state.found = None;
    if state.buffer.len() == 4 * FIND_SIZE * FIND_SIZE {
        state.found = state.scanner.as_ref().and_then(|scanner| scanner.find(&state.buffer, w, h));
    }
    let Some(found) = state.found else { return std::ptr::null() };
    state.area = found.area;
    state.area.as_ptr()
}

/// Reads the card, given that area's pixels in the buffer. Leaves the answer in the buffer as JSON, and returns its
/// length: 0 if it isn't sure.
#[unsafe(no_mangle)]
pub extern "C" fn read_card() -> usize {
    let mut state = state();
    let read = match (&state.scanner, &state.found) {
        (Some(scanner), Some(found)) => scanner.read(found, &state.buffer, &state.set_codes),
        _ => None,
    };
    let Some(read) = read else { return 0 };
    let edition = match read.first_edition {
        Some(true) => "\"first\"",
        Some(false) => "\"unlimited\"",
        None => "null",
    };
    // The number is only letters, digits and dashes.
    let json = format!(
        r#"{{"number":"{}","sure":{},"gap":{},"edition":{edition},"edition_score":{:.4}}}"#,
        read.number.text, read.number.sure, read.number.gap, read.edition_score
    );
    state.buffer.clear();
    state.buffer.extend(json.bytes());
    json.len()
}
