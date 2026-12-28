//! Iris's quick scan: finds the card in a photo and reads its set number and edition, in the browser.
//! It answers only when it's sure; the server reads the rest. `web/js/scan-worker.js` runs it.
#[allow(clippy::needless_range_loop)]
#[path = "../../iris-server/src/geometry.rs"]
mod geometry;
#[allow(clippy::needless_range_loop)]
#[path = "../../iris-server/src/edges.rs"]
mod edges;
#[path = "../../iris-server/src/bands.rs"]
mod bands;
mod number;
mod page;
mod sample;
#[path = "../../iris-server/src/straighten.rs"]
mod straighten;

use rten::{Model, ModelOptions};
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;

pub use number::{Number, snap_set_code};
use bands::{
    BAND_H, BAND_W, NUMBER_BAND, NUMBER_REGION, PENDULUM_BAND, PENDULUM_REGION, REGION_H, REGION_W, warp_band,
};
use sample::{Frame, Rect, normalise};
use straighten::Straightened;

type Quad = [(f64, f64); 4];

/// The photo is shrunk to fit a square this size, on grey, to find the card.
pub const FIND_SIZE: usize = 256;
const MIN_CARD: f32 = 0.7;

/// Photo kept round the card, as a share of its width.
const CROP_MARGIN: f64 = 0.055;
const NUMBER: (Rect, Rect) = (NUMBER_REGION, NUMBER_BAND);
const PENDULUM_NUMBER: (Rect, Rect) = (PENDULUM_REGION, PENDULUM_BAND);
// Where the edition is printed, as the server's `edition_logit`.
const EDITION_SIZE: (u32, u32) = (192, 48);
const EDITIONS: [Rect; 2] = [(0.04, 0.64, 0.52, 0.78), (0.04, 0.885, 0.54, 0.985)];

/// How sure a read must be, from numread.json and edition.json.
pub struct Limits {
    pub sure: f32,
    pub gap: f32,
    pub first: f32,
    pub unlimited: f32,
    pub temperature: f32,
}

pub struct Scanner {
    find: Model,
    number: Model,
    edition: Model,
    pub limits: Limits,
}

/// The card's corners, and the part of the photo worth keeping at full size: x, y, width, height.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    quad: Quad,
    pub area: [usize; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Read {
    pub number: Number,
    pub first_edition: Option<bool>,
    pub edition_score: f32,
}

/// Loads one of the models.
pub fn model(data: Vec<u8>) -> Result<Model, rten::LoadError> {
    ModelOptions::with_all_ops().prepack_weights(true).load(data)
}

/// Where a w by h photo goes in the square: scale, then x, y, width and height.
pub fn letterbox(w: usize, h: usize) -> (f64, [usize; 4]) {
    let size = FIND_SIZE as f64;
    let scale = size / w.max(h) as f64;
    let fit = |side: usize| ((side as f64 * scale).round() as usize).max(1);
    let (nw, nh) = (fit(w), fit(h));
    (scale, [(FIND_SIZE - nw) / 2, (FIND_SIZE - nh) / 2, nw, nh])
}

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

impl Scanner {
    pub fn new(find: Model, number: Model, edition: Model, limits: Limits) -> Self {
        Self { find, number, edition, limits }
    }

    /// Finds the card in a w by h photo, given the RGBA square from `letterbox`.
    pub fn find(&self, square: &[u8], w: usize, h: usize) -> Option<Found> {
        let input = NdTensor::from_data([1, 3, FIND_SIZE, FIND_SIZE], normalise(square));
        let out: NdTensor<f32, 2> = self.find.run_one(input.view().into(), None).ok()?.try_into().ok()?;
        let out = out.to_vec();
        if sigmoid(*out.get(8)?) < MIN_CARD {
            return None;
        }
        let (scale, [left, top, ..]) = letterbox(w, h);
        let place = |at: f32, pad: usize, side: usize| {
            ((f64::from(at) * FIND_SIZE as f64 - pad as f64) / scale).clamp(0.0, side as f64 - 1.0)
        };
        let points = std::array::from_fn(|i| (place(out[2 * i], left, w), place(out[2 * i + 1], top, h)));
        let quad = geometry::valid_quad_basic(points, w as f64, h as f64)?;

        let range = |side: fn((f64, f64)) -> f64| {
            let all = quad.map(side);
            (all.iter().copied().fold(f64::MAX, f64::min), all.iter().copied().fold(0.0, f64::max))
        };
        let ((x0, x1), (y0, y1)) = (range(|p| p.0), range(|p| p.1));
        let pad = ((x1 - x0).max(y1 - y0) * (CROP_MARGIN + 0.04)).ceil();
        let (x, y) = ((x0.floor() - pad).max(0.0), (y0.floor() - pad).max(0.0));
        let (right, bottom) = ((x1.ceil() + pad).min(w as f64), (y1.ceil() + pad).min(h as f64));
        Some(Found {
            quad: quad.map(|(px, py)| (px - x, py - y)),
            area: [x, y, right - x, bottom - y].map(|side| side as usize),
        })
    }

    /// Reads the card from the RGBA pixels of its `area`, or gives up if any of it is in doubt.
    pub fn read(&self, found: &Found, pixels: &[u8], set_codes: &str) -> Option<Read> {
        let frame = Frame::new(pixels, found.area[2], found.area[3])?;
        let (w, h) = (found.area[2] as u32, found.area[3] as u32);
        let [a, b, c, d] = edges::refine_ml_quad_lab(w, h, |x, y| frame.colour(x, y), found.quad);
        let upright = &Straightened::new([a, b, c, d], CROP_MARGIN)?;
        let turned = &Straightened::new([c, d, a, b], CROP_MARGIN)?;
        // Nearly every card is upright with its number in the usual place, so the rest wait until that fails.
        let (mut number, card) = self.number(&frame, &[(upright, NUMBER)]).or_else(|| {
            self.number(&frame, &[(turned, NUMBER), (upright, PENDULUM_NUMBER), (turned, PENDULUM_NUMBER)])
        })?;
        number.text = snap_set_code(&number.text, set_codes);

        let (w, h) = EDITION_SIZE;
        let halves = EDITIONS.map(|rect| frame.region(card, rect, w, h));
        let [upper, lower] = [halves[0].as_ref()?, halves[1].as_ref()?];
        let bands: Vec<f32> = (0..3)
            .flat_map(|c| upper.pixels().chain(lower.pixels()).map(move |pixel| f32::from(pixel[c])))
            .collect();
        let input = NdTensor::from_data([1, 3, 2 * h as usize, w as usize], bands);
        let out: NdTensor<f32, 1> = self.edition.run_one(input.view().into(), None).ok()?.try_into().ok()?;
        let score = sigmoid(out[[0]] / self.limits.temperature);
        let first_edition = if score >= self.limits.first {
            Some(true)
        } else if score <= self.limits.unlimited {
            Some(false)
        } else {
            None
        };
        Some(Read { number, first_edition, edition_score: score })
    }

    /// The first of these places with a number it's sure of, and which way up the card was.
    fn number<'a>(&self, frame: &Frame, places: &[(&'a Straightened, (Rect, Rect))]) -> Option<(Number, &'a Straightened)> {
        let mut bands = Vec::new();
        for (card, (region, band)) in places {
            bands.extend(warp_band(&frame.region(card, *region, REGION_W, REGION_H)?, *region, *band, 0.0));
        }
        let input = NdTensor::from_data([places.len(), 3, BAND_H as usize, BAND_W as usize], bands);
        let out: NdTensor<f32, 3> = self.number.run_one(input.view().into(), None).ok()?.try_into().ok()?;
        let [_, steps, letters] = out.shape();
        let out = out.to_vec();
        places.iter().zip(out.chunks_exact(steps * letters)).find_map(|((card, _), scores)| {
            let number = number::decode(scores, letters)?;
            let sure = number.sure >= self.limits.sure && number.gap >= self.limits.gap;
            (sure && number.is_set_number()).then_some((number, *card))
        })
    }
}
