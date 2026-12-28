//! Reading pixels: the photo for the card finder, and straightened bands of the card for the readers.
use image::imageops::{FilterType, resize};
use image::RgbImage;

use crate::straighten::Straightened;

/// Left, top, right and bottom, as fractions of the straightened card.
pub(crate) type Rect = (f64, f64, f64, f64);

/// RGBA pixels.
pub(crate) struct Frame<'a> {
    pixels: &'a [u8],
    size: (u32, u32),
}

impl<'a> Frame<'a> {
    pub fn new(pixels: &'a [u8], w: usize, h: usize) -> Option<Self> {
        (w > 0 && h > 0 && pixels.len() == w * h * 4).then_some(Self { pixels, size: (w as u32, h as u32) })
    }

    pub fn colour(&self, x: u32, y: u32) -> [u8; 3] {
        let at = 4 * (y as usize * self.size.0 as usize + x as usize);
        std::array::from_fn(|c| self.pixels[at + c])
    }

    /// Part of the straightened card, resized to w by h.
    pub fn region(&self, card: &Straightened, (left, top, right, bottom): Rect, w: u32, h: u32) -> Option<RgbImage> {
        let start = |at: f64, side: u32| (at * f64::from(side)).round() as u32;
        let end = |at: f64, side: u32, start: u32| ((at * f64::from(side)).round() as u32).clamp(start + 1, side);
        let (x0, y0) = (start(left, card.w), start(top, card.h));
        let (x1, y1) = (end(right, card.w, x0), end(bottom, card.h, y0));
        let row = 3 * (x1 - x0) as usize;
        let mut pixels = vec![0; row * (y1 - y0) as usize];
        for (y, out) in (y0..).zip(pixels.chunks_exact_mut(row)) {
            card.row::<4>(self.pixels, self.size, x0, y, out);
        }
        Some(resize(&RgbImage::from_raw(x1 - x0, y1 - y0, pixels)?, w, h, FilterType::Lanczos3))
    }
}

/// RGBA bytes as the card finder's input: a plane per colour, scaled as its training photos were.
pub(crate) fn normalise(rgba: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for (c, (mean, spread)) in [(0.485, 0.229), (0.456, 0.224), (0.406, 0.225)].into_iter().enumerate() {
        let scaled: [f32; 256] = std::array::from_fn(|v| ((v as f64 / 255.0 - mean) / spread) as f32);
        out.extend(rgba.as_chunks::<4>().0.iter().map(|pixel| scaled[usize::from(pixel[c])]));
    }
    out
}
