//! Straightens a card in a photo, as the models' training crops were. The browser's quick scan (rust/iris-scan) shares this.
use super::geometry::{edge_len, solve_homography, CARD_RATIO};

/// A straightened card's size, and where each of its pixels is in the photo.
pub(crate) struct Straightened {
    from: [f64; 9],
    pub w: u32,
    pub h: u32,
}

/// Weights of the four pixels round a point `f` of the way between the middle two (cubic convolution, a = -0.75).
fn cubic_weights(f: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |d: f32| (A + 2.0) * d * d * d - (A + 3.0) * d * d + 1.0;
    let far = |d: f32| A * d * d * d - 5.0 * A * d * d + 8.0 * A * d - 4.0 * A;
    [far(1.0 + f), near(f), near(1.0 - f), far(2.0 - f)]
}

impl Straightened {
    pub fn new(quad: [(f64, f64); 4], margin_frac: f64) -> Option<Self> {
        // Whole pixels throughout, the card's last pixel on width - 1, as the models' training crops were cut.
        let card_w = edge_len(quad[0], quad[1]).max(edge_len(quad[2], quad[3])).round();
        let card_h = (card_w * CARD_RATIO).round();
        let margin = (card_w * margin_frac).round();
        let (right, bottom) = (margin + card_w - 1.0, margin + card_h - 1.0);
        Some(Self {
            from: solve_homography(quad, [(margin, margin), (right, margin), (right, bottom), (margin, bottom)])?,
            w: (card_w + 2.0 * margin).clamp(120.0, 6000.0) as u32,
            h: (card_h + 2.0 * margin).clamp(160.0, 9000.0) as u32,
        })
    }

    /// Fills `out` with RGB pixels from row `y`, starting at `x0`. The photo has `BYTES` a pixel, colours first.
    pub fn row<const BYTES: usize>(&self, photo: &[u8], (sw, sh): (u32, u32), x0: u32, y: u32, out: &mut [u8]) {
        let h = &self.from;
        let (last_x, last_y) = (sw as i64 - 1, sh as i64 - 1);
        let yf = y as f64;
        for (x, pixel) in (x0..).zip(out.chunks_exact_mut(3)) {
            let xf = x as f64;
            let denom = h[6] * xf + h[7] * yf + h[8];
            let sx = (h[0] * xf + h[1] * yf + h[2]) / denom;
            let sy = (h[3] * xf + h[4] * yf + h[5]) / denom;
            let (ix, iy) = (sx.floor() as i64, sy.floor() as i64);
            // Bicubic, with the edge pixels repeated: the small print stays sharp enough to tell an E from a K.
            let (wx, wy) = (cubic_weights((sx - sx.floor()) as f32), cubic_weights((sy - sy.floor()) as f32));
            let mut sum = [0.0f32; 3];
            for (j, &wj) in (-1..).zip(&wy) {
                let row = (iy + j).clamp(0, last_y) as usize * sw as usize;
                for (i, &wi) in (-1..).zip(&wx) {
                    let at = (row + (ix + i).clamp(0, last_x) as usize) * BYTES;
                    for (sum, &colour) in sum.iter_mut().zip(&photo[at..at + 3]) {
                        *sum += colour as f32 * (wi * wj);
                    }
                }
            }
            for (out, sum) in pixel.iter_mut().zip(sum) {
                *out = sum.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}
