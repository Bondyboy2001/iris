//! Where a straightened card has its set number, cut out as the reader was trained on. The browser's quick scan
//! (rust/iris-scan) shares this.
use image::RgbImage;

/// The card is first cut to the region round the number, then the band is sampled from it, as the model was trained.
pub(crate) const NUMBER_REGION: (f64, f64, f64, f64) = (0.38, 0.56, 1.0, 0.86);
pub(crate) const NUMBER_BAND: (f64, f64, f64, f64) = (0.58, 0.64, 0.98, 0.79);
pub(crate) const PENDULUM_REGION: (f64, f64, f64, f64) = (0.0, 0.76, 0.56, 1.0);
pub(crate) const PENDULUM_BAND: (f64, f64, f64, f64) = (0.04, 0.835, 0.44, 0.955);
pub(crate) const REGION_W: u32 = 256;
pub(crate) const REGION_H: u32 = 180;
pub(crate) const BAND_W: u32 = 224;
pub(crate) const BAND_H: u32 = 96;

/// The band, moved down by `dy` of the card's height, sampled bilinearly from the region as (3, 96, 224) in 0-255.
pub(crate) fn warp_band(img: &RgbImage, region: (f64, f64, f64, f64), band: (f64, f64, f64, f64), dy: f64) -> Vec<f32> {
    let (rw, rh) = (region.2 - region.0, region.3 - region.1);
    let x0 = (band.0 - region.0) / rw * REGION_W as f64;
    let x1 = (band.2 - region.0) / rw * REGION_W as f64;
    let y0 = (band.1 + dy - region.1) / rh * REGION_H as f64;
    let y1 = (band.3 + dy - region.1) / rh * REGION_H as f64;
    let plane = (BAND_W * BAND_H) as usize;
    let mut out = vec![0.0f32; 3 * plane];
    for v in 0..BAND_H {
        let sy = (y0 + v as f64 * (y1 - y0) / BAND_H as f64).clamp(0.0, (REGION_H - 1) as f64);
        let (top, fy) = (sy.floor() as u32, (sy - sy.floor()) as f32);
        for u in 0..BAND_W {
            let sx = (x0 + u as f64 * (x1 - x0) / BAND_W as f64).clamp(0.0, (REGION_W - 1) as f64);
            let (left, fx) = (sx.floor() as u32, (sx - sx.floor()) as f32);
            let (right, bottom) = ((left + 1).min(REGION_W - 1), (top + 1).min(REGION_H - 1));
            let (a, b) = (img.get_pixel(left, top).0, img.get_pixel(right, top).0);
            let (c, d) = (img.get_pixel(left, bottom).0, img.get_pixel(right, bottom).0);
            let idx = (v * BAND_W + u) as usize;
            for ch in 0..3 {
                let upper = a[ch] as f32 * (1.0 - fx) + b[ch] as f32 * fx;
                let lower = c[ch] as f32 * (1.0 - fx) + d[ch] as f32 * fx;
                out[ch * plane + idx] = (upper * (1.0 - fy) + lower * fy).round();
            }
        }
    }
    out
}
