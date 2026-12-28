//! Checking a card's corners and moving them onto its real edges. The browser's quick scan (rust/iris-scan) shares this.
use super::geometry;

/// Converts sRGB (0..255) to OpenCV's uint8-scaled CIE LAB ([0..255], [0..255], [0..255]) as f32.
#[inline]
pub(crate) fn rgb_to_lab_cv(r: u8, g: u8, b: u8) -> [f32; 3] {
    static SRGB_LIN: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let lut = SRGB_LIN.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let x = i as f32 / 255.0;
            *slot = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    });
    #[inline]
    fn f(t: f32) -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    }
    let rl = lut[r as usize];
    let gl = lut[g as usize];
    let bl = lut[b as usize];
    let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
    let fy = f(y);
    let l_star = if y > 0.008856 {
        116.0 * fy - 16.0
    } else {
        903.3 * y
    };
    let a_star = 500.0 * (f(x) - fy);
    let b_star = 200.0 * (fy - f(z));
    [
        (l_star * 2.55).clamp(0.0, 255.0),
        (a_star + 128.0).clamp(0.0, 255.0),
        (b_star + 128.0).clamp(0.0, 255.0),
    ]
}

/// Robust 1D Huber IRLS line fit: y = slope * x + intercept.
pub(crate) fn fit_line_huber(xs: &[f32], ys: &[f32]) -> (f64, f64) {
    let n = xs.len();
    if n < 2 {
        return (0.0, ys.first().copied().unwrap_or(0.0) as f64);
    }
    let mut weights = vec![1.0f64; n];
    let mut slope = 0.0f64;
    let mut intercept = ys[0] as f64;
    for _ in 0..8 {
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for i in 0..n {
            let w = weights[i];
            let x = xs[i] as f64;
            let y = ys[i] as f64;
            sw += w;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
        }
        let denom = sw * sxx - sx * sx;
        if denom.abs() < 1e-9 {
            slope = 0.0;
            intercept = if sw > 0.0 { sy / sw } else { 0.0 };
            break;
        }
        slope = (sw * sxy - sx * sy) / denom;
        intercept = (sy - slope * sx) / sw;
        let c = 1.345;
        for i in 0..n {
            let r = (ys[i] as f64 - (slope * xs[i] as f64 + intercept)).abs();
            weights[i] = if r <= c { 1.0 } else { c / r };
        }
    }
    (slope, intercept)
}

const ML_MAX_CORNER_SKEW_DEG: f64 = 18.0;

/// Validates a predicted 4-corner quad geometrically (convexity, area, min edge, side skew, corner angles, aspect ratio)
/// so non-cards and distorted predictions are rejected instead of producing clipped warps.
pub(crate) fn valid_ml_quad(pts: [(f64, f64); 4], w: u32, h: u32) -> Option<[(f64, f64); 4]> {
    let q = geometry::valid_quad_basic(pts, w as f64, h as f64)?;
    // Convexity: all 4 cross products of consecutive edges must share the same non-zero sign.
    let mut sign = 0.0f64;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        let c = q[(i + 2) % 4];
        let cross = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
        if cross.abs() < 1e-6 {
            return None;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return None;
        }
    }
    let mut edges = [(0.0f64, 0.0f64); 4];
    let mut lens = [0.0f64; 4];
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        edges[i] = (b.0 - a.0, b.1 - a.1);
        lens[i] = edges[i].0.hypot(edges[i].1);
    }
    let max_cos = ML_MAX_CORNER_SKEW_DEG.to_radians().sin();
    for i in 0..4 {
        let prev = (i + 3) % 4;
        let dot = edges[i].0 * edges[prev].0 + edges[i].1 * edges[prev].1;
        let cos_val = (dot / (lens[i] * lens[prev])).abs();
        if cos_val > max_cos {
            return None;
        }
    }
    Some(q)
}

fn intersect_lines(p1: (f64, f64), d1: (f64, f64), p2: (f64, f64), d2: (f64, f64)) -> Option<(f64, f64)> {
    let det = d1.0 * (-d2.1) - d1.1 * (-d2.0);
    if det.abs() < 1e-8 {
        return None;
    }
    let rhs = (p2.0 - p1.0, p2.1 - p1.1);
    let t = (rhs.0 * (-d2.1) - rhs.1 * (-d2.0)) / det;
    Some((p1.0 + t * d1.0, p1.1 + t * d1.1))
}

/// Tight-window CIE-LAB gradient edge snap for ML corners (ported from app/cardcrop.py `_refine_ml_quad_lab`).
/// Searches slightly further outward (+3.5% vs -2.5% inward) so inner-border predictions snap cleanly out to the
/// physical outer card edge, keeping all 4 corners intact.
pub(crate) fn refine_ml_quad_lab(
    w: u32,
    h: u32,
    pixel: impl Fn(u32, u32) -> [u8; 3],
    quad: [(f64, f64); 4],
) -> [(f64, f64); 4] {
    let l0 = (quad[1].0 - quad[0].0).hypot(quad[1].1 - quad[0].1);
    let l1 = (quad[2].0 - quad[1].0).hypot(quad[2].1 - quad[1].1);
    let short = l0.min(l1);
    if short < 60.0 {
        return quad;
    }
    let win_in = 0.025 * short;
    let win_out = 0.035 * short;
    let mut offsets = Vec::new();
    let mut off = -win_in;
    while off <= win_out + 0.1 {
        offsets.push(off);
        off += 0.5;
    }
    if offsets.len() < 3 {
        return quad;
    }
    let centre = (
        0.25 * (quad[0].0 + quad[1].0 + quad[2].0 + quad[3].0),
        0.25 * (quad[0].1 + quad[1].1 + quad[2].1 + quad[3].1),
    );
    const N_SAMPLES: usize = 32;
    let mut lines: [((f64, f64), (f64, f64)); 4] = [((0.0, 0.0), (1.0, 0.0)); 4];
    let mut moved_any = false;

    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-6);
        let dir = ((b.0 - a.0) / len, (b.1 - a.1) / len);
        let mut normal = (-dir.1, dir.0);
        let mid = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        if (mid.0 - centre.0) * normal.0 + (mid.1 - centre.1) * normal.1 < 0.0 {
            normal = (-normal.0, -normal.1);
        }

        // Bounding box of the thin sampling strip round this edge.
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &t in &[0.15, 0.85] {
            let ax = a.0 + t * (b.0 - a.0);
            let ay = a.1 + t * (b.1 - a.1);
            for &o in &[-win_in, win_out] {
                let px = ax + o * normal.0;
                let py = ay + o * normal.1;
                min_x = min_x.min(px);
                max_x = max_x.max(px);
                min_y = min_y.min(py);
                max_y = max_y.max(py);
            }
        }
        let x0 = (min_x.floor() as i64 - 2).clamp(0, w as i64 - 1) as u32;
        let y0 = (min_y.floor() as i64 - 2).clamp(0, h as i64 - 1) as u32;
        let x1 = (max_x.ceil() as i64 + 3).clamp(0, w as i64) as u32;
        let y1 = (max_y.ceil() as i64 + 3).clamp(0, h as i64) as u32;
        let sw = x1.saturating_sub(x0) as usize;
        let sh = y1.saturating_sub(y0) as usize;
        if sw < 5 || sh < 5 {
            lines[i] = (a, dir);
            continue;
        }

        // Convert only the thin strip to CIE LAB and apply 3x3 Gaussian blur [1,2,1]/4 separable.
        let mut lab = vec![[0.0f32; 3]; sw * sh];
        for yy in 0..sh {
            for xx in 0..sw {
                let p = pixel(x0 + xx as u32, y0 + yy as u32);
                lab[yy * sw + xx] = rgb_to_lab_cv(p[0], p[1], p[2]);
            }
        }
        let mut tmp = vec![[0.0f32; 3]; sw * sh];
        for yy in 0..sh {
            let row = yy * sw;
            for xx in 0..sw {
                let xm = xx.saturating_sub(1);
                let xp = (xx + 1).min(sw - 1);
                for c in 0..3 {
                    tmp[row + xx][c] = 0.25 * lab[row + xm][c] + 0.5 * lab[row + xx][c] + 0.25 * lab[row + xp][c];
                }
            }
        }
        for yy in 0..sh {
            let ym = yy.saturating_sub(1) * sw;
            let y0r = yy * sw;
            let yp = (yy + 1).min(sh - 1) * sw;
            for xx in 0..sw {
                for c in 0..3 {
                    lab[y0r + xx][c] = 0.25 * tmp[ym + xx][c] + 0.5 * tmp[y0r + xx][c] + 0.25 * tmp[yp + xx][c];
                }
            }
        }

        let sample_lab = |px: f64, py: f64| -> [f32; 3] {
            let lx = (px - x0 as f64).clamp(0.0, (sw - 1) as f64);
            let ly = (py - y0 as f64).clamp(0.0, (sh - 1) as f64);
            let ix = lx.floor() as usize;
            let iy = ly.floor() as usize;
            let ix1 = (ix + 1).min(sw - 1);
            let iy1 = (iy + 1).min(sh - 1);
            let fx = (lx - ix as f64) as f32;
            let fy = (ly - iy as f64) as f32;
            let p00 = lab[iy * sw + ix];
            let p10 = lab[iy * sw + ix1];
            let p01 = lab[iy1 * sw + ix];
            let p11 = lab[iy1 * sw + ix1];
            let mut out = [0.0f32; 3];
            for c in 0..3 {
                let top = p00[c] * (1.0 - fx) + p10[c] * fx;
                let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
                out[c] = top * (1.0 - fy) + bot * fy;
            }
            out
        };

        let mut edge_pts: Vec<(f32, f32)> = Vec::with_capacity(N_SAMPLES);
        let mut prof: Vec<[f32; 3]> = Vec::with_capacity(offsets.len());
        for s in 0..N_SAMPLES {
            let t = 0.15 + 0.70 * (s as f64 / (N_SAMPLES - 1) as f64);
            let ax = a.0 + t * (b.0 - a.0);
            let ay = a.1 + t * (b.1 - a.1);
            prof.clear();
            for &o in &offsets {
                prof.push(sample_lab(ax + o * normal.0, ay + o * normal.1));
            }
            let mut best_k = 0usize;
            let mut best_step = -1.0f32;
            for k in 0..(prof.len() - 1) {
                let d0 = prof[k + 1][0] - prof[k][0];
                let d1 = prof[k + 1][1] - prof[k][1];
                let d2 = prof[k + 1][2] - prof[k][2];
                let step = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                if step > best_step {
                    best_step = step;
                    best_k = k;
                }
            }
            if best_step >= 6.0 {
                let o = offsets[best_k];
                edge_pts.push(((ax + o * normal.0) as f32, (ay + o * normal.1) as f32));
            }
        }

        if (edge_pts.len() as f64) / (N_SAMPLES as f64) >= 0.55 {
            // Parameterize by x if edge is mostly horizontal, else by y so vertical edges stay well-conditioned.
            if dir.0.abs() >= dir.1.abs() {
                let xs: Vec<f32> = edge_pts.iter().map(|p| p.0).collect();
                let ys: Vec<f32> = edge_pts.iter().map(|p| p.1).collect();
                let (slope, intercept) = fit_line_huber(&xs, &ys);
                let norm = (1.0 + slope * slope).sqrt();
                lines[i] = ((0.0, intercept), (1.0 / norm, slope / norm));
            } else {
                let ys: Vec<f32> = edge_pts.iter().map(|p| p.1).collect();
                let xs: Vec<f32> = edge_pts.iter().map(|p| p.0).collect();
                let (slope, intercept) = fit_line_huber(&ys, &xs);
                let norm = (1.0 + slope * slope).sqrt();
                lines[i] = ((intercept, 0.0), (slope / norm, 1.0 / norm));
            }
            moved_any = true;
        } else {
            lines[i] = (a, dir);
        }
    }

    if !moved_any {
        return quad;
    }
    let mut snapped = [(0.0f64, 0.0f64); 4];
    for i in 0..4 {
        let prev = (i + 3) % 4;
        let Some(pt) = intersect_lines(lines[prev].0, lines[prev].1, lines[i].0, lines[i].1) else {
            return quad;
        };
        snapped[i] = (
            pt.0.clamp(0.0, (w - 1) as f64),
            pt.1.clamp(0.0, (h - 1) as f64),
        );
    }
    let max_shift = (0..4)
        .map(|i| (snapped[i].0 - quad[i].0).hypot(snapped[i].1 - quad[i].1))
        .fold(0.0f64, f64::max);
    if max_shift > 0.04 * short {
        return quad;
    }
    valid_ml_quad(snapped, w, h).unwrap_or(quad)
}
