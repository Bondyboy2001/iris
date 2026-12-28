pub(crate) const CARD_RATIO: f64 = 86.0 / 59.0;
pub(crate) const RATIO_SLACK: f64 = 0.22;
pub(crate) const MAX_SIDE_SKEW: f64 = 0.35;

pub(crate) fn solve_homography(src: [(f64, f64); 4], dst: [(f64, f64); 4]) -> Option<[f64; 9]> {
    // Solves 8x8 linear system mapping dst -> src (for inverse warping)
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = dst[i];
        let (u, v) = src[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let mut pivot = col;
        for row in (col + 1)..8 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let div = a[col][col];
        for j in col..9 {
            a[col][j] /= div;
        }
        for row in 0..8 {
            if row != col {
                let f = a[row][col];
                for j in col..9 {
                    a[row][j] -= f * a[col][j];
                }
            }
        }
    }
    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ])
}

/// Strictly monotonic proxy for `atan2(dy, dx)` on `(-pi, pi]` -> `(-2, 2]`.
#[inline]
fn pseudo_angle(dy: f64, dx: f64) -> f64 {
    let sum = dx.abs() + dy.abs();
    if sum == 0.0 {
        return 0.0;
    }
    let r = dx / sum;
    if dy < 0.0 || (dy == 0.0 && dx < 0.0 && dy.is_sign_negative()) {
        r - 1.0
    } else {
        1.0 - r
    }
}

/// Orders 4 points clockwise as [TL, TR, BR, BL] around their centroid.
pub(crate) fn order_corners_cw(pts: [(f64, f64); 4]) -> [(f64, f64); 4] {
    let cx = (pts[0].0 + pts[1].0 + pts[2].0 + pts[3].0) * 0.25;
    let cy = (pts[0].1 + pts[1].1 + pts[2].1 + pts[3].1) * 0.25;
    let mut q = pts;
    let mut ang = [
        pseudo_angle(q[0].1 - cy, q[0].0 - cx),
        pseudo_angle(q[1].1 - cy, q[1].0 - cx),
        pseudo_angle(q[2].1 - cy, q[2].0 - cx),
        pseudo_angle(q[3].1 - cy, q[3].0 - cx),
    ];
    for i in 1..4 {
        let kp = q[i];
        let ka = ang[i];
        let mut j = i;
        while j > 0 && ang[j - 1] > ka {
            q[j] = q[j - 1];
            ang[j] = ang[j - 1];
            j -= 1;
        }
        q[j] = kp;
        ang[j] = ka;
    }
    let mut tl_idx = 0;
    let mut min_sum = f64::INFINITY;
    for i in 0..4 {
        let s = q[i].0 + q[i].1;
        if s < min_sum {
            min_sum = s;
            tl_idx = i;
        }
    }
    q.rotate_left(tl_idx);
    q
}

#[inline]
pub(crate) fn edge_len(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

/// Validates a 4-corner quad using the client's geometric rules (min edge, side skew, aspect ratio, area fraction),
/// returning the quad ordered clockwise in portrait orientation (short side first).
/// Does not check convexity or corner skew angles (the server adds those in `valid_ml_quad`).
pub(crate) fn valid_quad_basic(pts: [(f64, f64); 4], w: f64, h: f64) -> Option<[(f64, f64); 4]> {
    let mut q = order_corners_cw(pts);
    let l0 = edge_len(q[0], q[1]);
    let l1 = edge_len(q[1], q[2]);
    let l2 = edge_len(q[2], q[3]);
    let l3 = edge_len(q[3], q[0]);
    if l0.min(l1).min(l2).min(l3) < 20.0 {
        return None;
    }
    let skew_02 = (l0 - l2).abs() / l0.max(l2);
    let skew_13 = (l1 - l3).abs() / l1.max(l3);
    if skew_02.max(skew_13) > MAX_SIDE_SKEW {
        return None;
    }
    let side_a = (l0 + l2) / 2.0;
    let side_b = (l1 + l3) / 2.0;
    let ratio_err = (side_a.max(side_b) / side_a.min(side_b) - CARD_RATIO).abs() / CARD_RATIO;
    if ratio_err > RATIO_SLACK {
        return None;
    }
    let mut area = 0.0;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        area += a.0 * b.1 - b.0 * a.1;
    }
    let img_area = w * h;
    let frac = area.abs() * 0.5 / img_area;
    if !frac.is_finite() || frac < 0.06 || frac > 0.98 {
        return None;
    }
    if side_a > side_b {
        q.rotate_left(1);
    }
    Some(q)
}
