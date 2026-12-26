//! Temporally stable screen-space reprojection and variance-clamped accumulation filter for
//! path-traced animation sequences (eliminates frame-to-frame denoiser shimmer without ghosting).

use rayon::prelude::*;

/// Resolved pinhole camera basis for a single animation frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraFrame {
    pub eye: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub half_w: f32,
    pub half_h: f32,
}

impl CameraFrame {
    #[inline]
    pub fn ray_dir(&self, px: f32, py: f32, w: f32, h: f32) -> [f32; 3] {
        let sx = (2.0 * px / w - 1.0) * self.half_w;
        let sy = (1.0 - 2.0 * py / h) * self.half_h;
        let dx = self.fwd[0] + self.right[0] * sx + self.up[0] * sy;
        let dy = self.fwd[1] + self.right[1] * sx + self.up[1] * sy;
        let dz = self.fwd[2] + self.right[2] * sx + self.up[2] * sy;
        let inv = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-20);
        [dx * inv, dy * inv, dz * inv]
    }

    /// Project a world-space direction (unit or unnormalized relative to `eye`) to continuous pixel coords.
    #[inline]
    pub fn project_dir(&self, dir: [f32; 3], w: f32, h: f32) -> Option<(f32, f32)> {
        let z = dir[0] * self.fwd[0] + dir[1] * self.fwd[1] + dir[2] * self.fwd[2];
        if z <= 1e-5 {
            return None;
        }
        let x = (dir[0] * self.right[0] + dir[1] * self.right[1] + dir[2] * self.right[2]) / z;
        let y = (dir[0] * self.up[0] + dir[1] * self.up[1] + dir[2] * self.up[2]) / z;
        let u = (x / self.half_w * 0.5 + 0.5) * w;
        let v = (0.5 - y / self.half_h * 0.5) * h;
        Some((u, v))
    }
}

/// Retain projection history across camera movement, but never reuse a
/// different blur footprint at a focus or aperture cut.
#[cfg(any(test, target_os = "macos", feature = "cuda"))]
#[derive(Default)]
pub(crate) struct LensHistory(Option<[f32; 2]>);

#[cfg(any(test, target_os = "macos", feature = "cuda"))]
impl LensHistory {
    pub(crate) fn changed(&mut self, [radius, focus]: [f32; 2]) -> bool {
        let key = [radius, if radius > 0. { focus } else { 0. }];
        self.0.replace(key).is_some_and(|previous| previous != key)
    }
}

#[test]
fn focus_cuts_invalidate_only_active_depth_of_field() {
    let mut lens = LensHistory::default();
    assert!(!lens.changed([0., 1.]));
    assert!(!lens.changed([0., 3.]));
    assert!(lens.changed([0.2, 3.]));
    assert!(!lens.changed([0.2, 3.]));
    assert!(lens.changed([0.2, 9.]));
    assert!(lens.changed([0.3, 9.]));
    assert!(lens.changed([0., 9.]));
}

/// SVGF-style temporal reprojection filter with 3x3 neighborhood variance clamping.
pub struct TemporalFilter {
    w: usize,
    h: usize,
    alpha: f32,
    gamma: f32,
    prev_hdr: Vec<[f32; 3]>,
    prev_albedo: Vec<[f32; 3]>,
    prev_normal: Vec<[f32; 3]>,
    prev_depth: Vec<f32>,
    prev_cam: Option<CameraFrame>,
}

/// A lateral camera translation can reproject the unchanged axis a few ULPs
/// to either side of its pixel center. Canonicalize before the viewport and
/// Catmull-Rom footprint tests. Otherwise a negative roundoff on row zero
/// drops the whole history, and interior rows can choose opposite tap sets.
#[inline]
fn reprojected_center(projected: f32, extent: f32) -> f32 {
    let p = projected - 0.5;
    let center = p.round();
    if (p - center).abs() <= (8.0 * f32::EPSILON * extent).min(0.001) {
        center
    } else {
        p
    }
}

/// Catmull-Rom weight of tap `k` (0..4) at fractional offset `t`.
fn cr_weight(t: f32, k: usize) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    match k {
        0 => -0.5 * t3 + t2 - 0.5 * t,
        1 => 1.5 * t3 - 2.5 * t2 + 1.0,
        2 => -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        _ => 0.5 * t3 - 0.5 * t2,
    }
}

/// Catmull-Rom (4x4) resampling of the reprojected history at pixel-centre coordinates (`fx`, `fy`),
/// clamped to the min/max of the four nearest texels (no overshoot). Repeated bilinear resampling under
/// a moving camera low-passes the history further every frame (soft glass edges, smeared refracted
/// texture). Same expression order as `metal_post.metal::history_cr`.
fn history_catmull_rom(prev: &[[f32; 3]], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 3] {
    resample_history(w, h, fx, fy, |i| prev[i])
}

#[inline]
pub(crate) fn resample_history(w: usize, h: usize, fx: f32, fy: f32, read: impl Fn(usize) -> [f32; 3]) -> [f32; 3] {
    let ix0 = fx.floor() as i64;
    let iy0 = fy.floor() as i64;
    let tx = fx - ix0 as f32;
    let ty = fy - iy0 as f32;
    // The same four columns and horizontal weights serve every row.
    // Preserve the tap order and clamp to the inner 2 x 2 footprint.
    let xw = [0, 1, 2, 3].map(|k| cr_weight(tx, k));
    let yw = [0, 1, 2, 3].map(|k| cr_weight(ty, k));
    let columns = [-1, 0, 1, 2].map(|k| (ix0 + k).clamp(0, w as i64 - 1) as usize);
    let mut acc = [0.0f32; 3];
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for j in 0..4 {
        let base = (iy0 - 1 + j as i64).clamp(0, h as i64 - 1) as usize * w;
        let [p, q, r, s] = columns.map(|x| read(base + x));
        for c in 0..3 {
            let row = p[c] * xw[0] + q[c] * xw[1] + r[c] * xw[2] + s[c] * xw[3];
            if j == 1 || j == 2 {
                lo[c] = lo[c].min(q[c]).min(r[c]);
                hi[c] = hi[c].max(q[c]).max(r[c]);
            }
            acc[c] += row * yw[j];
        }
    }
    [
        acc[0].clamp(lo[0], hi[0]),
        acc[1].clamp(lo[1], hi[1]),
        acc[2].clamp(lo[2], hi[2]),
    ]
}

// Shared RGB decision so a moving colored reflection cannot leave one channel behind.
// Weight absolute channel differences instead of subtracting luma: an equal-luma hue
// change is still a change. Keep in sync with detail_energy in metal_post.metal.
#[inline]
fn detail_energy(v: [f32; 3]) -> f32 {
    0.25 * (v[0].abs() + 2.0 * v[1].abs() + v[2].abs())
}

#[inline]
fn detail_residual(a: [f32; 3], b: [f32; 3]) -> f32 {
    detail_energy(std::array::from_fn(|k| a[k] - b[k]))
}

/// A centered, one-pixel-wide line occupies three samples in a 3x3 window. Even an
/// exact match to the previous frame lies sqrt(2) standard deviations from the mean,
/// outside the usual 1-sigma clip. Allow the envelope to reach the current color
/// only if the *other* samples also show structure. A single hot sample has
/// (center - mean)^2 = (count - 1) * variance, so its support is zero. This uses
/// the actual count at image borders and requires no additional image reads.
#[inline]
fn detail_support(cur: [f32; 3], mean: [f32; 3], spread: f32, count: f32) -> f32 {
    let offset = detail_residual(cur, mean);
    let limit = (count - 1.0) * spread * spread;
    let support = (2.0 * (limit - offset * offset) / limit.max(1e-12)).clamp(0.0, 1.0);
    // Leave low-contrast shading and denoiser shimmer to the normal variance filter.
    let contrast = spread / (detail_energy(mean) + 0.04);
    support * ((contrast - 0.08) * 18.0).clamp(0.0, 1.0)
}

/// Reduce isolated peaks in linear light with one multiplier for all
/// channels. At borders the missing neighbors might support the peak.
/// Keep in sync with resolve_peak in metal_post.metal.
#[inline]
fn limit_peak(rgb: [f32; 3], top: f32, count: f32) -> [f32; 3] {
    if count != 9.0 {
        return rgb;
    }
    let lum = detail_energy(rgb);
    let cap = 1.04 * top + 0.008;
    let shrink = (0.75 * (lum - cap) / (lum + 0.004)).clamp(0.0, 0.24);
    rgb.map(|v| v * (1.0 - shrink))
}

impl TemporalFilter {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            alpha: 0.25,
            gamma: 1.0,
            prev_hdr: Vec::new(),
            prev_albedo: Vec::new(),
            prev_normal: Vec::new(),
            prev_depth: Vec::new(),
            prev_cam: None,
        }
    }

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    pub(crate) fn reset_history(&mut self) {
        self.prev_cam = None;
    }

    /// Filter the current linear HDR frame using reprojected history from the previous frame.
    pub fn filter_frame(
        &mut self,
        cam: &CameraFrame,
        curr_hdr: &[[f32; 3]],
        albedo: Vec<[f32; 3]>,
        normal: Vec<[f32; 3]>,
        depth: Vec<f32>,
    ) -> &[[f32; 3]] {
        let n = self.w * self.h;
        debug_assert_eq!(curr_hdr.len(), n);
        let Some(prev_cam) = self.prev_cam else {
            self.prev_hdr = curr_hdr.to_vec();
            self.prev_albedo = albedo;
            self.prev_normal = normal;
            self.prev_depth = depth;
            self.prev_cam = Some(*cam);
            return &self.prev_hdr;
        };

        let w = self.w;
        let h = self.h;
        let wf = w as f32;
        let hf = h as f32;
        let alpha = self.alpha;
        let gamma = self.gamma;
        let prev_hdr = &self.prev_hdr;
        let prev_alb = &self.prev_albedo;
        let prev_nrm = &self.prev_normal;
        let prev_dep = &self.prev_depth;
        let alb_ref = &albedo;
        let nrm_ref = &normal;
        let dep_ref = &depth;
        let same_camera = *cam == prev_cam;

        let mut out = vec![[0.0f32; 3]; n];
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let idx = y * w + x;
                let cur = curr_hdr[idx];
                let d = dep_ref[idx];
                let is_sky = !d.is_finite() || d > 60000.0;

                let mut valid = false;
                let mut hist = cur;
                if same_camera {
                    // Reprojection is the identity: a pixel center maps to exactly itself, with
                    // world position displacement along its unit ray equal to the depth difference.
                    // Keep disocclusion, normal/albedo rejection, and variance clamping unchanged.
                    // Preserve the moving-camera path's exclusion of the last row/column.
                    if x + 1 < w && y + 1 < h {
                        let pd = prev_dep[idx];
                        let prev_sky = !pd.is_finite() || pd > 60000.0;
                        if is_sky && prev_sky {
                            valid = true;
                        } else if !is_sky && !prev_sky {
                            let pos_tol = 0.06 * d + 0.04;
                            let n0 = nrm_ref[idx];
                            let n1 = prev_nrm[idx];
                            let ndot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
                            let a0 = alb_ref[idx];
                            let a1 = prev_alb[idx];
                            let adiff = (a0[0] - a1[0]).abs() + (a0[1] - a1[1]).abs() + (a0[2] - a1[2]).abs();
                            valid = (d - pd).abs() <= pos_tol && ndot > 0.88 && adiff < 0.25;
                        }
                        if valid {
                            hist = prev_hdr[idx];
                        }
                    }
                } else {
                    // Reproject pixel center into previous camera
                    let dir = cam.ray_dir(x as f32 + 0.5, y as f32 + 0.5, wf, hf);
                    let proj = if is_sky {
                        prev_cam.project_dir(dir, wf, hf)
                    } else {
                        let pw = [
                            cam.eye[0] + dir[0] * d,
                            cam.eye[1] + dir[1] * d,
                            cam.eye[2] + dir[2] * d,
                        ];
                        let rel = [
                            pw[0] - prev_cam.eye[0],
                            pw[1] - prev_cam.eye[1],
                            pw[2] - prev_cam.eye[2],
                        ];
                        prev_cam.project_dir(rel, wf, hf)
                    };

                    if let Some((pu, pv)) = proj {
                        let fx = reprojected_center(pu, wf);
                        let fy = reprojected_center(pv, hf);
                        if fx >= 0.0 && fy >= 0.0 && fx <= wf - 1.001 && fy <= hf - 1.001 {
                            let ix = (pu as usize).min(w - 1);
                            let iy = (pv as usize).min(h - 1);
                            let pidx = iy * w + ix;
                            let pd = prev_dep[pidx];
                            let prev_sky = !pd.is_finite() || pd > 60000.0;

                            if is_sky && prev_sky {
                                valid = true;
                            } else if !is_sky && !prev_sky {
                                // World position + normal + albedo consistency rejection
                                let pw = [
                                    cam.eye[0] + dir[0] * d,
                                    cam.eye[1] + dir[1] * d,
                                    cam.eye[2] + dir[2] * d,
                                ];
                                let pdir = prev_cam.ray_dir(ix as f32 + 0.5, iy as f32 + 0.5, wf, hf);
                                let ppw = [
                                    prev_cam.eye[0] + pdir[0] * pd,
                                    prev_cam.eye[1] + pdir[1] * pd,
                                    prev_cam.eye[2] + pdir[2] * pd,
                                ];
                                let dp = [pw[0] - ppw[0], pw[1] - ppw[1], pw[2] - ppw[2]];
                                let pos_err2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                                let pos_tol = 0.06 * d + 0.04;

                                let n0 = nrm_ref[idx];
                                let n1 = prev_nrm[pidx];
                                let ndot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];

                                let a0 = alb_ref[idx];
                                let a1 = prev_alb[pidx];
                                let adiff = (a0[0] - a1[0]).abs() + (a0[1] - a1[1]).abs() + (a0[2] - a1[2]).abs();

                                if pos_err2 <= pos_tol * pos_tol && ndot > 0.88 && adiff < 0.25 {
                                    valid = true;
                                }
                            }

                            if valid {
                                hist = history_catmull_rom(prev_hdr, w, h, fx, fy);
                            }
                        }
                    }
                }

                // Disocclusions can still use spatial evidence. Accumulate
                // the strongest neighbor in the existing variance window.
                let mut top = 0.0f32;
                let mut m1 = [0.0f32; 3];
                let mut m2 = [0.0f32; 3];
                let mut cnt = 0.0f32;
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let base = ny * w;
                    for nx in x_lo..=x_hi {
                        let c = curr_hdr[base + nx];
                        if nx != x || ny != y {
                            top = top.max(detail_energy(c));
                        }
                        for k in 0..3 {
                            m1[k] += c[k];
                            m2[k] += c[k] * c[k];
                        }
                        cnt += 1.0;
                    }
                }
                if valid {
                    let a = detail_energy(cur);
                    let agreement = (1.0 - 6.0 * detail_residual(cur, hist) / (a + 0.004)).clamp(0.0, 1.0);
                    top = top.max(agreement * a);
                    let inv_c = 1.0 / cnt;
                    let mean = m1.map(|v| v * inv_c);
                    let sigma = std::array::from_fn(|k| (m2[k] * inv_c - mean[k] * mean[k]).max(0.0).sqrt());
                    let spread = detail_energy(sigma);
                    let support = detail_support(cur, mean, spread, cnt);
                    // Relax the peak bound fully for an aligned wire, but pull it
                    // back toward one sigma if the previous peak was a transient
                    // glint. Test the original history before it gets clipped.
                    let inv_spread = 1.0 / (spread + 0.004);
                    let excursion = detail_residual(cur, hist) * inv_spread;
                    let peak_support = support * (1.0 - 0.3 * ((excursion - 0.3) * 1.5).clamp(0.0, 1.0));
                    let mut clipped = [0.0f32; 3];
                    for k in 0..3 {
                        let margin = gamma * sigma[k] + 0.02 * mean[k].abs() + 0.004;
                        let peak = mean[k] + peak_support * (cur[k] - mean[k]);
                        let lo = (mean[k] - margin).min(peak).max(0.0);
                        let hi = (mean[k] + margin).max(peak);
                        clipped[k] = hist[k].clamp(lo, hi);
                    }
                    // Once reprojected, residual color motion also catches reflections
                    // sliding over stationary geometry. Ignore small changes, then
                    // smoothly reject the old color at supported edges. Never sharpen
                    // beyond what the current frame actually contains.
                    let residual = detail_residual(cur, clipped);
                    let b = detail_energy(clipped);
                    let mismatch = residual / (a + b + 0.04);
                    // A subpixel shift or stochastic variation of a specular peak
                    // can be large relative to a dark pixel, yet tiny compared
                    // with its neighbors. Require both relative and local contrast
                    // evidence before dropping the reprojected sample.
                    let motion = ((mismatch - 0.04) * 12.5).clamp(0.0, 1.0);
                    // Let the dark trough behind a departing glint clear sooner.
                    let trough = ((detail_energy(mean) - a) * inv_spread).clamp(0.0, 1.0);
                    let separation = ((residual * inv_spread - 0.45 + 0.14 * trough) * 0.9).clamp(0.0, 1.0);
                    let weight = (1.0 - alpha) * (1.0 - support * motion * separation);
                    // For large luminance changes, blend with weights normalized
                    // by inverse brightness. Keep ordinary jitter averaging
                    // on stable surfaces and preserve the zero/one endpoints.
                    let gate = (((a - b).abs() / (a.max(b) + 0.02) - 0.12) * 2.0).clamp(0.0, 1.0);
                    let mut blended = [0.0f32; 3];
                    for k in 0..3 {
                        let clamped = clipped[k];
                        let relative = (cur[k] - clamped).abs() / (cur[k].abs() + clamped.abs() + 0.04);
                        let reaction = ((relative - 0.12) * 2.5).clamp(0.0, 1.0);
                        let hw = weight * (1.0 - 0.82 * reaction);
                        let balanced = hw * (a + 0.04) / (b * (1.0 - hw) + a * hw + 0.04);
                        let hw = hw + (balanced - hw) * (0.78 * gate);
                        blended[k] = clamped * hw + cur[k] * (1.0 - hw);
                    }
                    row[x] = limit_peak(blended, top, cnt);
                } else {
                    row[x] = limit_peak(cur, top, cnt);
                }
            }
        });

        self.prev_hdr = out;
        self.prev_albedo = albedo;
        self.prev_normal = normal;
        self.prev_depth = depth;
        self.prev_cam = Some(*cam);
        &self.prev_hdr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_tap_interpolation_matches_clamped_scalar_order() {
        for (w, h) in [(1, 7), (5, 1), (2, 3), (17, 11)] {
            let pixels: Vec<_> = (0..w * h)
                .map(|i| {
                    let x = i as f32;
                    [x * 0.1 - 2., (x * 7.).sin(), (i % 5) as f32 * 1.1]
                })
                .collect();
            for i in 0..257 {
                let x = (i * 37 % 257) as f32 * w as f32 / 256. - 0.5;
                let y = (i * 59 % 257) as f32 * h as f32 / 256. - 0.5;
                let expected = [0, 1, 2].map(|channel| {
                    let mut sum = 0.;
                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for j in 0..4 {
                        let mut row = 0.;
                        for k in 0..4 {
                            let xx = (x.floor() as i32 - 1 + k as i32).clamp(0, w as i32 - 1);
                            let yy = (y.floor() as i32 - 1 + j as i32).clamp(0, h as i32 - 1);
                            let tap = pixels[yy as usize * w + xx as usize][channel];
                            row += tap * cr_weight(x - x.floor(), k);
                            if (1..=2).contains(&j) && (1..=2).contains(&k) {
                                lo = lo.min(tap);
                                hi = hi.max(tap);
                            }
                        }
                        sum += row * cr_weight(y - y.floor(), j);
                    }
                    sum.clamp(lo, hi)
                });
                assert_eq!(history_catmull_rom(&pixels, w, h, x, y), expected);
            }
        }
    }

    #[test]
    fn pixel_center_roundoff_does_not_drop_reprojected_rows() {
        for error in [-2e-6, 0.0, 2e-6] {
            assert_eq!(reprojected_center(0.5 + error, 24.0), 0.0);
            assert_eq!(reprojected_center(9.5 + error, 32.0), 9.0);
        }
        assert!(reprojected_center(0.499, 24.0) < 0.0);
        assert_eq!(reprojected_center(9.75, 32.0), 9.25);
    }

    fn line_camera() -> CameraFrame {
        CameraFrame {
            eye: [0., -3., 1.],
            fwd: [0., 1., 0.],
            right: [1., 0., 0.],
            up: [0., 0., 1.],
            half_w: 0.7,
            half_h: 0.5,
        }
    }

    #[test]
    fn supported_ridges_survive_static_accumulation_and_lateral_motion() {
        // The AOVs are identical on both sides of the line, as for a specular
        // reflection sliding across a surface. Include dark troughs and an
        // equal-brightness hue change, where luminance-only motion would miss.
        let cam = line_camera();
        let backdrop = [0.5; 3];
        for color in [[0.7; 3], [0.3; 3], [1.1, 0.6, 0.28], [0.9, 0.3, 0.5]] {
            for slant in [-1, 0, 1] {
                let mut filter = TemporalFilter::new(9, 7);
                for center in [4, 4, 4, 5, 4] {
                    let mut pixels = [backdrop; 63];
                    for y in 0..7 {
                        let x = center + slant * (y - 3);
                        pixels[(y * 9 + x) as usize] = color;
                    }
                    let out =
                        filter.filter_frame(&cam, &pixels, vec![[0.5; 3]; 63], vec![[0., -1., 0.]; 63], vec![3.; 63]);
                    // The ridge stays sharp and both shoulders must clear on motion.
                    for x in center - 1..=center + 1 {
                        let i = 27 + x as usize;
                        for k in 0..3 {
                            assert!(
                                (out[i][k] - pixels[i][k]).abs() < 1e-5,
                                "color={color:?}, slant={slant}, center={center}, x={x}, actual={:?}",
                                out[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn isolated_samples_and_flat_shading_do_not_trigger_detail_preservation() {
        // Neighborhoods at a corner, on an edge, and in the interior.
        for count in [4.0_f32, 6.0, 9.0] {
            let mean = 1.0 / count;
            let sigma = (mean - mean * mean).sqrt();
            for center in [0.0, 1.0] {
                let avg = if center == 1.0 { mean } else { 1.0 - mean };
                assert!(detail_support([center; 3], [avg; 3], sigma, count) < 1e-5);
            }
        }
        assert_eq!(detail_support([0.5; 3], [0.5; 3], 0.0, 9.0), 0.0);
        assert_eq!(detail_support([0.52; 3], [0.5; 3], 0.04, 9.0), 0.0);
    }

    #[test]
    fn peak_limit_keeps_hue_neighbors_and_borders() {
        let rgb = [4., 1., 0.25];
        assert_eq!(limit_peak(rgb, 0., 6.), rgb);
        assert_eq!(limit_peak(rgb, detail_energy(rgb), 9.), rgb);
        assert_eq!(limit_peak([0.; 3], 0., 9.), [0.; 3]);
        let [r, g, b] = limit_peak(rgb, 0., 9.);
        assert!(r < 4. && r >= 2.8);
        assert_eq!(r, 4. * g);
        assert_eq!(g, 4. * b);
    }

    #[test]
    fn invalid_history_cannot_vouch_for_an_isolated_flash() {
        let mut filter = TemporalFilter::new(5, 5);
        let mut pixels = [[0.1; 3]; 25];
        pixels[12] = [4.; 3];
        for depth in [3., 6.] {
            let out = filter.filter_frame(
                &line_camera(),
                &pixels,
                vec![[0.5; 3]; 25],
                vec![[0., -1., 0.]; 25],
                vec![depth; 25],
            );
            if depth == 3. {
                assert_eq!(out[12], pixels[12]);
            } else {
                assert!((2.8..4.).contains(&out[12][0]));
            }
            assert_eq!(out[0], pixels[0]);
        }
    }

    #[test]
    fn stationary_wire_still_averages_highlight_jitter() {
        let cam = line_camera();
        let mut filter = TemporalFilter::new(7, 5);
        for value in [0.92, 1.03, 0.92] {
            let mut pixels = [[0.05; 3]; 35];
            for y in 0..5 {
                pixels[y * 7 + 3] = [value; 3];
            }
            let out = filter.filter_frame(&cam, &pixels, vec![[0.5; 3]; 35], vec![[0., -1., 0.]; 35], vec![3.; 35]);
            // The crest changes by ~12%, but much less than the spatial spread.
            // The excursion should be averaged, then disappear without a trail.
            let expected = 0.92 + 0.25 * (value - 0.92);
            assert!((out[17][0] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn moving_emissive_line_does_not_leave_a_second_line() {
        let mut filter = TemporalFilter::new(7, 5);
        let cam = line_camera();
        for x in [2, 3] {
            let mut line = vec![[0.02; 3]; 35];
            for y in 0..5 {
                line[y * 7 + x] = [2.0; 3];
            }
            let out = filter.filter_frame(&cam, &line, vec![[0.5; 3]; 35], vec![[0., -1., 0.]; 35], vec![3.; 35]);
            assert!(out[14 + x][0] > 1.7);
            assert!(out[14 + x - 1][0] < 0.25);
        }
    }

    #[test]
    fn temporal_filter_reduces_static_flicker_without_ghosting() {
        let (w, h) = (32, 32);
        let cam = CameraFrame {
            eye: [0.0, -3.0, 1.0],
            fwd: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            half_w: 0.6,
            half_h: 0.45,
        };
        let albedo = vec![[0.6, 0.6, 0.6]; w * h];
        let normal = vec![[0.0, -1.0, 0.0]; w * h];
        let depth = vec![3.0f32; w * h];
        let mut tf = TemporalFilter::new(w, h);
        let mut raw_diffs = Vec::new();
        let mut filt_diffs = Vec::new();
        let mut prev_raw = vec![[0.5; 3]; w * h];
        let mut prev_filt = vec![[0.5; 3]; w * h];

        for f in 0..10u32 {
            // Alternating +/- 1.5% denoiser shimmer around 0.5. Since R16 the clamp band is
            // 1.0 sigma + 2% of the mean + 0.004 (was 1.25 sigma + 6% + 0.008): shimmer inside the band is
            // averaged away; larger frame-to-frame changes are treated as real (less lag and ghosting).
            let delta = if f % 2 == 0 { 0.0075 } else { -0.0075 };
            let raw = vec![[0.5 + delta; 3]; w * h];
            let filt = tf
                .filter_frame(&cam, &raw, albedo.clone(), normal.clone(), depth.clone())
                .to_vec();
            if f > 2 {
                raw_diffs.push((raw[500][0] - prev_raw[500][0]).abs());
                filt_diffs.push((filt[500][0] - prev_filt[500][0]).abs());
            }
            prev_raw = raw;
            prev_filt = filt;
        }
        let avg_raw: f32 = raw_diffs.iter().sum::<f32>() / raw_diffs.len() as f32;
        let avg_filt: f32 = filt_diffs.iter().sum::<f32>() / filt_diffs.len() as f32;
        assert!(
            avg_filt < avg_raw * 0.35,
            "temporal filter did not suppress flicker: raw={avg_raw} filt={avg_filt}"
        );

        // Sudden large radiance change (moving bright object) must clamp cleanly without long ghosting
        let jump = vec![[1.5f32; 3]; w * h];
        let after_jump = tf.filter_frame(&cam, &jump, albedo, normal, depth);
        assert!(
            after_jump[500][0] > 1.35,
            "variance clamp failed to prevent ghosting: {}",
            after_jump[500][0]
        );
    }
}
