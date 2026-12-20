//! Restore detail on converged glass or on a coherent reflected line.

type Pixel = [f32; 3];

// A guide is untrustworthy on a row of emitter hits interleaved with misses.
// Use the *primary* hit counts to keep transmission, reflection and mixed
// footprints separate. The radiance AOV and the path weights are untouched.
fn energy(p: Pixel) -> f32 {
    (p[0] + p[1] + p[2]) / 3.
}

struct Detail<'a> {
    raw: &'a [Pixel],
    normal: &'a [Pixel],
    class: &'a [u8],
    w: usize,
}
impl Detail<'_> {
    // Confidence from a leave-one-out, 5x5 estimate. A single firefly
    // in the centre may veto, but never raise, that confidence.
    // Smoothly fade back to OIDN across mixed or noisy neighbourhoods.
    fn direct(&self, i: usize, x: usize) -> f32 {
        if x < 2 || x + 2 >= self.w || i < 2 * self.w || i + 2 * self.w >= self.raw.len() {
            return 0.;
        }
        let (mut sum, mut sq) = (0.0f32, 0.0f32);
        for y in 0..5 {
            let first = i + (y * self.w) - 2 * self.w - 2;
            for j in first..first + 5 {
                if i == j {
                    continue;
                }
                if self.class[j] != 1 {
                    return 0.;
                }
                let e = energy(self.raw[j]);
                if !(0.0..1.0e10).contains(&e) {
                    return 0.;
                }
                sum += e;
                sq += e * e;
            }
        }
        if sum <= 1.0e-8 {
            return 0.;
        }
        // Strong highlights already have a reliable high-SNR guide. Avoid
        // replacing it with a stochastic sample of an almost uniform field.
        let v = (24. * sq / (sum * sum) - 1.).max(0.);
        let w = ((0.32 - v) / 0.19).clamp(0., 1.);
        let spike = (2. - energy(self.raw[i]) * 6. / sum).clamp(0., 1.);
        spike * w * w * (3. - 2. * w) * (1. - (sum / 24. - 0.16) / 0.6).clamp(0., 1.)
    }

    fn valid(&self, i: usize) -> bool {
        self.class[i] == 2 && self.normal[i].iter().all(|x| x.abs() < 0.16)
    }

    // Fit a tangent to a bright, elongated footprint. A real-valued
    // direction avoids horizontal/vertical stair steps on oblique lines.
    // Power compression is only used to estimate the tangent.
    fn reflection(&self, i: usize, x: usize) -> Option<Pixel> {
        const R: usize = 15;
        let w = self.w;
        let y = i / w;
        let h = self.raw.len() / w;
        if w <= 2 * R || h <= 2 * R || !self.valid(i) {
            return None;
        }
        // Shrinking the orientation window at a frame boundary changes the
        // ratio of its eigenvalues, rejecting a line on the final scanline.
        // Shift the estimation window inwards, without copying or reflecting
        // samples. Radiance integration below remains centred on this pixel.
        let ox = x.clamp(R, w - R - 1);
        let oy = y.clamp(R, h - R - 1);
        let (mut m, mut sx, mut sy, mut xx, mut xy, mut yy) = (0_f32, 0., 0., 0., 0., 0.);
        for r in oy - R..=oy + R {
            let dy = r as f32 - y as f32;
            for u in ox - R..=ox + R {
                let j = r * w + u;
                if !self.valid(j) {
                    continue;
                }
                let e = energy(self.raw[j]);
                if !(0.0..1.0e10).contains(&e) {
                    return None;
                }
                let v = (e.sqrt() * e).sqrt();
                let dx = u as f32 - x as f32;
                m += v;
                sx += v * dx;
                sy += v * dy;
                xx += v * dx * dx;
                xy += v * dx * dy;
                yy += v * dy * dy;
            }
        }
        if m <= 1.0e-6 {
            return None;
        }
        let (cx, cy) = (sx / m, sy / m);
        let (xx, yy, xy) = (xx / m - cx * cx, yy / m - cy * cy, xy / m - cx * cy);
        let diff = (xx - yy).hypot(2. * xy);
        let minor = (xx + yy - diff) * 0.5;
        let major = minor + diff;
        // Reject corners, broad gradients, and isolated points.
        if major < 6. || minor > 0.55 * major || minor > 18. {
            return None;
        }
        let vertical = yy > xx;
        let slope = xy / (major - xx.min(yy));
        let distance = if vertical { cx - slope * cy } else { cy - slope * cx };
        if distance.abs() > 5.5 {
            return None;
        }
        let mut rgb = [0.0f32; 3];
        let mut weight = 0.;
        const CROSS: [f32; 5] = [0.05, 0.24, 0.42, 0.24, 0.05];
        for t in -20i32..=20 {
            // Integrate at fractional offsets. Clip at the film boundary,
            // excluding mixed footprints even on the interpolation taps.
            let pos = t as f32 * slope;
            let lo = pos.floor() as i32;
            let frac = pos - lo as f32;
            for k in 0..6 {
                let a = if k < 5 { CROSS[k] * (1. - frac) } else { 0. };
                let b = if k > 0 { CROSS[k - 1] * frac } else { 0. };
                let v = lo + k as i32 - 2;
                let (dx, dy) = if vertical { (v, t) } else { (t, v) };
                let (u, v) = (x as i32 + dx, y as i32 + dy);
                if u < 0 || v < 0 || u >= w as i32 || v >= h as i32 {
                    continue;
                }
                let j = v as usize * w + u as usize;
                if !self.valid(j) {
                    continue;
                }
                let a = (a + b) * (21 - t.abs()) as f32;
                weight += a;
                for (dst, value) in rgb.iter_mut().zip(self.raw[j]) {
                    *dst += a * value;
                }
            }
        }
        if weight < 35. || !rgb.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some(rgb.map(|v| v / weight))
    }
}

pub(super) fn detail(
    raw: &[Pixel],
    normal: &[Pixel],
    class: &[u8],
    film: &mut [Pixel],
    width: usize,
) -> (usize, usize) {
    use rayon::prelude::*;
    let n = raw.len();
    if width < 5
        || n == 0
        || n > 4096 * 2160
        || !n.is_multiple_of(width)
        || [normal.len(), class.len(), film.len()] != [n; 3]
    {
        return (0, 0);
    }
    let ctx = Detail {
        raw,
        normal,
        class,
        w: width,
    };
    film.par_chunks_mut(width)
        .enumerate()
        .map(|(y, row)| {
            let (mut transmitted, mut reflected) = (0, 0);
            for (x, p) in row.iter_mut().enumerate() {
                let i = y * width + x;
                match class[i] {
                    1 => {
                        let a = ctx.direct(i, x);
                        if a > 0. && raw[i].iter().all(|v| v.is_finite()) {
                            for (v, &s) in p.iter_mut().zip(&raw[i]) {
                                *v += a * (s - *v);
                            }
                            transmitted += 1;
                        }
                    }
                    2 => {
                        if let Some(value) = ctx.reflection(i, x) {
                            *p = value;
                            reflected += 1;
                        }
                    }
                    _ => {}
                }
            }
            (transmitted, reflected)
        })
        .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_glass_preserves_a_faint_edge_but_not_a_single_firefly() {
        let n = 32 * 32;
        let normal = vec![[0.; 3]; n];
        let mut c = vec![[0.04; 3]; n];
        let mut out = vec![[0.038; 3]; n];
        let mut class = vec![1; n];
        for row in c.chunks_mut(32) {
            row[15..].fill([0.032; 3]);
        }
        c[7 * 32 + 7] = [50.; 3];
        class[20 * 32 + 20] = 0;
        let (direct, refl) = detail(&c, &normal, &class, &mut out, 32);
        assert!(direct > 0 && refl == 0);
        assert_eq!(out[16 * 32 + 14], c[16 * 32 + 14]);
        assert_eq!(out[16 * 32 + 15], c[16 * 32 + 15]);
        assert_eq!(out[20 * 32 + 20], [0.038; 3]);
        assert!(out[7 * 32 + 7][0] < 0.1);
        assert_eq!(detail(&c, &normal, &class[1..], &mut out, 32), (0, 0));
    }

    #[test]
    fn interrupted_lines_reconnect_without_crossing_a_mixed_footprint() {
        for rotate in [false, true] {
            let n = 64 * 64;
            let mut c = vec![[0.; 3]; n];
            let mut class = vec![2; n];
            let index = |x: usize, y: usize| if rotate { x * 64 + y } else { y * 64 + x };
            for y in 0..64 {
                if !(30..=32).contains(&y) {
                    c[index(32, y)] = [1., 0.5, 0.25];
                }
                class[index(33, y)] = 0;
                c[index(33, y)] = [30.; 3];
            }
            let mut out = c.clone();
            let (direct, refl) = detail(&c, &vec![[0.; 3]; n], &class, &mut out, 64);
            assert!(refl > 0 && direct == 0);
            let p = out[index(32, 31)];
            assert!(p[0] > 0.25 && p[0] <= 1.);
            assert!((p[0] - 4. * p[2]).abs() < 1e-6);
            assert_eq!(out[index(33, 31)], [30.; 3]);
        }
    }

    #[test]
    fn reflected_line_keeps_its_orientation_at_all_four_boundaries() {
        for transpose in [true, false] {
            let mut c = vec![[0.; 3]; 64 * 64];
            let index = |x: usize, y: usize| if transpose { 64 * x + y } else { 64 * y + x };
            for y in 1..63 {
                for x in 24..=36 {
                    c[index(x, y)] = [0.45, 0.21, 0.08];
                }
            }
            let mut out = c.clone();
            detail(&c, &vec![[0.; 3]; c.len()], &vec![2; c.len()], &mut out, 64);
            for y in [0, 63] {
                assert!(out[index(30, y)][0] > 0.3);
                assert_eq!(out[index(7, y)], [0.; 3]);
            }
        }
    }

    #[test]
    fn oblique_gaps_and_unstructured_regions() {
        for slope in [-0.83_f32, -0.45, 0.32, 0.60, 1.] {
            let n = 65 * 65;
            let mut c = vec![[0.; 3]; n];
            for y in 0..65 {
                if !(31..=33).contains(&y) {
                    let x = (32. + (y as f32 - 32.) * slope).round() as usize;
                    c[y * 65 + x] = [1.; 3];
                }
            }
            let mut out = c.clone();
            detail(&c, &vec![[0.; 3]; n], &vec![2; n], &mut out, 65);
            assert!(out[32 * 65 + 32][0] > 0.2);
            assert_eq!(out[32 * 65 + 39], [0.; 3]);
            c.fill([0.12; 3]);
            out.fill([0.12; 3]);
            detail(&c, &vec![[0.; 3]; n], &vec![2; n], &mut out, 65);
            assert!(out.iter().all(|p| (p[0] - 0.12).abs() < 1.0e-6));
        }
    }

    #[test]
    fn stratified_ideal_glass_matches_the_branch_tree_and_preserves_energy() {
        // Deterministic midpoints: verify the conditional CDF mapping and
        // likelihood on every leaf, including total internal reflection and
        // index-matched transmission. Use a different Fresnel term per bounce.
        let count = 1 << 18;
        let mut observed = [0_f64; 32];
        let mut expected = [0_f64; 32];
        let fresnel = [0.04, 0.19, 1., 0., 0.075];
        let floors = [0., 0.5, 0.5, 0.5, 0.125];
        for (leaf, prob) in expected.iter_mut().enumerate() {
            *prob = 1.;
            for (i, &p) in fresnel.iter().enumerate() {
                *prob *= if leaf & (1 << i) != 0 { p } else { 1. - p };
            }
        }
        for sample in 0..count {
            let mut u = (sample as f32 + 0.5) / count as f32;
            let mut weight = 1_f64;
            let mut leaf = 0;
            for (i, &p) in fresnel.iter().enumerate() {
                let p = p as f32;
                let q = if p > 0. && p < 1. { p.max(floors[i]) } else { p };
                let r = u < q;
                let mass = if r { q } else { 1. - q };
                assert!(mass > 0.);
                u = ((u - if r { 0. } else { q }) / mass).clamp(0., 0.99999994);
                weight *= f64::from(if r { p } else { 1. - p }) / f64::from(mass);
                leaf |= usize::from(r) << i;
            }
            observed[leaf] += weight / count as f64;
        }
        for (a, b) in observed.iter().zip(expected) {
            assert!((a - b).abs() < 1.0e-5);
        }
        assert!((observed.iter().sum::<f64>() - 1.).abs() < 1.0e-5);
    }
}
