// Broad phase for analytic rectangles only. A convex ball containing
// neither side's infinite support plane cannot intersect its rectangle.
#[derive(Clone, Copy, Default)]
pub(crate) struct Ball {
    pub(crate) center: [f32; 3],
    pub(crate) radius2: f32,
}

impl Ball {
    pub(crate) fn build(
        bounds: impl Iterator<Item = ([f32; 3], [f32; 3])>,
        planes: impl Iterator<Item = ([f32; 3], [f32; 3])>,
    ) -> Self {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for (a, b) in bounds {
            for k in 0..3 {
                if !a[k].is_finite() || !b[k].is_finite() || a[k] > b[k] {
                    return Self::default();
                }
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
        }
        let center = std::array::from_fn(|k| 0.5 * hi[k] + 0.5 * lo[k]);
        if center.iter().any(|c| !c.is_finite()) {
            return Self::default();
        }
        let mut radius = f64::INFINITY;
        let mut scale = 1f64;
        for (p, n) in planes {
            if p.iter().chain(&n).any(|x| !x.is_finite()) {
                return Self::default();
            }
            let mut dot = 0f64;
            let mut n2 = 0f64;
            for k in 0..3 {
                scale = scale.max(f64::from(p[k].abs())).max(f64::from(center[k].abs()));
                dot += (f64::from(p[k]) - f64::from(center[k])) * f64::from(n[k]);
                n2 += f64::from(n[k]).powi(2);
            }
            if !(0.99..=1.01).contains(&n2) {
                return Self::default();
            }
            radius = radius.min(dot.abs() / n2.sqrt());
        }
        // Leave room for f32 origin, projection and endpoint rounding.
        let safe = (radius - 256. * f64::from(f32::EPSILON) * scale).max(0.);
        if !safe.is_finite() || safe > 1e15 {
            return Self::default();
        }
        Self {
            center,
            radius2: (safe * safe) as f32,
        }
    }
    #[allow(dead_code)]
    pub(crate) fn excludes(self, o: [f32; 3], d: [f32; 3], t: f32) -> bool {
        if !t.is_finite() || t < 0. || self.radius2 <= 0. {
            return false;
        }
        let mut a = 0.;
        let mut b = 0.;
        for k in 0..3 {
            let v = o[k] - self.center[k];
            a += v * v;
            let w = v + t * d[k];
            b += w * w;
        }
        a < self.radius2 && b < self.radius2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_excluded_plane_hits_and_disable_on_bad_data() {
        let unit = ([0.; 3], [0.; 3]);
        let n = [0., 0., 1.];
        let p = [0., 0., 1.];
        let make = |p, n| Ball::build(std::iter::once(unit), std::iter::once((p, n)));
        let b = make(p, n);
        assert!(b.excludes([0.; 3], n, 0.99));
        for distance in [1., 1.01, f32::INFINITY, f32::NAN, -1.] {
            assert!(!b.excludes([0.; 3], n, distance));
        }
        for (c, u) in [(p, [0.; 3]), (p, [f32::NAN; 3]), ([0.; 3], n), ([f32::INFINITY; 3], n)] {
            assert!(!make(c, u).excludes([0.; 3], n, 0.01));
        }
        let mut state = 1001u32;
        let mut rand = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608. - 1.
        };
        let mut skipped = 0;
        for _ in 0..100000 {
            let normal = [rand(), rand(), rand()];
            let len = normal.iter().map(|a| a * a).sum::<f32>().sqrt();
            if len < 1e-6 {
                continue;
            }
            let normal = normal.map(|x| x / len);
            let b = make(normal, normal);
            let o = [rand(), rand(), rand()];
            let d = [rand(), rand(), rand()];
            let t = rand().abs() * 2.;
            if b.excludes(o, d, t) {
                let project = |q: [f32; 3]| (0..3).map(|i| q[i] * normal[i]).sum::<f32>();
                let dist = (project(normal) - project(o)) / project(d);
                assert!(!(dist >= 0. && dist <= t));
                skipped += 1;
            }
        }
        assert!(skipped > 10000);
    }
}
