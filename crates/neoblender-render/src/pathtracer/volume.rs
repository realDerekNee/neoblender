//! Single bounded medium. The box is independent of triangle visibility:
//! clip each camera, reflected, refracted, and shadow segment separately.
use super::{add, dot, scale, sub};
use neoblender_ir::FogBox;

type V = [f32; 3];

pub(super) fn segment(b: &FogBox, o: V, d: V, end: f32) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (0.0_f32, end);
    for i in 0..3 {
        let q = b.center[i] - o[i];
        let r = 0.5 * b.size[i];
        if d[i].abs() < 1e-12 {
            if q.abs() > r {
                return None;
            }
        } else {
            let a = (q - r) / d[i];
            let z = (q + r) / d[i];
            lo = lo.max(a.min(z));
            hi = hi.min(a.max(z));
        }
    }
    (hi > lo).then_some((lo, hi))
}

/// Domain-warped bands with a soft envelope. Same scalar field as the
/// Metal shader and Blender density graph, including the animation phase.
pub(super) fn density(b: &FogBox, p: V) -> f32 {
    if b.smoke_scale == 0. {
        return 1.;
    }
    let offset = sub(p, b.center);
    let q = scale(offset, b.smoke_scale);
    let t = b.phase;
    let e = (dot(q, [-5.1, 8.3, 6.4]) + t).sin();
    let d = (dot(q, [4.7, 2.8, -4.3]) - t + 0.48 * e).sin();
    let c = (dot(q, [2.2, -1.7, 3.6]) + 0.7 * t + 0.68 * d).sin();
    let a = (dot(q, [-0.85, 1.4, 0.8]) - 0.6 * t + 0.92 * c).sin();
    let wave = 0.5 + 0.5 * (dot(q, [0.35, 0.32, 1.9]) + t + 1.45 * a).sin();
    let edge = (0..3).map(|i| 2. * offset[i].abs() / b.size[i]).fold(0.0_f32, f32::max);
    wave * wave * (3. * (1. - edge)).clamp(0., 1.)
}

pub(super) fn transmit(b: Option<&FogBox>, sigma: V, o: V, d: V, end: f32) -> V {
    let depth = if let Some(b) = b {
        let Some((lo, hi)) = segment(b, o, d, end) else {
            return [1.; 3];
        };
        if b.smoke_scale > 0. {
            // Bounded midpoint quadrature only for extinction. The source
            // term still uses the pointwise field at the random scatter.
            let step = (hi - lo) / 16.;
            step * (0..16)
                .map(|i| density(b, add(o, scale(d, lo + (i as f32 + 0.5) * step))))
                .sum::<f32>()
        } else {
            hi - lo
        }
    } else if !end.is_finite() {
        return [0.; 3];
    } else {
        end
    };
    sigma.map(|s| (-s * depth).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn slab() -> FogBox {
        FogBox {
            center: [0.; 3],
            size: [2., 4., 6.],
            smoke_scale: 0.,
            phase: 0.,
        }
    }
    #[test]
    fn endpoints_and_parallel_rays() {
        let b = slab();
        let x = [1., 0., 0.];
        assert_eq!(segment(&b, [-3., 0., 0.], x, f32::INFINITY), Some((2., 4.)));
        assert_eq!(segment(&b, [0.; 3], x, 0.3), Some((0., 0.3)));
        assert_eq!(segment(&b, [-3., 0., 0.], x, 1.9), None);
        assert_eq!(segment(&b, [-3., 2.1, 0.], x, f32::INFINITY), None);
        assert_eq!(
            transmit(Some(&b), [1., 0., 0.5], [-3., 0., 0.], x, f32::INFINITY),
            [(-2f32).exp(), 1., (-1f32).exp()]
        );
    }
    #[test]
    fn smoke_reciprocity_and_drift() {
        let mut b = slab();
        b.smoke_scale = 1.8;
        let f = |b: &FogBox, s: f32| transmit(Some(b), [1.; 3], [-s, 0., 0.], [s, 0., 0.], 2.)[0];
        let t = f(&b, 1.);
        assert!(t > 0. && t < 1. && (t - f(&b, -1.)).abs() < 1e-6);
        b.phase = 0.75;
        assert!((f(&b, 1.) - t).abs() > 0.01);
        assert_eq!(density(&b, [1., 0., 0.]), 0.);
    }
}
