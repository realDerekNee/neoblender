//! Cosine-weighted exit transmission for reciprocal materials. The
//! quadrature depends on lobe parameters, independently of either ray.
//! Keep the direction-dependent exit and returned energy in exit_layer.
use super::{lerp, multi_tint, Lobe};
use crate::microfacet::{f0_from_ior, fresnel_dielectric, fresnel_dielectric_fss, lerp_idx, tables, RES};
use std::{cell::Cell, sync::OnceLock};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    coat: Option<[u32; 3]>,
    spec: Option<[u32; 2]>,
}

const SLOTS: usize = 64;
thread_local! {
    // A private, bounded cache for each tracing worker. Check all float
    // bits on every hit, using intrinsic roughness independently of glossy filtering.
    static MEANS: [Cell<Option<(Key, f32)>>; SLOTS] = const { [const { Cell::new(None) }; SLOTS] };
}

#[inline]
pub(super) fn transmission(coat: Option<&Lobe>, spec: Option<&Lobe>) -> f32 {
    let key = Key {
        coat: coat.map(|l| [l.intrinsic, l.eta, l.weight[0]].map(f32::to_bits)),
        spec: spec.map(|l| [l.intrinsic, l.eta].map(f32::to_bits)),
    };
    let [a, b, c] = key.coat.unwrap_or_default();
    let [d, e] = key.spec.unwrap_or_default();
    let hash = a.rotate_left(7) ^ b.rotate_left(13) ^ c.rotate_left(19) ^ d ^ e.rotate_left(23);
    let slot = hash.wrapping_mul(0x9e37_79b9) >> (u32::BITS - SLOTS.ilog2());
    MEANS.with(|means| {
        let entry = &means[slot as usize];
        if let Some((tag, mean)) = entry.get() {
            if tag == key {
                return mean;
            }
        }
        let mean = integrate(coat, spec);
        entry.set(Some((key, mean)));
        mean
    })
}

// Fixed cosine-weighted midpoints. A roughness map can give each ray
// a different alpha, forcing the small exact-key cache to miss. Gather
// the table rows for all 16 directions once and interpolate across
// contiguous lanes on each miss. No additional angular quantization.
const N: usize = 16;
type Ring = [f32; N];
type Taps = [Ring; 2];

struct Quadrature {
    mu: Ring,
    weights: Taps,
    e: [Taps; RES],
    avg: [f32; RES],
    s: Vec<Taps>,
}

impl Quadrature {
    fn new() -> Self {
        let t = tables();
        let mu: Ring = std::array::from_fn(|i| ((i as f32 + 0.5) / N as f32).sqrt());
        let indices = mu.map(|v| lerp_idx(v.sqrt()));
        let gather = |row: usize, pitch: usize, data: &[f32]| {
            [
                indices.map(|(y, _, _)| data[row + y * pitch]),
                indices.map(|(_, y, _)| data[row + y * pitch]),
            ]
        };
        Self {
            mu,
            weights: [indices.map(|(_, _, t)| 1. - t), indices.map(|(_, _, t)| t)],
            e: std::array::from_fn(|r| gather(r * RES, 1, &t.e)),
            avg: *t.e_avg.first_chunk::<RES>().unwrap(),
            s: (0..RES * RES)
                .map(|rz| gather(rz / RES * RES * RES + rz % RES, RES, &t.s_ior))
                .collect(),
        }
    }

    // Same interpolation order as Tables::e, Tables::s_ior and
    // layer_energy, including the weights on individual taps. Applying
    // a shared weight after summation changes the rounded result.
    fn reflection(&self, l: &Lobe) -> Ring {
        let (alpha, eta) = (l.intrinsic, l.eta);
        if alpha == 0. {
            return self.mu.map(|v| fresnel_dielectric(v, eta).0);
        }
        let ior = eta.max(1. / eta);
        let (r0, r1, tr) = lerp_idx(alpha.max(0.).sqrt());
        let (z0, z1, tz) = lerp_idx(((ior - 1.) / (ior + 1.)).abs().sqrt());
        let mut s = [0.; N];
        for (r, wr) in [(r0, 1. - tr), (r1, tr)] {
            for y in 0..2 {
                for (z, wz) in [(z0, 1. - tz), (z1, tz)] {
                    let taps = &self.s[r * RES + z][y];
                    for i in 0..N {
                        s[i] += taps[i] * wr * self.weights[y][i] * wz;
                    }
                }
            }
        }
        let avg = self.avg[r0] * (1. - tr) + self.avg[r1] * tr;
        let multi = multi_tint(fresnel_dielectric_fss(eta), avg);
        let f0 = f0_from_ior(eta);
        std::array::from_fn(|i| {
            let e = |r: usize| self.e[r][0][i] * self.weights[0][i] + self.e[r][1][i] * self.weights[1][i];
            let single = lerp(f0, 1., s[i]);
            lerp(multi, single, e(r0) * (1. - tr) + e(r1) * tr).clamp(0., 1.)
        })
    }
}

// Integrate the joint transmission. The directions are paired before
// reduction: multiplying separate means would lose this correlation.
fn integrate(coat: Option<&Lobe>, spec: Option<&Lobe>) -> f32 {
    static GRID: OnceLock<Quadrature> = OnceLock::new();
    let grid = GRID.get_or_init(Quadrature::new);
    let upper = coat.map_or([0.; N], |l| grid.reflection(l));
    let lower = spec.map_or([0.; N], |l| grid.reflection(l));
    let weight = coat.map_or(0., |c| c.weight[0]);
    let mut coat_sum = 0.;
    let mut spec_sum = 0.;
    for i in 0..N {
        coat_sum += upper[i];
        spec_sum += (1. - weight * upper[i]) * lower[i];
    }
    1. - weight * (coat_sum / N as f32) - spec_sum / N as f32
}

#[cfg(test)]
// Integrate the joint transmission over mu^2 with the original 16
// midpoints. In particular the two layer means cannot be multiplied.
fn reference(coat: Option<&Lobe>, spec: Option<&Lobe>) -> f32 {
    use super::layer_reflection;
    let mut coat_sum = 0.;
    let mut spec_sum = 0.;
    for i in 0..16 {
        let mu = ((i as f32 + 0.5) / 16.).sqrt();
        let r = coat.map_or(0., |l| layer_reflection(l.intrinsic, mu, l.eta));
        coat_sum += r;
        if let Some(l) = spec {
            spec_sum += (1. - coat.map_or(0., |c| c.weight[0]) * r) * layer_reflection(l.intrinsic, mu, l.eta);
        }
    }
    1. - coat.map_or(0., |c| c.weight[0]) * (coat_sum / 16.) - spec_sum / 16.
}

#[test]
fn packed_directions_match_scalar_lookups_bit_for_bit() {
    let grid = Quadrature::new();
    let mut l = super::EMPTY_LOBE;
    for i in 0..1031 {
        let roughness = ((i * 157) % 1031) as f32 / 1030.;
        l.intrinsic = roughness * roughness;
        for eta in [0.61, 1., 1.33, 1.5, 1.79, 2.417, 1. + roughness * 3.] {
            l.eta = eta;
            let expected = grid
                .mu
                .map(|mu| super::layer_reflection(l.intrinsic, mu, eta).to_bits());
            assert_eq!(grid.reflection(&l).map(f32::to_bits), expected);
        }
    }
}

#[test]
fn cached_layers_match_quadrature_after_eviction() {
    use super::EMPTY_LOBE;
    for index in (0..257).chain((0..257).rev()) {
        let upper = Lobe {
            intrinsic: (index % 13) as f32 / 15.,
            eta: 1.5,
            weight: [(index % 5) as f32 / 4.; 3],
            ..EMPTY_LOBE
        };
        let lower = Lobe {
            intrinsic: (index % 17) as f32 / 16.,
            eta: 1. + (index % 7) as f32 / 8.,
            ..EMPTY_LOBE
        };
        for (coat, spec) in [(None, Some(&lower)), (Some(&upper), None), (Some(&upper), Some(&lower))] {
            let expected = reference(coat, spec).to_bits();
            assert_eq!(transmission(coat, spec).to_bits(), expected);
            assert_eq!(transmission(coat, spec).to_bits(), expected);
        }
    }
}
