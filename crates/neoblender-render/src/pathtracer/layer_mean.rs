//! Cosine-weighted exit transmission for reciprocal materials. The
//! quadrature depends on lobe parameters, independently of either ray.
//! Keep the direction-dependent exit and returned energy in exit_layer.
use super::{layer_reflection, Lobe};
use std::cell::Cell;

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

// Integrate the joint transmission over mu^2 with the original 16
// midpoints. In particular the two layer means cannot be multiplied.
fn integrate(coat: Option<&Lobe>, spec: Option<&Lobe>) -> f32 {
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
            let expected = integrate(coat, spec).to_bits();
            assert_eq!(transmission(coat, spec).to_bits(), expected);
            assert_eq!(transmission(coat, spec).to_bits(), expected);
        }
    }
}
