//! Bounded media with optional shell and liquid. Medium intervals are independent of surface visibility:
//! clip each camera, reflected, refracted, and shadow segment separately.
use super::{add, dot, scale, sub};
use neoblender_ir::FogBox;

type V = [f32; 3];

/// A pilot identifies *where* to integrate. It is too noisy to be a detail
/// layer. Only restore raw transport on a resolved highlight, including the
/// dark samples between bright lobes. The support must itself be well sampled.
fn restore_glints(dst: &mut [V], raw: &[V], width: usize, counts: &[u16]) {
    use rayon::prelude::*;
    let height = dst.len() / width;
    dst.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for (x, smooth) in row.iter_mut().enumerate() {
            let i = y * width + x;
            let n = counts[i];
            if n < 512 {
                continue;
            }
            let mut peak: f32 = 0.;
            for v in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let j = v * width + u;
                    if counts[j] >= 512 {
                        peak = peak.max(super::maxc(raw[j]));
                    }
                }
            }
            // Fade in over one stop around scene-linear white. Do not
            // sharpen a high-variance flat patch simply because it received
            // more samples. Neither colours nor residuals are copied.
            let gain = ((peak - 0.75) / 0.75).clamp(0., 1.);
            let weight = gain * (n as f32 / 2048.).sqrt().min(1.);
            *smooth = add(*smooth, scale(sub(raw[i], *smooth), weight));
        }
    });
}

/// Soft shrinkage of this pixel's own Monte Carlo residual in linear light.
/// Preserve fine transport detail lost by the denoiser. The weight follows
/// the standard error of a sample mean and is bounded in deep shadows.
/// No random grain, external image or neighbourhood transfer.
pub(super) fn refine(dst: &mut [V], raw: &[V], b: &FogBox, spp: u32, width: usize, counts: &[u16]) {
    use rayon::prelude::*;
    if width == 0 || dst.is_empty() || raw.len() != dst.len() {
        return;
    }
    // Focused renders use the actual per-pixel budgets. Do not add
    // independent Monte Carlo noise back on top of denoised fog.
    if counts.len() == dst.len() {
        if b.liquid.is_some() && b.voxels.is_empty() {
            restore_glints(dst, raw, width, counts);
        }
        return;
    }
    const N: usize = 12;
    // A relative error estimate from linear, unexposed luminance. Only the
    // gain is shared across pixels. Interpolate it to avoid block boundaries.
    let height = dst.len() / width;
    let nx = width.div_ceil(N);
    let ny = height.div_ceil(N);
    let lum = |v: V| dot(v, [0.2126, 0.7152, 0.0722]);
    let base = (spp as f32 / 2048.).sqrt().min(0.5);
    let plume = !b.voxels.is_empty();
    let liquid = b.liquid.is_some();
    let gains: Vec<_> = (0..nx * ny)
        .into_par_iter()
        .map(|i| {
            let x = i % nx * N;
            let y = i / nx * N;
            let w = N.min(width - x);
            let h = N.min(height - y);
            let mut e = 0.;
            // A high residual RMS alone cannot distinguish independent
            // sampling noise from a line lost in reconstruction. Estimate
            // its strongest directional lag-one correlation on this tile.
            let mut cross = [0.; 4];
            let mut previous = [0.; N + 2];
            for j in y..y + h {
                let off = j * width + x;
                let mut current = [0.; N + 2];
                for (i, (&a, &r)) in dst[off..off + w].iter().zip(&raw[off..off + w]).enumerate() {
                    let l = lum(a);
                    let d = ((lum(r) - l) / (l + 0.003)).clamp(-1., 2.);
                    e += d * d;
                    if liquid && !plume {
                        cross[0] += d * current[i];
                        cross[1] += d * previous[i];
                        cross[2] += d * previous[i + 1];
                        cross[3] += d * previous[i + 2];
                        current[i + 1] = d;
                    }
                }
                previous = current;
            }
            let rms = (e / (w * h) as f32).sqrt();
            // A near-field scattering estimate has high variance in sparse
            // plumes. Transmission through an interface instead loses genuine
            // subpixel features when the network smooths high variance areas.
            let k = if plume {
                (0.16 / rms.max(0.035)).sqrt().clamp(0.48, 1.9)
            } else if liquid {
                // A two-pixel line already has 1/2 support. Keep all of
                // its gain. Limit the variance of unsupported residuals
                // to 4/5 of the old value, without copying any RGB values.
                let support = (2. * cross.into_iter().fold(0., f32::max) / e.max(1e-20)).min(1.);
                let k = (0.76 * (rms / 0.17).sqrt()).clamp(0.58, 1.13);
                k / (1. + 0.25 * (1. - support)).sqrt()
            } else {
                (0.64 * (0.052 / rms.max(0.02)).sqrt()).clamp(0.25, 1.10)
            };
            (base * k).min(0.6)
        })
        .collect();
    let axis = |x: usize, n: usize| {
        let t = ((x as f32 + 0.5) / N as f32 - 0.5).clamp(0., (n - 1) as f32);
        let a = t as usize;
        (a, (a + 1).min(n - 1), t - a as f32)
    };
    dst.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let (a, b, v) = axis(y, ny);
        for (x, smooth) in row.iter_mut().enumerate() {
            let (lo, hi, t) = axis(x, nx);
            let blend = |j: usize| gains[j * nx + lo] * (1. - t) + gains[j * nx + hi] * t;
            let mut gain = blend(a) * (1. - v) + blend(b) * v;
            // In bright scattering regions a low *relative* variance can
            // conceal a large absolute residual. Roll off just that residual,
            // leaving the reconstructed highlight (and its edges) intact.
            let peak = super::maxc(*smooth).max(0.);
            if plume || liquid {
                let power = peak * peak;
                let amount = if plume { 0.29 } else { 0.26 };
                gain *= 1. - amount * power / (power + 0.16);
            }
            let delta = sub(raw[y * width + x], *smooth);
            // A lone positive sample beside a thin highlight is unreliable.
            // Keep the original limit on a supported line or edge. Neighbours
            // decide confidence only. No neighbour's colour is copied.
            let mut knee = if plume { 0.25 } else { 0.55 };
            if liquid && super::maxc(delta) > 0.45 * (peak + 0.003) {
                let i = y * width + x;
                let sides = [
                    i - usize::from(x > 0),
                    i + usize::from(x + 1 < width),
                    i - width * usize::from(y > 0),
                    i + width * usize::from(y + 1 < height),
                ];
                // A clamped coordinate on the film edge is this very
                // sample. It cannot corroborate its own radiance.
                let support = sides
                    .into_iter()
                    .filter(|&j| j != i)
                    .map(|j| super::maxc(raw[j]))
                    .fold(0., f32::max);
                let excess = ((super::maxc(raw[i]) - support) / (peak + 0.003)).clamp(0., 1.);
                knee *= 1. - 0.7 * excess;
            }
            let limit = knee * (peak + 0.003);
            let mag = super::maxc(delta.map(f32::abs)) * gain;
            let weight = gain * limit / (limit * limit + mag * mag).sqrt();
            *smooth = add(*smooth, scale(delta, weight));
        }
    });
}

/// The incoming event selects the depth counter (Cycles path_state_continuation_probability).
pub(super) fn roulette_depth(after_alpha: bool, bounce: u32, transparent: u32) -> bool {
    (if after_alpha { transparent } else { bounce }) > 1
}

/// State on the branch which reaches the emitter without scattering.
/// 'mass' is a probability, not transmittance. At every null surface the
/// surviving throughput is compensated. At the final lamp there is no
/// surface shader to divide out roulette. Clamp *before* marginalizing.
struct Forward {
    tp: V,
    mass: f32,
}
impl Forward {
    fn roulette(&self) -> f32 {
        super::maxc(self.tp).clamp(0., 1.).sqrt()
    }
    fn advance(&mut self, tr: V, albedo: V, active: bool, sample: bool, boundary: bool) -> f32 {
        let rr = self.roulette();
        let mut q = 1.;
        if active && sample {
            q = dot(flight_channels(self.tp, tr, albedo), tr).clamp(0., 1.);
        }
        if boundary {
            q *= rr;
        }
        self.mass *= q;
        self.tp = scale(super::mul(self.tp, tr), 1. / q.max(1e-30));
        if active && !boundary {
            rr
        } else {
            1.
        }
    }
}

fn next_box(hit: Option<(f32, f32)>, at: f32, hi: f32) -> (bool, f32) {
    match hit {
        Some((a, _)) if at < a => (false, a),
        Some((_, b)) if at < b => (true, b),
        _ => (false, hi),
    }
}

/// Replay the terminal segment only. Null volume boundaries preserve the
/// incoming flags. This is a Cycles compatibility estimator for its capped
/// indirect lighting, not an extra absorption coefficient.
#[cfg(test)]
pub(super) fn forward_emitter(b: &FogBox, o: V, d: V, end: f32, tp: V, c: V, sigma: V, sample: bool) -> V {
    let transport = super::Transport::resolve(&neoblender_ir::Scene::default());
    forward_emitter_with_limit(transport.indirect, b, o, d, end, tp, c, sigma, sample)
}

pub(super) fn forward_emitter_with_limit(limit: f32, b: &FogBox, o: V, d: V, end: f32, tp: V, c: V, sigma: V, sample: bool) -> V {
    let Some((lo, hi)) = segment(b, o, d, end) else {
        return c;
    };
    let mut state = Forward { tp, mass: 1. };
    if lo > 0. {
        state.advance([1.; 3], [0.; 3], false, false, true);
    }
    let mut lamp = 1.;
    if let Some(l) = &b.liquid {
        let wall = bounds(l.shell_center, l.shell_size, o, d, hi);
        let wet = bounds(l.center, l.size, o, d, hi);
        let mut at = lo;
        while at < hi {
            let ((shell, a), (liquid, z)) = if let Some(mesh) = l.interfaces.as_ref().filter(|_| wall.is_some()) {
                let s = mesh.shell.crossings(o, d, at, hi);
                let w = mesh.liquid.crossings(o, d, at, hi);
                ((s.inside, s.next.min(hi)), (w.inside, w.next.min(hi)))
            } else {
                (next_box(wall, at, hi), next_box(wet, at, hi))
            };
            let stop = a.min(z);
            let scatter = if liquid {
                l.scatter
            } else if shell {
                [0.; 3]
            } else {
                sigma
            };
            let ext = if liquid { add(scatter, l.absorb) } else { scatter };
            let tr = scale(ext, at - stop).map(f32::exp);
            let albedo = std::array::from_fn(|i| scatter[i] / ext[i].max(1e-30));
            lamp = state.advance(
                tr,
                albedo,
                super::maxc(ext) > 0.,
                sample && super::maxc(scatter) > 0.,
                stop < end,
            );
            at = stop;
        }
    } else {
        // No second density march for the single-scatter plume.
        let tr = if sample {
            transmit(Some(b), sigma, o, d, end)
        } else {
            [1.; 3]
        };
        lamp = state.advance(tr, [1.; 3], super::maxc(sigma) > 0., sample, hi < end);
    }
    // Keep terminal survival in the open control and reference profiles.
    // Like the outer accumulator, neither profile caps indirect energy.
    if limit <= 0. || super::physics_unclamped() {
        return scale(c, lamp);
    }
    let sum = c.iter().map(|v| v.abs()).sum::<f32>();
    scale(c, lamp * (limit * state.mass / sum.max(1e-30)).min(1.))
}

pub(super) fn segment(b: &FogBox, o: V, d: V, end: f32) -> Option<(f32, f32)> {
    bounds(b.center, b.size, o, d, end)
}
fn bounds(center: V, size: V, o: V, d: V, end: f32) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (0.0_f32, end);
    for i in 0..3 {
        let q = center[i] - o[i];
        let r = 0.5 * size[i];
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

fn grid(b: &FogBox, p: V) -> f32 {
    use neoblender_ir::FOG_GRID as N;
    let f: V = std::array::from_fn(|i| {
        (((p[i] - b.center[i]) / b.size[i] + 0.5) * N[i] as f32 - 0.5).clamp(0., N[i] as f32 - 1.)
    });
    let [x, y, z] = std::array::from_fn(|i| (f[i] as usize).min(N[i] - 2));
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let line = |j: usize, k: usize| {
        let i = x + N[0] * (j + N[1] * k);
        mix(b.voxels[i] as f32, b.voxels[i + 1] as f32, f[0] - x as f32)
    };
    let plane = |k| mix(line(y, k), line(y + 1, k), f[1] - y as f32);
    mix(plane(z), plane(z + 1), f[2] - z as f32) / 255.
}
fn steps(b: &FogBox, length: f32) -> u32 {
    if b.voxels.is_empty() {
        return 16;
    }
    let cap = b.steps.clamp(4, 64);
    ((length * cap as f32 / 4.).ceil() as u32).clamp(4, cap)
}
pub(super) fn inside(p: V, c: V, size: V) -> bool {
    (0..3).all(|j| (p[j] - c[j]).abs() <= size[j] * 0.5)
}
fn in_liquid(l: &neoblender_ir::Liquid, p: V) -> bool {
    inside(p, l.center, l.size) && l.interfaces.as_ref().is_none_or(|m| m.liquid.contains(p))
}
pub(super) fn source(b: &FogBox, sigma: V, p: V) -> V {
    if let Some(l) = &b.liquid {
        if in_liquid(l, p) {
            return l.scatter;
        }
        if inside(p, l.shell_center, l.shell_size) && l.interfaces.as_ref().is_none_or(|m| m.shell.contains(p)) {
            return [0.; 3];
        }
    }
    scale(sigma, density(b, p))
}
pub(super) fn phase(b: Option<&FogBox>, p: V, g: f32) -> f32 {
    b.and_then(|b| b.liquid.as_ref())
        .filter(|l| in_liquid(l, p))
        .map_or(g, |l| l.g)
}

/// The glossy filter needs the physical phase probability, even if the
/// direction came from a mixture and emitter MIS skips the immediate hit.
pub(super) fn filter_pdf(b: Option<&FogBox>, p: V, g: f32, d: V, wo: V, previous: f32) -> f32 {
    previous.min(super::hg_phase(dot(d, wo), phase(b, p, g)))
}

// Non-overlapping intervals along a complete segment, in front-to-back order.
// Clear glass displaces the exterior medium. The liquid replaces neither wall.
fn spans(l: &neoblender_ir::Liquid, o: V, d: V, end: f32, lo: f32, hi: f32) -> [(f32, f32); 3] {
    let (s, t) = bounds(l.shell_center, l.shell_size, o, d, end).unwrap_or((hi, hi));
    let (u, v) = bounds(l.center, l.size, o, d, end).unwrap_or((t, t));
    [(lo, s), (u, v), (t, hi)]
}
// Channel probabilities must reflect both the incoming path and the current
// interval. The deterministic forward-emitter estimator uses the same law.
fn flight_channels(tp: V, tr: V, albedo: V) -> V {
    let prior: V = std::array::from_fn(|i| tp[i].abs() * (tr[i] + albedo[i] * (1. - tr[i]) * tp[i]));
    let sum = prior.iter().sum::<f32>();
    if sum > 1e-20 {
        scale(prior, 1. / sum)
    } else {
        [1. / 3.; 3]
    }
}

/// Give rare bright reflected paths a chance to appear before estimating
/// the scatter fraction. Keep the pilot independent of packet size.
pub(crate) fn pilot_samples(mesh: bool) -> u32 {
    #[cfg(test)]
    if let Some(v) = std::env::var("NB_GUIDE_STEP").ok().and_then(|x| x.parse::<u32>().ok()) {
        assert!(v.is_power_of_two() && (4..=128).contains(&v));
        return v;
    }
    // Early estimates near curved interfaces are dominated by a few
    // high-weight reflection paths. Do not feed that variance back into
    // subsequent escape probabilities before a complete 64-sample block.
    if mesh { 64 } else { 16 }
}

/// Statistics used only for sampling the next primary volume flight.
/// They do not modify the radiance of a completed path or the denoiser.
#[derive(Default)]
pub(super) struct PrimarySample {
    pub prior: Option<V>,
    pub tau: f32,
    pub scatter: bool,
    pub direct: V,
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrimaryHistory {
    scattered: V,
    total: V,
    depth: f32,
    transmitted: u32,
}

impl PrimaryHistory {
    pub fn prior(&self) -> V {
        if super::maxc(self.total) <= 1e-12 {
            return [-1.; 3];
        }
        let lost = if self.transmitted > 0 {
            -(-self.depth / self.transmitted as f32).exp_m1()
        } else {
            1.
        };
        std::array::from_fn(|i| {
            (self.scattered[i] / self.total[i].max(1e-12)).clamp(0., 1.) / lost.max(1e-6)
        })
    }

    pub fn record(&mut self, sample: &PrimarySample, rgb: V) {
        self.total = add(self.total, rgb);
        if sample.scatter {
            self.scattered = add(self.scattered, rgb);
        } else {
            self.scattered = add(self.scattered, sample.direct);
            self.depth += sample.tau;
            self.transmitted += 1;
        }
    }
}

// Keep path selection independent of the current draw. Filter only
// probability statistics, never the film. The optical depth belongs to
// the centre ray, not the adjoining medium on the far side of an edge.
pub(super) fn primary_priors(history: &[PrimaryHistory], w: usize) -> Vec<V> {
    use rayon::prelude::*;
    // Gaussian, sigma 1.5 px. The normalizer cancels in the ratio.
    let kernel: [f32; 6] = std::array::from_fn(|r| (-((r*r) as f32) / 4.5).exp());
    let filter = |src: &[PrimaryHistory], index: usize, x: usize, n: usize, step: usize| {
        let mut p = src[index];
        p.total = [0.; 3];
        p.scattered = [0.; 3];
        for u in x.saturating_sub(5)..=(x + 5).min(n - 1) {
            let item = &src[index - x * step + u * step];
            let weight = kernel[u.abs_diff(x)];
            p.scattered = add(p.scattered, scale(item.scattered, weight));
            p.total = add(p.total, scale(item.total, weight));
        }
        p
    };
    let tmp: Vec<_> = (0..history.len()).into_par_iter().map(|i| filter(history, i, i % w, w, 1)).collect();
    let h = history.len() / w;
    (0..history.len()).into_par_iter().map(|i| filter(&tmp, i, i / w, h, w).prior()).collect()
}

// First sample scatter vs escape; on escape, remap only that variate. The
// other one stays independent for eventual channel selection in a later span.
// Charging transmission by the actual escape PDF matters under a subsequent
// nonlinear indirect-light cap even if two proposals agree without the cap.
fn flight_span(
    ext: V, scatter: V, len: f32, tp: V, weight: &mut V, select: f32, draw: &mut f32,
    prior: Option<V>,
) -> Option<f32> {
    let tr = scale(ext, -len).map(f32::exp);
    if super::maxc(scatter) <= 0. {
        *weight = super::mul(*weight, tr);
        return None;
    }
    let albedo = std::array::from_fn(|i| scatter[i] / ext[i].max(1e-30));
    let channel = flight_channels(super::mul(tp, *weight), tr, albedo);
    let lost = tr.map(|x| 1. - x);
    // A conditional exponential in each non-empty channel, and a separate
    // atom at the surface. Changing that atom changes BOTH denominators.
    let prob = if let Some(prior) = prior {
        let max_loss = super::maxc(lost);
        std::array::from_fn(|i| {
            if lost[i] <= 0. {
                return 0.;
            }
            let guided = if prior[0] < 0. { 0.5 } else { (prior[i] * max_loss).min(1.) };
            0.25 * lost[i] + 0.75 * guided
        })
    } else {
        lost
    };
    let mass = super::mul(channel, prob);
    let p = mass.iter().sum::<f32>().clamp(0., 1.);
    if *draw >= p || p <= 0. {
        let inv = 1. / (1. - p).max(1e-30);
        *draw = ((*draw - p) * inv).min(0.99999994);
        *weight = super::mul(*weight, scale(tr, inv));
        return None;
    }
    let r = select.min(0.99999994) * p;
    let mut k = if r < mass[0] {
        0
    } else if r < mass[0] + mass[1] {
        1
    } else {
        2
    };
    if mass[k] <= 0. {
        k = mass.iter().position(|x| *x > 0.).unwrap();
    }
    let dt = (-(1. - (*draw / p) * (1. - tr[k])).max(1e-30).ln() / ext[k].max(1e-30)).min(len);
    let through = scale(ext, -dt).map(f32::exp);
    let channel = if prior.is_some() {
        std::array::from_fn(|i| mass[i] / lost[i].max(1e-30))
    } else {
        channel
    };
    let density = dot(channel, super::mul(ext, through));
    *weight = super::mul(*weight, scale(super::mul(scatter, through), 1. / density.max(1e-30)));
    Some(dt)
}

/// A volume-only interface is a continuation event even when it has no
/// BSDF. Combine the conditional roulette probabilities up to the real
/// surface or scatter. Only one draw is needed there. Use the compensated
/// throughput to choose channels in subsequent intervals, but leave the
/// accumulated weight uncompensated until that draw succeeds.
fn liquid_flight(
    tp: V,
    l: &neoblender_ir::Liquid,
    o: V,
    d: V,
    interval: (f32, f32),
    end: f32,
    sigma: V,
    g: f32,
    u: [f32; 4],
    mut primary: Option<&mut PrimarySample>,
    mass: &mut Option<f32>,
) -> (V, Option<(f32, V)>) {
    let (mut at, hi) = interval;
    let wall = bounds(l.shell_center, l.shell_size, o, d, hi);
    let wet = bounds(l.center, l.size, o, d, hi);
    let mut weight = [1.; 3];
    let mut draw = u[1];
    let enter = |weight: V, mass: &mut Option<f32>| {
        if let Some(q) = mass {
            let carry = scale(tp, 1. / q.max(1e-30));
            *q *= super::maxc(super::mul(carry, weight)).clamp(0., 1.).sqrt();
            carry
        } else {
            tp
        }
    };
    if at > 0. {
        enter(weight, mass);
    }
    while at < hi {
        let ((shell, a), (liquid, z)) = if let Some(mesh) = l.interfaces.as_ref().filter(|_| wall.is_some()) {
            let s = mesh.shell.crossings(o, d, at, hi);
            let w = mesh.liquid.crossings(o, d, at, hi);
            ((s.inside, s.next.min(hi)), (w.inside, w.next.min(hi)))
        } else {
            (next_box(wall, at, hi), next_box(wet, at, hi))
        };
        let stop = a.min(z);
        let carry = enter(weight, mass);
        if liquid || !shell {
            let (ext, scatter, anisotropy) = if liquid {
                (add(l.scatter, l.absorb), l.scatter, l.g)
            } else {
                (sigma, sigma, g)
            };
            let prior = primary.as_deref_mut().and_then(|p| {
                p.tau += (stop - at) * super::maxc(ext);
                p.prior
            });
            if let Some(dt) = flight_span(ext, scatter, stop - at, carry, &mut weight, u[0], &mut draw, prior) {
                return (weight, Some((at + dt, direction(d, anisotropy, u))));
            }
        }
        at = stop;
    }
    if hi < end {
        enter(weight, mass);
    }
    (weight, None)
}

/// Trilinear cells, analytic bands or homogeneous density in the outer domain.
pub(super) fn density(b: &FogBox, p: V) -> f32 {
    if b.voxels.len() == neoblender_ir::FOG_GRID.iter().product::<usize>() {
        return grid(b, p);
    }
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

// Beer-Lambert at infinity is a channel-wise limit. Avoid 0 * infinity.
#[inline]
pub(super) fn fog_transmittance(sigma: [f32; 3], distance: f32) -> [f32; 3] {
    if distance.is_finite() {
        sigma.map(|s| (-s * distance).exp())
    } else {
        sigma.map(|s| if s == 0.0 { 1.0 } else { 0.0 })
    }
}

#[test]
fn physics_fog_infinite_clear_channel() {
    let sigma = [0., 0.5, 1.];
    assert_eq!(fog_transmittance(sigma, f32::INFINITY), [1., 0., 0.]);
    assert_eq!(fog_transmittance(sigma, 2.), [1., (-1.0f32).exp(), (-2.0f32).exp()]);
}

#[test]
fn infinite_flight_marginalizes_clear_channels() {
    let inf = f32::INFINITY;
    let o = [0.; 3];
    let d = [0., 0., 1.];
    for (sigma, expected) in [
        ([0., 0.5, 1.], [3., 0., 0.]),
        ([0., 1., 0.], [1.5, 0., 1.5]),
        ([0.; 3], [1.; 3]),
    ] {
        let (weight, scatter) = flight([1.; 3], None, sigma, o, d, inf, 0., [0.1, 0.4, 0.5, 0.2], &mut None);
        assert!(scatter.is_none());
        assert_eq!(weight, expected);
    }
}

pub(super) fn transmit(b: Option<&FogBox>, sigma: V, o: V, d: V, end: f32) -> V {
    let depth = if let Some(b) = b {
        let Some((lo, hi)) = segment(b, o, d, end) else {
            return [1.; 3];
        };
        if let Some(l) = &b.liquid {
            let (outer, wet) = if let Some(mesh) = &l.interfaces {
                let wall = mesh.shell.crossings(o, d, lo, hi).distance;
                ((hi - lo - wall).max(0.), mesh.liquid.crossings(o, d, lo, hi).distance)
            } else {
                let [near, liquid, far] = spans(l, o, d, end, lo, hi);
                (
                    (near.1 - near.0).max(0.) + (far.1 - far.0).max(0.),
                    (liquid.1 - liquid.0).max(0.),
                )
            };
            return add(scale(sigma, outer), scale(add(l.scatter, l.absorb), wet)).map(|s| (-s).exp());
        }
        if b.smoke_scale > 0. {
            // Bounded midpoint quadrature only for extinction. The source
            // term still uses the pointwise field at the random scatter.
            let n = steps(b, hi - lo);
            let step = (hi - lo) / n as f32;
            step * (0..n)
                .map(|i| density(b, add(o, scale(d, lo + (i as f32 + 0.5) * step))))
                .sum::<f32>()
        } else {
            hi - lo
        }
    } else {
        end
    };
    fog_transmittance(sigma, depth)
}

/// Sample an indirect continuation. The RGB mixture is normalized separately
/// for a real scatter (density) and for a ray reaching the surface (mass).
/// Smoke has piecewise-constant extinction in the same cells as transmit.
#[cfg(test)]
pub(super) fn flight(
    tp: V,
    b: Option<&FogBox>,
    sigma: V,
    o: V,
    d: V,
    end: f32,
    g: f32,
    u: [f32; 4],
    mass: &mut Option<f32>,
) -> (V, Option<(f32, V)>) {
    flight_with_primary(tp, b, sigma, o, d, end, g, u, None, mass)
}

pub(super) fn flight_with_primary(
    tp: V,
    b: Option<&FogBox>,
    sigma: V,
    o: V,
    d: V,
    end: f32,
    g: f32,
    u: [f32; 4],
    primary: Option<&mut PrimarySample>,
    mass: &mut Option<f32>,
) -> (V, Option<(f32, V)>) {
    let (lo, hi) = match b {
        Some(b) => match segment(b, o, d, end) {
            Some(seg) => seg,
            None => {
                *mass = None;
                return ([1.; 3], None);
            }
        },
        None => (0., end),
    };
    if let Some(l) = b.and_then(|b| b.liquid.as_ref()) {
        return liquid_flight(tp, l, o, d, (lo, hi), end, sigma, g, u, primary, mass);
    }
    let rate = sigma[((u[0] * 3.) as usize).min(2)];
    let target = if rate > 0. {
        -(1. - u[1]).max(1e-8).ln() / rate
    } else {
        f32::INFINITY
    };
    let mut mass = hi - lo;
    let mut t = lo + target;
    if let Some(b) = b.filter(|b| b.smoke_scale > 0.) {
        let n = steps(b, mass);
        let dt = mass / n as f32;
        mass = 0.;
        for i in 0..n {
            let start = lo + i as f32 * dt;
            let rho = density(b, add(o, scale(d, start + 0.5 * dt)));
            let after = mass + dt * rho;
            if target < after {
                t = start + (target - mass) / rho;
                mass = after;
                break;
            }
            mass = after;
        }
    }
    let norm = |w: V| scale(w, 3. / (w[0] + w[1] + w[2]).max(1e-30));
    if target >= mass {
        let tr = fog_transmittance(sigma, mass);
        return (norm(tr), None);
    }
    let w = norm(sigma.map(|s| s * (-s * target).exp()));
    (w, Some((t, direction(d, g, u))))
}
fn direction(d: V, g: f32, u: [f32; 4]) -> V {
    let cos_theta = if g.abs() < 1e-3 {
        1. - 2. * u[2]
    } else {
        let s = (1. - g * g) / (1. - g + 2. * g * u[2]);
        ((1. + g * g - s * s) / (2. * g)).clamp(-1., 1.)
    };
    let sin_theta = (1. - cos_theta * cos_theta).max(0.).sqrt();
    let (sp, cp) = (std::f32::consts::TAU * u[3]).sin_cos();
    let (a, b) = super::make_frame(d);
    let wo = super::normalize(super::to_world([sin_theta * cp, sin_theta * sp, cos_theta], a, b, d));
    wo
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alpha_pass_uses_incoming_depth_for_roulette() {
        assert!(!roulette_depth(false, 1, 4));
        assert!(roulette_depth(false, 2, 0));
        assert!(!roulette_depth(true, 3, 1));
        assert!(roulette_depth(true, 0, 2));
    }

    fn slab() -> FogBox {
        FogBox {
            voxels: Vec::new(),
            steps: 0,
            liquid: None,
            center: [0.; 3],
            size: [2., 4., 6.],
            smoke_scale: 0.,
            phase: 0.,
        }
    }
    fn bottle() -> FogBox {
        let mut b = slab();
        b.liquid = Some(neoblender_ir::Liquid {
            interfaces: None,
            center: [0.; 3],
            size: [0.8; 3],
            shell_center: [0.; 3],
            shell_size: [1.6; 3],
            scatter: [0.6, 0.35, 0.2],
            absorb: [0.1, 0.85, 1.4],
            g: 0.45,
            guide: None,
            ior: 1.5,
        });
        b
    }

    #[test]
    fn linear_refinement_has_no_synthetic_detail_and_limits_outliers() {
        let mut a = vec![[0.03; 3]; 17 * 13];
        let mut raw = a.clone();
        refine(&mut a, &raw, &slab(), 96, 17, &[]);
        assert_eq!(a, raw);
        raw[220] = [1000.; 3];
        raw[87] = [0.032; 3];
        refine(&mut a, &raw, &slab(), 96, 17, &[]);
        assert!(a[220][0] < 0.05 && a[220][0] > 0.03);
        assert!(a[87][0] > 0.03 && a[87][0] < 0.032);
        assert_eq!(a[86], [0.03; 3]);
    }

    // The R7 default scene carries Cycles' indirect limit of 10.
    // Only the two explicit physics controls bypass authored limits.
    fn expected_forward(open: f32, capped: f32) -> f32 {
        let flag = |k| neoblender_ir::envvar::var(k).as_deref() == Ok("1");
        if flag("PHYSICS_REFERENCE") || flag("PHYSICS_UNCLAMPED") {
            open
        } else {
            capped
        }
    }

    #[test]
    fn forward_respects_scene_clamp_including_zero_without_caching() {
        use neoblender_ir::{CyclesSettings, Scene};
        let b = slab();
        for (cap, expected) in [(10., 5.), (0., 10.), (4., 2.), (10., 5.)] {
            let settings = CyclesSettings { sample_clamp_indirect: cap, ..Default::default() };
            let scene = Scene { cycles: Some(settings), ..Default::default() };
            let transport = super::super::Transport::resolve(&scene);
            let result = forward_emitter_with_limit(
                transport.indirect, &b, [0.; 3], [1., 0., 0.], 0.5, [0.25; 3], [20.; 3], [1.; 3], false,
            );
            assert_eq!(result, [expected_forward(10., expected); 3]);
        }
    }

    #[test]
    fn forward_lamp_inside_volume_applies_survival_after_clamp() {
        let b = slab();
        let hit = |t, c| forward_emitter(&b, [0.; 3], [1., 0., 0.], t, [0.25; 3], [c; 3], [1.; 3], false);
        assert_eq!(hit(0.5, 1.), [0.5; 3]);
        assert_eq!(hit(0.5, 20.), [expected_forward(10., 5.); 3]);
        assert_eq!(hit(2., 1.), [1.; 3]);
    }

    #[test]
    fn mesh_transport_matches_analytic_segments() {
        use neoblender_ir::{Boundary, Interfaces};
        let b = bottle();
        let mut m = b.clone();
        let solid = |d| Boundary::new(neoblender_kernel::make_box(d, d, d)).unwrap();
        let pair = Interfaces::new(solid(1.6), solid(0.8)).unwrap();
        m.liquid.as_mut().unwrap().interfaces = Some(Box::new(pair));
        let sigma = [0.21, 0.45, 0.75];
        for k in 0..3 {
            for sign in [-1., 1.] {
                let mut d = [0.; 3];
                d[k] = sign;
                for x in [-1.5, -0.95, -0.7, -0.1, 0.47, 0.88] {
                    let p = scale(d, x);
                    assert_eq!(phase(Some(&m), p, 0.2), phase(Some(&b), p, 0.2));
                    assert_eq!(source(&m, sigma, p), source(&b, sigma, p));
                    for t in [0.15, 1.1, 4.] {
                        let tr = |z| transmit(Some(z), sigma, p, d, t);
                        assert!(super::super::maxc(sub(tr(&b), tr(&m)).map(f32::abs)) < 1e-5);
                        for sample in [false, true] {
                            let lamp =
                                |z| forward_emitter(z, p, d, t, [0.25, 0.5, 0.17], [14., 27., 5.], sigma, sample);
                            assert!(super::super::maxc(sub(lamp(&b), lamp(&m)).map(f32::abs)) < 1e-5);
                        }
                        for j in 0..30 {
                            let u = [0.24, (j as f32 + 0.5) / 30., 0.65, 0.83];
                            let path = |z| flight([1.; 3], Some(z), sigma, p, d, t, 0.2, u, &mut None);
                            let (a, pa) = path(&b);
                            let (e, pe) = path(&m);
                            assert!(super::super::maxc(sub(a, e).map(f32::abs)) < 1e-5);
                            assert_eq!(pa.is_some(), pe.is_some());
                            if let (Some((ta, da)), Some((te, de))) = (pa, pe) {
                                assert!((ta - te).abs() < 1e-5);
                                assert_eq!(da, de);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn forward_event_order_and_compensation() {
        let b = bottle();
        let ray = [1., 0., 0.];
        let path = |x, t, c| forward_emitter(&b, [x, 0., 0.], ray, t, [0.25; 3], [c; 3], [0.001; 3], false)[0];
        // No crossing in clear glass, or in fog, despite a liquid elsewhere.
        assert_eq!(path(0.6, 0.1, 9.), 9.);
        assert_eq!(path(0.85, 0.1, 1.), 0.5);
        // Into fog or liquid. First compensate roulette at the null surface,
        // then apply the terminal probability after clamping.
        assert!((path(0.6, 0.3, 9.) - expected_forward(9., 5.) * 0.5_f32.sqrt()).abs() < 1e-5);
        assert!((path(-0.6, 0.3, 1.) - 0.5_f32.sqrt()).abs() < 1e-5);
        // After crossing back to air, a dim hit stays dim and unscaled.
        assert_eq!(path(0.6, 0.5, 1.), 1.);
        assert!((path(0.6, 0.5, 20.) - expected_forward(20., 5. * 0.5_f32.sqrt())).abs() < 1e-5);
        let mut homogeneous = slab();
        homogeneous.center = [2., 0., 0.];
        let cross = forward_emitter(&homogeneous, [0.; 3], ray, 4., [0.25; 3], [20.; 3], [0.001; 3], false);
        assert!((cross[0] - expected_forward(20., 5. * 0.5_f32.sqrt())).abs() < 1e-5);
    }

    #[test]
    fn forward_crossing_both_walls_and_liquid() {
        let b = bottle();
        let path = |t, light| {
            forward_emitter(
                &b,
                [-1.5, 0., 0.],
                [1., 0., 0.],
                t,
                [0.25; 3],
                [light; 3],
                [0.01; 3],
                false,
            )
        };
        // Air, fog, gap, liquid, gap, fog, then back to air. Six
        // compensated nulls, or five nulls and a terminal lamp in fog.
        let mut tp = 0.25f32;
        let mut prob = 1.;
        // Red remains the largest channel. The incoming throughput at
        // later boundaries also includes the previous intervals' Beer loss.
        for depth in [0_f32, 0.01 * 0.2, 0., (0.6 + 0.1) * 0.8, 0.] {
            let rr = tp.sqrt();
            tp *= (-depth).exp() / rr;
            prob *= rr;
        }
        assert!((path(2.4, 1.)[0] - tp.sqrt()).abs() < 1e-5);
        assert_eq!(path(3., 1.), [1.; 3]);
        for t in [2.4, 3.] {
            let open = if t < 2.5 { 30. * tp.sqrt() } else { 30. };
            assert!((path(t, 30.)[0] - expected_forward(open, 10. * prob * tp.sqrt())).abs() < 1e-5);
        }
    }

    #[test]
    fn forward_clamp_uses_escape_mass_only_when_flight_is_sampled() {
        let b = bottle();
        let light = |sample| forward_emitter(&b, [0.6, 0., 0.], [1., 0., 0.], 0.3, [1.; 3], [80.; 3], [2.; 3], sample);
        assert!((light(true)[0] - expected_forward(80., 10. * (-0.2_f32).exp())).abs() < 1e-5);
        assert_eq!(light(false), [expected_forward(80., 10.); 3]);
    }

    #[test]
    fn focused_smooth_medium_never_reintroduces_pilot_grain() {
        let raw: Vec<_> = (0..144).map(|i| [if i % 2 == 0 { 0.3 } else { 0.1 }; 3]).collect();
        for n in [80, 320, 2048] {
            let mut dst = vec![[0.2; 3]; 144];
            refine(&mut dst, &raw, &bottle(), 80, 12, &[n; 144]);
            assert!(dst.iter().all(|v| *v == [0.2; 3]));
        }
    }

    #[test]
    fn glint_support_cannot_come_from_a_pilot_outlier_or_wrap_rows() {
        let mut dst = vec![[0.2; 3]; 144];
        let mut raw = dst.clone();
        let mut n = [2048; 144];
        raw[11] = [4.; 3];
        raw[12] = [0.1; 3];
        raw[13] = [5.; 3];
        n[13] = 80;
        refine(&mut dst, &raw, &bottle(), 80, 12, &n);
        assert_eq!(dst[11], raw[11]);
        assert_eq!(dst[12], [0.2; 3]);
        assert_eq!(dst[13], [0.2; 3]);
    }

    #[test]
    fn liquid_focus_uses_own_samples_including_dark_interstices() {
        let mut dst = vec![[0.5; 3]; 144];
        let mut raw = dst.clone();
        let mut counts = vec![144; 144];
        for (i, value) in [(38, 2.), (39, 0.05), (40, 2.)] {
            raw[i] = [value; 3];
            counts[i] = 2048;
        }
        raw[120] = [1000.; 3];
        refine(&mut dst, &raw, &bottle(), 144, 12, &counts);
        for j in 38..=40 {
            assert!((dst[j][0] - raw[j][0]).abs() < 1e-6);
        }
        assert!(dst[120][0] < 0.6);
        assert_eq!(dst[37], [0.5; 3]);
    }

    #[test]
    fn liquid_isolated_outlier_needs_a_distinct_neighbour_at_film_edges() {
        // One 12x12 tile, identical local statistics. A lone sample on
        // an edge or corner must get the same bound as an interior one.
        let response = |i: usize| {
            let mut dst = vec![[0.5; 3]; 144];
            let mut raw = dst.clone();
            raw[i] = [1000.; 3];
            refine(&mut dst, &raw, &bottle(), 144, 12, &[]);
            dst[i][0]
        };
        let interior = response(65);
        assert!(interior < 0.6);
        for i in [0, 5, 11, 60, 71, 132, 137, 143] {
            assert_eq!(response(i), interior);
        }
    }

    #[test]
    fn liquid_residual_keeps_lines_but_shrinks_unrelated_samples() {
        let response = |offset: usize| {
            let mut dst = vec![[0.5; 3]; 144];
            let mut raw = dst.clone();
            raw[40] = [0.6; 3];
            raw[40 + offset] = [0.6; 3];
            refine(&mut dst, &raw, &bottle(), 176, 12, &[]);
            assert_eq!(dst[39], [0.5; 3]);
            dst[40][0] - 0.5
        };
        let line = response(1);
        for offset in [11, 12, 13] {
            assert!((response(offset) - line).abs() < 1e-6);
        }
        let separate = response(15);
        assert!(separate > 0.89 * line && separate < 0.90 * line);
    }

    #[test]
    fn residual_rolloff_preserves_constant_fields_and_reduces_bright_speckle() {
        let response = |level: f32| {
            let mut dst = vec![[level; 3]; 144];
            let mut raw = dst.clone();
            for r in raw.iter_mut().step_by(2) {
                *r = [1.1 * level; 3];
            }
            refine(&mut dst, &raw, &bottle(), 208, 12, &[]);
            assert_eq!(dst[1], [level; 3]);
            (dst[0][0] - level) / level
        };
        assert!(response(1.) < 0.85 * response(0.05));
    }

    #[test]
    fn nested_absorption_is_reciprocal_and_excludes_glass() {
        let b = bottle();
        let s = [0.1, 0.2, 0.3];
        for dir in [1., -1.] {
            let d = [dir, 0., 0.];
            for (origin, end, air, wet) in [
                (-2., 4., 0.4, 0.8),
                (-2., 1.3, 0.2, 0.),
                (0., 3., 0.2, 0.4),
                (0.45, 0.3, 0., 0.),
                (-0.2, 0.4, 0., 0.4),
            ] {
                let tr = transmit(Some(&b), s, [dir * origin, 0., 0.], d, end);
                for k in 0..3 {
                    let expected = (-air * s[k] - wet * [0.7, 1.2, 1.6][k]).exp();
                    assert!((tr[k] - expected).abs() < 1e-6);
                }
            }
        }
        assert_eq!(source(&b, s, [-0.72, 0., 0.]), [0.; 3]);
        assert_eq!(source(&b, s, [0.; 3]), [0.6, 0.35, 0.2]);
        assert_eq!(source(&b, s, [0.9, 0., 0.]), s);
        assert_eq!(phase(Some(&b), [0.; 3], 0.), 0.45);
    }

    #[test]
    fn glossy_filter_keeps_minimum_of_physical_phase_and_previous_pdf() {
        let mut b = bottle();
        b.liquid.as_mut().unwrap().guide = Some([1., 0., 0.]);
        let d = [1., 0., 0.];
        let out = filter_pdf(Some(&b), [0.9, 0., 0.], 0., d, d, f32::MAX);
        let inside = filter_pdf(Some(&b), [0.; 3], 0., d, d, f32::MAX);
        assert!((out - 1. / (4. * std::f32::consts::PI)).abs() < 1e-6);
        assert!((inside - super::super::hg_phase(1., 0.45)).abs() < 1e-6);
        assert_eq!(filter_pdf(Some(&b), [0.; 3], 0., d, d, out), out);
    }

    #[test]
    fn rolled_null_interfaces_match_explicit_event_mass() {
        use neoblender_ir::{Boundary, Interfaces};
        let b = bottle();
        let mut mesh = b.clone();
        let solid = |d| Boundary::new(neoblender_kernel::make_box(d, d, d)).unwrap();
        mesh.liquid.as_mut().unwrap().interfaces = Some(Box::new(Interfaces::new(solid(1.6), solid(0.8)).unwrap()));
        // Empty shell, absorbing liquid, empty shell. No scattering or
        // escape PDF. Each decision uses the throughput BEFORE its span.
        for mut box_ in [b, mesh] {
            let l = box_.liquid.as_mut().unwrap();
            l.scatter = [0.; 3];
            l.absorb = [0.7; 3];
            let mut q = Some(1.);
            let (w, event) = flight(
                [0.25; 3],
                Some(&box_),
                [0.; 3],
                [-0.6, 0., 0.],
                [1., 0., 0.],
                1.2,
                0.,
                [0.25; 4],
                &mut q,
            );
            assert!(event.is_none());
            let tr = (-0.8_f32 * 0.7).exp();
            let p0 = 0.25_f32.sqrt();
            let p1 = (0.25 / p0).sqrt();
            let p2 = (0.25 * tr / (p0 * p1)).sqrt();
            assert!((q.unwrap() - p0 * p1 * p2).abs() < 1e-5);
            assert!((w[0] - tr).abs() < 1e-5);
        }
    }

    #[test]
    fn tinted_flight_and_lamp_agree_before_and_after_non_linear_cap() {
        // One colored liquid chord with no geometric boundary in its interior.
        // An equal-channel mixture integrates Beer correctly but produces the
        // wrong escape frequency (and therefore the wrong capped expectation).
        let mut b = bottle();
        let l = b.liquid.as_mut().unwrap();
        l.scatter = [0.79, 0.28, 0.45];
        l.absorb = [0.26, 3.48, 1.48];
        let ext = add(l.scatter, l.absorb);
        let len = 0.78;
        let tr = scale(ext, -len).map(f32::exp);
        let tp = [1., 0.24, 0.7];
        let albedo = std::array::from_fn(|i| l.scatter[i] / ext[i]);
        let mut end = Forward { tp, mass: 1. };
        end.advance(tr, albedo, true, true, false);
        let lamp = [100., 6., 72.];
        let physical = super::super::mul(lamp, tr);
        let n = 8192;
        let mut escapes = 0;
        let mut unbounded = [0f64; 3];
        let mut capped = [0f64; 3];
        for i in 0..n {
            let u = [
                ((i * 3559 % n) as f32 + 0.5) / n as f32,
                (i as f32 + 0.5) / n as f32,
                0.3,
                0.7,
            ];
            let (w, hit) = flight(
                tp,
                Some(&b),
                [0.; 3],
                [-0.39, 0., 0.],
                [1., 0., 0.],
                len,
                0.,
                u,
                &mut None,
            );
            if hit.is_some() {
                continue;
            }
            escapes += 1;
            let c = super::super::mul(lamp, w);
            let attenuation = (30. / c.iter().sum::<f32>()).min(1.);
            for j in 0..3 {
                unbounded[j] += c[j] as f64 / n as f64;
                capped[j] += (c[j] * attenuation) as f64 / n as f64;
            }
        }
        assert!((escapes as f32 / n as f32 - end.mass).abs() < 0.00015);
        let factor = (30. * end.mass / physical.iter().sum::<f32>()).min(1.);
        for j in 0..3 {
            assert!((unbounded[j] as f32 - physical[j]).abs() < 0.02);
            assert!((capped[j] as f32 - physical[j] * factor).abs() < 0.005);
        }
    }

    #[test]
    fn zero_scatter_absorbs_without_generating_a_path_or_spending_a_dimension() {
        let mut u = 0.375;
        let mut w = [1.; 3];
        assert_eq!(
            flight_span([0., 0.5, 1.], [0.; 3], 2., [1.; 3], &mut w, 0.4, &mut u, None),
            None
        );
        assert_eq!(u, 0.375);
        assert_eq!(w, [1., (-1f32).exp(), (-2f32).exp()]);
    }

    #[test]
    fn nested_free_flight_matches_beer_lambert() {
        let b = bottle();
        let s = [0.3, 0.2, 0.1];
        let o = [-2., 0., 0.];
        let d = [1., 0., 0.];
        let expected = transmit(Some(&b), s, o, d, 5.);
        let mut escaped = [0.; 3];
        let mut scattered = [0.; 3];
        let n = 4096;
        for i in 0..n {
            for k in 0..3 {
                let u = [(k as f32 + 0.5) / 3., (i as f32 + 0.5) / n as f32, 0.21, 0.36];
                let (w, event) = flight([1.; 3], Some(&b), s, o, d, 5., 0., u, &mut None);
                if let Some((t, _)) = event {
                    let r = (t - 2.).abs();
                    assert!(r <= 0.4 || (0.8..=1.).contains(&r));
                    if r <= 0.4 {
                        scattered = add(scattered, w);
                    }
                } else {
                    escaped = add(escaped, w);
                }
            }
        }
        let l = b.liquid.unwrap();
        for k in 0..3 {
            let ext = l.absorb[k] + l.scatter[k];
            let expected_s = (-s[k] * 0.2).exp() * (1. - (-0.8 * ext).exp()) * l.scatter[k] / ext;
            assert!((escaped[k] / (3 * n) as f32 - expected[k]).abs() < 0.001);
            assert!((scattered[k] / (3 * n) as f32 - expected_s).abs() < 0.001);
        }
    }

    #[test]
    fn grid_is_cell_centered_and_continuous() {
        let mut b = slab();
        b.smoke_scale = 1.;
        let [nx, ny, nz] = neoblender_ir::FOG_GRID;
        b.voxels = vec![0; nx * ny * nz];
        for row in b.voxels.chunks_exact_mut(nx) {
            row[nx / 2..].fill(255);
        }
        assert_eq!(density(&b, [0.; 3]), 0.5);
        assert_eq!(density(&b, [0.5, 0., 0.]), 1.);
        assert_eq!(density(&b, [-0.5, 0., 0.]), 0.);
        b.steps = 32;
        assert_eq!(steps(&b, 0.05), 4);
        assert_eq!(steps(&b, 2.), 16);
        assert_eq!(steps(&b, 9.), 32);
        let tr = transmit(Some(&b), [1.; 3], [-2., 0., 0.], [1., 0., 0.], 5.);
        assert!((tr[0] - (-1.0f32).exp()).abs() < 1e-6);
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

    // The two outcomes should integrate to 1 even when one channel is clear.
    #[test]
    fn free_flight_conserves_rgb() {
        for freq in [0., 2.8] {
            let mut b = slab();
            b.smoke_scale = freq;
            let o = [-3., 0., 0.];
            let d = [1., 0., 0.];
            let sigma = [1.6, 0.32, 0.];
            let tr = transmit(Some(&b), sigma, o, d, f32::INFINITY);
            let mut escape = [0.; 3];
            let mut total = [0.; 3];
            let n = 8192;
            for c in 0..3 {
                for i in 0..n {
                    let u = [(c as f32 + 0.5) / 3., (i as f32 + 0.5) / n as f32, 0.7, 0.33];
                    let (w, event) = flight([1.; 3], Some(&b), sigma, o, d, f32::INFINITY, 0.42, u, &mut None);
                    total = add(total, w);
                    if let Some((t, v)) = event {
                        assert!((2.0..4.0).contains(&t));
                        assert!((dot(v, v) - 1.).abs() < 1e-5);
                    } else {
                        escape = add(escape, w);
                    }
                }
            }
            for i in 0..3 {
                assert!((total[i] / (3 * n) as f32 - 1.).abs() < 0.001);
                assert!((escape[i] / (3 * n) as f32 - tr[i]).abs() < 0.001);
            }
        }
    }

    // Isolate angular quadrature from selection of a subset of distance samples.
    #[test]
    fn phase_mean_is_anisotropy() {
        let d = super::super::normalize([1., 2., -3.]);
        for g in [-0.95, -0.4, 0., 0.42, 0.95] {
            let mut moment = 0.;
            let n = 8192;
            for i in 0..n {
                let u = [0.5, 0.3, (i as f32 + 0.5) / n as f32, 0.33];
                let (_, event) = flight([1.; 3], None, [0.3; 3], [0.; 3], d, f32::INFINITY, g, u, &mut None);
                let (_, v) = event.unwrap();
                moment += dot(v, d);
            }
            assert!((moment / n as f32 - g).abs() < 0.0001, "g={g}");
        }
    }
}

#[test]
fn guided_primary_preserves_each_channel_of_both_measures() {
    // Two components of the same measure, including a transparent red
    // channel. A biased survival weight can otherwise look like lost tint.
    let ext: V = [0., 0.5, 2.];
    let scatter: V = [0., 0.15, 1.8];
    let distance = 1.3;
    let tr = scale(ext, -distance).map(f32::exp);
    for prior in [None, Some([-1.; 3]), Some([0.; 3]), Some([1., 0.12, 3.])] {
        let mut sum = [[0f64; 3]; 2];
        let mut hits = 0;
        for j in 0..1024 {
            for i in 0..512 {
                let mut w = [1.; 3];
                let mut draw = (j as f32 + 0.5) / 1024.;
                let hit = flight_span(
                    ext, scatter, distance, [1., 0.7, 1.5], &mut w, (i as f32 + 0.5) / 512., &mut draw, prior,
                );
                if let Some(t) = hit {
                    assert!((0.0..=distance).contains(&t));
                    hits += 1;
                } else {
                    assert!((0.0..1.0).contains(&draw));
                }
                for c in 0..3 {
                    sum[usize::from(hit.is_some())][c] += w[c] as f64 / (512. * 1024.);
                }
            }
        }
        assert!(hits > 0 && hits < 512 * 1024);
        for c in 0..3 {
            let goal = scatter[c] / ext[c].max(1e-30) * (1. - tr[c]);
            assert!((sum[0][c] - tr[c] as f64).abs() < 0.004, "{prior:?} {c} {sum:?}");
            assert!((sum[1][c] - goal as f64).abs() < 0.004, "{prior:?} {c} {sum:?}");
        }
    }
}

#[test]
fn primary_depth_is_local_and_unlit_history_is_neutral() {
    let mut history = [PrimaryHistory::default(); 3];
    assert_eq!(primary_priors(&history, 3), vec![[-1.; 3]; 3]);
    for (i, h) in history.iter_mut().enumerate() {
        let sample = PrimarySample {
            direct: [0.25; 3],
            tau: if i == 1 { 2.0f32.ln() } else { 20. },
            ..Default::default()
        };
        h.record(&sample, [1.; 3]);
    }
    let p = primary_priors(&history, 3);
    assert!((p[1][0] - 0.5).abs() < 1e-5);
    assert!((p[0][0] - 0.25).abs() < 1e-5);
    assert_eq!(primary_priors(&history, 1), p);
}
