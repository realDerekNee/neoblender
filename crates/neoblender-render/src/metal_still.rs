//! Work bounds and completion fences for Metal stills. No shared driver state is
//! reset here. Other renderers may be using the same device.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus as Status};
#[cfg(test)]
use std::cell::Cell;
use std::time::{Duration, Instant};

type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

// The ordinary criterion disables itself if its first check would be
// beyond the sampling cap (e.g. 80 spp at 0.01). An explicitly requested
// pilot has its own, earlier check. Only revive sampling when explicitly
// enabled; never turn a raw reference or fallback into an adaptive render.
pub(super) fn short_pilot(spp: u32, ui: Option<&str>) -> Option<crate::adaptive::Adaptive> {
    if !(64..1024).contains(&spp) {
        return None;
    }
    let threshold = match ui?.trim() {
        "auto" => 0.,
        value => {
            let n = value.parse::<f32>().ok()?;
            if !n.is_finite() || n <= 0. {
                return None;
            }
            n
        }
    };
    crate::adaptive::Adaptive::new(spp, threshold, 4)
}

// Fewer readbacks than checking every 16 samples. The last step is
// always capped, including non-power-of-two requests.
pub(super) fn glass_stop(start: u32, spp: u32) -> u32 {
    (start + 1).next_power_of_two().max(16).min(spp)
}

/// Add a balanced 3*2^k observation between doubling points. Both
/// sampling classes have the same cardinality at every such checkpoint.
pub(super) fn glass_mid_stop(start: u32, spp: u32) -> u32 {
    if start < 16 {
        return spp.min(16);
    }
    let high = (start + 1).next_power_of_two();
    let mid = high - high / 4;
    spp.min(if start < mid { mid } else { high })
}

// wf_resolve stores sum(RGB) and sum(luminance^2). Estimate variance of
// the *mean*, using the actual adaptive count rather than the sample cap.
pub(super) fn mean_variance(sum: [f32; 4], n: f32) -> f32 {
    if n < 16. || !n.is_finite() || !sum.iter().all(|x| x.is_finite()) {
        return f32::INFINITY;
    }
    let y = (0.2126 * sum[0] + 0.7152 * sum[1] + 0.0722 * sum[2]) / n;
    ((sum[3] / n - y * y) / (n - 1.)).max(0.)
}

/// Keep denoised radiance where too few light paths have arrived.
/// In well sampled pixels restore only a residual larger than two standard
/// errors. A very dim sample with low variance can be a missed reflection.
/// There we estimate one common RGB gain from nearby similar intensities.
pub(super) fn glass_detail(w: usize, raw: &[[f32; 3]], variance: &[f32], filtered: &mut [[f32; 3]]) {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() == variance.len() && raw.len() % w == 0);
    let h = raw.len() / w;
    let luminance = |v: &[f32; 3]| 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    let luma: Vec<_> = raw
        .iter()
        .zip(filtered.iter())
        .map(|(a, b)| [luminance(a), luminance(b)])
        .collect();
    filtered.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let [y, z] = luma[i];
        let v = variance[i];
        if !v.is_finite() || !y.is_finite() || !z.is_finite() || z <= 0. || y < 0. {
            return;
        }
        if y > z * 0.5 && y * y > 4. * v {
            let d = y - z;
            let signal = (d * d - 4. * v).max(0.);
            let gain = signal / (signal + 4. * v + 1.0e-10);
            if gain.is_finite() && gain > 0. {
                for (ch, val) in dst.iter_mut().zip(raw[i]) {
                    *ch += gain * (val - *ch);
                }
            }
            return;
        }
        // Weighted radiance ratio, with a prior centred at unity. Estimate
        // the variance of the sum with squared weights, allowing for missing
        // hits by scaling that variance up when the observed signal is low.
        const R: usize = 8;
        let (cx, cy) = (i % w, i / w);
        let (mut support, mut a, mut b, mut s) = (0., 0., 0., 0.);
        for py in cy.saturating_sub(R)..=(cy + R).min(h - 1) {
            for px in cx.saturating_sub(R)..=(cx + R).min(w - 1) {
                let (dx, dy) = (cx.abs_diff(px), cy.abs_diff(py));
                if dx * dx + dy * dy > R * R {
                    continue;
                }
                let j = py * w + px;
                let [p, q] = luma[j];
                if q <= 0. || p < 0. || !variance[j].is_finite() {
                    continue;
                }
                let r = z.min(q) / (z.max(q) + 1.0e-8);
                let weight = r * r;
                support += weight;
                a += weight * p;
                b += weight * q;
                s += weight * weight * variance[j];
            }
        }
        if support > 4. && a * a >= 4. * s && a > 0.5 * b && a < 2. * b {
            let prior = b * b / 16.;
            let uncertainty = s * (b / a).max(1.);
            let gain = 1. + prior / (prior + uncertainty + 1.0e-12) * (a - b) / (b + 1.0e-6);
            if gain.is_finite() {
                for ch in dst {
                    *ch *= gain;
                }
            }
        }
    });
}

#[test]
fn glass_detail_rejects_missed_paths_and_unstable_estimates() {
    let v = mean_variance([16., 16., 16., 32.], 16.);
    assert!((v - 1. / 15.).abs() < 1e-6);
    assert!(mean_variance([0.; 4], 0.).is_infinite());
    let mut estimate = [[1.; 3]; 4];
    glass_detail(
        2,
        &[[1.0e-6; 3], [12.; 3], [2.; 3], [1.; 3]],
        &[0., 144., 0., 0.],
        &mut estimate,
    );
    assert_eq!(estimate, [[1.; 3], [1.; 3], [2.; 3], [1.; 3]]);
    let mut dark = [[0.01; 3]; 81];
    glass_detail(9, &[[1.0e-6; 3]; 81], &[1.0e-14; 81], &mut dark);
    assert_eq!(dark, [[0.01; 3]; 81]);
    let mut flat = [[1.; 3]; 81];
    glass_detail(9, &[[0.9; 3]; 81], &[0.25; 81], &mut flat);
    assert!(flat.iter().flatten().all(|v| *v > 0.9 && *v < 1.));
}

/// Correct local OIDN gain in linear radiance. Instead of reintroducing
/// individual path outliers, use the ratio of integrated signal over the
/// same support. Every gain is a convex blend with unity. No image or
/// reference data from outside the current frame is available here.
pub(super) fn local_gain(w: usize, raw: &[[f32; 3]], filtered: &[[f32; 3]], radius: usize) -> Vec<[f32; 3]> {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() % w == 0 && (1..=2).contains(&radius));
    let h = raw.len() / w;
    let mut output = vec![[0.; 3]; raw.len()];
    output.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let top = y.saturating_sub(radius);
        let bottom = (y + radius + 1).min(h);
        for (x, dst) in row.iter_mut().enumerate() {
            let start = x.saturating_sub(radius);
            let end = (x + radius + 1).min(w);
            // A small, fixed radiance floor prevents unstable black gains.
            let mut a = [0.0001 * ((bottom - top) * (end - start)) as f32; 3];
            let mut b = a;
            for j in top..bottom {
                for k in j * w + start..j * w + end {
                    for ch in 0..3 {
                        a[ch] += raw[k][ch].max(0.);
                        b[ch] += filtered[k][ch].max(0.);
                    }
                }
            }
            for (ch, out) in dst.iter_mut().enumerate() {
                *out = filtered[y * w + x][ch] * (0.2 + 0.8 * (a[ch] / b[ch]));
            }
        }
    });
    output
}

#[test]
fn local_gain_flat_delta_and_border() {
    let mut a = vec![[0.25, 0., 1.]; 42];
    let b = a.clone();
    for r in [1, 2] {
        assert_eq!(local_gain(7, &b, &b, r), b);
    }
    a[0] = [0.5, 1., 0.];
    let v = local_gain(7, &a, &b, 1);
    assert!((v[0][0] - 0.30).abs() < 1e-4);
    assert_eq!(v[0][1], 0.);
    assert!(v[0][2] < 1. && v[0][2] >= 0.);
    assert_eq!(v[6], b[6]);
    assert_eq!(v[14], b[14]);
}

#[test]
fn glass_midpoints_keep_half_buffers_balanced() {
    for spp in [64, 192, 384, 768, 1024, 1521, 2048, 3072] {
        let mut n = 0;
        while n < spp {
            let end = glass_mid_stop(n, spp);
            assert!(end > n && end <= glass_stop(n, spp));
            if end < spp {
                let a = (0..end).filter(|i| (i & 0xaaaa_aaaa).count_ones() % 2 == 1).count() as u32;
                assert_eq!(2 * a, end);
                assert_eq!(glass_mid_stop(end - 1, spp), end);
            }
            n = end;
        }
    }
}

// Allow explicit four- and eight-sample *additional* checks only on the
// opt-in product path. Keep the ordinary threshold, split-sum and dilation.
// Never infer adaptive sampling from a fixed budget or an automatic minimum.
pub(super) fn early_check(
    spp: u32,
    ui: Option<&str>,
    minimum: Option<&str>,
) -> Option<(u32, crate::adaptive::Adaptive)> {
    let first = minimum?.parse::<u32>().ok()?;
    let threshold = ui?.parse::<f32>().ok()?;
    if !matches!(first, 4 | 8) || !(first + 1..=128).contains(&spp) || !threshold.is_finite() || threshold <= 0. {
        return None;
    }
    // Construct the ordinary criterion even for caps below its first
    // checkpoint. The scheduler always stops at the actual requested cap.
    Some((first, crate::adaptive::Adaptive::new(spp.max(17), threshold, first)?))
}

/// A one-sample *allocation* decision is not a half-buffer error test.
/// The first valid class-A split remains four. The user must explicitly
/// request one and the neighbour policy. Ineligible films use regular checks.
pub(super) fn neighbor_requested(min: Option<&str>, opt_in: bool, transmissive: bool) -> bool {
    opt_in && !transmissive && min == Some("1")
}

#[test]
fn tile_budget_neighbors_do_not_override_ordinary_minima_or_glass() {
    for min in [None, Some("0"), Some("1"), Some("2"), Some("4"), Some("8")] {
        for enabled in [false, true] {
            for glass in [false, true] {
                let requested = neighbor_requested(min, enabled, glass);
                assert_eq!(requested, enabled && !glass && min == Some("1"));
            }
        }
    }
    assert_eq!(early_stop(Some(4), 1), Some(4));
    assert_eq!(early_stop(Some(4), 4), Some(8));
}

/// The span keeps the receiver through sample eight. Longer floors apply
/// only to actual primary glass hits, independent of brightness or variance.
/// The regular scheduler still enforces a smaller caller-supplied cap.
pub(super) fn glass_floor(first: Option<u32>, glass: bool, value: Option<&str>) -> u32 {
    match (first, glass, value) {
        (Some(4), true, Some("8")) => 8,
        (Some(4), true, Some("48")) => 48,
        (Some(4), true, Some("96")) => 96,
        _ => 0,
    }
}

#[test]
fn tile_budget_glass_floor_is_explicit_and_never_overrides_regular_schedules() {
    for input in [None, Some(""), Some("0"), Some("4"), Some("32"), Some("128")] {
        assert_eq!(glass_floor(Some(4), true, input), 0);
    }
    for (value, expected) in [("8", 8), ("48", 48), ("96", 96)] {
        assert_eq!(glass_floor(Some(4), true, Some(value)), expected);
        assert_eq!(glass_floor(Some(4), false, Some(value)), 0);
        for first in [None, Some(1), Some(8), Some(16)] {
            assert_eq!(glass_floor(first, true, Some(value)), 0);
        }
    }
}

// On a compact opaque queue, 16 consecutive samples can still fit
// within one serial command. Only combine whole film reduction groups.
// A subsequent budget change will only affect row partitioning.
pub(super) fn opaque_batch(normal: u32, live: usize, limit: usize, group: u32, spp: u32) -> u32 {
    if group == 1 && (1..=limit.min(TRACE_PATHS) / 16).contains(&live) && spp >= 16 {
        16
    } else {
        normal
    }
}

#[test]
fn tile_budget_opaque_tail_never_exceeds_a_single_strip() {
    for cap in [0, 32768, 49152, 131072, 262144] {
        for live in [1, 2048, 8192, 16384, 16385, 921600] {
            for group in [1, 2, 8] {
                let depth = opaque_batch(8, live, cap, group, 128);
                assert!(depth == 8 || (depth == 16 && live * 16 <= cap && group == 1));
            }
        }
    }
    assert_eq!(opaque_batch(8, 12000, 262144, 1, 128), 16);
    assert_eq!(opaque_batch(8, 12, 262144, 1, 8), 8);
}

pub(super) fn early_stop(first: Option<u32>, start: u32) -> Option<u32> {
    first.and_then(|n| {
        if start < n {
            Some(n)
        } else if start < 8 {
            Some(8)
        } else {
            None
        }
    })
}

#[test]
fn tile_budget_early_checks_never_cross_an_explicit_cap() {
    for n in 1..=145 {
        for first in [0, 2, 4, 8, 9, 16, 32] {
            let arg = first.to_string();
            for invalid in ["off", "false", "0", "-1", "NaN", "auto", "inf"] {
                assert!(early_check(n, Some(invalid), Some(&arg)).is_none());
            }
            let plan = early_check(n, Some("0.05"), Some(&arg));
            assert_eq!(plan.is_some(), matches!(first, 4 | 8) && first < n && n <= 128);
            if let Some((f, a)) = plan {
                let mut before = 0;
                while before < n {
                    let next = early_stop(Some(f), before)
                        .unwrap_or_else(|| a.next_stop(before, n))
                        .min(n);
                    assert!(next > before && next <= n);
                    assert!(next == n || (next >= first && (matches!(next, 4 | 8) || next % 16 == 0)));
                    before = next;
                }
            }
        }
    }
}

/// A serial still never puts more than this many pixel-samples in one
/// wavefront command. Keep the ordinary 8x8 layout whenever possible.
/// The last tile may cover a partial row of a compacted queue.
pub(super) const TRACE_PATHS: usize = 262_144;
pub(super) const TRACE_SOFT_MS: f64 = 20.0;

// A floor on sparse transmission keeps the most expensive part of the
// queue active. Bound *all* passes including the tail after the floor.
// The cap counts expanded paths, not active pixels or allocation capacity.
pub(super) const GLASS_SOFT_MS: f64 = 12.;
pub(super) const GLASS_FRONT: usize = 32_768;
pub(super) const GLASS_REFILL: usize = 16_384;

// Pick a power of two so a packed pass ends at the next Sobol check.
// On 1280-wide films four samples fill three rows of a 16K command.
// Eight fill only one. Ties favour the deeper queue. Never change the
// film reduction group or round a real path out of the command limit.
pub(super) fn walk_batch(normal: u32, width: usize, budget: usize) -> u32 {
    let lanes = budget / width.max(1);
    [1, 2, 4, 8]
        .into_iter()
        .filter(|&k| k <= normal && k as usize <= lanes)
        .max_by_key(|&k| {
            let n = lanes / k as usize;
            let rows = if n < 8 { n } else { n / 8 * 8 };
            (rows * k as usize, k)
        })
        .unwrap_or(1)
}

#[test]
fn tile_budget_walk_packets_cover_partial_tails_without_aliasing() {
    // Mirror wf_active_lane at the boundaries of the ragged transpose.
    for shift in [6, 8] {
        for count in [0_usize, 1, 14, 15, 16, 17, 31, 127, 185, 1466, 3807] {
            for tail in [0, 1, (1 << shift) - 1] {
                let live = (count << shift) + tail;
                let mut seen = vec![false; live];
                for i in 0..live {
                    let g = i >> shift;
                    let c = g & 15;
                    let mapped = if g < count {
                        let dest = c * (count >> 4) + c.min(count & 15) + (g >> 4);
                        (dest << shift) + (i & ((1 << shift) - 1))
                    } else {
                        i
                    };
                    assert_eq!(mapped & 63, i & 63);
                    assert!(!std::mem::replace(&mut seen[mapped], true));
                }
                assert!(seen.iter().all(|x| *x));
            }
        }
    }
}

#[test]
fn tile_budget_walk_preserves_all_samples_and_commands() {
    assert_eq!(walk_batch(8, 1280, GLASS_REFILL), 4);
    for width in [16, 511, 1280, 1920, 3840] {
        for budget in [10240, 12288, GLASS_REFILL] {
            for normal in 1..=8 {
                let k = walk_batch(normal, width, budget);
                assert!(k <= normal && k.is_power_of_two());
                let mut done = 0;
                for check in [4, 8, 16, 32, 48, 64, 80, 96] {
                    while done < check {
                        let depth = k.min(check - done) as usize;
                        let mut left = 73 * width + 17;
                        while left > 0 {
                            let rows = compact_rows(width, left, depth, budget).unwrap();
                            let paths = (rows * width).min(left);
                            assert!(paths > 0 && paths * depth <= budget);
                            left -= paths;
                        }
                        done += depth as u32;
                    }
                    assert_eq!(done, check);
                }
            }
        }
    }
}

// Fused texture paths do not have the wavefront's per-ray storage.
// Preserve full-width rows but split both the vertical and sample axes
// to bound every serial launch, including very wide or tiny films.
pub(super) fn texture_samples(width: u32, normal: u32) -> Result<u32, String> {
    if width == 0 || width as usize > GLASS_REFILL || normal == 0 {
        return Err("texture row outside serial path budget".to_owned());
    }
    let aligned = GLASS_REFILL / (8 * width as usize);
    Ok(normal.min(aligned.clamp(1, 2) as u32))
}

#[test]
fn tile_budget_texture_full_queue_and_compaction() {
    for w in [1, 127, 320, 640, 1280, 2048, 4096, 16384] {
        for depth in [1, 2, 7, 8] {
            let samples = texture_samples(w as u32, depth).unwrap() as usize;
            for h in [1, 2, 19, 1017] {
                let rows = trace_rows(w, h, samples, GLASS_REFILL).unwrap();
                assert!(rows > 0 && w * rows * samples <= GLASS_REFILL);
                assert!(samples <= depth as usize);
            }
        }
    }
    assert!(texture_samples(16385, 2).is_err());
    assert!(texture_samples(0, 2).is_err());
}

pub(super) fn glass_tile_cap(current: usize, start: u32) -> usize {
    current.min(if start < 4 { GLASS_FRONT } else { GLASS_REFILL })
}

#[test]
fn tile_budget_glass_strips_never_expand_or_skip_the_packed_tail() {
    for width in [17, 511, 1280, 1920] {
        for mut lanes in [1usize, 257, 89_001, 921_600] {
            for depth in [1, 2, 4, 8] {
                for s in [0, 4, 32, 48, 88] {
                    let cap = glass_tile_cap(TRACE_PATHS, s);
                    assert!(cap <= if s >= 4 { 16384 } else { 32768 });
                    let mut done = 0;
                    let begin = lanes;
                    while lanes > 0 {
                        let rows = trace_rows(width, lanes.div_ceil(width), depth, cap).unwrap();
                        let actual = (rows * width).min(lanes);
                        assert!(actual > 0 && actual * depth <= cap);
                        lanes -= actual;
                        done += actual;
                    }
                    assert_eq!(begin, done);
                    lanes = begin;
                }
            }
        }
    }
    assert_eq!(glass_tile_cap(12_000, 64), 12_000);
    assert!(trace_rows(4096, 3, 8, GLASS_REFILL).is_err());
}

// The last row of a compact queue is usually partial. Both raygen
// and resolve mask those lanes. Keep the whole tail in one command only
// when every *real* path fits, otherwise use the usual strip policy.
pub(super) fn compact_rows(width: usize, live: usize, depth: usize, budget: usize) -> Result<usize, String> {
    let remaining = live.div_ceil(width);
    if live <= budget / depth {
        Ok(remaining)
    } else {
        trace_rows(width, remaining, depth, budget)
    }
}

#[test]
fn tile_budget_partial_rows_use_only_real_paths() {
    for w in [17, 512, 1280, 3840] {
        for depth in [1, 3, 4, 8, 16] {
            for cap in [32768, 98304, 262144] {
                for live in [1, w + 1, cap / depth - 1, cap / depth, cap / depth + 1, 921600] {
                    let Ok(rows) = compact_rows(w, live, depth, cap) else {
                        assert!(w * depth > cap && live * depth > cap);
                        continue;
                    };
                    assert!(rows > 0 && (rows * w).min(live) * depth <= cap);
                    assert_eq!(rows == live.div_ceil(w), live * depth <= cap);
                }
            }
        }
    }
}

/// A queue needs one entire row at the original sample depth. Splitting
/// only spatially preserves the film's per-pixel summation order.
pub(super) fn queue_capacity(width: usize, pixels: usize, depth: usize, limit: usize) -> usize {
    let full = pixels * depth;
    if limit == 0 {
        full
    } else {
        full.min(limit.max(width * depth))
    }
}

#[test]
fn strip_local_paths_cover_each_pixel_once_per_sample() {
    for (w, h, depth) in [(1, 1, 4), (293, 173, 9), (1920, 1080, 1), (513, 49, 64)] {
        for limit in [0, 16_384, 131_072, 262_144] {
            let cap = queue_capacity(w, w * h, depth, limit);
            let mut start = 0;
            let mut count = 0;
            while start < h {
                let rows = trace_rows(w, h - start, depth, cap).unwrap();
                let stride = rows * w;
                for sample in 0..depth {
                    let last = sample * stride + stride - 1;
                    assert!(last < cap);
                    assert_eq!(last % stride + w * start, w * (start + rows) - 1);
                    count += stride;
                }
                start += rows;
            }
            assert_eq!((start, count), (h, w * h * depth));
        }
    }
}

// A camera-visible emitter may leave just a handful of non-contiguous
// pixels in the queue. Bound the actual dispatch grid separately from
// the film allocation. Neither limit may depend on a GPU-written count.
pub(super) const EMITTER_PATHS: usize = 65_536;

pub(super) fn emitter_groups(
    lanes: usize,
    start: usize,
    span: usize,
    depth: usize,
    capacity: usize,
    budget: usize,
) -> Result<usize, String> {
    // The shader uses pid = sample * lanes + lane_idx. A small tile at
    // the end of a large pass still addresses the full pass allocation.
    if depth == 0 || lanes > capacity.min(u32::MAX as usize) / depth || start >= lanes || span == 0 {
        return Err("invalid emitter wavefront span".into());
    }
    let paths = (lanes - start).min(span) * depth;
    if paths > budget.min(EMITTER_PATHS) {
        return Err("emitter wavefront dispatch exceeds path limit".into());
    }
    Ok(paths.div_ceil(64))
}

#[test]
fn emitter_tiles_cover_odd_sparse_queues_and_bound_absolute_path_ids() {
    let width = 1280;
    for lanes in [1, 63, 64, 65, 2811, 4394, 16385, 921600] {
        for depth in [1, 2, 4, 8] {
            let cap = lanes * depth;
            let mut start = 0;
            while start < lanes {
                let rows = compact_rows(width, lanes - start, depth, EMITTER_PATHS).unwrap();
                let span = rows * width;
                let groups = emitter_groups(lanes, start, span, depth, cap, EMITTER_PATHS).unwrap();
                let count = span.min(lanes - start) * depth;
                assert!((count..=EMITTER_PATHS).contains(&(groups * 64)));
                assert!(groups * 64 - count < 64);
                assert!(emitter_groups(lanes, start, span, depth, cap - 1, EMITTER_PATHS).is_err());
                start += span.min(lanes - start);
            }
            assert_eq!(start, lanes);
        }
    }
    for (lanes, start, span, depth) in [
        (0, 0, 1, 1),
        (1, 1, 1, 1),
        (4, 0, 0, 1),
        (32, 0, 32, 0),
        (65537, 0, 65537, 1),
        (usize::MAX, 0, 1, 2),
    ] {
        assert!(emitter_groups(lanes, start, span, depth, usize::MAX, EMITTER_PATHS).is_err());
    }
}

pub(super) fn trace_rows(width: usize, remaining: usize, samples: usize, budget: usize) -> Result<usize, String> {
    if budget == 0 {
        return Ok(remaining);
    }
    let rows = budget / samples / width;
    if rows == 0 {
        return Err("one trace row exceeds serial command budget".to_owned());
    }
    Ok(remaining.min(if rows < 8 { rows } else { rows / 8 * 8 }))
}

#[test]
fn tile_budget_only_raises_with_sustained_headroom() {
    for enabled in [false, true] {
        let mut b = crate::metal_budget::Budget::guarded(131072, enabled);
        let mut cur = b.after(131072, 1280, 122880, 7.1);
        assert_eq!(cur, 65536);
        for n in 0..24 {
            assert_eq!(b.after(cur, 1280, if n % 4 == 3 { 1024 } else { 61440 }, 1.2), cur);
        }
        for _ in 0..4 {
            cur = b.after(cur, 1280, 61440, 2.3);
        }
        assert_eq!(cur, if enabled { 81920 } else { 65536 });
        for _ in 0..64 {
            cur = b.after(cur, 1280, cur, 1.);
            assert!(cur <= 131072);
        }
        assert_eq!(cur, if enabled { 131072 } else { 65536 });
        cur = b.after(cur, 1280, cur, 12.);
        for _ in 0..20 {
            assert_eq!(b.after(cur, 1280, cur, 1.), cur);
        }
        assert_eq!(b.after(32768, 1280, 30720, 9.), 32768);
    }
}

#[test]
fn glass_schedule_never_skips_or_overshoots_a_check() {
    for cap in [64, 96, 128, 144, 255, 512, 1023] {
        for i in 0..cap {
            let expected = [16, 32, 64, 128, 256, 512, 1024].into_iter().find(|k| *k > i).unwrap();
            assert_eq!(glass_stop(i, cap), cap.min(expected));
        }
    }
}

#[test]
fn trace_rows_cover_dense_and_compacted_sample_ranges_once() {
    for w in [1usize, 101, 1280, 1919, 3840, 16384] {
        for n in [1, w + 1, w * 720 - 1, w * 720] {
            for depth in [1usize, 2, 3, 8] {
                let mut y = 0;
                let mut done = 0;
                while y * w < n {
                    let remaining = n.div_ceil(w) - y;
                    let rows = trace_rows(w, remaining, depth, TRACE_PATHS).unwrap();
                    assert!(rows > 0 && rows * w * depth <= TRACE_PATHS);
                    assert_eq!(done, y * w * depth);
                    done += (n - y * w).min(rows * w) * depth;
                    y += rows;
                }
                assert_eq!(done, n * depth);
            }
        }
    }
    assert_eq!(trace_rows(1280, 720, 1, TRACE_PATHS).unwrap(), 200);
    assert_eq!(trace_rows(1280, 720, 8, 0).unwrap(), 720);
    assert!(trace_rows(32769, 8, 8, TRACE_PATHS).is_err());
}

pub(super) struct Attempt {
    pub core: bool,
    serial: bool,
    #[cfg(test)]
    injected: Cell<bool>,
}

/// Retained for the whole still, including reference checkpoints. A zero
/// work count denotes an auxiliary command without a comparable path grid.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StillPressure {
    monitor: crate::metal_budget::Pressure,
    cap: Option<usize>,
    pending: u32,
}

impl StillPressure {
    pub(super) fn observe(&mut self, times: [f64; 2], soft_ms: f64, work: usize) -> Result<(), String> {
        if self.monitor.observe(times, soft_ms)? {
            if work == 0 {
                self.pending = self.pending.saturating_add(1);
            } else {
                self.cap = Some((self.cap.unwrap_or(work).min(work) / 2).max(1));
            }
        }
        Ok(())
    }

    pub(super) fn bound(&mut self, budget: usize, stride: usize) -> usize {
        if self.pending != 0 {
            let paths = self.cap.unwrap_or(budget).min(budget);
            self.cap = Some(paths.checked_shr(self.pending).unwrap_or(0).max(1));
            self.pending = 0;
        }
        budget.min(self.cap.unwrap_or(budget).max(stride))
    }
}

#[cfg(test)]
thread_local! {
    // Test-only. Never stall a GPU or put invalid commands on its queue.
    static FAILURES: Cell<u32> = const { Cell::new(0) };
    pub(crate) static TEST_PREFIX: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static TEST_DENSE: Cell<bool> = const { Cell::new(false) };
    pub(crate) static TEST_PACKED: Cell<bool> = const { Cell::new(false) };
    pub(crate) static TEST_BUDGET: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static UNINTERRUPTED: Cell<bool> = const { Cell::new(false) };
    pub(crate) static FAIL_AT: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static REPLAY_FROM: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static SERIAL: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn fail_next_traces(count: u32) {
    FAILURES.set(count);
}

impl Attempt {
    fn new(core: bool, serial: bool) -> Self {
        Self {
            core,
            serial,
            #[cfg(test)]
            injected: Cell::new(false),
        }
    }

    pub fn recovering(&self) -> bool {
        self.serial
    }

    // One sample per pixel is the indivisible unit, including for very large
    // films. Keep the full film's grouping for crop renders.
    pub fn paths(&self, legacy: usize) -> usize {
        if self.serial {
            524_288
        } else if self.core {
            legacy.min(2_097_152)
        } else {
            legacy
        }
    }

    pub fn batch(&self, capacity: usize, pixels: usize, spp: u32) -> u32 {
        let limit = if self.serial {
            8
        } else if self.core {
            64
        } else {
            spp
        };
        ((capacity / pixels.max(1)) as u32).clamp(1, spp.min(limit))
    }

    // A small film can leave much of a wavefront idle even at 64 spp.
    // Submit several 64-sample groups together. wf_resolve still reduces
    // each group in order. Never enlarge a recovery dispatch or cross a
    // checkpoint. Keep the combined job under the serial path budget.
    pub fn bundled_batch(&self, capacity: usize, pixels: usize, spp: u32, group: u32, stride: u32) -> u32 {
        let ordinary = self.batch(capacity, pixels, spp);
        if !self.core || self.serial || group != 64 || spp <= group || pixels == 0 {
            return ordinary;
        }
        let paths = capacity.min(524_288);
        let limit = ((paths / pixels) as u32).min(512).min(spp);
        let groups = limit / group;
        if groups < 2 {
            return ordinary;
        }
        let bound = (2..=groups)
            .rev()
            .find(|count| stride.is_multiple_of(group * count))
            .unwrap_or(1);
        group * bound
    }

    // The opaque wavefront pool needs 204 bytes per live path. Use
    // at most 1/32 of Metal's recommended working set for automatic
    // selection. Explicit wavefront mode retains its previous floor.
    fn wavefront_budget(working_set: usize) -> usize {
        working_set / 32 / 204
    }

    pub fn wavefront_capacity(&self, working_set: usize) -> usize {
        self.paths(Self::wavefront_budget(working_set).clamp(1_310_720, 3_700_000))
    }

    // The reported long opaque stalls were inside the fused shader.
    // Keep hardware intersection, shading and shadow traversal in separate
    // dispatches on eligible references. Never force a new large allocation
    // on a large film or a low-memory device. Do not switch on a retry:
    // one reference must keep a single integrator across checkpoints.
    pub fn split_reference(&self, fixed: bool, film_pixels: usize, working_set: usize) -> bool {
        let budget = Self::wavefront_budget(working_set);
        self.core && fixed && budget >= 1_310_720 && (1..=budget.min(2_097_152)).contains(&film_pixels)
    }

    // Keep sample reduction and the 8x8 threadgroup shape unchanged. A
    // dispatch covers contiguous complete rows, including for window renders.
    pub fn band_rows(&self, width: u32, height: u32, samples: u32, budget: u32) -> u32 {
        #[cfg(test)]
        let budget = TEST_BUDGET.get().unwrap_or(budget);
        if budget == 0 {
            return height;
        }
        let limit = if self.serial { budget.min(131_072) } else { budget };
        let rows = limit / width.max(1) / samples.max(1);
        if rows >= height {
            height
        } else if rows >= 8 {
            rows / 8 * 8
        } else {
            rows.max(1)
        }
    }

    // Only combine complete film groups. A final partial group is handled
    // by the caller at the original convergence boundary.
    pub fn packed_batch(&self, capacity: usize, live: usize, spp: u32, group: u32) -> u32 {
        self.batch(capacity, live, spp) / group * group
    }

    pub fn wait(&self, cb: &Command, stage: &str, index: usize) -> Result<(), String> {
        cb.waitUntilCompleted();
        self.check_result(cb, stage, index)
    }

    fn check_result(&self, cb: &Command, stage: &str, index: usize) -> Result<(), String> {
        if cb.status() != Status::Completed {
            // Failed submissions need not have all four timestamps. A
            // zero means unavailable. Do not infer GPU time from CPU wait.
            if self.core {
                eprintln!(
                    "nb: Metal failure {stage} command {index}, host seconds kernel [{:.6},{:.6}] gpu [{:.6},{:.6}]",
                    cb.kernelStartTime(),
                    cb.kernelEndTime(),
                    cb.GPUStartTime(),
                    cb.GPUEndTime()
                );
            }
            let error = cb.error();
            if let Some(e) = &error {
                // Only print Metal's encoder report, never arbitrary userInfo.
                // SAFETY: this framework constant is a process-lifetime NSString.
                let key = unsafe { objc2_metal::MTLCommandBufferEncoderInfoErrorKey };
                if let Some(info) = e.userInfo().objectForKey(key) {
                    // SAFETY: Metal documents this entry as an NSArray. Its
                    // NSObject description has NSString return type.
                    let detail: Retained<objc2_foundation::NSString> = unsafe { objc2::msg_send![&*info, description] };
                    eprintln!("nb: Metal encoder status: {detail}");
                }
            }
            let (code, msg) = error
                .map(|e| (e.code(), e.localizedDescription().to_string()))
                .unwrap_or((-1, "unknown command error".into()));
            #[cfg(test)]
            self.injected.set(false);
            let location = cb.label().map_or(String::new(), |s| format!(" [{s}]"));
            return Err(format!(
                "Metal {stage} command {index} failed ({code}){location}: {msg}"
            ));
        }
        #[cfg(test)]
        if stage == "trace" && FAILURES.get() > 0 {
            FAILURES.set(FAILURES.get() - 1);
            self.injected.set(true);
            return Err(format!("injected test failure after {stage} command {index}"));
        }
        Ok(())
    }
}

pub(super) fn run<T>(
    core: bool,
    start: u32,
    mut render: impl FnMut(&Attempt) -> Result<T, String>,
) -> Result<T, String> {
    // A shared display can request the conservative path up front.
    // This is explicit for *both* sides of a benchmark. No replay on
    // failure, no second workload, and no change to the requested spp.
    if neoblender_ir::envvar::var("CORE_PACED").as_deref() == Ok("1") {
        return render(&Attempt::new(core, true));
    }
    // Only synthetic failures may exercise checkpoint restoration. There
    // is no production retry branch, including on a timeout or device reset.
    #[cfg(test)]
    if core && SERIAL.get() {
        return render(&Attempt::new(true, true));
    }
    #[cfg(test)]
    if core && FAIL_AT.get() == Some(start) {
        FAIL_AT.set(None);
        fail_next_traces(1);
    }
    let first = Attempt::new(core, false);
    let result = render(&first);
    #[cfg(not(test))]
    let _ = start;
    #[cfg(test)]
    if let Err(original) = &result {
        if core
            && first.injected.get()
            && !matches!(
                neoblender_ir::envvar::var("CORE_DIAGNOSTICS").as_deref(),
                Ok("stages" | "encoders")
            )
        {
            REPLAY_FROM.set(Some(start));
            return render(&Attempt::new(true, true)).map_err(|e| format!("{original}, Metal retry failed ({e})"));
        }
    }
    result
}

// Limit continuous GPU occupancy on a shared display device. A short
// individual command need not leave any idle interval between commands.
// Only pause after the entire local queue has been drained. During recovery
// keep the reduced queue depth for all remaining reference checkpoints.
#[derive(Clone, Copy)]
struct Pacing {
    inflight: usize,
    burst: Duration,
    gap: Duration,
}

impl Pacing {
    fn new(reference: bool, recovering: bool) -> Option<Self> {
        let (inflight, burst, gap) = match (reference, recovering) {
            (_, true) => (1, 5, 3),
            (true, false) => (2, 12, 2),
            _ => return None,
        };
        Some(Self {
            inflight,
            burst: Duration::from_millis(burst),
            gap: Duration::from_millis(gap),
        })
    }

    fn pause(self, elapsed: Duration) -> Option<Duration> {
        (elapsed >= self.burst).then_some(self.gap)
    }
}

// Never count time spent preparing another command as time executing
// on the GPU. Limit the host interval too. Bad timestamps fail closed.
fn count_busy(busy: Duration, elapsed: Duration, seconds: f64) -> Option<Duration> {
    if !seconds.is_finite() || seconds <= 0. || seconds > 1. {
        return None;
    }
    if elapsed >= Duration::from_millis(10) {
        return Some(elapsed);
    }
    Some(busy + Duration::from_secs_f64(seconds))
}

#[test]
fn tile_budget_busy_time_needs_completed_commands_and_a_wall_limit() {
    let ms = Duration::from_millis;
    let pace = Pacing::new(true, true).unwrap();
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(count_busy(ms(0), ms(6), value).is_none());
    }
    assert_eq!(pace.pause(count_busy(ms(3), ms(7), 0.001).unwrap()), None);
    assert_eq!(pace.pause(count_busy(ms(4), ms(7), 0.001).unwrap()), Some(ms(3)));
    assert_eq!(pace.pause(count_busy(ms(1), ms(10), 0.0001).unwrap()), Some(ms(3)));
}

// A full-duration timer may be coalesced far past the intended idle
// deadline. Ask for one early wake, then block for any time left. Only
// the monotonic deadline authorizes a submit; never poll or busy-wait.
fn wait_for_gap(end: Instant, split: bool) -> Instant {
    let mut now = Instant::now();
    if split {
        let left = end.saturating_duration_since(now);
        if left > Duration::from_micros(150) {
            std::thread::sleep(left * 2 / 3);
            now = Instant::now();
        }
    }
    while now < end {
        std::thread::sleep(end - now);
        now = Instant::now();
    }
    now
}

#[test]
fn tile_budget_split_gap_never_shortens_the_desktop_pause() {
    for split in [false, true] {
        for us in [0, 90, 150, 200, 1800, 3000] {
            let end = Instant::now() + Duration::from_micros(us);
            assert!(wait_for_gap(end, split) >= end);
        }
    }
}

pub(super) struct Passes<'a> {
    attempt: &'a Attempt,
    pub(super) pressure: StillPressure,
    keep: bool,
    pacing: Option<Pacing>,
    limit: usize,
    last_yield: Instant,
    gpu_burst: Option<Duration>,
    pub yields: usize,
    pub idle: Duration,
    encode_during_gap: bool,
    split_gap: bool,
    pub least_slack: Option<Duration>,
    resume: Option<Instant>,
    checked: usize,
    total: usize,
    pub commands: Vec<Command>,
}

impl<'a> Passes<'a> {
    pub fn new(attempt: &'a Attempt, keep: bool, reference: bool, recovering: bool) -> Self {
        let pacing = Pacing::new(reference, recovering || attempt.serial);
        Self {
            attempt,
            pressure: StillPressure::default(),
            keep,
            pacing,
            limit: pacing.map_or(3, |p| p.inflight),
            last_yield: Instant::now(),
            gpu_burst: None,
            yields: 0,
            idle: Duration::ZERO,
            encode_during_gap: false,
            split_gap: false,
            least_slack: None,
            resume: None,
            checked: 0,
            total: 0,
            commands: Vec::new(),
        }
    }

    // Keep at most one outstanding trace in a diagnostic run. Metal may
    // label the first reported encoder Affected even when a different
    // command is responsible. Remove that ambiguity within this render.
    pub fn isolate(&mut self) {
        self.limit = 1;
    }

    // Explicit serialization and single-command isolation also apply to
    // a core-off control. Batch size alone never drains the stream.
    fn must_drain(&self, pending: usize) -> bool {
        (self.attempt.core || self.attempt.serial || self.limit == 1) && pending >= self.limit
    }

    pub(super) fn count_serial_gpu_time(&mut self) {
        if self.attempt.serial && self.limit == 1 {
            self.gpu_burst = Some(Duration::ZERO);
        }
    }

    // Only the serial wavefront path with its adaptive check appended
    // has a single commit site. The just-finished command must have
    // completed before we reuse any encoding resources or shared buffers.
    pub(super) fn overlap_encoding(&mut self, split: bool) {
        self.encode_during_gap = self.gpu_burst.is_some() && self.limit == 1;
        self.split_gap = self.encode_during_gap && split;
    }

    pub(super) fn before_commit(&mut self) {
        if let Some(end) = self.resume.take() {
            let start = Instant::now();
            self.last_yield = wait_for_gap(end, self.split_gap);
            let slack = self.last_yield.duration_since(end);
            self.least_slack = Some(self.least_slack.map_or(slack, |s| s.min(slack)));
            self.idle += self.last_yield - start;
        }
    }

    pub fn submitted(&mut self, cb: Command) -> Result<(), String> {
        self.submitted_grid(cb, crate::metal_budget::LIMIT_MS, 0)
    }

    pub(super) fn submitted_grid(&mut self, cb: Command, soft_ms: f64, work: usize) -> Result<(), String> {
        let timer = self.gpu_burst.map(|_| cb.clone());
        self.commands.push(cb);
        if work != 0 || self.must_drain(self.commands.len() - self.checked) {
            self.finish_grid(soft_ms, work)?;
            if let Some(cb) = timer {
                self.gpu_burst = count_busy(
                    self.gpu_burst.unwrap(),
                    self.last_yield.elapsed(),
                    cb.GPUEndTime() - cb.GPUStartTime(),
                );
            }
            if let Some(gap) = self
                .pacing
                .and_then(|p| p.pause(self.gpu_burst.unwrap_or_else(|| self.last_yield.elapsed())))
            {
                self.gpu_burst = self.gpu_burst.map(|_| Duration::ZERO);
                self.resume = Some(Instant::now() + gap);
                if !self.encode_during_gap {
                    self.before_commit();
                }
                self.yields += 1;
            }
        }
        Ok(())
    }

    /// A bounded auxiliary tile must retire before the next tile can reuse
    /// its queue or the film. Preserve trace pacing and retained timestamps.
    /// A failed guide must never schedule another attempt on this device.
    pub fn submitted_guide(&mut self, cb: Command, work: usize) -> Result<(), String> {
        debug_assert_eq!(self.checked, self.commands.len());
        let result = self.submitted_grid(cb, crate::metal_budget::LIMIT_MS, work);
        #[cfg(test)]
        if result.is_err() {
            self.attempt.injected.set(false);
        }
        result
    }

    pub fn finish(&mut self) -> Result<(), String> {
        self.finish_grid(crate::metal_budget::LIMIT_MS, 0)
    }

    fn finish_grid(&mut self, soft_ms: f64, work: usize) -> Result<(), String> {
        if self.commands.is_empty() && self.total == 0 {
            return Err("no samples".into());
        }
        // The first failure can be a victim. Report every failed
        // command before releasing the leases. A permanent second
        // failure must not be masked by a transient first one.
        let mut errors = Vec::new();
        for (i, cb) in self.commands.iter().enumerate().skip(self.checked) {
            self.total += 1;
            cb.waitUntilCompleted();
            // Keep injected failures scoped to one per attempt.
            #[cfg(test)]
            if !errors.is_empty() && cb.status() == Status::Completed {
                continue;
            }
            if let Err(message) = self.attempt.check_result(cb, "trace", self.total) {
                errors.push(message);
                continue;
            }
            // Grids drain immediately. Any preceding commands were ordinary
            // auxiliary submissions, each accounted once even when retained.
            let (soft, paths) = if i + 1 == self.commands.len() {
                (soft_ms, work)
            } else {
                (crate::metal_budget::LIMIT_MS, 0)
            };
            if let Err(e) = self.pressure.observe([cb.GPUStartTime(), cb.GPUEndTime()], soft, paths) {
                errors.push(format!("Metal still command {}: {e}", self.total));
            }
        }
        if !errors.is_empty() {
            self.checked = self.commands.len();
            return Err(errors.join(" | "));
        }
        if !self.keep {
            self.commands.clear();
        }
        self.checked = self.commands.len();
        Ok(())
    }
}

impl Drop for Passes<'_> {
    fn drop(&mut self) {
        self.before_commit();
        // Also runs on early returns inside encoding, before the leases on
        // the mutable accumulators are released.
        for cb in &self.commands[self.checked..] {
            cb.waitUntilCompleted();
        }
    }
}

// The second decision uses only samples already accumulated for a
// complete still. Never change fixed-spp, windows or ordinary adaptive jobs.
pub(super) fn refine_stop(pilot: Option<u32>, ceiling: u32, wf: bool, requested: Option<&str>) -> Option<u32> {
    let first = pilot?;
    let n = requested?.parse::<u32>().ok()?;
    (wf && n > first && n < ceiling && n >= 16 && n % 4 == 0).then_some(n)
}

#[cfg(test)]
#[test]
fn second_decision_is_bounded_and_opt_in() {
    for wf in [true, false] {
        for pilot in [None, Some(8), Some(20)] {
            for n in 0..=160 {
                let ok = wf && pilot.is_some_and(|p| n > p) && n >= 16 && n < 144 && n % 4 == 0;
                assert_eq!(refine_stop(pilot, 144, wf, Some(&n.to_string())), ok.then_some(n));
            }
        }
    }
    for bad in [None, Some("-1"), Some(""), Some("unlimited")] {
        assert_eq!(refine_stop(Some(4), 128, true, bad), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_pressure_only_reduces_future_work_and_keeps_complete_rows() {
        for soft_ms in [GLASS_SOFT_MS, TRACE_SOFT_MS, crate::metal_budget::LIMIT_MS] {
            let mut pressure = StillPressure::default();
            assert_eq!(pressure.bound(65_536, 2048), 65_536);
            pressure
                .observe([1., 1. + (soft_ms + 1.) / 1000.], soft_ms, 32_768)
                .unwrap();
            assert_eq!(pressure.bound(65_536, 2048), 16_384);
            assert_eq!(pressure.bound(8192, 2048), 8192);
            assert_eq!(pressure.bound(65_536, 20_000), 20_000);
            pressure.observe([2., 2.001], soft_ms, 1024).unwrap();
            assert_eq!(pressure.bound(65_536, 2048), 16_384);
            pressure.observe([3., 3.11], soft_ms, 12_288).unwrap();
            assert_eq!(pressure.bound(65_536, 2048), 6144);
        }
    }

    #[test]
    fn slow_auxiliary_commands_reduce_the_next_grid_and_bad_clocks_stop() {
        let mut pressure = StillPressure::default();
        pressure.observe([1., 1.11], 100., 0).unwrap();
        assert_eq!(pressure.bound(8192, 512), 4096);
        assert_eq!(pressure.bound(16384, 512), 4096);
        for invalid in [[0., 1.], [1., 1.], [2., 1.], [1., f64::NAN], [1., 1.25]] {
            assert!(pressure.observe(invalid, 100., 1024).is_err());
        }
    }

    #[test]
    fn explicit_serial_drains_each_submission_for_legacy_and_core() {
        for core in [false, true] {
            let serial = Attempt::new(core, true);
            let paced = Passes::new(&serial, false, false, false);
            assert!(!paced.must_drain(0));
            assert!(paced.must_drain(1));
            assert!(paced.pacing.is_some());
            let ordinary = Attempt::new(core, false);
            let queue = Passes::new(&ordinary, false, false, false);
            assert!(!queue.must_drain(1));
            assert_eq!(queue.must_drain(3), core);
            let mut isolated = Passes::new(&ordinary, false, false, false);
            isolated.isolate();
            assert!(isolated.must_drain(1));
            let guarded = Passes::new(&ordinary, false, false, true);
            assert!(guarded.must_drain(1));
            assert!(guarded.pacing.is_some());
        }
    }

    #[test]
    fn serial_720p_limits_group_size_for_both_paths() {
        for core in [false, true] {
            let a = Attempt::new(core, true);
            let cap = a.wavefront_capacity(16usize << 30);
            assert_eq!(a.batch(cap, 1280 * 720, 128), 1);
            assert_eq!(Pacing::new(false, a.recovering()).unwrap().inflight, 1);
        }
    }

    #[test]
    fn short_pilot_respects_fixed_samples_and_only_restores_explicit_requests() {
        use crate::adaptive::Adaptive;
        for n in [64, 80] {
            assert!(Adaptive::new(n, 0.01, 0).is_none());
            for flag in [
                None,
                Some("0"),
                Some("off"),
                Some("false"),
                Some("NaN"),
                Some("-1"),
                Some("bad"),
            ] {
                assert!(short_pilot(n, flag).is_none());
            }
            assert_eq!(short_pilot(n, Some("0.01")), Adaptive::new(n, 0.01, 4));
            assert!(short_pilot(n, Some("auto")).is_some());
        }
        assert!(short_pilot(63, Some("0.01")).is_none());
        assert!(short_pilot(1024, Some("0.01")).is_none());
    }

    #[test]
    fn split_only_with_room_for_the_whole_wavefront_pass() {
        let room = 16usize << 30;
        for serial in [false, true] {
            let a = Attempt::new(true, serial);
            let frame = 1280 * 720;
            assert!(a.split_reference(true, frame, room));
            assert!(a.split_reference(true, 1920 * 1080, room));
            assert!(!a.split_reference(false, frame, room));
            assert!(!a.split_reference(true, frame, 4usize << 30));
            assert!(!a.split_reference(true, 3840 * 2160, room * 4));
            assert!(!a.split_reference(true, 0, room));
            assert!(!a.split_reference(true, usize::MAX, room));
            assert!(!Attempt::new(false, serial).split_reference(true, frame, room));
        }
    }

    #[test]
    fn reference_backoff_needs_an_idle_interval() {
        assert!(Pacing::new(false, false).is_none());
        let normal = Pacing::new(true, false).unwrap();
        let retry = Pacing::new(true, true).unwrap();
        assert_eq!(normal.inflight, 2);
        assert_eq!(retry.inflight, 1);
        assert!(retry.gap > normal.gap && retry.burst < normal.burst);
        assert_eq!(normal.pause(Duration::from_millis(11)), None);
        assert_eq!(normal.pause(Duration::from_millis(12)), Some(Duration::from_millis(2)));
        assert_eq!(retry.pause(Duration::from_millis(5)), Some(Duration::from_millis(3)));
    }

    #[test]
    fn bands_cover_the_film_without_crossing_a_row() {
        for (width, height) in [(1, 1), (321, 181), (1280, 720), (3840, 2160), (8192, 113)] {
            for n in [1, 2, 8, 32, 64] {
                for serial in [false, true] {
                    let a = Attempt::new(true, serial);
                    let limit = if serial { 131_072 } else { 393_216 };
                    let rows = a.band_rows(width, height, n, 393_216);
                    assert!(rows > 0 && rows <= height);
                    assert!(rows == height || rows < 8 || rows % 8 == 0);
                    let mut visited = vec![0; height as usize];
                    for first in (0..height).step_by(rows as usize) {
                        let end = (first + rows).min(height);
                        assert!((end - first) * width * n <= limit.max(width * n));
                        for x in &mut visited[first as usize..end as usize] {
                            *x += 1;
                        }
                    }
                    assert!(visited.iter().all(|x| *x == 1));
                    assert_eq!(a.band_rows(width, height, n, 0), height);
                    assert_eq!(Attempt::new(false, serial).band_rows(width, height, n, 393_216), rows);
                }
            }
        }
    }

    #[test]
    fn only_synthetic_failures_replay_once() {
        for (core, injected, expected) in [(true, true, 2), (false, true, 1), (true, false, 1)] {
            let mut n = 0;
            let result: Result<(), _> = run(core, 0, |a| {
                assert_eq!(a.serial, n == 1);
                n += 1;
                a.injected.set(injected);
                Err("failed".into())
            });
            assert!(result.is_err());
            assert_eq!(n, expected);
        }
    }

    #[test]
    fn small_wavefronts_preserve_resolve_groups_and_reference_boundaries() {
        let cap = 2_097_152;
        for (core, serial) in [(false, false), (false, true), (true, true), (true, false)] {
            let attempt = Attempt::new(core, serial);
            for spp in [1, 63, 64, 65, 128, 129, 191, 320, 512, 513, 2048, 8192] {
                for pixels in [1, 576, 1600, 2304, 4096, 4097, 8192, 320 * 180, 768 * 432, 1280 * 720] {
                    let group = attempt.batch(cap, pixels, spp);
                    for stride in [0, 192, 256] {
                        let batch = attempt.bundled_batch(cap, pixels, spp, group, stride);
                        assert!(batch >= group && batch <= spp && batch.is_multiple_of(group));
                        if batch > group {
                            assert!(core && !serial && group == 64);
                            assert!(stride.is_multiple_of(batch));
                            assert!(pixels * batch as usize <= 524_288);
                        }
                        if !core || serial || pixels > 4096 {
                            assert_eq!(batch, group);
                        }
                    }
                }
            }
        }
        let a = Attempt::new(true, false);
        assert_eq!(a.bundled_batch(cap, 576, 512, 64, 0), 512);
        assert_eq!(a.bundled_batch(cap, 4096, 2048, 64, 256), 128);
        assert_eq!(a.bundled_batch(cap, 576, 2048, 64, 256), 256);
        assert_eq!(a.bundled_batch(cap, 576, 2048, 32, 256), 64);
    }

    #[test]
    fn packing_preserves_sample_groups_and_checkpoints() {
        for serial in [false, true] {
            let a = Attempt::new(true, serial);
            let cap = a.paths(3_700_000);
            for spp in [81, 128, 191, 256, 1024] {
                let adaptive = crate::adaptive::Adaptive::new(spp, 0.01, 16).unwrap();
                for film in [317 * 179, 640 * 360, 960 * 540, 1920 * 1080, 3840 * 2160] {
                    let group = a.batch(cap, film, spp);
                    for npx in [film, film / 3, 1] {
                        let capacity = npx * (a.batch(cap, npx, spp) / group * group) as usize;
                        for live in [1, npx.div_ceil(7), npx] {
                            let packed = a.packed_batch(capacity, live, spp, group);
                            assert!(packed > 0 && packed as usize * live <= capacity);
                            let groups = |batch: u32| {
                                let mut samples = Vec::new();
                                let mut i = 0;
                                while i < spp {
                                    let end = (i + batch).min(adaptive.next_stop(i, spp));
                                    while i < end {
                                        let next = end.min(i + group);
                                        samples.push((i, next));
                                        i = next;
                                    }
                                }
                                samples
                            };
                            assert_eq!(groups(group), groups(packed));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn real_failures_stop_before_a_second_metal_submission() {
        for msg in [
            "kIOGPUCommandBufferCallbackErrorHang",
            "kIOGPUCommandBufferCallbackErrorInnocentVictim",
            "kIOGPUCommandBufferCallbackErrorImpactingInteractivity",
            "timeout",
        ] {
            let mut attempts = 0;
            let result: Result<(), String> = run(true, 0, |_| {
                attempts += 1;
                Err(msg.to_string())
            });
            assert_eq!(result.unwrap_err(), msg);
            assert_eq!(attempts, 1);
        }
    }

    #[test]
    fn still_dispatch_budget_is_bounded() {
        for serial in [true, false] {
            let a = Attempt::new(true, serial);
            let paths = a.paths(8_000_000);
            for pixels in [1, 96 * 54, 640 * 360, 960 * 540, 1920 * 1080, 3840 * 2160] {
                for spp in [1, 4, 16, 64, 1024, 8192] {
                    let b = a.batch(paths, pixels, spp);
                    assert!((1..=spp).contains(&b));
                    assert!(b as usize * pixels <= paths.max(pixels));
                    assert!(b <= if serial { 8 } else { 64 });
                }
            }
        }
    }
}

/// Restore a bounded fraction of measured RGB only across a supported
/// discontinuity. Two standard errors on each side must leave a gap.
/// Use one gain for all channels so the output stays between both estimates.
pub(super) fn edge_detail(w: usize, raw: &[[f32; 3]], variance: &[f32], filtered: &mut [[f32; 3]]) {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() == variance.len() && raw.len() % w == 0);
    let h = raw.len() / w;
    let lum = |p: &[f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let measurement: Vec<_> = raw.iter().zip(variance).map(|(p, v)| [lum(p), v.sqrt()]).collect();
    filtered.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let [y, se] = measurement[i];
        let filtered_y = lum(dst);
        // A rare reflection can miss the light on every path. Its almost
        // black estimate then has tiny variance despite very high error.
        if y < 0.5 * filtered_y {
            return;
        }
        let diff = y - filtered_y;
        if !diff.is_finite() || !se.is_finite() || y <= 4. * se || diff * diff <= 2. * variance[i] {
            return;
        }
        let (col, row) = (i % w, i / w);
        let (mut hi, mut lo) = (0.0_f32, f32::INFINITY);
        for py in row.saturating_sub(1)..=(row + 1).min(h - 1) {
            for px in col.saturating_sub(1)..=(col + 1).min(w - 1) {
                let [m, s] = measurement[py * w + px];
                if m.is_finite() && s.is_finite() && m >= 0. {
                    hi = hi.max(m - 2. * s);
                    lo = lo.min(m + 2. * s);
                }
            }
        }
        if hi <= 0. || y <= 0.1 * hi || lo >= 0.6 * hi {
            return;
        }
        let support = ((0.6 * hi - lo) / (0.4 * hi)).min(1.);
        let gain = support * (1. - 2. * variance[i] / (diff * diff));
        if gain.is_finite() && gain > 0. {
            for (channel, measured) in dst.iter_mut().zip(raw[i]) {
                *channel += gain * (measured - *channel);
            }
        }
    });
}

#[test]
fn glass_edges_require_local_contrast_and_precision() {
    let raw = [[0.01; 3], [0.5; 3], [1.; 3], [2.; 3]];
    let mut filtered = [[0.1; 3], [0.8; 3], [0.5; 3], [1.; 3]];
    let original = filtered;
    edge_detail(2, &raw, &[0., 0.0004, 0.125, f32::NAN], &mut filtered);
    // Too dark, supported edge, noisy, invalid.
    assert_eq!(filtered[0], original[0]);
    assert!(filtered[1][0] > raw[1][0] && filtered[1][0] < original[1][0]);
    assert_eq!(filtered[2..], original[2..]);

    let mut flat = [[0.25; 3]; 4];
    edge_detail(1, &[[0.8; 3]; 4], &[0.; 4], &mut flat);
    assert_eq!(flat, [[0.25; 3]; 4]);
    let mut singleton = [[0.5; 3]];
    edge_detail(1, &[[1.; 3]], &[0.], &mut singleton);
    assert_eq!(singleton, [[0.5; 3]]);
}

#[test]
fn near_black_missed_reflections_do_not_punch_holes_in_an_edge() {
    let raw = [[0.0002; 3], [0.001; 3], [0.004; 3]];
    let mut filtered = [[0.002; 3], [0.02; 3], [0.004; 3]];
    let original = filtered;
    edge_detail(3, &raw, &[1e-10; 3], &mut filtered);
    assert_eq!(filtered[1], original[1]);
}

#[test]
fn edge_recovery_stays_on_the_same_rgb_segment() {
    let raw = [[0.001; 3], [1., 2., 3.]];
    let mut filtered = [[0.1; 3], [3., 1., 0.]];
    edge_detail(2, &raw, &[0., 0.01], &mut filtered);
    let [r, g, b] = filtered[1];
    let gain = (3. - r) * 0.5;
    assert!(gain > 0. && gain <= 1.);
    assert!((g - 1. - gain).abs() < 1e-5);
    assert!((b - 3. * gain).abs() < 1e-5);
}

/// An optional extension of an ordinary (never a raw or reference)
/// adaptive still. The caller chooses the actual sample cap. The first
/// budget must be a real full-film convergence boundary below that cap.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) struct SpecularBudget {
    pub first: u32,
    pub mask: u32,
    refresh: u32,
}

impl SpecularBudget {
    pub fn new(adaptive: crate::adaptive::Adaptive, cap: u32, from: &str, kind: &str, thin: bool) -> Option<Self> {
        let first = from.parse::<u32>().ok()?;
        if !(64..cap).contains(&first) || cap > 4096 || !adaptive.is_check(first) {
            return None;
        }
        let mask = match kind {
            "reflect" => 1,
            "through" => 2,
            "both" => 3,
            _ => return None,
        };
        let refresh = if thin && 4 * first < cap && adaptive.is_check(4 * first) {
            4 * first
        } else {
            cap
        };
        Some(Self { first, mask, refresh })
    }

    // The adaptive and compact modes already own the high guide bits.
    // Only a non-replay wavefront with no HDR path guide can borrow this
    // otherwise zero word. Never use bits 0 or 1 (HDR / volume history).
    pub fn word(self) -> u32 {
        (self.first << 8) | (self.mask << 2)
    }

    pub fn next_stop(self, start: u32, usual: u32, cap: u32) -> u32 {
        if start < self.first {
            usual.min(self.first)
        } else if start < self.refresh {
            self.refresh
        } else {
            cap
        }
    }

    // The caller also checks its original adaptive predicate including
    // done < cap. No adaptive launch or extra readback at the final cap.
    pub fn check(self, done: u32) -> bool {
        done <= self.first || done == self.refresh
    }
}

#[test]
fn specular_budget_respects_original_checks_and_never_extends_the_cap() {
    let a = crate::adaptive::Adaptive::new(4096, 0.01, 16).unwrap();
    let b = SpecularBudget::new(a, 4096, "256", "through", true).unwrap();
    assert_eq!(b.word() >> 8, 256);
    assert_eq!(b.word() & 255, 8);
    assert_eq!(b.next_stop(224, 240, 4096), 240);
    assert_eq!(b.next_stop(240, 272, 4096), 256);
    assert_eq!(b.next_stop(256, 272, 4096), 1024);
    assert_eq!(b.next_stop(1024, 1040, 4096), 4096);
    assert!(b.check(256) && b.check(1024) && !b.check(512));
    for bad in ["0", "32", "255", "4096", "5000", "4294967295", "off"] {
        assert!(SpecularBudget::new(a, 4096, bad, "both", false).is_none());
    }
    assert!(SpecularBudget::new(a, 4097, "128", "both", false).is_none());
    assert!(SpecularBudget::new(a, 1024, "128", "", false).is_none());
    let c = SpecularBudget::new(a, 999, "320", "reflect", false).unwrap();
    assert_eq!(c.word() & 255, 4);
    assert_eq!(c.next_stop(320, 336, 999), 999);
    assert!(!c.check(336));
    let d = SpecularBudget::new(a, 4096, "256", "both", false).unwrap();
    assert_eq!(d.word() & 255, 12);
    assert_eq!(d.next_stop(256, 272, 4096), 4096);
}

/// Suppress pairs of bright/dark filter ridges on smooth, high-SNR glass.
/// An overshoot can affect just one colour channel. Use the stronger of
/// two orthogonal estimates for each, bounded by the measured channel.
/// No assumption that the film edge, a flat patch, or a highlight is bad.
pub(super) fn reduce_ringing(w: usize, raw: &[[f32; 3]], variance: &[f32], filtered: &mut [[f32; 3]]) {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() == variance.len() && raw.len() % w == 0);
    let h = raw.len() / w;
    if w < 9 && h < 9 {
        return;
    }
    let lum = |p: &[f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    // Fixed input snapshot so both orientations and every worker see
    // the same network output. A zero luminance marks unusable support.
    let data: Vec<_> = raw
        .iter()
        .zip(variance)
        .zip(filtered.iter())
        .map(|((p, &v), q)| {
            let (y, f) = (lum(p), lum(q));
            let usable = f > 0.
                && v > 0.
                && y * y > 16. * v
                && y >= 0.5 * f
                && y <= 2. * f
                && p.iter().chain(q.iter()).all(|c| c.is_finite() && *c >= 0.);
            (*q, if usable { f } else { 0. }, y)
        })
        .collect();

    // Test agreement between the two halves excluding their centre.
    // Estimate dispersion from the eight local residuals, with a floor
    // derived from the relative uncertainty of the path luminance.
    let line = |i: usize, stride: usize, channel: usize| {
        let f = data[i].1;
        if f <= 0. {
            return None;
        }
        let mut sides = [0.; 2];
        let (mut floor, mut sq) = (0., 0.);
        for k in 1..=4 {
            for (side, j) in [i - k * stride, i + k * stride].into_iter().enumerate() {
                let (out, fj, y) = data[j];
                if (fj - f).abs() > 0.25 * f {
                    return None;
                }
                let measured = raw[j][channel];
                let residual = measured - out[channel];
                let scale = (measured / y).max(0.5);
                floor += variance[j] * scale * scale;
                sq += residual * residual;
                sides[side] += residual;
            }
        }
        let sum = sides[0] + sides[1];
        let var = ((sq - sum * sum * 0.125) * (8. / 7.)).max(floor);
        let score = sum * sum / var;
        score.is_finite().then_some((sides, sum, score))
    };
    filtered.par_iter_mut().enumerate().for_each(|(i, rgb)| {
        let (original, f, _) = data[i];
        if f <= 0. {
            return;
        }
        let (x, y) = (i % w, i / w);
        for (ch, dst) in rgb.iter_mut().enumerate() {
            let delta = raw[i][ch] - original[ch];
            if delta == 0. {
                continue;
            }
            let mut best = 4.;
            for (along, len, step, across, depth, pitch) in [(x, w, 1, y, h, w), (y, h, w, x, w, 1)] {
                if along < 4 || along + 4 >= len {
                    continue;
                }
                let Some(([a, b], sum, score)) = line(i, step, ch) else {
                    continue;
                };
                if score <= best || a * delta <= 0. || b * delta <= 0. {
                    continue;
                }
                // Confirm the opposite sign across the putative ridge.
                // The two estimates of the underlying colour must agree.
                let opposite = |j: usize| {
                    line(j, step, ch).is_some_and(|(_, other, confidence)| {
                        let gap = data[j].0[ch] - original[ch] + (other - sum) * 0.125;
                        other * sum < 0. && confidence > 2.25 && gap.abs() < 0.15 * original[ch].max(0.5 * f)
                    })
                };
                if (across > 0 && opposite(i - pitch)) || (across + 1 < depth && opposite(i + pitch)) {
                    best = score;
                    let correction = sum * 0.125 * (1. - 2. / score);
                    *dst = original[ch] + correction.abs().min(delta.abs()).copysign(delta);
                }
            }
        }
    });
}

#[test]
fn paired_residuals_never_spread_to_another_channel() {
    let raw = [[1.; 3]; 18];
    for c in 0..3 {
        let mut out = raw;
        for (i, p) in out.iter_mut().enumerate() {
            p[c] = if i < 9 { 1.2 } else { 0.8 };
        }
        let before = out;
        reduce_ringing(9, &raw, &[0.001; 18], &mut out);
        assert!((1.0..1.1).contains(&out[4][c]));
        assert!((0.9..=1.0).contains(&out[13][c]));
        for (i, p) in out.iter().enumerate() {
            for ch in 0..3 {
                if ch != c || (i != 4 && i != 13) {
                    assert_eq!(p[ch], before[i][ch]);
                }
            }
        }
        let mut noisy = before;
        let mut var = [0.001; 18];
        var[1] = f32::NAN;
        reduce_ringing(9, &raw, &var, &mut noisy);
        assert_eq!(noisy, before);
    }
}

#[test]
fn paired_residuals_require_neighbours_on_both_sides() {
    let input = [[1.; 3]; 27];
    let mut ringing = [[1.; 3]; 27];
    ringing[..9].fill([1.2; 3]);
    ringing[9..18].fill([0.8; 3]);
    let mut corrected = ringing;
    reduce_ringing(9, &input, &[0.001; 27], &mut corrected);
    assert!(corrected[4][0] >= 1. && corrected[4][0] < 1.1);
    assert!(corrected[13][0] <= 1. && corrected[13][0] > 0.9);
    for i in (0..27).filter(|&i| !matches!(i, 4 | 13)) {
        assert_eq!(corrected[i], ringing[i]);
    }

    let rotate = |i: usize| (i % 3) * 9 + i / 3;
    let mut rotated = std::array::from_fn::<_, 27, _>(|i| ringing[rotate(i)]);
    reduce_ringing(3, &input, &[0.001; 27], &mut rotated);
    for i in 0..27 {
        assert_eq!(rotated[i], corrected[rotate(i)]);
    }
    for v in [0., 0.25, f32::NAN] {
        let mut copy = ringing;
        reduce_ringing(9, &input, &[v; 27], &mut copy);
        assert_eq!(copy, ringing);
    }
    ringing[9..18].fill([1.; 3]);
    let mut copy = ringing;
    reduce_ringing(9, &input, &[0.001; 27], &mut copy);
    assert_eq!(copy, ringing);
    // Width or height below the support radius must be a no-op.
    reduce_ringing(1, &input, &[0.001; 27], &mut copy);
    assert_eq!(copy, ringing);
}

/// Correct spatially coherent OIDN residuals on the current film only.
/// A line fit follows a strong edge. A pooled colour estimate is reserved
/// for noisy, chromatic surfaces where neither edge direction is usable.
pub(super) fn glass_residuals(
    w: usize,
    raw: &[[f32; 3]],
    variance: &[f32],
    filtered: &mut [[f32; 3]],
    line: bool,
    chroma: bool,
) {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() == variance.len() && raw.len() % w == 0);
    let h = raw.len() / w;
    if w < 3 || h < 3 || !(line || chroma) {
        return;
    }
    let luma = |[r, g, b]: [f32; 3]| 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let good = |v: [f32; 3]| v.iter().all(|&x| x.is_finite() && x >= 0.);
    // Both passes read the same fixed snapshot. Invalid data breaks a
    // tangent instead of being treated as support on the dark side.
    let image: Vec<_> = filtered
        .iter()
        .zip(raw)
        .zip(variance)
        .map(|((&rgb, &src), &v)| {
            let f = luma(rgb);
            let valid = v.is_finite() && v >= 0. && good(rgb) && good(src) && f.is_finite();
            (rgb, if valid { f } else { 0. })
        })
        .collect();
    filtered.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let (base, f) = image[i];
        if f <= 0. || variance[i] <= 0. {
            return;
        }
        let (x, y) = (i % w, i / w);
        let contrast = |pos: usize, len: usize, step: usize| {
            let left = if pos > 0 { image[i - step].1 } else { f };
            let right = if pos + 1 < len { image[i + step].1 } else { f };
            ((left - f).abs().max((right - f).abs()), left > right)
        };
        let (dx, left) = contrast(x, w, 1);
        let (dy, above) = contrast(y, h, w);
        if line && dx.max(dy) > f.max(3. * dx.min(dy)) {
            let (along, len, stride, across, width, pitch, negative) = if dx > dy {
                (y, h, w, x, w, 1, left)
            } else {
                (x, w, 1, y, h, w, above)
            };
            if across == 0 || across + 1 == width {
                return;
            }
            // Use contiguous samples only. Stop at a corner, a sign
            // reversal or another edge. Include the centre exactly once.
            const R: usize = 12;
            let valid = |j: usize| {
                let a = image[j].1;
                let side = if negative { j - pitch } else { j + pitch };
                a >= 0.4 * f && a <= 2.5 * f && image[side].1 > 1.65 * a && variance[j] > 0.
            };
            if !valid(i) {
                return;
            }
            let before = (1..=R.min(along)).take_while(|&k| valid(i - k * stride)).count();
            let after = (1..=R.min(len - 1 - along))
                .take_while(|&k| valid(i + k * stride))
                .count();
            if before + after + 1 < R {
                return;
            }
            // Least-squares intercept for t = -before .. after. The weights
            // sum to 1 and cancel the linear term even at a film boundary.
            let n = (before + after + 1) as f32;
            let mid = 0.5 * (after as f32 - before as f32);
            let slope = 12. * mid / (n * n - 1.);
            let (mut projected, mut noise) = (0., 0.);
            let mut delta = [0.; 3];
            for k in 0..=before + after {
                let j = i - before * stride + k * stride;
                let coef = (1. - (k as f32 - before as f32 - mid) * slope) / n;
                let (out, fj) = image[j];
                projected += coef * fj;
                noise += coef * coef * variance[j];
                for ch in 0..3 {
                    delta[ch] += coef * (raw[j][ch] - out[ch]);
                }
            }
            let measured = projected + luma(delta);
            if noise > 0.
                && noise < (0.22 * f).powi(2)
                && (projected - f).abs() < 0.2 * f
                && measured > 0.6 * f
                && measured < 1.4 * f
                && delta.iter().all(|d| d.is_finite())
            {
                let weight = 0.65 * ((0.12 * f).powi(2) / noise).min(1.);
                for ch in 0..3 {
                    let limit = 0.25 * base[ch];
                    dst[ch] += (weight * delta[ch]).clamp(-limit, limit);
                }
            }
            return;
        }
        if !chroma {
            return;
        }
        let peak = base[0].max(base[1]).max(base[2]);
        let trough = base[0].min(base[1]).min(base[2]);
        if peak <= 1.5 * trough || f * f <= variance[i] || f * f >= 25. * variance[i] || luma(raw[i]) >= 4. * f {
            return;
        }
        // Pool RGB before taking a ratio. Rare paths that miss a light
        // have very low apparent variance; never use inverse variance to
        // give such samples a higher weight. Require similar hue and value.
        const R: usize = 12;
        let (mut a, mut b) = ([0.; 3], [0.; 3]);
        let (mut noise, mut count) = (0., 0usize);
        for yy in y.saturating_sub(R)..=(y + R).min(h - 1) {
            for xx in x.saturating_sub(R)..=(x + R).min(w - 1) {
                let j = yy * w + xx;
                let (other, g) = image[j];
                if (g - f).abs() >= 0.3 * f || (0..3).any(|ch| (other[ch] * f - base[ch] * g).abs() > 0.35 * peak * g) {
                    continue;
                }
                for ch in 0..3 {
                    a[ch] += raw[j][ch];
                    b[ch] += other[ch];
                }
                noise += variance[j];
                count += 1;
            }
        }
        let (p, q) = (luma(a), luma(b));
        if count * 5 < (2 * R + 1).pow(2) * 2
            || !p.is_finite()
            || !q.is_finite()
            || p <= 0.
            || noise >= (0.11 * q).powi(2)
            || (p - q).abs() >= 0.25 * q
        {
            return;
        }
        // Split the difference between a pure chromaticity correction and
        // the pooled radiance residual. Limit each channel to a 7.5% move.
        let scale = 0.5 * (1. + q / p);
        for ch in 0..3 {
            let limit = 0.075 * base[ch];
            dst[ch] += ((scale * a[ch] - b[ch]) * (0.5 * f / q)).clamp(-limit, limit);
        }
    });
}

#[test]
fn glass_residuals_follow_an_edge_without_crossing_it() {
    let w = 33;
    let mut film = vec![[0.2; 3]; w * w];
    let mut raw = film.clone();
    let var = vec![0.002; w * w];
    for y in 0..w {
        for x in 0..w {
            let i = y * w + x;
            if x < 4 {
                film[i] = [2.; 3];
                raw[i] = [2.; 3];
            } else if x == 4 {
                raw[i] = [0.23 + y as f32 * 0.0005; 3];
            }
        }
    }
    let transpose = |v: &[[f32; 3]]| (0..w * w).map(|i| v[i % w * w + i / w]).collect::<Vec<_>>();
    let mut other = transpose(&film);
    glass_residuals(w, &transpose(&raw), &var, &mut other, true, true);
    glass_residuals(w, &raw, &var, &mut film, true, true);
    assert_eq!(film, transpose(&other));
    for y in 0..w {
        let i = y * w + 4;
        assert!((film[i][0] - (0.2 + 0.65 * (raw[i][0] - 0.2))).abs() < 1.0e-6);
        assert_eq!(film[i + 1], [0.2; 3]);
        assert_eq!(film[i - 1], [2.; 3]);
    }
    // No bridging an interruption in the edge or a hole in the evidence.
    let mut invalid = raw.clone();
    invalid[16 * w + 4][0] = f32::NAN;
    let mut test = film.clone();
    glass_residuals(w, &invalid, &var, &mut test, true, true);
    assert_eq!(test[16 * w + 4], film[16 * w + 4]);
    assert!(test.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn glass_residuals_require_local_signal_and_bound_chromaticity() {
    let w = 25;
    let rgb = [0.12, 0.04, 0.01];
    let mut film = vec![rgb; w * w];
    let var = vec![0.0008; w * w];
    let i = w * w / 2;
    for sample in [rgb, [0.; 3], [2.; 3]] {
        glass_residuals(w, &vec![sample; w * w], &var, &mut film, true, true);
        assert_eq!(film[i], rgb);
    }
    let raw = vec![[0.15, 0.03, 0.005]; w * w];
    glass_residuals(w, &raw, &var, &mut film, true, true);
    assert!(film[i][0] > rgb[0] && film[i][1] < rgb[1]);
    for ch in 0..3 {
        assert!((film[i][ch] - rgb[ch]).abs() <= 0.0751 * rgb[ch]);
    }
    let orig = vec![rgb; w * w];
    let mut film = orig.clone();
    glass_residuals(w, &raw, &vec![f32::INFINITY; w * w], &mut film, true, true);
    assert_eq!(film, orig);
}
