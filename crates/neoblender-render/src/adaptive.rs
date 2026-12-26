//! Adaptive sampling with Cycles' convergence criterion, shared by every backend (docs/PBR_PARITY.md,
//! "Adaptive sampling").
//!
//! This module is the single definition of the rule. The CPU path tracer calls these functions directly; GPU
//! kernels (CUDA/Metal) implement the same per-pixel expressions in device code and take their
//! parameters (`threshold`, `min_samples`, `step`) from [`Adaptive`].
//!
//! The rule (Cycles `film_adaptive_sampling_convergence_check` / `filter_x` / `filter_y`, `AdaptiveSampling`):
//!
//! * every pixel keeps two sums: `I` over all its samples and `H` over the samples of class A only
//!   ([`is_class_a`], half of every aligned group of four sample indices);
//! * after at least `min_samples` samples, at the check points of [`Adaptive::next_stop`], its error is
//!   `Σ_rgb |I − 2H| / n  /  (1e-4 + sqrt(Σ_rgb I / n))` ([`pixel_error`]); it has converged when the error is below
//!   `threshold` (the user noise threshold × 5, as in Cycles);
//! * a pixel stays active while it or any of its 8 neighbours has not converged ([`dilate`]), so isolated bright
//!   paths in a pixel keep its neighbourhood sampling;
//! * a converged pixel stops sampling for good; its value is its sum divided by its own sample count.
//!
//! The variance of a single pixel's samples is **not** used: a pixel that has not yet found a rare bright path
//! (glass, caustics) has a small sample variance but an unstable half/full difference only once the path shows up,
//! and the long minimum sample count keeps it sampling until then.

/// Blender's default noise threshold (Render ▸ Sampling ▸ Noise Threshold).
pub(crate) const DEFAULT_THRESHOLD: f32 = 0.01;
/// Cycles checks convergence every 16 samples (`AdaptiveSampling::adaptive_step`).
pub(crate) const STEP: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Adaptive {
    /// Internal convergence threshold (user noise threshold × 5, as Cycles scales it).
    pub threshold: f32,
    /// Samples every pixel takes before its first convergence check.
    pub min_samples: u32,
    /// Samples between two convergence checks (a power of two).
    pub step: u32,
}

impl Adaptive {
    /// Cycles' parameters from the user noise threshold (`0` = automatic: `max(0.001, 1 / spp)`) and minimum sample
    /// count (`0` = automatic: `ceil(16 / threshold^0.3)`, at least 4: 0.1 → 32, 0.01 → 64, 0.001 → 128).
    /// `None` when adaptive sampling cannot stop any pixel before `spp`.
    pub(crate) fn new(spp: u32, noise_threshold: f32, min_samples: u32) -> Option<Self> {
        let (_, a) = Self::resolve(spp, noise_threshold, min_samples);
        (a.first_check() < spp).then_some(a)
    }

    /// Also return the effective UI target, even for a cap reached before the first check.
    pub(crate) fn resolve(spp: u32, noise_threshold: f32, min_samples: u32) -> (f32, Self) {
        let ui = if noise_threshold > 0.0 {
            noise_threshold
        } else {
            (1.0 / spp.max(1) as f32).max(0.001)
        };
        let min_samples = if min_samples > 0 {
            min_samples.max(4)
        } else {
            ((16.0 / ui.powf(0.3)).ceil() as u32).max(4)
        };
        let a = Self {
            threshold: ui * 5.0,
            min_samples,
            step: STEP,
        };
        (ui, a)
    }

    /// Default for a still render: on (Blender's default threshold and automatic minimum) when the image is
    /// denoised, off for raw renders (references, parity measurements) so their noise stays uniform.
    /// `NB_ADAPTIVE=off|0` disables it, `NB_ADAPTIVE=<threshold>` sets the noise threshold (`auto` = Cycles'
    /// automatic one), `NB_ADAPTIVE_MIN=<n>` the minimum sample count.
    pub(crate) fn for_still(spp: u32, denoise: bool) -> Option<Self> {
        #[cfg(test)]
        if let Some(t) = TEST_THRESHOLD.with(|c| c.get()) {
            return Self::new(spp, t, 0);
        }
        let min = neoblender_ir::envvar::var("ADAPTIVE_MIN")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        let threshold = neoblender_ir::envvar::var("ADAPTIVE").ok();
        Self::configured(spp, denoise, min, threshold.as_deref())
    }

    fn configured(spp: u32, denoise: bool, min: u32, threshold: Option<&str>) -> Option<Self> {
        let value = match threshold.map(str::trim) {
            Some("off" | "false") => return None,
            Some("auto") => 0.0,
            Some(v) => match v.parse::<f32>() {
                // A numeric zero always disables adaptation, including
                // decimal strings emitted by benchmark and host programs.
                Ok(0.0) => return None,
                Ok(x) => x,
                Err(_) => DEFAULT_THRESHOLD,
            },
            None if denoise => DEFAULT_THRESHOLD,
            None => return None,
        };
        Self::new(spp, value, min)
    }

    /// Only stops strictly before the last sample can affect neighbours.
    pub(crate) fn checks_before(&self, spp: u32) -> u32 {
        spp.saturating_sub(self.first_check()).div_ceil(self.step)
    }

    /// Number of samples taken when the first convergence check runs (Cycles: after the 0-based sample index
    /// `(min_samples + 1) | (step - 1)`).
    pub(crate) fn first_check(&self) -> u32 {
        (self.min_samples.saturating_add(1) | (self.step - 1)).saturating_add(1)
    }

    /// Sample count at which to stop next, after `done` samples (a convergence check point, or `spp`).
    pub(crate) fn next_stop(&self, done: u32, spp: u32) -> u32 {
        let first = self.first_check();
        let next = if done < first {
            first
        } else {
            (done | (self.step - 1)).saturating_add(1)
        };
        next.min(spp)
    }

    /// Whether `done` samples is a convergence check point.
    pub(crate) fn is_check(&self, done: u32) -> bool {
        done >= self.first_check() && done % self.step == 0
    }

    /// Converged by the pixel's own error (before the neighbourhood dilation).
    pub(crate) fn converged(&self, sum: [f32; 3], class_a_sum: [f32; 3], n: f32) -> bool {
        pixel_error(sum, class_a_sum, n) < self.threshold
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: noise threshold for renders started on this thread (instead of `NB_ADAPTIVE`, which would leak into
    /// tests running in parallel).
    pub(crate) static TEST_THRESHOLD: std::cell::Cell<Option<f32>> = const { std::cell::Cell::new(None) };
}

/// Class A of the two interleaved halves of the sample sequence (Cycles `sample_is_class_A`, following
/// Christensen et al., "Progressive Multi-Jittered Sample Sequences" §10.2.1): every aligned group of four
/// sample indices has two of each, and each half on its own stays well stratified.
#[inline]
pub(crate) fn is_class_a(sample: u32) -> bool {
    (sample & 0xaaaa_aaaa).count_ones() & 1 == 1
}

/// Per-pixel error: the half-buffer estimate `2H` against the full estimate `I`, relative to the square root of
/// the pixel's intensity. `sum` and `class_a_sum` are raw sums over the pixel's `n` samples.
#[inline]
pub(crate) fn pixel_error(sum: [f32; 3], class_a_sum: [f32; 3], n: f32) -> f32 {
    let k = 1.0 / n.max(1.0);
    let diff = (sum[0] - 2.0 * class_a_sum[0]).abs()
        + (sum[1] - 2.0 * class_a_sum[1]).abs()
        + (sum[2] - 2.0 * class_a_sum[2]).abs();
    let intensity = (sum[0] + sum[1] + sum[2]) * k;
    diff * k / (1e-4 + intensity.max(0.0).sqrt())
}

/// Neighbourhood rule: a pixel counts as converged only when it and its (up to) 8 neighbours have converged
/// (Cycles' horizontal then vertical filter passes).
pub(crate) fn dilate(w: usize, h: usize, own: &[bool]) -> Vec<bool> {
    let mut row = vec![false; own.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            row[i] = own[i] && (x == 0 || own[i - 1]) && (x + 1 == w || own[i + 1]);
        }
    }
    let mut out = vec![false; own.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            out[i] = row[i] && (y == 0 || row[i - w]) && (y + 1 == h || row[i + w]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_zero_and_automatic_sampling_are_distinct() {
        for denoise in [false, true] {
            for threshold in ["off", "false", "0", "0.0", " -0.00 ", "0e-2"] {
                assert_eq!(Adaptive::configured(512, denoise, 0, Some(threshold)), None);
            }
            assert_eq!(
                Adaptive::configured(512, denoise, 0, Some("auto")),
                Adaptive::new(512, 0., 0)
            );
            assert_eq!(
                Adaptive::configured(512, denoise, 9, Some(".01")),
                Adaptive::new(512, 0.01, 9)
            );
        }
    }

    #[test]
    fn region_margin_counts_exactly_the_intermediate_stops() {
        for minimum in [4, 15, 16, 31, 63, 64, 80, 256] {
            let a = Adaptive::new(4096, 0.01, minimum).unwrap();
            for spp in 1..=1025 {
                let mut n = 0;
                let mut done = 0;
                while done < spp {
                    done = a.next_stop(done, spp);
                    n += u32::from(done < spp && a.is_check(done));
                }
                assert_eq!(a.checks_before(spp), n);
            }
            assert_eq!(a.checks_before(u32::MAX), (u32::MAX - a.first_check()) / STEP + 1);
        }
    }

    #[test]
    fn checkpoints_never_wrap_near_the_limit() {
        for minimum in [u32::MAX, u32::MAX - 1, u32::MAX - 15] {
            assert!(Adaptive::new(u32::MAX, 0.1, minimum).is_none());
        }
        let a = Adaptive::new(u32::MAX, 0.1, 4).unwrap();
        assert_eq!(a.next_stop(u32::MAX - 16, u32::MAX), u32::MAX - 15);
        assert_eq!(a.next_stop(u32::MAX - 15, u32::MAX), u32::MAX);
        assert_eq!(a.next_stop(u32::MAX - 2, u32::MAX - 1), u32::MAX - 1);
    }

    #[test]
    fn cycles_parameters() {
        // Blender default threshold 0.01 → 64 minimum samples, first check after 80 samples, then every 16.
        let a = Adaptive::new(128, 0.01, 0).unwrap();
        assert_eq!(a.min_samples, 64);
        assert!((a.threshold - 0.05).abs() < 1e-7);
        assert_eq!(a.first_check(), 80);
        assert_eq!(a.next_stop(0, 128), 80);
        assert_eq!(a.next_stop(80, 128), 96);
        assert_eq!(a.next_stop(112, 128), 128);
        assert!(a.is_check(96) && !a.is_check(64) && !a.is_check(100));
        assert_eq!(Adaptive::new(1024, 0.1, 0).unwrap().min_samples, 32);
        assert_eq!(Adaptive::new(4096, 0.001, 0).unwrap().min_samples, 128);
        // Nothing to stop below the first check.
        assert!(Adaptive::new(64, 0.01, 0).is_none());
        assert!(Adaptive::new(80, 0.01, 0).is_none());
        // Automatic threshold: max(0.001, 1/spp).
        let auto = Adaptive::new(256, 0.0, 0).unwrap();
        assert!((auto.threshold - 5.0 / 256.0).abs() < 1e-7);
    }

    #[test]
    fn class_a_is_half_of_every_aligned_four() {
        for g in 0..64u32 {
            let n = (4 * g..4 * g + 4).filter(|&s| is_class_a(s)).count();
            assert_eq!(n, 2, "group {g}");
        }
        assert!(!is_class_a(0) && !is_class_a(1) && is_class_a(2) && is_class_a(3));
    }

    #[test]
    fn error_matches_cycles_expression() {
        // Half sum exactly half of the full sum: no error.
        assert_eq!(pixel_error([8.0, 4.0, 2.0], [4.0, 2.0, 1.0], 16.0), 0.0);
        // One bright sample in class B: I = 16 + 3 dim, H = 1.5 (dim class-A part).
        let e = pixel_error([19.0, 19.0, 19.0], [1.5, 1.5, 1.5], 32.0);
        let k = 1.0f32 / 32.0;
        let want = (3.0 * 16.0 * k) / (1e-4 + (57.0 * k).sqrt());
        assert!((e - want).abs() < 1e-6);
        // Black pixel converges.
        assert!(pixel_error([0.0; 3], [0.0; 3], 64.0) < 1e-6);
    }

    #[test]
    fn dilation_keeps_neighbours_active() {
        let (w, h) = (5, 4);
        let mut own = vec![true; w * h];
        own[2 * w + 2] = false;
        let d = dilate(w, h, &own);
        for y in 0..h {
            for x in 0..w {
                let near = (x as i32 - 2).abs() <= 1 && (y as i32 - 2).abs() <= 1;
                assert_eq!(d[y * w + x], !near, "({x},{y})");
            }
        }
    }
}
