//! Bounded online comparison for ordered Metal animation. Durations come from
//! the consumer (completed output frames), never from asynchronous submit calls.
//! Calibration frames are part of the film. No stalls, duplicate renders,
//! filesystem cache or cross-project state.
const WARMUP: usize = 2;
const WINDOW: usize = 6;
const HOLD: usize = 32;
const MAX_RECHECKS: u32 = 2;
const MIN_GAIN: f64 = 0.04;

// A completion can lag submission by one frame in the writer and another
// in the bounded frame pipe. Leave a useful run after *both* modes have
// been timed, even if neither measurement can finish early.
pub(crate) const PIPE_CAPACITY: usize = 1;
const PROBE_FRAMES: usize = WARMUP + WINDOW + PIPE_CAPACITY + 1;
const MIN_TAIL: usize = 4;
pub(crate) const MIN_FRAMES: usize = 2 * PROBE_FRAMES + MIN_TAIL;

#[derive(Clone, Copy, Debug, Default)]
pub struct ScheduleStats {
    /// Slots chosen for subsequent frames. gpu_pipeline_slots counts allocated slots.
    pub selected_slots: usize,
    pub single_frames: usize,
    pub dual_frames: usize,
    pub switches: u32,
    pub single_ms: Option<f64>,
    pub dual_ms: Option<f64>,
    pub comparisons: u32,
}

#[derive(Clone, Copy, Debug)]
struct Estimate {
    ms: f64,
    jitter: f64,
}

impl Estimate {
    fn from_intervals(intervals: &[f64], short: bool, single: Option<Self>) -> Option<Self> {
        // One slot can finish quickly while its partner waits. Likewise a
        // blocked pipe can drain two frames back to back. Measure complete
        // pairs so removing a stall doesn't also bias the cadence.
        if intervals.len() < 4 {
            return None;
        }
        let a = (intervals[0] + intervals[1]) * 0.5;
        let b = (intervals[2] + intervals[3]) * 0.5;
        if intervals.len() == 4 && short {
            let ms = (a + b) * 0.5;
            // During a dual trial the third pair cannot lower the median
            // below min(a, b), or the jitter penalty below the single-slot
            // value. Stop if even that best case misses the strict cutoff.
            let cannot_win = single.is_some_and(|s| a.min(b) + s.jitter >= (1. - MIN_GAIN) * s.ms);
            if cannot_win || (a - b).abs() <= MIN_GAIN * ms {
                return Some(Self {
                    ms,
                    jitter: (a - b).abs() * 0.5,
                });
            }
        }
        if intervals.len() < WINDOW {
            return None;
        }
        let c = (intervals[4] + intervals[5]) * 0.5;
        let mut pairs = [a, b, c];
        pairs.sort_by(f64::total_cmp);
        let ms = pairs[1];
        // Median absolute deviation of the three pair means.
        Some(Self {
            ms,
            jitter: (ms - pairs[0]).min(pairs[2] - ms),
        })
    }
}

#[derive(Debug)]
pub(crate) struct Scheduler {
    pub(crate) stats: ScheduleStats,
    frames: usize,
    since: usize,
    samples: [f64; WINDOW],
    count: usize,
    // The incumbent's estimate while the other mode is being tried.
    probe: Option<Estimate>,
    // Track drift separately from the two published decision estimates.
    baseline: f64,
    slow: Option<Estimate>,
}

impl Scheduler {
    pub(crate) fn new(frames: usize) -> Self {
        Self {
            stats: ScheduleStats {
                selected_slots: 1,
                ..Default::default()
            },
            frames,
            since: 0,
            samples: [0.; WINDOW],
            count: 0,
            probe: None,
            baseline: 0.,
            slow: None,
        }
    }

    fn select(&mut self, next: usize, slots: usize) {
        if self.stats.selected_slots != slots {
            self.stats.switches += 1;
            self.stats.selected_slots = slots;
        }
        self.since = next;
        self.count = 0;
        self.slow = None;
    }

    // 'next' is the next frame to submit. Messages from an older interval
    // may still arrive after a decision because the encoder is asynchronous.
    pub(crate) fn observe(&mut self, frame: usize, ms: f64, next: usize) {
        let remaining = self.frames.saturating_sub(next);
        let slots = self.stats.selected_slots;
        if remaining < MIN_TAIL && self.probe.take().is_some() {
            // Missing timings must not strand the film in the trial mode.
            self.select(next, 3 - slots);
            return;
        }
        if frame < self.since + WARMUP {
            return;
        }
        if !ms.is_finite() || ms <= 0. {
            self.count = 0;
            self.slow = None;
            return;
        }
        self.samples[self.count] = ms;
        self.count += 1;
        let single = if slots == 2 { self.probe } else { None };
        let Some(current) = Estimate::from_intervals(&self.samples[..self.count], self.frames <= HOLD, single) else {
            return;
        };
        self.count = 0;
        if let Some(incumbent) = self.probe.take() {
            let (single, dual) = if slots == 2 {
                (incumbent, current)
            } else {
                (current, incumbent)
            };
            self.stats.single_ms = Some(single.ms);
            self.stats.dual_ms = Some(dual.ms);
            self.stats.comparisons += 1;
            // Prefer one slot unless the saving also clears the observed
            // timing noise. A large isolated outlier cannot inflate the MAD.
            let use_dual = dual.ms + dual.jitter.max(single.jitter) < (1. - MIN_GAIN) * single.ms;
            self.baseline = if use_dual { dual.ms } else { single.ms };
            self.select(next, if use_dual { 2 } else { 1 });
        } else if self.stats.comparisons == 0 {
            self.stats.single_ms = Some(current.ms);
            if remaining >= PROBE_FRAMES + MIN_TAIL {
                self.probe = Some(current);
                self.select(next, 2);
            }
        } else if self.stats.comparisons <= MAX_RECHECKS && remaining >= PROBE_FRAMES + 2 * WINDOW {
            // Rechecks need two sustained slow windows and a longer payoff
            // horizon. Compare with the current workload, not the old winner.
            if current.ms - current.jitter > self.baseline * 1.22 {
                if let Some(prev) = self.slow.replace(current) {
                    if next - self.since >= HOLD {
                        self.probe = Some(Estimate {
                            ms: (prev.ms + current.ms) * 0.5,
                            jitter: prev.jitter.max(current.jitter),
                        });
                        self.select(next, 3 - slots);
                    }
                }
            } else {
                self.slow = None;
                self.baseline = self.baseline * 0.8 + current.ms * 0.2;
            }
        }
    }

    pub(crate) fn submit(&mut self) -> bool {
        let dual = self.stats.selected_slots == 2;
        if dual {
            self.stats.dual_frames += 1;
        } else {
            self.stats.single_frames += 1;
        }
        dual
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(single: f64, dual: f64) -> ScheduleStats {
        let mut s = Scheduler::new(64);
        for i in 0..64 {
            let two = s.submit();
            let t = if two { dual } else { single };
            s.observe(i, if i % 18 == 3 { t * 10. } else { t }, i + 1);
        }
        s.stats
    }

    #[test]
    fn single_on_ties_and_outliers() {
        for dual in [97., 100., 120.] {
            let s = run(100., dual);
            assert_eq!(s.selected_slots, 1);
            assert_eq!(s.single_frames + s.dual_frames, 64);
            assert_eq!(s.switches, 2);
        }
        assert_eq!(run(100., 78.).selected_slots, 2);
    }

    #[test]
    fn late_completions_are_not_charged_to_the_next_slot_count() {
        let mut s = Scheduler::new(64);
        for i in 0..8 {
            s.observe(i, 100., i + 3);
        }
        assert_eq!(s.stats.selected_slots, 2);
        for i in 8..12 {
            s.observe(i, 700., i + 3);
        }
        for i in 12..18 {
            s.observe(i, 81., i + 3);
        }
        assert_eq!(s.stats.dual_ms, Some(81.));
        assert_eq!(s.stats.selected_slots, 2);
    }

    #[test]
    fn persistent_load_changes_can_reverse_a_decision_but_probes_are_bounded() {
        let mut s = Scheduler::new(400);
        for i in 0..400 {
            let dual = s.submit();
            let t = if !dual {
                100.
            } else if i < 50 {
                65.
            } else {
                160.
            };
            s.observe(i, t, i + 1);
        }
        assert_eq!(s.stats.comparisons, 2);
        assert_eq!(s.stats.selected_slots, 1);
        assert_eq!(s.stats.switches, 2);
    }

    #[test]
    fn invalid_timing_and_insufficient_tail_never_force_a_probe() {
        let mut s = Scheduler::new(18);
        for i in 0..18 {
            s.observe(i, [f64::NAN, 0., -2., 100., 100., 100.][i % 6], i + 1);
            assert!(!s.submit());
        }
    }

    #[test]
    fn short_clips_decide_early_with_a_full_pipe_and_alternating_cadence() {
        for n in [MIN_FRAMES, 25, 32] {
            for (slow, winner) in [(150., 2), (210., 1)] {
                let mut s = Scheduler::new(n);
                let mut timings = Vec::new();
                for i in 0..n {
                    // One in the writer, one pending, then the next submission.
                    if let Some(j) = i.checked_sub(PIPE_CAPACITY + 2) {
                        s.observe(j, timings[j], i);
                    }
                    let elapsed = match (s.submit(), i % 2) {
                        (false, _) => 100.,
                        (true, 0) => 10.,
                        (true, _) => slow,
                    };
                    timings.push(elapsed);
                    if i == 16 {
                        assert_eq!(s.stats.comparisons, 1);
                    }
                }
                assert_eq!(s.stats.selected_slots, winner);
                assert_eq!(s.stats.single_frames + s.stats.dual_frames, n);
                assert_eq!(s.stats.dual_ms, Some((10. + slow) * 0.5));
            }
        }
    }

    #[test]
    fn a_single_delayed_pair_cannot_erase_a_real_speedup() {
        let samples = [100., 100., 940., 200., 100., 100.];
        assert!(Estimate::from_intervals(&samples[..4], true, None).is_none());
        let timing = Estimate::from_intervals(&samples, true, None).unwrap();
        assert_eq!(timing.ms, 100.);
        assert_eq!(timing.jitter, 0.);
    }

    #[test]
    fn uncertain_savings_favor_one_slot_and_the_report_keeps_the_compared_values() {
        let mut s = Scheduler::new(96);
        for i in 0..96 {
            let t = if s.submit() {
                [80., 90., 100.][i / 2 % 3]
            } else if i < 8 {
                100.
            } else {
                115.
            };
            s.observe(i, t, i + 1);
        }
        assert_eq!(s.stats.single_ms, Some(100.));
        assert_eq!(s.stats.dual_ms, Some(90.));
        assert_eq!(s.stats.selected_slots, 1);
        assert_eq!(s.stats.comparisons, 1);
    }

    #[test]
    fn delayed_feedback_and_invalid_intervals_cannot_leave_a_trailing_probe() {
        let mut s = Scheduler::new(MIN_FRAMES);
        for i in 0..8 {
            s.observe(i, 100., 11);
        }
        // Thirteen frames remain. The trial plus the minimum useful tail
        // must fit even with six measurements and two frames outstanding.
        assert_eq!(s.stats.switches, 0);
        let mut s = Scheduler::new(25);
        for i in 0..25 {
            let t = if s.submit() { f64::NAN } else { 100. };
            s.observe(i, t, i + 1);
        }
        assert_eq!(s.stats.switches, 2);
        assert_eq!(s.stats.comparisons, 0);
        assert_eq!(s.stats.selected_slots, 1);
        assert_eq!(s.stats.dual_ms, None);
    }

    #[test]
    fn load_changes_near_the_end_do_not_start_a_recheck() {
        let mut s = Scheduler::new(96);
        for i in 0..96 {
            let dual = s.submit();
            let t = if i >= 66 {
                150.
            } else if dual {
                70.
            } else {
                100.
            };
            s.observe(i, t, i + 1);
        }
        assert_eq!(s.stats.switches, 1);
        assert_eq!(s.stats.comparisons, 1);
        assert_eq!(s.stats.selected_slots, 2);
    }

    #[test]
    fn repeated_sustained_slowdowns_trigger_at_most_two_rechecks() {
        let mut s = Scheduler::new(400);
        for i in 0..400 {
            s.submit();
            s.observe(i, 100. * 2f64.powi((i / 60) as i32), i + 1);
        }
        assert_eq!(s.stats.comparisons, 1 + MAX_RECHECKS);
        assert_eq!(s.stats.switches, 2 * (1 + MAX_RECHECKS));
    }

    #[test]
    fn short_dual_trial_stops_at_the_strict_cutoff_but_waits_if_it_can_win() {
        for fast in [94., 93.] {
            let mut s = Scheduler::new(32);
            // Single pair means 98 and 102 give 100 ms with 2 ms jitter.
            // The best possible dual result is fast + 2, against a strict 96.
            for (i, t) in [100., 100., 98., 98., 102., 102., 100., 100., 180., 180., fast, fast]
                .into_iter()
                .enumerate()
            {
                s.submit();
                s.observe(i, t, i + 1);
            }
            assert_eq!(s.stats.single_ms, Some(100.));
            if fast == 94. {
                assert_eq!(s.stats.comparisons, 1);
                assert_eq!(s.stats.dual_ms, Some(137.));
                assert_eq!(s.stats.selected_slots, 1);
            } else {
                assert_eq!(s.stats.comparisons, 0);
                for i in 12..14 {
                    assert!(s.submit());
                    s.observe(i, fast, i + 1);
                }
                assert_eq!(s.stats.comparisons, 1);
                assert_eq!(s.stats.dual_ms, Some(fast));
                assert_eq!(s.stats.selected_slots, 2);
            }
        }
    }

    #[test]
    fn long_dual_trials_keep_the_full_measurement_window() {
        let mut s = Scheduler::new(33);
        for i in 0..14 {
            s.submit();
            s.observe(i, if i >= 12 { 180. } else { 100. }, i + 1);
        }
        assert_eq!(s.stats.comparisons, 0);
        for i in 14..16 {
            assert!(s.submit());
            s.observe(i, 100., i + 1);
        }
        assert_eq!(s.stats.comparisons, 1);
        assert_eq!(s.stats.dual_ms, Some(100.));
        assert_eq!(s.stats.selected_slots, 1);
    }
}
