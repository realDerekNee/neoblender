//! Bounded online comparison for ordered Metal animation. Durations come from
//! the consumer (completed output frames), never from asynchronous submit calls.
//! Calibration frames are part of the film. No stalls, duplicate renders,
//! filesystem cache or cross-project state.
const WARMUP: usize = 2;
const WINDOW: usize = 6;
const HOLD: usize = 32;
const MAX_RECHECKS: u32 = 2;
pub(crate) const MIN_FRAMES: usize = 24;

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

#[derive(Debug)]
pub(crate) struct Scheduler {
    pub(crate) stats: ScheduleStats,
    frames: usize,
    since: usize,
    samples: [f64; WINDOW],
    count: usize,
    testing: bool,
    slow_windows: usize,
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
            testing: false,
            slow_windows: 0,
        }
    }

    fn select(&mut self, next: usize, slots: usize) {
        if self.stats.selected_slots != slots {
            self.stats.switches += 1;
            self.stats.selected_slots = slots;
        }
        self.since = next;
        self.slow_windows = 0;
    }

    // 'next' is the next frame to submit. Messages from an older interval
    // may still arrive after a decision because the encoder is asynchronous.
    pub(crate) fn observe(&mut self, frame: usize, ms: f64, next: usize) {
        if frame < self.since + WARMUP || !ms.is_finite() || ms <= 0. {
            return;
        }
        self.samples[self.count] = ms;
        self.count += 1;
        if self.count < WINDOW {
            return;
        }
        self.count = 0;
        self.samples.sort_by(f64::total_cmp);
        // Discard one short burst and one encoder hiccup. Average the
        // interior so that an alternating slot cadence is still represented.
        let elapsed = self.samples[1..WINDOW - 1].iter().sum::<f64>() / (WINDOW - 2) as f64;
        let slots = self.stats.selected_slots;
        let current = if slots == 1 {
            &mut self.stats.single_ms
        } else {
            &mut self.stats.dual_ms
        };
        let enough = self.frames.saturating_sub(next) >= WARMUP + WINDOW + 4;
        if self.testing {
            *current = Some(elapsed);
            self.stats.comparisons += 1;
            self.testing = false;
            // Keep the single slot on a tie. Parallelism must pay for the
            // second working set and less frequent AS refits per slot.
            let dual = self.stats.dual_ms.unwrap() < 0.96 * self.stats.single_ms.unwrap();
            self.select(next, if dual { 2 } else { 1 });
        } else if current.is_none() {
            *current = Some(elapsed);
            if enough {
                self.testing = true;
                self.select(next, 2);
            }
        } else if self.stats.comparisons <= MAX_RECHECKS && enough {
            let baseline = current.unwrap();
            // A single long frame (e.g. an AS rebuild) cannot trigger
            // recalibration. A persistent change can, in either direction.
            if elapsed > baseline * 1.22 {
                self.slow_windows += 1;
            } else {
                self.slow_windows = 0;
                *current = Some(baseline * 0.8 + elapsed * 0.2);
            }
            if self.slow_windows >= 2 && next - self.since >= HOLD {
                *current = Some(elapsed);
                self.testing = true;
                self.select(next, 3 - slots);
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
}
