//! GPU work in **expanded paths**, independent of sample selection. Metal
//! cannot revoke a committed buffer. Bound its grid before submission, then
//! use the untrimmed GPU interval (never CPU wait time) to size the next one.
//! The 100 ms interaction threshold is an audit limit, not a watchdog value.

#[cfg(any(feature = "huge-scenes", test))]
pub(crate) const SERIAL_PATHS: usize = 1 << 16;
pub(crate) const LIMIT_MS: f64 = 100.0;

// Project stop threshold after a completed interval, not a Metal watchdog.
// Rationale and measured counterexamples: docs/metal-command-pressure.md.
pub(crate) const HARD_MS: f64 = 250.0;

/// Keep one instance per submission stream. Check command status first.
/// Work sizing remains local to each path so this never increases a cap.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Pressure {
    consecutive: u8,
}

impl Pressure {
    pub(crate) fn observe(&mut self, [start, end]: [f64; 2], soft_ms: f64) -> Result<bool, String> {
        if !start.is_finite() || start <= 0. || !end.is_finite() || end <= start {
            return Err(format!("invalid Metal command timestamps [{start}, {end}]"));
        }
        self.observe_ms((end - start) * 1e3, soft_ms)
    }

    pub(crate) fn observe_ms(&mut self, ms: f64, soft_ms: f64) -> Result<bool, String> {
        let Some(pause) = self.step(ms, soft_ms)? else {
            return Ok(false);
        };
        eprintln!(
            "Metal command slow: {ms:.6} ms, target {soft_ms} ms, streak {}, yield {pause} ms",
            self.consecutive
        );
        if pause != 0 {
            std::thread::sleep(std::time::Duration::from_millis(pause));
        }
        Ok(true)
    }

    // None: ordinary completion. Some(0): reduce work without sleeping.
    fn step(&mut self, ms: f64, soft_ms: f64) -> Result<Option<u64>, String> {
        if !ms.is_finite() || ms <= 0. {
            return Err(format!("invalid Metal command duration {ms} ms"));
        }
        if ms >= HARD_MS {
            return Err(format!("Metal command took {ms:.6} ms (safety stop at {HARD_MS} ms). Close other GPU-intensive apps and try again."));
        }
        if ms < soft_ms.min(LIMIT_MS) {
            self.consecutive = 0;
            return Ok(None);
        }
        self.consecutive = self.consecutive.saturating_add(1);
        match self.consecutive {
            1 | 2 => Ok(Some(0)),
            n @ 3..=7 => Ok(Some((16 << (n - 3)).min(250))),
            n => Err(format!("GPU is busy ({n} consecutive slow Metal commands, last {ms:.6} ms). Close other GPU-intensive apps and try again.")),
        }
    }
}

pub(crate) struct Budget {
    cap: usize,
    goal: f64,
    next: usize,
    // Recovery and emitter queues already have tighter limits. Respect
    // their four-full-bands growth gate and latch a stall until frame end.
    guarded: bool,
    grow: bool,
    fast: u8,
}

impl Budget {
    fn new(start: usize, cap: usize, goal: f64) -> Self {
        Self {
            next: start.min(cap),
            cap,
            goal,
            guarded: false,
            grow: true,
            fast: 0,
        }
    }

    pub(crate) fn guarded(cap: usize, grow: bool) -> Self {
        Self {
            guarded: true,
            grow,
            ..Self::new(cap, cap, 4.)
        }
    }

    pub(crate) fn wave(transmission: bool) -> Self {
        // Legacy stills often run 4 samples over a full HD queue. Keep the
        // film reduction group intact even when a single pass needs strips.
        if transmission {
            Self::new(1 << 18, 1 << 20, 18.)
        } else {
            Self::new(1 << 20, 1 << 22, 32.)
        }
    }

    pub(crate) fn fused() -> Self {
        Self::new(1 << 16, 1 << 19, 20.)
    }

    pub(crate) fn paths(&self, stride: usize) -> usize {
        self.next.max(stride)
    }

    pub(crate) fn restrict(&mut self, cap: usize) {
        self.next = self.next.min(cap);
    }

    pub(crate) fn after(&mut self, current: usize, row: usize, paths: usize, ms: f64) -> usize {
        self.restrict(current);
        self.observe(paths, ms);
        self.paths(row)
    }

    pub(crate) fn observe(&mut self, paths: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0. || paths == 0 {
            self.next = self.next.min(1 << 15);
            self.fast = 0;
            self.grow = false;
            return;
        }
        let fit = (paths as f64 * self.goal / ms) as usize;
        if self.guarded {
            if ms > 6. {
                self.fast = 0;
                self.grow &= ms < 10.;
                self.restrict((self.next / 2).max(32_768));
            } else if self.grow && self.next < self.cap && paths * 4 >= self.next * 3 && ms <= 2.5 {
                self.fast += 1;
                if self.fast == 4 {
                    self.fast = 0;
                    self.next = (self.next + self.next / 4).min(self.cap);
                }
            } else {
                self.fast = 0;
            }
        } else if ms > self.goal * 1.12 {
            self.next = fit.max(1).min(self.next);
        } else if self.grow && ms < self.goal * 0.82 && paths >= self.next * 3 / 4 {
            // A partial tail and an almost empty active list never provide
            // evidence to double the size of a full command.
            self.next = fit.clamp(self.next, self.next.saturating_mul(2).min(self.cap));
        }
    }
}

/// One predictor per phase. The previous sample group's row map sees a
/// boundary *before* the current group's traversal arrives there. Keep
/// storage capacity and launch size independent, even for sparse work.
#[cfg(any(feature = "huge-scenes", test))]
pub(crate) struct Bands {
    rate: Budget,
    stride: usize,
    history: Vec<f32>,
}

#[cfg(any(feature = "huge-scenes", test))]
impl Bands {
    pub(crate) fn new(height: u32, stride: u32, wave: bool, costly: bool, visibility: bool) -> Self {
        let rate = if visibility {
            Budget::new(1 << 16, 1 << 20, 20.)
        } else if !wave {
            Budget::new(1 << 14, SERIAL_PATHS, 12.)
        } else if costly {
            // Start small and grow only on measured GPU intervals. A fixed
            // 32 Ki path ceiling left 5-14 ms commands on a 40-core GPU, so
            // most of a wide frame was launch overhead and an idle device.
            Budget::new(1 << 14, 1 << 18, 24.)
        } else {
            // A band crossing into geometry can cost several times as much
            // as the preceding sky band before feedback becomes available.
            Budget::new(1 << 15, 3 << 17, 16.)
        };
        Self {
            rate,
            stride: stride as usize,
            history: vec![0.; height as usize],
        }
    }

    pub(crate) fn camera(height: u32, stride: u32, wave: bool, costly: bool, scattering: bool) -> Self {
        let mut bands = Self::new(height, stride, wave, costly, false);
        if wave && !costly && scattering {
            // Medium segments add work at each crossing. Keep a smaller
            // ceiling even when the first rows only see the background.
            bands.rate.cap = 1 << 18;
        }
        bands
    }

    // An optical work row represents one lane, not a whole sample group.
    // Budget by expanded paths, including when the film is almost empty.
    pub(crate) fn optical_capacity(width: u32, lanes: u32) -> u32 {
        ((1 << 13) / width).clamp(1, lanes)
    }

    pub(crate) fn optical(lanes: u32, width: u32) -> Self {
        Self {
            rate: Budget::new(1 << 11, 1 << 13, 9.),
            stride: width as usize,
            history: vec![0.; lanes as usize],
        }
    }

    pub(crate) fn start_group(&mut self, height: u32, packed: bool) {
        // A packed rectangle is dense again. Its job rows no longer
        // correspond to the same locations in the camera's cost map.
        if packed {
            self.rate.restrict(1 << 16);
            self.history.clear();
        }
        self.history.resize(height as usize, 0.);
    }

    pub(crate) fn target(&self) -> f64 {
        self.rate.goal
    }

    pub(crate) fn next(&self, first: u32, remaining: u32) -> u32 {
        let max_rows = remaining.min((self.rate.paths(self.stride) / self.stride) as u32);
        let mut predicted = 0.;
        for i in 0..max_rows {
            predicted += f64::from(self.history[(first + i) as usize]);
            if predicted > self.target() * 1.1 {
                return i.max(1);
            }
        }
        max_rows
    }

    pub(crate) fn record(&mut self, first: u32, rows: u32, ms: f64) {
        let cost = if ms.is_finite() && ms > 0. { ms } else { LIMIT_MS };
        self.history[first as usize..(first + rows) as usize].fill((cost / rows as f64) as f32);
        let paths = rows as usize * self.stride;
        // A wide full row can occupy barely over half of a path budget.
        // Use the launchable (whole row) budget to judge a full band.
        if paths <= self.rate.next && self.rate.next - paths < self.stride {
            self.rate.restrict(paths);
        }
        self.rate.observe(paths, ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_completion_keeps_the_remaining_work_but_uses_smaller_groups() {
        for (goal, elapsed) in [(LIMIT_MS, 193.86), (20., 27.), (12., 15.)] {
            let mut pressure = Pressure::default();
            let mut work = Budget::guarded(65536, true);
            let mut done = 0;
            let mut sizes = vec![];
            while done < 131072 {
                let n = work.paths(1).min(131072 - done);
                let ms = if done == 0 { elapsed } else { 2. };
                let slow = pressure.observe([1., 1. + ms / 1000.], goal).unwrap();
                assert_eq!(slow, done == 0);
                work.observe(n, ms);
                done += n;
                sizes.push(n);
            }
            assert_eq!(sizes, [65536, 32768, 32768]);
        }
    }

    #[test]
    fn bad_receipts_stop_before_any_more_submissions() {
        for bad in [
            Err("device removed".to_owned()),
            Err("command failed".to_owned()),
            Ok([0., 1.]),
            Ok([1., 1.]),
            Ok([1., 0.9]),
            Ok([1., f64::NAN]),
            Ok([f64::INFINITY, f64::INFINITY]),
            Ok([1., 1.25]),
            Ok([1., 1.5]),
        ] {
            let mut pressure = Pressure::default();
            let mut issued = 0;
            let result: Result<(), String> =
                [Ok([1., 1.11]), bad, Ok([2., 2.001])]
                    .into_iter()
                    .try_for_each(|receipt| {
                        issued += 1;
                        pressure.observe(receipt?, LIMIT_MS).map(|_| ())
                    });
            assert!(result.is_err());
            assert_eq!(issued, 2);
        }
    }

    #[test]
    fn pressure_yields_then_recovers_or_stops_without_sleeping_in_tests() {
        let mut p = Pressure::default();
        assert_eq!(p.step(99., 100.).unwrap(), None);
        assert_eq!(p.step(100., 100.).unwrap(), Some(0));
        assert_eq!(p.step(125., 100.).unwrap(), Some(0));
        assert_eq!(p.step(125., 100.).unwrap(), Some(16));
        assert_eq!(p.step(125., 100.).unwrap(), Some(32));
        assert_eq!(p.step(4., 100.).unwrap(), None);
        for ms in [0, 0, 16, 32, 64, 128, 250] {
            assert_eq!(p.step(120., 100.).unwrap(), Some(ms));
        }
        assert!(p.step(120., 100.).unwrap_err().contains("GPU is busy"));
        for ms in [f64::NAN, f64::INFINITY, -1., 0., 250., 500.] {
            assert!(Pressure::default().step(ms, 12.).is_err());
        }
    }

    #[test]
    fn only_costly_waves_grow_to_the_new_measured_budget() {
        let mut costly = Bands::camera(1024, 1024, true, true, false);
        assert_eq!(costly.target(), 24.);
        for expected in [16, 32, 64, 128, 256, 256] {
            assert_eq!(costly.next(0, 1024), expected);
            costly.record(0, expected, 2.);
        }
        costly.record(0, 256, 48.);
        assert!(costly.next(0, 1024) <= 128);

        let ordinary = Bands::camera(1024, 1024, true, false, false);
        assert_eq!(ordinary.target(), 16.);
        assert_eq!(ordinary.next(0, 1024), 32);
        assert_eq!(ordinary.rate.cap, 384 << 10);
        assert_eq!(Bands::camera(1024, 1024, false, true, false).target(), 12.);
    }

    #[test]
    fn optical_work_splits_lane_rows_without_losing_samples() {
        for (w, h, group) in [(1, 1, 2), (481, 79, 4), (1920, 1080, 4), (8192, 3, 1)] {
            let total = h * group;
            let capacity = Bands::optical_capacity(w, total);
            let mut bands = Bands::optical(total, w);
            let mut i = 0;
            while i < total {
                let n = bands.next(i, total - i);
                assert!(n >= 1 && n <= capacity && n * w <= 8192.max(w));
                if i == 0 {
                    assert!(n * w <= 2048.max(w));
                }
                bands.record(i, n, if i % 2 == 0 { 27. } else { 1. });
                i += n;
            }
            assert_eq!(i, total);
        }
    }

    #[test]
    fn feedback_does_not_grow_on_partial_or_invalid_samples() {
        let mut b = Budget::wave(false);
        let start = b.paths(100);
        b.observe(10, 0.02);
        assert_eq!(b.paths(100), start);
        b.observe(start, 3.);
        assert_eq!(b.paths(100), 2 * start);
        b.observe(2 * start, 90.);
        assert!(b.paths(100) < start);
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            b.observe(start, bad);
            assert_eq!(b.paths(100), 1 << 15);
        }
    }

    #[test]
    fn costly_rows_are_seen_in_advance_and_reset_on_a_new_frame() {
        let mut s = Bands::new(100, 1024, true, false, false);
        s.record(32, 8, 80.);
        for _ in 0..6 {
            s.record(0, 32, 2.);
        }
        assert!(s.next(26, 74) <= 10);
        assert!(Bands::new(100, 1024, true, false, false).next(26, 74) > 10);
    }

    #[test]
    fn whole_wide_rows_can_grow_but_short_tails_cannot() {
        let mut s = Bands::new(65, 9000, false, false, false);
        assert_eq!(s.next(0, 65), 1);
        s.record(0, 1, 1.);
        assert_eq!(s.next(1, 64), 2);
        s.record(64, 1, 0.1);
        assert_eq!(s.next(1, 64), 2);
        let mut f = Bands::camera(130, 8192, true, false, true);
        for _ in 0..6 {
            let rows = f.next(0, 130);
            f.record(0, rows, 0.5);
        }
        assert_eq!(f.next(0, 130), 32);
    }

    #[test]
    fn dense_packed_jobs_forget_sparse_camera_positions() {
        let mut b = Bands::new(1080, 4096, true, false, false);
        for _ in 0..5 {
            let rows = b.next(0, 1080);
            b.record(0, rows, 1.);
        }
        assert!(b.next(0, 1080) > 16);
        b.start_group(1088, true);
        assert_eq!(b.next(0, 1088), 16);
        assert_eq!(b.next(1081, 7), 7);
        b.record(0, 16, 80.);
        let limit = b.next(0, 1088);
        b.start_group(128, true);
        assert!(b.next(0, 128) <= limit);
    }

    #[test]
    fn strip_bounds_cover_ragged_frames_and_every_sample_group() {
        for (wave, costly, visibility) in [
            (true, false, false),
            (true, true, false),
            (false, false, false),
            (false, false, true),
        ] {
            for stride in [1, 141, 7680, 1 << 20] {
                let mut s = Bands::new(1081, stride, wave, costly, visibility);
                for _ in 0..3 {
                    let mut y = 0;
                    while y < 1081 {
                        let n = s.next(y, 1081 - y);
                        assert!(n >= 1 && n * stride <= (s.rate.cap as u32).max(stride));
                        s.record(y, n, n as f64 * if y < 330 { 0.05 } else { 2. });
                        y += n;
                    }
                    assert_eq!(y, 1081);
                }
            }
        }
    }
}
