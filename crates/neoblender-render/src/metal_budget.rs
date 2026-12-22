//! GPU work in **expanded paths**, independent of sample selection. Metal
//! cannot revoke a committed buffer. Bound its grid before submission, then
//! use the untrimmed GPU interval (never CPU wait time) to size the next one.
//! The 100 ms interaction threshold is an audit limit, not a watchdog value.

#[cfg(any(feature = "huge-scenes", test))]
pub(crate) const SERIAL_PATHS: usize = 1 << 16;
pub(crate) const LIMIT_MS: f64 = 100.0;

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
    // Paths one command may cover on rows without a measured cost yet
    // (the first sample group of a frame, or after packing).
    blind: usize,
}

#[cfg(any(feature = "huge-scenes", test))]
impl Bands {
    pub(crate) fn new(height: u32, stride: u32, wave: bool, costly: bool, visibility: bool) -> Self {
        // Wide wave bands may grow past 768 Ki paths only over rows whose
        // cost the previous group measured. Unseen rows keep the old ceiling,
        // so a band grown on cheap rows cannot run into heavy ones at 2 Mi.
        let blind = if wave && !costly && !visibility { 3 << 18 } else { usize::MAX };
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
            // A 768 Ki path ceiling held most wide scenes at 16-28 ms per
            // command against a 40 ms goal. Let measured intervals grow a
            // band up to the continuation queue (2 Mi paths, `wave_rows`),
            // from the same small start on every frame.
            Budget::new(1 << 16, 1 << 21, 40.)
        };
        Self {
            rate,
            stride: stride as usize,
            history: vec![0.; height as usize],
            blind,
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
            blind: usize::MAX,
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
        let mut unseen = 0usize;
        for i in 0..max_rows {
            let cost = self.history[(first + i) as usize];
            if cost == 0. {
                unseen += self.stride;
                if unseen > self.blind {
                    return i.max(1);
                }
            }
            predicted += f64::from(cost);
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
    fn wide_bands_pass_the_old_ceiling_only_over_measured_rows() {
        let mut s = Bands::new(2048, 4096, true, false, false);
        let mut y = 0;
        while y < 2048 {
            let n = s.next(y, 2048 - y);
            assert!(n as usize * 4096 <= 3 << 18);
            s.record(y, n, n as f64 * 0.01);
            y += n;
        }
        assert!(s.next(0, 2048) as usize * 4096 > 3 << 18);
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
