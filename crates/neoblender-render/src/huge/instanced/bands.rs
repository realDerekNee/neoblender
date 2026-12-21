//! Schedule wavefront work independently of sample selection and storage.
//! Absolute pixel addresses and sample lanes are unchanged by partitioning.

pub(super) const TARGET_MS: f64 = 36.;
pub(super) const HIGH_MS: f64 = 1.25 * TARGET_MS;

// The private stack can visit several paths at one vertex. Use smaller
// first and maximum bands even when the preceding rows missed all geometry.
pub(super) const OPTICAL_MS: f64 = 9.;
pub(super) fn optical_capacity(width: u32, lanes: u32) -> u32 {
    ((1 << 13) / width).clamp(1, lanes)
}

pub(super) struct Scheduler {
    target: f64,
    capacity: u32,
    pilot_rows: u32,
    rows: u32,
}

impl Scheduler {
    pub(super) fn for_frame(capacity: u32, paths_per_row: u32) -> Self {
        // Start small before the device has supplied any timing evidence.
        // The first submission is real work, including on a cold frame.
        let rows = ((1 << 16) / paths_per_row).clamp(1, capacity);
        Self {
            capacity,
            target: TARGET_MS,
            pilot_rows: rows,
            rows,
        }
    }

    pub(super) fn optical(capacity: u32, width: u32) -> Self {
        let rows = ((1 << 11) / width).clamp(1, capacity);
        Self {
            target: OPTICAL_MS,
            capacity,
            pilot_rows: rows,
            rows,
        }
    }

    /// Compaction replaces mostly empty sensor rows with full job rows.
    /// Discard the sparse throughput estimate, but keep a lower limit
    /// already learned on a slow device. The first jobs are real samples.
    pub(super) fn start_packed(&mut self) {
        self.rows = self.rows.min(self.pilot_rows);
    }

    pub(super) fn next_rows(&self, remaining: u32) -> u32 {
        self.rows.min(remaining)
    }

    pub(super) fn observe(&mut self, rows: u32, gpu_ms: f64) {
        if !gpu_ms.is_finite() || gpu_ms <= 0. {
            return;
        }
        // Shrink immediately on a slow band. Only grow on a full band,
        // at most twofold. The short tail also pays the full-frame resolve,
        // so never extrapolate a throughput increase from it.
        if gpu_ms > 1.25 * self.target || (gpu_ms < 0.75 * self.target && rows == self.rows) {
            let estimate = (rows as f64 * self.target / gpu_ms) as u32;
            self.rows = estimate.clamp(1, self.capacity.min(self.rows * 2));
        }
    }
}

/// Active pixels per scanline in each eight-row tile strip. The pilot
/// has already completed and the GPU keeps this map read-only. Keep
/// the right edge exact, including an incomplete final tile.
pub(super) fn active_widths(width: u32, budgets: &[u32], sample: u32) -> Vec<u32> {
    budgets
        .chunks_exact(width.div_ceil(8) as usize)
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, n)| **n > sample)
                .map(|(x, _)| (width - 8 * x as u32).min(8))
                .sum()
        })
        .collect()
}

/// The next ordinary sample group visits a subset of the same pixels.
/// Use the previous cost of *these* rows to anticipate an expensive
/// region even if the preceding band was cheap. Resolve and queue
/// overhead are included. Always make progress on a single costly row.
pub(super) fn limit_by_cost(costs: &[f64], first: u32, wanted: u32) -> u32 {
    let mut elapsed = 0.;
    for (i, cost) in costs[first as usize..][..wanted as usize].iter().enumerate() {
        elapsed += cost;
        if elapsed > HIGH_MS {
            return (i as u32).max(1);
        }
    }
    wanted
}

/// A camera path may enqueue at most one continuation at each stage.
/// Bound storage by the actual number of active lanes, independently
/// of the scheduler's time limit. Include blank rows in the film span.
pub(super) fn fit(widths: &[u32], first: u32, wanted: u32, capacity: u32) -> (u32, u32) {
    let mut pixels = 0;
    for y in first..first + wanted {
        let width = widths[(y / 8) as usize];
        if width > capacity - pixels {
            return (y - first, pixels);
        }
        pixels += width;
    }
    (wanted, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(rate: f64) -> Vec<u32> {
        let (width, height, lanes) = (2400, 1080, 2);
        let max_rows = super::super::wave_rows(width, height, lanes, true);
        let mut scheduler = Scheduler::for_frame(max_rows, width * lanes);
        let mut sizes = Vec::new();
        for _ in 0..3 {
            let mut y = 0;
            while y < height {
                let n = scheduler.next_rows(height - y);
                assert!((1..=max_rows).contains(&n));
                sizes.push(n);
                y += n;
                scheduler.observe(n, n as f64 * rate);
            }
            assert_eq!(y, height);
        }
        sizes
    }

    #[test]
    fn optical_work_can_split_lanes_without_losing_a_camera_sample() {
        for (w, h, group) in [(1, 1, 2), (481, 79, 4), (1920, 1080, 4), (8192, 3, 1)] {
            let capacity = optical_capacity(w, h * group);
            let mut scheduler = Scheduler::optical(capacity, w);
            let mut i = 0;
            while i < h * group {
                let n = scheduler.next_rows(h * group - i);
                assert!(n >= 1 && n <= capacity && n * w <= 8192.max(w));
                scheduler.observe(n, if i % 2 == 0 { 27. } else { 1. });
                i += n;
            }
            assert_eq!(i, h * group);
        }
        let mut s = Scheduler::optical(4, 1024);
        s.observe(2, 27.);
        assert_eq!(s.next_rows(5), 1);
        s.observe(1, 1.);
        assert_eq!(s.next_rows(5), 2);
    }

    #[test]
    fn use_costs_at_the_requested_rows_and_always_progress() {
        let mut costs = [0.25; 48];
        costs[16..24].fill(8.);
        costs[24] = HIGH_MS * 2.;
        assert_eq!(limit_by_cost(&costs, 0, 48), 21);
        assert_eq!(limit_by_cost(&costs, 16, 8), 5);
        assert_eq!(limit_by_cost(&costs, 20, 2), 2);
        assert_eq!(limit_by_cost(&costs, 24, 4), 1);
        assert_eq!(limit_by_cost(&costs, 25, 23), 23);
    }

    #[test]
    fn sparse_spans_cover_partial_tiles_and_respect_both_limits() {
        let budgets = [4, 4, 6, 8, 4, 4, 6, 8, 8];
        let widths = active_widths(19, &budgets, 4);
        assert_eq!(widths, [3, 8, 19]);
        assert_eq!(fit(&widths, 0, 18, 38), (9, 32));
        assert_eq!(fit(&widths, 7, 2, 38), (2, 11));
        assert_eq!(fit(&widths, 16, 2, 38), (2, 38));
        assert_eq!(active_widths(19, &budgets, 6), [0, 8, 11]);
        assert_eq!(fit(&[0, 0, 19], 1, 17, 19), (16, 19));
    }

    #[test]
    fn each_adaptive_path_fits_a_single_queue_slot_even_on_a_slow_device() {
        let (w, h, lanes) = (253, 89, 2);
        let budgets: Vec<u32> = (0..super::super::adaptive::tile_count(w, h))
            .map(|i| 4 + 2 * (i * 13 % 23) as u32)
            .collect();
        let mut total = 0;
        let mut counts = vec![];
        for cost in [1., 3.] {
            let mut s = Scheduler::for_frame(h, w * lanes);
            let mut submitted = 0;
            let mut bands = 0;
            for start in (0..48).step_by(lanes as usize) {
                let widths = active_widths(w, &budgets, start);
                let mut y = 0;
                while y < h {
                    let (rows, pixels) = fit(&widths, y, s.next_rows(h - y), 19 * w);
                    assert!(rows >= 1 && pixels <= 19 * w);
                    let expected = (y..y + rows)
                        .map(|j| {
                            (0..w)
                                .filter(|x| budgets[((j / 8) * w.div_ceil(8) + x / 8) as usize] > start)
                                .count() as u32
                        })
                        .sum::<u32>();
                    assert_eq!(expected, pixels);
                    submitted += pixels * lanes;
                    s.observe(rows, cost * (f64::from(pixels) / 120. + 1.));
                    bands += 1;
                    y += rows;
                }
            }
            if total != 0 {
                assert_eq!(total, submitted);
            }
            total = submitted;
            counts.push(bands);
        }
        assert!(counts[1] > counts[0]);
    }

    #[test]
    fn feedback_splits_a_slower_device_without_dropping_paths() {
        let fast = trace(0.5);
        let slow = trace(1.5);
        assert_eq!(fast[0], slow[0]);
        assert!(slow[0] * 2400 * 2 <= 1 << 16);
        assert!(slow.len() > fast.len() * 2);
        assert_eq!(fast.iter().sum::<u32>(), 3 * 1080);
        assert_eq!(slow.iter().sum::<u32>(), 3 * 1080);
        assert!(slow.iter().all(|&n| n as f64 * 1.5 <= TARGET_MS * 1.25));
    }

    #[test]
    fn packed_work_restarts_at_most_at_pilot_size_then_uses_feedback() {
        let mut s = Scheduler::for_frame(256, 4096);
        let pilot = s.next_rows(256);
        s.observe(pilot, 3.);
        assert_eq!(s.next_rows(256), 2 * pilot);
        s.start_packed();
        assert_eq!(s.next_rows(256), pilot);
        s.observe(pilot, 72.);
        assert_eq!(s.next_rows(256), pilot / 2);
        s.start_packed();
        assert_eq!(s.next_rows(256), pilot / 2);
        s.observe(pilot / 2, 10.);
        assert_eq!(s.next_rows(256), pilot);
        assert_eq!(s.next_rows(3), 3);
    }

    #[test]
    fn a_dense_pilot_fits_even_after_a_sparse_tail() {
        let mut frame = Scheduler::for_frame(256, 4096);
        for _ in 0..6 {
            let rows = frame.next_rows(300);
            frame.observe(rows, 2.);
        }
        assert_eq!(frame.next_rows(300), 256);

        let next = Scheduler::for_frame(256, 4096);
        assert_eq!(next.next_rows(300), 16);
        assert_eq!(next.next_rows(7), 7);
    }

    #[test]
    fn respond_to_stalls_without_growing_from_tails_or_bad_clocks() {
        let mut s = Scheduler::for_frame(256, 1024);
        assert_eq!(s.next_rows(300), 64);
        s.observe(64, 72.);
        assert_eq!(s.next_rows(300), 32);
        s.observe(3, 1.);
        for ms in [0., -1., f64::NAN, f64::INFINITY, 42.] {
            s.observe(32, ms);
            assert_eq!(s.next_rows(300), 32);
        }
        s.observe(32, 0.1);
        assert_eq!(s.next_rows(300), 64);
        s.observe(64, 1.0e5);
        assert_eq!(s.next_rows(300), 1);
        assert_eq!(s.next_rows(0), 0);
        assert_eq!(Scheduler::for_frame(1, 1 << 20).next_rows(200), 1);
    }
}
