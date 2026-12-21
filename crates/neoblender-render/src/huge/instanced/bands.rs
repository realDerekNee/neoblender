//! Schedule wavefront work independently of sample selection and storage.
//! Absolute pixel addresses and sample lanes are unchanged by partitioning.

pub(super) const TARGET_MS: f64 = 36.;

pub(super) struct Scheduler {
    capacity: u32,
    rows: u32,
}

impl Scheduler {
    pub(super) fn for_frame(capacity: u32, paths_per_row: u32) -> Self {
        // Start small before the device has supplied any timing evidence.
        // The first submission is real work, including on a cold frame.
        let rows = ((1 << 16) / paths_per_row).clamp(1, capacity);
        Self { capacity, rows }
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
        if gpu_ms > 1.25 * TARGET_MS || (gpu_ms < 0.75 * TARGET_MS && rows == self.rows) {
            let estimate = (rows as f64 * TARGET_MS / gpu_ms) as u32;
            self.rows = estimate.clamp(1, self.capacity.min(self.rows * 2));
        }
    }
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
