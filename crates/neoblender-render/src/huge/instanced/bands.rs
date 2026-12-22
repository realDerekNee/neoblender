//! Schedule wavefront work independently of sample selection and storage.
//! Absolute pixel addresses and sample lanes are unchanged by partitioning.

/// Count active lanes per scanline after the convergence filter. The
/// CPU may inspect the shared mask only at a complete sample-group fence.
pub(super) fn active_widths(width: u32, counts: &[u32]) -> Vec<u32> {
    counts
        .chunks_exact(width as usize)
        .map(|row| row.iter().filter(|&&n| n & crate::camera_sampling::PAUSED == 0).count() as u32)
        .collect()
}

/// A camera path may enqueue at most one continuation at each stage.
/// Bound storage by the actual number of active lanes, independently
/// of the scheduler's time limit. Include blank rows in the film span.
pub(super) fn fit(widths: &[u32], first: u32, wanted: u32, capacity: u32) -> (u32, u32) {
    let mut pixels = 0;
    for y in first..first + wanted {
        let width = widths[y as usize];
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

    #[test]
    fn sparse_spans_respect_partial_rows_and_inactive_pixels() {
        let p = crate::camera_sampling::PAUSED;
        let widths = active_widths(3, &[p | 4, 8, 8, p | 8, p | 8, p | 8, 4, 4, 4]);
        assert_eq!(widths, [2, 0, 3]);
        assert_eq!(fit(&widths, 0, 3, 3), (2, 2));
        assert_eq!(fit(&widths, 1, 2, 3), (2, 3));
    }

    #[test]
    fn each_adaptive_path_fits_a_single_queue_slot_even_on_a_slow_device() {
        let (w, h, lanes) = (253, 89, 2);
        let budgets: Vec<u32> = (0..(w * h) as usize).map(|i| 4 + 2 * (i * 13 % 23) as u32).collect();
        let mut total = 0;
        let mut counts = vec![];
        for cost in [1., 3.] {
            let mut s = crate::metal_budget::Bands::new(h, w * lanes, true, false, false);
            let mut submitted = 0;
            let mut bands = 0;
            for start in (0..48).step_by(lanes as usize) {
                let widths = active_widths(
                    w,
                    &budgets
                        .iter()
                        .map(|&n| {
                            if n > start {
                                n
                            } else {
                                n | crate::camera_sampling::PAUSED
                            }
                        })
                        .collect::<Vec<_>>(),
                );
                let mut y = 0;
                while y < h {
                    let (rows, pixels) = fit(&widths, y, s.next(y, h - y), 19 * w);
                    assert!(rows >= 1 && pixels <= 19 * w);
                    let expected = (y..y + rows)
                        .map(|j| (0..w).filter(|x| budgets[(j * w + x) as usize] > start).count() as u32)
                        .sum::<u32>();
                    assert_eq!(expected, pixels);
                    submitted += pixels * lanes;
                    s.record(y, rows, cost * (f64::from(pixels) / 120. + 1.));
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
}
