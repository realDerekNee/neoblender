//! Schedule wavefront work independently of sample selection and storage.
//! Absolute pixel addresses and sample lanes are unchanged by partitioning.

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

/// Paths the tail of a sample group can hold: 48 MiB of continuations.
pub(super) const TAIL_PATHS: usize = 256 << 10;

/// First bounce whose survivors, over the whole previous sample group, fit
/// the tail. Leave some room, the next group is a different sample. `alive`
/// starts at the first indirect bounce. One band has nothing to share.
pub(super) fn tail_stage(alive: &[u32], bands: u32, capacity: usize) -> Option<usize> {
    if bands < 2 {
        return None;
    }
    alive
        .iter()
        .position(|n| *n as usize <= capacity / 8 * 7)
        .map(|i| i + 1)
}

/// Few enough paths to occupy the GPU at once. Another queue hop cannot
/// fill it any better, it only waits for one more slowest SIMD group.
const CROWD: usize = 32 << 10;

/// Bounce from which paths run to completion in a single dispatch, given the
/// survivors of the previous group and how many dispatches share them.
/// Before the first measurement every bounce keeps its own queue.
pub(super) fn last_stage(alive: &[u32], dispatches: u32, stages: usize) -> usize {
    alive
        .iter()
        .position(|n| *n as usize <= CROWD * dispatches.max(1) as usize)
        .map_or(stages - 1, |i| (i + 1).min(stages - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_starts_at_the_first_bounce_that_fits_with_room_to_spare() {
        let alive = [1719, 880, 298, 124, 53, 0];
        assert_eq!(tail_stage(&alive, 6, 256), Some(4));
        assert_eq!(tail_stage(&alive, 6, 340), Some(4));
        assert_eq!(tail_stage(&alive, 6, 344), Some(3));
        assert_eq!(tail_stage(&alive, 1, 256), None);
        assert_eq!(tail_stage(&[1719, 880], 6, 256), None);
        assert_eq!(tail_stage(&[0, 0], 6, 256), Some(1));
        assert_eq!(tail_stage(&[], 6, 256), None);
    }

    #[test]
    fn paths_finish_in_place_once_they_no_longer_fill_the_gpu() {
        let alive = [1_719_600, 880_300, 298_600, 124_200, 53_600, 24_900, 6_800];
        assert_eq!(last_stage(&alive, 1, 13), 6);
        assert_eq!(last_stage(&alive, 7, 13), 4);
        assert_eq!(last_stage(&alive[..3], 1, 4), 3);
        assert_eq!(last_stage(&[], 7, 13), 12);
        assert_eq!(last_stage(&[0], 1, 1), 0);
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
            let mut s = crate::metal_budget::Bands::new(h, w * lanes, true, false, false);
            let mut submitted = 0;
            let mut bands = 0;
            for start in (0..48).step_by(lanes as usize) {
                let widths = active_widths(w, &budgets, start);
                let mut y = 0;
                while y < h {
                    let (rows, pixels) = fit(&widths, y, s.next(y, h - y), 19 * w);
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
