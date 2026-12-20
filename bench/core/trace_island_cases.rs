//! Standalone CPU checks against the exact packing code in the measured kernel.
//! Build with the renderer's Rayon release rlib and rustc --edition=2021 -O -Clto=thin.
#[allow(dead_code)]
#[path = "../../crates/neoblender-render/src/still_band.rs"]
mod still_band;

use still_band::Layout;

fn main() {
    let mut rand = 81845219_u32;
    let mut index = |limit: usize| {
        rand = rand.wrapping_mul(1664525).wrapping_add(1013904223);
        rand as usize % limit
    };
    println!("width,height,iteration,marks,before,after,max_ramp_error,max_glint_error");
    for w in [512, 768, 1024, 1280, 1920, 2560] {
        for iteration in 0..24 {
            let h = 128 + 8 * index(9);
            let blank = vec![[0.; 3]; w * h];
            let mut marks = blank.clone();
            let count = 1 + index(6);
            for _ in 0..count {
                let x = index(w - 32);
                let y = index(h);
                let width = 1 + index(31);
                let val = (1 + index(64)) as f32;
                // Even an isolated single pixel carries enough light to be protected.
                marks[y * w + x..y * w + x + width].fill([val, val / 2., val / 4.]);
            }
            let select = |split| Layout::detect(w, h, 64, &marks, &blank, &blank, split);
            let (Some(a), Some(b)) = (select(false), select(true)) else {
                assert!(select(true).is_none() && select(false).is_none());
                println!("{w},{h},{iteration},{count},full,full,,");
                continue;
            };
            let old = a.packed_width();
            let new = b.packed_width();
            assert!(new.is_multiple_of(16) && new <= old);
            let packed = b.pack(&marks, 0.125);
            let expanded = b.expand_guided(&packed, 0.125, Some((&blank, &blank)));
            assert_eq!(expanded.len(), marks.len());
            let peak = expanded
                .iter()
                .zip(&marks)
                .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
                .fold(0f32, f32::max);
            assert_eq!(peak, 0., "missing native value w={w} iteration={iteration} {b:?}");
            let ramp: Vec<_> = (0..w).map(|x| [1., x as f32, w as f32 - x as f32]).collect();
            let result = b.expand_guided(&b.pack(&ramp, 0.25), 0.25, None);
            // Only the two clamped margins can extend outside the first and last box centres.
            let mut worst = 0f32;
            for x in 32..w - 32 {
                for j in 0..3 {
                    worst = worst.max((result[x][j] - ramp[x][j]).abs());
                }
            }
            assert!(worst < 0.01, "ramp {worst} w={w} iteration={iteration} {b:?}");
            println!("{w},{h},{iteration},{count},{old},{new},{worst},{peak}");
        }
    }
}
