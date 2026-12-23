// Local proxy for prefiltering the two OIDN guide buffers on a packed film.
// Use identical weights for albedo and normal, including fractional coverage.
// Do not normalize the normal -- zero-length vectors include empty pixels.
use rayon::prelude::*;

type V = [f32; 3];

fn distance(a: V, b: V) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn pass(w: usize, sharp: f32, src: (&[V], &[V]), dst: (&mut [V], &mut [V]), horizontal: bool) {
    let (a, n) = src;
    let step = if horizontal { 1 } else { w };
    let extent = if horizontal { w } else { a.len() / w };
    dst.0
        .par_chunks_exact_mut(w)
        .zip(dst.1.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (da, dn))| {
            for x in 0..w {
                let i = y * w + x;
                let anchor = if horizontal { x } else { y };
                let mut weight = 6.;
                let mut ac = a[i].map(|v| 6. * v);
                let mut nc = n[i].map(|v| 6. * v);
                for (delta, kernel) in [(-2isize, 1.), (-1, 4.), (1, 4.), (2, 1.)] {
                    let pos = anchor.wrapping_add_signed(delta);
                    if pos >= extent {
                        continue;
                    }
                    let j = (i - anchor * step) + pos * step;
                    let metric = 1. + sharp * (4. * distance(a[i], a[j]) + distance(n[i], n[j]));
                    let z = kernel / (metric * metric);
                    weight += z;
                    for k in 0..3 {
                        ac[k] += z * a[j][k];
                        nc[k] += z * n[j][k];
                    }
                }
                let inv = weight.recip();
                da[x] = ac.map(|v| v * inv);
                dn[x] = nc.map(|v| v * inv);
            }
        });
}

pub(super) fn smooth(w: usize, a: &mut [V], n: &mut [V], sharp: f32) {
    assert!(w != 0 && a.len().is_multiple_of(w) && a.len() == n.len());
    let mut ta = vec![[0.; 3]; a.len()];
    let mut tn = vec![[0.; 3]; a.len()];
    pass(w, sharp, (a, n), (&mut ta, &mut tn), true);
    pass(w, sharp, (&ta, &tn), (a, n), false);
}
