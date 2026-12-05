//! Linear-HDR multiscale bloom for captured UnrealBloomPass parameters. The
//! five Gaussian mip contributions reproduce the r185 pass's kernel sizes,
//! half-resolution high pass, mip weights and additive composite. Floating-point
//! precision and raster/path-traced source radiance can still differ.
//! the input radiance and scene remain independent of the effect.
use neoblender_ir::BloomSettings;
use rayon::prelude::*;

fn blur(src: &[[f32; 3]], w: usize, h: usize, radius: usize, vertical: bool) -> Vec<[f32; 3]> {
    let r = radius - 1;
    let sigma = radius as f32 / 3.;
    let weights: Vec<_> = (0..=r)
        .map(|i| (-((i * i) as f32) / (2. * sigma * sigma)).exp())
        .collect();
    let norm = weights[0] + 2. * weights[1..].iter().sum::<f32>();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let x = i % w;
            let y = i / w;
            let mut out = [0.; 3];
            for j in -(r as isize)..=r as isize {
                let xx = if vertical {
                    x
                } else {
                    (x as isize + j).clamp(0, w as isize - 1) as usize
                };
                let yy = if vertical {
                    (y as isize + j).clamp(0, h as isize - 1) as usize
                } else {
                    y
                };
                let a = weights[j.unsigned_abs()] / norm;
                for (c, v) in out.iter_mut().enumerate() {
                    *v += src[yy * w + xx][c] * a;
                }
            }
            out
        })
        .collect()
}
fn sample(src: &[[f32; 3]], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0., (w - 1) as f32);
    let y = y.clamp(0., (h - 1) as f32);
    let xx = x.floor() as usize;
    let yy = y.floor() as usize;
    let u = x - xx as f32;
    let v = y - yy as f32;
    let a = src[yy * w + xx];
    let b = src[yy * w + (xx + 1).min(w - 1)];
    let c = src[(yy + 1).min(h - 1) * w + xx];
    let d = src[(yy + 1).min(h - 1) * w + (xx + 1).min(w - 1)];
    std::array::from_fn(|i| (a[i] * (1. - u) + b[i] * u) * (1. - v) + (c[i] * (1. - u) + d[i] * u) * v)
}
pub(crate) fn apply(hdr: &mut [[f32; 3]], w: usize, h: usize, s: &BloomSettings) {
    if s.strength <= 0. || w < 2 || h < 2 {
        return;
    }
    let (bw, bh) = (w.div_ceil(2), h.div_ceil(2));
    let mut src: Vec<_> = (0..bw * bh)
        .into_par_iter()
        .map(|k| {
            let p = sample(
                hdr,
                w,
                h,
                ((k % bw) as f32 + 0.5) * w as f32 / bw as f32 - 0.5,
                ((k / bw) as f32 + 0.5) * h as f32 / bh as f32 - 0.5,
            );
            let l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            let t = ((l - s.threshold) / 0.01).clamp(0., 1.);
            p.map(|v| v * t * t * (3. - 2. * t))
        })
        .collect();
    let (mut sw, mut sh) = (bw, bh);
    let mut composite = vec![[0.; 3]; bw * bh];
    for (i, r) in [6, 10, 14, 18, 22].into_iter().enumerate() {
        if i > 0 {
            let (nw, nh) = (sw.div_ceil(2), sh.div_ceil(2));
            src = (0..nw * nh)
                .into_par_iter()
                .map(|k| {
                    sample(
                        &src,
                        sw,
                        sh,
                        ((k % nw) as f32 + 0.5) * sw as f32 / nw as f32 - 0.5,
                        ((k / nw) as f32 + 0.5) * sh as f32 / nh as f32 - 0.5,
                    )
                })
                .collect();
            (sw, sh) = (nw, nh);
        }
        src = blur(&blur(&src, sw, sh, r, false), sw, sh, r, true);
        let f = 1. - 0.2 * i as f32;
        // r185 retains the previous alpha-based intensity with a 3.0 multiplier.
        let k = 3.0 * s.strength * (f * (1. - s.radius.clamp(0., 1.)) + (1.2 - f) * s.radius.clamp(0., 1.));
        composite.par_iter_mut().enumerate().for_each(|(j, p)| {
            let a = sample(
                &src,
                sw,
                sh,
                ((j % bw) as f32 + 0.5) * sw as f32 / bw as f32 - 0.5,
                ((j / bw) as f32 + 0.5) * sh as f32 / bh as f32 - 0.5,
            );
            for c in 0..3 {
                p[c] += k * a[c];
            }
        });
    }
    hdr.par_iter_mut().enumerate().for_each(|(j, p)| {
        let c = sample(
            &composite,
            bw,
            bh,
            ((j % w) as f32 + 0.5) * bw as f32 / w as f32 - 0.5,
            ((j / w) as f32 + 0.5) * bh as f32 / h as f32 - 0.5,
        );
        for i in 0..3 {
            p[i] += c[i];
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn r185_composite_gain_is_three_times_the_five_mip_weights() {
        let mut hdr = vec![[2.; 3]; 32 * 32];
        apply(
            &mut hdr,
            32,
            32,
            &BloomSettings {
                threshold: 0.,
                strength: 1.,
                radius: 0.5,
            },
        );
        assert!(hdr.iter().flatten().all(|v| (*v - 20.).abs() < 0.0001));
    }
    #[test]
    fn threshold_and_strength_control_hdr_glow() {
        let mut hdr = vec![[0.; 3]; 32 * 32];
        hdr[16 * 32 + 16] = [4.; 3];
        let original = hdr.clone();
        apply(
            &mut hdr,
            32,
            32,
            &BloomSettings {
                threshold: 5.,
                strength: 1.,
                radius: 0.5,
            },
        );
        assert_eq!(hdr, original);
        apply(
            &mut hdr,
            32,
            32,
            &BloomSettings {
                threshold: 0.5,
                strength: 1.,
                radius: 0.5,
            },
        );
        assert!(hdr[16 * 32 + 15][0] > 0.);
        assert!(hdr[16 * 32 + 16][0] > 4.);
    }
}
