//! `look(...)`: lens and film stages applied, in physical order, to the finished picture.
//!
//! Light passes the lens first, then reaches the film, so the stages run in that order:
//!
//! 1. **Lens**: lateral chromatic aberration (red and blue imaged at slightly different scales, so colour fringes
//!    grow towards the corners) and optical vignetting (the cos⁴ fall-off of a real lens).
//! 2. **Film**: halation (light from bright highlights scattering back through the emulsion as a soft warm-red
//!    glow around them), then grain (fine, monochrome, strongest in the mid-tones, different on every frame).
//!
//! The stages work on the display image the renderer produced, in linear light reconstructed from it, after the
//! denoiser and the view transform. So the same look gives the same picture whatever traced it (CPU, Metal,
//! OptiX/CUDA, an animation's GPU pipeline) and never slows those paths down. Every amount is 0..1; the default
//! of `look()` is deliberately restrained, `look("cinema")` stronger, and none of them lifts blacks or tints the
//! whole frame: more cinematic, not dirtier.
//!
//! The idea of one lens-then-film chain in physical order follows angelo's Camera Look
//! (call-me-sensei-app/angelo, GPL-3.0; its public design document `doc/angelo/camera_look.rst`). Only the idea was
//! borrowed; this implementation is NeoBlender's own and no angelo code was copied. See THIRD_PARTY_NOTICES.md.

use crate::image::ImageBuffer;
use neoblender_ir::LookSettings;
use rayon::prelude::*;

/// Corner displacement of the red and blue images at `chromatic = 1`, as a fraction of the half diagonal
/// (2.4 px at 1920x1080).
const CA_MAX: f32 = 0.0022;
/// Light lost in the corners at `vignette = 1` (the corner keeps 45 %, about 1.15 stops darker).
const VIGNETTE_MAX: f32 = 0.55;
/// Halation: highlights above this display-linear luminance feed the glow.
const HALATION_THRESHOLD: f32 = 0.78;
/// Glow radius (Gaussian sigma) as a fraction of the half diagonal, and its colour (red-orange, as the red-sensitive
/// layer of colour film records it).
const HALATION_SIGMA: f32 = 0.014;
const HALATION_TINT: [f32; 3] = [1.0, 0.36, 0.14];
const HALATION_GAIN: f32 = 0.22;
/// Grain: standard deviation in display values (0..1) at `grain = 1`, in the mid-tones (4 of 255 code values).
const GRAIN_SIGMA: f32 = 0.016;

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Optical vignetting: cos⁴-law fall-off scaled so the corner (r = 1) keeps `1 - VIGNETTE_MAX * amount`.
pub fn vignette_factor(r: f32, amount: f32) -> f32 {
    if amount <= 0.0 {
        return 1.0;
    }
    let corner = (1.0 - VIGNETTE_MAX * amount.min(1.0)).max(0.05);
    // (1 + t² r²)^-2 = corner at r = 1.
    let t2 = corner.powf(-0.5) - 1.0;
    (1.0 + t2 * r * r).powi(-2)
}

/// Bilinear sample of one channel of a linear image (edges clamped).
fn sample(img: &[[f32; 3]], w: usize, h: usize, x: f32, y: f32, c: usize) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let a = img[y0 * w + x0][c] * (1.0 - fx) + img[y0 * w + x1][c] * fx;
    let b = img[y1 * w + x0][c] * (1.0 - fx) + img[y1 * w + x1][c] * fx;
    a * (1.0 - fy) + b * fy
}

fn box_radius(sigma: f32) -> usize {
    // Box width for 3 passes (Wells / Kovesi): w_ideal = sqrt(12 sigma² / n + 1).
    (((12.0 * sigma * sigma / 3.0 + 1.0).sqrt() - 1.0) / 2.0)
        .round()
        .max(1.0) as usize
}

fn half_diagonal(w: u32, h: u32) -> f32 {
    let (w, h) = (f64::from(w), f64::from(h));
    0.5 * ((w * w + h * h) as f32).sqrt()
}

/// Source pixels outside a region needed after denoising. Each glow pass
/// reads the previous one, which in turn relies on the displaced channels.
/// The 3x3 grain filter reads only its own coordinate-based noise.
pub(crate) fn region_margin(look: &LookSettings, w: u32, h: u32) -> u32 {
    if look.is_off() || w < 2 || h < 2 {
        return 0;
    }
    let hd = half_diagonal(w, h);
    let fringe = (hd * CA_MAX * look.chromatic.clamp(0., 1.)).ceil() as u32;
    let glow = if look.halation > 0. {
        3 * box_radius((HALATION_SIGMA * hd).max(1.)) as u32
    } else {
        0
    };
    // Also keep a one-pixel edge crop on the normal look path.
    (fringe + glow).max(1)
}

/// Three box blurs approximating a Gaussian of `sigma` pixels, in place, on a single-channel image.
fn gaussian_blur(buf: &mut [f32], w: usize, h: usize, sigma: f32) {
    let r = box_radius(sigma);
    let mut tmp = vec![0.0f32; buf.len()];
    for _ in 0..3 {
        box_rows(buf, &mut tmp, w, h, r);
        box_cols(&tmp, buf, w, h, r);
    }
}

fn box_rows(src: &[f32], dst: &mut [f32], w: usize, _h: usize, r: usize) {
    dst.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out, row)| {
        let norm = 1.0 / (2 * r + 1) as f32;
        let at = |i: isize| row[i.clamp(0, w as isize - 1) as usize];
        let mut acc: f32 = (-(r as isize)..=r as isize).map(at).sum();
        for (x, o) in out.iter_mut().enumerate() {
            *o = acc * norm;
            let x = x as isize;
            acc += at(x + r as isize + 1) - at(x - r as isize);
        }
    });
}

fn box_cols(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let norm = 1.0 / (2 * r + 1) as f32;
    let cols: Vec<Vec<f32>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let at = |i: isize| src[i.clamp(0, h as isize - 1) as usize * w + x];
            let mut acc: f32 = (-(r as isize)..=r as isize).map(at).sum();
            let mut col = Vec::with_capacity(h);
            for y in 0..h as isize {
                col.push(acc * norm);
                acc += at(y + r as isize + 1) - at(y - r as isize);
            }
            col
        })
        .collect();
    for (x, col) in cols.iter().enumerate() {
        for (y, v) in col.iter().enumerate() {
            dst[y * w + x] = *v;
        }
    }
}

/// A standard-normal value from a pixel's coordinates and the frame seed (deterministic, no state).
fn gauss(seed: u64, x: usize, y: usize) -> f32 {
    let mut z = seed ^ ((x as u64) << 32 | y as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut v = z;
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    };
    // Box–Muller from two uniforms in (0, 1].
    let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Apply the look to a finished picture. `seed` varies the grain (use the frame number for animations).
pub fn apply_look(img: &mut ImageBuffer, look: &LookSettings, seed: u64) {
    let (w, h) = (img.width, img.height);
    apply_look_in_frame(img, look, seed, [0, 0, w, h]);
}

/// [`apply_look`] for a picture that is one window `[x0, y0, frame_w, frame_h]` of a larger frame (a region
/// render): vignetting, chromatic aberration and grain follow the frame's centre and pixel coordinates, so the
/// window matches the full picture pixel for pixel. Halation near the window's edge sees only the window, so give
/// it a margin of a few glow radii and crop it afterwards.
pub fn apply_look_in_frame(img: &mut ImageBuffer, look: &LookSettings, seed: u64, frame: [u32; 4]) {
    let (w, h) = (img.width as usize, img.height as usize);
    if w < 2 || h < 2 || look.is_off() {
        return;
    }
    let (ox, oy) = (frame[0] as f32, frame[1] as f32);
    let (fw, fh) = (frame[2].max(img.width), frame[3].max(img.height));
    let lut: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let lin: Vec<[f32; 3]> = img
        .rgba
        .par_chunks(4)
        .map(|p| [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]])
        .collect();
    // Frame centre and half diagonal, in window pixel coordinates.
    let (cx, cy) = ((fw as f32 - 1.0) * 0.5 - ox, (fh as f32 - 1.0) * 0.5 - oy);
    let hd = half_diagonal(fw, fh);
    let ca = look.chromatic.clamp(0.0, 1.0) * CA_MAX;
    let vig = look.vignette.clamp(0.0, 1.0);

    // 1. Lens: chromatic aberration and vignetting.
    let mut out: Vec<[f32; 3]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let (dx, dy) = ((x - cx) / hd, (y - cy) / hd);
            let r2 = dx * dx + dy * dy;
            let mut c = lin[i];
            if ca > 0.0 {
                // Red imaged slightly larger, blue slightly smaller; displacement grows with r³.
                let s = ca * r2;
                // Round the sample position in frame space before converting
                // to a window offset, as in the full-frame bilinear lookup.
                let channel = |scale, k| {
                    let u = (cx + ox) + (x - cx) * scale - ox;
                    let v = (cy + oy) + (y - cy) * scale - oy;
                    sample(&lin, w, h, u, v, k)
                };
                c[0] = channel(1.0 - s, 0);
                c[2] = channel(1.0 + s, 2);
            }
            let v = vignette_factor(r2.sqrt(), vig);
            [c[0] * v, c[1] * v, c[2] * v]
        })
        .collect();

    // 2. Film: halation around bright highlights.
    let hal = look.halation.clamp(0.0, 1.0);
    if hal > 0.0 {
        let mut glow: Vec<f32> = out
            .par_iter()
            .map(|c| ((luminance(*c) - HALATION_THRESHOLD) / (1.0 - HALATION_THRESHOLD)).clamp(0.0, 1.0))
            .collect();
        if glow.iter().any(|&g| g > 0.0) {
            gaussian_blur(&mut glow, w, h, (HALATION_SIGMA * hd).max(1.0));
            let k = hal * HALATION_GAIN;
            out.par_iter_mut().zip(glow.par_iter()).for_each(|(c, g)| {
                for (ch, t) in c.iter_mut().zip(HALATION_TINT) {
                    *ch += k * g * t;
                }
            });
        }
    }

    // 3. Film: grain, in display values, fine and monochrome, strongest in the mid-tones.
    let grain = look.grain.clamp(0.0, 1.0) * GRAIN_SIGMA;
    let noise: Option<Vec<f32>> = (grain > 0.0).then(|| {
        let (gx, gy) = (frame[0] as usize, frame[1] as usize);
        let raw: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|i| gauss(seed, gx + i % w, gy + i / w))
            .collect();
        // A 3x3 tent filter makes the grain a little softer than one pixel (film grain, not sensor noise);
        // dividing by 0.375 restores unit variance.
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let mut s = 0.0;
                for (dy, wy) in [(-1isize, 1.0f32), (0, 2.0), (1, 1.0)] {
                    for (dx, wx) in [(-1isize, 1.0f32), (0, 2.0), (1, 1.0)] {
                        let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                        s += raw[yy * w + xx] * wx * wy;
                    }
                }
                s / 16.0 / 0.375
            })
            .collect()
    });
    img.rgba.par_chunks_mut(4).enumerate().for_each(|(i, p)| {
        let c = out[i];
        let mut d = [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])];
        if let Some(n) = &noise {
            let l = luminance(d);
            // Mid-tones carry the grain; deep shadows and bright highlights stay clean.
            let weight = 0.05 + 0.95 * (4.0 * l * (1.0 - l)).max(0.0);
            let g = grain * weight * n[i];
            for v in d.iter_mut() {
                *v += g;
            }
        }
        for k in 0..3 {
            p[k] = (d[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    });
}

// This restricted lens stage has no neighbour reads. Match the full
// conversion, including the u8 rounding and existing alpha, without
// building two extra full-resolution RGB arrays.
pub(crate) fn vignette_only(img: &mut ImageBuffer, look: &LookSettings, frame: [u32; 4]) -> bool {
    if look.chromatic != 0.
        || look.halation != 0.
        || look.grain != 0.
        || !look.vignette.is_finite()
        || look.vignette <= 0.
        || img.width < 2
        || img.height < 2
    {
        return false;
    }
    let fw = frame[2].max(img.width) as f32;
    let fh = frame[3].max(img.height) as f32;
    let cx = (fw - 1.) * 0.5 - frame[0] as f32;
    let cy = (fh - 1.) * 0.5 - frame[1] as f32;
    let hd = 0.5 * (fw * fw + fh * fh).sqrt();
    let vig = look.vignette.min(1.);
    let lut: [f32; 256] = std::array::from_fn(|v| srgb_to_linear(v as f32 / 255.0));
    img.rgba
        .par_chunks_mut(img.width as usize * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let dy = (y as f32 - cy) / hd;
            for (x, p) in row.chunks_exact_mut(4).enumerate() {
                if p[0] | p[1] | p[2] == 0 {
                    continue;
                }
                let dx = (x as f32 - cx) / hd;
                let v = vignette_factor((dx * dx + dy * dy).sqrt(), vig);
                for channel in &mut p[..3] {
                    let d = linear_to_srgb(lut[*channel as usize] * v);
                    *channel = (d.clamp(0., 1.) * 255. + 0.5) as u8;
                }
            }
        });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_vignette_matches_all_codes_and_odd_windows() {
        for (w, h, frame) in [(257, 51, [0, 0, 257, 51]), (73, 113, [17, 59, 320, 244])] {
            let mut img = ImageBuffer::new(w, h, [0, 0, 0, 0]);
            for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
                p.copy_from_slice(&[i as u8, (i * 17) as u8, (i * 37) as u8, (i / 256) as u8]);
            }
            for v in [0.1, 0.5, 1.0] {
                let mut a = ImageBuffer::new(w, h, [0; 4]);
                a.rgba.clone_from(&img.rgba);
                let mut b = ImageBuffer::new(w, h, [0; 4]);
                b.rgba.clone_from(&img.rgba);
                let setting = look(v, 0., 0., 0.);
                apply_look_in_frame(&mut a, &setting, 41, frame);
                assert!(vignette_only(&mut b, &setting, frame));
                assert!(a.rgba == b.rgba);
            }
            assert!(!vignette_only(&mut img, &look(0.1, 0., 0., 0.1), frame));
        }
    }

    fn flat(w: u32, h: u32, v: u8) -> ImageBuffer {
        ImageBuffer::new(w, h, [v, v, v, 255])
    }

    fn look(v: f32, c: f32, hal: f32, g: f32) -> LookSettings {
        LookSettings {
            vignette: v,
            chromatic: c,
            halation: hal,
            grain: g,
        }
    }

    #[test]
    fn vignette_keeps_the_centre_and_darkens_the_corner_as_specified() {
        assert_eq!(vignette_factor(0.0, 0.7), 1.0);
        for a in [0.2f32, 0.5, 1.0] {
            assert!((vignette_factor(1.0, a) - (1.0 - VIGNETTE_MAX * a)).abs() < 1e-5);
        }
        // Monotonic fall-off.
        let mut last = 1.0;
        for i in 1..=10 {
            let f = vignette_factor(i as f32 / 10.0, 0.5);
            assert!(f < last);
            last = f;
        }
        assert_eq!(vignette_factor(1.0, 0.0), 1.0);
    }

    #[test]
    fn an_off_look_changes_nothing() {
        let mut img = flat(64, 40, 120);
        let before = img.rgba.clone();
        apply_look(&mut img, &look(0.0, 0.0, 0.0, 0.0), 1);
        assert_eq!(img.rgba, before);
    }

    #[test]
    fn vignette_darkens_corners_not_the_centre() {
        let mut img = flat(200, 120, 180);
        apply_look(&mut img, &look(1.0, 0.0, 0.0, 0.0), 1);
        let at = |x: u32, y: u32| img.get_pixel(x, y)[0];
        assert!((at(100, 60) as i32 - 180).abs() <= 1);
        assert!(at(0, 0) < 150, "corner {}", at(0, 0));
    }

    #[test]
    fn chromatic_aberration_fringes_grow_towards_the_corners() {
        // A white square near the corner and one at the centre: only the corner one gets coloured edges.
        let (w, h) = (400u32, 300u32);
        let mut img = flat(w, h, 0);
        for (x0, y0) in [(20u32, 20u32), (190, 140)] {
            for y in y0..y0 + 20 {
                for x in x0..x0 + 20 {
                    img.set_pixel(x, y, [255, 255, 255, 255]);
                }
            }
        }
        apply_look(&mut img, &look(0.0, 1.0, 0.0, 0.0), 1);
        let fringe = |x0: u32, y0: u32| {
            let mut m = 0i32;
            for y in y0.saturating_sub(4)..y0 + 24 {
                for x in x0.saturating_sub(4)..x0 + 24 {
                    let p = img.get_pixel(x, y);
                    m = m.max((p[0] as i32 - p[2] as i32).abs());
                }
            }
            m
        };
        assert!(fringe(20, 20) > 40, "corner fringe {}", fringe(20, 20));
        assert!(fringe(190, 140) < 3, "centre fringe {}", fringe(190, 140));
    }

    #[test]
    fn halation_glows_warm_around_highlights_only() {
        // 960x640: the glow's sigma is 0.014 x half diagonal = 8 px.
        let (w, h) = (960u32, 640u32);
        let mut img = flat(w, h, 30);
        for y in 300..340 {
            for x in 460..500 {
                img.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let dim_far = img.get_pixel(10, 10);
        apply_look(&mut img, &look(0.0, 0.0, 1.0, 0.0), 1);
        let near = img.get_pixel(506, 320);
        assert!(
            near[0] > near[2] + 3 && near[0] > 32,
            "warm glow next to the highlight: {near:?}"
        );
        assert_eq!(img.get_pixel(10, 10), dim_far, "no glow far away");
    }

    #[test]
    fn region_sees_highlights_beyond_the_crop_and_their_displaced_channels() {
        let (w, h) = (384, 128);
        let mut full = flat(w, h, 15);
        for y in 25..75 {
            for x in 282..288 {
                full.set_pixel(x, y, [255; 4]);
            }
        }
        let settings = look(0., 1., 1., 0.);
        let margin = region_margin(&settings, w, h);
        let mut patch = crate::region::crop(
            &full,
            crate::pathtracer::PixelRect {
                x: 288 - margin,
                y: 32 - margin,
                w: 16 + 2 * margin,
                h: 16 + 2 * margin,
            },
        );
        apply_look(&mut full, &settings, 9);
        apply_look_in_frame(&mut patch, &settings, 9, [288 - margin, 32 - margin, w, h]);
        assert!(full.get_pixel(288, 40)[0] > 25);
        for y in 0..16 {
            for x in 0..16 {
                let actual = patch.get_pixel(x + margin, y + margin);
                let expected = full.get_pixel(288 + x, 32 + y);
                assert!(actual.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1));
            }
        }
    }

    #[test]
    fn a_window_matches_the_full_picture() {
        // Vignette, chromatic aberration and grain on a 40x30 window at (100, 60) of a 320x200 frame equal the
        // same pixels of the full frame's look.
        let mut full = flat(320, 200, 0);
        for y in 0..200u32 {
            for x in 0..320u32 {
                let v = ((x * 7 + y * 13) % 200 + 30) as u8;
                full.set_pixel(x, y, [v, 255 - v, v / 2, 255]);
            }
        }
        let l = look(0.6, 0.8, 0.0, 0.5);
        let mut win = ImageBuffer::new(40, 30, [0, 0, 0, 255]);
        for y in 0..30 {
            for x in 0..40 {
                win.set_pixel(x, y, full.get_pixel(100 + x, 60 + y));
            }
        }
        apply_look(&mut full, &l, 9);
        apply_look_in_frame(&mut win, &l, 9, [100, 60, 320, 200]);
        // Interior pixels (chromatic aberration samples a pixel or so around) are identical.
        for y in 2..28 {
            for x in 2..38 {
                assert_eq!(win.get_pixel(x, y), full.get_pixel(100 + x, 60 + y), "({x}, {y})");
            }
        }
    }

    #[test]
    fn grain_is_zero_mean_mid_tone_weighted_deterministic_and_per_frame() {
        let run = |v: u8, seed: u64| {
            let mut img = flat(256, 256, v);
            apply_look(&mut img, &look(0.0, 0.0, 0.0, 1.0), seed);
            img.rgba
        };
        let stats = |px: &[u8], v: u8| {
            let d: Vec<f64> = px.chunks(4).map(|p| p[1] as f64 - v as f64).collect();
            let m = d.iter().sum::<f64>() / d.len() as f64;
            let s = (d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / d.len() as f64).sqrt();
            (m, s)
        };
        let (m, s) = stats(&run(128, 7), 128);
        assert!(m.abs() < 0.2, "mean {m}");
        assert!((s - GRAIN_SIGMA as f64 * 255.0).abs() < 1.2, "std {s}");
        let (_, dark) = stats(&run(12, 7), 12);
        assert!(dark < s * 0.6, "shadows get less grain: {dark} vs {s}");
        // Monochrome: the three channels move together.
        let px = run(128, 7);
        assert!(px.chunks(4).all(|p| p[0] == p[1] && p[1] == p[2]));
        assert_eq!(run(128, 7), run(128, 7));
        assert_ne!(run(128, 7), run(128, 8));
    }
}
