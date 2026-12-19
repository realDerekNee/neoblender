//! Spatially varying resolution for a single denoiser pass. The frame
//! always stays at film resolution during tracing. No temporal inputs.
//! Restrict the approximation to the quiet margins of a detected detail
//! interval. Multi-subject images retain the entire span between objects.
use rayon::prelude::*;

type Rgb = [f32; 3];
const PAD: usize = 48;
const BLOCK: usize = 8;
const ALIGN: usize = 16;

#[derive(Clone, Copy, Debug)]
pub(super) struct Band {
    width: usize,
    left: usize,
    right: usize,
    step: usize,
}

fn contrast(a: Rgb, b: Rgb, threshold: f32, relative: f32) -> bool {
    (0..3).any(|k| (a[k] - b[k]).abs() > threshold + a[k].abs().max(b[k].abs()) * relative)
}

// Count sharp guide transitions per column. Also protect illumination
// edges on flat receivers, comparing block means to suppress Monte Carlo
// noise. Both tests are based on the current, unfiltered frame only.
fn bounds(w: usize, c: &[Rgb], a: &[Rgb], n: &[Rgb]) -> (usize, usize) {
    let mut lo = w;
    let mut hi = 0;
    let mut prev = [0.; 3];
    for x in (0..w).step_by(BLOCK) {
        let mut sum = [0.; 3];
        let mut transitions = 0;
        for y in (0..c.len()).step_by(w) {
            let start = y + x;
            for i in start..start + BLOCK {
                if i + 2 < y + w && (contrast(a[i], a[i + 2], 0.10, 0.) || contrast(n[i], n[i + 2], 0.10, 0.)) {
                    transitions += 1;
                }
                for (v, &p) in sum.iter_mut().zip(&c[i]) {
                    *v += p;
                }
            }
        }
        let mean = sum.map(|p| p / (BLOCK * BLOCK) as f32);
        if transitions >= 8 || (x > 0 && contrast(mean, prev, 0.015, 0.22)) || mean.iter().any(|v| !v.is_finite()) {
            lo = lo.min(x.saturating_sub(BLOCK));
            hi = hi.max(x + BLOCK);
        }
        prev = mean;
    }
    (lo, hi)
}

impl Band {
    pub(super) fn detect(w: usize, h: usize, step: usize, c: &[Rgb], a: &[Rgb], n: &[Rgb]) -> Option<Self> {
        let count = w.checked_mul(h)?;
        if !matches!(step, 4 | 8)
            || w < 512
            || h < 128
            || !w.is_multiple_of(ALIGN)
            || !h.is_multiple_of(BLOCK)
            || [c.len(), a.len(), n.len()] != [count; 3]
        {
            return None;
        }
        let (lo, hi) = c
            .par_chunks_exact(w * BLOCK)
            .enumerate()
            .map(|(i, tile)| {
                let r = i * w * BLOCK..(i + 1) * w * BLOCK;
                bounds(w, tile, &a[r.clone()], &n[r])
            })
            .reduce(|| (w, 0), |(x, y), (u, v)| (x.min(u), y.max(v)));
        // Ambiguous masks or little possible saving keep the ordinary pass.
        if lo >= hi {
            return None;
        }
        let align = ALIGN * step;
        let left = lo.saturating_sub(PAD) / align * align;
        let right = w.saturating_sub(hi + PAD) / align * align;
        let band = Self {
            width: w,
            left,
            right,
            step,
        };
        (band.packed_width() <= w * 3 / 4).then_some(band)
    }

    pub(super) fn packed_width(self) -> usize {
        self.width - (self.left + self.right) / self.step * (self.step - 1)
    }

    pub(super) fn pack(self, src: &[Rgb], scale: f32) -> Vec<Rgb> {
        let mut out = vec![[0.; 3]; src.len() / self.width * self.packed_width()];
        let l = self.left / self.step;
        let end = self.packed_width() - self.right / self.step;
        out.par_chunks_exact_mut(self.packed_width())
            .zip(src.par_chunks_exact(self.width))
            .for_each(|(dst, row)| {
                let (head, t) = dst.split_at_mut(l);
                let (mid, tail) = t.split_at_mut(end - l);
                let (first, t) = row.split_at(self.left);
                let (center, last) = t.split_at(end - l);
                if scale == 1. {
                    mid.copy_from_slice(center)
                } else {
                    for (d, p) in mid.iter_mut().zip(center) {
                        *d = p.map(|v| v * scale)
                    }
                }
                for (o, i) in [(head, first), (tail, last)] {
                    for (d, chunk) in o.iter_mut().zip(i.chunks_exact(self.step)) {
                        let mut sum = [0.; 3];
                        for px in chunk {
                            for (s, v) in sum.iter_mut().zip(px) {
                                *s += v
                            }
                        }
                        *d = sum.map(|v| v * (scale / self.step as f32));
                    }
                }
            });
        out
    }

    pub(super) fn expand(self, src: &[Rgb], scale: f32) -> Vec<Rgb> {
        let small = self.packed_width();
        let mut out = vec![[0.; 3]; src.len() / small * self.width];
        let l = self.left / self.step;
        let end = small - self.right / self.step;
        let inv = scale.recip();
        out.par_chunks_exact_mut(self.width)
            .zip(src.par_chunks_exact(small))
            .for_each(|(dst, row)| {
                let (head, t) = dst.split_at_mut(self.left);
                let (mid, tail) = t.split_at_mut(end - l);
                for (d, p) in mid.iter_mut().zip(&row[l..end]) {
                    *d = p.map(|v| v * inv)
                }
                // Reconstruct from the actual box centres. The final interval
                // spans half a box plus half a full-resolution pixel.
                for (side, start, width) in [(head, 0, l), (tail, end, small - end)] {
                    for (j, d) in side.iter_mut().enumerate() {
                        let mut x = (j as f32 + 0.5) / self.step as f32 - 0.5;
                        if x < 0. {
                            x = if start == 0 {
                                0.
                            } else {
                                x * (2. * self.step as f32 / (self.step + 1) as f32)
                            };
                        } else if x > (width - 1) as f32 {
                            let edge = (width - 1) as f32;
                            x = if start == 0 {
                                edge + (x - edge) * (2. * self.step as f32 / (self.step + 1) as f32)
                            } else {
                                edge
                            };
                        }
                        let pos = start as f32 + x;
                        let a = pos as usize;
                        let b = (a + 1).min(small - 1);
                        let f = pos - a as f32;
                        *d = std::array::from_fn(|k| (row[a][k] + (row[b][k] - row[a][k]) * f) * inv);
                    }
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_full_band_and_alignment() {
        let (w, h) = (1280, 128);
        let dark = vec![[0.; 3]; w * h];
        let mut data = dark.clone();
        for row in data.chunks_mut(w) {
            row[512..768].fill([1., 0.2, 0.3])
        }
        for step in [4, 8] {
            for (c, a, n) in [(&dark, &data, &dark), (&dark, &dark, &data), (&data, &dark, &dark)] {
                let band = Band::detect(w, h, step, c, a, n).unwrap();
                assert!(band.left <= 512 - PAD && band.right <= 512 - PAD);
                assert_eq!(band.packed_width() % 16, 0);
                assert_eq!(band.expand(&band.pack(&data, 2.), 2.), data);
            }
        }
    }
    #[test]
    fn rejects_ambiguous_wide_or_invalid_masks() {
        let (w, h) = (768, 128);
        let mut image = vec![[0.; 3]; w * h];
        assert!(Band::detect(w, h, 8, &image, &image, &image).is_none());
        for row in image.chunks_mut(w) {
            row[32..736].fill([0.1; 3])
        }
        assert!(Band::detect(w, h, 8, &image, &image, &image).is_none());
        assert!(Band::detect(w, h, 8, &image[1..], &image, &image).is_none());
        assert!(Band::detect(usize::MAX, 2, 8, &image, &image, &image).is_none());
    }
    #[test]
    fn constant_and_ramp_survive_asymmetric_sides() {
        for (left, right) in [(0, 384), (384, 0), (256, 128)] {
            let b = Band {
                width: 768,
                left,
                right,
                step: 8,
            };
            let row: Vec<_> = (0..b.width).map(|i| [1., i as f32, 0.]).collect();
            let out = b.expand(&b.pack(&row, 0.125), 0.125);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(v[0], 1.);
                if (4..764).contains(&i) {
                    assert!((v[1] - i as f32).abs() < 0.001)
                }
            }
        }
    }
}
