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

// Use the same radiance threshold as a lit block, but at the footprint
// scale. Guard isolated high-energy samples even without local support.
// A weak horizontal pilot transition does not open a whole vertical band.
fn guide_support(w: usize, c: &[Rgb], start: usize, end: usize) -> bool {
    for (y, row) in c.chunks_exact(w).enumerate() {
        for x in start..end {
            if row[x].iter().any(|&v| !v.is_finite() || v.abs() >= 0.060) {
                return true;
            }
            if x == start || y == 0 {
                continue;
            }
            let up = (y - 1) * w + x;
            if (0..3).any(|k| {
                let avg = (row[x][k] + row[x - 1][k] + c[up][k] + c[up - 1][k]) * 0.25;
                avg.abs() > 0.015 + avg.abs() * 0.22
            }) {
                return true;
            }
        }
    }
    false
}

// Count sharp guide transitions per column. Also protect illumination
// edges on flat receivers, comparing block means to suppress Monte Carlo
// noise. Both tests are based on the current, unfiltered frame only.
fn bounds(
    w: usize,
    c: &[Rgb],
    a: &[Rgb],
    n: &[Rgb],
    protect_edges: bool,
    scan: u8,
    mut mark: impl FnMut(usize, usize),
) -> (usize, usize) {
    let mut lo = w;
    let mut hi = 0;
    let mut prev = [0.; 3];
    for x in (0..w).step_by(BLOCK) {
        let mut sum = [0.; 3];
        let mut transitions = 0;
        let mut rows = 0;
        let mut strong = false;
        for y in (0..c.len()).step_by(w) {
            let start = y + x;
            let before = transitions;
            for i in start..start + BLOCK {
                if i + 2 < y + w && (contrast(a[i], a[i + 2], 0.10, 0.) || contrast(n[i], n[i + 2], 0.10, 0.)) {
                    transitions += 1;
                    if protect_edges {
                        strong |= contrast(a[i], a[i + 2], 0.35, 0.) || contrast(n[i], n[i + 2], 0.35, 0.);
                    }
                }
                for (v, &p) in sum.iter_mut().zip(&c[i]) {
                    *v += p;
                }
            }
            rows += usize::from(transitions > before);
        }
        // Low-sample coverage of an almost horizontal edge can oscillate
        // along x in just one or two rows. Only x is packed. Keep strong
        // isolated guide changes, coherent vertical detail and all lighting
        // transitions, independent of material brightness or reflectance.
        let mut feature = transitions >= 8 && (!protect_edges || strong || rows >= 4);
        // With a one-sample pilot a horizontal floor can alternate between
        // surface and background in a single scanline. It is poor evidence
        // for a vertical detail interval in an otherwise quiet margin.
        // Only suppress sparse *guide* transitions. A lit pixel, a long edge
        // or an invalid value in the footprint still forces native coverage.
        if scan != 0 && feature && rows < 4 {
            let end = (x + BLOCK + 2).min(w);
            feature = if scan == 1 {
                c.chunks_exact(w).any(|row| row[x..end].iter().flatten().any(|&v| !v.is_finite() || v.abs() > 0.012))
            } else {
                guide_support(w, c, x, end)
            };
        }
        let mean = sum.map(|p| p / (BLOCK * BLOCK) as f32);
        // A subject can extend out of frame without an outer contrast
        // edge. Do not compress a lit boundary in the wider-stride mode.
        let edge = protect_edges && (x == 0 || x + BLOCK == w) && contrast(mean, [0.; 3], 0.015, 0.22);
        if edge || feature || (x > 0 && contrast(mean, prev, 0.015, 0.22)) || mean.iter().any(|v| !v.is_finite()) {
            mark(x.saturating_sub(BLOCK), x + BLOCK);
            lo = lo.min(x.saturating_sub(BLOCK));
            hi = hi.max(x + BLOCK);
        } else if contrast(mean, [0.; 3], 0.015, 0.22) {
            // Even without a transition, a lit interior is not a gap.
            // This only marks the optional layout, never the old bounds.
            mark(x, x + BLOCK);
        }
        prev = mean;
    }
    (lo, hi)
}

impl Band {
    #[cfg(test)]
    fn detect(w: usize, h: usize, step: usize, c: &[Rgb], a: &[Rgb], n: &[Rgb]) -> Option<Self> {
        Self::select(w, h, step, c, a, n, 0)
    }

    fn select(w: usize, h: usize, step: usize, c: &[Rgb], a: &[Rgb], n: &[Rgb], scan: u8) -> Option<Self> {
        let count = w.checked_mul(h)?;
        if !matches!(step, 4 | 8 | 16 | 32 | 64)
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
                bounds(w, tile, &a[r.clone()], &n[r], step >= 32, scan, |_, _| {})
            })
            .reduce(|| (w, 0), |(x, y), (u, v)| (x.min(u), y.max(v)));
        // Ambiguous masks or little possible saving keep the ordinary pass.
        if lo >= hi {
            return None;
        }
        // A fixed compression ratio can waste most of the margin on
        // alignment padding. Prefer smaller strides in ties. Only the
        // explicit 64x ceiling tries a one-alignment halo. Retain at least
        // eight low-resolution context samples in each packed margin.
        let (start, pad) = match step {
            64 => (4, ALIGN),
            16 | 32 => (4, 32),
            _ => (step, PAD),
        };
        let band = (start..=step)
            .map(|stride| {
                // Only the final network width must be aligned. The two
                // margins need whole boxes, not individually aligned ones.
                let (left, right) = if step >= 32 {
                    let left = lo.saturating_sub(pad) / stride;
                    let right = w.saturating_sub(hi + pad) / stride;
                    let mut total = left + right;
                    while !(total * (stride - 1)).is_multiple_of(ALIGN) {
                        total -= 1;
                    }
                    let cut_left = ((left + right - total) / 2).min(left);
                    let keep_left = (left - cut_left).min(total).max(total.saturating_sub(right));
                    (keep_left * stride, (total - keep_left) * stride)
                } else {
                    let align = ALIGN * stride;
                    (
                        lo.saturating_sub(pad) / align * align,
                        w.saturating_sub(hi + pad) / align * align,
                    )
                };
                Self {
                    width: w,
                    left,
                    right,
                    step: stride,
                }
            })
            .filter(|b| step != 64 || [b.left, b.right].into_iter().all(|n| n == 0 || n >= 8 * b.step))
            .min_by_key(|b| b.packed_width())?;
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
        self.expand_guided(src, scale, None)
    }

    pub(super) fn expand_guided(self, src: &[Rgb], scale: f32, guides: Option<(&[Rgb], &[Rgb])>) -> Vec<Rgb> {
        let small = self.packed_width();
        let mut out = vec![[0.; 3]; src.len() / small * self.width];
        let l = self.left / self.step;
        let end = small - self.right / self.step;
        let inv = scale.recip();
        let height = src.len() / small;
        let guides = guides.filter(|(a, n)| {
            a.len() == out.len()
                && n.len() == out.len()
                && end - l > 2 * RADIUS
                && height > 2 * RADIUS
                && scale.is_finite()
                && scale > 0.
        });
        out.par_chunks_exact_mut(self.width)
            .zip(src.par_chunks_exact(small))
            .enumerate()
            .for_each(|(y, (dst, row))| {
                let (head, t) = dst.split_at_mut(self.left);
                let (mid, tail) = t.split_at_mut(end - l);
                for (d, p) in mid.iter_mut().zip(&row[l..end]) {
                    *d = p.map(|v| v * inv)
                }
                // Never sample across a packed seam. Use unfiltered guides
                // at native resolution, even for the joint OIDN plan.
                if let Some((a, n)) = guides.filter(|_| y >= RADIUS && y + RADIUS < height) {
                    for (x, p) in mid.iter_mut().enumerate().take(end - l - RADIUS).skip(RADIUS) {
                        let peak = p[0].max(p[1]).max(p[2]);
                        if peak > 0.2 {
                            let c = y * small + l + x;
                            let i = y * self.width + self.left + x;
                            let q = Along {
                                src,
                                a,
                                n,
                                row: small,
                                width: self.width,
                            };
                            *p = q.filter(c, i, peak, inv);
                        }
                    }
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

// A bright point and the object it illuminates can be hundreds of pixels
// apart. Keep *both* native, without paying for the entire quiet interval.
// Each gap removes a multiple of ALIGN pixels, preserving the convolution
// phase of every native pixel. Never reorder columns or cut a scanline.
#[derive(Clone, Copy, Debug)]
struct Gap {
    start: usize,
    boxes: usize,
    stride: usize,
}

#[derive(Debug)]
pub(super) struct Layout {
    band: Band,
    gaps: Vec<Gap>,
    packed: usize,
}

impl Layout {
    pub(super) fn detect(
        w: usize,
        h: usize,
        step: usize,
        c: &[Rgb],
        a: &[Rgb],
        n: &[Rgb],
        separate: bool,
    ) -> Option<Self> {
        let scan = if separate && step == 64 {
            match neoblender_ir::envvar::var("CORE_SCANLINES").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                _ => 0,
            }
        } else {
            0
        };
        let band = Band::select(w, h, step, c, a, n, scan)?;
        let original = Self {
            band,
            gaps: vec![],
            packed: band.packed_width(),
        };
        // Leave the common narrow band and the full-frame fallback unchanged.
        if !separate || step != 64 || original.packed <= w / 3 {
            return Some(original);
        }
        let blocks = w / BLOCK;
        let mask = c
            .par_chunks_exact(w * BLOCK)
            .enumerate()
            .fold(
                || vec![false; blocks],
                |mut m, (i, tile)| {
                    let r = i * w * BLOCK..(i + 1) * w * BLOCK;
                    bounds(w, tile, &a[r.clone()], &n[r], true, scan, |lo, hi| {
                        let begin = lo.saturating_sub(ALIGN) / BLOCK;
                        let end = (hi + ALIGN).min(w) / BLOCK;
                        m[begin..end].fill(true);
                    });
                    m
                },
            )
            .reduce_with(|mut a, b| {
                for (v, u) in a.iter_mut().zip(b) {
                    *v |= u;
                }
                a
            })?;
        let mut gaps = vec![];
        let mut packed = w;
        let mut begin = 0;
        let mut interior = false;
        for (end, &active) in mask.iter().chain([&true]).enumerate() {
            if !active {
                continue;
            }
            let length = (end - begin) * BLOCK;
            let outer = begin == 0 || end == blocks;
            let boxes = if outer { ALIGN / 2 } else { ALIGN };
            let mut stride = (length / boxes).min(step);
            if outer && stride.is_multiple_of(2) {
                stride = stride.saturating_sub(1);
            }
            if stride >= 2 {
                let slack = length - stride * boxes;
                let start = begin * BLOCK
                    + if begin == 0 {
                        0
                    } else if end == blocks {
                        slack
                    } else {
                        slack / 2
                    };
                gaps.push(Gap { start, boxes, stride });
                packed -= boxes * (stride - 1);
                interior |= !outer;
            }
            begin = end + 1;
        }
        if !interior || packed + ALIGN > original.packed {
            return Some(original);
        }
        Some(Self { band, gaps, packed })
    }

    pub(super) fn packed_width(&self) -> usize {
        self.packed
    }

    pub(super) fn pack(&self, src: &[Rgb], scale: f32) -> Vec<Rgb> {
        if self.gaps.is_empty() {
            return self.band.pack(src, scale);
        }
        let w = self.band.width;
        let mut out = vec![[0.; 3]; src.len() / w * self.packed];
        out.par_chunks_exact_mut(self.packed)
            .zip(src.par_chunks_exact(w))
            .for_each(|(dst, row)| {
                let (mut x, mut u) = (0, 0);
                for g in &self.gaps {
                    let count = g.start - x;
                    for (d, p) in dst[u..u + count].iter_mut().zip(&row[x..g.start]) {
                        *d = p.map(|v| v * scale);
                    }
                    u += count;
                    x = g.start;
                    for d in &mut dst[u..u + g.boxes] {
                        let mut sum = [0.; 3];
                        for p in &row[x..x + g.stride] {
                            for (v, s) in sum.iter_mut().zip(p) {
                                *v += s;
                            }
                        }
                        *d = sum.map(|v| v * (scale / g.stride as f32));
                        x += g.stride;
                    }
                    u += g.boxes;
                }
                for (d, p) in dst[u..].iter_mut().zip(&row[x..]) {
                    *d = p.map(|v| v * scale);
                }
            });
        out
    }

    pub(super) fn expand_guided(&self, src: &[Rgb], scale: f32, guides: Option<(&[Rgb], &[Rgb])>) -> Vec<Rgb> {
        if self.gaps.is_empty() {
            return match guides {
                None => self.band.expand(src, scale),
                Some(_) => self.band.expand_guided(src, scale, guides),
            };
        }
        let w = self.band.width;
        let h = src.len() / self.packed;
        let inv = scale.recip();
        let mut out = vec![[0.; 3]; w * h];
        let guides = guides.filter(|(a, n)| {
            a.len() == out.len() && n.len() == out.len() && h > 2 * RADIUS && scale.is_finite() && scale > 0.
        });
        let finish = Gap {
            start: w,
            boxes: 0,
            stride: 1,
        };
        out.par_chunks_exact_mut(w)
            .zip(src.par_chunks_exact(self.packed))
            .enumerate()
            .for_each(|(y, (dst, row))| {
                let (mut x, mut u) = (0, 0);
                for g in self.gaps.iter().chain([&finish]) {
                    let count = g.start - x;
                    for (d, p) in dst[x..g.start].iter_mut().zip(&row[u..u + count]) {
                        *d = p.map(|v| v * inv);
                    }
                    if let Some((a, n)) = guides.filter(|_| y >= RADIUS && y + RADIUS < h && count > 2 * RADIUS) {
                        let q = Along {
                            src,
                            a,
                            n,
                            row: self.packed,
                            width: w,
                        };
                        for (i, p) in dst[x..g.start].iter_mut().enumerate().take(count - RADIUS).skip(RADIUS) {
                            let peak = p[0].max(p[1]).max(p[2]);
                            if peak > 0.2 {
                                *p = q.filter(y * self.packed + u + i, y * w + x + i, peak, inv);
                            }
                        }
                    }
                    u += count;
                    x = g.start + g.boxes * g.stride;
                    // Interpolate using the actual distance between box
                    // centres, also at both native/compressed transitions.
                    for (j, d) in dst[g.start..x].iter_mut().enumerate() {
                        let stride = g.stride as f32;
                        let mut pos = (j as f32 + 0.5) / stride - 0.5;
                        let last = g.boxes as f32 - 1.;
                        if pos < 0. {
                            pos *= 2. * stride / (stride + 1.);
                        } else if pos > last {
                            pos = last + (pos - last) * (2. * stride / (stride + 1.));
                        }
                        pos = (pos + u as f32).clamp(0., (self.packed - 1) as f32);
                        let l = pos as usize;
                        let r = (l + 1).min(self.packed - 1);
                        let t = pos - l as f32;
                        *d = std::array::from_fn(|k| (row[l][k] + t * (row[r][k] - row[l][k])) * inv);
                    }
                    u += g.boxes;
                }
            });
        out
    }
}

// A straight specular ridge can be noisy along its tangent but sharp
// across it. Symmetric support preserves a linear ramp. Stop at the first
// discontinuity on either side, including an edge in the filtered colour.
const RADIUS: usize = 7;

struct Along<'a> {
    src: &'a [Rgb],
    a: &'a [Rgb],
    n: &'a [Rgb],
    row: usize,
    width: usize,
}

#[inline(always)]
fn difference(x: Rgb, y: Rgb) -> f32 {
    (x[0] - y[0]).abs().max((x[1] - y[1]).abs()).max((x[2] - y[2]).abs())
}

impl Along<'_> {
    // Reflected lettering need not have an albedo or normal boundary.
    // Preserve a relative intensity step repeated in an adjacent parallel
    // line. Reject both sides of a symmetric tap to avoid shifting edges.
    #[inline]
    fn reflected_edge(&self, c: usize, j: usize, side: usize, inv: f32) -> bool {
        let luma = |i: usize| {
            let p = self.src[i];
            p[0] + 2. * p[1] + p[2]
        };
        let jump = |x, y| {
            let a = luma(x);
            let b = luma(y);
            (a - b) / ((a + b) + 0.2 / inv)
        };
        let d = jump(c, j);
        if d.abs() < 0.02 {
            return false;
        }
        // Strong steps may have different coverage on the next line.
        // Keep a one-pixel stroke between two otherwise flat neighbours.
        let tol = (0.10 + 0.7 * d.abs().min(0.4)) * d.abs();
        let left = jump(c - side, j - side);
        let right = jump(c + side, j + side);
        (left - d).abs() <= tol
            || (right - d).abs() <= tol
            || (left.abs() < 0.002 && right.abs() < 0.002 && (jump(c - side, c + side).abs() < 0.01))
    }

    #[inline]
    fn filter(&self, c: usize, i: usize, peak: f32, inv: f32) -> Rgb {
        let center = self.src[c];
        let grad = |j| difference(self.a[i], self.a[j]) + difference(self.n[i], self.n[j]);
        let gx = grad(i - 1) + grad(i + 1);
        let gy = grad(i - self.width) + grad(i + self.width);
        let weight = ((peak - 0.2) * 5.).min(1.) * ((gx.max(gy) - 0.005) * 100.).clamp(0., 1.);
        let (dc, di) = if gx >= gy { (self.row, self.width) } else { (1, 1) };
        let valid = |j| difference(self.n[i], self.n[j]) < 0.018 && difference(self.a[i], self.a[j]) < 0.018;
        let mut residual = [0.; 3];
        let mut count = 1;
        if weight > 0. {
            for r in 1..=RADIUS {
                if !valid(i - r * di) || !valid(i + r * di) {
                    break;
                }
                let neg = self.src[c - r * dc];
                let pos = self.src[c + r * dc];
                let side = if dc == 1 { self.row } else { 1 };
                if difference(center, neg).max(difference(center, pos)) * inv >= 0.3 * (0.15 + peak)
                    || self.reflected_edge(c, c - r * dc, side, inv)
                    || self.reflected_edge(c, c + r * dc, side, inv)
                {
                    break;
                }
                for k in 0..3 {
                    residual[k] += (neg[k] - center[k]) + (pos[k] - center[k]);
                }
                count += 2;
            }
        }
        std::array::from_fn(|k| (center[k] + residual[k] * (weight / count as f32)) * inv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separated_glints_keep_all_light_and_native_taps() {
        let (w, h) = (1280, 128);
        let mut c = vec![[0.; 3]; w * h];
        let guide = c.clone();
        for row in c.chunks_mut(w) {
            row[500..780].fill([0.8; 3]);
        }
        // No corresponding normal or albedo edge on either glint.
        c[37 * w + 178] = [3.8, 0.5, 1.];
        c[71 * w + 849] = [1.6; 3];
        let select = |on| Layout::detect(w, h, 64, &c, &guide, &guide, on).unwrap();
        let one = select(false);
        let many = select(true);
        assert!(one.gaps.is_empty());
        assert!(many.packed_width() + 160 <= one.packed_width());
        assert!(many.packed_width().is_multiple_of(ALIGN));
        let packed = many.pack(&c, 0.25);
        let expanded = many.expand_guided(&packed, 0.25, Some((&guide, &guide)));
        assert_eq!(expanded.len(), c.len());
        for (i, (got, want)) in expanded.iter().zip(&c).enumerate() {
            assert_eq!(got, want, "pixel {i}");
        }
        let ramp: Vec<_> = (0..w).map(|x| [1., x as f32, 0.]).collect();
        let linear = many.expand_guided(&many.pack(&ramp, 2.), 2., None);
        for x in 32..w - 32 {
            assert_eq!(linear[x][0], 1.);
            assert!((linear[x][1] - ramp[x][1]).abs() < 0.003, "x={x}");
        }
    }

    #[test]
    fn separated_guides_protect_both_edges_and_preserve_box_energy() {
        let (w, h) = (1280, 128);
        let mut guide = vec![[0.; 3]; w * h];
        let dark = guide.clone();
        for row in guide.chunks_mut(w) {
            for x in [240, 588, 916] {
                row[x] = [1.; 3];
            }
        }
        let layout = Layout::detect(w, h, 64, &dark, &guide, &dark, true).unwrap();
        assert!(!layout.gaps.is_empty());
        let packed = layout.pack(&guide, 1.);
        assert!(layout.expand_guided(&packed, 1., None) == guide);
        let input: Vec<_> = (0..w).map(|i| [(i % 31) as f32; 3]).collect();
        let boxes = layout.pack(&input, 1.);
        let mut sum = 0f64;
        let (mut x, mut u) = (0, 0);
        for g in &layout.gaps {
            let n = g.start - x;
            sum += boxes[u..u + n].iter().map(|p| p[0] as f64).sum::<f64>();
            u += n;
            for p in &boxes[u..u + g.boxes] {
                sum += p[0] as f64 * g.stride as f64;
            }
            x = g.start + g.stride * g.boxes;
            u += g.boxes;
        }
        sum += boxes[u..].iter().map(|p| p[0] as f64).sum::<f64>();
        assert!((sum - input.iter().map(|p| p[0] as f64).sum::<f64>()).abs() < 0.002);
        assert!(Layout::detect(w, h, 64, &dark[1..], &guide, &dark, true).is_none());
    }

    #[test]
    fn tangent_filter_respects_silhouettes_seams_and_linear_ramps() {
        let band = Band {
            width: 112,
            left: 32,
            right: 32,
            step: 4,
        };
        let h = 25;
        let w = band.packed_width();
        let j = 12 * w + w / 2;
        let i = 12 * band.width + band.width / 2;
        let mut normals = vec![[0., 0., 1.]; h * band.width];
        for row in normals.chunks_exact_mut(band.width) {
            row[57..].fill([0., 1., 0.]);
        }
        let a = vec![[1.; 3]; h * band.width];
        let mut c: Vec<_> = (0..w * h).map(|x| [1. + (x / w) as f32 / 128.; 3]).collect();
        assert_eq!(band.expand(&c, 2.), band.expand_guided(&c, 2., Some((&a, &normals))));
        c[j] = [1.3; 3];
        c[j + 1] = [3.; 3];
        c[j + 8] = [1.3; 3];
        let original = band.expand(&c, 2.);
        let result = band.expand_guided(&c, 2., Some((&a, &normals)));
        assert!(result[i][0] < original[i][0] && result[i][0] > 0.54);
        assert_eq!(result[i + 1], original[i + 1]);
        assert_eq!(result[i + 8], original[i + 8]);
        normals[i - band.width] = [1., 0., 0.];
        assert_eq!(band.expand_guided(&c, 2., Some((&a, &normals)))[i], original[i]);
        assert_eq!(band.expand_guided(&c, 2., Some((&a[..i], &normals))), original);
    }
    #[test]
    fn tangent_preserves_reflected_lines_without_a_material_edge() {
        let band = Band {
            width: 112,
            left: 32,
            right: 32,
            step: 4,
        };
        let w = band.packed_width();
        let h = 25;
        let mut n = vec![[0., 0., 1.]; h * band.width];
        for row in n.chunks_exact_mut(band.width) {
            for (x, p) in row.iter_mut().enumerate() {
                p[0] = x as f32 * 0.01;
            }
        }
        let a = vec![[0.5; 3]; n.len()];
        let mut c = vec![[1.; 3]; h * w];
        c[12 * w..13 * w].fill([0.92; 3]);
        for scale in [0.02, 1., 5.] {
            assert_eq!(band.expand(&c, scale), band.expand_guided(&c, scale, Some((&a, &n))));
        }
    }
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
    fn adaptive_stride_is_aligned_and_keeps_lighting_edges() {
        let (w, h) = (1280, 128);
        let mut data = vec![[0f32; 3]; w * h];
        let guide = data.clone();
        for row in data.chunks_mut(w) {
            row[448..848].fill([0.6, 0.7, 1.]);
        }
        let select = |step| Band::detect(w, h, step, &data, &guide, &guide).unwrap();
        let b = select(16);
        assert_eq!(b.packed_width() % 16, 0);
        assert!(b.packed_width() <= select(8).packed_width());
        assert!(b.left + 32 <= 448 && b.right + 848 + 32 <= w);
        assert_eq!(b.expand(&b.pack(&data, 2.), 2.), data);
        assert!(Band::detect(w, h, 13, &data, &guide, &guide).is_none());
    }
    #[test]
    fn paired_margins_keep_asymmetric_subjects_and_never_drop_rows() {
        let (w, h) = (1280, 128);
        let guides = vec![[0.; 3]; w * h];
        for (lo, hi) in [(0, 232), (31, 331), (368, 655), (521, 811), (1095, 1280)] {
            let mut film = guides.clone();
            for row in film.chunks_mut(w) {
                row[lo..hi].fill([3., 2., 1.]);
            }
            let select = |s| Band::detect(w, h, s, &film, &guides, &guides).unwrap();
            let b = select(32);
            assert!(b.packed_width().is_multiple_of(ALIGN));
            if lo > 0 && hi < w {
                assert!(b.packed_width() <= select(16).packed_width());
            }
            assert!(b.left <= lo.saturating_sub(32) && b.right <= w.saturating_sub(hi + 32));
            assert_eq!(b.expand(&b.pack(&film, 2.), 2.), film);
            let tight = select(64);
            assert!(tight.packed_width().is_multiple_of(ALIGN));
            assert!(tight.left <= lo.saturating_sub(16) && tight.right <= w.saturating_sub(hi + 16));
            assert!([tight.left, tight.right]
                .into_iter()
                .all(|n| n == 0 || n >= 8 * tight.step));
            assert_eq!(tight.expand(&tight.pack(&film, 2.), 2.), film);
        }
    }

    #[test]
    fn low_sample_horizontal_coverage_does_not_hide_vertical_guides_or_light() {
        let (w, h) = (1280, 128);
        let dark = vec![[0.; 3]; w * h];
        let mut edge = dark.clone();
        let mut beauty = dark.clone();
        for row in beauty.chunks_mut(w) {
            row[550..730].fill([1.; 3]);
        }
        let select = |c: &[Rgb], a: &[Rgb]| Band::detect(w, h, 32, c, a, &dark).unwrap();
        let base = select(&beauty, &edge);
        for x in 0..w {
            if x % 4 < 2 {
                edge[8 * w + x] = [0.25; 3];
            }
        }
        assert_eq!(base.packed_width(), select(&beauty, &edge).packed_width());
        for y in 0..h {
            edge[y * w + 321] = [0.125; 3];
        }
        assert!(select(&beauty, &edge).left <= 320 - 32);
        edge.fill([0.; 3]);
        beauty[16 * w + 321] = [12.; 3];
        assert!(select(&beauty, &edge).left <= 320 - 32);
        for x in 814..830 {
            if x % 4 < 2 {
                edge[8 * w + x] = [1.; 3];
            }
        }
        assert!(select(&beauty, &edge).right < w - 814);
    }

    #[test]
    fn isolated_scanline_does_not_hide_vertical_or_emissive_detail() {
        let (w, h) = (1280, 128);
        let quiet = vec![[0.; 3]; w * h];
        let mut c = quiet.clone();
        for row in c.chunks_mut(w) {
            row[550..730].fill([1.; 3]);
        }
        let mut guides = quiet.clone();
        let width = |rgb: &[Rgb], g: &[Rgb], on| Band::select(w, h, 64, rgb, g, &quiet, on).unwrap().packed_width();
        let small = width(&c, &guides, 0);
        for x in 152..168 {
            if x % 4 < 2 {
                guides[8 * w + x] = [1.; 3];
            }
        }
        assert!(width(&c, &guides, 0) > small);
        assert_eq!(width(&c, &guides, 1), small);
        c[8 * w + 154] = [0.017, 0., 0.];
        assert_eq!(width(&c, &guides, 2), small);
        assert!(width(&c, &guides, 1) > small);
        c[8 * w + 154] = [0.1, 0., 0.];
        assert!(width(&c, &guides, 2) > small);
        assert!(width(&c, &guides, 1) > small);
        c[8 * w + 154] = [0.; 3];
        for row in guides.chunks_mut(w) {
            row[160] = [1.; 3];
        }
        assert!(width(&c, &guides, 1) > small);
        assert!(width(&c, &guides, 2) > small);
    }

    #[test]
    fn guide_support_rejects_risk_on_any_channel() {
        let mut v = vec![[0.007; 3]; 12 * 8];
        assert!(!guide_support(12, &v, 0, 10));
        for i in [20, 21, 32, 33] {
            v[i][2] = 0.023;
        }
        assert!(guide_support(12, &v, 0, 10));
        v.fill([0.;3]);
        v[9][1] = f32::NAN;
        assert!(guide_support(12, &v, 0, 10));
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

// Two edge-weighted five-tap passes on the packed auxiliary planes only.
// Keep fractional coverage in the normals and leave radiance untouched.
fn distance(a: Rgb, b: Rgb) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn pass(w: usize, sharp: f32, src: (&[Rgb], &[Rgb]), dst: (&mut [Rgb], &mut [Rgb]), horizontal: bool) {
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

pub(super) fn joint(w: usize, a: &mut [Rgb], n: &mut [Rgb], sharp: f32) {
    assert!(w != 0 && a.len().is_multiple_of(w) && a.len() == n.len());
    let mut ta = vec![[0.; 3]; a.len()];
    let mut tn = vec![[0.; 3]; a.len()];
    pass(w, sharp, (a, n), (&mut ta, &mut tn), true);
    pass(w, sharp, (&ta, &tn), (a, n), false);
}

#[test]
fn joint_guides_preserve_constant_regions_and_hard_boundaries() {
    let mut a = vec![[0.; 3]; 128];
    let mut n = a.clone();
    for i in 0..a.len() {
        if i % 16 < 8 {
            a[i] = [1.; 3];
            n[i] = [0., 0., 0.5];
        }
    }
    let original = (a.clone(), n.clone());
    joint(16, &mut a, &mut n, 16.);
    for (dst, src) in [(&a, &original.0), (&n, &original.1)] {
        for (x, y) in dst.iter().zip(src.iter()) {
            assert!(distance(*x, *y) < 1e-7);
        }
    }
}
