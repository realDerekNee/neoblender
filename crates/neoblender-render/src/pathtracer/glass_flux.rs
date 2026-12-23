//! Estimate the local DC component of sparse emitter paths from the
//! *unfiltered* film. OIDN still supplies chromaticity and fine detail.
//! This is a bounded denoising heuristic, not an unbiased estimator.
//! Only the integrated HDR guide uses an absent receiver normal for sky
//! and terminal emission. Do not use on guides for the first surface.

type Pixel = [f32; 3];
const COARSE: usize = 16;
const COMPACT: usize = 12;
const BINS: usize = 18; // three stops per bin, endpoints saturated

#[derive(Clone, Copy, Default)]
struct Node {
    mass: f32,
    net: f32,
    raw: f32,
    square: f32,
    weighted_square: f32,
}

impl Node {
    #[inline]
    fn add(&mut self, w: f32, x: f32, y: f32) {
        self.mass += w;
        self.net += w * y;
        let energy = w * x;
        self.raw += energy;
        self.square += energy * x;
        self.weighted_square += energy * energy;
    }

    fn delta(self) -> f32 {
        if self.net <= 1e-12 || self.weighted_square <= 1e-18 {
            return 0.;
        }
        // Reject isolated hot samples (effective count <= 2) and dense
        // fields of near-uniform radiance. Both gates have a soft ramp.
        let e = self.raw * self.raw;
        let support = (e / self.weighted_square - 2.) / 6.;
        let sparsity = (0.70 - e / (self.mass * self.square)) * 4.;
        let delta = (self.raw / self.net - 1.).clamp(-0.50, 0.25);
        delta * support.clamp(0., 1.) * sparsity.clamp(0., 1.)
    }
}

#[derive(Clone, Copy)]
struct Footprint {
    index: usize,
    u: f32,
    v: f32,
    t: f32,
}

impl Footprint {
    #[inline(always)]
    fn visit(self, stride: usize, mut f: impl FnMut(usize, f32)) {
        let Self { index, u, v, t } = self;
        for (i, w) in [
            (index, (1. - v) * (1. - u)),
            (index + BINS, (1. - v) * u),
            (index + stride, v * (1. - u)),
            (index + stride + BINS, v * u),
        ] {
            f(i, w * (1. - t));
            f(i + 1, w * t);
        }
    }
}

struct Sample {
    index: u32,
    z: f32,
    x: f32,
    y: f32,
    scale: f32,
}

struct Grid {
    width: usize,
    pitch: usize,
    stride: usize,
    nodes: Vec<Node>,
    delta: Vec<f32>,
}

impl Grid {
    fn new(width: usize, height: usize, pitch: usize) -> Option<Self> {
        let stride = (width / pitch + 2) * BINS;
        let size = (height / pitch + 2).checked_mul(stride)?;
        if size > 4_000_000 {
            return None;
        }
        Some(Self {
            width,
            pitch,
            stride,
            nodes: vec![Node::default(); size],
            delta: Vec::new(),
        })
    }

    #[inline]
    fn footprint(&self, sample: &Sample) -> Footprint {
        let col = sample.index as usize % self.width;
        let row = sample.index as usize / self.width;
        Footprint {
            index: row / self.pitch * self.stride + col / self.pitch * BINS + sample.z as usize,
            u: (col % self.pitch) as f32 / self.pitch as f32,
            v: (row % self.pitch) as f32 / self.pitch as f32,
            t: sample.z.fract(),
        }
    }

    #[inline]
    fn add(&mut self, sample: &Sample) {
        let cell = self.footprint(sample);
        let y = sample.y * sample.scale;
        cell.visit(self.stride, |j, w| self.nodes[j].add(w, sample.x, y));
    }

    fn solve(&mut self) {
        self.delta = std::mem::take(&mut self.nodes).into_iter().map(Node::delta).collect();
    }

    #[inline]
    fn interpolate(&self, sample: &Sample) -> f32 {
        let mut d = 0.;
        self.footprint(sample).visit(self.stride, |j, w| d += w * self.delta[j]);
        d
    }
}

pub(super) fn correct(raw: &[Pixel], normal: &[Pixel], film: &mut [Pixel], width: usize) -> usize {
    update::<COARSE>(raw, normal, film, width)
}

// Narrow the footprint and apply the full fine-grid residual, still
// rejecting isolated events and clamping the total gain in [0.5,1.25].
pub(super) fn compact(raw: &[Pixel], normal: &[Pixel], film: &mut [Pixel], width: usize) -> usize {
    update::<COMPACT>(raw, normal, film, width)
}

fn update<const PITCH: usize>(raw: &[Pixel], normal: &[Pixel], film: &mut [Pixel], width: usize) -> usize {
    if raw.is_empty()
        || width == 0
        || raw.len() != film.len()
        || raw.len() != normal.len()
        || !film.len().is_multiple_of(width)
    {
        return 0;
    }
    // Store one compact record per eligible pixel. The range coordinate
    // always comes from the original prediction, including on the fine grid.
    if film.len() > 4096 * 2160 {
        return 0;
    }
    let Some(mut coarse) = Grid::new(width, film.len() / width, PITCH) else {
        return 0;
    };
    let Some(mut fine) = Grid::new(width, film.len() / width, PITCH / 2) else {
        return 0;
    };
    let mut selected = Vec::new();
    for (i, p) in film.iter().enumerate() {
        let [nx, ny, nz] = normal[i];
        let q = nx.abs() + ny.abs() + nz.abs();
        if !(0.0..0.01).contains(&q) {
            continue;
        }
        let [r, g, b] = raw[i];
        let x = (r + g + b) / 3.;
        let y = (p[0] + p[1] + p[2]) / 3.;
        if !(1e-5..1e12).contains(&y) || !(0.0..1e12).contains(&x) {
            continue;
        }
        // Use the network prediction for range distance. Choosing bins
        // from noisy radiance would preferentially drop rare bright paths.
        let z = (y.log2() / 3. + 6.).clamp(0., (BINS - 2) as f32);
        let sample = Sample {
            index: i as u32,
            z,
            x,
            y,
            scale: 1.,
        };
        coarse.add(&sample);
        selected.push(sample);
    }
    if selected.is_empty() {
        return 0;
    }
    coarse.solve();
    for sample in &mut selected {
        sample.scale += coarse.interpolate(sample);
        fine.add(sample);
    }
    fine.solve();
    let mut changed = 0;
    for sample in selected {
        let rate = if PITCH == COMPACT { 1. } else { 0.5 };
        let gain = (sample.scale * (1. + rate * fine.interpolate(&sample))).clamp(0.5, 1.25);
        if gain != 1. && gain.is_finite() {
            for c in &mut film[sample.index as usize] {
                *c *= gain;
            }
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_is_bounded_hue_preserving_and_dark_safe() {
        for (w, h) in [(1, 1), (13, 14), (63, 63), (61, 24)] {
            let len = w * h;
            let mut inputs = vec![[0.; 3]; len];
            let normals = inputs.clone();
            let mut film = vec![[0.25, 0.125, 0.0625]; len];
            inputs[len / 2] = [18.; 3];
            assert_eq!(compact(&inputs, &normals, &mut film, w), 0);
            for (i, p) in inputs.iter_mut().enumerate() {
                if i % 5 == 0 {
                    *p = [0.1; 3];
                }
            }
            compact(&inputs, &normals, &mut film, w);
            assert!(film
                .iter()
                .all(|p| (0.125..=0.3125).contains(&p[0]) && p[0] == 2. * p[1] && p[0] == 4. * p[2]));
        }
    }

    #[test]
    fn flat_single_and_unlit_fields_do_not_change() {
        for (w, h) in [(1, 1), (63, 63), (25, 11), (61, 24)] {
            let n = w * h;
            for mut src in [vec![[0.; 3]; n], vec![[0.1; 3]; n]] {
                let mut film = vec![[0.4; 3]; n];
                if src[0][0] == 0. {
                    src[n / 2] = [2000.; 3];
                }
                assert_eq!(correct(&src, &vec![[0.; 3]; n], &mut film, w), 0);
                assert!(film.iter().all(|p| p == &[0.4; 3]));
            }
        }
    }

    #[test]
    fn sparse_energy_preserves_hue_and_excludes_receivers_and_edges() {
        let n = 64 * 47;
        let mut film = vec![[0.25, 0.125, 0.0625]; n];
        let mut raw = vec![[0.; 3]; n];
        let mut normal = raw.clone();
        for i in 0..n {
            if i % 64 >= 48 {
                film[i] = [10.; 3];
                raw[i] = film[i];
            } else if i % 4 == 0 {
                raw[i] = film[i].map(|c| c * 3.2);
            }
            if i / 64 >= 36 {
                normal[i] = [0., 0., 1.];
            }
        }
        assert!(correct(&raw, &normal, &mut film, 64) > 1500);
        assert_eq!(film[36 * 64 + 3][0], 0.25);
        assert!((film[24][0] - 0.20).abs() < 0.002, "{}", film[24][0]);
        assert!(film.iter().all(|p| p[0] == 10. || p[0] == p[2] * 4.));
        assert_eq!(correct(&raw[..20], &normal, &mut film, 64), 0);
    }
}
