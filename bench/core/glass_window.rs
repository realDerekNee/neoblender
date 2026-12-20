// Offline experiment. A centered square filter, invariant to the raster grid phase.
// Each participating pixel contributes to two log-luminance bins. In a sweep,
// enter and leave whole rows, then add/remove columns to move the window.
type Pixel = [f32; 3];
const BINS: usize = 64;

#[derive(Clone, Copy, Default)]
struct Sum([f64; 5]);

impl Sum {
    fn accumulate(&mut self, x: f64, y: f64, weight: f64, sign: f64) {
        let a = weight * x;
        let v = [weight, weight * y, a, a * x, a * a];
        for (value, s) in self.0.iter_mut().zip(v) {
            *value += s * sign;
        }
    }
    fn move_by(&mut self, x: Self, sign: f64) {
        for (value, s) in self.0.iter_mut().zip(x.0) {
            *value += s * sign;
        }
    }
    fn gain(self) -> f64 {
        let [mass, net, raw, sq, w2] = self.0;
        if net <= 1e-12 || w2 <= 1e-18 || mass < 1.0 || sq <= 0. {
            return 0.;
        }
        let energy = raw * raw;
        let support = ((energy / w2 - 2.) / 6.).clamp(0., 1.);
        let sparse = ((0.70 - energy / (mass * sq)) * 4.).clamp(0., 1.);
        (raw / net - 1.).clamp(-0.50, 0.25) * support * sparse
    }
}

#[derive(Clone, Copy)]
struct Sample {
    x: usize,
    i: usize,
    w: f64,
    a: f64,
    b: f64,
}

pub(crate) fn correct(
    raw: &[Pixel],
    normal: &[Pixel],
    film: &[Pixel],
    width: usize,
    range: f64,
    r: usize,
) -> [Vec<Pixel>; 2] {
    assert_eq!(normal.len(), raw.len());
    assert_eq!(film.len(), raw.len());
    assert!(width > 0 && film.len().is_multiple_of(width) && r > 1 && range > 0.);
    let h = raw.len() / width;
    let mean = |p: Pixel| ((p[0] + p[1] + p[2]) / 3.) as f64;
    let mut lines: Vec<Vec<Vec<Sample>>> = (0..BINS).map(|_| vec![Vec::new(); h]).collect();
    for (i, [nx, ny, nz]) in normal.iter().enumerate() {
        if !(0.0..0.01).contains(&(nx.abs() + ny.abs() + nz.abs())) {
            continue;
        }
        let (a, b) = (mean(raw[i]), mean(film[i]));
        if !(1e-5..1e12).contains(&b) || !(0.0..1e12).contains(&a) {
            continue;
        }
        let z = (b.log2() / range + 20.).clamp(0., (BINS - 2) as f64);
        for (bin, w) in [(z as usize, 1. - z.fract()), (z as usize + 1, z.fract())] {
            if w > 0. {
                lines[bin][i / width].push(Sample {
                    x: i % width,
                    i,
                    w,
                    a,
                    b,
                });
            }
        }
    }
    let mut gain = vec![1.; film.len()];
    [r, r / 2].map(|radius| {
        let mut diff = vec![0.; film.len()];
        for rows in &lines {
            if rows.iter().all(|v| v.is_empty()) {
                continue;
            }
            let mut cols = vec![Sum::default(); width];
            for y in 0..h + radius {
                if y < h {
                    for s in &rows[y] {
                        cols[s.x].accumulate(s.a, s.b * gain[s.i], s.w, 1.);
                    }
                }
                if y > radius * 2 {
                    for s in &rows[y - radius * 2 - 1] {
                        cols[s.x].accumulate(s.a, s.b * gain[s.i], s.w, -1.);
                    }
                }
                if y < radius {
                    continue;
                }
                let (mut left, mut right) = (0, 0);
                let mut total = Sum::default();
                for s in &rows[y - radius] {
                    let start = s.x.saturating_sub(radius);
                    let end = (s.x + radius + 1).min(width);
                    if start >= right {
                        total = Sum::default();
                        left = start;
                        right = start;
                    }
                    for item in &cols[left..start] {
                        total.move_by(*item, -1.);
                    }
                    for item in &cols[right..end] {
                        total.move_by(*item, 1.);
                    }
                    left = start;
                    right = end;
                    diff[s.i] += total.gain() * s.w;
                }
            }
        }
        film.iter()
            .enumerate()
            .map(|(i, p)| {
                gain[i] = (gain[i] * (1. + diff[i])).clamp(0.5, 1.25);
                p.map(|q| q * gain[i] as f32)
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_sums_match_direct_neighborhoods() {
        let (w, h) = (37, 29);
        let n = w * h;
        let raw: Vec<Pixel> = (0..n).map(|i| if i % 5 == 0 { [1.; 3] } else { [0.; 3] }).collect();
        let guide: Vec<Pixel> = (0..n).map(|i| if i % 11 == 0 { [1.; 3] } else { [0.; 3] }).collect();
        let film: Vec<Pixel> = (0..n).map(|i| [0.16 + (i % 13) as f32 / 120.; 3]).collect();
        let [once, twice] = correct(&raw, &guide, &film, w, 3., 7);
        let mut direct = film.clone();
        for (r, got) in [(7usize, once), (3usize, twice)] {
            let mut out = direct.clone();
            for i in 0..n {
                if guide[i][0] > 0. {
                    assert_eq!(got[i], film[i]);
                    continue;
                }
                let (x, y) = (i % w, i / w);
                let z = |j: usize| 20. + (film[j][0] as f64).log2() / 3.;
                let mut diff = 0.;
                for k in [z(i).floor(), z(i).ceil()] {
                    let mut sum = Sum::default();
                    for v in y.saturating_sub(r)..=(y + r).min(h - 1) {
                        for u in x.saturating_sub(r)..=(x + r).min(w - 1) {
                            let j = v * w + u;
                            if guide[j][0] > 0. {
                                continue;
                            }
                            let weight = (1. - (k - z(j)).abs()).max(0.);
                            sum.accumulate(raw[j][0] as f64, direct[j][0] as f64, weight, 1.);
                        }
                    }
                    diff += (1. - (k - z(i)).abs()) * sum.gain();
                }
                let expect = (direct[i][0] * (1. + diff as f32)).clamp(0.5 * film[i][0], 1.25 * film[i][0]);
                assert!((expect - got[i][0]).abs() < 1e-5);
                out[i] = [expect; 3];
            }
            direct = out;
        }
    }
}
