//! Zero-phase correction of small display-space edge discrepancies.
//! Only used for a slowly moving camera on static geometry, after visibility
//! tests and before encoding. Never feed a corrected frame back as history.
use rayon::prelude::*;
use std::io::Write;

#[derive(Default)]
pub(super) struct EdgeWindow {
    previous: Option<Vec<u8>>,
    center: Option<Vec<u8>>,
    repeats: usize,
    scratch: Vec<u8>,
}

impl EdgeWindow {
    pub(super) fn push(&mut self, rgba: Vec<u8>, width: usize, writer: &mut dyn Write) -> std::io::Result<()> {
        if self.center.as_ref() == Some(&rgba) {
            // Keep exact holds identical, including the final exposure.
            self.repeats += 1;
            return Ok(());
        }
        self.emit(Some(&rgba), width, writer)?;
        self.previous = self.center.replace(rgba);
        self.repeats = 1;
        Ok(())
    }

    pub(super) fn finish(self, width: usize, writer: &mut dyn Write) -> std::io::Result<()> {
        let mut window = self;
        window.emit(None, width, writer)
    }

    fn emit(&mut self, next: Option<&[u8]>, width: usize, writer: &mut dyn Write) -> std::io::Result<()> {
        let Some(m) = self.center.as_deref() else { return Ok(()) };
        let l = self.previous.as_deref().unwrap_or(m);
        let r = next.unwrap_or(m);
        self.scratch.resize(m.len(), 0);
        correct(l, m, r, width, &mut self.scratch);
        for _ in 0..self.repeats {
            writer.write_all(&self.scratch)?;
        }
        Ok(())
    }
}

fn rms(a: &[u8], b: &[u8]) -> f32 {
    if a.as_ptr() == b.as_ptr() {
        return 0.;
    }
    let s: u64 = a
        .par_chunks(16384)
        .zip(b.par_chunks(16384))
        .map(|(x, y)| {
            x.iter()
                .zip(y)
                .map(|(&v, &w)| (v as i32 - w as i32).pow(2) as u32)
                .sum::<u32>() as u64
        })
        .sum();
    ((s as f32) / (a.len() as f32 * 0.75)).sqrt()
}

fn edge(p: &[u8], i: usize, stride: usize) -> bool {
    (i..i + 3).any(|k| {
        let mut low = p[k];
        let mut high = low;
        for j in [k - stride, k + stride, k - 4, k + 4] {
            low = low.min(p[j]);
            high = high.max(p[j]);
        }
        high - low >= 7
    })
}

fn correct(l: &[u8], m: &[u8], r: &[u8], width: usize, out: &mut [u8]) {
    let stride = width * 4;
    // In a near hold a change of estimator can dominate actual motion.
    // Elsewhere rapidly taper the support as the signed first difference
    // grows. Use a single weight per RGB triplet to avoid chromatic edges.
    let activity = rms(l, m).max(rms(m, r));
    let slow = ((2.7 - activity) * 0.86).clamp(0., 1.);
    let support = 20. + slow * 30.;
    let strength = (0.65 + slow * 0.03) * (6.65 - activity).clamp(0., 1.);
    if strength == 0. {
        out.copy_from_slice(m);
        return;
    }
    let endpoint = l.as_ptr() == m.as_ptr() || m.as_ptr() == r.as_ptr();
    out.par_chunks_exact_mut(stride).enumerate().for_each(|(y, row)| {
        let start = y * stride;
        row.copy_from_slice(&m[start..start + stride]);
        if start == 0 || start + stride == m.len() {
            return;
        }
        for x in 1..width - 1 {
            let i = start + x * 4;
            let mut d = [0f32; 3];
            let mut velocity = 0.;
            let mut error = 0.;
            for k in 0..3 {
                let (a, b, c) = (l[i + k] as f32, m[i + k] as f32, r[i + k] as f32);
                d[k] = (a + c) * 0.5 - b;
                velocity += ((a - c) * 0.5).powi(2);
                error += d[k] * d[k];
            }
            // Preserve isolated pulses, linear ramps and uniform lighting.
            if error <= 0.5 || (!endpoint && velocity < 0.02 * error && error > 80.) {
                continue;
            }
            // A local step can coincide with a background edge. Avoid
            // leaking it onto the adjacent plateau, even in a near hold.
            if !endpoint && error > 80. && (l[i..i + 3] == m[i..i + 3] || r[i..i + 3] == m[i..i + 3]) {
                continue;
            }
            let cost = (error * 0.36 + velocity) / (3. * support * support);
            let weight = strength / (1. + cost * cost);
            if weight * weight * error < 0.25 || !(edge(l, i, stride) && edge(r, i, stride)) {
                continue;
            }
            for k in 0..3 {
                row[x * 4 + k] = (m[i + k] as f32 + (weight * d[k]).round_ties_even()) as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(colors: &[u8]) -> Vec<u8> {
        let mut window = EdgeWindow::default();
        let mut result = Vec::new();
        for &c in colors {
            let mut frame = [c, c, c, 255].repeat(25);
            frame[4 * 11..4 * 12].copy_from_slice(&[12, 12, 12, 255]);
            window.push(frame, 5, &mut result).unwrap();
        }
        window.finish(5, &mut result).unwrap();
        assert_eq!(result.len(), 100 * colors.len());
        assert!(result.chunks_exact(4).all(|c| c[3] == 255));
        result.chunks_exact(100).map(|s| s[4 * 12]).collect()
    }
    #[test]
    fn keep_tails_and_holds() {
        assert!(run(&[]).is_empty());
        assert_eq!(run(&[77]), [77]);
        let values = run(&[80, 84, 82, 82, 82]);
        assert_eq!(values[2..], [values[2]; 3]);
        assert!(values[1] < 84);
    }
    #[test]
    fn isolated_flash_does_not_leak_into_still_neighbors() {
        let mut dark = vec![72; 64 * 64 * 4];
        for p in dark.chunks_exact_mut(4) {
            p[3] = 255;
        }
        let mut flash = dark.clone();
        flash[4 * 129..4 * 129 + 3].fill(84);
        let mut out = dark.clone();
        correct(&dark, &dark, &flash, 64, &mut out);
        assert_eq!(out, dark);
        correct(&dark, &flash, &dark, 64, &mut out);
        assert_eq!(out, flash);
        correct(&flash, &dark, &dark, 64, &mut out);
        assert_eq!(out, dark);
    }
    #[test]
    fn preserve_flash_and_linear_interior() {
        assert_eq!(run(&[72, 72, 92, 72, 72]), [72, 72, 92, 72, 72]);
        assert_eq!(run(&[72, 84, 72])[1], 84);
        assert_eq!(run(&[72, 247, 72])[1], 247);
        assert_eq!(run(&[72, 84, 96])[1], 84);
    }
}
