//! Camera work allocation only. No reference, previous frame or scene metadata.
use super::*;

pub(super) fn threshold() -> Result<Option<f32>> {
    let Ok(text) = std::env::var("NB_INSTANCED_NOISE") else {
        return Ok(None);
    };
    let value = text.parse::<f32>().map_err(|_| "invalid noise target")?;
    if !value.is_finite() || !(1.0e-6..=1.0).contains(&value) {
        return Err("invalid noise target".into());
    }
    Ok(Some(value))
}

pub(super) fn tile_count(w: u32, h: u32) -> usize {
    (w.div_ceil(8) * h.div_ceil(8)) as usize
}

pub(super) fn pilot(group: u32) -> u32 {
    4u32.div_ceil(group) * group
}

pub(super) fn summarize(w: u32, h: u32, cap: u32, group: u32, budgets: &[u32]) -> Result<(u32, Value)> {
    let stride = w.div_ceil(8);
    if budgets.len() != tile_count(w, h) {
        return Err("invalid sample map size".into());
    }
    let mut histogram = vec![0u32; cap as usize + 1];
    let mut work = 0u64;
    let mut peak = 0;
    let mut least = cap;
    for (i, &n) in budgets.iter().enumerate() {
        if n < pilot(group).min(cap) || n > cap || n % group != 0 {
            return Err("uninitialized or invalid sample budget".into());
        }
        let x = i as u32 % stride;
        let y = i as u32 / stride;
        let area = (w - 8 * x).min(8) * (h - 8 * y).min(8);
        histogram[n as usize] += area;
        work += u64::from(n) * u64::from(area);
        peak = peak.max(n);
        least = least.min(n);
    }
    Ok((
        peak,
        json!({"min":least, "max":peak, "mean":work as f64 / f64::from(w*h), "histogram":histogram}),
    ))
}

/// Blend a bounded part of the measured color back into the guided estimate.
/// OIDN has no per-pixel sample-count input. Give dense regions more trust,
/// but suppress outliers relative to local signal with one weight for RGB.
/// This acts on Combined only. The noisy film, guides and AO are read-only.
pub(super) fn retain_detail(width: usize, budgets: &[u32], noisy: &[[f32; 3]], clean: &mut [[f32; 3]]) {
    let stride = width.div_ceil(8);
    for (y, (raw, row)) in noisy.chunks_exact(width).zip(clean.chunks_exact_mut(width)).enumerate() {
        let tile_row = &budgets[(y / 8) * stride..];
        for ((&n, input), output) in tile_row.iter().zip(raw.chunks(8)).zip(row.chunks_mut(8)) {
            // Smoothly approach a half blend. The two estimates are correlated,
            // so never replace the guided image with a high-sample raw tile.
            let confidence = n as f32 / (n as f32 + 32.);
            let trust = (confidence * confidence).min(0.5);
            for (measured, estimate) in input.iter().zip(output) {
                let [r, g, b] = *estimate;
                let (dr, dg, db) = (measured[0] - r, measured[1] - g, measured[2] - b);
                let signal = r * r + g * g + b * b;
                let residual = dr * dr + dg * dg + db * db;
                if !signal.is_finite() || !residual.is_finite() {
                    continue;
                }
                let weight = trust * signal / (signal + residual + 1.0e-20);
                *estimate = [r + weight * dr, g + weight * dg, b + weight * db];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detail_follows_actual_counts_including_partial_tiles() {
        let noisy = [[2., 1., 0.]; 81];
        let mut a = [[1., 0.5, 0.]; 81];
        let mut b = [[3., 1.5, 0.]; 81];
        retain_detail(9, &[4, 8, 32, 64], &noisy, &mut a);
        retain_detail(9, &[4, 8, 32, 64], &[[6., 3., 0.]; 81], &mut b);
        assert!(a[0][0] > 1. && a[0][0] < a[8][0] && a[8][0] < a[72][0] && a[72][0] < a[80][0]);
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x[0], 2. * x[1]);
            assert!((3. * x[0] - y[0]).abs() < 1e-6);
        }
        let mut edge = [[1., 1., 1.]; 2];
        retain_detail(2, &[64], &[[1., 1., 1.], [1.0e6, 1., 1.]], &mut edge);
        assert_eq!(edge[0], [1., 1., 1.]);
        assert!(edge[1][0] < 1.00001);
    }

    #[test]
    fn partial_tiles_are_weighted_by_area() {
        let (peak, stats) = summarize(10, 9, 32, 4, &[4, 8, 12, 32]).unwrap();
        assert_eq!(peak, 32);
        assert_eq!(stats["histogram"][4], 64);
        assert_eq!(stats["histogram"][32], 2);
        assert_eq!(stats["mean"], 544.0 / 90.0);
        assert!(summarize(10, 9, 32, 4, &[4, 8, 12]).is_err());
        for n in [0, 2, 5, 36] {
            assert!(summarize(5, 5, 32, 4, &[n]).is_err());
        }
    }
}
