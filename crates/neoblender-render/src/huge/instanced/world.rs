//! Linear lat-long sky, followed by row and conditional column CDFs.
//! Both the light draw and the BSDF miss use the density stored in alpha.
use super::*;

pub(super) fn append(dir: &Path, size: Option<[u32; 2]>, table: &mut Vec<f32>) -> Result<[f32; 4]> {
    let Some([w, h]) = size else {
        return Ok([0.; 4]);
    };
    let count = w as usize * h as usize;
    if count == 0 || count > 8_388_608 || table.len() >= 1 << 24 {
        return Err("invalid environment size".into());
    }
    let mut input = File::open(dir.join("world.rgb")).map_err(|e| e.to_string())?;
    if input.metadata().map_err(|e| e.to_string())?.len() != (count * 12) as u64 {
        return Err("invalid environment stream".into());
    }
    let mut bytes = vec![0; count * 12];
    input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    validate_positions(&bytes)?;
    let offset = table.len();
    let power = distribution(w as usize, h as usize, &bytes, table)?;
    // The cosine-weighted BSDF already covers a smooth background.
    // Compete with analytic lights using projected, above-average
    // radiance. Keep support even for a constant non-black map.
    let mean = power / std::f32::consts::TAU / 2.;
    let mut excess = 0.;
    for (j, row) in table[offset..offset + 4 * count]
        .chunks_exact(4 * w as usize)
        .enumerate()
    {
        let theta = std::f64::consts::PI / h as f64;
        let area = std::f64::consts::TAU / w as f64 * ((j as f64 * theta).cos() - ((j + 1) as f64 * theta).cos());
        let contrast = row
            .chunks_exact(4)
            .map(|px| (px[3] * power - mean).max(0.) as f64)
            .sum::<f64>();
        excess += area * contrast;
    }
    let projected = 0.25 * (excess as f32).max(1e-4 * power);
    Ok([offset as f32, w as f32, h as f32, projected])
}

fn distribution(w: usize, h: usize, bytes: &[u8], table: &mut Vec<f32>) -> Result<f32> {
    use std::f64::consts::{PI, TAU};
    let start = table.len();
    let mut weights = Vec::with_capacity(w * h);
    table.reserve(6 * w * h + 2 * h);
    for px in bytes.chunks_exact(12) {
        let channel = |i| f32::from_le_bytes(px[i..i + 4].try_into().unwrap());
        let [r, g, b] = [channel(0), channel(4), channel(8)];
        let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.);
        table.extend([r, g, b, y]);
    }
    // Match the bilinear reconstruction, including radiance leaking across
    // a texel boundary from a small bright source. The integral of the tent
    // over the central pixel is 3/4, with 1/8 in each neighbour. Applying
    // solid angle after this separable proposal still gives an exact PDF.
    let mut horizontal = Vec::with_capacity(w * h);
    for row in table[start..].chunks_exact(4 * w) {
        let y = |x: usize| row[4 * x + 3];
        for x in 0..w {
            horizontal.push((6. * y(x) + y((x + w - 1) % w) + y((x + 1) % w)) * 0.125);
        }
    }
    let mut integral = 0.;
    let theta = PI / h as f64;
    for j in 0..h {
        let area = TAU / w as f64 * ((j as f64 * theta).cos() - ((j + 1) as f64 * theta).cos());
        for x in 0..w {
            let y = |row: usize| horizontal[row * w + x];
            let mass = (6. * y(j) + y(j.saturating_sub(1)) + y((j + 1).min(h - 1))) * 0.125 + 1e-6;
            let weight = area * f64::from(mass);
            weights.push(weight);
            integral += weight;
            table[start + 4 * (j * w + x) + 3] = mass;
        }
    }
    let power = integral as f32;
    if !power.is_finite() || power <= 0. {
        return Err("invalid environment power".into());
    }
    // Keep neighbouring samples close in direction. Flattening a shifted
    // stratum into a power-of-two alias table can repeat the same meridian
    // for the entire camera budget, even when the energy is nearly uniform.
    let rows: Vec<f64> = weights.chunks_exact(w).map(|r| r.iter().sum()).collect();
    let marginal = table.len();
    append_cdf(&rows, integral, table);
    for (j, row) in weights.chunks_exact(w).enumerate() {
        let conditional = table.len();
        append_cdf(row, rows[j], table);
        // Use the realized CDF differences, including rounding on narrow
        // high-energy features, for both NEE and BSDF-hit densities.
        let area = TAU / w as f64 * ((j as f64 * theta).cos() - ((j + 1) as f64 * theta).cos());
        let density = f64::from(probability(table, marginal, j)) / area;
        for i in 0..w {
            let p = f64::from(probability(table, conditional, i)) * density;
            table[start + 4 * (j * w + i) + 3] = p as f32;
        }
    }
    Ok(power)
}

fn probability(table: &[f32], base: usize, i: usize) -> f32 {
    table[base + 2 * i] - if i == 0 { 0. } else { table[base + 2 * (i - 1)] }
}

// For each uniform interval store the first candidate index alongside
// the upper CDF edge. The next interval bounds an exact binary search.
fn append_cdf(weights: &[f64], sum: f64, table: &mut Vec<f32>) {
    let start = table.len();
    let n = weights.len();
    let mut accum = 0.;
    for &weight in weights {
        accum += weight;
        table.extend([(accum / sum) as f32, 0.]);
    }
    table[start + 2 * (n - 1)] = 1.;
    let mut lo = 0;
    for i in 0..n {
        // Use the rounded float grid used by the sampler. Conservative
        // bounds are corrected in the kernel on non-power-of-two sizes.
        let u = i as f32 / n as f32;
        while lo + 1 < n && table[start + 2 * lo] <= u {
            lo += 1;
        }
        table[start + 2 * i + 1] = lo as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bright_source_proposal_wraps_in_longitude_only() {
        let mut pixels = [0_f32; 48];
        pixels[..3].fill(1e6);
        let bytes: Vec<_> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut table = Vec::new();
        distribution(4, 4, &bytes, &mut table).unwrap();
        let pdf = |x: usize, y: usize| table[4 * (y * 4 + x) + 3];
        assert!(pdf(0, 0) > pdf(1, 0));
        assert!((pdf(3, 0) - pdf(1, 0)).abs() < 1e-6);
        assert!(pdf(3, 1) > 0.001);
        assert!(pdf(0, 3) < 1e-8);
        assert_eq!(table[4 * 3], 0.);
    }

    #[test]
    fn conditional_mass_matches_spherical_pdf() {
        let mut table = vec![17.; 5];
        let pixels = [9_f32, 0., 1., 3., 4., 2.];
        let bytes: Vec<_> = pixels.iter().flat_map(|&p| [p; 3]).flat_map(f32::to_le_bytes).collect();
        distribution(2, 3, &bytes, &mut table).unwrap();
        for i in 0..6 {
            let p = probability(&table, 29, i / 2) * probability(&table, 35 + (i / 2) * 4, i % 2);
            let area = std::f32::consts::PI * if i / 2 == 1 { 1. } else { 0.5 };
            let texel = &table[5 + 4 * i..];
            assert_eq!(texel[0], pixels[i]);
            assert!((texel[3] * area - p).abs() < 1e-6);
        }
    }

    #[test]
    fn lookup_bounds_cover_plateaus_and_narrow_peaks() {
        let mut table = Vec::new();
        let weights = [0., 1., 0., 99., 0., 0., 2., 1.];
        append_cdf(&weights, weights.iter().sum(), &mut table);
        let n = weights.len();
        for sample in 0..4096 {
            let u = sample as f32 / 4096.;
            let bin = (u * n as f32) as usize;
            let lo = table[2 * bin + 1] as usize;
            let hi = if bin + 1 == n {
                n - 1
            } else {
                table[2 * bin + 3] as usize
            };
            let k = (0..n).find(|i| table[2 * i] > u).unwrap();
            assert!((lo..=hi).contains(&k));
            assert!(probability(&table, 0, k) > 0.);
        }
    }
}
