//! Linear lat-long sky, followed by row and conditional column CDFs.
//! Both the light draw and the BSDF miss use the density stored in alpha.
use super::*;

pub(super) fn append(dir: &Path, size: Option<[u32; 2]>, bsdf_only: bool, table: &mut Vec<f32>) -> Result<[f32; 4]> {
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
    if bsdf_only {
        // Cycles World Sampling = None. Keep the bilinear radiance, but
        // give draw_lamp no mass and a BSDF miss no competing density.
        append_texels(&bytes, table, false);
        return Ok([offset as f32, w as f32, h as f32, 0.]);
    }
    let power = distribution(w as usize, h as usize, &bytes, table)?;
    // The cosine-weighted BSDF already covers a smooth background.
    // Compete with analytic lights using projected, above-average
    // radiance. Keep support even for a constant non-black map.
    let projected = projected_power(&table[offset..offset + 4 * count], w as usize, h as usize, power);
    Ok([offset as f32, w as f32, h as f32, projected])
}

fn luminance(r: f32, g: f32, b: f32) -> f32 {
    (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.)
}

fn projected_power(pixels: &[f32], w: usize, h: usize, power: f32) -> f32 {
    // Alpha is the joint density in longitude and colatitude, including
    // the latitude Jacobian. Use RGB for the radiance contrast so the row
    // solid angle is applied exactly once, even for near-polar emitters.
    let mean = power / std::f32::consts::TAU / 2.;
    let mut excess = 0.;
    for (j, row) in pixels.chunks_exact(4 * w).enumerate() {
        let theta = std::f64::consts::PI / h as f64;
        let area = std::f64::consts::TAU / w as f64 * ((j as f64 * theta).cos() - ((j + 1) as f64 * theta).cos());
        let contrast = row
            .chunks_exact(4)
            .map(|px| (luminance(px[0], px[1], px[2]) - mean).max(0.) as f64)
            .sum::<f64>();
        excess += area * contrast;
    }
    0.25 * (excess as f32).max(1e-4 * power)
}

fn append_texels(bytes: &[u8], table: &mut Vec<f32>, sampled: bool) {
    let pixels = bytes.chunks_exact(12);
    table.reserve(4 * pixels.len());
    for px in pixels {
        let channel = |i| f32::from_le_bytes(px[i..i + 4].try_into().unwrap());
        let [r, g, b] = [channel(0), channel(4), channel(8)];
        let y = if sampled { luminance(r, g, b) } else { 0. };
        table.extend([r, g, b, y]);
    }
}

fn distribution(w: usize, h: usize, bytes: &[u8], table: &mut Vec<f32>) -> Result<f32> {
    use std::f64::consts::{PI, TAU};
    let start = table.len();
    let mut weights = Vec::with_capacity(w * h);
    table.reserve(6 * w * h + 2 * h);
    append_texels(bytes, table, true);
    // Select the centre of a separable tent. Drawing within that tent
    // reconstructs the same bilinear footprint as the radiance lookup.
    // An isolated emitter thus stays represented even across a seam.
    let mut integral = 0.;
    let theta = PI / h as f64;
    for j in 0..h {
        let area = TAU / w as f64 * ((j as f64 * theta).cos() - ((j + 1) as f64 * theta).cos());
        for x in 0..w {
            let mass = table[start + 4 * (j * w + x) + 3] + 1e-6;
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
        // Alpha stores density per radian squared. Interpolate it just
        // like RGB and divide by sin(theta) at the actual ray direction.
        let density = f64::from(probability(table, marginal, j)) * (w * h) as f64 / (TAU * PI);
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

    // Shader reference in texel coordinates, including longitude wrapping
    // and the folded half-tent at the north and south poles.
    fn interpolated(table: &[f32], w: usize, h: usize, x: f64, y: f64) -> f64 {
        let (u, v) = (x - 0.5, y - 0.5);
        let mut value = 0.;
        for j in [v.floor(), v.floor() + 1.] {
            for i in [u.floor(), u.floor() + 1.] {
                let col = i.rem_euclid(w as f64) as usize;
                let row = j.clamp(0., h as f64 - 1.) as usize;
                let alpha = table[4 * (row * w + col) + 3];
                value += f64::from(alpha) * (1. - (u - i).abs()) * (1. - (v - j).abs());
            }
        }
        value
    }

    #[test]
    fn unsampled_world_retains_hdr_colors_without_a_competing_pdf() {
        let bytes: Vec<_> = [0.5f32, 0., 12., 1., 4., 0.2]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut table = vec![42.];
        append_texels(&bytes, &mut table, false);
        assert_eq!(table, [42., 0.5, 0., 12., 0., 1., 4., 0.2, 0.]);
    }

    #[test]
    fn projected_sky_contrast_counts_solid_angle_once() {
        use std::f64::consts::{PI, TAU};
        let (w, h) = (8_usize, 8_usize);
        for row in [0, 3, 7] {
            let mut rgb = vec![0_f32; 3 * w * h];
            let start = 3 * w * row;
            rgb[start..start + 3].fill(10.);
            let bytes: Vec<_> = rgb.into_iter().flat_map(f32::to_le_bytes).collect();
            let mut table = Vec::new();
            let power = distribution(w, h, &bytes, &mut table).unwrap();
            let theta = PI / h as f64;
            let area = TAU / w as f64 * ((row as f64 * theta).cos() - ((row + 1) as f64 * theta).cos());
            let expected = 0.25 * area * (10. - f64::from(power) / (4. * PI));
            let got = projected_power(&table[..w * h * 4], w, h, power);
            assert!((f64::from(got) - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn bright_source_proposal_wraps_in_longitude_only() {
        let mut pixels = [0_f32; 48];
        pixels[..3].fill(1e6);
        let bytes: Vec<_> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut table = Vec::new();
        distribution(4, 4, &bytes, &mut table).unwrap();
        let pdf = |x, y| interpolated(&table, 4, 4, x, y);
        let peak = pdf(0.5, 0.5);
        assert!(peak > 0.1);
        assert!((pdf(0.5, 0.) - peak).abs() < 1e-6);
        assert!((pdf(3.75, 0.75) - peak * 0.25 * 0.75).abs() < 1e-6);
        assert!((pdf(0., 1.) - peak * 0.25).abs() < 1e-6);
        assert!(pdf(0.5, 3.75) < 1e-8);
        assert_eq!(table[4 * 3], 0.);
    }

    #[test]
    fn conditional_mass_matches_interpolated_spherical_pdf() {
        let mut table = vec![17.; 5];
        let pixels = [9_f32, 0., 1., 3., 4., 2.];
        let bytes: Vec<_> = pixels.iter().flat_map(|&p| [p; 3]).flat_map(f32::to_le_bytes).collect();
        distribution(2, 3, &bytes, &mut table).unwrap();
        let area = std::f64::consts::PI * std::f64::consts::TAU / 6.;
        for i in 0..6 {
            let p = probability(&table, 29, i / 2) * probability(&table, 35 + (i / 2) * 4, i % 2);
            let texel = &table[5 + 4 * i..];
            assert_eq!(texel[0], pixels[i]);
            assert!((f64::from(texel[3]) * area - f64::from(p)).abs() < 1e-6);
        }
        // Midpoints of half-texels integrate each linear piece exactly.
        let mut mass = 0.;
        for j in 0..6 {
            let y = (j as f64 + 0.5) / 2.;
            let jacobian = (y * std::f64::consts::PI / 3.).sin();
            for i in 0..4 {
                let x = (i as f64 + 0.5) / 2.;
                let solid_angle_pdf = interpolated(&table[5..], 2, 3, x, y) / jacobian;
                mass += solid_angle_pdf * jacobian * area * 0.25;
            }
        }
        assert!((mass - 1.).abs() < 1e-6);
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
