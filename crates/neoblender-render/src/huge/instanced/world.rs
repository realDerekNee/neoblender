//! Linear lat-long sky, followed by a discrete solid-angle alias table.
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
    table.reserve(6 * w * h);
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
            weights.push(weight as f32);
            integral += weight;
            table[start + 4 * (j * w + x) + 3] = mass;
        }
    }
    let power = integral as f32;
    if !power.is_finite() || power <= 0. {
        return Err("invalid environment power".into());
    }
    for px in table[start..].chunks_exact_mut(4) {
        px[3] /= power;
    }
    for a in crate::envmap::build_alias_table(&weights) {
        table.extend([a.prob, a.alias as f32]);
    }
    Ok(power)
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
        assert_eq!(pdf(3, 0), pdf(1, 0));
        assert!(pdf(3, 1) > 0.001);
        assert!(pdf(0, 3) < 1e-8);
        assert_eq!(table[4 * 3], 0.);
    }

    #[test]
    fn alias_mass_matches_spherical_pdf() {
        let mut table = vec![17.; 5];
        let pixels = [9_f32, 0., 1., 3., 4., 2.];
        let bytes: Vec<_> = pixels.iter().flat_map(|&p| [p; 3]).flat_map(f32::to_le_bytes).collect();
        distribution(2, 3, &bytes, &mut table).unwrap();
        let mut probability = [0.; 6];
        for (i, pair) in table[5 + 24..].chunks_exact(2).enumerate() {
            probability[i] += pair[0] / 6.;
            probability[pair[1] as usize] += (1. - pair[0]) / 6.;
        }
        for (i, &p) in probability.iter().enumerate() {
            let area = std::f32::consts::PI * if i / 2 == 1 { 1. } else { 0.5 };
            let texel = &table[5 + 4 * i..];
            assert_eq!(texel[0], pixels[i]);
            assert!((texel[3] * area - p).abs() < 1e-6);
        }
    }
}
