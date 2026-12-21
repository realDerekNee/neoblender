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
    Ok([offset as f32, w as f32, h as f32, power])
}

fn distribution(w: usize, h: usize, bytes: &[u8], table: &mut Vec<f32>) -> Result<f32> {
    use std::f64::consts::{PI, TAU};
    let start = table.len();
    let mut weights = Vec::with_capacity(w * h);
    table.reserve(6 * w * h);
    let mut integral = 0.;
    for (j, row) in bytes.chunks_exact(12 * w).enumerate() {
        let theta = PI / h as f64;
        let area = TAU / w as f64 * ((j as f64 * theta).cos() - ((j + 1) as f64 * theta).cos());
        for px in row.chunks_exact(12) {
            let channel = |i| f32::from_le_bytes(px[i..i + 4].try_into().unwrap());
            let [r, g, b] = [channel(0), channel(4), channel(8)];
            let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.) + 1e-6;
            let weight = area * f64::from(y);
            weights.push(weight as f32);
            integral += weight;
            table.extend([r, g, b, y]);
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
