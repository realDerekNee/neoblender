//! Equirectangular environment map shared by the path tracer and the `.blend` export.
//!
//! HyperBlend's analytic studio/sky presets are baked into one lat-long radiance image. The path tracer
//! evaluates and importance-samples that image; the Blender bridge packs the very same pixels into the
//! `.blend` as an Environment Texture, so both renderers see an identical world.
//! Mapping follows Cycles: u = 0.5 - atan2(y, x) / 2pi, v = 1 - acos(z) / pi (v = 1 is +Z, image top).

use crate::procedural::eval_environment;
use hb_ir::{EnvPreset, Environment, Vec3};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::io::Write;
use std::path::Path;

pub struct EnvMap {
    pub width: usize,
    pub height: usize,
    /// Row 0 = top (+Z). Radiance before `strength`.
    pub pixels: Vec<[f32; 3]>,
    pub strength: f32,
    /// Solid colour (no texture) when the preset is `Solid`.
    pub solid: Option<[f32; 3]>,
    pub(crate) marginal_cdf: Vec<f32>,    // len h+1
    pub(crate) conditional_cdf: Vec<f32>, // h * (w+1)
    row_weight: Vec<f32>,                 // integral per row (unnormalised)
    pub(crate) total: f32,
}

pub const DEFAULT_ENV_W: usize = 1024;
pub const DEFAULT_ENV_H: usize = 512;

#[inline]
pub fn dir_to_uv(d: [f32; 3]) -> (f32, f32) {
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
    let u = 0.5 - d[1].atan2(d[0]) / TAU;
    let v = 1.0 - (d[2] / len).clamp(-1.0, 1.0).acos() / PI;
    (u - u.floor(), v)
}

#[inline]
pub fn uv_to_dir(u: f32, v: f32) -> [f32; 3] {
    let phi = (0.5 - u) * TAU;
    let theta = (1.0 - v) * PI;
    let st = theta.sin();
    [st * phi.cos(), st * phi.sin(), theta.cos()]
}

impl EnvMap {
    /// Bake (or load) the environment for `env`.
    pub fn from_environment(env: &Environment) -> Self {
        Self::from_environment_sized(env, DEFAULT_ENV_W, DEFAULT_ENV_H)
    }

    pub fn from_environment_sized(env: &Environment, w: usize, h: usize) -> Self {
        let strength = env.strength.max(0.0);
        if env.preset == EnvPreset::Solid && env.hdri_path.is_none() {
            return Self::finish(1, 1, vec![env.bg_color], strength, Some(env.bg_color));
        }
        if let Some(p) = &env.hdri_path {
            if let Ok((iw, ih, px)) = read_hdr(Path::new(p)) {
                return Self::finish(iw, ih, px, strength, None);
            }
        }
        if let Some(cached) = Self::load_cached_preset(env.preset, w, h, strength) {
            return cached;
        }
        let mut unit = env.clone();
        unit.strength = 1.0;
        let mut px = vec![[0.0f32; 3]; w * h];
        px.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            for (i, o) in row.iter_mut().enumerate() {
                let d = uv_to_dir((i as f32 + 0.5) / w as f32, 1.0 - (j as f32 + 0.5) / h as f32);
                *o = eval_environment(&unit, Vec3::new(d[0] as f64, d[1] as f64, d[2] as f64));
            }
        });
        let map = Self::finish(w, h, px, strength, None);
        Self::save_cached_preset(env.preset, &map);
        map
    }

    fn preset_cache_path(preset: EnvPreset, w: usize, h: usize) -> Option<std::path::PathBuf> {
        let home = std::env::var("HOME").ok()?;
        Some(std::path::Path::new(&home).join(format!(".cache/hyperblend/env_{preset:?}_{w}x{h}_v1.bin")))
    }

    fn load_cached_preset(preset: EnvPreset, w: usize, h: usize, strength: f32) -> Option<Self> {
        let path = Self::preset_cache_path(preset, w, h)?;
        let bytes = std::fs::read(&path).ok()?;
        let n_px = w * h * 3;
        let n_marg = h + 1;
        let n_cond = h * (w + 1);
        let expected = (1 + n_px + n_marg + n_cond) * 4;
        if bytes.len() != expected {
            return None;
        }
        let mut off = 0usize;
        let rd_f32 = |o: &mut usize| -> f32 {
            let v = f32::from_le_bytes([bytes[*o], bytes[*o + 1], bytes[*o + 2], bytes[*o + 3]]);
            *o += 4;
            v
        };
        let total = rd_f32(&mut off);
        let mut pixels = Vec::with_capacity(w * h);
        for _ in 0..w * h {
            pixels.push([rd_f32(&mut off), rd_f32(&mut off), rd_f32(&mut off)]);
        }
        let mut marginal_cdf = Vec::with_capacity(n_marg);
        for _ in 0..n_marg {
            marginal_cdf.push(rd_f32(&mut off));
        }
        let mut conditional_cdf = Vec::with_capacity(n_cond);
        for _ in 0..n_cond {
            conditional_cdf.push(rd_f32(&mut off));
        }
        Some(Self {
            width: w,
            height: h,
            pixels,
            strength,
            solid: None,
            marginal_cdf,
            conditional_cdf,
            row_weight: Vec::new(),
            total,
        })
    }

    fn save_cached_preset(preset: EnvPreset, map: &Self) {
        let Some(path) = Self::preset_cache_path(preset, map.width, map.height) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let n = 1 + map.pixels.len() * 3 + map.marginal_cdf.len() + map.conditional_cdf.len();
        let mut bytes = Vec::with_capacity(n * 4);
        bytes.extend_from_slice(&map.total.to_le_bytes());
        for p in &map.pixels {
            bytes.extend_from_slice(&p[0].to_le_bytes());
            bytes.extend_from_slice(&p[1].to_le_bytes());
            bytes.extend_from_slice(&p[2].to_le_bytes());
        }
        for &v in &map.marginal_cdf {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &map.conditional_cdf {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }

    fn finish(w: usize, h: usize, pixels: Vec<[f32; 3]>, strength: f32, solid: Option<[f32; 3]>) -> Self {
        let mut conditional_cdf = vec![0.0f32; h * (w + 1)];
        let mut row_weight = vec![0.0f32; h];
        for j in 0..h {
            let theta = (j as f32 + 0.5) / h as f32 * PI;
            let st = theta.sin();
            let base = j * (w + 1);
            let mut acc = 0.0f32;
            for i in 0..w {
                let c = pixels[j * w + i];
                let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0);
                acc += (lum + 1e-6) * st;
                conditional_cdf[base + i + 1] = acc;
            }
            row_weight[j] = acc;
            if acc > 0.0 {
                for i in 1..=w {
                    conditional_cdf[base + i] /= acc;
                }
            }
        }
        let mut marginal_cdf = vec![0.0f32; h + 1];
        let mut acc = 0.0f32;
        for j in 0..h {
            acc += row_weight[j];
            marginal_cdf[j + 1] = acc;
        }
        let total = acc;
        if total > 0.0 {
            for j in 1..=h {
                marginal_cdf[j] /= total;
            }
        }
        Self {
            width: w,
            height: h,
            pixels,
            strength,
            solid,
            marginal_cdf,
            conditional_cdf,
            row_weight,
            total,
        }
    }

    #[inline]
    pub fn is_black(&self) -> bool {
        self.strength <= 0.0 || self.total <= 0.0
    }

    #[inline]
    fn texel(&self, i: isize, j: isize) -> [f32; 3] {
        let w = self.width as isize;
        let h = self.height as isize;
        let ii = i.rem_euclid(w) as usize;
        let jj = j.clamp(0, h - 1) as usize;
        self.pixels[jj * self.width + ii]
    }

    /// Radiance (including strength) arriving from world direction `d`. Bilinear like Cycles "Linear".
    #[inline]
    pub fn eval(&self, d: [f32; 3]) -> [f32; 3] {
        if let Some(c) = self.solid {
            return [c[0] * self.strength, c[1] * self.strength, c[2] * self.strength];
        }
        let (u, v) = dir_to_uv(d);
        let x = u * self.width as f32 - 0.5;
        let y = (1.0 - v) * self.height as f32 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let (i0, j0) = (x0 as isize, y0 as isize);
        let a = self.texel(i0, j0);
        let b = self.texel(i0 + 1, j0);
        let c = self.texel(i0, j0 + 1);
        let e = self.texel(i0 + 1, j0 + 1);
        let s = self.strength;
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bot = c[k] + (e[k] - c[k]) * fx;
            out[k] = (top + (bot - top) * fy) * s;
        }
        out
    }

    #[inline]
    fn find(cdf: &[f32], u: f32) -> usize {
        // largest i with cdf[i] <= u, within [0, len-2]
        let n = cdf.len() - 1;
        let mut lo = 0usize;
        let mut hi = n;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if cdf[mid] <= u {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo.min(n - 1)
    }

    /// Importance-sample a direction. Returns (direction, radiance, pdf in solid angle).
    pub fn sample(&self, u1: f32, u2: f32) -> Option<([f32; 3], [f32; 3], f32)> {
        if self.is_black() {
            return None;
        }
        if self.solid.is_some() {
            // uniform sphere
            let z = 1.0 - 2.0 * u1;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = TAU * u2;
            let d = [r * phi.cos(), r * phi.sin(), z];
            return Some((d, self.eval(d), 1.0 / (4.0 * PI)));
        }
        let w = self.width;
        let h = self.height;
        let j = Self::find(&self.marginal_cdf, u1);
        let row = &self.conditional_cdf[j * (w + 1)..(j + 1) * (w + 1)];
        let i = Self::find(row, u2);
        // continuous offsets inside the texel
        let dm = self.marginal_cdf[j + 1] - self.marginal_cdf[j];
        let fy = if dm > 0.0 {
            ((u1 - self.marginal_cdf[j]) / dm).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let dc = row[i + 1] - row[i];
        let fx = if dc > 0.0 {
            ((u2 - row[i]) / dc).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let u = (i as f32 + fx) / w as f32;
        let v = 1.0 - (j as f32 + fy) / h as f32;
        let d = uv_to_dir(u, v);
        let pdf = self.pdf_texel(i, j);
        if pdf <= 0.0 {
            return None;
        }
        Some((d, self.eval(d), pdf))
    }

    #[inline]
    fn pdf_texel(&self, i: usize, j: usize) -> f32 {
        let w = self.width;
        let h = self.height;
        let theta = (j as f32 + 0.5) / h as f32 * PI;
        let st = theta.sin();
        if st <= 0.0 || self.total <= 0.0 {
            return 0.0;
        }
        let c = self.pixels[j * w + i];
        let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0) + 1e-6;
        // p(u,v) = lum*st / total * (w*h); solid angle: / (2 pi^2 sin(theta))
        let p_uv = lum * st / self.total * (w * h) as f32;
        p_uv / (2.0 * PI * PI * st)
    }

    /// Solid-angle pdf that [`Self::sample`] would generate direction `d`.
    #[inline]
    pub fn pdf(&self, d: [f32; 3]) -> f32 {
        if self.is_black() {
            return 0.0;
        }
        if self.solid.is_some() {
            return 1.0 / (4.0 * PI);
        }
        let (u, v) = dir_to_uv(d);
        let i = ((u * self.width as f32) as usize).min(self.width - 1);
        let j = (((1.0 - v) * self.height as f32) as usize).min(self.height - 1);
        self.pdf_texel(i, j)
    }

    /// Approximate total power proxy used for light selection.
    pub fn power(&self) -> f32 {
        if self.is_black() {
            return 0.0;
        }
        if let Some(c) = self.solid {
            return (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * self.strength * 4.0 * PI;
        }
        // integral of luminance over the sphere
        let w = self.width as f32;
        let h = self.height as f32;
        self.total * (2.0 * PI / w) * (PI / h) * self.strength
    }

    /// Write the raw (pre-strength) radiance as a Radiance `.hdr` (new-style RLE scanlines).
    pub fn write_hdr(&self, path: &Path) -> Result<(), String> {
        write_hdr(path, self.width, self.height, &self.pixels)
    }

    #[allow(dead_code)]
    fn row_weight(&self, j: usize) -> f32 {
        self.row_weight[j]
    }
}

fn to_rgbe(c: [f32; 3]) -> [u8; 4] {
    let m = c[0].max(c[1]).max(c[2]);
    if !(m > 1e-32) || !m.is_finite() {
        return [0, 0, 0, 0];
    }
    let e = m.log2().floor() as i32 + 1;
    let scale = (2.0f32).powi(-e) * 256.0;
    let q = |v: f32| ((v.max(0.0) * scale) as i32).clamp(0, 255) as u8;
    [q(c[0]), q(c[1]), q(c[2]), (e + 128).clamp(0, 255) as u8]
}

pub fn write_hdr(path: &Path, w: usize, h: usize, px: &[[f32; 3]]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(w * h * 4 + 128);
    out.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nSOFTWARE=HyperBlend\n\n");
    out.extend_from_slice(format!("-Y {} +X {}\n", h, w).as_bytes());
    let rle = (8..=0x7fff).contains(&w);
    let mut chans = vec![[0u8; 4]; w];
    for j in 0..h {
        for i in 0..w {
            chans[i] = to_rgbe(px[j * w + i]);
        }
        if rle {
            out.extend_from_slice(&[2, 2, (w >> 8) as u8, (w & 0xff) as u8]);
            for c in 0..4 {
                let mut i = 0;
                while i < w {
                    let n = (w - i).min(128);
                    out.push(n as u8);
                    for k in 0..n {
                        out.push(chans[i + k][c]);
                    }
                    i += n;
                }
            }
        } else {
            for p in &chans {
                out.extend_from_slice(p);
            }
        }
    }
    let mut f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    f.write_all(&out).map_err(|e| e.to_string())
}

/// Minimal Radiance `.hdr` reader (flat + new-style RLE, `-Y H +X W` orientation).
pub fn read_hdr(path: &Path) -> Result<(usize, usize, Vec<[f32; 3]>), String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut pos = 0usize;
    let mut line = || -> Option<String> {
        let start = pos;
        while pos < data.len() && data[pos] != b'\n' {
            pos += 1;
        }
        let s = String::from_utf8_lossy(&data[start..pos]).to_string();
        pos += 1;
        Some(s)
    };
    let first = line().ok_or("empty")?;
    if !first.starts_with("#?") {
        return Err("not a Radiance HDR".into());
    }
    loop {
        let l = line().ok_or("truncated header")?;
        if l.trim().is_empty() {
            break;
        }
    }
    let res = line().ok_or("missing resolution")?;
    let parts: Vec<&str> = res.split_whitespace().collect();
    if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
        return Err(format!("unsupported HDR orientation: {res}"));
    }
    let h: usize = parts[1].parse().map_err(|_| "bad height")?;
    let w: usize = parts[3].parse().map_err(|_| "bad width")?;
    let mut px = vec![[0.0f32; 3]; w * h];
    let mut scan = vec![[0u8; 4]; w];
    for j in 0..h {
        if pos + 4 <= data.len()
            && data[pos] == 2
            && data[pos + 1] == 2
            && ((data[pos + 2] as usize) << 8 | data[pos + 3] as usize) == w
        {
            pos += 4;
            for c in 0..4 {
                let mut i = 0;
                while i < w {
                    let n = *data.get(pos).ok_or("truncated")? as usize;
                    pos += 1;
                    if n > 128 {
                        let cnt = n - 128;
                        let v = *data.get(pos).ok_or("truncated")?;
                        pos += 1;
                        for k in 0..cnt.min(w - i) {
                            scan[i + k][c] = v;
                        }
                        i += cnt;
                    } else {
                        for k in 0..n.min(w - i) {
                            scan[i + k][c] = *data.get(pos + k).ok_or("truncated")?;
                        }
                        pos += n;
                        i += n;
                    }
                }
            }
        } else {
            for p in scan.iter_mut() {
                let s = data.get(pos..pos + 4).ok_or("truncated")?;
                *p = [s[0], s[1], s[2], s[3]];
                pos += 4;
            }
        }
        for i in 0..w {
            let p = scan[i];
            px[j * w + i] = if p[3] == 0 {
                [0.0; 3]
            } else {
                let f = (2.0f32).powi(p[3] as i32 - 136);
                [
                    (p[0] as f32 + 0.5) * f,
                    (p[1] as f32 + 0.5) * f,
                    (p[2] as f32 + 0.5) * f,
                ]
            };
        }
    }
    Ok((w, h, px))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_roundtrip_and_hdr_io() {
        for &(x, y, z) in &[(1.0f32, 0.0, 0.0), (0.0, 1.0, 0.0), (0.3, -0.5, 0.8), (-0.7, 0.2, -0.4)] {
            let l = (x * x + y * y + z * z).sqrt();
            let d = [x / l, y / l, z / l];
            let (u, v) = dir_to_uv(d);
            let r = uv_to_dir(u, v);
            assert!((r[0] - d[0]).abs() < 1e-4 && (r[1] - d[1]).abs() < 1e-4 && (r[2] - d[2]).abs() < 1e-4);
        }
        let env = Environment::default();
        let m = EnvMap::from_environment_sized(&env, 64, 32);
        let p = std::env::temp_dir().join("hb_env_test.hdr");
        m.write_hdr(&p).unwrap();
        let (w, h, px) = read_hdr(&p).unwrap();
        assert_eq!((w, h), (64, 32));
        for (a, b) in px.iter().zip(m.pixels.iter()) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() <= b[k] * 0.02 + 1e-4);
            }
        }
    }

    #[test]
    fn sampling_pdf_is_normalised() {
        let env = Environment::default();
        let m = EnvMap::from_environment_sized(&env, 128, 64);
        // Monte Carlo: E[1/pdf] over samples should equal 4*pi
        let n = 20000;
        let mut acc = 0.0f64;
        for k in 0..n {
            let u1 = (k as f32 + 0.5) / n as f32;
            let u2 = ((k as f32 * 0.618_034) % 1.0).abs();
            let (d, _, pdf) = m.sample(u1, u2).unwrap();
            let p2 = m.pdf(d);
            assert!((pdf - p2).abs() <= pdf * 0.05 + 1e-3, "pdf mismatch {pdf} vs {p2}");
            acc += 1.0 / pdf as f64;
        }
        let est = acc / n as f64;
        assert!((est - 4.0 * std::f64::consts::PI).abs() < 0.6, "E[1/pdf]={est}");
    }
}
