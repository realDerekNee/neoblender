//! Equirectangular environment map shared by the path tracer and the `.blend` export.
//!
//! NeoBlender's analytic studio/sky presets are baked into one lat-long radiance image. The path tracer
//! evaluates and importance-samples that image; the Blender bridge packs the very same pixels into the
//! `.blend` as an Environment Texture, so both renderers see an identical world.
//! Mapping follows Cycles: u = 0.5 - atan2(y, x) / 2pi, v = 1 - acos(z) / pi (v = 1 is +Z, image top).

use crate::procedural::eval_environment;
use neoblender_ir::{EnvPreset, Environment, Vec3};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::io::Write;
use std::path::Path;

mod resident;
pub(crate) use resident::cached_env_map;

/// Single entry in an O(1) Vose alias table (8 bytes, GPU-friendly alignment).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Zeroable, bytemuck::Pod)]
pub(crate) struct AliasEntry {
    pub(crate) prob: f32,
    pub(crate) alias: u32,
}

/// Build an O(1) Vose alias table for discrete non-negative `weights`.
pub(crate) fn build_alias_table(weights: &[f32]) -> Vec<AliasEntry> {
    let mut sum = 0.;
    let buckets = weights
        .iter()
        .map(|&w| {
            let prob = w.max(0.);
            sum += prob as f64;
            AliasEntry { prob, alias: 0 }
        })
        .collect();
    build_aliases(buckets, sum)
}

// Every original weight is an f32. Store it in the output until its
// bucket is used. The alias fields link two LIFO stacks in input order.
// Only the top of either stack can have residual mass, so two f64 values
// preserve every rounding decision without full-size scratch arrays.
fn build_aliases(mut out: Vec<AliasEntry>, sum: f64) -> Vec<AliasEntry> {
    const END: u32 = u32::MAX;
    let scale = if sum > 0. { out.len() as f64 / sum } else { 0. };
    let (mut small, mut large) = (END, END);
    for (i, bucket) in out.iter_mut().enumerate() {
        let top = if (bucket.prob as f64) * scale < 1. {
            &mut small
        } else {
            &mut large
        };
        bucket.alias = *top;
        *top = i as u32;
    }
    if small == END || large == END {
        for (i, bucket) in out.iter_mut().enumerate() {
            *bucket = AliasEntry {
                prob: 1.,
                alias: i as u32,
            };
        }
        return out;
    }

    let mut low = out[small as usize].prob as f64 * scale;
    let mut high = out[large as usize].prob as f64 * scale;
    loop {
        let bucket = &mut out[small as usize];
        let next = bucket.alias;
        *bucket = AliasEntry {
            prob: (low as f32).clamp(0., 1.),
            alias: large,
        };
        high = high + low - 1.;
        if high < 1. {
            // The top large bucket becomes the very next small one.
            small = large;
            low = high;
            large = std::mem::replace(&mut out[small as usize].alias, next);
            if large == END {
                break;
            }
            high = out[large as usize].prob as f64 * scale;
        } else {
            small = next;
            if small == END {
                break;
            }
            low = out[small as usize].prob as f64 * scale;
        }
    }
    // A draw exactly at 1 must return the full bucket itself.
    for mut cur in [small, large] {
        while cur != END {
            let full = AliasEntry { prob: 1., alias: cur };
            cur = std::mem::replace(&mut out[cur as usize], full).alias;
        }
    }
    out
}

// Each Sobol coordinate lies on a 2^-24 grid. A 4096 x 2048 map
// consumes 23 bits just for the index, leaving only 0 and 0.5 as
// thresholds. Refine before scaling so even an 8K map can reach every
// bucket. Round only the within-bucket fraction to f32.
#[inline]
fn alias_position(n: usize, coarse: f32, extra: f32) -> (usize, f32) {
    let u = f64::from(coarse) + f64::from(extra) * (1. / 16_777_216.);
    let scaled = u * n as f64;
    let index = (scaled as usize).min(n - 1);
    (index, ((scaled - index as f64) as f32).clamp(0., 1.))
}

#[derive(Clone)]
pub struct EnvMap {
    pub width: usize,
    pub height: usize,
    /// Row 0 = top (+Z). Source texels before rotation and `strength`. Use `world_pixels` for export.
    pub pixels: Vec<[f32; 3]>,
    pub strength: f32,
    /// Blender Mapping Z rotation in turns. Keep the alias table in the source image's coordinates.
    pub(crate) rotation_turns: f32,
    /// Solid colour (no texture) when the preset is `Solid`.
    pub solid: Option<[f32; 3]>,
    /// Flat 2D Vose alias table of length `width * height` for O(1) importance sampling.
    pub(crate) alias: Vec<AliasEntry>,
    pub(crate) total: f32,
    // Sines at half-angle row boundaries, measured from the nearer pole.
    // The alias sampler needs two of these and the PDF needs the first step.
    row_sin: Vec<f32>,
    // Cycles Environment Texture with linear interpolation repeats in both
    // axes. Baked analytic presets still clamp at the poles.
    repeat_v: bool,
}

pub const DEFAULT_ENV_W: usize = 1024;
pub const DEFAULT_ENV_H: usize = 512;

#[inline]
pub fn dir_to_uv(d: [f32; 3]) -> (f32, f32) {
    let u = 0.5 - d[1].atan2(d[0]) / TAU;
    // acos(z) loses the first rows of large maps when z rounds to +/-1.
    let v = 1.0 - (d[0] * d[0] + d[1] * d[1]).sqrt().atan2(d[2]) / PI;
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
    fn row_sines(h: usize) -> Vec<f32> {
        let step = PI * 0.5 / h as f32;
        (0..=h.div_ceil(2)).map(|i| (i as f32 * step).sin()).collect()
    }

    /// Bake (or load) the environment for `env`.
    pub fn from_environment(env: &Environment) -> Self {
        Self::from_environment_sized(env, DEFAULT_ENV_W, DEFAULT_ENV_H)
    }

    pub fn from_environment_sized(env: &Environment, w: usize, h: usize) -> Self {
        if let Some(p) = &env.hdri_path {
            match read_hdr(Path::new(p)) {
                Ok(data) => return Self::from_hdr(env, data),
                Err(e) => report_missing_hdr(env, p, &e),
            }
        }
        Self::from_preset(env, w, h)
    }

    pub(crate) fn from_registered(path: &str, w: usize, h: usize, rgb: Vec<[f32; 3]>) -> Result<Self, String> {
        check_registered(path, w, h, &rgb)?;
        Ok(Self::finish(w, h, rgb, 1., None))
    }

    pub(crate) fn rotation(degrees: f32) -> f32 {
        if degrees.is_finite() {
            (degrees % 360.0) / 360.0
        } else {
            0.
        }
    }

    fn from_hdr(env: &Environment, (w, h, pixels): HdrImage) -> Self {
        // Keep texels in source space. Baking a fractional shift would filter twice.
        let mut map = Self::finish(w, h, pixels, env.strength.max(0.), None);
        map.rotation_turns = Self::rotation(env.hdri_rotation_deg);
        map
    }

    fn from_preset(env: &Environment, w: usize, h: usize) -> Self {
        let strength = env.strength.max(0.0);
        if env.preset == EnvPreset::Solid {
            return Self::finish(1, 1, vec![env.bg_color], strength, Some(env.bg_color));
        }
        if env.preset == EnvPreset::Sky {
            return Self::bake_sky(&env.sky.clone().unwrap_or_default(), w, h, strength);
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
        let map = Self::finish_baked(w, h, px, strength);
        Self::save_cached_preset(env.preset, &map);
        map
    }

    fn preset_cache_path(preset: EnvPreset, w: usize, h: usize) -> Option<std::path::PathBuf> {
        Some(crate::cache_dir::table_dir().join(format!("env_{preset:?}_{w}x{h}_v3.bin")))
    }

    /// `env("sky")`: the physical sky ([`neoblender_ir::sky::SkyModel`]) baked row-parallel, cached on disk by
    /// its settings (a bake is a few hundred ms of CPU; agents re-render one sky many times). CPU, Metal and CUDA
    /// all light with and show this one map, and the `.blend` packs it, so every engine sees the same sky.
    /// (Design after angelo's "Sky and Sun", idea only; see THIRD_PARTY_NOTICES.md.)
    fn bake_sky(sky: &neoblender_ir::Sky, w: usize, h: usize, strength: f32) -> Self {
        use neoblender_ir::sky::SkyModel;
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        format!("{sky:?}|{}", neoblender_ir::sky::SKY_MODEL_VERSION).hash(&mut hasher);
        let path = crate::cache_dir::table_dir().join(format!("env_sky_{:016x}_{w}x{h}_v3.bin", hasher.finish()));
        if let Some(cached) = Self::load_cached(&path, w, h, strength) {
            return cached;
        }
        let model = SkyModel::new(sky);
        let mut px = vec![[0.0f32; 3]; w * h];
        px[..SkyModel::upper_rows(h) * w]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(j, row)| model.bake_row(w, h, j, row));
        model.finish_equirect(w, h, &mut px);
        let map = Self::finish_baked(w, h, px, strength);
        map.save_cached(&path);
        map
    }

    fn load_cached_preset(preset: EnvPreset, w: usize, h: usize, strength: f32) -> Option<Self> {
        Self::load_cached(&Self::preset_cache_path(preset, w, h)?, w, h, strength)
    }

    fn load_cached(path: &Path, w: usize, h: usize, strength: f32) -> Option<Self> {
        let npx = w.checked_mul(h)?;
        let mut total = 0f32;
        let mut pixels = vec![[0.0f32; 3]; npx];
        let mut alias = vec![AliasEntry { prob: 0., alias: 0 }; npx];
        crate::cache_dir::read_table(
            path,
            &mut [
                bytemuck::bytes_of_mut(&mut total),
                bytemuck::cast_slice_mut(&mut pixels),
                bytemuck::cast_slice_mut(&mut alias),
            ],
        )?;
        // The file represents little-endian floats and indices. On the
        // common path the disk read above is already the final allocation.
        #[cfg(target_endian = "big")]
        {
            total = f32::from_le_bytes(total.to_ne_bytes());
            for c in pixels.as_flattened_mut() {
                *c = f32::from_le_bytes(c.to_ne_bytes());
            }
            for e in &mut alias {
                e.prob = f32::from_le_bytes(e.prob.to_ne_bytes());
                e.alias = u32::from_le(e.alias);
            }
        }
        // Check all texels in a vectorizable pass before exposing the
        // computed indices to any CPU sample or device kernel.
        let valid_pixels = pixels.as_flattened().iter().fold(true, |ok, c| ok & c.is_finite());
        let valid_alias = alias.iter().fold(true, |ok, e| {
            ok & (e.prob >= 0.) & (e.prob <= 1.) & ((e.alias as usize) < npx)
        });
        if !total.is_finite() || total <= 0. || !valid_pixels || !valid_alias {
            return None;
        }
        Some(Self {
            width: w,
            height: h,
            pixels,
            strength,
            rotation_turns: 0.0,
            solid: None,
            alias,
            total,
            row_sin: Self::row_sines(h),
            repeat_v: false,
        })
    }

    fn save_cached_preset(preset: EnvPreset, map: &Self) {
        if let Some(path) = Self::preset_cache_path(preset, map.width, map.height) {
            map.save_cached(&path);
        }
    }

    fn save_cached(&self, path: &Path) {
        #[cfg(target_endian = "little")]
        crate::cache_dir::write_table(
            path,
            &[
                &self.total.to_le_bytes(),
                bytemuck::cast_slice(&self.pixels),
                bytemuck::cast_slice(&self.alias),
            ],
        );
        #[cfg(target_endian = "big")]
        {
            let mut bytes = Vec::with_capacity(4 + self.pixels.len() * 20);
            bytes.extend_from_slice(&self.total.to_le_bytes());
            for value in self.pixels.as_flattened() {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for e in &self.alias {
                bytes.extend_from_slice(&e.prob.to_le_bytes());
                bytes.extend_from_slice(&e.alias.to_le_bytes());
            }
            crate::cache_dir::write_table(path, &[&bytes]);
        }
    }

    fn finish_baked(w: usize, h: usize, pixels: Vec<[f32; 3]>, strength: f32) -> Self {
        let mut map = Self::finish(w, h, pixels, strength, None);
        map.repeat_v = false;
        map
    }

    fn finish(w: usize, h: usize, pixels: Vec<[f32; 3]>, strength: f32, solid: Option<[f32; 3]>) -> Self {
        let mut weights = Vec::with_capacity(w * h);
        let mut total = 0.0f64;
        for j in 0..h {
            let theta = (j as f32 + 0.5) / h as f32 * PI;
            let st = theta.sin();
            for i in 0..w {
                let c = pixels[j * w + i];
                let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0);
                let prob = ((lum + 1e-6) * st).max(0.);
                weights.push(AliasEntry { prob, alias: 0 });
                total += prob as f64;
            }
        }
        let alias = build_aliases(weights, total);
        Self {
            width: w,
            height: h,
            pixels,
            strength,
            rotation_turns: 0.0,
            solid,
            alias,
            total: total as f32,
            row_sin: Self::row_sines(h),
            repeat_v: solid.is_none(),
        }
    }

    // Preserve the device parameter layout (0 baked, 1 constant, 2 HDR texture).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn device_kind(&self) -> u32 {
        if self.solid.is_some() {
            1
        } else if self.repeat_v {
            2
        } else {
            0
        }
    }

    #[inline]
    pub fn is_black(&self) -> bool {
        self.strength <= 0.0 || self.total <= 0.0
    }

    // Almost every lookup has both taps in the interior. Only the seam
    // and the poles need wrapping (or clamping for a baked sky).
    #[inline]
    fn taps(i: isize, n: usize, repeat: bool) -> (usize, usize) {
        if (i as usize) < n - 1 {
            (i as usize, i as usize + 1)
        } else if repeat {
            let a = i.rem_euclid(n as isize) as usize;
            (a, if a + 1 == n { 0 } else { a + 1 })
        } else {
            let a = if i < 0 { 0 } else { n - 1 };
            (a, a)
        }
    }

    #[inline]
    fn texture_uv(&self, d: [f32; 3]) -> (f32, f32) {
        let (u, v) = dir_to_uv(d);
        let u = u - self.rotation_turns;
        (u - u.floor(), v)
    }

    /// Radiance (including strength) arriving from world direction `d`. Bilinear like Cycles "Linear".
    #[inline]
    pub fn eval(&self, d: [f32; 3]) -> [f32; 3] {
        if let Some(c) = self.solid {
            return [c[0] * self.strength, c[1] * self.strength, c[2] * self.strength];
        }
        self.eval_uv(self.texture_uv(d))
    }

    #[inline]
    fn eval_uv(&self, (u, v): (f32, f32)) -> [f32; 3] {
        let x = u * self.width as f32 - 0.5;
        let y = (1.0 - v) * self.height as f32 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let (i0, i1) = Self::taps(x0 as isize, self.width, true);
        let (j0, j1) = Self::taps(y0 as isize, self.height, self.repeat_v);
        let a = self.pixels[j0 * self.width + i0];
        let b = self.pixels[j0 * self.width + i1];
        let c = self.pixels[j1 * self.width + i0];
        let e = self.pixels[j1 * self.width + i1];
        let s = self.strength;
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bot = c[k] + (e[k] - c[k]) * fx;
            out[k] = (top + (bot - top) * fy) * s;
        }
        out
    }

    /// Importance-sample a direction in O(1) via the flat 2D Vose alias table.
    /// Returns (direction, radiance, pdf in solid angle).
    /// For 24-bit uniform draws use [Self::sample_refined] on large maps.
    pub fn sample(&self, u1: f32, u2: f32) -> Option<([f32; 3], [f32; 3], f32)> {
        self.sample_refined(u1, u2, 0.)
    }

    /// Sample with three 24-bit uniform coordinates in [0, 1). An
    /// independent third coordinate refines the bucket and alias decision.
    pub fn sample_refined(&self, u1: f32, u2: f32, extra: f32) -> Option<([f32; 3], [f32; 3], f32)> {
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
        let (idx, rem) = alias_position(self.alias.len(), u1, extra);
        let e = self.alias[idx];
        let (k, fx) = if rem < e.prob {
            let f = if e.prob > 0.0 {
                (rem / e.prob).clamp(0.0, 1.0)
            } else {
                0.5
            };
            (idx, f)
        } else {
            let denom = 1.0 - e.prob;
            let f = if denom > 0.0 {
                ((rem - e.prob) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            (e.alias as usize, f)
        };
        // Invert the Mapping rotation for source-to-world sampling.
        let fx = fx + self.rotation_turns * w as f32;
        let j = k / w;
        let i = k - j * w;
        // A texel has constant density in solid angle. Interpolate z, not latitude.
        // Use q = sin²(theta/2) from the nearer pole to retain small polar radii.
        let south = j >= h - j;
        let row = if south { h - 1 - j } else { j };
        let fy = if south { 1.0 - u2 } else { u2 };
        let a = self.row_sin[row];
        let b = self.row_sin[row + 1];
        let q = (a * a + fy * (b * b - a * a)).clamp(0., 1.);
        let r = 2.0 * (q * (1.0 - q)).sqrt();
        let z = (1.0 - 2.0 * q) * if south { -1.0 } else { 1.0 };
        let phi = (0.5 - (i as f32 + fx) / w as f32) * TAU;
        let d = [r * phi.cos(), r * phi.sin(), z];
        let (le, pdf) = self.eval_pdf(d);
        Some((d, le, pdf))
    }

    /// The exact area of row j's texel is 4π/w · sin(π/2h) · sin((j+1/2)π/h).
    /// The last sine is already in each alias weight and cancels in the solid-angle PDF.
    #[inline]
    pub(crate) fn sampling_integral(&self) -> f32 {
        self.total * (4.0 * PI / self.width as f32) * self.row_sin[1]
    }

    #[inline]
    fn pdf_texel(&self, i: usize, j: usize) -> f32 {
        let c = self.pixels[j * self.width + i];
        let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0) + 1e-6;
        lum / self.sampling_integral()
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
        self.pdf_uv(self.texture_uv(d))
    }

    /// Evaluate both terms of the same MIS query in source space. In
    /// particular, compute the PDF at the direction after round-off,
    /// which can land on a different texel at a boundary.
    #[inline]
    pub(crate) fn eval_pdf(&self, d: [f32; 3]) -> ([f32; 3], f32) {
        if self.solid.is_some() || self.is_black() {
            return (self.eval(d), self.pdf(d));
        }
        let uv = self.texture_uv(d);
        (self.eval_uv(uv), self.pdf_uv(uv))
    }

    #[inline]
    fn pdf_uv(&self, (u, v): (f32, f32)) -> f32 {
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
        self.sampling_integral() * self.strength
    }

    /// World-aligned pre-strength texels for formats that cannot carry the Mapping rotation.
    pub fn world_pixels(&self) -> std::borrow::Cow<'_, [[f32; 3]]> {
        if self.rotation_turns == 0.0 {
            return std::borrow::Cow::Borrowed(&self.pixels);
        }
        std::borrow::Cow::Owned(rotate_columns(
            self.width,
            self.height,
            &self.pixels,
            (self.rotation_turns as f64).rem_euclid(1.0),
        ))
    }

    /// Write the raw (pre-strength) radiance as a Radiance `.hdr` (new-style RLE scanlines).
    pub fn write_hdr(&self, path: &Path) -> Result<(), String> {
        write_hdr(path, self.width, self.height, &self.world_pixels())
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
    if w == 0 || h == 0 || w.checked_mul(h) != Some(px.len()) {
        return Err(format!("expected {w}x{h} HDR pixels, got {}", px.len()));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(w * h * 4 + 128);
    out.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nSOFTWARE=NeoBlender\n\n");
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

/// Rotate an equirectangular map about +Z by `deg` (Blender Mapping `Rotation Z` on the lookup vector: the map is
/// sampled at `Rz(deg) * d`), resampling columns with linear interpolation (exact for whole-pixel shifts).
pub fn rotate_equirect_z(w: usize, h: usize, px: Vec<[f32; 3]>, deg: f32) -> Vec<[f32; 3]> {
    let turns = (deg as f64 / 360.0).rem_euclid(1.0);
    if w == 0 || turns == 0.0 || !turns.is_finite() {
        return px;
    }
    rotate_columns(w, h, &px, turns)
}

fn rotate_columns(w: usize, h: usize, px: &[[f32; 3]], turns: f64) -> Vec<[f32; 3]> {
    // u = 0.5 - atan2(y, x) / 2pi: rotating the lookup by +deg moves the source column by -deg / 360 * w.
    let shift = turns * w as f64;
    let k = shift.floor() as usize;
    let f = (shift - shift.floor()) as f32;
    let mut out = vec![[0.0f32; 3]; px.len()];
    for j in 0..h {
        let row = &px[j * w..(j + 1) * w];
        for i in 0..w {
            let a = row[(i + 2 * w - k) % w];
            let b = row[(i + 2 * w - k - 1) % w];
            out[j * w + i] = std::array::from_fn(|c| a[c] * (1.0 - f) + b[c] * f);
        }
    }
    out
}

type HdrImage = (usize, usize, Vec<[f32; 3]>);
type HdrRegistry = std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<HdrImage>>>;
static REGISTERED_HDR: std::sync::OnceLock<HdrRegistry> = std::sync::OnceLock::new();

/// Register an in-memory linear equirectangular world map (rows top to bottom, +Z up as in a `.hdr`)
/// under `path`, so an `Environment::hdri_path` equal to `path` reads it instead of a file. For
/// WebAssembly viewers, which decode their HDRI themselves.
pub fn register_hdr(path: &str, w: usize, h: usize, px: Vec<[f32; 3]>) -> Result<(), String> {
    check_registered(path, w, h, &px)?;
    REGISTERED_HDR
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| "hdr registry lock")?
        .insert(path.to_owned(), std::sync::Arc::new((w, h, px)));
    Ok(())
}

fn check_registered(path: &str, w: usize, h: usize, px: &[[f32; 3]]) -> Result<(), String> {
    if w == 0 || h == 0 || w.checked_mul(h) != Some(px.len()) {
        return Err(format!("{path}: expected {w}x{h} pixels, got {}", px.len()));
    }
    if !px.as_flattened().iter().all(|v| v.is_finite()) {
        return Err(format!("{path}: non-finite HDR pixel"));
    }
    Ok(())
}

fn registered_hdr(path: &str) -> Option<std::sync::Arc<HdrImage>> {
    REGISTERED_HDR.get()?.lock().ok()?.get(path).cloned()
}

fn report_missing_hdr(env: &Environment, p: &str, error: &str) {
    eprintln!(
        "neoblender: HDRI '{p}' could not be read ({error}); lighting with the {:?} preset instead",
        env.preset
    );
}

/// Minimal Radiance `.hdr` reader (flat + new-style RLE, `-Y H +X W` orientation).
pub fn read_hdr(path: &Path) -> Result<(usize, usize, Vec<[f32; 3]>), String> {
    if let Some(image) = registered_hdr(&path.to_string_lossy()) {
        return Ok((*image).clone());
    }
    decode_hdr(&std::fs::read(path).map_err(|e| e.to_string())?)
}

fn decode_hdr(data: &[u8]) -> Result<HdrImage, String> {
    let mut pos = 0usize;
    let mut line = || -> Option<String> {
        if pos >= data.len() {
            return None;
        }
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
    if w == 0 || h == 0 || w.saturating_mul(h) > 1 << 28 {
        return Err(format!("unsupported HDR size {w}x{h}"));
    }
    // Reserve from the data actually available. A truncated header alone
    // should not allocate an entire high-resolution world.
    let mut px = Vec::with_capacity((w * h).min(data.len() / 4));
    let rle = (8..=0x7fff).contains(&w);
    let mut scan = if rle { vec![0u8; 4 * w] } else { Vec::new() };
    let prefix = [2, 2, (w >> 8) as u8, w as u8];
    for _ in 0..h {
        if rle && data.get(pos..pos + 4) == Some(&prefix) {
            pos += 4;
            for channel in scan.chunks_exact_mut(w) {
                let mut i = 0;
                while i < w {
                    let tag = *data.get(pos).ok_or("truncated HDR run")? as usize;
                    pos += 1;
                    let n = if tag > 128 { tag - 128 } else { tag };
                    if n == 0 || n > w - i {
                        return Err("invalid HDR run length".into());
                    }
                    if tag > 128 {
                        channel[i..i + n].fill(*data.get(pos).ok_or("truncated HDR run")?);
                        pos += 1;
                    } else {
                        channel[i..i + n].copy_from_slice(data.get(pos..pos + n).ok_or("truncated HDR literals")?);
                        pos += n;
                    }
                    i += n;
                }
            }
            px.extend((0..w).map(|i| decode_rgbe([scan[i], scan[w + i], scan[2 * w + i], scan[3 * w + i]])));
        } else {
            let row = data.get(pos..pos + 4 * w).ok_or("truncated HDR row")?;
            px.extend(row.chunks_exact(4).map(|p| decode_rgbe([p[0], p[1], p[2], p[3]])));
            pos += 4 * w;
        }
    }
    Ok((w, h, px))
}

// Blender expands the stored mantissa directly. For a normal multiplier,
// 2^(e-136) has biased IEEE exponent e-9. Keep black and tiny exponents
// separate so no power function is needed for normal HDR texels.
#[inline]
fn decode_rgbe(p: [u8; 4]) -> [f32; 3] {
    let e = u32::from(p[3]);
    if e == 0 {
        return [0.; 3];
    }
    let f = if e > 9 {
        f32::from_bits((e - 9) << 23)
    } else {
        f32::from_bits(1 << (e + 13))
    };
    [p[0] as f32 * f, p[1] as f32 * f, p[2] as f32 * f]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_world_table_recovers_from_partial_invalid_and_concurrent_writes() {
        let dir = std::env::temp_dir().join(format!("nb-baked-world-{}", std::process::id()));
        let path = dir.join("sky.bin");
        let (w, h) = (7, 3);
        let world = EnvMap::finish_baked(w, h, (0..w * h).map(|i| [i as f32, 1., 2.]).collect(), 0.5);
        let read = || EnvMap::load_cached(&path, w, h, 1.);
        world.save_cached(&path);
        let valid = std::fs::read(&path).unwrap();
        assert_eq!(valid.len(), 8 + w * h * 20);
        assert_eq!(read().unwrap().pixels, world.pixels);
        let mut damaged = valid.clone();
        damaged[8] ^= 0x01;
        for data in [valid[..6].to_vec(), damaged, [valid.as_slice(), &[0]].concat()] {
            std::fs::write(&path, data).unwrap();
            assert!(read().is_none());
        }
        // Check indices before a shader or a CPU sample can consume the
        // table, even if the bytes have a matching checksum.
        let alias = 4 + w * h * 12;
        for (at, value) in [
            (0, f32::NAN.to_bits()),
            (0, 0),
            (4, f32::INFINITY.to_bits()),
            (alias, 1.01f32.to_bits()),
            (alias, f32::NAN.to_bits()),
            (alias + 4, (w * h) as u32),
        ] {
            let mut corrupt = valid[..valid.len() - 4].to_vec();
            corrupt[at..at + 4].copy_from_slice(&value.to_le_bytes());
            crate::cache_dir::write_table(&path, &[&corrupt]);
            assert!(read().is_none(), "{at} {value}");
        }
        world.save_cached(&path);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..8 {
                        world.save_cached(&path);
                        let saved = read().unwrap();
                        assert_eq!(saved.strength, 1.);
                        assert_eq!(saved.pixels, world.pixels);
                        assert_eq!(saved.sampling_integral(), world.sampling_integral());
                        assert!(saved
                            .alias
                            .iter()
                            .zip(&world.alias)
                            .all(|(a, b)| a.alias == b.alias && a.prob.to_bits() == b.prob.to_bits()));
                    }
                });
            }
        });
        assert_eq!(std::fs::read(&path).unwrap(), valid);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn alias_storage_preserves_double_precision_and_original_pop_order() {
        // Independent reference with a full f64 array and explicit stacks.
        fn reference(weights: &[f32]) -> Vec<AliasEntry> {
            let n = weights.len();
            let mut mass: Vec<_> = weights.iter().map(|&w| w.max(0.) as f64).collect();
            let mut out: Vec<_> = (0..n)
                .map(|i| AliasEntry {
                    prob: 1.,
                    alias: i as u32,
                })
                .collect();
            let total = mass.iter().sum::<f64>();
            if total == 0. {
                return out;
            }
            let norm = n as f64 / total;
            let (mut small, mut large) = (Vec::new(), Vec::new());
            for (i, x) in mass.iter_mut().enumerate() {
                *x *= norm;
                if *x < 1. {
                    small.push(i);
                } else {
                    large.push(i);
                }
            }
            while let (Some(s), Some(l)) = (small.pop(), large.pop()) {
                out[s] = AliasEntry {
                    prob: (mass[s] as f32).clamp(0., 1.),
                    alias: l as u32,
                };
                mass[l] = mass[l] + mass[s] - 1.;
                if mass[l] < 1. {
                    small.push(l);
                } else {
                    large.push(l);
                }
            }
            out
        }

        let mut rng = 701u32;
        for n in (0..128).chain([509, 8192, 65537]) {
            for variant in 0..6 {
                let w: Vec<_> = (0..n)
                    .map(|i| {
                        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                        match variant {
                            0 => 0.,
                            1 => 1.,
                            2 => f32::from_bits(1f32.to_bits() + rng % 3 - 1),
                            3 => {
                                if i == n / 2 {
                                    f32::MAX
                                } else {
                                    f32::MIN_POSITIVE
                                }
                            }
                            4 => ((rng >> 16) as f32) - 8192.,
                            _ => f32::from_bits(rng & 0x7f7fffff),
                        }
                    })
                    .collect();
                let expected = reference(&w);
                let got = build_alias_table(&w);
                assert_eq!(got.len(), expected.len());
                for (a, b) in got.iter().zip(&expected) {
                    assert_eq!((a.alias, a.prob.to_bits()), (b.alias, b.prob.to_bits()));
                }
            }
        }
    }

    #[test]
    fn packed_alias_stacks_preserve_mass_and_full_bucket_indices() {
        for n in [1, 2, 3, 7, 31, 512, 1025] {
            for mode in 0..5 {
                let weights: Vec<f32> = (0..n)
                    .map(|i| match mode {
                        0 => 0.,
                        1 => 1.,
                        2 => {
                            if i == n / 2 {
                                1.
                            } else {
                                0.
                            }
                        }
                        3 => {
                            if i == 0 {
                                1e8
                            } else {
                                0.5
                            }
                        }
                        _ => ((i * 317 + 173) % 53) as f32 - 12.,
                    })
                    .collect();
                let t = build_alias_table(&weights);
                let mut mass = vec![0f64; n];
                let total: f64 = weights.iter().map(|&x| x.max(0.) as f64).sum();
                for (i, entry) in t.iter().enumerate() {
                    assert!((0.0..=1.0).contains(&entry.prob));
                    if mode <= 1 {
                        assert_eq!(entry.alias as usize, i);
                    }
                    mass[i] += entry.prob as f64;
                    mass[entry.alias as usize] += 1. - entry.prob as f64;
                }
                for (i, &m) in mass.iter().enumerate() {
                    let expected = if total > 0. {
                        weights[i].max(0.) as f64 / total
                    } else {
                        1. / n as f64
                    };
                    assert!((m / n as f64 - expected).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn hdr_scanlines_reject_bad_runs_and_read_both_encodings() {
        let encoded = |w, tail: &[u8]| {
            let mut header = format!("#?RADIANCE\n\n-Y 1 +X {w}\n").into_bytes();
            header.extend_from_slice(tail);
            decode_hdr(&header)
        };
        assert!(decode_hdr(b"").is_err());
        assert!(decode_hdr(b"#?RADIANCE").is_err());
        assert!(decode_hdr(b"#?RADIANCE\n\n").is_err());
        assert!(encoded(8, &[2, 2, 0, 8, 0]).is_err());
        assert!(encoded(8, &[2, 2, 0, 8, 9, 2, 3]).is_err());
        assert!(encoded(8, &[2, 2, 0, 8, 137, 2]).is_err());
        assert!(encoded(8, &[2, 2, 0, 8, 8, 1, 2, 3, 4]).is_err());
        assert!(encoded(8, &[2, 2, 0, 8, 136]).is_err());
        let (_, _, row) = encoded(8, &[2, 2, 0, 8, 136, 128, 136, 64, 136, 32, 136, 129]).unwrap();
        assert_eq!(row, vec![[1., 0.5, 0.25]; 8]);
        let (_, _, flat) = encoded(1, &[2, 2, 0, 1]).unwrap();
        assert_eq!(flat, [decode_rgbe([2, 2, 0, 1])]);
        for e in 1u8..=255 {
            let expected = 2f64.powi(i32::from(e) - 136) as f32;
            assert_eq!(decode_rgbe([1, 0, 0, e])[0].to_bits(), expected.to_bits());
        }
        assert!(register_hdr("test://invalid-shape", usize::MAX, 2, vec![]).is_err());
    }

    #[test]
    fn hdri_rgbe_keeps_black_channels_black() {
        assert_eq!(decode_rgbe([128, 0, 64, 130]), [2., 0., 1.]);
        assert_eq!(decode_rgbe([128, 128, 128, 129]), [1.; 3]);
        assert_eq!(decode_rgbe([255, 255, 255, 0]), [0.; 3]);
    }

    #[test]
    fn hdri_rotation_is_blender_mapping_rotation_z() {
        // 8 x 4 map with a distinct value per column.
        let (w, h) = (8usize, 4usize);
        let px: Vec<[f32; 3]> = (0..w * h).map(|k| [(k % w) as f32, (k / w) as f32, 1.0]).collect();
        // Whole-pixel shift: 90 degrees = 2 columns, sampled from 2 columns to the left.
        let r = rotate_equirect_z(w, h, px.clone(), 90.0);
        assert_eq!(r[3][0], 1.0);
        assert_eq!(r[0][0], 6.0);
        assert_eq!(rotate_equirect_z(w, h, px.clone(), 360.0), px);
        // Half a column: linear blend of the neighbours.
        let r = rotate_equirect_z(w, h, px.clone(), 22.5);
        assert!((r[4][0] - 3.5).abs() < 1e-6);
        // Blender: the world vector d is rotated by Rz(deg) before the lookup.
        let base = EnvMap::finish(w, h, px.clone(), 1.0, None);
        let rot = EnvMap::finish(w, h, rotate_equirect_z(w, h, px, 90.0), 1.0, None);
        let (s, c) = (1.0f32, 0.0f32); // sin, cos of 90 degrees
        for d in [[1.0f32, 0.0, 0.2], [0.3, -0.8, 0.1], [-0.6, 0.5, -0.3]] {
            let rd = [c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]];
            let (a, b) = (rot.eval(d), base.eval(rd));
            assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-4), "{d:?}: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn fractional_hdri_rotation_uses_one_filter_and_rotates_the_sampler() {
        // 8 x 4 alternating columns. Baking a half-column shift first would turn the map flat grey.
        let key = "test://envmap/striped";
        let px = (0..32).map(|k| [(k % 2) as f32; 3]).collect();
        register_hdr(key, 8, 4, px).unwrap();
        let mut env = Environment {
            hdri_path: Some(key.into()),
            strength: 1.0,
            ..Default::default()
        };
        let base = EnvMap::from_environment(&env);
        for angle in [22.5, -22.5, 382.5] {
            env.hdri_rotation_deg = angle;
            let rot = EnvMap::from_environment(&env);
            let expected = if angle > 0.0 { 1.0 } else { 0.0 };
            assert!((rot.eval([1., 0., 0.])[0] - expected).abs() < 1e-5);
            assert!(rot.world_pixels().iter().all(|p| *p == [0.5; 3]));
            let (sin, cos) = angle.to_radians().sin_cos();
            for u in [0.017, 0.242, 0.62, 0.991] {
                let (d, le, pdf) = rot.sample(u, 0.37).unwrap();
                let (source, _, source_pdf) = base.sample(u, 0.37).unwrap();
                let mapped = [cos * d[0] - sin * d[1], sin * d[0] + cos * d[1], d[2]];
                for k in 0..3 {
                    assert!((source[k] - mapped[k]).abs() < 1e-5);
                    assert!((le[k] - base.eval(mapped)[k]).abs() < 1e-5);
                }
                assert!((pdf - source_pdf).abs() < 1e-6);
                assert!((pdf - rot.pdf(d)).abs() < 1e-6);
            }
        }
    }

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
    fn hdri_poles_use_the_opposite_row_but_baked_sky_clamps() {
        let mut map = EnvMap::finish_baked(1, 2, vec![[1.; 3], [0.; 3]], 1.);
        assert_eq!(map.eval([0., 0., 1.]), [1.; 3]);
        map.repeat_v = true;
        for z in [1., -1.] {
            // atan2 at the south pole may round a few ulps away from PI.
            assert!(map.eval([0., 0., z]).iter().all(|v| (v - 0.5).abs() < 1e-6));
        }
        let n = 4096;
        let integral: f32 = (0..n)
            .map(|i| {
                let z = (i as f32 + 0.5) / n as f32;
                let d = [(1. - z * z).sqrt(), 0., z];
                1.6 * z * map.eval(d)[0] / n as f32
            })
            .sum();
        assert!((integral - 0.654648).abs() < 1e-5);
    }

    #[test]
    fn coarse_uniform_hdri_samples_solid_angle() {
        // A one-row or two-row white map should give the same distribution as a solid world.
        for h in [1, 2] {
            let n = 8 * h;
            let m = EnvMap::finish(8, h, vec![[1.; 3]; n], 1., None);
            let mut second = 0.0f64;
            for i in 0..n {
                for j in 0..128 {
                    let (d, _, p) = m.sample((i as f32 + 0.5) / n as f32, (j as f32 + 0.5) / 128.).unwrap();
                    assert!((4.0 * PI * p - 1.).abs() < 1e-5);
                    second += (d[2] as f64).powi(2);
                }
            }
            assert!((second / (n * 128) as f64 - 1. / 3.).abs() < 3e-5);
        }
    }

    #[test]
    fn paired_world_queries_preserve_seams_poles_and_pdf() {
        for (w, h) in [(1, 1), (3, 2), (5, 9), (16, 8), (513, 127)] {
            let px = (0..w * h).map(|k| [(k % 7) as f32, (k % 3) as f32, 0.5]).collect();
            let mut map = EnvMap::finish(w, h, px, 1.25, None);
            let step = 0.5 * PI / h as f32;
            assert_eq!(map.sampling_integral(), map.total * (4. * PI / w as f32) * step.sin());
            for j in 0..h {
                let row = j.min(h - 1 - j);
                for r in [row, row + 1] {
                    assert_eq!(map.row_sin[r].to_bits(), (r as f32 * step).sin().to_bits());
                }
            }
            for repeat in [false, true] {
                map.repeat_v = repeat;
                for n in [w, h] {
                    for i in -2..=n as isize + 1 {
                        let tap = |k: isize| {
                            if repeat {
                                k.rem_euclid(n as isize) as usize
                            } else {
                                k.clamp(0, n as isize - 1) as usize
                            }
                        };
                        assert_eq!(EnvMap::taps(i, n, repeat), (tap(i), tap(i + 1)));
                    }
                }
                for rotation in [0., -0.25, 0.007, 0.9999] {
                    map.rotation_turns = rotation;
                    for u1 in [0., 0.031, 0.5, 0.9999999, 1.] {
                        for u2 in [0., 0.1, 0.51, 0.9999999, 1.] {
                            let (d, le, pdf) = map.sample(u1, u2).unwrap();
                            assert_eq!(le.map(f32::to_bits), map.eval(d).map(f32::to_bits));
                            assert_eq!(pdf.to_bits(), map.pdf(d).to_bits());
                        }
                    }
                }
            }
            map.strength = 0.;
            assert_eq!(map.eval_pdf([0., 0., 1.]), ([0.; 3], 0.));
        }
        let solid = EnvMap::finish(1, 1, vec![[0.5; 3]], 2., Some([0.5; 3]));
        assert_eq!(solid.eval_pdf([0., 0., -1.]), ([1.; 3], 1. / (4. * PI)));
    }

    #[test]
    fn large_world_draws_reach_adjacent_buckets_and_fractional_thresholds() {
        // Probe near the final bucket without allocating a large map.
        let coarse = 1. - 1. / 16_777_216.;
        let n = 4096 * 2048;
        assert_eq!(alias_position(n, coarse, 0.25), (n - 1, 0.625));
        assert_eq!(alias_position(n, coarse, 0.75), (n - 1, 0.875));
        let n = 8192 * 4096;
        assert_eq!(alias_position(n, coarse, 0.125), (n - 2, 0.25));
        assert_eq!(alias_position(n, coarse, 0.625), (n - 1, 0.25));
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
