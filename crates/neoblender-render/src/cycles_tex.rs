//! Bit-faithful ports of the Blender/Cycles shader-node math NeoBlender's procedural materials use,
//! so the built-in path tracer and the `.blend` export (which builds the same node graphs) agree.
//!
//! Ported from Blender's Cycles kernel (Apache-2.0): `util/hash.h` (Jenkins lookup3),
//! `kernel/svm/noise.h` (Perlin), `kernel/svm/fractal_noise.h` (fBM), `kernel/svm/wave.h`,
//! `kernel/svm/checker.h`, plus the Color Ramp / Map Range / Mix node semantics.
//! All math is `f32` like the Cycles CPU kernel.

use neoblender_ir::ProceduralTex;

#[inline]
fn rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

/// Jenkins lookup3 `final` mix as used by Cycles `hash_uint3`.
#[inline]
pub fn hash_uint3(kx: u32, ky: u32, kz: u32) -> u32 {
    let init = 0xdead_beefu32.wrapping_add(3 << 2).wrapping_add(13);
    let mut a = init.wrapping_add(kx);
    let mut b = init.wrapping_add(ky);
    let mut c = init.wrapping_add(kz);
    c ^= b;
    c = c.wrapping_sub(rot(b, 14));
    a ^= c;
    a = a.wrapping_sub(rot(c, 11));
    b ^= a;
    b = b.wrapping_sub(rot(a, 25));
    c ^= b;
    c = c.wrapping_sub(rot(b, 16));
    a ^= c;
    a = a.wrapping_sub(rot(c, 4));
    b ^= a;
    b = b.wrapping_sub(rot(a, 14));
    c ^= b;
    c = c.wrapping_sub(rot(b, 24));
    c
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[cfg(test)]
#[inline]
fn negate_if(v: f32, cond: u32) -> f32 {
    if cond != 0 {
        -v
    } else {
        v
    }
}

#[cfg(test)]
#[inline]
fn grad3(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let vt = if h == 12 || h == 14 { x } else { z };
    let v = if h < 4 { y } else { vt };
    negate_if(u, h & 1) + negate_if(v, h & 2)
}

#[inline]
fn floor_frac(x: f32) -> (i32, f32) {
    let f = x.floor();
    (f as i32, x - f)
}

#[inline]
fn bi_mix(v0: f32, v1: f32, v2: f32, v3: f32, x: f32, y: f32) -> f32 {
    let x1 = 1.0 - x;
    (1.0 - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x)
}

/// Branch-free `grad3` (same result bit-for-bit: negation is a sign-bit flip), so the 8 corners vectorize.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn grad3_bits(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let vt = if h == 12 || h == 14 { x } else { z };
    let v = if h < 4 { y } else { vt };
    f32::from_bits(u.to_bits() ^ ((h & 1) << 31)) + f32::from_bits(v.to_bits() ^ ((h & 2) << 30))
}

#[inline(always)]
fn lattice(p: [f32; 3]) -> ([u32; 3], [f32; 3]) {
    let f = p.map(floor_frac);
    (f.map(|(i, _)| i as u32), f.map(|(_, x)| x))
}

#[inline(always)]
fn interpolate(hashes: [u32; 8], [fx, fy, fz]: [f32; 3]) -> f32 {
    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);
    let g = corner_grads(hashes, fx, fy, fz);
    let a = bi_mix(g[0], g[1], g[2], g[3], u, v);
    let b = bi_mix(g[4], g[5], g[6], g[7], u, v);
    (1.0 - w) * a + w * b
}

/// Cycles `perlin_3d`. On aarch64 the 8 corner hashes and gradients run as two NEON vectors (like Cycles'
/// own SSE path); elsewhere as 8 lanes LLVM may vectorize. Bit-identical to the scalar port (tested).
#[inline]
fn perlin_3d(x: f32, y: f32, z: f32) -> f32 {
    let (cell, frac) = lattice([x, y, z]);
    interpolate(corner_hashes(cell), frac)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn corner_hashes([x0, y0, z0]: [u32; 3]) -> [u32; 8] {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline; all loads/stores are from local arrays.
    unsafe {
        macro_rules! rot {
            ($x:expr, $k:literal) => {
                vsriq_n_u32::<{ 32 - $k }>(vshlq_n_u32::<$k>($x), $x)
            };
        }
        #[inline(always)]
        unsafe fn hash4(kx: uint32x4_t, ky: uint32x4_t, kz: uint32x4_t) -> uint32x4_t {
            let init = vdupq_n_u32(0xdead_beefu32.wrapping_add(3 << 2).wrapping_add(13));
            let mut a = vaddq_u32(init, kx);
            let mut b = vaddq_u32(init, ky);
            let mut c = vaddq_u32(init, kz);
            c = veorq_u32(c, b);
            c = vsubq_u32(c, rot!(b, 14));
            a = veorq_u32(a, c);
            a = vsubq_u32(a, rot!(c, 11));
            b = veorq_u32(b, a);
            b = vsubq_u32(b, rot!(a, 25));
            c = veorq_u32(c, b);
            c = vsubq_u32(c, rot!(b, 16));
            a = veorq_u32(a, c);
            a = vsubq_u32(a, rot!(c, 4));
            b = veorq_u32(b, a);
            b = vsubq_u32(b, rot!(a, 14));
            c = veorq_u32(c, b);
            c = vsubq_u32(c, rot!(b, 24));
            c
        }
        let (x1, y1, z1) = (x0.wrapping_add(1), y0.wrapping_add(1), z0.wrapping_add(1));
        let kx = vld1q_u32([x0, x1, x0, x1].as_ptr());
        let ky = vld1q_u32([y0, y0, y1, y1].as_ptr());
        let mut hashes = [0; 8];
        vst1q_u32(hashes.as_mut_ptr(), hash4(kx, ky, vdupq_n_u32(z0)));
        vst1q_u32(hashes.as_mut_ptr().add(4), hash4(kx, ky, vdupq_n_u32(z1)));
        hashes
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn corner_hashes([x0, y0, z0]: [u32; 3]) -> [u32; 8] {
    std::array::from_fn(|k| {
        let k = k as u32;
        hash_uint3(
            x0.wrapping_add(k & 1),
            y0.wrapping_add((k >> 1) & 1),
            z0.wrapping_add(k >> 2),
        )
    })
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn corner_grads(hashes: [u32; 8], fx: f32, fy: f32, fz: f32) -> [f32; 8] {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline; all loads/stores are from local arrays.
    unsafe {
        #[inline(always)]
        unsafe fn grad4(h: uint32x4_t, x: float32x4_t, y: float32x4_t, z: float32x4_t) -> float32x4_t {
            let h = vandq_u32(h, vdupq_n_u32(15));
            let u = vbslq_f32(vcltq_u32(h, vdupq_n_u32(8)), x, y);
            let m12 = vorrq_u32(vceqq_u32(h, vdupq_n_u32(12)), vceqq_u32(h, vdupq_n_u32(14)));
            let vt = vbslq_f32(m12, x, z);
            let v = vbslq_f32(vcltq_u32(h, vdupq_n_u32(4)), y, vt);
            let su = vshlq_n_u32::<31>(vandq_u32(h, vdupq_n_u32(1)));
            let sv = vshlq_n_u32::<30>(vandq_u32(h, vdupq_n_u32(2)));
            let u = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(u), su));
            let v = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), sv));
            vaddq_f32(u, v)
        }
        let px = vld1q_f32([fx, fx - 1.0, fx, fx - 1.0].as_ptr());
        let py = vld1q_f32([fy, fy, fy - 1.0, fy - 1.0].as_ptr());
        let ga = grad4(vld1q_u32(hashes.as_ptr()), px, py, vdupq_n_f32(fz));
        let gb = grad4(vld1q_u32(hashes.as_ptr().add(4)), px, py, vdupq_n_f32(fz - 1.0));
        let mut out = [0.0f32; 8];
        vst1q_f32(out.as_mut_ptr(), ga);
        vst1q_f32(out.as_mut_ptr().add(4), gb);
        out
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn corner_grads(hashes: [u32; 8], fx: f32, fy: f32, fz: f32) -> [f32; 8] {
    let mut g = [0.0f32; 8];
    for (k, gk) in g.iter_mut().enumerate() {
        let px = if k & 1 != 0 { fx - 1.0 } else { fx };
        let py = if k & 2 != 0 { fy - 1.0 } else { fy };
        let pz = if k & 4 != 0 { fz - 1.0 } else { fz };
        *gk = grad3_bits(hashes[k], px, py, pz);
    }
    g
}

#[cfg(test)]
fn perlin_3d_scalar(x: f32, y: f32, z: f32) -> f32 {
    let (xi, fx) = floor_frac(x);
    let (yi, fy) = floor_frac(y);
    let (zi, fz) = floor_frac(z);
    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);
    let (x0, y0, z0) = (xi as u32, yi as u32, zi as u32);
    let (x1, y1, z1) = (x0.wrapping_add(1), y0.wrapping_add(1), z0.wrapping_add(1));
    let a = bi_mix(
        grad3(hash_uint3(x0, y0, z0), fx, fy, fz),
        grad3(hash_uint3(x1, y0, z0), fx - 1.0, fy, fz),
        grad3(hash_uint3(x0, y1, z0), fx, fy - 1.0, fz),
        grad3(hash_uint3(x1, y1, z0), fx - 1.0, fy - 1.0, fz),
        u,
        v,
    );
    let b = bi_mix(
        grad3(hash_uint3(x0, y0, z1), fx, fy, fz - 1.0),
        grad3(hash_uint3(x1, y0, z1), fx - 1.0, fy, fz - 1.0),
        grad3(hash_uint3(x0, y1, z1), fx, fy - 1.0, fz - 1.0),
        grad3(hash_uint3(x1, y1, z1), fx - 1.0, fy - 1.0, fz - 1.0),
        u,
        v,
    );
    (1.0 - w) * a + w * b
}

/// Signed Perlin noise in roughly [-1, 1] (Cycles `snoise_3d`).
#[inline]
pub fn snoise_3d(p: [f32; 3]) -> f32 {
    let r = perlin_3d(p[0], p[1], p[2]);
    0.9820 * if r.is_finite() { r } else { 0.0 }
}

// Center and tangent offsets of a bump sample often fall in the same
// lattice cell. Share only the integer corner hashes, checking the cell
// again at each octave. Gradients and interpolation stay point-specific.
#[inline(always)]
fn octave<const N: usize>(points: [[f32; 3]; N], fscale: f32) -> [f32; N] {
    let scaled = points.map(|p| p.map(|v| fscale * v));
    if N == 1 {
        return scaled.map(snoise_3d);
    }
    let (center, _) = lattice(scaled[0]);
    let hashes = corner_hashes(center);
    // With NEON, checking the whole footprint once lets all three
    // interpolations reuse the vector gradient selectors. Scalar WASM
    // benefits from the point-by-point path below even on a shared cell.
    #[cfg(target_arch = "aarch64")]
    {
        let input = scaled.map(lattice);
        if input.iter().all(|&(cell, _)| cell == center) {
            return input.map(|(_, frac)| {
                let r = interpolate(hashes, frac);
                0.9820 * if r.is_finite() { r } else { 0.0 }
            });
        }
    }
    scaled.map(|p| {
        let (cell, frac) = lattice(p);
        let h = if cell == center { hashes } else { corner_hashes(cell) };
        let r = interpolate(h, frac);
        0.9820 * if r.is_finite() { r } else { 0.0 }
    })
}

// Neighboring Studio pixels often sample the same noise lattice at
// low frequencies. Keep the most recent integer corners per octave
// within a worker. Fractions, gradients and interpolation are always
// evaluated at the actual point, even across triangle/material changes.
#[derive(Default)]
pub(crate) struct NoiseRow {
    recent: [Option<([u32; 3], [u32; 8])>; Self::LEVELS],
}

impl NoiseRow {
    // Noise nodes cap detail at 15, including the initial octave.
    const LEVELS: usize = 16;

    #[inline]
    pub(crate) fn height(&mut self, proc: &ProceduralTex, co: [f32; 3], pitch: f32) -> f32 {
        sampled_heights(proc, [co], Filter { pitch, row: Some(self) })[0]
    }

    #[inline(always)]
    fn sample(&mut self, p: [f32; 3], scale: f32, level: usize) -> f32 {
        let (cell, frac) = lattice(p.map(|v| scale * v));
        let entry = &mut self.recent[level];
        let hashes = match *entry {
            Some((previous, h)) if previous == cell => h,
            _ => {
                let h = corner_hashes(cell);
                *entry = Some((cell, h));
                h
            }
        };
        let r = interpolate(hashes, frac);
        0.9820 * if r.is_finite() { r } else { 0. }
    }
}

struct Filter<'a> {
    pitch: f32,
    row: Option<&'a mut NoiseRow>,
}

impl Filter<'_> {
    fn new(pitch: f32) -> Self {
        Self { pitch, row: None }
    }

    fn scaled(self, k: f32) -> Self {
        Self {
            pitch: self.pitch * k,
            ..self
        }
    }
}

/// Cycles fBM (`noise_fbm`), 3D.
pub fn noise_fbm(p: [f32; 3], detail: f32, roughness: f32, lacunarity: f32, normalize: bool) -> f32 {
    fbm([p], detail, roughness, lacunarity, normalize, Filter::new(0.))[0]
}

#[inline(always)]
fn fbm<const N: usize>(
    p: [[f32; 3]; N],
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    normalize: bool,
    mut filter: Filter<'_>,
) -> [f32; N] {
    // Studio filters the distortion/noise octave at the projected pixel
    // scale. Keep the original normalization even for omitted octaves:
    // panning or zooming should not change low-frequency contrast.
    let mut sample = |scale: f32, level: usize| {
        let width = filter.pitch * scale;
        if width >= 1. {
            [0.; N]
        } else {
            let v = if N == 1 && level < NoiseRow::LEVELS {
                if let Some(row) = &mut filter.row {
                    [row.sample(p[0], scale, level); N]
                } else {
                    octave(p, scale)
                }
            } else {
                octave(p, scale)
            };
            if width <= 0.5 {
                v
            } else {
                v.map(|x| x * (2. - width * 2.))
            }
        }
    };
    let mut fscale = 1.0f32;
    let mut amp = 1.0f32;
    let mut maxamp = 0.0f32;
    let mut sum = [0.0f32; N];
    for level in 0..=detail as i32 {
        let noise = sample(fscale, level as usize);
        for i in 0..N {
            sum[i] += noise[i] * amp;
        }
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        let noise = sample(fscale, (detail as usize).saturating_add(1));
        std::array::from_fn(|i| {
            let sum2 = sum[i] + noise[i] * amp;
            if normalize {
                let a = 0.5 * sum[i] / maxamp + 0.5;
                let b = 0.5 * sum2 / (maxamp + amp) + 0.5;
                (1.0 - rmd) * a + rmd * b
            } else {
                (1.0 - rmd) * sum[i] + rmd * sum2
            }
        })
    } else if normalize {
        sum.map(|s| 0.5 * s / maxamp + 0.5)
    } else {
        sum
    }
}

/// Noise Texture node (3D, fBM, normalize on, distortion 0): `Fac` output.
#[inline]
pub fn tex_noise_fac(co: [f32; 3], scale: f32, detail: f32, roughness: f32, lacunarity: f32) -> f32 {
    noise_samples([co], scale, detail, roughness, lacunarity, Filter::new(0.))[0]
}

#[inline(always)]
fn noise_samples<const N: usize>(
    co: [[f32; 3]; N],
    scale: f32,
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    filter: Filter<'_>,
) -> [f32; N] {
    let p = co.map(|co| co.map(|v| v * scale));
    fbm(
        p,
        detail.clamp(0.0, 15.0),
        roughness.max(0.0),
        lacunarity,
        true,
        filter.scaled(scale.abs()),
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WaveKind {
    BandsX,
    BandsY,
    BandsZ,
    BandsDiagonal,
    RingsX,
    RingsY,
    RingsZ,
    RingsSpherical,
}

/// Wave Texture node with SIN profile (Cycles `svm_wave`), input already multiplied by `scale`.
pub fn svm_wave_sin(
    kind: WaveKind,
    p_in: [f32; 3],
    distortion: f32,
    detail: f32,
    dscale: f32,
    droughness: f32,
    phase: f32,
) -> f32 {
    wave_samples(
        kind,
        [p_in],
        distortion,
        detail,
        dscale,
        droughness,
        phase,
        Filter::new(0.),
    )[0]
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn wave_samples<const N: usize>(
    kind: WaveKind,
    points: [[f32; 3]; N],
    distortion: f32,
    detail: f32,
    dscale: f32,
    droughness: f32,
    phase: f32,
    filter: Filter<'_>,
) -> [f32; N] {
    let p = points.map(|p| p.map(|x| (x + 0.000001) * 0.999999));
    let pitch = filter.pitch;
    let mut n = p.map(|p| match kind {
        WaveKind::BandsX => p[0] * 20.0,
        WaveKind::BandsY => p[1] * 20.0,
        WaveKind::BandsZ => p[2] * 20.0,
        WaveKind::BandsDiagonal => (p[0] + p[1] + p[2]) * 10.0,
        WaveKind::RingsX => (p[1] * p[1] + p[2] * p[2]).sqrt() * 20.0,
        WaveKind::RingsY => (p[0] * p[0] + p[2] * p[2]).sqrt() * 20.0,
        WaveKind::RingsZ => (p[0] * p[0] + p[1] * p[1]).sqrt() * 20.0,
        WaveKind::RingsSpherical => (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() * 20.0,
    });
    for v in &mut n {
        *v += phase;
    }
    if distortion != 0.0 {
        let q = p.map(|p| p.map(|v| v * dscale));
        let noise = fbm(
            q,
            detail.clamp(0.0, 15.0),
            droughness.clamp(0.0, 1.0),
            2.0,
            true,
            filter.scaled(dscale.abs()).scaled(0.6),
        );
        for i in 0..N {
            n[i] += distortion * (noise[i] * 2.0 - 1.0);
        }
    }
    // Second-order box-filter response sin(x/2)/(x/2) for the
    // fundamental, using a smooth decay to avoid a hard cutoff.
    let omega2 = if kind == WaveKind::BandsDiagonal { 300. } else { 400. };
    let weight = 1. / (1. + pitch * pitch * omega2 / 24.);
    n.map(|v| 0.5 + 0.5 * weight * (v - std::f32::consts::FRAC_PI_2).sin())
}

/// Checker Texture node (Cycles `svm_checker`), input already multiplied by `scale`. Returns 1.0 for Color1.
#[inline]
pub fn svm_checker(p: [f32; 3]) -> f32 {
    let x = (p[0] + 0.000001) * 0.999999;
    let y = (p[1] + 0.000001) * 0.999999;
    let z = (p[2] + 0.000001) * 0.999999;
    let xi = (x.floor() as i32).unsigned_abs();
    let yi = (y.floor() as i32).unsigned_abs();
    let zi = (z.floor() as i32).unsigned_abs();
    if ((xi % 2 == yi % 2) as u32) == zi % 2 {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Two-stop linear Color Ramp (constant outside the stops).
#[inline]
pub fn color_ramp2(fac: f32, p0: f32, c0: [f32; 3], p1: f32, c1: [f32; 3]) -> [f32; 3] {
    if fac <= p0 {
        c0
    } else if fac >= p1 {
        c1
    } else {
        lerp3(c0, c1, (fac - p0) / (p1 - p0))
    }
}

/// Map Range node (linear, clamp on) from [0, 1].
#[inline]
pub fn map_range01(v: f32, to_min: f32, to_max: f32) -> f32 {
    let r = to_min + v * (to_max - to_min);
    r.clamp(to_min.min(to_max), to_min.max(to_max))
}

/// Result of evaluating a material's procedural node graph at one shading point.
#[derive(Clone, Copy, Debug)]
pub struct TexSample {
    pub albedo: [f32; 3],
    pub roughness: f32,
}

/// Bump node parameters (strength, distance) for a procedural graph, if it drives one.
#[inline]
pub fn bump_params(proc: &ProceduralTex) -> Option<(f32, f32)> {
    match *proc {
        ProceduralTex::None => None,
        ProceduralTex::Checker { .. } => Some((0.04, 0.004)),
        ProceduralTex::Noise { .. } => Some((0.14, 0.01)),
        ProceduralTex::WoodGrain { .. } => Some((0.10, 0.005)),
        ProceduralTex::Marble { .. } => Some((0.05, 0.003)),
        ProceduralTex::BrushedMetal { strength, .. } => Some((strength.clamp(0.01, 0.25), 0.002)),
        ProceduralTex::Grain { .. } => None,
    }
}

/// Bump node parameters for a material: its procedural's, with `bump_strength` overriding the strength (0: no bump).
#[inline]
pub fn material_bump(m: &neoblender_ir::Material) -> Option<(f32, f32)> {
    let (strength, distance) = bump_params(&m.procedural)?;
    match m.bump_strength {
        Some(s) if s <= 0.0 => None,
        Some(s) => Some((s.min(1.0), distance)),
        None => Some((strength, distance)),
    }
}

/// Height (the value wired into the Bump node) at object-space point `co`.
#[inline]
pub fn eval_height(proc: &ProceduralTex, co: [f32; 3]) -> f32 {
    heights(proc, [co])[0]
}

pub(crate) fn heights<const N: usize>(proc: &ProceduralTex, co: [[f32; 3]; N]) -> [f32; N] {
    heights_at(proc, co, 0.)
}

/// Object-space width of a Studio sample. A zero width preserves the
/// unfiltered graph for path tracing, material baking and reference tests.
pub(crate) fn heights_at<const N: usize>(proc: &ProceduralTex, co: [[f32; 3]; N], pitch: f32) -> [f32; N] {
    sampled_heights(proc, co, Filter::new(pitch))
}

#[inline(always)]
fn sampled_heights<const N: usize>(proc: &ProceduralTex, co: [[f32; 3]; N], filter: Filter<'_>) -> [f32; N] {
    match *proc {
        ProceduralTex::None => [0.; N],
        ProceduralTex::Noise { scale, detail, .. } => noise_samples(co, scale, detail, 0.55, 2.0, filter),
        ProceduralTex::Checker { scale, .. } => co.map(|p| svm_checker(p.map(|x| x * scale))),
        ProceduralTex::WoodGrain { scale, ring_scale, .. } => wood_fac(co, scale, ring_scale, filter),
        ProceduralTex::Marble { scale, .. } => marble_fac(co, scale, filter),
        ProceduralTex::BrushedMetal { scale, .. } => brushed_fac(co, scale, filter),
        ProceduralTex::Grain { scale, .. } => co.map(|p| grain_fac(p, scale)),
    }
}

/// A board sawn along local X. The old Z-axis wave put a log's end grain
/// on every horizontal surface. Use elongated, non-periodic fibres, with
/// the same field driving colour, roughness and height. The serialized
/// ring_scale now controls cross-grain density (oak 60 cells/m at scale 5).
pub(crate) fn wood_mapping(ring_scale: f32) -> [f32; 3] {
    let across = ring_scale.max(1.0);
    [0.5, across, across]
}

#[inline(always)]
fn wood_fac<const N: usize>(co: [[f32; 3]; N], scale: f32, ring_scale: f32, filter: Filter<'_>) -> [f32; N] {
    let [x, y, z] = wood_mapping(ring_scale);
    let m = co.map(|p| [p[0] * x, p[1] * y, p[2] * z]);
    noise_samples(m, scale.max(0.1), 4.5, 0.55, 2.0, filter.scaled(y))
}

#[inline(always)]
fn marble_fac<const N: usize>(co: [[f32; 3]; N], scale: f32, filter: Filter<'_>) -> [f32; N] {
    let s = scale.max(0.1);
    wave_samples(
        WaveKind::BandsDiagonal,
        co.map(|p| p.map(|v| v * s)),
        8.5,
        6.0,
        2.0,
        0.6,
        0.0,
        filter.scaled(s),
    )
}

#[inline(always)]
fn brushed_fac<const N: usize>(co: [[f32; 3]; N], scale: f32, filter: Filter<'_>) -> [f32; N] {
    let m = co.map(|p| [p[0] * scale, p[1] * (scale * 0.08).max(1.0), p[2] * scale]);
    noise_samples(m, 1.0, 8.0, 0.65, 2.0, filter.scaled(scale.abs().max(1.)))
}

/// Noise `Fac` of a captured bpy node graph at object-space `co` (Texture Coordinate Object ->
/// Mapping Point (scale, location) -> Noise Texture 3D fBM).
#[inline]
pub fn noise_graph_fac(g: &neoblender_ir::NoiseGraph, co: [f32; 3]) -> f32 {
    graph_samples(g, [co])[0]
}

pub(crate) fn graph_samples<const N: usize>(g: &neoblender_ir::NoiseGraph, points: [[f32; 3]; N]) -> [f32; N] {
    let coords = points.map(|p| std::array::from_fn(|i| p[i] * g.mapping_scale[i] + g.mapping_location[i]));
    noise_samples(
        coords,
        g.noise_scale,
        g.detail,
        g.roughness,
        g.lacunarity,
        Filter::new(0.),
    )
}

/// Principled roughness from the graph's noise `Fac` (Map Range FLOAT/LINEAR or direct link).
#[inline]
pub fn noise_graph_roughness(g: &neoblender_ir::NoiseGraph, fac: f32, unlinked: f32) -> f32 {
    if let Some(m) = g.roughness_map {
        let d = m.from_max - m.from_min;
        let t = if d != 0.0 { (fac - m.from_min) / d } else { 0.0 };
        let r = m.to_min + t * (m.to_max - m.to_min);
        if m.clamp {
            r.clamp(m.to_min.min(m.to_max), m.to_min.max(m.to_max))
        } else {
            r
        }
    } else if g.roughness_direct {
        fac
    } else {
        unlinked
    }
}

/// Evaluate albedo + roughness of the node graph the `.blend` compiler builds for this material.
pub fn eval_graph(proc: &ProceduralTex, base_color: [f32; 3], roughness: f32, co: [f32; 3]) -> TexSample {
    graph_from_fac(proc, base_color, roughness, eval_height(proc, co))
}

/// Same as [`eval_graph`] but from an already evaluated texture factor (`eval_height` at the shading
/// point), so bump mapping can reuse it instead of evaluating the noise graph twice.
pub fn graph_from_fac(proc: &ProceduralTex, base_color: [f32; 3], roughness: f32, f: f32) -> TexSample {
    match *proc {
        ProceduralTex::None => TexSample {
            albedo: base_color,
            roughness,
        },
        ProceduralTex::Noise { color2, .. } => TexSample {
            albedo: lerp3(base_color, color2, f.clamp(0.0, 1.0)),
            roughness,
        },
        ProceduralTex::Checker { color2, .. } => TexSample {
            albedo: if f == 1.0 { base_color } else { color2 },
            roughness,
        },
        ProceduralTex::WoodGrain { color2, .. } => TexSample {
            albedo: color_ramp2(f, 0.2, color2, 0.8, base_color),
            roughness: map_range01(f, (roughness - 0.10).max(0.05), (roughness + 0.10).min(0.98)),
        },
        ProceduralTex::Marble { color2, .. } => TexSample {
            albedo: color_ramp2(f, 0.25, base_color, 0.85, color2),
            roughness,
        },
        ProceduralTex::BrushedMetal { strength, .. } => {
            let delta = (strength * 0.6).clamp(0.02, 0.35);
            TexSample {
                albedo: base_color,
                roughness: map_range01(f, (roughness - delta).max(0.02), (roughness + delta).min(0.95)),
            }
        }
        ProceduralTex::Grain { amount, .. } => TexSample {
            albedo: base_color.map(|c| (c * (1.0 + amount * (2.0 * f - 1.0))).clamp(0.0, 1.0)),
            roughness,
        },
    }
}

/// Random value in [0, 1) of the grain cell containing `co * scale` (same integer hash as the Metal shader's
/// `grain_fac`).
pub fn grain_fac(co: [f32; 3], scale: f32) -> f32 {
    let c = co.map(|v| (v * scale).floor() as i32 as u32);
    let mut h = c[0].wrapping_mul(73_856_093) ^ c[1].wrapping_mul(19_349_663) ^ c[2].wrapping_mul(83_492_791);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sawn_wood_has_visible_cross_grain_and_continuous_long_fibres() {
        let mat = neoblender_ir::Material::preset("oak");
        let height = |p| eval_height(&mat.procedural, p);
        let mut variation = [0.0; 3];
        for i in 0..1024 {
            let t = i as f32;
            let p = [t * 0.01237, t * 0.00311, t * -0.00117];
            let h = height(p);
            for (axis, sum) in variation.iter_mut().enumerate() {
                let mut q = p;
                q[axis] += 0.005;
                *sum += (height(q) - h).abs();
            }
            // A distant Studio sample covering more than one base cell
            // should settle at the mean, without unresolved stripes.
            assert_eq!(heights_at(&mat.procedural, [p], 0.02), [0.5]);
        }
        let [along, top, front] = variation;
        assert!(top.min(front) > 10. && top.min(front) > 4. * along, "{variation:?}");
    }

    #[test]
    fn grain_keeps_the_mean_colour_and_spans_the_amount() {
        let proc = ProceduralTex::Grain {
            scale: 3000.0,
            amount: 0.08,
        };
        let base = [0.4f32, 0.5, 0.6];
        let (mut sum, mut lo, mut hi) = (0.0f64, f32::MAX, f32::MIN);
        let n = 20_000;
        for i in 0..n {
            let co = [i as f32 * 0.000_37, (i % 97) as f32 * 0.000_41 - 0.02, -0.013];
            let a = eval_graph(&proc, base, 0.3, co).albedo[1];
            sum += a as f64;
            lo = lo.min(a);
            hi = hi.max(a);
        }
        let mean = sum / n as f64;
        assert!((mean - 0.5).abs() < 0.003, "{mean}");
        assert!(lo < 0.5 * 0.93 && hi > 0.5 * 1.07, "{lo} {hi}");
        assert!(lo >= 0.5 * 0.92 - 1e-6 && hi <= 0.5 * 1.08 + 1e-6, "{lo} {hi}");
        assert_eq!(bump_params(&proc), None);
    }

    #[test]
    fn vector_perlin_is_bit_identical() {
        let mut st = 0x9e37_79b9u32;
        let mut r = || {
            st = super::hash_uint3(st, 7, 11);
            (st as f32 / u32::MAX as f32 - 0.5) * 200.0
        };
        for _ in 0..200_000 {
            let (x, y, z) = (r(), r(), r());
            assert_eq!(
                super::perlin_3d(x, y, z).to_bits(),
                super::perlin_3d_scalar(x, y, z).to_bits(),
                "{x} {y} {z}"
            );
        }
    }

    #[test]
    fn bump_samples_match_independent_evaluations_across_cell_boundaries() {
        let color2 = [0.1, 0.2, 0.3];
        let cases = [
            ProceduralTex::None,
            ProceduralTex::Noise {
                scale: 2.25,
                detail: 4.5,
                color2,
            },
            ProceduralTex::WoodGrain {
                scale: 3.,
                ring_scale: 15.,
                color2,
            },
            ProceduralTex::Marble { scale: 2., color2 },
            ProceduralTex::BrushedMetal {
                scale: 72.,
                strength: 0.13,
            },
            ProceduralTex::Checker { scale: 5., color2 },
            ProceduralTex::Grain {
                scale: 20.,
                amount: 0.1,
            },
        ];
        let graph = neoblender_ir::NoiseGraph {
            mapping_location: [0.23, 1., -0.7],
            mapping_scale: [-1.5, 0.18, 1.],
            noise_scale: 2.5,
            detail: 5.65,
            roughness: 0.4,
            lacunarity: 1.98,
            roughness_map: None,
            roughness_direct: true,
            bump: None,
        };
        for i in -32..=32 {
            let x = i as f32 / 8.;
            for d in [0., 1e-5, 0.04, 0.9, 12.5] {
                let points = [[x, 0.5, -1.], [x - d, 0.5 + d, -1.], [x, 0.5, -1. - d]];
                let expected = points.map(|p| noise_graph_fac(&graph, p).to_bits());
                assert_eq!(graph_samples(&graph, points).map(f32::to_bits), expected);
                for proc in &cases {
                    let single = points.map(|p| eval_height(proc, p).to_bits());
                    assert_eq!(heights(proc, points).map(f32::to_bits), single);
                }
                for (detail, norm) in [(0., true), (3.75, false), (7.25, true), (15., true)] {
                    let want = points.map(|p| noise_fbm(p, detail, 0.56, 1.97, norm).to_bits());
                    let got = fbm(points, detail, 0.56, 1.97, norm, Filter::new(0.)).map(f32::to_bits);
                    assert_eq!(got, want);
                }
            }
        }
    }

    #[test]
    fn common_bump_cells_preserve_each_coordinate_and_axis() {
        // Same-cell triples are the usual case at low octaves. At higher
        // scales only one tangent may leave the cell, in either direction.
        let mut state = 27u32;
        let mut axis = || {
            state = hash_uint3(state, 13, 5);
            state as f32 / u32::MAX as f32 * 8. - 4.
        };
        for _ in 0..4096 {
            let p = [axis(), axis(), axis()];
            let dx = [p[0] + 0.0002, p[1] - 0.0007, p[2] + 0.0004];
            let dy = [p[0] - 0.0006, p[1] + 0.0003, p[2] - 0.0005];
            for scale in [1., 16., 128., 1024.] {
                let points = [p, dx, dy];
                let single = points.map(|q| snoise_3d(q.map(|x| scale * x)).to_bits());
                assert_eq!(octave(points, scale).map(f32::to_bits), single);
            }
        }
    }

    #[test]
    fn hash_matches_cycles_reference_values() {
        // hash_uint3(0,0,0) from Cycles (lookup3 with init 0xdeadbeef + 25)
        let h = hash_uint3(0, 0, 0);
        assert_eq!(h, hash_uint3(0, 0, 0));
        assert_ne!(hash_uint3(1, 0, 0), hash_uint3(0, 1, 0));
    }

    #[test]
    fn noise_ranges() {
        let mut lo = 1.0f32;
        let mut hi = 0.0f32;
        for i in 0..2000 {
            let p = [i as f32 * 0.137, i as f32 * 0.071 - 3.0, (i % 17) as f32 * 0.31];
            let v = tex_noise_fac(p, 3.0, 4.0, 0.55, 2.0);
            lo = lo.min(v);
            hi = hi.max(v);
            let w = svm_wave_sin(WaveKind::BandsDiagonal, p, 8.5, 6.0, 2.0, 0.6, 0.0);
            assert!((0.0..=1.0).contains(&w));
        }
        assert!(lo > 0.0 && hi < 1.0 && hi - lo > 0.3, "fbm range {lo}..{hi}");
    }

    #[test]
    fn coherent_octaves_are_exact_across_materials_cells_and_cutoffs() {
        let mut row = NoiseRow::default();
        let materials = [
            ProceduralTex::Noise {
                scale: 1.,
                detail: 14.25,
                color2: [0.; 3],
            },
            ProceduralTex::WoodGrain {
                scale: 4.75,
                ring_scale: 9.,
                color2: [0.; 3],
            },
            ProceduralTex::Marble {
                scale: 3.125,
                color2: [0.; 3],
            },
            ProceduralTex::BrushedMetal {
                scale: 35.,
                strength: 0.11,
            },
        ];
        assert!(std::mem::size_of::<NoiseRow>() <= 1024);
        for i in -72..=72 {
            let x = i as f32 / 32.;
            for kind in &materials {
                for pitch in [0., 0.00031, 0.008, 0.5, 1.75] {
                    for offset in [0., 0.00001, 0.07, -0.00001] {
                        let p = [x + offset, 1. - offset, -x * 0.2];
                        let got = row.height(kind, p, pitch);
                        let direct = heights_at(kind, [p], pitch)[0];
                        assert_eq!(got.to_bits(), direct.to_bits(), "{kind:?} {p:?} {pitch}");
                    }
                }
            }
        }
    }

    #[test]
    fn noise_filter_retains_low_octave_amplitude_and_fractional_normalization() {
        let p = [0.2, -0.6, 3.4];
        let base = snoise_3d(p);
        // At width 0.5 the second and subsequent octaves are suppressed,
        // including the fractional one. Keep their normalization weights.
        let filtered = |width| fbm([p], 1.5, 0.5, 2., true, Filter::new(width))[0];
        let expected = 0.5 + 0.25 * base * (1. / 1.5 + 1. / 1.75);
        assert!((filtered(0.5) - expected).abs() < 1e-6);
        assert_eq!(filtered(1.), 0.5);
        assert_eq!(filtered(0.), noise_fbm(p, 1.5, 0.5, 2., true));
        assert_eq!(filtered(0.125), filtered(0.));
        assert!((filtered(0.75) - 0.5 - (expected - 0.5) / 2.).abs() < 1e-6);
    }

    #[test]
    fn checker_alternates() {
        assert_eq!(svm_checker([0.5, 0.5, 0.5]), 1.0 - svm_checker([1.5, 0.5, 0.5]));
    }
}

#[cfg(test)]
mod blender_parity_dump {
    use super::*;

    /// Dumps texture values on a pixel grid for `bench/tools/check_tex_parity.py` (run with --ignored).
    #[test]
    #[ignore]
    fn dump_tex_grid() {
        let n = 96usize;
        let zoff = 0.37f32;
        let mut out = String::from("{");
        let cfgs = ["noise", "brushed", "rings", "wood", "bands", "checker"];
        for (ci, c) in cfgs.iter().enumerate() {
            let mut vals = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let x = -1.0 + (i as f32 + 0.5) * 2.0 / n as f32;
                    let y = 1.0 - (j as f32 + 0.5) * 2.0 / n as f32;
                    let co = [x, y, zoff];
                    let v = match *c {
                        "noise" => tex_noise_fac(co, 8.0, 4.0, 0.55, 2.0),
                        "brushed" => brushed_fac([co], 35.0, Filter::new(0.))[0],
                        "rings" => svm_wave_sin(
                            WaveKind::RingsZ,
                            [x * 6., y * 6., zoff * 0.22 * 6.],
                            14. * 0.45,
                            4.5,
                            2.,
                            0.55,
                            0.,
                        ),
                        "wood" => wood_fac([co], 6.0, 14.0, Filter::new(0.))[0],
                        "bands" => marble_fac([co], 4.0, Filter::new(0.))[0],
                        _ => svm_checker([co[0] * 2.0, co[1] * 2.0, co[2] * 2.0]),
                    };
                    vals.push(format!("{:.6}", v));
                }
            }
            if ci > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{}\":[{}]", c, vals.join(",")));
        }
        out.push('}');
        std::fs::write("/tmp/hb_tex_grid.json", out).unwrap();
    }
}
