//! Metal backend for the path tracer (macOS, Apple GPUs with ray-tracing support).
//!
//! `metal_pt.metal` is a line-by-line port of the CPU tracer in `pathtracer.rs`; this file uploads the
//! prepared scene (the same triangles, materials, light set, world map and lookup tables the CPU path
//! uses), builds a hardware acceleration structure and accumulates samples on the GPU. Denoising and the
//! view transform stay on the CPU path, so both devices share them.
//!
//! Geometry is split into two acceleration-structure geometries: opaque triangles, and triangles whose
//! material has alpha transparency (non-opaque, so shadow rays can see them as candidates and multiply
//! their pass-through fraction, like `Bvh4::transmittance`).

mod emitter_tree;
mod initial;
mod preview;
mod refit;

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use neoblender_ir::ProceduralTex;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::*;

use crate::metal_still::{Attempt, Passes};
use crate::microfacet::tables;
use crate::pathtracer::{filter_table, Ctx, LightShape};
use crate::sampler::SOBOL_BYTES;

// Optional cold-start instrumentation. The PSO and library can be created by
// a prewarm thread, so emit their own intervals rather than timing gpu() waits.
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NB_FIRST_FRAME_TIMING").is_some())
}

struct Stage(&'static str, Option<std::time::Instant>);
impl Stage {
    fn start(label: &'static str) -> Self {
        Self(label, timing().then(std::time::Instant::now))
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        if let Some(start) = self.1 {
            eprintln!("NB_STAGE {} {:.6}", self.0, start.elapsed().as_secs_f64() * 1000.);
        }
    }
}

const SRC: &str = include_str!("metal_pt.metal");
const PRECOMPILED_LIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal_pt.metallib"));
/// Paths per command buffer: big enough that path regeneration keeps SIMD lanes busy, small enough that a
/// command buffer stays far below the GPU watchdog (~100 ms on the slowest showcase scene).
const PATHS_PER_DISPATCH: usize = 8_000_000;

type ContactBuffers = (Vec<(f32, [f32; 3])>, Vec<u32>);

fn paired_flags(tris: &[crate::bvh::PackedTri], mats: &[MatG]) -> ContactBuffers {
    contact_update(tris, mats, false).expect("initial contact buffers")
}

// If neither snapshot has an exact partner, the flags depend only on the
// material ids. An incremental session never changes the material table.
fn contact_update(tris: &[crate::bvh::PackedTri], mats: &[MatG], was_isolated: bool) -> Option<ContactBuffers> {
    contact_buffers(tris, mats, was_isolated, &mut false)
}

fn contact_buffers(
    tris: &[crate::bvh::PackedTri],
    mats: &[MatG],
    was_isolated: bool,
    isolated: &mut bool,
) -> Option<ContactBuffers> {
    let glass = |i: u32| mats[i as usize].p1[2] > 1e-5;
    *isolated = crate::contact_pair::isolated_dielectrics(tris, glass);
    if *isolated {
        if was_isolated {
            if neoblender_ir::envvar::var_os("CONTACT_STATS").is_some() {
                eprintln!("nb: contact metadata reused (no opposing pair)");
            }
            return None;
        }
        // build_metal assigns 1 to every glass face when no exact pair exists.
        // Skip allocating two partner vectors per face and a global x sweep.
        let flags = tris
            .iter()
            .map(|t| (u8::from(glass(t.mat_idx)) as f32, [0.; 3]))
            .collect();
        return Some((flags, vec![0; tris.len().max(1)]));
    }
    let pairs = crate::contact_pair::build_metal(tris, glass);
    let flags = pairs.flags;
    if neoblender_ir::envvar::var_os("CONTACT_STATS").is_some() {
        eprintln!(
            "nb: contact candidates near={} paired={} of {}",
            flags.iter().filter(|&&v| v == 1.).count(),
            flags.iter().filter(|&&v| v == 2.).count(),
            flags.len()
        );
    }
    let n_tris = tris.len();
    let mut flat_partners = vec![0u32; n_tris];
    let per_tri = flags
        .into_iter()
        .zip(pairs.partners)
        .zip(pairs.near_partners)
        .enumerate()
        .map(|(source, ((flag, partners), near))| {
            let data = [0.; 3];
            if flag == 2. && !partners.is_empty() {
                let bounds = crate::contact_pair::partner_bounds(tris, source, &partners);
                if partners.len() <= 255 && flat_partners.len() < (1 << 24) {
                    let off = flat_partners.len() as u32;
                    let cnt = partners.len() as u32;
                    flat_partners[source] = (off << 8) | cnt;
                    flat_partners.extend_from_slice(&partners);
                    (3., bounds)
                } else {
                    (flag, bounds)
                }
            } else if flag == 1. && !near.is_empty() {
                (flag, crate::contact_pair::partner_bounds(tris, source, &near))
            } else {
                (flag, data)
            }
        })
        .collect();
    if flat_partners.is_empty() {
        flat_partners.push(0);
    }
    Some((per_tri, flat_partners))
}

/// Resident metadata is valid until the changed triangle bounds can reach a
/// dielectric interface, or the numerical displacement bound changes. This
/// conservative check uses the *union* of the old and new bounds, so a pair
/// which moves away is invalidated as well. No scene-specific object names.
struct ContactCache {
    glass_overall: ([f32; 3], [f32; 3]),
    /// Conservative 8x8x8 occupancy bitset over `glass_overall` (expanded by margin).
    glass_grid: [u64; 8],
    glass_inv_cell: [f32; 3],
    glass_bounds: Vec<([f32; 3], [f32; 3])>,
    scale: f32,
}
impl ContactCache {
    fn new(tris: &[crate::bvh::PackedTri], mats: &[MatG]) -> Self {
        Self::from_palette(tris, |i| mats[i as usize].p1[2] > 1e-5)
    }

    fn from_palette(tris: &[crate::bvh::PackedTri], glass: impl Fn(u32) -> bool) -> Self {
        let mut glass_bounds: Vec<_> = tris.iter().filter(|t| glass(t.mat_idx)).map(|t| t.aabb()).collect();
        glass_bounds.sort_unstable_by(|a, b| a.0[0].total_cmp(&b.0[0]));
        let mut glo = [f32::INFINITY; 3];
        let mut ghi = [f32::NEG_INFINITY; 3];
        for (a, b) in &glass_bounds {
            for k in 0..3 {
                glo[k] = glo[k].min(a[k]);
                ghi[k] = ghi[k].max(b[k]);
            }
        }
        let scale = Self::scale(tris);
        let margin = scale * (512. * f32::EPSILON) + 1. / 65536.;
        let mut glass_grid = [0u64; 8];
        let mut glass_inv_cell = [0.0f32; 3];
        if !glass_bounds.is_empty() {
            for k in 0..3 {
                let span = (ghi[k] - glo[k]).max(1e-6);
                glass_inv_cell[k] = 8.0 / span;
            }
            for &(a, b) in &glass_bounds {
                let lo = [0, 1, 2]
                    .map(|k| (((a[k] - margin - glo[k]) * glass_inv_cell[k]).floor() as i32).clamp(0, 7) as usize);
                let hi = [0, 1, 2]
                    .map(|k| (((b[k] + margin - glo[k]) * glass_inv_cell[k]).floor() as i32).clamp(0, 7) as usize);
                for z in lo[2]..=hi[2] {
                    for y in lo[1]..=hi[1] {
                        for x in lo[0]..=hi[0] {
                            let bit = z * 64 + y * 8 + x;
                            glass_grid[bit >> 6] |= 1u64 << (bit & 63);
                        }
                    }
                }
            }
        }
        Self {
            glass_overall: (glo, ghi),
            glass_grid,
            glass_inv_cell,
            glass_bounds,
            scale,
        }
    }
    fn scale(tris: &[crate::bvh::PackedTri]) -> f32 {
        tris.iter()
            .map(|t| t.aabb())
            .flat_map(|(a, b)| a.into_iter().chain(b))
            .map(f32::abs)
            .fold(1., f32::max)
    }
    fn invalidated(
        &self,
        tris: &[crate::bvh::PackedTri],
        old: &[TriV],
        mats: &[MatG],
        dirty: &[std::ops::Range<usize>],
        scale: Option<f32>,
    ) -> bool {
        if self.glass_bounds.is_empty() {
            return false;
        }
        if scale.unwrap_or_else(|| Self::scale(tris)) != self.scale {
            return true;
        }
        let margin = self.scale * (512. * f32::EPSILON) + 1. / 65536.;
        let (glo, ghi) = self.glass_overall;
        for r in dirty {
            for i in r.clone() {
                let t = &tris[i];
                if mats[t.mat_idx as usize].p1[2] > 1e-5 {
                    return true;
                }
                let (a, b) = t.aabb();
                let v = old[i];
                let mut lo = a;
                let mut hi = b;
                for k in 0..3 {
                    let v0 = v.v0[k];
                    let v1 = v0 + v.e1[k];
                    let v2 = v0 + v.e2[k];
                    lo[k] = lo[k].min(v0).min(v1).min(v2);
                    hi[k] = hi[k].max(v0).max(v1).max(v2);
                }
                if (0..3).any(|k| glo[k] > hi[k] + margin || ghi[k] < lo[k] - margin) {
                    continue;
                }
                let clo = [0, 1, 2].map(|k| {
                    (((lo[k] - margin - glo[k]) * self.glass_inv_cell[k]).floor() as i32).clamp(0, 7) as usize
                });
                let chi = [0, 1, 2].map(|k| {
                    (((hi[k] + margin - glo[k]) * self.glass_inv_cell[k]).floor() as i32).clamp(0, 7) as usize
                });
                let mut cell_hit = false;
                'grid: for z in clo[2]..=chi[2] {
                    let row = self.glass_grid[z];
                    if row == 0 {
                        continue;
                    }
                    let xmask = (((1u64 << (chi[0] - clo[0] + 1)) - 1) << clo[0]) as u64;
                    for y in clo[1]..=chi[1] {
                        if (row & (xmask << (y * 8))) != 0 {
                            cell_hit = true;
                            break 'grid;
                        }
                    }
                }
                if !cell_hit {
                    continue;
                }
                for &(ga, gb) in &self.glass_bounds {
                    if ga[0] > hi[0] + margin {
                        break;
                    }
                    if (0..3).all(|k| ga[k] <= hi[k] + margin && gb[k] >= lo[k] - margin) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Camera parameters resolved by the caller (same values the CPU loop uses).
pub(crate) struct Camera {
    pub eye: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub half_w: f32,
    pub half_h: f32,
    pub aperture: f32,
    pub focus: f32,
}

// A moving lens can change indirect visibility anywhere. Even outside its
// projection we never merge its previous radiance. For a few small, in-view
// refractors the old frame may guide *sample allocation* on stable regions.
// Swept AABBs for sampling are always measured against the preceding
// displayed frame. Contact updates separately compare the slot being patched.
// If tracking overflows, fall back to a full trace.
const MAX_GLASS_GUARDS: usize = 16;
#[derive(Default)]
struct MovingGlass {
    swept: Vec<(u32, [f32; 3], [f32; 3])>,
    overflow: bool,
}
impl MovingGlass {
    fn include(&mut self, obj: u32, lo: [f32; 3], hi: [f32; 3], old: TriV) {
        let entry = if let Some(i) = self.swept.iter().position(|t| t.0 == obj) {
            &mut self.swept[i]
        } else if self.swept.len() == MAX_GLASS_GUARDS {
            self.overflow = true;
            return;
        } else {
            self.swept.push((obj, lo, hi));
            self.swept.last_mut().unwrap()
        };
        for k in 0..3 {
            let a = old.v0[k];
            let b = a + old.e1[k];
            let c = a + old.e2[k];
            if ![a, b, c, lo[k], hi[k]].into_iter().all(f32::is_finite) {
                self.overflow = true;
            }
            entry.1[k] = entry.1[k].min(lo[k]).min(a).min(b).min(c);
            entry.2[k] = entry.2[k].max(hi[k]).max(a).max(b).max(c);
        }
    }

    // Project all 8 corners since a near crossing invalidates a 2D bound.
    // Include a halo for subpixel filtering and indirect changes close to glass.
    fn project(&self, camera: &Camera, w: u32, h: u32) -> Option<[[f32; 4]; MAX_GLASS_GUARDS]> {
        if self.overflow || self.swept.is_empty() || camera.aperture != 0.0 {
            return None;
        }
        let mut guards = [[0.; 4]; MAX_GLASS_GUARDS];
        for (rect, &(_, lo, hi)) in guards.iter_mut().zip(&self.swept) {
            let mut min = [1.0_f32; 2];
            let mut max = [-1.0_f32; 2];
            for i in 0..8 {
                let d = [0, 1, 2].map(|k| (if i & (1 << k) == 0 { lo[k] } else { hi[k] }) - camera.eye[k]);
                let dot = |v: [f32; 3]| v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
                let z = dot(camera.fwd);
                if z <= 1e-5 {
                    return None;
                }
                let xy = [
                    dot(camera.right) / (z * camera.half_w),
                    -dot(camera.up) / (z * camera.half_h),
                ];
                for k in 0..2 {
                    if !(-1.0..=1.0).contains(&xy[k]) {
                        return None;
                    }
                    min[k] = min[k].min(xy[k]);
                    max[k] = max[k].max(xy[k]);
                }
            }
            let width = w as f32;
            let height = h as f32;
            let size = ((max[0] - min[0]) * width).max((max[1] - min[1]) * height) * 0.5;
            if size > width.min(height) * 0.20 {
                return None;
            }
            let pad = 4. + size;
            *rect = [
                (1. + min[0]) * 0.5 * width - pad,
                (1. + min[1]) * 0.5 * height - pad,
                (1. + max[0]) * 0.5 * width + pad,
                (1. + max[1]) * 0.5 * height + pad,
            ];
        }
        // Overlapping pendulums, lenses, etc. often have large overlapping
        // halos. Count their union once, conservatively rounded to 32x32
        // screen tiles. Every guarded pixel still receives the full budget.
        let mut rows = [0u32; 32];
        for rect in guards.iter().take(self.swept.len()) {
            let tile = |x: f32, n: u32| (x * (32. / n as f32)).clamp(0., 32.);
            let x0 = tile(rect[0], w) as u32;
            let x1 = tile(rect[2], w).ceil() as u32;
            let y0 = tile(rect[1], h) as usize;
            let y1 = tile(rect[3], h).ceil() as usize;
            let bits = ((1u64 << x1) - (1u64 << x0)) as u32;
            for row in &mut rows[y0..y1] {
                *row |= bits;
            }
        }
        (rows.iter().map(|r| r.count_ones()).sum::<u32>() <= 640).then_some(guards)
    }
}

// Queue entries pack the sample count into the upper 8 bits. Retain at
// least half the requested samples and never exceed the user's budget.
fn moving_glass_budget(spp: u32) -> Option<(u32, u32)> {
    if !(12..=128).contains(&spp) {
        return None;
    }
    let base = spp.div_ceil(2).max(8);
    Some((base, spp - base))
}

// Use a complete Sobol power-of-two prefix when it fits between one
// third and one half (rounded up) of the budget. Retain the conservative
// prefix otherwise. Higher uncertainty at a shorter prefix lowers the
// variance threshold for early exit in glass_prefix_stable.
fn adaptive_glass_budget(spp: u32) -> Option<(u32, u32)> {
    let (half, _) = moving_glass_budget(spp)?;
    let prefix = 1 << half.ilog2();
    let base = if prefix * 3 >= spp { prefix } else { half };
    Some((base, spp - base))
}

// Both wavefront dispatches index the same pool as sample * pixel_count + pixel.
// Size once for the larger pass. History can disable adaptive sampling even
// when the environment requested four-sample batches.
fn anim_wf_batch(npx: usize, pass1: u32, refine: u32, adaptive_threshold: f32) -> u32 {
    const WF_MAX_PATHS: usize = 1_310_720;
    ((WF_MAX_PATHS / npx.max(1)) as u32)
        .clamp(1, pass1.max(refine).max(1))
        .min(if adaptive_threshold > 0. { 4 } else { u32::MAX })
}

pub(crate) struct GpuImage {
    /// Per-pixel averages (empty when the Metal denoiser ran and the raw AOVs are not needed).
    pub groups: Vec<Vec<[f32; 3]>>,
    pub depth: Vec<f32>,
    pub color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// Output of the Metal UNet denoiser (`metal_nn`) when requested and successful.
    pub denoised: Option<Vec<[f32; 3]>>,
    /// Wall time from the end of the trace to the denoised image on the CPU (0 without the denoiser).
    pub denoise_ms: f64,
    /// Input scale the Metal UNet used (its autoexposure, or the fixed scale asked for).
    pub denoise_scale: Option<f32>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    width: u32,
    height: u32,
    sample_start: u32,
    sample_count: u32,
    seed: u32,
    max_bounce: u32,
    transport: crate::pathtracer::transport::Transport,
    n_lights: u32,
    n_mesh: u32,
    env_entry: i32,
    mesh_entry: i32,
    env_w: u32,
    env_h: u32,
    env_strength: f32,
    env_total: f32,
    env_solid: u32,
    n_sel: u32,
    env_solid_color: [f32; 4],
    camera_bg: [f32; 4],
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    half_w: f32,
    half_h: f32,
    aperture: f32,
    focus: f32,
    pixel_spread: f32,
    fog_anisotropy: f32,
    has_transparent: u32,
    n_opaque: u32,
    fog_color_density: [f32; 4],
    adaptive_threshold: f32,
    adaptive_min_spp: u32,
    has_cam_motion: u32,
    guide_mode: u32,
    eye1: [f32; 4],
    fwd1: [f32; 4],
    right1: [f32; 4],
    up1: [f32; 4],
    raster_lighting: [f32; 4],
    mesh_sphere: [f32; 4],
    light_irrad: [f32; 4],
    /// Region renders: the buffers (`width x height`) hold frame pixels from (win_x, win_y) of a film_w x film_h
    /// frame, whose coordinates the camera and the samplers use. film_w = 0: the buffers are the whole frame.
    win_x: u32,
    win_y: u32,
    film_w: u32,
    film_h: u32,
    /// Wavefront passes of a region render add their samples in groups of this many (the full frame's pass size);
    /// 0 = the whole pass at once. In the fused kernel this is the first row.
    sample_group: u32,
    pad_g: [u32; 2],
    precise_hit: u32,
    glass_guide: [f32; 4],
    limits: [u32; 4],
    controls: [f32; 4],
    curves: [u32; 4],
    fast_gi: [f32; 4],
    still_budget: [u32; 4],
}

// Prefer a large polished refractor. The sphere is a proposal, never a
// visibility bound. The remaining cosine component retains full support.
fn glass_proposal(tris: &[crate::bvh::PackedTri], mats: &[MatG]) -> [f32; 4] {
    let mut bounds = std::collections::BTreeMap::new();
    for tri in tris {
        let m = &mats[tri.mat_idx as usize];
        if m.p1[2] < 0.5 || m.base[3] > 0.18 {
            continue;
        }
        let aabb = tri.aabb();
        let (lo, hi) = bounds.entry(tri.obj_idx).or_insert(aabb);
        for d in 0..3 {
            lo[d] = lo[d].min(aabb.0[d]);
            hi[d] = hi[d].max(aabb.1[d]);
        }
    }
    let mut guide = [0.; 4];
    for (lo, hi) in bounds.values() {
        let r = (0..3).map(|d| 0.5 * (hi[d] - lo[d])).fold(0f32, f32::max);
        if r.is_finite() && r > guide[3] {
            guide = v4(std::array::from_fn(|d| 0.5 * (hi[d] + lo[d])), r);
        }
    }
    guide
}

/// Convert f32 to IEEE 754 binary16 (half-precision float) for compact GPU vertex normals.
#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mag = b & 0x7fff_ffff;
    // Rebias the exponent and round the entire significand in one add.
    // A carry naturally increments the exponent (including overflow to
    // infinity). Keep the original half-way rule, including for negatives.
    if (0x3880_0000..0x4780_0000).contains(&mag) {
        return sign | (((mag - 0x3800_0000 + 0x1000) >> 13) as u16);
    }
    if mag >= 0x4780_0000 {
        return sign | if mag > 0x7f80_0000 { 0x7e00 } else { 0x7c00 };
    }
    if mag < 0x3300_0000 {
        return sign;
    }
    let mantissa = (mag & 0x007f_ffff) | 0x0080_0000;
    let shift = 113 - (mag >> 23);
    sign | ((((mantissa >> shift) + 0x1000) >> 13) as u16)
}

#[inline]
fn h4(a: [f32; 3]) -> [u16; 4] {
    [f32_to_f16(a[0]), f32_to_f16(a[1]), f32_to_f16(a[2]), 0]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TriG {
    gn: [f32; 4],
    n0: [u16; 4],
    n1: [u16; 4],
    n2: [u16; 4],
    mat: u32,
    obj: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TriV {
    v0: [f32; 4],
    e1: [f32; 4],
    e2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MatG {
    base: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    emis: [f32; 4],
    color2: [f32; 4],
    proc_: u32,
    pscale: f32,
    pa: f32,
    flags: u32,
}

// Separate image-map specialization: the DSL/WF pipelines retain their original
// buffer layouts and never carry texture registers. Texture offsets index RGBA8.
#[repr(C)]
#[derive(Clone, Copy)]
struct ImageDescG {
    info: [u32; 4],
    row0: [f32; 4],
    row1: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TexMatG {
    ids0: [u32; 4],
    ids1: [u32; 4],
    factors: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TexTriG {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TexSceneG {
    bg: [u32; 4],
    fog: [f32; 4],
    fog_color: [f32; 4],
}
struct ChartSlot {
    start: usize,
    capacity: usize,
    descriptors: Vec<usize>,
}
struct TextureBuffers {
    slots: std::collections::HashMap<String, ChartSlot>,
    used: usize,
    pixels: Buffer,
    desc: Buffer,
    mats: Buffer,
    uv: Buffer,
    scene: Buffer,
}
fn tex_triangle(t: &crate::bvh::PackedTri) -> TexTriG {
    let pair = |a: [f32; 2], b: [f32; 2]| [a[0], a[1], b[0], b[1]];
    TexTriG {
        a: pair(t.uv0, t.extra_uv[0]),
        b: pair(t.uv1, t.extra_uv[1]),
        c: pair(t.uv2, t.extra_uv[2]),
    }
}

fn texture_uv(tris: &[crate::bvh::PackedTri]) -> Vec<TexTriG> {
    tris.iter().map(tex_triangle).collect()
}

fn texture_buffers(
    dev: &ProtocolObject<dyn MTLDevice>,
    ctx: &crate::pathtracer::Ctx,
    levels: Option<&std::collections::BTreeMap<usize, crate::textures::LoadedMap>>,
    spare: usize,
    staged_uv: Option<Buffer>,
) -> Result<TextureBuffers, String> {
    use crate::textures::LoadedMap;
    let mut pixels = Vec::<u32>::new();
    let mut slots = std::collections::HashMap::<String, ChartSlot>::new();
    let mut desc = Vec::<ImageDescG>::new();
    let mut add = |map: Option<&LoadedMap>| -> Result<u32, String> {
        let Some(map) = map else { return Ok(u32::MAX) };
        let offset = if let Some(slot) = slots.get_mut(&map.spec.path) {
            slot.descriptors.push(desc.len());
            (slot.start / 4) as u32
        } else {
            let o = u32::try_from(pixels.len()).map_err(|_| "texture atlas exceeds u32")?;
            pixels.extend(
                map.image
                    .rgba
                    .chunks_exact(4)
                    .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            );
            slots.insert(
                map.spec.path.clone(),
                ChartSlot {
                    start: o as usize * 4,
                    capacity: map.image.rgba.len(),
                    descriptors: vec![desc.len()],
                },
            );
            o
        };
        let wrap = |w| match w {
            1000 => 0,
            1002 => 2,
            _ => 1,
        };
        let flags = (map.spec.srgb as u32)
            | ((map.spec.flip_y as u32) << 1)
            | ((map.spec.nearest as u32) << 2)
            | (((map.spec.uv_set == 1) as u32) << 3)
            | (wrap(map.spec.wrap_s) << 4)
            | (wrap(map.spec.wrap_t) << 6);
        let m = map.spec.transform;
        let i = desc.len() as u32;
        desc.push(ImageDescG {
            info: [offset, map.image.width, map.image.height, flags],
            row0: [m[0], m[3], m[6], 0.],
            row1: [m[1], m[4], m[7], 0.],
        });
        Ok(i)
    };
    let mut mats = Vec::with_capacity(ctx.mats.len());
    for mi in &ctx.mats {
        let mut tm = TexMatG {
            ids0: [u32::MAX; 4],
            ids1: [u32::MAX, u32::MAX, u32::MAX, 0],
            factors: [1., 1., 0., 0.],
        };
        if let Some(m) = &mi.maps {
            tm.ids0 = [
                add(m.base.as_ref())?,
                add(m.rough.as_ref())?,
                add(m.metallic.as_ref())?,
                add(m.emission.as_ref())?,
            ];
            tm.ids1 = [
                add(m.alpha.as_ref())?,
                add(m.normal.as_ref())?,
                add(m.ao.as_ref())?,
                1 | ((m.transparent as u32) << 1) | ((m.unlit as u32) << 2),
            ];
            tm.factors = [m.scale[0], m.scale[1], m.ao_strength, m.alpha_test];
        }
        if let Some(map) = levels.and_then(|l| l.get(&mats.len())) {
            let id = add(Some(map))?;
            if id >= 0x00ff_ffff {
                return Err("specular map index overflow".into());
            }
            // Low byte is reserved for texture flags. Zero means no level map.
            tm.ids1[3] |= (id + 1) << 8;
        }
        mats.push(tm);
    }
    let bg = add(ctx.camera_background_map.as_ref())?;
    let mut scene = TexSceneG {
        bg: [bg, 0, 0, 0],
        fog: [0.; 4],
        fog_color: [0.; 4],
    };
    if let Some(fog) = &ctx.raster_fog {
        scene.fog = [fog.near, fog.far, fog.density, 1.];
        scene.fog_color = v4(fog.color, 0.);
    }
    let uv = if let Some(buffer) = staged_uv {
        debug_assert_eq!(spare, 0);
        debug_assert!(buffer.length() >= ctx.tris.len() * std::mem::size_of::<TexTriG>());
        if timing() {
            eprintln!("NB_STAGE staged_uv 1");
        }
        Some(buffer)
    } else if spare == 0 && ctx.tris.len() >= 65536 && std::env::var_os("NB_FIRST_FRAME_SHARED_UPLOAD").is_some() {
        initial::uv(dev, &ctx.tris)
    } else {
        None
    };
    let uv = uv
        .or_else(|| editable_buffer(dev, &texture_uv(&ctx.tris), spare))
        .ok_or("texture uv")?;
    Ok(TextureBuffers {
        slots,
        used: pixels.len() * 4,
        pixels: buf_with(dev, &pixels).ok_or("texture pixels")?,
        desc: buf_with(dev, &desc).ok_or("texture desc")?,
        mats: buf_with(dev, &mats).ok_or("texture mats")?,
        uv,
        scene: buf_with(dev, &[scene]).ok_or("texture scene")?,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LightG {
    kind: u32,
    has_spot: u32,
    group: u32,
    falloff_smooth: f32,
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    d: [f32; 4],
    le: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MeshL {
    tri: u32,
    area: f32,
    pm: f32,
    _pad1: u32,
    le: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Params>() == 512);
const _: () = assert!(std::mem::size_of::<TriG>() == 48);
const _: () = assert!(std::mem::size_of::<MatG>() == 96);
const _: () = assert!(std::mem::size_of::<LightG>() == 96);
const _: () = assert!(std::mem::size_of::<MeshL>() == 32);

fn v4(a: [f32; 3], w: f32) -> [f32; 4] {
    [a[0], a[1], a[2], w]
}

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct AccPool {
    cap_px: usize,
    acc_c: Buffer,
    acc_a: Buffer,
    acc_n: Buffer,
}
// Metal resource handles are thread-safe. A pool entry has a single owner;
// the lease returns it under the mutex only after the last GPU/CPU use.
unsafe impl Send for AccPool {}

// Animation has a bounded number of owned frame accumulators; none may be
// overwritten by another frame while its separate NN queue is still reading.
struct AnimAcc {
    pool: Arc<Mutex<Vec<AccPool>>>,
    acc: Option<AccPool>,
}

impl AnimAcc {
    fn new(g: &Gpu, pool: &Arc<Mutex<Vec<AccPool>>>, npx: usize) -> Result<Self, String> {
        let acc = {
            let mut cache = pool.lock().map_err(|_| "animation acc lock")?;
            cache.iter().position(|p| p.cap_px >= npx).map(|i| cache.swap_remove(i))
        };
        let acc = match acc {
            Some(p) => p,
            None => {
                let mk = || {
                    g.dev
                        .newBufferWithLength_options((npx * 16).max(16), MTLResourceOptions::StorageModeShared)
                        .ok_or("animation acc buffer")
                };
                AccPool {
                    cap_px: npx,
                    acc_c: mk()?,
                    acc_a: mk()?,
                    acc_n: mk()?,
                }
            }
        };
        Ok(Self {
            pool: pool.clone(),
            acc: Some(acc),
        })
    }
}

impl Drop for AnimAcc {
    fn drop(&mut self) {
        if let (Some(acc), Ok(mut cache)) = (self.acc.take(), self.pool.lock()) {
            if cache.len() < 2 {
                cache.push(acc);
            }
        }
    }
}

struct AdaptiveGpu {
    indices: Option<Buffer>,
    half_sum: Buffer,
    active: Buffer,
    own: Buffer,
    count: Buffer,
    check: Pso,
    dilate: Pso,
}
impl AdaptiveGpu {
    fn new(g: &Gpu, npx: usize, compact: bool) -> Result<Self, String> {
        let private = |bytes| {
            g.dev
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or("adaptive buffer")
        };
        Ok(Self {
            indices: compact.then(|| private(npx * 4)).transpose()?,
            half_sum: private(npx * 16)?,
            own: private(npx * 4)?,
            active: buf_with(&g.dev, &vec![1u32; npx]).ok_or("adaptive mask")?,
            count: buf_with(&g.dev, &[0u32]).ok_or("adaptive count")?,
            check: g.make_plain_pso("adaptive_check")?,
            dilate: g.make_plain_pso("adaptive_dilate")?,
        })
    }
    fn check(
        &self,
        g: &Gpu,
        p: &Params,
        c: &Buffer,
        a: &Buffer,
        normals: &Buffer,
        attempt: &Attempt,
    ) -> Result<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, usize), String> {
        let npx = p.width as usize * p.height as usize;
        unsafe {
            (self.count.contents().as_ptr() as *mut u32).write(0);
        }
        let cb = g.queue.commandBuffer().ok_or("adaptive command buffer")?;
        let enc = cb.computeCommandEncoder().ok_or("adaptive encoder")?;
        let bind = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>| unsafe {
            enc.setBytes_length_atIndex(
                NonNull::new(p as *const Params as *mut c_void).unwrap(),
                std::mem::size_of::<Params>(),
                0,
            );
        };
        enc.setComputePipelineState(&self.check);
        bind(&enc);
        unsafe {
            for (i, b) in [c, &self.half_sum, a, &self.active, &self.own, normals]
                .into_iter()
                .enumerate()
            {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: npx,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        let enc = cb.computeCommandEncoder().ok_or("adaptive dilate encoder")?;
        enc.setComputePipelineState(&self.dilate);
        bind(&enc);
        unsafe {
            for (i, b) in [
                &self.own,
                &self.active,
                &self.count,
                self.indices.as_ref().unwrap_or(&self.count),
            ]
            .into_iter()
            .enumerate()
            {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (p.width as usize).div_ceil(8),
                height: (p.height as usize).div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        attempt.wait(&cb, "adaptive", (p.sample_start + p.sample_count) as usize)?;
        let n = unsafe { (self.count.contents().as_ptr() as *const u32).read() };
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!(
                "hb: adaptive after {:4} spp: {:5.1}% of pixels still active",
                p.sample_start + p.sample_count,
                100. * n as f64 / npx.max(1) as f64
            );
        }
        if n as usize > npx {
            return Err("invalid adaptive pixel count".into());
        }
        Ok((cb, n as usize))
    }
}

struct WfPool {
    cap_paths: usize,
    rays: Buffer,
    hits: Buffer,
    states: Buffer,
    outs: Buffer,
    shadows: Buffer,
    shadows_p: Buffer,
    q_a: Buffer,
    q_b: Buffer,
    q_exact: Buffer,
    ctrl: Buffer,
}

type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct WfCommonPsos {
    init: Pso,
    raygen: Pso,
    raygen_refine: Pso,
    prep_step: Pso,
    resolve: Pso,
    resolve_refine: Pso,
}

struct WfSpecPsos {
    intersect: Pso,
    intersect_exact: Pso,
    shade: Pso,
    shadow: Pso,
}

struct EnvGpuCache {
    env: Arc<crate::envmap::EnvMap>,
    env_px: Buffer,
    env_alias: Buffer,
}

// If all vertex coordinates fit strictly inside (-16,16), each edge
// spans <32 along any axis. Four epsilon times this span is below the
// near-origin step of 1/65536. Keep barycentric reconstruction for long
// segments independently. Moving geometry is reclassified at refit.
fn needs_source_query(xyz: [f32; 3]) -> bool {
    xyz.into_iter().any(|v| v.abs() >= 16.)
}

// A refit can keep the shared corners from the original Metal build, even
// when the descriptor has no index buffer. Equal triangle counts alone
// cannot guarantee that two former copies of a vertex still coincide.
// Full snapshots use actual AS order, per opacity class. For direct
// opaque uploads the previous shared vertex buffer is the reference.
enum RefitTopology {
    Indexed([Vec<u32>; 2]),
    OpaqueDirect,
    // Two separate BLASes. Each populated class has its own shared VBO
    // in primitive order, with no need for an eager per-corner hash table.
    SplitDirect,
}

impl RefitTopology {
    fn build(verts: &[Vec<f32>; 2]) -> Option<Self> {
        let mut first = [Vec::new(), Vec::new()];
        for (class, xyz) in first.iter_mut().zip(verts) {
            let mut unique = std::collections::HashMap::new();
            class.reserve_exact(xyz.len() / 3);
            for (i, v) in xyz.chunks_exact(3).enumerate() {
                let key = [v[0], v[1], v[2]].map(|x| if x == 0. { 0 } else { x.to_bits() });
                class.push(*unique.entry(key).or_insert(u32::try_from(i).ok()?));
            }
        }
        Some(Self::Indexed(first))
    }

    fn permits_snapshot(&self, verts: &[Vec<f32>; 2], buffers: &[Buffer]) -> bool {
        if !matches!(self, Self::SplitDirect) {
            return self.permits(verts);
        }
        // Counts for both classes have been compared to the previous AS.
        // A class with no primitives has no Metal buffer.
        let mut slots = buffers.iter();
        for xyz in verts.iter().filter(|a| !a.is_empty()) {
            let Some(vb) = slots.next() else { return false };
            if !xyz.len().is_multiple_of(9) || vb.length() < std::mem::size_of_val(xyz.as_slice()) {
                return false;
            }
            // SAFETY: editable_buffer stores a contiguous, shared float3
            // stream. The exclusive cache lease and count/length checks
            // above cover the initialized prefix only, excluding any spare.
            let old = unsafe {
                std::slice::from_raw_parts(vb.contents().as_ptr().cast::<[f32; 3]>(), xyz.len() / 3)
            };
            if !refit::permits_snapshot(old, xyz) {
                return false;
            }
        }
        slots.next().is_none()
    }

    fn permits(&self, verts: &[Vec<f32>; 2]) -> bool {
        let Self::Indexed(first) = self else {
            // Only patch_still can prove which slots changed on this path.
            return false;
        };
        first.iter().zip(verts).all(|(class, xyz)| {
            class.len() * 3 == xyz.len()
                && class.iter().zip(xyz.chunks_exact(3)).all(|(&i, v)| {
                    let start = 3 * i as usize;
                    v == &xyz[start..start + 3]
                })
        })
    }
}

#[test]
fn metal_refit_preserves_shared_corners() {
    let a = [-50., -50., 0.];
    let b = [50., -50., 0.];
    let c = [50., 50., 0.];
    let d = [-50., 50., 0.];
    let original = [a, c, b, a, d, c].concat();
    let cyclic = [c, b, a, d, c, a].concat();
    for k in 0..2 {
        let mut xyz = [Vec::new(), Vec::new()];
        xyz[k] = original.clone();
        xyz[k][2] = -0.;
        let topology = RefitTopology::build(&xyz).unwrap();
        assert!(topology.permits(&xyz));
        for v in xyz[k].chunks_exact_mut(3) {
            v[0] += 1.;
        }
        assert!(topology.permits(&xyz)); // rigid motion
        xyz[k][9] += 1.;
        assert!(!topology.permits(&xyz)); // split a shared corner
        xyz[k] = cyclic.clone();
        assert!(!topology.permits(&xyz)); // same two faces, different corner slots
        xyz[k] = original.clone();
        xyz.swap(0, 1);
        assert!(!topology.permits(&xyz)); // opacity class changed
    }
}

// Only the immediately preceding opaque build may be restored. The
// suffix is invariant across an inverse splice, and every position in
// the changed interval must compare bit for bit, including signed zero.
struct PriorBlas {
    edit: BlockResize,
    old: Vec<[[f32; 3]; 3]>,
    accel: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
}

enum ResizeWork {
    Build(initial::Build),
    Restore(Retained<ProtocolObject<dyn MTLAccelerationStructure>>),
}

impl ResizeWork {
    fn wait(&self, attempt: &Attempt) -> Result<(), String> {
        match self {
            Self::Build(b) => b.wait(attempt),
            Self::Restore(_) => Ok(()),
        }
    }
}

struct SceneGpuCache {
    prior: Option<PriorBlas>,
    isolated: bool,
    contacts: Option<ContactCache>,
    large_geometry: bool,
    key: u128,
    // None if the original build was not refittable.
    refits: Option<(u8, Arc<RefitTopology>)>,
    accels: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>>,
    vbufs: Vec<Buffer>,
    b_tris: Buffer,
    b_triv: Buffer,
    shading: ShadingBuffers,
    b_p2t: Buffer,
    b_partners: Buffer,
    has_transparent: bool,
    n_opaque: u32,
    n_transp: usize,
    has_transmission: bool,
}

struct ShadingBuffers {
    fixed_key: u128,
    key: u128,
    b_mats: Buffer,
    b_objinv: Buffer,
    b_lights: Buffer,
    b_sel_cdf: Buffer,
    b_sel_pdf: Buffer,
    b_meshl: Buffer,
    b_mesh_alias: Buffer,
    b_t2m: Buffer,
}

fn fnv1a_128(parts: &[&[u8]]) -> u128 {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &slice in parts {
        let mut i = 0;
        while i + 8 <= slice.len() {
            let w = u64::from_le_bytes(slice[i..i + 8].try_into().unwrap());
            h1 = (h1 ^ w).wrapping_mul(0x100000001b3);
            h2 = (h2.rotate_left(13) ^ w).wrapping_mul(0x9e3779b97f4a7c15);
            i += 8;
        }
        while i < slice.len() {
            let b = slice[i] as u64;
            h1 = (h1 ^ b).wrapping_mul(0x100000001b3);
            h2 = (h2 ^ b).wrapping_mul(0x9e3779b97f4a7c15);
            i += 1;
        }
        h1 ^= slice.len() as u64;
        h2 ^= (slice.len() as u64).rotate_left(32);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

fn slice_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

const KEY_CHUNK: usize = 256 * 1024;

/// Hash independent blocks in index order. Light edits still verify the
/// geometry contents, even if a mutable mesh keeps the same allocation.
fn geometry_key(tris: &[crate::bvh::PackedTri], classes: &[u8], core: bool) -> u128 {
    use rayon::prelude::*;
    let data = slice_bytes(tris);
    if !core || data.len() < 1024 * 1024 {
        return fnv1a_128(&[data, classes]);
    }
    let chunks: Vec<u128> = data.par_chunks(KEY_CHUNK).map(|block| fnv1a_128(&[block])).collect();
    fnv1a_128(&[b"geometry-blocks-v1", slice_bytes(&chunks), classes])
}

fn patch_records<T: Copy>(buffer: &Buffer, values: &[T]) {
    assert_eq!(buffer.length(), std::mem::size_of_val(values));
    // SAFETY: shared typed scene buffer, exclusively held until next submit.
    let dst = unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<T>(), values.len()) };
    for (slot, val) in dst.iter_mut().zip(values) {
        if slice_bytes(std::slice::from_ref(slot)) != slice_bytes(std::slice::from_ref(val)) {
            *slot = *val;
        }
    }
}

/// All indices refer to canonical, unpadded triangle order. A changing
/// count moves the suffix, but only the edited block needs repacking.
#[derive(Clone, Copy)]
struct BlockResize {
    start: usize,
    removed: usize,
    inserted: usize,
    total: usize,
    scale: f32,
}

impl BlockResize {
    fn reverses(self, prior: Self, old: &[[[f32; 3]; 3]], new: &[[[f32; 3]; 3]]) -> bool {
        self.start == prior.start
            && self.removed == prior.inserted
            && self.inserted == prior.removed
            && self.total == prior.previous_len()
            && new.len() == self.inserted
            && slice_bytes(old) == slice_bytes(new)
    }

    fn previous_len(self) -> usize {
        self.total - self.inserted + self.removed
    }

    fn splice<T: Copy>(
        self,
        dev: &ProtocolObject<dyn MTLDevice>,
        buffer: &mut Buffer,
        update: &[T],
    ) -> Result<(), String> {
        let bytes = std::mem::size_of::<T>();
        let head = self.start * bytes;
        let size = self.total * bytes;
        let old_size = self.previous_len() * bytes;
        let old_end = head + self.removed * bytes;
        let new_end = head + self.inserted * bytes;
        if old_size > buffer.length() || old_end > old_size || new_end > size || update.len() != self.inserted {
            return Err("invalid shared buffer edit".into());
        }
        let src = buffer.contents().as_ptr().cast::<u8>();
        let next = if buffer.length() < size {
            Some(
                dev.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
                    .ok_or("shared buffer resize")?,
            )
        } else {
            None
        };
        let dst = next.as_ref().unwrap_or(buffer).contents().as_ptr().cast::<u8>();
        // SAFETY: private helper for tightly packed shared planes. All
        // extents above are bounded by the capture limit and actual MTL
        // lengths. Source stays alive and exclusive until copies finish.
        // Tail ranges can overlap on shrink or regrowth.
        unsafe {
            if next.is_some() {
                std::ptr::copy_nonoverlapping(src, dst, head);
            }
            std::ptr::copy(src.add(old_end), dst.add(new_end), old_size - old_end);
            std::ptr::copy_nonoverlapping(update.as_ptr().cast::<u8>(), dst.add(head), new_end - head);
        }
        if let Some(b) = next {
            *buffer = b;
        }
        Ok(())
    }
}

#[test]
fn inverse_splice_checks_every_position_bit_and_both_boundaries() {
    let old = BlockResize { start: 5, removed: 2, inserted: 9, total: 30, scale: 1. };
    let back = BlockResize { start: 5, removed: 9, inserted: 2, total: 23, scale: 1. };
    let xyz = [[[0.; 3]; 3]; 2];
    let mut changed = xyz;
    changed[1][2][2] = -0.;
    assert!(back.reverses(old, &xyz, &xyz));
    assert!(!back.reverses(old, &xyz, &changed));
    assert!(!back.reverses(old, &xyz, &xyz[..1]));
    for other in [
        BlockResize { start: 4, ..back },
        BlockResize { removed: 8, ..back },
        BlockResize { inserted: 3, ..back },
        BlockResize { total: 24, ..back },
    ] {
        assert!(!other.reverses(old, &xyz, &xyz));
    }
}

/// Metal requires a new AS for a different primitive count. Start it as
/// soon as positions are ready and move only the suffix of each remaining
/// shared plane while the AS builds. The caller owns the scene exclusively.
fn resize_still(
    g: &Gpu,
    sc: &mut SceneGpuCache,
    tris: &[crate::bvh::PackedTri],
    mats: &[MatG],
    classes: &[u8],
    edit: BlockResize,
    flight: Option<ResizeWork>,
    attempt: &Attempt,
    compute_key: impl FnOnce(),
) -> Result<Option<ResizeWork>, String> {
    let decline = || {
        if let Some(build) = &flight {
            build.wait(attempt)?;
        }
        Ok(None)
    };
    if sc.has_transparent
        || sc.refits.is_none()
        || sc.vbufs.len() != 1
        || !sc.isolated
        || sc.n_opaque as usize != edit.previous_len()
        || (classes.iter().any(|c| c & 1 != 0)
            && tris.iter().any(|t| classes[t.mat_idx as usize] & 1 != 0))
        || edit.total != tris.len()
    {
        return decline();
    }
    let changed = &tris[edit.start..edit.start + edit.inserted];
    let glass = |mat: u32| mats[mat as usize].p1[2] > 1e-5;
    // Partner indices would need remapping across the splice. If either
    // side has a contact or the old bounds are no longer valid, rebuild.
    if sc.has_transmission
        && (changed.iter().any(|t| glass(t.mat_idx))
            || sc.contacts.as_ref().is_none_or(|c| c.scale != edit.scale)
            || !crate::contact_pair::isolated_dielectrics(tris, glass))
    {
        return decline();
    }
    let dev = &*g.dev;
    let packing = Stage::start("splice_upload");
    let mut geom = Vec::with_capacity(changed.len());
    let mut edges = Vec::with_capacity(changed.len());
    let mut xyz = Vec::with_capacity(changed.len());
    for t in changed {
        let (a, b, c) = pack_triangle(t, 0., [0.; 3]);
        geom.push(a);
        edges.push(b);
        xyz.push(c);
    }
    let build = if let Some(build) = flight {
        build
    } else {
        sc.prior = None;
        edit.splice(dev, &mut sc.vbufs[0], &xyz)?;
        ResizeWork::Build(initial::Build::submit(sc.vbufs[0].clone(), tris.len())?)
    };
    let upload = (|| -> Result<(), String> {
        edit.splice(dev, &mut sc.b_tris, &geom)?;
        edit.splice(dev, &mut sc.b_triv, &edges)?;
        // All opaque: identity lookup and no dielectric partners. Retain
        // previous allocations when the new range already fits.
        if sc.b_p2t.length() < tris.len() * 4 {
            sc.b_p2t = buf_with(dev, &(0..tris.len() as u32).collect::<Vec<_>>()).ok_or("resized ids")?;
        }
        if sc.b_partners.length() < tris.len() * 4 {
            sc.b_partners = buf_with(dev, &vec![0u32; tris.len()]).ok_or("resized contacts")?;
        }
        Ok(())
    })();
    drop(packing);
    // Splicing shifts the chunk boundaries of every later triangle.
    // Compute the same full key while the GPU builds from its own vertex
    // buffer. No GPU reader depends on the CPU's canonical triangle slice.
    compute_key();
    build.wait(attempt)?;
    upload?;
    if timing() {
        eprintln!("NB_STAGE repacked_triangles {}", changed.len());
    }
    sc.n_opaque = tris.len() as u32;
    // The new opaque AS and identity lookup are complete. The shared AS
    // vertex buffer already contains the reference for the next local edit.
    sc.refits = Some((0, Arc::new(RefitTopology::OpaqueDirect)));
    sc.large_geometry = needs_source_query([edit.scale; 3]);
    Ok(Some(build))
}

/// All prior readers have finished before the scene is returned to the
/// mutex-protected cache. Patch only a matching predecessor, never whatever
/// scene happened to render most recently.
fn patch_still(
    g: &Gpu,
    sc: &mut SceneGpuCache,
    tris: &[crate::bvh::PackedTri],
    mats: &[MatG],
    classes: &[u8],
    ranges: &[std::ops::Range<usize>],
    scale: f32,
    attempt: &Attempt,
) -> Result<bool, String> {
    let Some((count, topology)) = sc.refits.as_ref().filter(|(n,_)| *n < 8).cloned() else {
        return Ok(false);
    };
    let opaque = sc.n_opaque as usize;
    if ranges.is_empty()
        || opaque + sc.n_transp != tris.len()
        || ranges.iter().any(|r| r.is_empty() || r.end > tris.len())
    {
        return Ok(false);
    }
    // SAFETY: the cache key covers the primitive stream and alpha classes,
    // and both planes have exactly one record per triangle (curves excluded).
    let old = unsafe { std::slice::from_raw_parts(sc.b_triv.contents().as_ptr().cast::<TriV>(), tris.len()) };
    if sc.has_transmission
        && sc
            .contacts
            .as_ref()
            .is_none_or(|c| c.invalidated(tris, old, mats, ranges, Some(scale)))
    {
        return Ok(false);
    }
    let p2t = unsafe { std::slice::from_raw_parts(sc.b_p2t.contents().as_ptr().cast::<u32>(), tris.len()) };
    let mut split = false;
    // Check the proposed AS order before mutating shared geometry buffers.
    if matches!(&*topology, RefitTopology::OpaqueDirect) {
        let _stage = Stage::start("corner_validation");
        if sc.n_transp != 0
            || sc.vbufs.len() != 1
            || sc.vbufs[0].length() < 36 * opaque
            || p2t.iter().enumerate().any(|(i, &id)| id as usize != i)
            || (classes.iter().any(|c| c & 1 != 0)
                && tris.iter().any(|t| classes[t.mat_idx as usize] & 1 != 0))
        {
            return Ok(false);
        }
        // SAFETY: each opaque primitive has three contiguous float3s,
        // checked above. The exclusive cache lease covers the parallel
        // read, which ends before any shared buffer is mutated.
        let previous = unsafe {
            std::slice::from_raw_parts(sc.vbufs[0].contents().as_ptr().cast::<[f32; 3]>(), 3 * opaque)
        };
        let edits = ranges.iter().cloned().flatten().flat_map(|i| {
            triangle_points(&tris[i]).into_iter().enumerate().map(move |(k, p)| (3 * i + k, p))
        });
        // A split forbids a refit, not an in-place upload. The predecessor
        // key, identity primitive order, material classes and contact guards
        // above still prove every other slot is unchanged.
        split = !refit::permits(previous, edits);
    } else {
        let mut positions = [Vec::with_capacity(9 * opaque), Vec::with_capacity(9 * sc.n_transp)];
        for (j, &id) in p2t.iter().enumerate() {
            let t = &tris[id as usize];
            let side = usize::from(j >= opaque);
            if classes[t.mat_idx as usize] as usize & 1 != side {
                return Ok(false);
            }
            positions[side].extend(triangle_points(t).into_iter().flatten());
        }
        if !topology.permits_snapshot(&positions, &sc.vbufs) {
            return Ok(false);
        }
    }
    let geom = sc.b_tris.contents().as_ptr().cast::<TriG>();
    let edge = sc.b_triv.contents().as_ptr().cast::<TriV>();
    let vertex: Vec<_> = sc
        .vbufs
        .iter()
        .map(|b| b.contents().as_ptr().cast::<[[f32; 3]; 3]>())
        .collect();
    let mut touched = [false; 2];
    sc.prior = None;
    let packing = Stage::start("patch_upload");

    for i in ranges.iter().cloned().flatten() {
        let t = &tris[i];
        let transparent = classes[t.mat_idx as usize] & 1 != 0;
        let slot = usize::from(transparent && opaque > 0);
        let group = if transparent { &p2t[opaque..] } else { &p2t[..opaque] };
        let j = if group.len() == tris.len() {
            i
        } else {
            group.binary_search(&(i as u32)).map_err(|_| "missing primitive")?
        };
        touched[slot] = true;
        // SAFETY: i indexes the original planes and j indexes the same
        // primitive in its opacity group, both checked above. No GPU work
        // is submitted until these writes have completed.
        unsafe {
            let v = *edge.add(i);
            let (a, b, xyz) = pack_triangle(t, (*geom.add(i)).gn[3], [v.v0[3], v.e1[3], v.e2[3]]);
            let dst = vertex[slot].add(j);

            *geom.add(i) = a;
            *edge.add(i) = b;
            *dst = xyz;
        }
    }
    sc.large_geometry = needs_source_query([scale; 3]);
    drop(packing);
    if split {
        let build = initial::Build::submit(sc.vbufs[0].clone(), opaque)?;
        build.wait(attempt)?;
        sc.accels = vec![build.accel];
        sc.refits = Some((0, topology));
        if timing() {
            eprintln!("NB_STAGE split_rebuild 1");
            eprintln!("NB_STAGE repacked_triangles {}", ranges.iter().map(|r| r.len()).sum::<usize>());
        }
        return Ok(true);
    }
    let cb = g.queue.commandBuffer().ok_or("command buffer")?;
    let ae = cb.accelerationStructureCommandEncoder().ok_or("AS encoder")?;
    for (slot, accel) in sc.accels.iter().enumerate() {
        if !touched[slot] {
            continue;
        }
        let solid = slot == 0 && opaque > 0;
        let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        geo.setVertexBuffer(Some(&sc.vbufs[slot]));
        geo.setVertexStride(12);
        geo.setTriangleCount(if solid { opaque } else { sc.n_transp });
        geo.setOpaque(solid);
        geo.setAllowDuplicateIntersectionFunctionInvocation(false);
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setUsage(MTLAccelerationStructureUsage::Refit);
        let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
        let sizes = g.dev.accelerationStructureSizesWithDescriptor(&desc);
        let scratch = g
            .dev
            .newBufferWithLength_options(
                sizes.refitScratchBufferSize.max(16),
                MTLResourceOptions::StorageModePrivate,
            )
            .ok_or("refit scratch")?;
        // SAFETY: unchanged primitive count, layout, usage and source buffer.
        // A regular command buffer retains scratch until GPU completion.
        unsafe {
            ae.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                accel,
                &desc,
                None,
                Some(&scratch),
                0,
            );
        }
    }
    ae.endEncoding();
    cb.commit();
    attempt.wait(&cb, "still dirty refit", 1)?;
    sc.refits = Some((count + 1, topology));
    if timing() {
        eprintln!("NB_STAGE refit {:.6}", gpu_elapsed(std::slice::from_ref(&cb), 0.));
        eprintln!(
            "NB_STAGE dirty_triangles {}",
            ranges.iter().map(|r| r.len()).sum::<usize>()
        );
    }
    Ok(true)
}

struct Gpu {
    // Only cold compilation diagnostics use a distinct kernel entry point.
    preview_entry: Option<String>,
    dev: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// Specialized megakernel pipelines indexed by the alpha, volume and transmission feature bits.
    psos: [OnceLock<Result<Pso, String>>; 512],
    /// Wavefront unspecialized helper pipelines.
    wf_common: OnceLock<Result<WfCommonPsos, String>>,
    /// Auxiliary coherent ideal-specular guide pass, with/without alpha transparency.
    guide_psos: [OnceLock<Result<Pso, String>>; 2],
    compact_guide_psos: [OnceLock<Result<Pso, String>>; 2],
    mark_guide_psos: [OnceLock<Result<Pso, String>>; 2],
    prep_guide_pso: OnceLock<Result<Pso, String>>,
    history_init_pso: OnceLock<Result<Pso, String>>,
    history_merge_psos: [OnceLock<Result<Pso, String>>; 2],
    history_apply_pso: OnceLock<Result<Pso, String>>,
    history_update_pso: OnceLock<Result<Pso, String>>,
    render_refine_psos: [OnceLock<Result<Pso, String>>; 16],
    guide_random: Buffer,
    /// Wavefront specialized `(intersect, shade, shadow)` pipelines.
    wf_spec: [OnceLock<Result<WfSpecPsos, String>>; 64],
    /// Static lookup tables (identical for every render).
    tab: Buffer,
    sobol: Buffer,
    ftab: Buffer,
    /// Pooled accumulation buffers reused across renders (zero per-frame 14.7 MB CPU alloc/zero).
    acc_pool: Mutex<Option<AccPool>>,
    /// Pooled wavefront buffers reused across renders.
    wf_pool: Mutex<Option<WfPool>>,
    /// Pooled compact guide queue and counter buffers.
    guide_pool: Mutex<Option<(usize, Buffer, Buffer)>>,
    /// Cached GPU copy of the most recently uploaded environment map (8 MB saved per warm render).
    env_cache: Mutex<Option<EnvGpuCache>>,
    /// Cached GPU geometry + Metal acceleration structures for unchanged scenes (camera/preview/warm renders).
    scene_cache: Mutex<Option<SceneGpuCache>>,
    name: String,
}

impl Gpu {
    fn make_spec_pso(
        &self,
        name: &str,
        has_transparent: bool,
        has_volume: bool,
        has_transmission: bool,
    ) -> Result<Pso, String> {
        self.make_spec_pso_features(
            name,
            has_transparent,
            has_volume,
            has_transmission,
            false,
            false,
            false,
            false,
            false,
            true,
        )
    }
    fn make_spec_pso_features(
        &self,
        name: &str,
        has_transparent: bool,
        has_volume: bool,
        has_transmission: bool,
        textured: bool,
        raster: bool,
        adaptive: bool,
        lightmix: bool,
        grid: bool,
        source_query: bool,
    ) -> Result<Pso, String> {
        let _timer = Stage::start("pipeline");
        let fc = MTLFunctionConstantValues::new();
        let ht = has_transparent;
        let hv = has_volume;
        let hs = has_transmission;
        unsafe {
            fc.setConstantValue_type_atIndex(
                NonNull::new(&ht as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                0,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&hv as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                1,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&hs as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                2,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&textured as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                3,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&raster as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                4,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&adaptive as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                5,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&lightmix as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                6,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&grid as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                7,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&source_query as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                8,
            );
        }
        let func = self
            .lib
            .newFunctionWithName_constantValues_error(&NSString::from_str(name), &fc)
            .map_err(|e| format!("Metal function {name} specialize failed: {}", e.localizedDescription()))?;
        if name == "render" {
            let flags = [ht, hv, hs, textured, raster, adaptive, lightmix, grid, source_query];
            if let Some(pso) = preview::pipeline(&self.dev, &func, flags) {
                return Ok(pso);
            }
        }
        self.dev
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| format!("Metal pipeline {name} failed: {}", e.localizedDescription()))
    }

    fn make_plain_pso(&self, name: &str) -> Result<Pso, String> {
        let _timer = Stage::start("pipeline");
        let func = self
            .lib
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| format!("Metal function {name} missing"))?;
        self.dev
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| format!("Metal pipeline {name} failed: {}", e.localizedDescription()))
    }

    fn pso(
        &self,
        has_transparent: bool,
        has_volume: bool,
        has_transmission: bool,
        textured: bool,
        raster: bool,
        adaptive: bool,
        lightmix: bool,
        grid: bool,
        source_query: bool,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        let idx = (has_transparent as usize)
            | ((has_volume as usize) << 1)
            | ((has_transmission as usize) << 2)
            | ((textured as usize) << 3)
            | ((raster as usize) << 4)
            | ((adaptive as usize) << 5)
            | ((lightmix as usize) << 6)
            | ((grid as usize) << 7)
            | ((source_query as usize) << 8);
        self.psos[idx]
            .get_or_init(|| {
                self.make_spec_pso_features(
                    self.preview_entry.as_deref().unwrap_or("render"),
                    has_transparent,
                    has_volume,
                    has_transmission,
                    textured,
                    raster,
                    adaptive,
                    lightmix,
                    grid,
                    source_query,
                )
            })
            .as_deref()
            .map_err(|e| e.clone())
    }

    fn refine_pso(
        &self,
        has_transparent: bool,
        has_volume: bool,
        has_transmission: bool,
        raster: bool,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        let idx = (has_transparent as usize)
            | ((has_volume as usize) << 1)
            | ((has_transmission as usize) << 2)
            | ((raster as usize) << 3);
        self.render_refine_psos[idx]
            .get_or_init(|| {
                self.make_spec_pso_features(
                    "render_refine",
                    has_transparent,
                    has_volume,
                    has_transmission,
                    false,
                    raster,
                    false,
                    false,
                    false,
                    true,
                )
            })
            .as_deref()
            .map_err(|e| e.clone())
    }

    fn wf_common(&self) -> Result<&WfCommonPsos, String> {
        self.wf_common
            .get_or_init(|| {
                Ok(WfCommonPsos {
                    init: self.make_plain_pso("wf_init")?,
                    raygen: self.make_plain_pso("wf_raygen")?,
                    raygen_refine: self.make_plain_pso("wf_raygen_refine")?,
                    prep_step: self.make_plain_pso("wf_prep_step")?,
                    resolve: self.make_plain_pso("wf_resolve")?,
                    resolve_refine: self.make_plain_pso("wf_resolve_refine")?,
                })
            })
            .as_ref()
            .map_err(|e| e.clone())
    }

    fn wf_spec(
        &self,
        has_transparent: bool,
        has_volume: bool,
        has_transmission: bool,
        raster: bool,
        grid: bool,
        source_query: bool,
    ) -> Result<&WfSpecPsos, String> {
        let idx = (has_transparent as usize)
            | ((has_volume as usize) << 1)
            | ((has_transmission as usize) << 2)
            | ((raster as usize) << 3)
            | ((grid as usize) << 4)
            | ((source_query as usize) << 5);
        self.wf_spec[idx]
            .get_or_init(|| {
                let specialize = |name| {
                    self.make_spec_pso_features(
                        name,
                        has_transparent,
                        has_volume,
                        has_transmission,
                        false,
                        false,
                        false,
                        false,
                        false,
                        source_query,
                    )
                };
                Ok(WfSpecPsos {
                    intersect: specialize("wf_intersect")?,
                    intersect_exact: specialize("wf_intersect_exact")?,
                    shade: self.make_spec_pso_features(
                        "wf_shade",
                        has_transparent,
                        has_volume,
                        has_transmission,
                        false,
                        raster,
                        false,
                        false,
                        grid,
                        source_query,
                    )?,
                    shadow: specialize("wf_shadow")?,
                })
            })
            .as_ref()
            .map_err(|e| e.clone())
    }
}

// Metal devices, queues, pipeline states and buffers are thread-safe objects; buffers here are
// written once at creation and only read afterwards.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn empty_binding_size<T>() -> usize {
    std::mem::size_of::<T>().max(16)
}

#[test]
fn typed_empty_buffers_fit_the_metal_argument() {
    assert_eq!(empty_binding_size::<u32>(), 16);
    assert_eq!(empty_binding_size::<MeshL>(), 32);
    assert_eq!(empty_binding_size::<MatG>(), std::mem::size_of::<MatG>());
    assert_eq!(empty_binding_size::<LightG>(), std::mem::size_of::<LightG>());
}

// Reserve byte capacity only. No extra triangle reaches the hash,
// intersection structure, shader counts, light tables or UV indexing.
fn editable_buffer<T: Copy>(dev: &ProtocolObject<dyn MTLDevice>, data: &[T], spare: usize) -> Option<Buffer> {
    if spare == 0 || data.is_empty() {
        return buf_with(dev, data);
    }
    let _timer = Stage::start("upload");
    let len = std::mem::size_of_val(data);
    let capacity = len.checked_add(spare.checked_mul(std::mem::size_of::<T>())?)?;
    let buf = dev.newBufferWithLength_options(capacity, MTLResourceOptions::StorageModeShared)?;
    // SAFETY: newly allocated exclusive shared memory, with an initialized
    // prefix of exactly len bytes. The spare area is never read before use.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), buf.contents().as_ptr().cast::<u8>(), len);
    }
    Some(buf)
}

fn buf_with<T: Copy>(dev: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Option<Buffer> {
    let _timer = Stage::start("upload");
    let len = std::mem::size_of_val(data);
    if len == 0 {
        // Zero-count arrays still need a complete element for the typed
        // shader argument. In particular MeshL is 32 bytes even in a
        // scene without emissive triangles. The shader count stays zero.
        return dev.newBufferWithLength_options(empty_binding_size::<T>(), MTLResourceOptions::StorageModeShared);
    }
    unsafe {
        dev.newBufferWithBytes_length_options(
            NonNull::new(data.as_ptr() as *mut c_void)?,
            len,
            MTLResourceOptions::StorageModeShared,
        )
    }
}

/// `MTLCreateSystemDefaultDevice()`, with Metal (and the Foundation classes the bindings use) loaded here on first
/// GPU use instead of being linked: the `hb` binary is linked with `-dead_strip_dylibs`, so CLI calls that never
/// touch the GPU don't load Metal/Foundation/CoreFoundation at process start (~0.6 ms of every call on an M6).
fn system_default_device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    extern "C" {
        fn dlopen(filename: *const std::ffi::c_char, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 0x2;
    const RTLD_GLOBAL: i32 = 0x8;
    unsafe {
        if dlopen(
            c"/System/Library/Frameworks/Foundation.framework/Foundation".as_ptr(),
            RTLD_NOW | RTLD_GLOBAL,
        )
        .is_null()
        {
            return None;
        }
        let metal = dlopen(
            c"/System/Library/Frameworks/Metal.framework/Metal".as_ptr(),
            RTLD_NOW | RTLD_GLOBAL,
        );
        if metal.is_null() {
            return None;
        }
        let f = dlsym(metal, c"MTLCreateSystemDefaultDevice".as_ptr());
        if f.is_null() {
            return None;
        }
        let create: unsafe extern "C" fn() -> *mut ProtocolObject<dyn MTLDevice> = std::mem::transmute(f);
        // Create rule: the device comes back retained.
        Retained::from_raw(create())
    }
}

// The built-in library, preview archives and unchanged MSL source must
// agree on compile-time switches. R7 carries the actual clamp, blur,
// bounce limits and directionality in Params for each individual scene.
fn product_transport() -> bool {
    use crate::pathtracer as pt;
    product_switches(
        pt::physics_reference(),
        pt::reciprocal_bsdf(),
        pt::filter_glossy(),
        pt::physics_unclamped(),
    )
}

fn product_switches(reference: bool, reciprocal: bool, blur: bool, unclamped: bool) -> bool {
    !reference && reciprocal && blur && !unclamped
}

#[test]
fn preview_only_accepts_the_shipped_transport() {
    // Gate the archive with the actual MSL defaults, including overrides
    // that select a different library even with the same scene.
    let defaults = [
        ("NB_REF", false),
        ("NB_RECIPROCAL", true),
        ("NB_BLUR", true),
        ("NB_UNCLAMPED", false),
    ];
    for (name, value) in defaults {
        let expected = format!("#define {name} {}", u8::from(value));
        assert!(SRC.lines().any(|line| line == expected), "{expected}");
    }
    if ["PHYSICS_REFERENCE", "LEGACY_TRANSPORT", "PHYSICS_UNCLAMPED"]
        .iter()
        .all(|key| neoblender_ir::envvar::var_os(key).is_none())
    {
        assert!(product_transport());
    }
    for mask in 0..16 {
        assert_eq!(
            product_switches(mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0),
            mask == 0b0110
        );
    }
}

#[allow(clippy::const_is_empty)] // Build script emits an empty sentinel when the Metal CLI is unavailable.
fn load_precompiled_library(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
    if !product_transport()
        || PRECOMPILED_LIB.is_empty()
        || neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some()
    {
        return None;
    }
    let home = std::env::var("HOME").ok()?;
    let hash = fnv1a_128(&[PRECOMPILED_LIB]);
    let dir = std::path::Path::new(&home).join(".cache/neoblender");
    let path = dir.join(format!("metal_pt_{hash:032x}.metallib"));
    if std::fs::metadata(&path).map(|m| m.len() as usize).unwrap_or(0) != PRECOMPILED_LIB.len() {
        let _ = std::fs::create_dir_all(&dir);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, PRECOMPILED_LIB).ok()?;
        let _ = std::fs::rename(&tmp, &path);
    }
    let path_str = path.to_str()?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(path_str));
    dev.newLibraryWithURL_error(&url).ok()
}

// The final terminate_next ray must still reach emission or the world.
// Opaque paths can use both the diffuse and glossy budgets. The reference
// path has no separate glossy limit. Alpha passes have their own allowance.
#[cfg(test)]
fn wavefront_steps(max_bounce: u32, alpha: bool, transmission: bool, physics: bool) -> usize {
    let transport = crate::pathtracer::transport::Transport {
        diffuse: 4, glossy: 4, transparent: 8, ..Default::default()
    };
    transport.steps(max_bounce, alpha, transmission, physics)
}

#[test]
fn wavefront_allows_the_last_physical_specular_hit() {
    let product = 8;
    for depth in 1..=48 {
        for physics in [false, true] {
            assert_eq!(wavefront_steps(depth, true, false, physics), depth as usize + 10);
            assert_eq!(wavefront_steps(depth, true, true, physics), depth as usize + 10);
            assert_eq!(wavefront_steps(depth, false, true, physics), depth as usize + 2);
            let opaque = if physics { depth } else { depth.min(product) };
            assert_eq!(wavefront_steps(depth, false, false, physics), opaque as usize + 2);
        }
    }
    assert_eq!(wavefront_steps(12, false, false, true), 14);
    assert_eq!(wavefront_steps(u32::MAX, true, true, true), 64);
}

fn init() -> Result<Gpu, String> {
    let dev = system_default_device().ok_or("no Metal device")?;
    if !dev.supportsRaytracing() {
        return Err(format!("{} has no ray-tracing support", dev.name()));
    }
    let library_time = Stage::start("library");
    // Force a distinct source cache key without evicting anyone's driver
    // caches. Only used by first-frame cold compilation diagnostics.
    let variant = std::env::var("NB_FIRST_FRAME_VARIANT")
        .ok()
        .and_then(|v| v.parse::<u64>().ok());
    let preview_entry = variant.map(|n| format!("render_cold_{n}"));
    let cached = if variant.is_none() && !preview::still_only() {
        load_precompiled_library(&dev)
    } else {
        None
    };
    let lib = if let Some(lib) = cached {
        lib
    } else {
        let opts = MTLCompileOptions::new();
        // Fast math gives ~1.6-2x GPU throughput with >60 dB parity vs CPU; HB_METAL_SAFE_MATH=1 restores strict mode.
        if neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some() {
            opts.setMathMode(MTLMathMode::Safe);
        } else {
            opts.setMathMode(MTLMathMode::Fast);
        }
        let source = preview_entry
            .as_ref()
            .map(|entry| SRC.replacen("kernel void render(", &format!("kernel void {entry}("), 1));
        let source = source.as_deref().unwrap_or(SRC);
        let still;
        let source = if preview::still_only() {
            still = format!("#define NB_FIRST_FRAME_STILL 1\n{source}");
            &still
        } else {
            source
        };
        // Keep the default source and still-only entry point byte-for-byte.
        let audit;
        let source = if !product_transport() {
            audit = format!(
                "#define NB_REF {}\n#define NB_UNCLAMPED {}\n#define NB_RECIPROCAL {}\n#define NB_BLUR {}\n{source}",
                u8::from(crate::pathtracer::physics_reference()),
                u8::from(crate::pathtracer::physics_unclamped()),
                u8::from(crate::pathtracer::reciprocal_bsdf()),
                u8::from(crate::pathtracer::filter_glossy()),
            );
            audit.as_str()
        } else {
            source
        };
        dev.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&opts))
            .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?
    };
    drop(library_time);
    let queue = dev.newCommandQueue().ok_or("no command queue")?;

    let t = tables();
    let mut tab: Vec<f32> = Vec::with_capacity(
        t.e.len()
            + t.e_avg.len()
            + t.s_ior.len()
            + t.glass_e.len()
            + t.glass_e_inv.len()
            + t.glass_e_avg.len()
            + t.glass_e_inv_avg.len(),
    );
    tab.extend_from_slice(&t.e);
    tab.extend_from_slice(&t.e_avg);
    tab.extend_from_slice(&t.s_ior);
    tab.extend_from_slice(&t.glass_e);
    tab.extend_from_slice(&t.glass_e_inv);
    tab.extend_from_slice(&t.glass_e_avg);
    tab.extend_from_slice(&t.glass_e_inv_avg);
    // Keep in sync with the offset in sheen_ltc(). GGX uses 16^2/16^3 planes.
    debug_assert_eq!(tab.len(), 3 * 16 * 16 * 16 + 3 * 16 * 16 + 16);
    const SHEEN: [i32; 3072] = include!("sheen_ltc.in");
    tab.extend(SHEEN.iter().map(|x| *x as f32 * 1e-5));
    if crate::pathtracer::reciprocal_bsdf() {
        tab.extend_from_slice(crate::microfacet::reflection_tables());
        tab.extend_from_slice(crate::pathtracer::coat::data());
        tab.extend_from_slice(crate::pathtracer::conductor::data());
    }
    let sobol: Vec<u32> = SOBOL_BYTES.iter().flatten().flatten().copied().collect();
    let tab = buf_with(&dev, &tab).ok_or("buffer")?;
    let sobol = buf_with(&dev, &sobol).ok_or("buffer")?;
    // The deliberately coherent auxiliary guide samples do not depend on px,
    // py, frame, or any scene data. The CPU and Metal samplers use identical
    // integer arithmetic and a 24-bit exactly representable float conversion.
    // Cache all camera/lens/branch dimensions once rather than hashing them for
    // every pixel and every step. Layout: 34 float4s per sample (2 camera + 32 path).
    let guide_random: Vec<[f32; 4]> = (0..32)
        .flat_map(|si| {
            let mut cam = crate::sampler::Sampler::new(0, 0, 0x41f236a9, si);
            let mut path = crate::sampler::Sampler::new(0, 0, 0x2dc842a9, si);
            std::iter::once(cam.next4())
                .chain(std::iter::once([cam.next1(), 0.0, 0.0, 0.0]))
                .chain((0..32).map(move |_| path.next4()))
        })
        .collect();
    let guide_random = buf_with(&dev, &guide_random).ok_or("guide samples")?;
    let ftab = buf_with(&dev, &still_filter_tables()).ok_or("buffer")?;
    let name = dev.name().to_string();
    // Compile PSOs lazily on first use so opaque CLI runs never pay for 8 unused wavefront pipelines.
    Ok(Gpu {
        preview_entry,
        dev,
        queue,
        lib,
        psos: std::array::from_fn(|_| OnceLock::new()),
        wf_common: OnceLock::new(),
        guide_psos: [OnceLock::new(), OnceLock::new()],
        compact_guide_psos: [OnceLock::new(), OnceLock::new()],
        mark_guide_psos: [OnceLock::new(), OnceLock::new()],
        prep_guide_pso: OnceLock::new(),
        history_init_pso: OnceLock::new(),
        history_merge_psos: [OnceLock::new(), OnceLock::new()],
        history_apply_pso: OnceLock::new(),
        history_update_pso: OnceLock::new(),
        render_refine_psos: std::array::from_fn(|_| OnceLock::new()),
        guide_random,
        wf_spec: std::array::from_fn(|_| OnceLock::new()),
        tab,
        sobol,
        ftab,
        acc_pool: Mutex::new(None),
        wf_pool: Mutex::new(None),
        guide_pool: Mutex::new(None),
        env_cache: Mutex::new(None),
        scene_cache: Mutex::new(None),
        name,
    })
}

/// Enqueue the auxiliary pass behind radiance accumulation on the same queue.
/// The pass updates only guide RGB; alpha (sample count) and depth remain unchanged.
#[allow(clippy::too_many_arguments)]
fn enqueue_ideal_guides(
    g: &Gpu,
    mut params: Params,
    _spp: u32,
    has_transparent: bool,
    has_transmission: bool,
    anim_temporal: bool,
    tris: &Buffer,
    triv: &Buffer,
    partners: &Buffer,
    lights: &Buffer,
    mats: &Buffer,
    objinv: &Buffer,
    env: &Buffer,
    p2t: &Buffer,
    as_opaque: &ProtocolObject<dyn MTLAccelerationStructure>,
    as_transp: &ProtocolObject<dyn MTLAccelerationStructure>,
    vbufs: &[Buffer],
    acc_a: &Buffer,
    acc_n: &Buffer,
) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
    params.guide_mode = guide_mode();
    params.sample_count = match params.guide_mode {
        2 => 2,
        3 => 2,
        _ => {
            if anim_temporal && has_transparent {
                neoblender_ir::envvar::var("ANIM_GUIDE_SPP")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(1)
                    .clamp(1, 4)
            } else if !has_transmission || has_transparent {
                2
            } else {
                8
            }
        }
    };
    let lanes = match neoblender_ir::envvar::var("GUIDE_COMPACT").ok().as_deref() {
        Some("0") => 0u32,
        Some(v) => v
            .parse::<u32>()
            .ok()
            .filter(|n| [1, 2, 4, 8, 16, 32].contains(n))
            .unwrap_or(1),
        None => params.sample_count.min(4).next_power_of_two().min(4),
    };
    let compact = lanes != 0;
    let pso = (if compact { &g.compact_guide_psos } else { &g.guide_psos })[has_transparent as usize]
        .get_or_init(|| {
            g.make_spec_pso(
                if compact {
                    "compact_ideal_guides"
                } else {
                    "ideal_guides"
                },
                has_transparent,
                false,
                true,
            )
        })
        .as_ref()
        .map_err(|e| e.clone())?;
    let cb = g.queue.commandBuffer().ok_or("guide command buffer")?;
    let enc = cb.computeCommandEncoder().ok_or("guide encoder")?;
    for a in [as_opaque, as_transp] {
        enc.useResource_usage(ProtocolObject::from_ref(a), MTLResourceUsage::Read);
    }
    for vb in vbufs {
        enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
    }
    let compact_buffers = if compact {
        let mark = g.mark_guide_psos[has_transparent as usize]
            .get_or_init(|| g.make_spec_pso("mark_ideal_guides", has_transparent, false, true))
            .as_ref()
            .map_err(|e| e.clone())?;
        let prep = g
            .prep_guide_pso
            .get_or_init(|| g.make_plain_pso("prep_ideal_guides"))
            .as_ref()
            .map_err(|e| e.clone())?;
        let npx = params.width as usize * params.height as usize;
        let (q, ctrl) = {
            let mut gp = g.guide_pool.lock().map_err(|_| "guide pool lock")?;
            if gp.as_ref().map_or(true, |p| p.0 < npx) {
                let q = g
                    .dev
                    .newBufferWithLength_options((npx * 4).max(16), MTLResourceOptions::StorageModePrivate)
                    .ok_or("guide queue")?;
                let ctrl = g
                    .dev
                    .newBufferWithLength_options(16, MTLResourceOptions::StorageModePrivate)
                    .ok_or("guide count")?;
                *gp = Some((npx, q, ctrl));
            }
            let p = gp.as_ref().unwrap();
            (p.1.clone(), p.2.clone())
        };
        enc.endEncoding();
        let blit = cb.blitCommandEncoder().ok_or("guide blit")?;
        blit.fillBuffer_range_value(&ctrl, objc2_foundation::NSRange::new(0, 16), 0);
        blit.endEncoding();
        let enc2 = cb.computeCommandEncoder().ok_or("guide encoder")?;
        for a in [as_opaque, as_transp] {
            enc2.useResource_usage(ProtocolObject::from_ref(a), MTLResourceUsage::Read);
        }
        for vb in vbufs {
            enc2.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
        }
        enc2.setComputePipelineState(mark);
        unsafe {
            enc2.setBytes_length_atIndex(
                NonNull::new(&params as *const Params as *mut c_void).unwrap(),
                std::mem::size_of::<Params>(),
                0,
            );
            for (i, b) in [tris, mats, p2t].iter().enumerate() {
                enc2.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
            enc2.setAccelerationStructure_atBufferIndex(Some(as_opaque), 4);
            enc2.setAccelerationStructure_atBufferIndex(Some(as_transp), 5);
            enc2.setBuffer_offset_atIndex(Some(&q), 0, 6);
            enc2.setBuffer_offset_atIndex(Some(&ctrl), 0, 7);
        }
        enc2.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: params.width as usize,
                height: params.height as usize,
                depth: 1,
            },
            MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        );
        enc2.setComputePipelineState(prep);
        unsafe {
            enc2.setBuffer_offset_atIndex(Some(&ctrl), 0, 0);
            enc2.setBytes_length_atIndex(NonNull::new(&lanes as *const u32 as *mut c_void).unwrap(), 4, 1);
        }
        enc2.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        enc2.setComputePipelineState(pso);
        unsafe {
            enc2.setBytes_length_atIndex(
                NonNull::new(&params as *const Params as *mut c_void).unwrap(),
                std::mem::size_of::<Params>(),
                0,
            );
            for (i, b) in [tris, mats, objinv, env, &g.tab, &g.guide_random, &g.ftab, p2t]
                .iter()
                .enumerate()
            {
                enc2.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
            enc2.setAccelerationStructure_atBufferIndex(Some(as_opaque), 9);
            enc2.setAccelerationStructure_atBufferIndex(Some(as_transp), 10);
            enc2.setBuffer_offset_atIndex(Some(acc_a), 0, 11);
            enc2.setBuffer_offset_atIndex(Some(acc_n), 0, 12);
            enc2.setBuffer_offset_atIndex(Some(&q), 0, 13);
            enc2.setBuffer_offset_atIndex(Some(&ctrl), 0, 14);
            enc2.setBytes_length_atIndex(NonNull::new(&lanes as *const u32 as *mut c_void).unwrap(), 4, 15);
            enc2.setBuffer_offset_atIndex(Some(triv), 0, 16);
            enc2.setBuffer_offset_atIndex(Some(partners), 0, 17);
            enc2.setBuffer_offset_atIndex(Some(lights), 0, 18);
            enc2.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                &ctrl,
                4,
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc2.endEncoding();
        cb.commit();
        return Ok(cb);
    } else {
        None
    };
    enc.setComputePipelineState(pso);
    unsafe {
        enc.setBytes_length_atIndex(
            NonNull::new(&params as *const Params as *mut c_void).unwrap(),
            std::mem::size_of::<Params>(),
            0,
        );
        for (i, b) in [tris, mats, objinv, env, &g.tab, &g.guide_random, &g.ftab, p2t]
            .iter()
            .enumerate()
        {
            enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
        }
        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 9);
        enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 10);
        enc.setBuffer_offset_atIndex(Some(acc_a), 0, 11);
        enc.setBuffer_offset_atIndex(Some(acc_n), 0, 12);
        enc.setBuffer_offset_atIndex(Some(triv), 0, 13);
        enc.setBuffer_offset_atIndex(Some(partners), 0, 14);
        enc.setBuffer_offset_atIndex(Some(lights), 0, 15);
    }
    if let Some((q, ctrl)) = &compact_buffers {
        unsafe {
            enc.setBuffer_offset_atIndex(Some(q), 0, 13);
            enc.setBuffer_offset_atIndex(Some(ctrl), 0, 14);
            enc.setBytes_length_atIndex(NonNull::new(&lanes as *const u32 as *mut c_void).unwrap(), 4, 15);
            enc.setBuffer_offset_atIndex(Some(triv), 0, 16);
            enc.setBuffer_offset_atIndex(Some(partners), 0, 17);
            enc.setBuffer_offset_atIndex(Some(lights), 0, 18);
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                ctrl,
                4,
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    } else {
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: params.width as usize,
                height: params.height as usize,
                depth: 1,
            },
            MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        );
    }
    enc.endEncoding();
    cb.commit();
    Ok(cb)
}

fn guide_mode() -> u32 {
    match neoblender_ir::envvar::var("GUIDE_MODE").ok().as_deref() {
        Some("integrated") => 1,
        Some("dominant") => 2,
        Some("reduced") => 3,
        Some("full") => 4,
        _ => 0,
    }
}
fn needs_ideal_guides(mats: &[MatG]) -> bool {
    mats.iter()
        .any(|m| m.base[3] <= 0.075 && (m.p1[0] > 0.5 || m.p1[2] > 0.5))
}

fn world_buffers(g: &Gpu, env: &Arc<crate::envmap::EnvMap>) -> Result<(Buffer, Buffer), String> {
    let mut cache = g.env_cache.lock().map_err(|_| "env cache lock")?;
    if let Some(c) = cache.as_ref().filter(|c| Arc::ptr_eq(&c.env, env)) {
        return Ok((c.env_px.clone(), c.env_alias.clone()));
    }
    let env_px: Vec<[f32; 4]> = env.pixels.iter().map(|p| v4(*p, 0.0)).collect();
    let b_env = buf_with(&g.dev, &env_px).ok_or("environment buffer")?;
    let b_env_alias = buf_with(&g.dev, &env.alias).ok_or("environment alias buffer")?;
    *cache = Some(EnvGpuCache {
        env: Arc::clone(env),
        env_px: b_env.clone(),
        env_alias: b_env_alias.clone(),
    });
    Ok((b_env, b_env_alias))
}

pub(crate) fn prewarm_world(env: &Arc<crate::envmap::EnvMap>) -> Result<(), String> {
    world_buffers(gpu()?, env).map(|_| ())
}

/// A hint only. The real dispatch independently derives all feature bits.
pub(crate) fn prewarm_tiled(alpha: bool, glass: bool, large: bool) -> Result<(), String> {
    gpu()?.pso(alpha, false, glass, true, false, false, false, false, large)?;
    Ok(())
}

fn gpu() -> Result<&'static Gpu, String> {
    static G: OnceLock<Result<Gpu, String>> = OnceLock::new();
    G.get_or_init(init).as_ref().map_err(|e| e.clone())
}

/// Apply the optional residual filter after OIDN. Keep the denoised
/// buffer intact until the command succeeds, including on device errors.
pub(crate) fn smooth_plane(
    w: u32,
    h: u32,
    color: &mut [[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
) -> Result<(), String> {
    let len = w.checked_mul(h).ok_or("invalid film size")? as usize;
    if len == 0 || len != color.len() || len != albedo.len() || len != normal.len() {
        return Err("invalid guide dimensions".into());
    }
    if w < 9 || h < 9 {
        return Ok(());
    }
    objc2::rc::autoreleasepool(|_| {
        let g = gpu()?;
        static FILTER: OnceLock<Result<Pso, String>> = OnceLock::new();
        let pso = FILTER
            .get_or_init(|| g.make_plain_pso("still_smooth_plane"))
            .as_ref()
            .map_err(|e| e.clone())?;
        let src = buf_with(&g.dev, color).ok_or("residual input")?;
        let a = buf_with(&g.dev, albedo).ok_or("residual albedo")?;
        let n = buf_with(&g.dev, normal).ok_or("residual normals")?;
        let dim = buf_with(&g.dev, &[w, h]).ok_or("residual size")?;
        let dst = g
            .dev
            .newBufferWithLength_options(std::mem::size_of_val(color), MTLResourceOptions::StorageModeShared)
            .ok_or("residual output")?;
        let cb = g.queue.commandBuffer().ok_or("residual command")?;
        cb.setLabel(Some(&NSString::from_str("still smooth plane")));
        let enc = cb.computeCommandEncoder().ok_or("residual encoder")?;
        enc.setComputePipelineState(pso);
        for (i, b) in [&src, &a, &n, &dim, &dst].into_iter().enumerate() {
            // SAFETY: each buffer has the layout of the argument at this
            // index. packed_float3 has the same 12-byte stride as [f32; 3].
            unsafe {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: w as usize,
                height: h as usize,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 8,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return Err(format!("residual filter failed: {:?}", cb.error()));
        }
        // SAFETY: one write per dispatched pixel, including borders and
        // rejected patches. The command completed and the allocation is shared.
        let result = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr() as *const [f32; 3], len) };
        color.copy_from_slice(result);
        Ok(())
    })
}

#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_plane_filter() {
    let (w, h) = (23, 17);
    let n = (w * h) as usize;
    let i = 8 * w as usize + 11;
    let guides = vec![[0.; 3]; n];
    let mut src = vec![[0.25; 3]; n];
    smooth_plane(w, h, &mut src, &guides, &guides).unwrap();
    assert_eq!(src, vec![[0.25; 3]; n]);
    src[i][0] += 0.001;
    src[2][2] = 1.;
    let mut clean = src.clone();
    smooth_plane(w, h, &mut clean, &guides, &guides).unwrap();
    assert!(clean[i][0] < 0.2501 && clean[i][0] >= 0.25);
    assert_eq!(clean[2], src[2]);
    let mut edge = guides.clone();
    edge[i - 2] = [1., 0., 0.];
    for (a, b) in [(&edge, &guides), (&guides, &edge)] {
        let mut test = src.clone();
        smooth_plane(w, h, &mut test, a, b).unwrap();
        assert_eq!(test[i], src[i]);
    }
    assert!(smooth_plane(w, h, &mut src, &guides[1..], &guides).is_err());
    src[i][0] = 25.;
    smooth_plane(w, h, &mut src, &guides, &guides).unwrap();
    assert!(src[i][0] > 24.);
}

/// The tracer's device and command queue, shared with the Metal denoiser (`metal_nn`).
pub(crate) fn device_queue() -> Result<
    (
        &'static ProtocolObject<dyn MTLDevice>,
        &'static ProtocolObject<dyn MTLCommandQueue>,
    ),
    String,
> {
    gpu().map(|g| (&*g.dev, &*g.queue))
}

/// The path tracer's command queue (an `id<MTLCommandQueue>`), so OIDN's Metal device can share it.
pub(crate) fn queue_ptr() -> Option<*mut c_void> {
    gpu().ok().map(|g| Retained::as_ptr(&g.queue) as *mut c_void)
}

/// Name of the Metal device if the GPU backend is usable on this machine.
pub fn device_name() -> Option<String> {
    gpu().ok().map(|g| g.name.clone())
}

fn mat_g(mi: &crate::pathtracer::MatInfo) -> MatG {
    let m = &mi.m;
    let (proc_, pscale, pa, color2) = match m.procedural {
        ProceduralTex::None => (0, 0.0, 0.0, [0.0; 3]),
        ProceduralTex::Noise { scale, detail, color2 } => (1, scale, detail, color2),
        ProceduralTex::Checker { scale, color2 } => (2, scale, 0.0, color2),
        ProceduralTex::WoodGrain {
            scale,
            ring_scale,
            color2,
        } => (3, scale, ring_scale, color2),
        ProceduralTex::Marble { scale, color2 } => (4, scale, 0.0, color2),
        ProceduralTex::BrushedMetal { scale, strength } => (5, scale, strength, [0.0; 3]),
    };
    let (bs, bd) = mi.bump.unwrap_or((0.0, 0.0));
    MatG {
        base: v4(m.base_color, m.roughness),
        p1: [m.metallic, m.ior, m.transmission, m.clearcoat],
        p2: [m.clearcoat_roughness, mi.transparency, bs, bd],
        emis: v4(mi.emission, 0.0),
        color2: v4(color2, 0.0),
        proc_: if mi.has_proc { proc_ } else { 0 },
        pscale,
        pa,
        flags: (mi.bump.is_some() as u32) | ((mi.maps.as_ref().is_some_and(|m| m.has_alpha()) as u32) << 1),
    }
}

fn light_g(l: &crate::pathtracer::AnalyticLight) -> LightG {
    let lum = (0.2126 * l.le[0] + 0.7152 * l.le[1] + 0.0722 * l.le[2]).max(1e-8);
    let mut g = LightG {
        le: v4(l.le, lum),
        ..Default::default()
    };
    match l.shape {
        LightShape::Rect { c, u, v, lu, lv, n } => {
            let area = lu * lv;
            g.kind = 0;
            g.a = v4(c, lu);
            g.b = v4(u, lv);
            g.c = v4(v, 0.0);
            g.d = v4(n, 0.25 * area);
            g.le[3] = lum * area;
        }
        LightShape::Point { p, r, spot } => {
            g.kind = 1;
            g.a = v4(p, r);
            g.d[3] = (r * r).max(1e-4);
            g.le[3] = if r > 0.0 {
                lum * std::f32::consts::PI * r * r
            } else {
                lum
            };
            if let Some((axis, cos_half, smooth)) = spot {
                g.has_spot = 1;
                g.b = v4(axis, cos_half);
                g.c = [smooth, 0.0, 0.0, 0.0];
            }
        }
        LightShape::Sun { d, cos_half, frame } => {
            // Same selection weight as CPU light_local_weight.
            g.le[3] = (lum * (0.5 * (1. + cos_half))).max(1e-8);
            g.kind = 2;
            g.a = v4(d, cos_half);
            g.b = v4(frame.0, 0.0);
            g.c = v4(frame.1, 0.0);
        }
    }
    g
}

/// Timestamp intervals are clipped at the previous queued command buffer's GPU end.
/// Metal may schedule a later command buffer before the preceding work finishes.
fn gpu_elapsed(cbs: &[Retained<ProtocolObject<dyn MTLCommandBuffer>>], mut prior_end: f64) -> f64 {
    let mut ms = 0.0;
    for cb in cbs {
        let end = cb.GPUEndTime();
        ms += ((end - cb.GPUStartTime().max(prior_end)) * 1e3).max(0.0);
        prior_end = prior_end.max(end);
    }
    ms
}

/// Raw fixed-sample references can run for minutes. Preserve *sums*, not
/// averages or tone-mapped frames, at completed pass boundaries. Storage is
/// private to this invocation, so an intervening render may use the pool.
#[derive(Default)]
struct ReferenceProgress {
    backed_off: bool,
    start: u32,
    stride: u32,
    sums: Vec<[f32; 4]>,
}

impl ReferenceProgress {
    fn new(enabled: bool, npx: usize) -> Self {
        let mut p = Self::default();
        #[cfg(test)]
        if crate::metal_still::UNINTERRUPTED.get() {
            return p;
        }
        // Cap host snapshots at 128 MiB. Leave adaptive, grouped and
        // oversized stills on the ordinary replay path.
        if enabled && (1..=(128 << 20) / 48).contains(&npx) && p.sums.try_reserve_exact(npx * 3).is_ok() {
            p.stride = (120_000_000 / npx).clamp(32, 256) as u32;
        }
        p
    }

    fn restore(&self, acc: &AccPool, npx: usize) {
        if self.start == 0 {
            return;
        }
        assert_eq!(self.sums.len(), npx * 3);
        for (plane, buf) in self.sums.chunks_exact(npx).zip([&acc.acc_c, &acc.acc_a, &acc.acc_n]) {
            // SAFETY: the job holds the exclusive lease on shared buffers
            // of at least npx float4s. No new commands have been submitted.
            unsafe {
                std::ptr::copy_nonoverlapping(plane.as_ptr(), buf.contents().as_ptr().cast(), npx);
            }
        }
    }

    #[cfg(test)]
    fn check_counts(&self, acc: &AccPool, npx: usize, next: u32) {
        // SAFETY: called only after validating every command while holding
        // the lease for all three accumulators. Guides preserve acc_a.w.
        let counts = unsafe { std::slice::from_raw_parts(acc.acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
        assert!(
            counts.iter().all(|p| p[3] == next as f32),
            "incomplete sample interval ending at {next}"
        );
    }

    fn save(&mut self, acc: &AccPool, npx: usize, next: u32) {
        #[cfg(test)]
        self.check_counts(acc, npx, next);
        self.sums.clear();
        for buf in [&acc.acc_c, &acc.acc_a, &acc.acc_n] {
            // SAFETY: all producing commands have completed successfully.
            // The first sample initialized every pixel of each float4 plane.
            self.sums.extend_from_slice(unsafe {
                std::slice::from_raw_parts(buf.contents().as_ptr().cast::<[f32; 4]>(), npx)
            });
        }
        self.start = next;
    }
}

// Tables 0,1,2 in StillFilter order. Sample the truncated Gaussian
// (sigma = width / 4, support +/- 1.5 widths) by inverse CDF. The Metal
// path applies the same source width multiplier as for Blackman-Harris.
fn still_filter_tables() -> Vec<f32> {
    let mut tables = filter_table().to_vec();
    let n = tables.len();
    let mut cdf = vec![0f64; 8193];
    for j in 0..8192 {
        let x = 12. * (j as f64 + 0.5) / 8192. - 6.;
        cdf[j + 1] = cdf[j] + (-0.5 * x * x).exp();
    }
    for i in 0..n {
        let u = (i as f64 + 0.5) / n as f64 * cdf[8192];
        let j = cdf.partition_point(|x| *x < u) - 1;
        let x = j as f64 + (u - cdf[j]) / (cdf[j + 1] - cdf[j]);
        tables.push((4.5 * (x / 8192. - 0.5)) as f32);
    }
    tables.extend((0..n).map(|i| 1.5 * ((i as f32 + 0.5) / n as f32 - 0.5)));
    tables
}

#[test]
fn still_filter_widths() {
    let tables = still_filter_tables();
    assert_eq!(&tables[..1024], filter_table());
    for (t, sigma) in tables.chunks_exact(1024).skip(1).zip([0.375, 1.5 / 12f32.sqrt()]) {
        assert!(t.windows(2).all(|p| p[0] <= p[1]));
        assert!(t.iter().sum::<f32>().abs() < 0.001);
        let rms = (t.iter().map(|x| x * x).sum::<f32>() / 1024.).sqrt();
        assert!((rms - sigma).abs() < 0.001);
    }
}

/// Bound to one immutable prepared scene. Never keyed by addresses or file names.
/// Only CPU-derived data and immutable texture buffers are retained here. AS
/// ownership and invalidation stay in the ordinary shared renderer cache.
pub(crate) struct CurveSet {
    pub(crate) ribbons: bool,
    pub(crate) material: u32,
    pub(crate) roughness: [f32; 2],
    pub(crate) points: Vec<[f32; 4]>,
    pub(crate) roots: Vec<[f32; 2]>,
}

impl CurveSet {
    fn stride(&self) -> usize {
        self.points.len() / self.roots.len()
    }
    fn geometry_key(&self, base: u128) -> u128 {
        fnv1a_128(&[
            b"linear-curves",
            &[self.ribbons as u8],
            &base.to_le_bytes(),
            slice_bytes(&self.points),
            slice_bytes(&self.roots),
        ])
    }
}

#[test]
fn still_curve_shape_cache_key() {
    let mut set = CurveSet {
        ribbons: false,
        material: 0,
        roughness: [0.4, 0.],
        points: vec![[0., 0., 0., 0.1], [0., 0., 1., 0.1]],
        roots: vec![[0., 0.]],
    };
    let round = set.geometry_key(0);
    set.ribbons = true;
    assert_ne!(round, set.geometry_key(0));
}

#[derive(Default)]
pub(crate) struct StillBuffers {
    pending_build: Option<initial::Build>,
    pending_upload: Option<initial::Prepared>,
    pub(crate) spare: usize,
    pub(crate) curves: Option<CurveSet>,
    pub(crate) filter: crate::pathtracer::StillFilter,
    geometry: Option<u128>,
    previous: Option<u128>,
    resize: Option<(u128, BlockResize)>,
    // Exclusive lease on the old scene while Metal reads the new positions.
    resize_flight: Option<(SceneGpuCache, ResizeWork)>,
    blocks: Vec<u128>,
    scale: f32,
    changed: Vec<std::ops::Range<usize>>,
    textures: Option<TextureBuffers>,
    pub(crate) falloff: Vec<[f32; 2]>,
    pub(crate) film: [f32; 3],
    pub(crate) limits: Option<crate::pathtracer::StillLimits>,
    pub(crate) transparent_limit: Option<u32>,
    no_shadow: Vec<usize>,
    pub(crate) lamp_flags: Vec<(bool, bool)>,
    pub(crate) camera_glossy: Vec<usize>,
    pub(crate) glossy: Vec<usize>,
    pub(crate) beckmann: Vec<usize>,
    pub(crate) gloss_mix: Vec<(usize, [f32; 4])>,
    pub(crate) sheen: Vec<(usize, [f32; 5])>,
    pub(crate) spec_levels: std::collections::BTreeMap<usize, crate::textures::LoadedMap>,
    pub(crate) filtered: Vec<(usize, f32)>,
    pub(crate) voronoi: Vec<(usize, [[f32; 4]; 6])>,
    pub(crate) card_visibility: Vec<u32>,
    pub(crate) translucent: Vec<(usize, [f32; 4])>,
    pub(crate) overlay: Vec<usize>,
    pub(crate) portals: Vec<[[f32; 3]; 3]>,
    pub(crate) scatter: Vec<(usize, crate::pathtracer::ScatterProfile)>,
}
impl StillBuffers {
    pub(crate) fn prepack(&mut self, triangles: &[crate::bvh::PackedTri], glass: Vec<bool>) {
        if self.pending_build.is_some() {
            self.pending_upload = initial::Prepared::new(triangles, glass);
        }
    }

    fn can_stage(count: usize) -> bool {
        count >= 65536
            && std::env::var_os("NB_FIRST_FRAME_PREBUILD").is_some()
            && std::env::var_os("NB_FIRST_FRAME_SHARED_UPLOAD").is_some()
            && std::env::var_os("NB_FIRST_FRAME_SINGLE_AS").is_some()
            && neoblender_ir::envvar::var("CORE_PACED").as_deref() == Ok("1")
    }

    pub(crate) fn stage_positions(&mut self, points: &[[[f32; 3]; 3]]) -> Result<(), String> {
        if Self::can_stage(points.len()) {
            self.pending_build = Some(initial::Build::positions(points)?);
        }
        Ok(())
    }

    pub(crate) fn stage_first(&mut self, tris: &[crate::bvh::PackedTri]) -> Result<(), String> {
        if self.pending_build.is_none() && Self::can_stage(tris.len()) {
            self.pending_build = Some(initial::Build::start(tris)?);
        }
        Ok(())
    }

    pub(crate) fn set_no_shadow(&mut self, indices: Vec<usize>) {
        if self.no_shadow != indices {
            self.no_shadow = indices;
            self.geometry = None;
            self.previous = None;
            self.resize = None;
        }
    }

    // The last render has completed. On the first higher resolution page
    // reserve space for its peers, so later updates touch only their own
    // texels and descriptors. Same-size node edits never move the atlas.
    pub(crate) fn update_chart(&mut self, map: &crate::textures::LoadedMap) -> Result<(), String> {
        let Some(tex) = &mut self.textures else { return Ok(()) };
        let _stage = Stage::start("chart_upload");
        let count = tex.slots.len();
        let slot = tex.slots.get_mut(&map.spec.path).ok_or("unknown chart")?;
        let bytes = &map.image.rgba;
        if bytes.len() > slot.capacity {
            let end = tex.used.checked_add(bytes.len()).ok_or("chart overflow")?;
            if end / 4 > u32::MAX as usize {
                return Err("texture atlas exceeds u32".into());
            }
            if end > tex.pixels.length() {
                let g = gpu()?;
                let reserve = bytes.len().saturating_mul(count).min(128 << 20);
                let size = end.max(tex.used.saturating_add(reserve));
                let next = g
                    .dev
                    .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
                    .ok_or("grow chart buffer")?;
                assert!(tex.used <= tex.pixels.length());
                // SAFETY: two distinct shared allocations, with space for
                // the initialized prefix. No command buffer is in flight.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tex.pixels.contents().as_ptr().cast::<u8>(),
                        next.contents().as_ptr().cast::<u8>(),
                        tex.used,
                    );
                }
                tex.pixels = next;
            }
            slot.start = tex.used;
            slot.capacity = bytes.len();
            tex.used = end;
        }
        assert!(slot.start + bytes.len() <= tex.pixels.length());
        // SAFETY: checked shared-buffer extents, element indices from
        // texture_buffers(), exclusive access between frame submissions.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                tex.pixels.contents().as_ptr().cast::<u8>().add(slot.start),
                bytes.len(),
            );
            for &i in &slot.descriptors {
                assert!(i < tex.desc.length() / std::mem::size_of::<ImageDescG>());
                let d = &mut *tex.desc.contents().as_ptr().cast::<ImageDescG>().add(i);
                d.info[..3].copy_from_slice(&[(slot.start / 4) as u32, map.image.width, map.image.height]);
            }
        }
        Ok(())
    }

    pub(crate) fn update_uv(&mut self, start: usize, updated: &[crate::bvh::PackedTri]) {
        let Some(tex) = &mut self.textures else { return };
        let rows = texture_uv(updated);
        assert!(start + rows.len() <= tex.uv.length() / std::mem::size_of::<TexTriG>());
        // SAFETY: the shared plane was built with one TexTriG per primitive.
        // The previous frame finished before this exclusive edit.
        unsafe {
            std::ptr::copy_nonoverlapping(
                rows.as_ptr(),
                tex.uv.contents().as_ptr().cast::<TexTriG>().add(start),
                rows.len(),
            );
        }
    }

    // Submit the BLAS before the CPU moves the triangle, UV and light
    // tails. Remove the predecessor from the cache before changing it.
    // A second edit invalidates the ticket, never the in-flight resources.
    pub(crate) fn begin_resize(
        &mut self,
        tris: &[crate::bvh::PackedTri],
        start: usize,
        removed: usize,
        update: &[crate::bvh::PackedTri],
    ) -> Result<(), String> {
        let count = tris.len();
        let Some(key) = self.geometry else { return Ok(()) };
        if self.spare == 0 || self.resize_flight.is_some()
            || std::env::var_os("NB_FIRST_FRAME_SHARED_UPLOAD").is_none()
            || neoblender_ir::envvar::var("CORE_PACED").as_deref() != Ok("1")
        {
            return Ok(());
        }
        let g = gpu()?;
        let mut resident = g.scene_cache.lock().map_err(|_| "scene cache lock")?;
        if !resident.as_ref().is_some_and(|sc| {
            sc.key == key && sc.isolated && sc.n_opaque as usize == count
                && !sc.has_transparent && sc.vbufs.len() == 1
                && matches!(sc.refits.as_ref(), Some((_, t)) if matches!(**t, RefitTopology::OpaqueDirect))
        }) {
            return Ok(());
        }
        let _stage = Stage::start("resize_submit");
        let mut sc = resident.take().unwrap();
        drop(resident);
        let total = count - removed + update.len();
        let edit = BlockResize { start, removed, inserted: update.len(), total, scale: 0. };
        let xyz: Vec<_> = update.iter().map(triangle_points).collect();
        let retain = std::env::var_os("NB_FIRST_FRAME_RETAIN_BLAS").is_some()
            && removed.max(update.len()) <= 65536
            && total * 36 <= sc.vbufs[0].length()
            && matches!(sc.refits, Some((0, _)));
        let prior = sc.prior.take();
        if retain {
            sc.prior = Some(PriorBlas {
                edit,
                old: tris[start..start + removed].iter().map(triangle_points).collect(),
                accel: sc.accels[0].clone(),
            });
        }
        edit.splice(&g.dev, &mut sc.vbufs[0], &xyz)?;
        let flight = if let Some(last) = prior.filter(|p| retain && edit.reverses(p.edit, &p.old, &xyz)) {
            ResizeWork::Restore(last.accel)
        } else {
            ResizeWork::Build(initial::Build::submit(sc.vbufs[0].clone(), total)?)
        };
        self.resize_flight = Some((sc, flight));
        Ok(())
    }

    // A different primitive count invalidates the single Metal BLAS and
    // the primitive-indexed UV array, but not resident textures or shaders.
    pub(crate) fn topology_changed(
        &mut self,
        tris: &[crate::bvh::PackedTri],
        start: usize,
        removed: usize,
        inserted: usize,
        scale: f32,
    ) {
        let edit = BlockResize {
            start,
            removed,
            inserted,
            total: tris.len(),
            scale,
        };
        self.resize = self.geometry.take().map(|key| (key, edit));
        self.pending_upload = None;
        self.previous = None;
        self.changed.clear();
        self.blocks.clear();
        if let Some(tex) = &mut self.textures {
            let rows = texture_uv(&tris[start..start + inserted]);
            if gpu().and_then(|g| edit.splice(&g.dev, &mut tex.uv, &rows)).is_err() {
                self.reset_maps();
            }
        }
    }

    pub(crate) fn dirty(&mut self, range: std::ops::Range<usize>, scale: f32) {
        self.pending_upload = None;
        self.resize = None;
        self.scale = scale;
        if let Some(key) = self.geometry.take() {
            self.previous = Some(key);
        }
        self.changed.push(range);
    }

    fn current_key(&mut self, tris: &[crate::bvh::PackedTri], classes: &[u8], core: bool) -> u128 {
        use rayon::prelude::*;
        if let Some(key) = self.geometry {
            return key;
        }
        let data = slice_bytes(tris);
        let base = if core && data.len() >= 1024 * 1024 {
            let n = std::mem::size_of::<crate::bvh::PackedTri>();
            if let Some(prepared) = self.pending_upload.as_mut() {
                self.blocks = std::mem::take(&mut prepared.blocks);
            } else if self.blocks.is_empty() || self.previous.is_none() {
                self.blocks = data.par_chunks(KEY_CHUNK).map(|v| fnv1a_128(&[v])).collect();
            } else {
                // The byte boundary can cut through a triangle. Rehash
                // both overlapping chunks and preserve the ordinary key.
                for range in &self.changed {
                    for i in range.start * n / KEY_CHUNK..(range.end * n).div_ceil(KEY_CHUNK) {
                        let hi = ((i + 1) * KEY_CHUNK).min(data.len());
                        self.blocks[i] = fnv1a_128(&[&data[i * KEY_CHUNK..hi]]);
                    }
                }
            }
            fnv1a_128(&[b"geometry-blocks-v1", slice_bytes(&self.blocks), classes])
        } else {
            geometry_key(tris, classes, core)
        };
        let key = self.curves.as_ref().map_or(base, |c| c.geometry_key(base));
        self.geometry = Some(key);
        key
    }

    pub(crate) fn reset_maps(&mut self) {
        self.textures = None;
    }
    pub(crate) fn attach_curves(&mut self, curves: CurveSet) {
        self.curves = Some(curves);
        self.geometry = None;
        self.textures = None;
    }
}

#[test]
fn dirty_key_covers_crossing_chunks_and_the_tail() {
    let base = crate::bvh::PackedTri {
        v0: [0.; 3],
        e1: [1., 0., 0.],
        e2: [0., 1., 0.],
        n0: [0.; 3],
        n1: [0.; 3],
        n2: [0.; 3],
        geo_n: [0., 0., 1.],
        uv0: [0.; 2],
        uv1: [0.; 2],
        uv2: [0.; 2],
        extra_uv: [[0.; 2]; 3],
        mat_idx: 0,
        obj_idx: 0,
    };
    let mut v = vec![base; 17983];
    let classes = [0];
    let mut state = StillBuffers::default();
    let first = state.current_key(&v, &classes, true);
    assert_eq!(first, geometry_key(&v, &classes, true));
    for i in [KEY_CHUNK / std::mem::size_of_val(&base), v.len() - 1, 0] {
        v[i].v0[2] = 1.;
        v[i].extra_uv[2][0] = 0.5;
        state.dirty(i..i + 1, 1.);
    }
    assert_eq!(state.previous, Some(first));
    assert_ne!(state.current_key(&v, &classes, true), first);
    assert_eq!(state.current_key(&v, &classes, true), geometry_key(&v, &classes, true));
}

/// Render `spp` samples per pixel on the GPU. Returns per-pixel averages of radiance, denoiser albedo
/// and denoiser normal, laid out like the CPU path's buffers. With `nn`, the Metal UNet denoiser runs right
/// behind the trace on the same queue, straight from the accumulation buffers.
/// Path-trace the pixels of `win` (the whole frame, or a region of it) and optionally denoise them with the Metal
/// UNet (`nn`), at the input scale `nn_scale` when given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    ctx: &Ctx,
    cam: &Camera,
    win: crate::pathtracer::Window,
    spp: u32,
    seed: u32,
    nn: bool,
    nn_scale: Option<f32>,
    adaptive: Option<crate::adaptive::Adaptive>,
    plan: Option<&crate::lightmix::GroupPlan>,
    mut still: Option<&mut StillBuffers>,
) -> Result<GpuImage, String> {
    let core = plan.is_some() || crate::renderer_core_enabled();
    let mut progress = ReferenceProgress::new(
        core && spp >= 1024 && plan.is_none() && adaptive.is_none() && !nn,
        win.w as usize * win.h as usize,
    );
    loop {
        let start = progress.start;
        let frame = crate::metal_still::run(core, start, |attempt| {
            objc2::rc::autoreleasepool(|_| {
                render_attempt(
                    ctx,
                    cam,
                    win,
                    spp,
                    seed,
                    nn,
                    nn_scale,
                    adaptive,
                    plan,
                    still.as_deref_mut(),
                    attempt,
                    &mut progress,
                )
            })
        })?;
        if let Some(frame) = frame {
            return Ok(frame);
        }
        debug_assert!(progress.start > start && progress.start < spp);
        // No commands, cache leases, or Objective-C temporaries held here.
        // A short gap lets the compositor issue work on a shared Mac.
        std::thread::sleep(std::time::Duration::from_millis(8));
    }
}

#[allow(clippy::too_many_arguments)]
fn render_attempt(
    ctx: &Ctx,
    cam: &Camera,
    win: crate::pathtracer::Window,
    spp: u32,
    seed: u32,
    nn: bool,
    nn_scale: Option<f32>,
    adaptive: Option<crate::adaptive::Adaptive>,
    plan: Option<&crate::lightmix::GroupPlan>,
    mut still: Option<&mut StillBuffers>,
    attempt: &Attempt,
    progress: &mut ReferenceProgress,
) -> Result<Option<GpuImage>, String> {
    // Buffers, dispatches and the denoiser cover the window; batch sizes follow the whole frame, so every pixel
    // accumulates its samples in the same groups as in a full render.
    let (w, h) = (win.w, win.h);
    let film_npx = win.film_npx();
    // Anisotropic GGX lobes are CPU-only for now; the caller falls back to the CPU tracer.
    if ctx.mats.iter().any(|m| m.m.anisotropic > 0.0 || m.m.graph.is_some()) {
        return Err("anisotropic / node-graph materials render on the CPU path tracer".into());
    }
    let dbg = neoblender_ir::envvar::var_os("DEBUG").is_some();
    let lap = |what: &str, t: std::time::Instant| {
        if dbg {
            eprintln!("hb: {what:<14} {:7.2} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    };
    let tp = std::time::Instant::now();
    let g = gpu()?;
    lap("metal init", tp);
    let tp = std::time::Instant::now();
    let dev = &*g.dev;
    let tris = &ctx.tris;
    if tris.is_empty() {
        return Err("empty scene".into());
    }

    // --- scene buffers + acceleration structure (cached across unchanged-scene renders) --------
    let scene_buffers = Stage::start("scene_buffers");
    let mut mats: Vec<MatG> = ctx.mats.iter().map(mat_g).collect();
    let scattering = still
        .as_ref()
        .is_some_and(|b| !b.scatter.is_empty() || b.curves.is_some());
    if let Some(state) = &still {
        use crate::pathtracer::ScatterProfile;
        // The secondary acceleration structure is already used for curves.
        // SSS boundary queries currently use the opaque structure exclusively.
        if !state.no_shadow.is_empty()
            && (state.curves.is_some() || state.scatter.iter().any(|(i, _)| state.no_shadow.contains(i)))
        {
            return Err(
                "non-shadow surfaces need a separate triangle AS and cannot themselves be walk boundaries".into(),
            );
        }
        if let Some(curves) = &state.curves {
            mats[curves.material as usize].color2 = [
                curves.roughness[0],
                curves.roughness[1],
                curves.ribbons as u8 as f32,
                0.,
            ];
        }
        for &(index, [r, g, b, weight, roughness]) in &state.sheen {
            if mats[index].flags & 1 != 0
                || state.scatter.iter().any(|(i, _)| *i == index)
                || state.voronoi.iter().any(|(i, _)| *i == index)
                || state.curves.as_ref().is_some_and(|c| c.material as usize == index)
            {
                return Err("sheen conflicts with procedural, scattering or curve parameters".into());
            }
            mats[index].flags |= 256;
            mats[index].color2 = [r, g, b, weight];
            mats[index].pa = roughness;
        }
        for &(index, mix) in &state.gloss_mix {
            if mats[index].flags & (1 | 256) != 0
                || state.scatter.iter().any(|(i, _)| *i == index)
                || state.curves.as_ref().is_some_and(|c| c.material as usize == index)
            {
                return Err("incompatible gloss mix".into());
            }
            mats[index].flags |= 4096;
            mats[index].color2 = mix;
        }
        for &(index, tint) in &state.translucent {
            if mats[index].flags & (1 | 256 | 4096) != 0
                || state.scatter.iter().any(|(i, _)| *i == index)
                || state.curves.as_ref().is_some_and(|c| c.material as usize == index)
            {
                return Err("incompatible translucent material".into());
            }
            mats[index].flags |= 512;
            mats[index].color2 = tint;
        }
        for &index in &state.overlay {
            mats[index].flags |= 1024;
        }
        for &(index, cosine) in &state.filtered {
            mats[index].flags |= 64;
            mats[index].pscale = cosine;
        }
        for &index in &state.beckmann {
            mats[index].flags |= 32768 | 32;
        }
        for &index in &state.glossy {
            mats[index].flags |= 32;
        }
        for &index in &state.no_shadow {
            mats[index].flags |= 8192;
        }
        for &index in &state.camera_glossy {
            mats[index].flags |= 16;
        }
        for &(index, profile) in &state.scatter {
            match profile {
                ScatterProfile::RandomWalk { radius, weight } | ScatterProfile::RefractiveWalk { radius, weight } => {
                    if matches!(profile, ScatterProfile::RefractiveWalk { .. }) {
                        mats[index].flags |= 2048;
                    }
                    mats[index].flags |= 4;
                    // Shared with procedural color 2, mutually exclusive by construction.
                    mats[index].color2 = v4(radius, weight);
                }
            }
        }
    }
    let mut objinv: Vec<[f32; 4]> = ctx.obj_inv.iter().flat_map(|m| m.iter().copied()).collect();
    // Append two records after the existing transforms. They participate in
    // shading_key, so moving the texture does not invalidate the geometry.
    if let Some(state) = &still {
        for &(index, rows) in &state.voronoi {
            let slot = u32::try_from(objinv.len() / 3).map_err(|_| "too many transforms")?;
            if slot >= 1 << 24 {
                return Err("Voronoi transform index not exactly representable".into());
            }
            mats[index].flags |= 128;
            mats[index].pa = slot as f32;
            objinv.extend(rows);
        }
    }
    let ls = &ctx.lights;
    let mut lights: Vec<LightG> = ls.analytic.iter().map(light_g).collect();
    if let Some(state) = &still {
        // Keep bit zero for the spot cone. The card mask is stored separately.
        for (light, &(no_shadow, no_mis)) in lights.iter_mut().zip(&state.lamp_flags) {
            light.has_spot |= (u32::from(no_shadow) << 1) | (u32::from(no_mis) << 2);
        }
        for (light, &[reach, smooth]) in lights.iter_mut().zip(&state.falloff) {
            light.falloff_smooth = smooth;
            if light.kind == 0 {
                light.c[3] = reach;
            }
        }
    }
    if let Some(plan) = plan {
        if plan.indices.len() != lights.len() {
            return Err("light group layout mismatch".into());
        }
        for (light, &id) in lights.iter_mut().zip(&plan.indices) {
            light.group = id;
        }
    }
    // Ordinary portals guide the environment proposal. Finite cards
    // additionally bound its radiance. Both share the environment slot
    // and stay outside the analytic emitter range and selection table.
    let source_count = lights.len();
    if let Some(state) = &still {
        for (slot, &[point, u, v]) in state.portals.iter().enumerate() {
            let length = |a: [f32; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            let x = u.map(|q| q / length(u));
            let y = v.map(|q| q / length(v));
            let n = [
                x[1] * y[2] - x[2] * y[1],
                x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - x[1] * y[0],
            ];
            lights.push(LightG {
                kind: 3,
                has_spot: state.card_visibility.get(slot).copied().unwrap_or_default(),
                a: v4(point, length(u)),
                b: v4(x, length(v)),
                c: v4(y, 0.),
                d: v4(n, 0.),
                ..Default::default()
            });
        }
    }
    let mut meshl: Vec<MeshL> = ls
        .mesh
        .iter()
        .map(|m| MeshL {
            tri: m.tri,
            area: m.area,
            pm: m.pm,
            _pad1: 0,
            le: v4(m.le, 0.0),
        })
        .collect();
    let env = &ctx.env;

    let (b_env, b_env_alias) = world_buffers(g, env)?;

    // A shadow exclusion alone does not make an object transparent.
    // Fused stills may keep such surfaces in the primary AS. If a real
    // alpha map exists, use the original two-AS path for both classes.
    let single = plan.is_none()
        && still
            .as_ref()
            .is_some_and(|s| s.limits.is_some() && !s.no_shadow.is_empty())
        && std::env::var_os("NB_FIRST_FRAME_SINGLE_AS").is_some()
        && !ctx
            .mats
            .iter()
            .any(|mi| mi.transparency > 0. || mi.maps.as_ref().is_some_and(|a| a.has_alpha()));
    // Geometry and contact labels depend on the triangle stream and just two
    // properties of the material palette. Do not reuse after an alpha-map or
    // dielectric transition, even if the vertex positions are unchanged.
    let classes: Vec<u8> = ctx
        .mats
        .iter()
        .zip(&mats)
        .map(|(mi, m)| {
            u8::from(
                (!single && m.flags & 8192 != 0)
                    || mi.transparency > 0.
                    || mi.maps.as_ref().is_some_and(|a| a.has_alpha()),
            ) | (u8::from(m.p1[2] > 1e-5) << 1)
        })
        .collect();
    let core = attempt.core;
    let di = crate::light_grid::mode(ls, core);
    let distribution = if di != 0 {
        crate::light_grid::Distribution::configured()
    } else {
        crate::light_grid::Distribution::Local
    };
    // Match the non-tree lamp/triangle split for finite emissive cards.
    // Within the card group we still sample windows in solid angle.
    let sampling = neoblender_ir::envvar::var("STILL_GLOBAL_LIGHTS");
    let card_mode = matches!(sampling.as_deref().unwrap_or("auto"), "auto" | "area")
        && still.as_ref().is_some_and(|s| s.limits.is_some())
        && di == 0
        && source_count > 0
        && ls.env_entry.is_some()
        && ls.mesh_entry.is_some()
        && !meshl.is_empty()
        && lights.len() > source_count
        && lights[source_count..].iter().all(|l| l.has_spot & 1 != 0);
    let mut card_prob = 0.;
    let area_alias;
    let alias = if card_mode {
        let areas: Vec<_> = meshl.iter().map(|m| m.area).collect();
        let total: f32 = areas.iter().sum();
        let cards: f32 = lights[source_count..].iter().map(|l| l.a[3] * l.b[3]).sum();
        card_prob = (0.5 * cards / (total + cards)).clamp(1e-6, 0.5 - 1e-6);
        for m in &mut meshl {
            m.pm = m.area / total;
        }
        area_alias = crate::envmap::build_alias_table(&areas);
        &area_alias
    } else {
        &ls.mesh_alias
    };
    // Only the packed still path opted into UV emitters has reciprocal
    // mesh-hit and direct sampling. Keep the old alias data everywhere else.
    let tree = if !card_mode
        && core
        && di == 0
        && still.is_some()
        && meshl.len() >= emitter_tree::MIN_LIGHTS
        && ctx.transport.directional != 0
        && ctx.transport.flat_lights == 0
        && ctx.transport.direct == 0.
        && ctx.transport.indirect == 0.
        && meshl.iter().any(|l| {
            let m = &ctx.mats[tris[l.tri as usize].mat_idx as usize];
            m.maps.as_ref().is_some_and(|v| v.emission.is_some())
        })
    {
        emitter_tree::build(tris, &mut meshl, ls.mesh_radius)
    } else {
        None
    };
    let alias_bytes = tree.as_deref().unwrap_or_else(|| slice_bytes(alias));
    let fixed_key = fnv1a_128(&[
        &[u8::from(di != 0), distribution as u8],
        slice_bytes(&ls.mesh_center),
        slice_bytes(&[ls.mesh_radius, ls.mesh_power, ls.env_irrad]),
        slice_bytes(&objinv),
        // Light-grid cells also depend on emitter positions.
        if di != 0 { slice_bytes(&lights) } else { &[] },
        slice_bytes(&meshl),
        slice_bytes(&ls.sel_cdf),
        slice_bytes(&ls.sel_pdf),
        alias_bytes,
        slice_bytes(&ls.tri_to_mesh),
    ]);
    let shading_key = fnv1a_128(&[&fixed_key.to_le_bytes(), slice_bytes(&mats), slice_bytes(&lights)]);
    let upload_shading = || -> Result<ShadingBuffers, String> {
        Ok(ShadingBuffers {
            fixed_key,
            key: shading_key,
            b_mats: buf_with(dev, &mats).ok_or("buffer")?,
            b_objinv: buf_with(dev, &objinv).ok_or("buffer")?,
            b_lights: buf_with(dev, &lights).ok_or("buffer")?,
            b_sel_cdf: if di != 0 {
                buf_with(dev, &crate::light_grid::build(ls, distribution))
            } else {
                buf_with(dev, &ls.sel_cdf)
            }
            .ok_or("light distribution buffer")?,
            b_sel_pdf: buf_with(dev, &ls.sel_pdf).ok_or("buffer")?,
            b_meshl: buf_with(dev, &meshl).ok_or("buffer")?,
            b_mesh_alias: match &tree {
                Some(bytes) => buf_with(dev, bytes),
                None => buf_with(dev, alias),
            }
            .ok_or("buffer")?,
            b_t2m: buf_with(dev, &ls.tri_to_mesh).ok_or("buffer")?,
        })
    };
    let pending_build = still.as_deref_mut().and_then(|state| state.pending_build.take());
    let spare = still.as_ref().map_or(0, |state| state.spare);
    let resize = still.as_deref_mut().and_then(|state| state.resize.take());
    let defer_key = core && resize.is_some() && still.as_ref().is_some_and(|s| s.curves.is_none());
    let resize_flight = still.as_deref_mut().and_then(|s| s.resize_flight.take());
    let mut compute_key = || {
        let _timer = Stage::start("geometry_key");
        match still.as_deref_mut() {
            Some(state) if core || state.curves.is_some() => state.current_key(tris, &classes, core),
            _ => geometry_key(tris, &classes, core),
        }
    };
    let mut scene_key = (!defer_key).then(&mut compute_key);
    let mut resident = g.scene_cache.lock().map_err(|_| "scene cache lock")?;
    // Publish only a completed scene. All early exits leave the cache empty.
    let mut sc_guard = resident.take();
    let mut cache_hit = false;
    let mut as_build_cb = None;
    let mut flight = None;
    if let Some((sc, build)) = resize_flight {
        if defer_key && resize.is_some_and(|(k, _)| k == sc.key) {
            sc_guard = Some(sc);
            flight = Some(build);
        } else {
            // Another edit invalidated the speculative scene. Never expose
            // its modified vertex buffer under the predecessor key.
            build.wait(attempt)?;
        }
    }
    if let (Some(sc), Some((previous, edit))) = (sc_guard.as_mut(), resize) {
        if defer_key && previous == sc.key && edit.removed != edit.inserted {
            let speculative = flight.is_some();
            let work = resize_still(g, sc, tris, &mats, &classes, edit, flight, attempt, || {
                scene_key = Some(compute_key());
            })?;
            if let Some(work) = work {
                let accel = match work {
                    ResizeWork::Build(build) => {
                        let accel = build.accel.clone();
                        as_build_cb = Some(build.command());
                        accel
                    }
                    ResizeWork::Restore(accel) => {
                        if timing() {
                            eprintln!("NB_STAGE restored_blas 1");
                        }
                        accel
                    }
                };
                sc.accels = vec![accel];
                sc.key = scene_key.expect("successful resize computed its key");
            } else if speculative {
                sc_guard = None;
            }
        }
    }
    let scene_key = scene_key.unwrap_or_else(compute_key);
    let dirty = still.as_deref_mut().and_then(|state| {
        let ranges = std::mem::take(&mut state.changed);
        state.previous.take().map(|old| (old, ranges, state.scale))
    });
    let prepared_upload = still.as_deref_mut().and_then(|b| b.pending_upload.take());
    let mut staged_uv = None;
    let curves = still.as_ref().and_then(|b| b.curves.as_ref());
    if let (Some(sc), Some((previous, ranges, scale))) = (sc_guard.as_mut(), dirty) {
        if core
            && curves.is_none()
            && previous == sc.key
            && scene_key != previous
            && patch_still(g, sc, tris, &mats, &classes, &ranges, scale, attempt)?
        {
            sc.key = scene_key;
        }
    }
    if let Some(sc) = sc_guard.as_mut().filter(|sc| sc.key == scene_key) {
        if sc.shading.key == shading_key {
            cache_hit = true;
        } else if core {
            // Allocate first: a failed refresh must leave the previous snapshot intact.
            if sc.shading.fixed_key == fixed_key
                && sc.shading.b_mats.length() == std::mem::size_of_val(mats.as_slice())
                && sc.shading.b_lights.length() == std::mem::size_of_val(lights.as_slice())
                && still.is_some()
            {
                let _timer = Stage::start("patch_upload");
                // The mutex lease excludes concurrent readers, and the
                // matching lengths exclude growth and empty sentinel arrays.
                patch_records(&sc.shading.b_mats, &mats);
                patch_records(&sc.shading.b_lights, &lights);
                sc.shading.key = shading_key;
            } else {
                sc.shading = upload_shading()?;
            }
            cache_hit = true;
            if dbg {
                eprintln!("nb: reused Metal AS, updated shading");
            }
        }
    }
    // Account for the command even if a cache hit or different final
    // opacity classes make the speculative build unnecessary.
    if cache_hit {
        if let Some(build) = pending_build.as_ref() {
            build.wait(attempt)?;
        }
    } else {
        let packing = Stage::start("pack");
        let prepared_upload = prepared_upload
            .filter(|p| core && pending_build.is_some() && spare == 0 && curves.is_none() && p.classes == classes);
        let mut isolated = prepared_upload.is_some();
        let (flags, partners) = if isolated {
            (Vec::new(), vec![0; tris.len().max(1)])
        } else if pending_build.is_some() && mats.iter().all(|m| m.p1[2] <= 1e-5) {
            // No transmissive material means there cannot be opposing
            // dielectric partners. The isolated case has all-zero flags.
            isolated = true;
            (vec![(0., [0.; 3]); tris.len()], vec![0; tris.len().max(1)])
        } else {
            contact_buffers(tris, &mats, false, &mut isolated).expect("initial contact buffers")
        };
        let mut prepared_contacts = None;
        let direct = if let Some(upload) = prepared_upload {
            if timing() {
                eprintln!("NB_STAGE prepack_hit 1");
            }
            staged_uv = upload.uv;
            prepared_contacts = upload.contacts;
            Some(upload.direct)
        } else if core
            && still.is_some()
            && curves.is_none()
            && !tris.is_empty()
            && std::env::var_os("NB_FIRST_FRAME_SHARED_UPLOAD").is_some()
            && tris.iter().all(|t| classes[t.mat_idx as usize] & 1 == 0)
        {
            initial::upload(dev, tris, initial::Flags::Full(&flags), spare)
        } else {
            None
        };
        let (large_geometry, counts, verts, tri_g, tri_v, prim_to_tri) = if let Some(ref buffers) = direct {
            (
                buffers.large,
                [tris.len(), 0],
                [Vec::new(), Vec::new()],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let tri_g: Vec<TriG> = tris
                .iter()
                .zip(&flags)
                .map(|(t, flag)| TriG {
                    gn: v4(t.geo_n, flag.0),
                    n0: h4(t.n0),
                    n1: h4(t.n1),
                    n2: h4(t.n2),
                    mat: t.mat_idx,
                    obj: t.obj_idx,
                })
                .collect();
            let tri_v: Vec<TriV> = tris
                .iter()
                .zip(&flags)
                .map(|(t, flag)| TriV {
                    v0: v4(t.v0, flag.1[0]),
                    e1: v4(t.e1, flag.1[1]),
                    e2: v4(t.e2, flag.1[2]),
                })
                .collect();
            let mut large_geometry = false;
            let mut verts: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
            let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
            for (i, t) in tris.iter().enumerate() {
                let k = usize::from(classes[t.mat_idx as usize] & 1);
                let v1 = [t.v0[0] + t.e1[0], t.v0[1] + t.e1[1], t.v0[2] + t.e1[2]];
                let v2 = [t.v0[0] + t.e2[0], t.v0[1] + t.e2[1], t.v0[2] + t.e2[2]];
                large_geometry =
                    large_geometry || needs_source_query(t.v0) || needs_source_query(v1) || needs_source_query(v2);
                verts[k].extend_from_slice(&t.v0);
                verts[k].extend_from_slice(&v1);
                verts[k].extend_from_slice(&v2);
                ids[k].push(i as u32);
            }
            let prim_to_tri: Vec<u32> = ids[0].iter().chain(ids[1].iter()).copied().collect();
            (
                large_geometry,
                [ids[0].len(), ids[1].len()],
                verts,
                tri_g,
                tri_v,
                prim_to_tri,
            )
        };
        drop(packing);
        // Validate the corner slots against the most recent full build.
        // Rebuild periodically to bound tree degradation after large edits.
        // A new direct upload has no verified delta. Build it from scratch
        // (or adopt the pending build), and validate future edits in place.
        let source = sc_guard.as_ref().filter(|old| {
            direct.is_none()
                && curves.is_none()
                && core
                && old.n_opaque as usize == counts[0]
                && old.n_transp == counts[1]
                && old.refits.as_ref().is_some_and(|(n, t)| *n < 8 && t.permits_snapshot(&verts, &old.vbufs))
        });
        let refits = if let Some((n, t)) = source.and_then(|s| s.refits.as_ref()) {
            Some((n + 1, Arc::clone(t)))
        } else if core && curves.is_none() {
            if direct.is_some() {
                Some((0, Arc::new(RefitTopology::OpaqueDirect)))
            } else if counts[1] > 0 && still.is_some() && std::env::var_os("NB_FIRST_FRAME_SHARED_UPLOAD").is_some() {
                if timing() {
                    eprintln!("NB_STAGE split_direct 1");
                }
                Some((0, Arc::new(RefitTopology::SplitDirect)))
            } else {
                RefitTopology::build(&verts).map(|t| (0, Arc::new(t)))
            }
        } else {
            None
        };
        if dbg && core {
            eprintln!("nb: still AS refit generation {}", refits.as_ref().map_or(0, |p| p.0));
        }
        let mut accels: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>> = Vec::new();
        let mut vbufs: Vec<Buffer> = Vec::new();
        if let Some(build) = pending_build.as_ref() {
            build.wait(attempt)?;
        }
        if let Some(build) = pending_build.filter(|build| {
            spare == 0 && source.is_none() && direct.as_ref().is_some_and(|upload| build.matches(upload))
        }) {
            if timing() {
                eprintln!("NB_STAGE early_hit 1");
            }
            accels.push(build.accel.clone());
            vbufs.push(direct.as_ref().unwrap().vertices.clone());
            as_build_cb = Some(build.command());
        } else {
            let cb = g.queue.commandBuffer().ok_or("command buffer")?;
            let ae = cb.accelerationStructureCommandEncoder().ok_or("AS encoder")?;
            let mut scratch_bufs = Vec::new();
            for k in 0..2 {
                if counts[k] == 0 {
                    continue;
                }
                let vb = if let Some(ref buffers) = direct {
                    buffers.vertices.clone()
                } else {
                    editable_buffer(dev, &verts[k], spare * 9).ok_or("buffer")?
                };
                let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                geo.setVertexBuffer(Some(&vb));
                geo.setVertexStride(12);
                geo.setTriangleCount(counts[k]);
                // Transparent triangles stay non-opaque so shadow queries see each one as a candidate.
                geo.setOpaque(k == 0);
                geo.setAllowDuplicateIntersectionFunctionInvocation(false);
                let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
                if core {
                    desc.setUsage(MTLAccelerationStructureUsage::Refit);
                }
                let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
                desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
                let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
                let accel = dev
                    .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                    .ok_or("acceleration structure alloc")?;
                let scratch = dev
                    .newBufferWithLength_options(
                        if source.is_some() {
                            sizes.refitScratchBufferSize.max(16)
                        } else {
                            sizes.buildScratchBufferSize.max(16)
                        },
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or("scratch alloc")?;
                if let Some(old) = source {
                    // SAFETY: same shape and usage, newly allocated destination.
                    // Command buffer retains all resources until execution completes.
                    unsafe {
                        ae.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                            &old.accels[accels.len()],
                            &desc,
                            Some(&accel),
                            Some(&scratch),
                            0,
                        );
                    }
                } else {
                    ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        &accel, &desc, &scratch, 0,
                    );
                }
                scratch_bufs.push(scratch);
                accels.push(accel);
                vbufs.push(vb);
            }
            if let Some(curve) = curves {
                if counts[0] == 0 || counts[1] != 0 {
                    return Err("invalid fiber AS layout".into());
                }
                let stride = curve.stride();
                let indices: Vec<u32> = (0..curve.roots.len())
                    .flat_map(|i| (0..stride - 1).map(move |j| (i * stride + j) as u32))
                    .collect();
                let points = buf_with(dev, &curve.points).ok_or("curve points")?;
                let starts = buf_with(dev, &indices).ok_or("curve starts")?;
                let geo = MTLAccelerationStructureCurveGeometryDescriptor::descriptor();
                geo.setCurveBasis(MTLCurveBasis::Linear);
                if curve.ribbons {
                    geo.setCurveType(MTLCurveType::Flat);
                    geo.setCurveEndCaps(MTLCurveEndCaps::None);
                } else {
                    geo.setCurveType(MTLCurveType::Round);
                    geo.setCurveEndCaps(MTLCurveEndCaps::Sphere);
                }
                geo.setIndexType(MTLIndexType::UInt32);
                geo.setControlPointFormat(MTLAttributeFormat::Float3);
                geo.setRadiusFormat(MTLAttributeFormat::Float);
                geo.setOpaque(true);
                // SAFETY: tightly interleaved float4 buffer. All u32 start
                // indices address a pair of consecutive points on one strand.
                unsafe {
                    geo.setSegmentCount(indices.len());
                    geo.setSegmentControlPointCount(2);
                    geo.setControlPointCount(curve.points.len());
                    geo.setControlPointBuffer(Some(&points));
                    geo.setControlPointStride(16);
                    geo.setRadiusBuffer(Some(&points));
                    geo.setRadiusBufferOffset(12);
                    geo.setRadiusStride(16);
                    geo.setIndexBuffer(Some(&starts));
                }
                let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
                let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
                desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
                let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
                let accel = dev
                    .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                    .ok_or("curve AS")?;
                let scratch = dev
                    .newBufferWithLength_options(
                        sizes.buildScratchBufferSize.max(16),
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or("curve scratch")?;
                ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &desc, &scratch, 0);
                scratch_bufs.push(scratch);
                accels.push(accel);
                vbufs.extend([points, starts]);
            }
            ae.endEncoding();
            cb.commit();
            attempt.wait(&cb, "AS build/refit", 1)?;
            if timing() {
                let mode = if source.is_some() { "refit" } else { "build" };
                eprintln!("NB_STAGE {mode} {:.6}", gpu_elapsed(std::slice::from_ref(&cb), 0.));
            }
            as_build_cb = Some(cb);
        }
        let has_transparent = counts[1] != 0;
        let has_transmission = mats.iter().any(|m| m.p1[2] > 1e-5);
        sc_guard = Some(SceneGpuCache {
            prior: None,
            isolated,
            contacts: prepared_contacts.or_else(|| {
                (still.is_some() && has_transmission && curves.is_none()).then(|| ContactCache::new(tris, &mats))
            }),
            large_geometry,
            key: scene_key,
            refits,
            accels,
            vbufs,
            b_tris: if let Some(ref buffers) = direct {
                buffers.geometry.clone()
            } else {
                editable_buffer(dev, &tri_g, spare).ok_or("buffer")?
            },
            b_triv: if let Some(ref buffers) = direct {
                buffers.edges.clone()
            } else if let Some(curve) = curves {
                // The typed triangle array is followed by float4 controls
                // and float2 root coordinates in the same shared binding.
                let bytes = [
                    slice_bytes(&tri_v),
                    slice_bytes(&curve.points),
                    slice_bytes(&curve.roots),
                ]
                .concat();
                buf_with(dev, &bytes).ok_or("curve shading")?
            } else {
                editable_buffer(dev, &tri_v, spare).ok_or("buffer")?
            },
            shading: upload_shading()?,
            b_p2t: if let Some(buffers) = direct {
                buffers.indices
            } else {
                buf_with(dev, &prim_to_tri).ok_or("buffer")?
            },
            b_partners: buf_with(dev, &partners).ok_or("buffer")?,
            has_transparent,
            n_opaque: counts[0] as u32,
            n_transp: counts[1],
            has_transmission,
        });
    }
    let sc = sc_guard.as_ref().unwrap();
    // Precision depends on scene scale, independent of the scheduler.
    let source_query = sc.large_geometry || needs_source_query(cam.eye);
    if dbg {
        eprintln!(
            "nb: Metal core={core} source_query={source_query} refittable={} lights={} selection={di}",
            sc.refits.is_some(),
            lights.len()
        );
    }
    let (as_opaque, as_transp) = match (sc.n_opaque == 0, !sc.has_transparent && curves.is_none()) {
        (false, false) => (&sc.accels[0], &sc.accels[1]),
        _ => (&sc.accels[0], &sc.accels[0]),
    };
    let accels = &sc.accels;
    let vbufs = &sc.vbufs;
    let b_tris = &sc.b_tris;
    let b_triv = &sc.b_triv;
    let b_mats = &sc.shading.b_mats;
    let b_objinv = &sc.shading.b_objinv;
    let b_lights = &sc.shading.b_lights;
    let b_sel_cdf = &sc.shading.b_sel_cdf;
    let b_sel_pdf = &sc.shading.b_sel_pdf;
    let b_meshl = &sc.shading.b_meshl;
    let b_mesh_alias = &sc.shading.b_mesh_alias;
    let b_t2m = &sc.shading.b_t2m;
    let b_p2t = &sc.b_p2t;
    let b_partners = &sc.b_partners;
    let has_transparent = sc.has_transparent;
    let n_opaque = sc.n_opaque;
    let n_transp = sc.n_transp;
    let has_transmission = sc.has_transmission;

    let npx = (w as usize) * (h as usize);
    // Reuse pooled accumulation buffers (overwritten when sample_start == 0, so zero CPU clearing cost).
    let mut acc_guard = g.acc_pool.lock().map_err(|_| "acc pool lock")?;
    // Only guided stills need a second float4 plane. It has the same
    // pixel ownership as accumulation, including across small dispatches.
    let guide = sampling.as_deref() == Ok("guided") && still.as_ref().is_some_and(|s| s.limits.is_some());
    if guide && (progress.stride != 0 || adaptive.is_some()) {
        return Err("indirect guiding requires fixed samples without checkpoints".into());
    }
    let color_bytes = (npx * if guide { 32 } else { 16 }).max(16);
    let need_alloc = acc_guard
        .as_ref()
        .map_or(true, |p| p.cap_px < npx || p.acc_c.length() < color_bytes);
    if need_alloc {
        let bytes = (npx * 16).max(16);
        let mk = || {
            dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or("acc buffer")
        };
        *acc_guard = Some(AccPool {
            cap_px: npx,
            acc_c: dev
                .newBufferWithLength_options(color_bytes, MTLResourceOptions::StorageModeShared)
                .ok_or("color buffer")?,
            acc_a: mk()?,
            acc_n: mk()?,
        });
    }
    let acc_ref = acc_guard.as_ref().unwrap();
    progress.restore(acc_ref, npx);
    let (acc_c, acc_a, acc_n) = (acc_ref.acc_c.clone(), acc_ref.acc_a.clone(), acc_ref.acc_n.clone());

    lap("upload", tp);
    drop(scene_buffers);
    let bindings = Stage::start("bindings");
    let tp = std::time::Instant::now();
    let glass_guide = if (crate::pathtracer::physics_reference() || crate::pathtracer::reciprocal_bsdf())
            && ls.mirror_plane[..3].iter().any(|&x| x != 0.) {
            // A negative signed height distinguishes a plane from a glass cone.
            if ls.mirror_plane[3] > 0. { ls.mirror_plane.map(|x| -x) } else { ls.mirror_plane }
        } else if crate::pathtracer::physics_reference() {
            [0.; 4]
        } else if core && has_transmission && neoblender_ir::envvar::var("CORE_GI").as_deref() == Ok("glass") {
        glass_proposal(tris, &mats)
    } else {
        [0.; 4]
    };
    let mut params = Params {
        precise_hit: u32::from(core || source_query),
        glass_guide,
        width: w,
        height: h,
        win_x: win.x,
        win_y: win.y,
        film_w: win.film_w,
        film_h: win.film_h,
        seed,
        max_bounce: ctx.max_bounce,
        transport: ctx.transport,
        n_lights: source_count as u32,
        n_mesh: meshl.len() as u32,
        env_entry: ls.env_entry.map_or(-1, |e| e as i32),
        mesh_entry: ls.mesh_entry.map_or(-1, |e| e as i32),
        env_w: env.width as u32,
        env_h: env.height as u32,
        env_strength: env.strength,
        env_total: env.sampling_integral(),
        env_solid: if env.solid.is_some() && env.width > 1 {
            3 // Solid transport with a textured background
        } else {
            env.device_kind()
        },
        n_sel: ls.sel_pdf.len() as u32,
        env_solid_color: v4(env.solid.unwrap_or([0.0; 3]), env.rotation_turns),
        camera_bg: v4(
            ctx.camera_background.unwrap_or([0.; 3]),
            ctx.camera_background.is_some() as u32 as f32,
        ),
        eye: v4(cam.eye, still.as_ref().map_or(0., |s| s.film[2])),
        fwd: v4(cam.fwd, 0.0),
        right: v4(cam.right, still.as_ref().map_or(0., |s| s.film[0])),
        up: v4(cam.up, still.as_ref().map_or(0., |s| s.film[1])),
        half_w: cam.half_w,
        half_h: cam.half_h,
        aperture: cam.aperture,
        focus: cam.focus,
        pixel_spread: ctx.pixel_spread,
        fog_anisotropy: ctx.fog_anisotropy,
        has_transparent: has_transparent as u32,
        n_opaque,
        fog_color_density: v4(ctx.fog_color, ctx.fog_density),
        raster_lighting: v4(
            ctx.raster_ambient,
            ((ctx.raster_emission_visible as u32) | ((ctx.raster_direct_rough as u32) << 1)) as f32,
        ),
        mesh_sphere: v4(ls.mesh_center, ls.mesh_radius),
        // z = 1 + the upper bound of the BSDF-visible lights (0 scans all).
        light_irrad: [
            ls.env_irrad,
            ls.mesh_power,
            if core {
                let end = lights.iter().rposition(|l| match l.kind {
                    0 => true,
                    1 => l.a[3] > 0.,
                    _ => l.a[3] < 1.,
                });
                end.map_or(1, |i| i + 2) as f32
            } else {
                0.
            },
            di as f32,
        ],
        ..Default::default()
    };

    if let Some(c) = curves {
        params.curves = [c.stride() as u32, c.material, tris.len() as u32, c.points.len() as u32];
    }
    let prepared_still = still.is_some();
    let limits = still.as_ref().and_then(|s| s.limits);
    // Only the fused sampler carries the lamp shadow override through
    // visibility. Preserve it even on untextured previews without limits.
    let unshadowed = still
        .as_ref()
        .is_some_and(|s| s.lamp_flags.iter().any(|&(skip, _)| skip));
    if let Some(config) = limits {
        let [a, b, d] = config.bounces;
        params.transport.diffuse = a;
        params.transport.glossy = b;
        params.transport.transmission = d;
        params.limits = [a, b, d, 1 + (lights.len() - source_count) as u32];
        params.still_budget[0] = still.as_ref().and_then(|s| s.transparent_limit).unwrap_or(8);
        let mode = match sampling.as_deref() {
            Ok("1") => 1.,
            Ok("uniform") => 2.,
            Ok("sky") => 4.,
            Ok("mesh") => 5.,
            Ok("paired") => 6.,
            Ok("guided") => 7.,
            _ if card_mode => {
                params.light_irrad[0] = card_prob;
                8.
            }
            Ok("0") => 0.,
            // Outside luminance is a poor predictor of irradiance behind
            // walls and blinds. Stratify sky portals and lamps as peers.
            _ if lights.len() > source_count && env.solid.is_none() => 3.,
            _ => 0.,
        };
        let filter = still.as_ref().unwrap().filter as u32;
        params.fast_gi = [config.ao_bounces as f32, config.ao_distance, mode, filter as f32];
        params.controls = [
            3. * config.clamp[0],
            3. * config.clamp[1],
            if config.blur_glossy > 0. {
                config.blur_glossy.recip()
            } else {
                f32::MAX
            },
            config.filter_scale,
        ];
    }
    let has_volume = ctx.fog_density > 0.0 && ctx.fog_color.iter().any(|&v| v > 0.0);
    let textured = still.as_ref().is_some_and(|s| !s.spec_levels.is_empty())
        || ctx.mats.iter().any(|m| m.maps.is_some())
        || ctx.camera_background_map.is_some()
        || ctx.raster_fog.is_some();
    let transient;
    let texture_data = if !textured {
        None
    } else if let Some(state) = still {
        if state.textures.is_none() {
            let _time = Stage::start("texture_init");
            state.textures = Some(texture_buffers(
                dev,
                ctx,
                Some(&state.spec_levels),
                state.spare,
                staged_uv,
            )?);
        }
        state.textures.as_ref()
    } else {
        transient = texture_buffers(dev, ctx, None, 0, None)?;
        Some(&transient)
    };
    let raster = params.raster_lighting.iter().any(|x| *x != 0.);
    // Mega kernel owns the whole sample loop of each pixel, so layer accumulation
    // needs no atomics and never races a wavefront shadow queue.
    // group_count is unused by the fused beauty pass outside LightMix.
    if single {
        params.pad_g[1] = 1;
    }
    let groups = if let Some(plan) = plan {
        let entries = npx
            .checked_mul(plan.names.len())
            .filter(|n| *n <= u32::MAX as usize)
            .ok_or("too many AOV pixels")?;
        params.pad_g[1] = plan.names.len() as u32;
        Some(
            dev.newBufferWithLength_options(entries * 16, MTLResourceOptions::StorageModeShared)
                .ok_or("LightMix allocation failed")?,
        )
    } else {
        None
    };
    let reference = core && spp >= 1024 && adaptive.is_none() && plan.is_none();
    let use_wf = plan.is_none()
        && limits.is_none()
        && !unshadowed
        && !preview::still_only()
        && !scattering
        && !textured
        && match neoblender_ir::envvar::var("WAVEFRONT").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => {
                has_transmission
                    || has_transparent
                    || attempt.split_reference(
                        reference && !has_volume && !raster && !nn,
                        film_npx,
                        dev.recommendedMaxWorkingSetSize() as usize,
                    )
            }
        };

    let mut _wf_guard_hold = None;
    // Optional one-check adaptive schedule, only for single, complete stills.
    // Do not override convergence minimums or combine the two experiments.
    let prefix = if core
        && !textured
        && plan.is_none()
        && !has_volume
        && !raster
        && (!has_transmission || use_wf)
        && !has_transparent
        && npx == film_npx
        && spp >= 64
        && neoblender_ir::envvar::var_os("ADAPTIVE_MIN").is_none()
        && neoblender_ir::envvar::var("CORE_DIFFUSE").as_deref() != Ok("1")
    {
        neoblender_ir::envvar::var("CORE_FOCUS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|x| (4..=96).contains(x) && x % 4 == 0 && *x < spp)
    } else {
        None
    };
    let adaptive = adaptive.or_else(|| {
        prefix?;
        crate::metal_still::short_pilot(spp, neoblender_ir::envvar::var("ADAPTIVE").as_deref().ok())
    });
    let prefix = prefix.filter(|_| adaptive.is_some());
    let adaptive_threshold = adaptive.map_or(0., |a| a.threshold);
    params.adaptive_threshold = adaptive_threshold;
    params.adaptive_min_spp = adaptive.map_or(0, |a| a.first_check());
    #[cfg(test)]
    let prefix = crate::metal_still::TEST_PREFIX.get().or(prefix);
    let next_stop = |start: u32| match prefix {
        Some(n) if start < n => n,
        Some(_) => spp,
        None => adaptive.map_or(spp, |a| a.next_stop(start, spp)),
    };
    let check_now =
        |done: u32| done < spp && prefix.map_or_else(|| adaptive.is_some_and(|a| a.is_check(done)), |n| n == done);
    if let Some(n) = prefix {
        params.guide_mode |= 0x4000;
        if has_transmission {
            params.guide_mode |= 0x8000;
        }
        params.adaptive_min_spp = n;
    }
    let profile_passes = use_wf && neoblender_ir::envvar::var_os("PROFILE_PASSES").is_some();
    // The wavefront queue stores pixel indices. The fused kernel can
    // also consume those indices after the single pilot check. Both use
    // the original film coordinate for random numbers and accumulation.
    let compact = core
        && (use_wf || prefix.is_some())
        && !has_volume
        && adaptive.is_some()
        && neoblender_ir::envvar::var("CORE_PACK").as_deref() != Ok("0");
    #[cfg(test)]
    let compact = compact && !crate::metal_still::TEST_DENSE.get();
    let adaptive_gpu = adaptive.map(|_| AdaptiveGpu::new(g, npx, compact)).transpose()?;
    if adaptive_gpu.is_some() {
        params.guide_mode |= 0x800;
        if compact {
            params.guide_mode |= 0x1000;
        }
        // Opt-in experiment. Transparent primary layers, volumes, grouped
        // renders and non-wavefront kernels retain the ordinary criterion.
        if core
            && use_wf
            && has_transmission
            && !has_volume
            && !has_transparent
            && spp >= 192
            && adaptive_threshold <= 0.05 + f32::EPSILON
            && neoblender_ir::envvar::var("CORE_DIFFUSE").as_deref() == Ok("1")
        {
            params.guide_mode |= 0x2000;
        }
    }
    // Encoder status is opt-in. Metal can add instrumentation overhead,
    // so ordinary runs and GPU timers use ordinary command buffers.
    let details = (core && neoblender_ir::envvar::var("CORE_DIAGNOSTICS").as_deref() == Ok("1")).then(|| {
        let d = MTLCommandBufferDescriptor::new();
        d.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
        d
    });
    let trace_command = || {
        details
            .as_ref()
            .map_or_else(|| g.queue.commandBuffer(), |d| g.queue.commandBufferWithDescriptor(d))
            .ok_or("command buffer")
    };
    progress.backed_off |= attempt.recovering();
    drop(bindings);
    let dispatch_wall = Stage::start("dispatch_wall");
    let mut passes = Passes::new(
        attempt,
        dbg || profile_passes || timing(),
        reference,
        progress.backed_off,
    );
    if details.is_some() {
        passes.isolate();
    }
    let mut pass_labels = Vec::new();
    let batch;
    let mut s0 = progress.start;
    // Do not split a pass: reduction order must be independent of the
    // checkpoint period and consistent between a crop and its full film.
    let stop = if progress.stride == 0 {
        spp
    } else {
        spp.min(s0.saturating_add(progress.stride))
    };
    if use_wf {
        let wfc = g.wf_common()?;
        let wfs = g.wf_spec(
            has_transparent,
            has_volume,
            has_transmission,
            raster,
            di != 0,
            source_query,
        )?;
        let wf_cap = attempt.wavefront_capacity(dev.recommendedMaxWorkingSetSize() as usize);
        // A window fits several of the full frame's passes into one; wf_resolve still adds them pass by pass.
        let film_batch = attempt.batch(wf_cap, film_npx, spp);
        let max_b = attempt.batch(wf_cap, npx, spp);
        batch = film_batch.max(max_b / film_batch * film_batch);
        if compact || batch > film_batch {
            params.sample_group = film_batch;
        }
        let need_paths = npx * (batch as usize);
        let need_shadows = if has_volume { need_paths * 2 } else { need_paths };
        let mut wf_guard = g.wf_pool.lock().map_err(|_| "wf pool lock")?;
        let need_alloc = wf_guard.as_ref().map_or(true, |p| {
            p.cap_paths < need_paths || p.shadows.length() < need_shadows * 48
        });
        if need_alloc {
            let mk = |bytes: usize| {
                dev.newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
                    .ok_or("wf buffer")
            };
            *wf_guard = Some(WfPool {
                cap_paths: need_paths,
                rays: mk(need_paths * 32)?,
                hits: mk(need_paths * 16)?,
                states: mk(need_paths * 48)?,
                outs: mk(need_paths * 32)?,
                shadows: mk(need_shadows * 48)?,
                shadows_p: mk(need_shadows * 16)?,
                q_a: mk(need_paths * 4)?,
                q_b: mk(need_paths * 4)?,
                q_exact: mk(need_paths * 4)?,
                ctrl: mk(96)?,
            });
        }
        let wf = wf_guard.as_ref().unwrap();
        let max_steps = params.transport.steps(
            ctx.max_bounce,
            has_transparent,
            has_transmission,
            crate::pathtracer::physics_reference(),
        );
        if dbg {
            eprintln!(
                "hb: metal wf    shade_tg {} tris {} (transparent {}, trans {}, vol {}, steps {}, batch {}, adapt {:.3}, cache_hit {})",
                wfs.shade.maxTotalThreadsPerThreadgroup(),
                tris.len(),
                n_transp,
                has_transmission,
                has_volume,
                max_steps,
                batch,
                adaptive_threshold,
                cache_hit
            );
        }
        let mut live = npx;
        while s0 < stop {
            params.sample_start = s0;
            // Keep the original film's reduction order and never cross a
            // convergence check, even if two passes now fit in one dispatch.
            // Spatial coherence matters more than compaction for a nearly full frame.
            let packed = compact && live <= npx * 3 / 4;
            let lanes = if packed { live } else { npx };
            let rows = lanes.div_ceil(w as usize);
            params.pad_g[0] = if packed { live as u32 } else { 0 };
            let samples = if packed {
                attempt.packed_batch(need_paths, live, spp, film_batch)
            } else {
                batch
            };
            params.sample_count = samples.min(next_stop(s0) - s0);
            debug_assert!(params.sample_count > 0 && lanes * params.sample_count as usize <= need_paths);
            let mask =
                adaptive_gpu
                    .as_ref()
                    .map_or(&acc_a, |a| if packed { a.indices.as_ref().unwrap() } else { &a.active });
            s0 += params.sample_count;
            let new_pass = || -> Result<_, String> {
                let cb = trace_command()?;
                if core {
                    cb.setLabel(Some(&NSString::from_str(&format!(
                        "wf spp {}..{s0} lanes {lanes}",
                        params.sample_start
                    ))));
                }
                let enc = cb.computeCommandEncoder().ok_or("compute encoder")?;
                if details.is_some() {
                    enc.setLabel(cb.label().as_deref());
                }
                for a in accels {
                    enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                }
                for vb in vbufs {
                    enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                }
                Ok((cb, enc))
            };
            let (mut cb, mut enc) = new_pass()?;
            // Optional diagnostic: isolate dispatches into their own timestamped command buffers.
            // This adds scheduling overhead, so never enable it for end-to-end benchmarks.
            macro_rules! split_pass {
                ($label:expr) => {
                    if profile_passes {
                        enc.endEncoding();
                        cb.commit();
                        passes.submitted(cb)?;
                        pass_labels.push($label);
                        (cb, enc) = new_pass()?;
                    }
                };
            }
            let params_ptr = NonNull::new(&params as *const Params as *mut c_void).unwrap();
            let params_len = std::mem::size_of::<Params>();

            // 1. wf_init
            enc.setComputePipelineState(&wfc.init);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 0);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            );

            // 2. wf_raygen (8x8x1 coherent tiles, SIMD-compacted into q_a)
            enc.setComputePipelineState(&wfc.raygen);
            unsafe {
                enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                enc.setBuffer_offset_atIndex(Some(&g.sobol), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&g.ftab), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&wf.states), 0, 4);
                enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 5);
                enc.setBuffer_offset_atIndex(Some(&wf.q_a), 0, 6);
                enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 8);
                enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 9);
                enc.setBuffer_offset_atIndex(Some(mask), 0, 10);
            }
            let gx = (w as usize).div_ceil(8);
            let gy = rows.div_ceil(8);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: gx,
                    height: gy,
                    depth: params.sample_count as usize,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );

            // 3. Wavefront bounce loop (indirect dispatch, zero CPU sync)
            let wf_tg = MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            };
            for step in 0..max_steps {
                let (q_in, q_out) = if step % 2 == 0 {
                    (&wf.q_a, &wf.q_b)
                } else {
                    (&wf.q_b, &wf.q_a)
                };

                enc.setComputePipelineState(&wfc.prep_step);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 0);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                );

                split_pass!(0usize);

                // wf_intersect (fast hardware pass) + optional wf_intersect_exact (contact/exact continuation)
                enc.setComputePipelineState(&wfs.intersect);
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                    enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                    enc.setBuffer_offset_atIndex(Some(&b_p2t), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(q_in), 0, 6);
                    enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                    enc.setBuffer_offset_atIndex(Some(&b_tris), 0, 8);
                    enc.setBuffer_offset_atIndex(Some(&b_mats), 0, 9);
                    enc.setBuffer_offset_atIndex(Some(&b_triv), 0, 10);
                    enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 11);
                    enc.setBuffer_offset_atIndex(Some(&b_partners), 0, 12);
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &wf.ctrl, 16, wf_tg,
                    );
                }
                if (has_transmission || has_transparent) && step > 0 {
                    split_pass!(1usize);
                    enc.setComputePipelineState(&wfs.intersect_exact);
                    unsafe {
                        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                        enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                        enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                        enc.setBuffer_offset_atIndex(Some(&b_p2t), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(&b_tris), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&b_mats), 0, 9);
                        enc.setBuffer_offset_atIndex(Some(&b_triv), 0, 10);
                        enc.setBuffer_offset_atIndex(Some(&b_partners), 0, 11);
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &wf.ctrl, 64, wf_tg,
                        );
                    }
                }

                split_pass!(4usize);

                // wf_shade
                enc.setComputePipelineState(&wfs.shade);
                unsafe {
                    enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                    let bufs: [(&Buffer, usize); 23] = [
                        (&b_tris, 1),
                        (&b_triv, 2),
                        (&b_mats, 3),
                        (&b_objinv, 4),
                        (&b_lights, 5),
                        (&b_sel_cdf, 6),
                        (&b_sel_pdf, 7),
                        (&b_meshl, 8),
                        (&b_mesh_alias, 9),
                        (&b_t2m, 10),
                        (&b_env, 11),
                        (&b_env_alias, 12),
                        (&g.tab, 14),
                        (&g.sobol, 15),
                        (&wf.rays, 16),
                        (&wf.hits, 17),
                        (&wf.states, 18),
                        (&wf.outs, 19),
                        (&wf.shadows, 20),
                        (q_in, 21),
                        (q_out, 22),
                        (&wf.ctrl, 23),
                        (&wf.shadows_p, 24),
                    ];
                    for (b, i) in bufs {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &wf.ctrl, 16, wf_tg,
                    );
                }

                split_pass!(2usize);

                // wf_shadow (indirect threadgroup count updated atomically by wf_shade)
                enc.setComputePipelineState(&wfs.shadow);
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                    enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                    enc.setBuffer_offset_atIndex(Some(&b_tris), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&b_mats), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&b_p2t), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(&wf.shadows), 0, 6);
                    enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 7);
                    enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 8);
                    enc.setBuffer_offset_atIndex(Some(&wf.shadows_p), 0, 9);
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &wf.ctrl, 32, wf_tg,
                    );
                }
                split_pass!(3usize);
            }

            // 4. wf_resolve
            enc.setComputePipelineState(&wfc.resolve);
            unsafe {
                enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&acc_n), 0, 4);
                enc.setBuffer_offset_atIndex(Some(adaptive_gpu.as_ref().map_or(&acc_c, |a| &a.half_sum)), 0, 5);
                enc.setBuffer_offset_atIndex(Some(mask), 0, 6);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: w as usize,
                    height: rows,
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cb.commit();
            passes.submitted(cb)?;
            if profile_passes {
                pass_labels.push(0usize);
            }
            if let Some(a) = adaptive.filter(|_| check_now(s0)) {
                debug_assert!(a.threshold > 0.);
                let (cb, active_count) = adaptive_gpu
                    .as_ref()
                    .unwrap()
                    .check(g, &params, &acc_c, &acc_a, &acc_n, attempt)?;
                passes.submitted(cb)?;
                if profile_passes {
                    pass_labels.push(0usize);
                }
                if dbg {
                    eprintln!("nb: active {active_count}/{npx} after {s0}");
                }
                live = active_count;
                if live == 0 {
                    break;
                }
            }
        }
        _wf_guard_hold = Some(wf_guard);
    } else {
        let pso = g.pso(
            has_transparent,
            has_volume,
            has_transmission,
            textured,
            raster,
            adaptive.is_some(),
            plan.is_some(),
            di != 0,
            source_query,
        )?;
        // --- dispatch: a few samples per command buffer keeps each one far below the GPU watchdog ----
        let short = attempt.recovering() && std::env::var_os("NB_FIRST_FRAME_SHORT").is_some();
        if short
            && prepared_still
            && neoblender_ir::envvar::var("CORE_PACED").as_deref() == Ok("1")
            && std::env::var_os("NB_FIRST_FRAME_INTERACTIVE").is_some()
        {
            passes.short_preview(film_npx, spp);
        }
        let max_b = if scattering || short {
            1
        } else {
            attempt.batch(attempt.paths(PATHS_PER_DISPATCH), film_npx, spp)
        };
        batch = max_b;
        let tew = pso.threadExecutionWidth().max(1);
        if dbg {
            eprintln!(
                "hb: metal pso   maxThreads/tg {} simd {} tris {} (transparent {}, vol {}, adapt {:.3}, cache_hit {})",
                pso.maxTotalThreadsPerThreadgroup(),
                tew,
                tris.len(),
                n_transp,
                has_volume,
                adaptive_threshold,
                cache_hit
            );
        }
        // 8x8 pixel tiles: each 32-wide SIMD group covers a compact 8x4 block, so camera rays and first hits
        // stay coherent (6% faster than 32x8 rows on the showcase scenes).
        let (tg_w, tg_h) = (8usize, 8usize);
        let mut live = npx;
        let budget = match neoblender_ir::envvar::var("CORE_BANDS").as_deref() {
            Ok("0") => 0,
            // Bound the work in one preview command on the shared GPU.
            Ok("first-frame-bounded") => 12_288,
            Ok("first-frame-fine") => 16_384,
            Ok("first-frame") => 32_768,
            Ok("small") => 131_072,
            _ if progress.backed_off || scattering => 131_072,
            _ => 393_216,
        };
        let preencode = short
            && core
            && prepared_still
            && budget == 16_384
            && adaptive.is_none()
            && prefix.is_none()
            && details.is_none()
            && std::env::var_os("NB_FIRST_FRAME_PREENCODE").is_some();
        // Adjacent disjoint grids share bindings and one completion fence.
        // Never merge samples or enlarge an individual thread grid. The
        // serial check and display pacing apply after each command.
        let grids = if short && core && prepared_still
            && matches!(budget, 12_288 | 16_384)
            && crate::metal_still::short_still(film_npx, spp)
            // Only prepared, bounded bundle launches get the 13-sample
            // extension. Never group the forced-compile diagnostic.
            && (spp <= 12 || (budget == 12_288 && batch == 1
                && std::env::var_os("NB_FIRST_FRAME_BUNDLE").is_some()))
            && adaptive.is_none() && prefix.is_none() && details.is_none()
            && std::env::var_os("NB_FIRST_FRAME_GROUP_BANDS").is_some()
        {
            // Fifteen 24-row grids at 640 x 360. Keep every dispatch
            // bounded. The two serial commands carry eight and seven
            // independent grids of one sample, with a check between them.
            if preencode && w == 640 && h == 360 && batch == 1 { 8 } else { 4 }
        } else {
            1
        };
        // Only disjoint full-width row intervals of a single sample.
        // The fixed film index is derived from the snapshotted row offset.
        // Never share an encoder across sample accumulation dependencies.
        let parallel = if grids > 1 && batch == 1 && w == 640 && h == 360 && budget == 16_384
            && plan.is_none() && !compact
        {
            match std::env::var("NB_FIRST_FRAME_PARALLEL_BANDS").as_deref() {
                Ok("8x4") => Some((8, 4)),
                Ok("8x8") => Some((8, 8)),
                Ok("16x4") => Some((16, 4)),
                Ok("16x8") => Some((16, 8)),
                Ok("32x4") => Some((32, 4)),
                _ => None,
            }
        } else {
            None
        };
        let (tg_w, tg_h) = parallel.unwrap_or((tg_w, tg_h));
        if parallel.is_some() && tg_w * tg_h > pso.maxTotalThreadsPerThreadgroup() {
            return Err("preview workgroup exceeds pipeline limit".into());
        }
        if timing() {
            if parallel.is_some() {
                eprintln!("NB_STAGE concurrent_grids 1");
                eprintln!("NB_STAGE group_width {tg_w}");
                eprintln!("NB_STAGE group_height {tg_h}");
            }
            eprintln!("NB_STAGE grids_per_command {grids}");
        }
        while s0 < stop {
            params.sample_start = s0;
            params.sample_count = batch.min(next_stop(s0) - s0);
            s0 += params.sample_count;
            // The final row can be partial. The shader checks lane against
            // live before reading the indirection list.
            let packed = compact && live <= npx * 3 / 4;
            #[cfg(test)]
            if packed {
                crate::metal_still::TEST_PACKED.set(true);
            }
            params.pad_g[0] = if packed { live as u32 } else { 0 };
            let dispatch_rows = if packed { (live as u32).div_ceil(w) } else { h };
            let band = attempt.band_rows(w, dispatch_rows, params.sample_count, budget);
            for first in (0..dispatch_rows).step_by(band as usize * grids) {
                let end = first.saturating_add(band.saturating_mul(grids as u32)).min(dispatch_rows);
                let cb = trace_command()?;
                if core {
                    cb.setLabel(Some(&NSString::from_str(&format!(
                        "fused spp {}..{s0} rows {first}..{}",
                        params.sample_start,
                        end
                    ))));
                }
                let enc = if parallel.is_some() {
                    cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                } else {
                    cb.computeCommandEncoder()
                }.ok_or("compute encoder")?;
                if details.is_some() {
                    enc.setLabel(cb.label().as_deref());
                }
                enc.setComputePipelineState(pso);
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 19);
                    let bufs: [(&Buffer, usize); 19] = [
                        (&b_tris, 2),
                        (&b_triv, 3),
                        (&b_mats, 4),
                        (&b_objinv, 5),
                        (&b_lights, 6),
                        (&b_sel_cdf, 7),
                        (&b_sel_pdf, 8),
                        (&b_meshl, 9),
                        (&b_mesh_alias, 10),
                        (&b_t2m, 11),
                        (&b_env, 12),
                        (&b_env_alias, 13),
                        (&g.tab, 15),
                        (&g.sobol, 16),
                        (&g.ftab, 17),
                        (&b_p2t, 18),
                        (&acc_c, 20),
                        (&acc_a, 21),
                        (&acc_n, 22),
                    ];
                    for (b, i) in bufs {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    if let Some(b) = &groups {
                        enc.setBuffer_offset_atIndex(Some(b), 0, 14);
                    }
                    if let Some(a) = &adaptive_gpu {
                        enc.setBuffer_offset_atIndex(Some(&a.half_sum), 0, 28);
                        let mask = if packed { a.indices.as_ref().unwrap() } else { &a.active };
                        enc.setBuffer_offset_atIndex(Some(mask), 0, 29);
                    }
                    if let Some(t) = &texture_data {
                        for (i, b) in [&t.pixels, &t.desc, &t.mats, &t.uv, &t.scene].iter().enumerate() {
                            enc.setBuffer_offset_atIndex(Some(b), 0, 23 + i);
                        }
                    }
                    enc.setBuffer_offset_atIndex(Some(&b_partners), 0, 30);
                }
                for a in accels {
                    enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                }
                for vb in vbufs {
                    enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                }
                for row in (first..end).step_by(band as usize) {
                    params.sample_group = row;
                    let rows = band.min(end - row);
                    // setBytes snapshots the per-grid offset at encode time.
                    unsafe {
                        enc.setBytes_length_atIndex(
                            NonNull::new(&params as *const Params as *mut c_void).unwrap(),
                            std::mem::size_of::<Params>(),
                            1,
                        );
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: w as usize,
                            height: rows as usize,
                            depth: 1,
                        },
                        MTLSize {
                            width: tg_w,
                            height: tg_h,
                            depth: 1,
                        },
                    );
                }
                enc.endEncoding();
                if preencode {
                    passes.commit_serial(cb)?;
                } else {
                    cb.commit();
                    passes.submitted(cb)?;
                }
            }
            params.sample_group = 0;
            params.pad_g[0] = 0;
            if check_now(s0) {
                let (cb, active_count) = adaptive_gpu
                    .as_ref()
                    .unwrap()
                    .check(g, &params, &acc_c, &acc_a, &acc_n, attempt)?;
                passes.submitted(cb)?;
                if dbg {
                    eprintln!("nb: active {active_count}/{npx} after {s0}");
                }
                live = active_count;
                if live == 0 {
                    break;
                }
            }
        }
        if preencode {
            passes.drain_paced()?;
            if timing() {
                eprintln!("NB_STAGE serial_preencode 1");
            }
        }
    }
    if dbg {
        passes.finish()?;
        if reference || progress.backed_off {
            eprintln!(
                "nb: trace idle gaps={} checkpoint={} backoff={}",
                passes.yields, progress.start, progress.backed_off
            );
        }
        let mut end = 0.0_f64;
        let mut elapsed = Vec::new();
        let mut interval = 0.0_f64;
        for cmd in &passes.commands {
            let start = cmd.GPUStartTime();
            let finish = cmd.GPUEndTime();
            interval = interval.max((finish - start) * 1000.0);
            elapsed.push(((finish - start.max(end)) * 1000.).max(0.));
            end = end.max(finish);
        }
        elapsed.sort_by(f64::total_cmp);
        if let Some(max) = elapsed.last() {
            eprintln!(
                "nb: commands n={} p50={:.4} p99={:.4} max={max:.4} span={interval:.4} ms",
                elapsed.len(),
                elapsed[elapsed.len() / 2],
                elapsed[(elapsed.len() - 1) * 99 / 100]
            );
        }
    }
    if progress.stride != 0 && s0 < spp {
        passes.finish()?;
        progress.save(acc_ref, npx, s0);
        *resident = sc_guard;
        return Ok(None);
    }
    let has_guides = !textured && needs_ideal_guides(&mats) && guide_mode() != 1;
    if has_guides {
        passes.submitted(enqueue_ideal_guides(
            g,
            params,
            spp,
            has_transparent,
            has_transmission,
            false,
            b_tris,
            b_triv,
            b_partners,
            b_lights,
            b_mats,
            b_objinv,
            &b_env,
            b_p2t,
            as_opaque,
            as_transp,
            vbufs,
            &acc_a,
            &acc_n,
        )?)?;
    }
    let inv = if adaptive_threshold > 0.0 {
        0.0
    } else {
        1.0 / spp as f32
    };
    // Reject a failed trace before downstream work acquires the shared NN plan.
    passes.finish()?;
    drop(dispatch_wall);
    let nn_wall = Stage::start("nn_wall");
    #[cfg(test)]
    if progress.stride != 0 {
        progress.check_counts(acc_ref, npx, spp);
    }
    let cbs = &passes.commands;
    let pending = if nn {
        // Same scaling as the CPU readback below (`sum * (1 / spp)` or per-pixel `1 / acc_a.w` when adaptive).
        let inputs = crate::metal_nn::Inputs {
            color: &acc_c,
            albedo: &acc_a,
            normal: &acc_n,
            stride: 4,
            inv,
            scale: nn_scale,
        };
        crate::metal_nn::submit(w as usize, h as usize, &inputs)
            .map_err(|e| crate::metal_nn::warn_once(&e))
            .ok()
    } else {
        None
    };
    if dbg || timing() {
        let as_end = as_build_cb.as_ref().map_or(0.0, |cb| cb.GPUEndTime());
        let as_ms = as_build_cb
            .as_ref()
            .map_or(0.0, |cb| gpu_elapsed(std::slice::from_ref(cb), 0.0));
        let gpu_ms = gpu_elapsed(cbs, as_end);
        if timing() {
            eprintln!("NB_STAGE trace_gpu {gpu_ms:.6}");
            eprintln!("NB_STAGE command_count {}", cbs.len());
            eprintln!("NB_STAGE pace_sleep {:.6}", passes.paused.as_secs_f64() * 1000.);
            eprintln!(
                "NB_STAGE pace_inside {:.6}",
                passes.paused_before_last.as_secs_f64() * 1000.
            );
            if let (Some(first), Some(last)) = (cbs.first(), cbs.last()) {
                let span = (last.GPUEndTime() - first.GPUStartTime()) * 1000.;
                eprintln!("NB_STAGE trace_span {span:.6}");
            }
        }
        if has_guides && cbs.len() >= 2 {
            let (guide, trace) = cbs.split_last().unwrap();
            let prior = trace.last().map_or(as_end, |cb| cb.GPUEndTime());
            let guide_ms = gpu_elapsed(std::slice::from_ref(guide), prior);
            eprintln!("hb: gpu guide    {guide_ms:7.2} ms (auxiliary, included in kernel total)");
        }
        eprintln!("hb: gpu AS build {as_ms:7.2} ms");
        eprintln!(
            "hb: gpu kernel   {gpu_ms:7.2} ms ({} command buffers, {batch} spp each)",
            cbs.len()
        );
    }

    if profile_passes {
        let mut prev_end = as_build_cb.as_ref().map_or(0.0, |cb| cb.GPUEndTime());
        let mut ms = [0.0f64; 5];
        for (cb, label) in cbs.iter().zip(pass_labels) {
            ms[label] += gpu_elapsed(std::slice::from_ref(cb), prev_end);
            prev_end = prev_end.max(cb.GPUEndTime());
        }
        eprintln!("hb: gpu WF isolated passes (diagnostic, {} CBs): queue/raygen/resolve={:.2}ms traversal={:.2}ms (fast={:.2}ms exact={:.2}ms) shading={:.2}ms shadow traversal={:.2}ms", cbs.len(), ms[0], ms[1] + ms[4], ms[1], ms[4], ms[2], ms[3]);
    }
    lap("gpu render", tp);
    let tp = std::time::Instant::now();
    let trace_end = cbs.iter().map(|cb| cb.GPUEndTime()).fold(0.0, f64::max);
    let mut denoise_scale = None;
    let denoised = pending.and_then(|p| match p.wait_profiled(trace_end) {
        Ok((v, gpu_ms, read_ms, scale)) => {
            if timing() {
                eprintln!("NB_STAGE nn_gpu {gpu_ms:.6}");
                eprintln!("NB_STAGE nn_read {read_ms:.6}");
            }
            if dbg {
                eprintln!("hb: metal-nn gpu  {gpu_ms:7.2} ms");
                eprintln!("hb: nn readback   {read_ms:7.2} ms");
            }
            denoise_scale = Some(scale);
            Some(v)
        }
        Err(e) => {
            crate::metal_nn::warn_once(&e);
            None
        }
    });
    drop(nn_wall);
    let denoise_ms = if denoised.is_some() {
        tp.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    if denoised.is_some() {
        lap("metal-nn", tp);
    }
    let tp = std::time::Instant::now();
    let read = |b: &Buffer| -> Vec<[f32; 3]> {
        let s = unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const [f32; 4], npx) };
        if adaptive_threshold > 0.0 {
            let sa = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr() as *const [f32; 4], npx) };
            s.iter()
                .zip(sa.iter())
                .map(|(p, a)| {
                    let k = 1.0 / a[3].max(1.0);
                    [p[0] * k, p[1] * k, p[2] * k]
                })
                .collect()
        } else {
            s.iter().map(|p| [p[0] * inv, p[1] * inv, p[2] * inv]).collect()
        }
    };
    // The raw AOVs are only needed without a denoised image (or to dump them).
    let need = plan.is_some() || denoised.is_none() || neoblender_ir::envvar::var_os("DUMP_AOV").is_some();
    let out = if need {
        GpuImage {
            groups: if let Some(buffer) = &groups {
                // Completed, shared, allocated as group_count tightly packed float4 planes.
                let values = unsafe {
                    std::slice::from_raw_parts(
                        buffer.contents().as_ptr().cast::<[f32; 4]>(),
                        npx * params.pad_g[1] as usize,
                    )
                };
                let counts = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                use rayon::prelude::*;
                values
                    .par_chunks(npx)
                    .map(|plane| {
                        plane
                            .iter()
                            .zip(counts)
                            .map(|(p, a)| {
                                let k = 1. / a[3].max(1.);
                                [p[0] * k, p[1] * k, p[2] * k]
                            })
                            .collect()
                    })
                    .collect()
            } else {
                vec![]
            },
            depth: if plan.is_some() {
                let normals = unsafe { std::slice::from_raw_parts(acc_n.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                let counts = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                normals.iter().zip(counts).map(|(p, a)| p[3] / a[3].max(1.)).collect()
            } else {
                vec![]
            },
            color: read(&acc_c),
            albedo: read(&acc_a),
            normal: read(&acc_n),
            denoised,
            denoise_ms,
            denoise_scale,
        }
    } else {
        GpuImage {
            groups: vec![],
            depth: vec![],
            color: Vec::new(),
            albedo: Vec::new(),
            normal: Vec::new(),
            denoised,
            denoise_ms,
            denoise_scale,
        }
    };
    if need {
        lap("readback", tp);
    }
    *resident = sc_guard;
    Ok(Some(out))
}

/// Output of a single incremental animation frame rendered on Metal GPU.
#[derive(Clone)]
pub(crate) struct AnimFrameGpu {
    pub hdr_color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub depth: Vec<f32>,
}

/// Frame completion may be handed to the ordered video consumer. The trace
/// queue owns geometry until `trace_end` and the separate NN queue owns the
/// accumulation lease until `finish`. Never expose a live shared buffer.
pub(crate) enum PendingGpuFrame {
    Ready(AnimFrameGpu),
    InFlight(Box<DeferredGpuFrame>),
    Rgba(Box<DeferredRgbaFrame>),
}

impl PendingGpuFrame {
    pub(crate) fn finish(self) -> Result<AnimFrameGpu, String> {
        match self {
            Self::Ready(img) => Ok(img),
            Self::InFlight(mut f) => f.finish(),
            Self::Rgba(_) => Err("zero-copy RGBA frame has no float3 AOVs".into()),
        }
    }
}

struct SendBuffer(Buffer);
unsafe impl Send for SendBuffer {}

/// Zero-copy GPU-postprocessed animation frame: trace ran on the trace queue,
/// `metal_nn` + `post_frame_gpu` ran on the animation queue, and only the
/// display RGBA8 buffer (`w * h * 4`) is read on the CPU writer thread.
pub(crate) struct DeferredRgbaFrame {
    cbs: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pending_as: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, bool)>,
    nn: Option<crate::metal_nn::AnimPending>,
    post_cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    _acc: AnimAcc,
    rgba: Option<Buffer>,
    stage_dump: Option<(std::path::PathBuf, usize)>,
    rgba_pool: Arc<Mutex<Vec<SendBuffer>>>,
    profile: Arc<Mutex<GpuAnimProfile>>,
    w: u32,
    h: u32,
}

unsafe impl Send for DeferredRgbaFrame {}

fn wait_anim_command(cb: &ProtocolObject<dyn MTLCommandBuffer>, stage: &str) -> Result<(), String> {
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        let msg = cb
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_default();
        return Err(format!("Metal animation {stage} failed: {msg}"));
    }
    Ok(())
}

fn wait_anim_trace(
    cbs: &[Retained<ProtocolObject<dyn MTLCommandBuffer>>],
    pending_as: &Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, bool)>,
) -> Result<(), String> {
    if let Some((cb, _)) = pending_as {
        wait_anim_command(cb, "build/refit")?;
    }
    for cb in cbs {
        wait_anim_command(cb, "trace")?;
    }
    Ok(())
}

impl DeferredRgbaFrame {
    fn wait_all(&mut self) -> Result<&[u8], String> {
        let start = std::time::Instant::now();
        wait_anim_trace(&self.cbs, &self.pending_as)?;
        let trace_end = self.cbs.last().map_or(0.0, |cb| cb.GPUEndTime());
        let mut local = GpuAnimProfile::default();
        profile_trace_commands(&mut local, &self.cbs, self.pending_as.take());
        if let Some(p) = self.nn.take() {
            let separate = p.separate_queue;
            let (gpu, interval) = p.wait_done(trace_end)?;
            local.denoise_gpu_ms += gpu;
            if separate {
                local.denoise_intervals.push(interval);
            }
        } else if let Some(cb) = self.post_cb.take() {
            wait_anim_command(&cb, "zero-copy postprocess")?;
            local.denoise_gpu_ms += gpu_elapsed(std::slice::from_ref(&cb), trace_end);
        }
        local.deferred_wait_ms = start.elapsed().as_secs_f64() * 1e3;
        if let Ok(mut all) = self.profile.lock() {
            all.add(&local);
        }
        let len = (self.w as usize) * (self.h as usize) * 4;
        let rgba = self.rgba.as_ref().unwrap();
        let ptr = rgba.contents().as_ptr() as *const u8;
        if let Some((dir, index)) = self.stage_dump.take() {
            use std::io::Write;
            std::fs::create_dir_all(&dir).map_err(|e| format!("animation stage directory: {e}"))?;
            assert!(rgba.length() >= 3 * len);
            // The selected post dispatch wrote three contiguous display-space planes.
            let planes = unsafe { std::slice::from_raw_parts(ptr, 3 * len) };
            for (name, plane) in ["temporal", "trace", "denoise"]
                .into_iter()
                .zip(planes.chunks_exact(len))
            {
                let path = dir.join(format!("{index:04}-{name}.png"));
                let mut image = crate::ImageBuffer::new(self.w, self.h, [0; 4]);
                image.rgba.copy_from_slice(plane);
                std::fs::File::create_new(&path)
                    .and_then(|mut f| f.write_all(&image.encode_png()))
                    .map_err(|e| format!("animation stage {path:?}: {e}"))?;
            }
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    pub(crate) fn write_rgba_to(&mut self, writer: &mut dyn std::io::Write) -> Result<f64, String> {
        let bytes = self.wait_all()?;
        let t = std::time::Instant::now();
        writer
            .write_all(bytes)
            .map_err(|e| format!("Failed writing zero-copy RGBA frame to ffmpeg stdin: {e}"))?;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    }

    pub(crate) fn finish_image(&mut self) -> Result<crate::ImageBuffer, String> {
        let (w, h) = (self.w, self.h);
        let bytes = self.wait_all()?;
        let mut img = crate::ImageBuffer::new(w, h, [0, 0, 0, 255]);
        img.rgba.copy_from_slice(bytes);
        Ok(img)
    }
}

impl Drop for DeferredRgbaFrame {
    fn drop(&mut self) {
        drop(self.nn.take());
        if let Some(cb) = self.post_cb.take() {
            cb.waitUntilCompleted();
        }
        for cb in &self.cbs {
            cb.waitUntilCompleted();
        }
        if let Some(buf) = self.rgba.take() {
            if let Ok(mut pool) = self.rgba_pool.lock() {
                if pool.len() < 4 {
                    pool.push(SendBuffer(buf));
                }
            }
        }
    }
}

// If encoding fails after committing part of a frame, do not return its
// shared buffers to the pool until those already-submitted commands finish.
#[derive(Default)]
struct TraceCommands(Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>);
impl std::ops::Deref for TraceCommands {
    type Target = Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for TraceCommands {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl Drop for TraceCommands {
    fn drop(&mut self) {
        for cb in &self.0 {
            cb.waitUntilCompleted();
        }
    }
}

pub(crate) struct DeferredGpuFrame {
    cbs: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pending_as: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, bool)>,
    nn: Option<crate::metal_nn::AnimPending>,
    acc: AnimAcc,
    profile: Arc<Mutex<GpuAnimProfile>>,
    npx: usize,
    inv: f32,
    need_temporal_aovs: bool,
}

// These are Metal thread-safe resource handles and owned CPU buffers. The
// writer is the sole owner of the frame and is the only thread reading its
// accumulators, after command completion.
unsafe impl Send for DeferredGpuFrame {}

impl DeferredGpuFrame {
    fn wait_trace(&self) -> Result<(), String> {
        wait_anim_trace(&self.cbs, &self.pending_as)?;
        Ok(())
    }

    fn finish(&mut self) -> Result<AnimFrameGpu, String> {
        let start = std::time::Instant::now();
        self.wait_trace()?;
        let trace_end = self.cbs.last().map_or(0.0, |cb| cb.GPUEndTime());
        let mut local = GpuAnimProfile::default();
        profile_trace_commands(&mut local, &self.cbs, self.pending_as.take());
        let denoised = if let Some(p) = self.nn.take() {
            let separate = p.separate_queue;
            let (v, gpu, read, interval) = p.wait_profiled(trace_end)?;
            local.denoise_gpu_ms += gpu;
            local.readback_cpu_ms += read;
            if separate {
                local.denoise_intervals.push(interval);
            }
            Some(v)
        } else {
            None
        };
        // wait_profiled also copied the denoised pixels. Account for those
        // once under readback, separately from command completion.
        local.deferred_wait_ms = (start.elapsed().as_secs_f64() * 1e3 - local.readback_cpu_ms).max(0.0);
        let read_start = std::time::Instant::now();
        let frame = read_anim_acc(
            self.acc.acc.as_ref().unwrap(),
            self.npx,
            self.inv,
            self.need_temporal_aovs,
            denoised,
        );
        local.readback_cpu_ms += read_start.elapsed().as_secs_f64() * 1e3;
        if let Ok(mut all) = self.profile.lock() {
            all.add(&local);
        }
        Ok(frame)
    }
}

impl Drop for DeferredGpuFrame {
    fn drop(&mut self) {
        // An early video error may drop an unread frame. Wait before returning
        // buffers to the caches (explicit cross-queue lifetime boundary).
        drop(self.nn.take());
        for cb in &self.cbs {
            cb.waitUntilCompleted();
        }
    }
}

fn read_anim_acc(
    acc: &AccPool,
    npx: usize,
    inv: f32,
    need_temporal_aovs: bool,
    denoised: Option<Vec<[f32; 3]>>,
) -> AnimFrameGpu {
    let counts = unsafe { std::slice::from_raw_parts(acc.acc_a.contents().as_ptr() as *const [f32; 4], npx) };
    let norm = |i: usize| if inv == 0. { 1. / counts[i][3].max(1.) } else { inv };
    let hdr_color = denoised.unwrap_or_else(|| {
        let s = unsafe { std::slice::from_raw_parts(acc.acc_c.contents().as_ptr() as *const [f32; 4], npx) };
        s.iter()
            .enumerate()
            .map(|(i, p)| {
                let k = norm(i);
                [p[0] * k, p[1] * k, p[2] * k]
            })
            .collect()
    });
    let (albedo, normal, depth) = if need_temporal_aovs {
        let sa = unsafe { std::slice::from_raw_parts(acc.acc_a.contents().as_ptr() as *const [f32; 4], npx) };
        let sn = unsafe { std::slice::from_raw_parts(acc.acc_n.contents().as_ptr() as *const [f32; 4], npx) };
        let alb = sa
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let k = norm(i);
                [p[0] * k, p[1] * k, p[2] * k]
            })
            .collect();
        let mut nrm = Vec::with_capacity(npx);
        let mut dep = Vec::with_capacity(npx);
        for (i, p) in sn.iter().enumerate() {
            let k = norm(i);
            let nx = p[0] * k;
            let ny = p[1] * k;
            let nz = p[2] * k;
            let l = (nx * nx + ny * ny + nz * nz).sqrt();
            nrm.push(if l > 1e-6 { [nx / l, ny / l, nz / l] } else { [0.0; 3] });
            dep.push(p[3] * k);
        }
        (alb, nrm, dep)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    AnimFrameGpu {
        hdr_color,
        albedo,
        normal,
        depth,
    }
}

/// Resident previous-frame primary hits + validated radiance for temporal reuse.
struct AnimHistory {
    cap: usize,
    params: Option<Params>,
    frame_seq: u32,
    old_triv: Buffer,
    old_hits: Buffer,
    hits: Buffer,
    old_c: Buffer,
    c: Buffer,
    refine_q: Buffer,
    refine_ctrl: Buffer,
}
impl AnimHistory {
    fn new(dev: &ProtocolObject<dyn MTLDevice>, npx: usize, tri_bytes: usize) -> Result<Self, String> {
        let mk = |n: usize| {
            dev.newBufferWithLength_options(n.max(16), MTLResourceOptions::StorageModePrivate)
                .ok_or("history buffer")
        };
        Ok(Self {
            cap: npx,
            params: None,
            frame_seq: 0,
            old_triv: mk(tri_bytes)?,
            old_hits: mk(npx * 16)?,
            hits: mk(npx * 16)?,
            old_c: mk(npx * 16)?,
            c: mk(npx * 16)?,
            refine_q: mk(npx * 4)?,
            refine_ctrl: dev
                .newBufferWithLength_options(32, MTLResourceOptions::StorageModeShared)
                .ok_or("history refine ctrl")?,
        })
    }
}

/// Persistent Metal animation session: builds hardware acceleration structures (with `Refit` usage)
/// and uploads static buffers ONCE, then incrementally patches only dirty object triangle ranges
/// and refits the AS in-place per frame / motion-blur sub-step.
pub(crate) struct GpuAnimSession {
    g: &'static Gpu,
    accels: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>>,
    descs: Vec<Retained<MTLPrimitiveAccelerationStructureDescriptor>>,
    refit_scratches: Vec<Buffer>,
    vbufs: Vec<Buffer>,
    b_tris: Buffer,
    b_triv: Buffer,
    material_count: usize,
    b_mats: Buffer,
    b_objinv: Buffer,
    b_lights: Buffer,
    b_sel_cdf: Buffer,
    b_sel_pdf: Buffer,
    b_meshl: Buffer,
    b_mesh_alias: Buffer,
    b_t2m: Buffer,
    b_p2t: Buffer,
    b_partners: Buffer,
    b_env: Buffer,
    b_env_alias: Buffer,
    /// Maps each scene triangle index `ti` -> `(accel_slot 0|1, local_prim_idx_in_vbuf)`.
    tri_to_slot: Vec<(u8, u32)>,
    /// Index of opaque (0) and transparent (1) entries in `accels`/`vbufs`, or `None` if absent.
    group_slot: [Option<usize>; 2],
    has_transparent: bool,
    has_transmission: bool,
    has_ideal_guide: bool,
    n_opaque: u32,
    n_lights: u32,
    n_mesh: u32,
    env_entry: i32,
    mesh_entry: i32,
    env_hdri: bool,
    env_w: u32,
    env_h: u32,
    env_strength: f32,
    env_total: f32,
    env_solid: u32,
    env_solid_color: [f32; 4],
    camera_bg: [f32; 4],
    raster_lighting: [f32; 4],
    mesh_sphere: [f32; 4],
    light_irrad: [f32; 4],
    n_sel: u32,
    max_bounce: u32,
    transport: crate::pathtracer::transport::Transport,
    fog_color: [f32; 3],
    fog_density: f32,
    fog_anisotropy: f32,
    refit_count: u32,
    pending_as: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, bool)>,
    profile: GpuAnimProfile,
    deferred_profile: Arc<Mutex<GpuAnimProfile>>,
    deferred_accs: Arc<Mutex<Vec<AccPool>>>,
    rgba_pool: Arc<Mutex<Vec<SendBuffer>>>,
    deferred_event: Option<Retained<ProtocolObject<dyn MTLEvent>>>,
    event_value: u64,
    last_trace: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    history: Option<AnimHistory>,
    moving_glass: MovingGlass,
    contact_cache: Option<ContactCache>,
    no_contact_pairs: bool,
    texture_data: Option<TextureBuffers>,
}

#[derive(Clone, Debug, Default)]
pub struct GpuAnimProfile {
    pub build_gpu_ms: f64,
    pub refit_gpu_ms: f64,
    pub trace_gpu_ms: f64,
    pub denoise_gpu_ms: f64,
    pub readback_cpu_ms: f64,
    pub slot_wait_ms: f64,
    pub deferred_wait_ms: f64,
    pub moving_glass_adaptive_frames: usize,
    pub moving_glass_full_frames: usize,
    pub builds: usize,
    pub refits: usize,
    pub(crate) trace_intervals: Vec<(f64, f64)>,
    pub(crate) denoise_intervals: Vec<(f64, f64)>,
}

impl GpuAnimProfile {
    pub(crate) fn add(&mut self, other: &Self) {
        self.build_gpu_ms += other.build_gpu_ms;
        self.refit_gpu_ms += other.refit_gpu_ms;
        self.trace_gpu_ms += other.trace_gpu_ms;
        self.denoise_gpu_ms += other.denoise_gpu_ms;
        self.readback_cpu_ms += other.readback_cpu_ms;
        self.slot_wait_ms += other.slot_wait_ms;
        self.deferred_wait_ms += other.deferred_wait_ms;
        self.moving_glass_adaptive_frames += other.moving_glass_adaptive_frames;
        self.moving_glass_full_frames += other.moving_glass_full_frames;
        self.builds += other.builds;
        self.refits += other.refits;
        self.trace_intervals.extend_from_slice(&other.trace_intervals);
        self.denoise_intervals.extend_from_slice(&other.denoise_intervals);
    }
}

fn profile_trace_commands(
    profile: &mut GpuAnimProfile,
    cbs: &[Retained<ProtocolObject<dyn MTLCommandBuffer>>],
    pending_as: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, bool)>,
) {
    let mut prior_end = 0.0;
    if let Some((cb, rebuild)) = pending_as {
        let ms = gpu_elapsed(std::slice::from_ref(&cb), 0.0);
        prior_end = cb.GPUEndTime();
        if rebuild {
            profile.build_gpu_ms += ms;
            profile.builds += 1;
        } else {
            profile.refit_gpu_ms += ms;
            profile.refits += 1;
        }
    }
    profile.trace_gpu_ms += gpu_elapsed(cbs, prior_end);
    for cb in cbs {
        let start = cb.GPUStartTime().max(prior_end);
        let end = cb.GPUEndTime();
        if end > start {
            profile.trace_intervals.push((start, end));
        }
        prior_end = prior_end.max(end);
    }
}

unsafe impl Send for GpuAnimSession {}

#[inline]
fn pack_triangle(t: &crate::bvh::PackedTri, flag: f32, meta: [f32; 3]) -> (TriG, TriV, [[f32; 3]; 3]) {
    let g = TriG {
        gn: v4(t.geo_n, flag),
        n0: h4(t.n0),
        n1: h4(t.n1),
        n2: h4(t.n2),
        mat: t.mat_idx,
        obj: t.obj_idx,
    };
    let v = TriV {
        v0: v4(t.v0, meta[0]),
        e1: v4(t.e1, meta[1]),
        e2: v4(t.e2, meta[2]),
    };
    (g, v, triangle_points(t))
}

#[inline]
fn triangle_points(t: &crate::bvh::PackedTri) -> [[f32; 3]; 3] {
    let v1 = std::array::from_fn(|i| t.v0[i] + t.e1[i]);
    let v2 = std::array::from_fn(|i| t.v0[i] + t.e2[i]);
    [t.v0, v1, v2]
}

// With only opaque geometry, all three destination buffers use the original
// triangle indices. Partition them together. No worker sees raw Metal pointers
// or the shared session, and static gaps never need repacking.
fn pack_opaque_ranges(
    tris: &[crate::bvh::PackedTri],
    dirty: &[std::ops::Range<usize>],
    geom: &mut [TriG],
    edges: &mut [TriV],
    vertices: &mut [[[f32; 3]; 3]],
    jobs: usize,
) {
    use rayon::prelude::*;
    let stride = tris.len().div_ceil(jobs);
    geom.par_chunks_mut(stride)
        .zip_eq(edges.par_chunks_mut(stride))
        .zip_eq(vertices.par_chunks_mut(stride))
        .enumerate()
        .for_each(|(job, ((g, v), xyz))| {
            let base = job * stride;
            let end = base + g.len();
            for range in &dirty[dirty.partition_point(|r| r.end <= base)..] {
                if range.start >= end {
                    break;
                }
                for i in range.start.max(base)..range.end.min(end) {
                    let j = i - base;
                    (g[j], v[j], xyz[j]) = pack_triangle(&tris[i], 0., [0.; 3]);
                }
            }
        });
}

impl GpuAnimSession {
    pub(crate) fn new(ctx: &Ctx) -> Result<Self, String> {
        if ctx.mats.iter().any(|m| m.m.anisotropic > 0.0 || m.m.graph.is_some()) {
            return Err("anisotropic / node-graph materials render on the CPU path tracer".into());
        }
        let g = gpu()?;
        let dev = &*g.dev;
        let tris = &ctx.tris;
        if tris.is_empty() {
            return Err("empty scene".into());
        }
        let mats: Vec<MatG> = ctx.mats.iter().map(mat_g).collect();
        let objinv: Vec<[f32; 4]> = ctx.obj_inv.iter().flat_map(|m| m.iter().copied()).collect();
        let ls = &ctx.lights;
        let lights: Vec<LightG> = ls.analytic.iter().map(light_g).collect();
        let meshl: Vec<MeshL> = ls
            .mesh
            .iter()
            .map(|m| MeshL {
                tri: m.tri,
                area: m.area,
                pm: m.pm,
                _pad1: 0,
                le: v4(m.le, 0.0),
            })
            .collect();
        let env = &ctx.env;
        let env_px: Vec<[f32; 4]> = env.pixels.iter().map(|p| v4(*p, 0.0)).collect();
        let b_env = buf_with(dev, &env_px).ok_or("buffer")?;
        let b_env_alias = buf_with(dev, &env.alias).ok_or("buffer")?;

        let (flags, partners) = paired_flags(tris, &mats);
        let tri_g: Vec<TriG> = tris
            .iter()
            .zip(&flags)
            .map(|(t, flag)| TriG {
                gn: v4(t.geo_n, flag.0),
                n0: h4(t.n0),
                n1: h4(t.n1),
                n2: h4(t.n2),
                mat: t.mat_idx,
                obj: t.obj_idx,
            })
            .collect();
        let tri_v: Vec<TriV> = tris
            .iter()
            .zip(&flags)
            .map(|(t, flag)| TriV {
                v0: v4(t.v0, flag.1[0]),
                e1: v4(t.e1, flag.1[1]),
                e2: v4(t.e2, flag.1[2]),
            })
            .collect();

        let mut verts: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut tri_to_slot = Vec::with_capacity(tris.len());
        for (i, t) in tris.iter().enumerate() {
            let mi = &ctx.mats[t.mat_idx as usize];
            let k = (mi.transparency > 0.0 || mi.maps.as_ref().is_some_and(|m| m.has_alpha())) as usize;
            let local_idx = ids[k].len() as u32;
            tri_to_slot.push((k as u8, local_idx));
            let v1 = [t.v0[0] + t.e1[0], t.v0[1] + t.e1[1], t.v0[2] + t.e1[2]];
            let v2 = [t.v0[0] + t.e2[0], t.v0[1] + t.e2[1], t.v0[2] + t.e2[2]];
            verts[k].extend_from_slice(&t.v0);
            verts[k].extend_from_slice(&v1);
            verts[k].extend_from_slice(&v2);
            ids[k].push(i as u32);
        }
        let prim_to_tri: Vec<u32> = ids[0].iter().chain(ids[1].iter()).copied().collect();

        let mut accels = Vec::new();
        let mut descs = Vec::new();
        let mut refit_scratches = Vec::new();
        let mut vbufs = Vec::new();
        let mut group_slot = [None, None];
        let initial_build_ms;
        {
            let cb = g.queue.commandBuffer().ok_or("command buffer")?;
            let ae = cb.accelerationStructureCommandEncoder().ok_or("AS encoder")?;
            let mut build_scratches = Vec::new();
            for k in 0..2 {
                if ids[k].is_empty() {
                    continue;
                }
                let vb = buf_with(dev, &verts[k]).ok_or("vertex buffer")?;
                let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                geo.setVertexBuffer(Some(&vb));
                geo.setVertexStride(12);
                geo.setTriangleCount(ids[k].len());
                geo.setOpaque(k == 0);
                geo.setAllowDuplicateIntersectionFunctionInvocation(false);
                let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
                desc.setUsage(MTLAccelerationStructureUsage::Refit);
                let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
                desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
                let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
                let accel = dev
                    .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                    .ok_or("AS alloc")?;
                let b_scratch = dev
                    .newBufferWithLength_options(
                        sizes.buildScratchBufferSize.max(16),
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or("build scratch")?;
                let r_scratch = dev
                    .newBufferWithLength_options(
                        sizes.refitScratchBufferSize.max(sizes.buildScratchBufferSize).max(16),
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or("refit scratch")?;
                ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                    &accel, &desc, &b_scratch, 0,
                );
                group_slot[k] = Some(accels.len());
                build_scratches.push(b_scratch);
                refit_scratches.push(r_scratch);
                accels.push(accel);
                descs.push(desc);
                vbufs.push(vb);
            }
            ae.endEncoding();
            cb.commit();
            wait_anim_command(&cb, "initial build")?;
            initial_build_ms = gpu_elapsed(std::slice::from_ref(&cb), 0.0);
        }

        Ok(Self {
            g,
            accels,
            descs,
            refit_scratches,
            vbufs,
            b_tris: buf_with(dev, &tri_g).ok_or("buffer")?,
            b_triv: buf_with(dev, &tri_v).ok_or("buffer")?,
            material_count: mats.len(),
            b_mats: buf_with(dev, &mats).ok_or("buffer")?,
            b_objinv: buf_with(dev, &objinv).ok_or("buffer")?,
            b_lights: buf_with(dev, &lights).ok_or("buffer")?,
            b_sel_cdf: buf_with(dev, &ls.sel_cdf).ok_or("buffer")?,
            b_sel_pdf: buf_with(dev, &ls.sel_pdf).ok_or("buffer")?,
            b_meshl: buf_with(dev, &meshl).ok_or("buffer")?,
            b_mesh_alias: buf_with(dev, &ls.mesh_alias).ok_or("buffer")?,
            b_t2m: buf_with(dev, &ls.tri_to_mesh).ok_or("buffer")?,
            b_p2t: buf_with(dev, &prim_to_tri).ok_or("buffer")?,
            b_partners: buf_with(dev, &partners).ok_or("buffer")?,
            b_env,
            b_env_alias,
            tri_to_slot,
            group_slot,
            has_transparent: !ids[1].is_empty(),
            has_transmission: mats.iter().any(|m| m.p1[2] > 1e-5),
            has_ideal_guide: needs_ideal_guides(&mats),
            n_opaque: ids[0].len() as u32,
            n_lights: lights.len() as u32,
            n_mesh: meshl.len() as u32,
            env_entry: ls.env_entry.map_or(-1, |e| e as i32),
            mesh_entry: ls.mesh_entry.map_or(-1, |e| e as i32),
            env_hdri: env.device_kind() == 2,
            env_w: env.width as u32,
            env_h: env.height as u32,
            env_strength: env.strength,
            env_total: env.sampling_integral(),
            env_solid: env.solid.is_some() as u32,
            env_solid_color: v4(env.solid.unwrap_or([0.0; 3]), env.rotation_turns),
            camera_bg: v4(
                ctx.camera_background.unwrap_or([0.; 3]),
                ctx.camera_background.is_some() as u32 as f32,
            ),
            raster_lighting: v4(
                ctx.raster_ambient,
                ((ctx.raster_emission_visible as u32) | ((ctx.raster_direct_rough as u32) << 1)) as f32,
            ),
            mesh_sphere: v4(ls.mesh_center, ls.mesh_radius),
            light_irrad: [ls.env_irrad, ls.mesh_power, 0.0, 0.0],
            n_sel: ls.sel_pdf.len() as u32,
            max_bounce: ctx.max_bounce,
            transport: ctx.transport,
            fog_color: ctx.fog_color,
            fog_density: ctx.fog_density,
            fog_anisotropy: ctx.fog_anisotropy,
            refit_count: 0,
            pending_as: None,
            deferred_profile: Arc::new(Mutex::new(GpuAnimProfile::default())),
            deferred_accs: Arc::new(Mutex::new(Vec::new())),
            rgba_pool: Arc::new(Mutex::new(Vec::new())),
            deferred_event: None,
            event_value: 0,
            last_trace: None,
            history: None,
            moving_glass: MovingGlass::default(),
            contact_cache: None,
            no_contact_pairs: flags.iter().all(|f| f.0 < 2.),
            texture_data: if ctx.mats.iter().any(|m| m.maps.is_some())
                || ctx.camera_background_map.is_some()
                || ctx.raster_fog.is_some()
            {
                Some(texture_buffers(dev, ctx, None, 0, None)?)
            } else {
                None
            },
            profile: GpuAnimProfile {
                build_gpu_ms: initial_build_ms,
                builds: 1,
                ..Default::default()
            },
        })
    }

    /// Move the single presentation-order sampling history between slots.
    /// All producers/consumers of these private buffers (including the
    /// old_triv blit and refine queue reset) submit on the same trace queue.
    /// The NN/display queue reads a distinct leased frame accumulator.
    pub(crate) fn advance_history_from(&mut self, old: &mut Self) {
        debug_assert!(std::ptr::eq(self.g, old.g));
        debug_assert!(self.history.is_none());
        self.history = old.history.take();
    }

    /// Geometry dirtiness belongs to a slot. Optical motion belongs to the
    /// film. After changing slots, use the prior CPU snapshot for that test
    /// without touching buffers that another command may still be reading.
    pub(crate) fn adjacent_glass(
        &mut self,
        now: &crate::bvh::IncrementalSceneTris,
        prior: &crate::bvh::IncrementalSceneTris,
    ) {
        if !self.has_transmission {
            return;
        }
        self.moving_glass.swept.clear();
        self.moving_glass.overflow = false;
        for ti in now.changed_glass_ranges(prior).flatten() {
            let tri = &now.tris[ti];
            let old = &prior.tris[ti];
            let (lo, hi) = tri.aabb();
            self.moving_glass.include(
                tri.obj_idx,
                lo,
                hi,
                TriV {
                    v0: v4(old.v0, 0.),
                    e1: v4(old.e1, 0.),
                    e2: v4(old.e2, 0.),
                },
            );
            if self.moving_glass.overflow {
                break;
            }
        }
    }

    /// Incrementally patch ONLY dirty triangle ranges into GPU shared buffers and refit affected ASes in-place.
    pub(crate) fn update_dirty(
        &mut self,
        tris: &[crate::bvh::PackedTri],
        obj_inv: &[[[f32; 4]; 3]],
        dirty_ranges: &[std::ops::Range<usize>],
    ) -> Result<(), String> {
        // The preceding trace and this contact pass only read the old
        // vertices and materials. Overlap them, then fence before writing
        // any shared buffers (including on a frame without dirty geometry).
        self.moving_glass.swept.clear();
        self.moving_glass.overflow = false;
        let tri_v_ptr = self.b_triv.contents().as_ptr() as *mut TriV;
        let flags = if self.has_transmission && !dirty_ranges.is_empty() {
            let mats = unsafe {
                std::slice::from_raw_parts(self.b_mats.contents().as_ptr() as *const MatG, self.material_count)
            };
            let old = unsafe { std::slice::from_raw_parts(tri_v_ptr, tris.len()) };
            for ti in dirty_ranges.iter().cloned().flatten() {
                let tri = &tris[ti];
                if mats[tri.mat_idx as usize].p1[2] > 1e-5 {
                    let (lo, hi) = tri.aabb();
                    self.moving_glass.include(tri.obj_idx, lo, hi, old[ti]);
                    if self.moving_glass.overflow {
                        break;
                    }
                }
            }
            let moving = !self.moving_glass.swept.is_empty();
            if moving
                || self
                    .contact_cache
                    .as_ref()
                    .is_none_or(|c| c.invalidated(tris, old, mats, dirty_ranges, None))
            {
                // Rebuilding the stationary-glass spatial grid on every
                // moving frame sorts thousands of bounds that never get
                // queried. Lazily recreate it once the glass comes to rest.
                self.contact_cache = (!moving).then(|| ContactCache::new(tris, mats));
                let update = contact_update(tris, mats, self.no_contact_pairs);
                if let Some((flags, _)) = &update {
                    self.no_contact_pairs = flags.iter().all(|f| f.0 < 2.);
                }
                update
            } else {
                if neoblender_ir::envvar::var_os("CONTACT_STATS").is_some() {
                    eprintln!("nb: contact metadata reused (dirty bounds disjoint)");
                }
                None
            }
        } else {
            None
        };
        // This slot can be reused only after its previous trace stopped
        // reading shared scene/AS buffers. Other slots can already run.
        if let Some(last) = self.last_trace.take() {
            let start = std::time::Instant::now();
            wait_anim_command(&last, "previous slot")?;
            self.profile.slot_wait_ms += start.elapsed().as_secs_f64() * 1e3;
        }
        if dirty_ranges.is_empty() {
            return Ok(());
        }
        let tri_g_ptr = self.b_tris.contents().as_ptr() as *mut TriG;
        let mut group_dirty = [false, false];

        // Resolve the Objective-C buffer pointers once per dirty group instead
        // of issuing one message send per moving triangle.
        let vertices = self
            .group_slot
            .map(|slot| slot.map(|i| self.vbufs[i].contents().as_ptr() as *mut [f32; 3]));
        let jobs = (dirty_ranges.iter().map(|r| r.len()).sum::<usize>() / 8192).min(8);
        // SAFETY: last_trace completed above. The three distinct allocations
        // are owned by this slot. The constructor appends one TriG and TriV
        // per triangle and three packed vertices per group-local index. With
        // no second group the vertex indices are identical to the triangle
        // indices. All parallel borrows end before the AS refit is encoded.
        unsafe {
            let direct = vertices[0].filter(|_| {
                vertices[1].is_none() && !self.has_transmission && jobs >= 2 && rayon::current_num_threads() > 1
            });
            if let Some(vptr) = direct {
                let n = self.tri_to_slot.len();
                assert_eq!(n, tris.len());
                pack_opaque_ranges(
                    tris,
                    dirty_ranges,
                    std::slice::from_raw_parts_mut(tri_g_ptr, n),
                    std::slice::from_raw_parts_mut(tri_v_ptr, n),
                    std::slice::from_raw_parts_mut(vptr.cast::<[[f32; 3]; 3]>(), n),
                    jobs,
                );
                group_dirty[0] = true;
            } else {
                for ti in dirty_ranges.iter().cloned().flatten() {
                    let (flag, meta) = if self.has_transmission {
                        let g = *tri_g_ptr.add(ti);
                        let v = *tri_v_ptr.add(ti);
                        (g.gn[3], [v.v0[3], v.e1[3], v.e2[3]])
                    } else {
                        (0., [0.; 3])
                    };
                    let (g, v, xyz) = pack_triangle(&tris[ti], flag, meta);
                    *tri_g_ptr.add(ti) = g;
                    *tri_v_ptr.add(ti) = v;
                    let (grp, local_idx) = self.tri_to_slot[ti];
                    let g_idx = grp as usize;
                    group_dirty[g_idx] = true;
                    if let Some(vptr) = vertices[g_idx] {
                        *vptr.cast::<[[f32; 3]; 3]>().add(local_idx as usize) = xyz;
                    }
                }
            }
            if let Some((flags, partners)) = flags {
                for (i, flag) in flags.into_iter().enumerate() {
                    (*tri_g_ptr.add(i)).gn[3] = flag.0;
                    (*tri_v_ptr.add(i)).v0[3] = flag.1[0];
                    (*tri_v_ptr.add(i)).e1[3] = flag.1[1];
                    (*tri_v_ptr.add(i)).e2[3] = flag.1[2];
                }
                self.b_partners = buf_with(&self.g.dev, &partners).ok_or("buffer")?;
            }
            // Update object inverses
            let inv_ptr = self.b_objinv.contents().as_ptr() as *mut [f32; 4];
            let mut k = 0usize;
            for m in obj_inv {
                for row in m {
                    *inv_ptr.add(k) = *row;
                    k += 1;
                }
            }
        }

        self.refit_count = self.refit_count.wrapping_add(1);
        let do_rebuild = self.refit_count % 24 == 0;
        let cb = self.g.queue.commandBuffer().ok_or("command buffer")?;
        let ae = cb.accelerationStructureCommandEncoder().ok_or("AS encoder")?;
        for g_idx in 0..2 {
            if !group_dirty[g_idx] {
                continue;
            }
            if let Some(slot) = self.group_slot[g_idx] {
                if do_rebuild {
                    ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        &self.accels[slot],
                        &self.descs[slot],
                        &self.refit_scratches[slot],
                        0,
                    );
                } else {
                    unsafe {
                        ae.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                            &self.accels[slot],
                            &self.descs[slot],
                            None,
                            Some(&self.refit_scratches[slot]),
                            0,
                        );
                    }
                }
            }
        }
        ae.endEncoding();
        cb.commit();
        self.pending_as = Some((cb, do_rebuild));
        Ok(())
    }

    /// Waited trace commands are complete, including the preceding AS command on the same queue.
    fn profile_trace(&mut self, cbs: &[Retained<ProtocolObject<dyn MTLCommandBuffer>>]) {
        profile_trace_commands(&mut self.profile, cbs, self.pending_as.take());
    }

    pub(crate) fn profile(&self) -> GpuAnimProfile {
        let mut p = self.profile.clone();
        if let Ok(deferred) = self.deferred_profile.lock() {
            p.add(&deferred);
        }
        p
    }

    /// Trace `[sample_start .. sample_start + sample_count)` samples (optionally with continuous camera
    /// shutter blur between `cam0` and `cam1`). When `finalize` is true, optionally runs Metal NN denoise
    /// and returns `(hdr_color, albedo, normal, depth)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn trace_substep(
        &mut self,
        cam0: &Camera,
        cam1: Option<&Camera>,
        w: u32,
        h: u32,
        sample_start: u32,
        sample_count: u32,
        total_spp: u32,
        seed: u32,
        denoise: bool,
        finalize: bool,
        need_temporal_aovs: bool,
        defer: bool,
        mut gpu_post: Option<(
            &mut crate::metal_post::MetalPost,
            crate::temporal::CameraFrame,
            bool,
            usize,
        )>,
    ) -> Result<Option<PendingGpuFrame>, String> {
        let g = self.g;
        let dev = &*g.dev;
        let npx = (w as usize) * (h as usize);
        // Only complete, crisp frames use the independently owned async
        // accumulation. Substeps retain the original shared accumulation.
        let zero_copy = gpu_post.is_some() && finalize && sample_start == 0 && sample_count == total_spp;
        let defer = (defer || zero_copy) && finalize && sample_start == 0 && sample_count == total_spp;
        let deferred_acc = if defer {
            Some(AnimAcc::new(g, &self.deferred_accs, npx)?)
        } else {
            None
        };
        let mut acc_guard = if defer {
            None
        } else {
            Some(g.acc_pool.lock().map_err(|_| "acc pool lock")?)
        };
        let acc_ref = if let Some(ref acc) = deferred_acc {
            acc.acc.as_ref().unwrap()
        } else {
            let guard = acc_guard.as_mut().unwrap();
            if guard.as_ref().map_or(true, |p| p.cap_px < npx) {
                let bytes = (npx * 16).max(16);
                let mk = || {
                    dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                        .ok_or("acc buffer")
                };
                **guard = Some(AccPool {
                    cap_px: npx,
                    acc_c: mk()?,
                    acc_a: mk()?,
                    acc_n: mk()?,
                });
            }
            guard.as_ref().unwrap()
        };
        let (acc_c, acc_a, acc_n) = (acc_ref.acc_c.clone(), acc_ref.acc_a.clone(), acc_ref.acc_n.clone());

        let (as_opaque, as_transp) = match (self.group_slot[0], self.group_slot[1]) {
            (Some(a), Some(b)) => (&self.accels[a], &self.accels[b]),
            (Some(a), None) => (&self.accels[a], &self.accels[a]),
            (None, Some(b)) => (&self.accels[b], &self.accels[b]),
            (None, None) => return Err("empty AS".into()),
        };

        let has_volume = self.fog_density > 0.0 && self.fog_color.iter().any(|&v| v > 0.0);
        let anim_adaptive = if sample_start == 0 && sample_count == total_spp && finalize && denoise && cam1.is_none() {
            neoblender_ir::envvar::var("ANIM_ADAPTIVE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.)
                .unwrap_or(0.)
        } else {
            0.
        };
        let mut params = Params {
            width: w,
            height: h,
            sample_start,
            sample_count,
            seed,
            max_bounce: self.max_bounce,
            transport: self.transport,
            n_lights: self.n_lights,
            n_mesh: self.n_mesh,
            env_entry: self.env_entry,
            mesh_entry: self.mesh_entry,
            env_w: self.env_w,
            env_h: self.env_h,
            env_strength: self.env_strength,
            env_total: self.env_total,
            env_solid: if self.env_hdri { 2 } else { self.env_solid },
            n_sel: self.n_sel,
            env_solid_color: self.env_solid_color,
            camera_bg: self.camera_bg,
            eye: v4(cam0.eye, 0.0),
            fwd: v4(cam0.fwd, 0.0),
            right: v4(cam0.right, 0.0),
            up: v4(cam0.up, 0.0),
            half_w: cam0.half_w,
            half_h: cam0.half_h,
            aperture: cam0.aperture,
            focus: cam0.focus,
            pixel_spread: 2.0 * cam0.half_h / h as f32,
            fog_anisotropy: self.fog_anisotropy,
            has_transparent: self.has_transparent as u32,
            n_opaque: self.n_opaque,
            fog_color_density: v4(self.fog_color, self.fog_density),
            adaptive_threshold: anim_adaptive,
            adaptive_min_spp: if anim_adaptive > 0. {
                4.min(total_spp)
            } else {
                total_spp
            },
            has_cam_motion: cam1.is_some() as u32,
            guide_mode: 0,
            eye1: cam1.map_or([0.0; 4], |c| v4(c.eye, 0.0)),
            fwd1: cam1.map_or([0.0; 4], |c| v4(c.fwd, 0.0)),
            right1: cam1.map_or([0.0; 4], |c| v4(c.right, 0.0)),
            up1: cam1.map_or([0.0; 4], |c| v4(c.up, 0.0)),
            raster_lighting: self.raster_lighting,
            mesh_sphere: self.mesh_sphere,
            light_irrad: self.light_irrad,
            // Animation frames are whole frames.
            win_x: 0,
            win_y: 0,
            film_w: 0,
            film_h: 0,
            sample_group: 0,
            pad_g: [0; 2],
            precise_hit: u32::from(crate::renderer_core_enabled()),
            glass_guide: [0.; 4],
            limits: [0; 4],
            controls: [0.; 4],
            curves: [0; 4],
            fast_gi: [0.; 4],
            still_budget: [0; 4],
        };

        let raster = self.raster_lighting.iter().any(|x| *x != 0.);
        let use_wf = self.texture_data.is_none()
            && match neoblender_ir::envvar::var("WAVEFRONT").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => self.has_transmission || self.has_transparent || has_volume,
            };

        let mut cbs = TraceCommands::default();
        let temporal_reuse_enabled = neoblender_ir::envvar::var("ANIM_TEMPORAL_REUSE").map_or(true, |v| v != "0");
        let moving = !self.moving_glass.swept.is_empty();
        let eligible = temporal_reuse_enabled
            && need_temporal_aovs
            && denoise
            && finalize
            && sample_start == 0
            && sample_count == total_spp
            && cam1.is_none()
            && !has_volume
            && npx <= (1 << 24)
            && self.texture_data.is_none()
            && total_spp >= 8;
        let guarded = if moving && eligible && !self.has_transparent && anim_adaptive == 0. {
            let budget = match neoblender_ir::envvar::var("ANIM_MOVING_GLASS").ok().as_deref() {
                None | Some("auto") => adaptive_glass_budget(total_spp),
                Some("guarded") => moving_glass_budget(total_spp),
                _ => None,
            };
            budget.zip(self.moving_glass.project(cam0, w, h))
        } else {
            None
        };
        let history_on = eligible && (!moving || guarded.is_some());
        let mut refine_counts = [0u32; 4];
        let (has_prev, pass1_spp, base_spp, refine_spp, hist_sobol_off) = if history_on {
            if self.history.as_ref().is_none_or(|x| x.cap != npx) {
                self.history = Some(AnimHistory::new(dev, npx, self.b_triv.length())?);
            }
            let hist = self.history.as_ref().unwrap();
            let has_prev = hist.params.is_some();
            let (base, refine, refine_glass) = if let Some(((base, extra), _)) = guarded {
                (base, extra, extra)
            } else {
                let base = neoblender_ir::envvar::var("ANIM_BASE_SPP")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(if self.has_transmission { 3 } else { 2 })
                    .clamp(2, total_spp);
                let refine = neoblender_ir::envvar::var("ANIM_REFINE_SPP")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(if self.has_transmission {
                        1
                    } else {
                        8u32.min(total_spp.saturating_sub(base))
                    })
                    .min(total_spp.saturating_sub(base));
                // Primary-visible transmissive pixels may refine with a different count (queue entries carry it).
                let refine_glass = neoblender_ir::envvar::var("ANIM_REFINE_GLASS")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(refine)
                    .min(total_spp.saturating_sub(base))
                    .min(255);
                (base, refine, refine_glass)
            };
            refine_counts = [refine.min(255), refine_glass, self.moving_glass.swept.len() as u32, 0];
            let refine = refine.max(refine_glass);
            let pass1 = if has_prev { base } else { total_spp };
            let stride = base.next_power_of_two();
            // Guarded frames keep the full-frame seed and ordered sample prefix.
            let sobol_off = if moving {
                0
            } else {
                params.seed = 42;
                hist.frame_seq.wrapping_mul(stride) & 0x3fff
            };
            params.adaptive_threshold = 0.;
            params.guide_mode = sobol_off << 16;
            (has_prev, pass1, base, refine, sobol_off)
        } else {
            self.history = None;
            (false, sample_count, sample_count, 0, 0)
        };
        if moving && finalize {
            if has_prev {
                self.profile.moving_glass_adaptive_frames += 1;
            } else {
                self.profile.moving_glass_full_frames += 1;
            }
            if neoblender_ir::envvar::var_os("HISTORY_STATS").is_some() {
                eprintln!("nb: moving glass: fresh-only samples, base={pass1_spp}/{total_spp}, guarded={has_prev}");
            }
        }
        let mut _wf_guard_hold = None;
        let mut pending_mega_cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;
        let batch = anim_wf_batch(npx, pass1_spp, refine_spp, params.adaptive_threshold);
        if use_wf {
            let wfc = g.wf_common()?;
            let wfs = g.wf_spec(
                self.has_transparent,
                has_volume,
                self.has_transmission,
                raster,
                false,
                params.precise_hit != 0,
            )?;
            let need_paths = npx * (batch as usize);
            let mut wf_guard = g.wf_pool.lock().map_err(|_| "wf pool lock")?;
            let need_alloc = wf_guard.as_ref().map_or(true, |p| p.cap_paths < need_paths);
            if need_alloc {
                let mk = |bytes: usize| {
                    dev.newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
                        .ok_or("wf buffer")
                };
                *wf_guard = Some(WfPool {
                    cap_paths: need_paths,
                    rays: mk(need_paths * 32)?,
                    hits: mk(need_paths * 16)?,
                    states: mk(need_paths * 48)?,
                    outs: mk(need_paths * 32)?,
                    shadows: mk(need_paths * 48)?,
                    shadows_p: mk(need_paths * 16)?,
                    q_a: mk(need_paths * 4)?,
                    q_b: mk(need_paths * 4)?,
                    q_exact: mk(need_paths * 4)?,
                    ctrl: mk(96)?,
                });
            }
            let wf = wf_guard.as_ref().unwrap();
            let max_steps = params.transport.steps(
                self.max_bounce,
                self.has_transparent,
                self.has_transmission,
                crate::pathtracer::physics_reference(),
            );
            let mut done = 0u32;
            while done < pass1_spp {
                params.sample_start = sample_start + done;
                params.sample_count = batch.min(pass1_spp - done);
                done += params.sample_count;
                let cb = g.queue.commandBuffer().ok_or("command buffer")?;
                let enc = cb.computeCommandEncoder().ok_or("compute encoder")?;
                for a in &self.accels {
                    enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                }
                for vb in &self.vbufs {
                    enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                }
                let params_ptr = NonNull::new(&params as *const Params as *mut c_void).unwrap();
                let params_len = std::mem::size_of::<Params>();

                enc.setComputePipelineState(&wfc.init);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 0);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                );

                enc.setComputePipelineState(&wfc.raygen);
                unsafe {
                    enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                    enc.setBuffer_offset_atIndex(Some(&g.sobol), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&g.ftab), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&wf.states), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(&wf.q_a), 0, 6);
                    enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                    enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 8);
                    enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 9);
                    enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 10);
                }
                let gx = (w as usize).div_ceil(8);
                let gy = (h as usize).div_ceil(8);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: gx,
                        height: gy,
                        depth: params.sample_count as usize,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );

                let wf_tg = MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                };
                for step in 0..max_steps {
                    let (q_in, q_out) = if step % 2 == 0 {
                        (&wf.q_a, &wf.q_b)
                    } else {
                        (&wf.q_b, &wf.q_a)
                    };
                    enc.setComputePipelineState(&wfc.prep_step);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 0);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                    );

                    enc.setComputePipelineState(&wfs.intersect);
                    unsafe {
                        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                        enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                        enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                        enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(q_in), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&self.b_mats), 0, 9);
                        enc.setBuffer_offset_atIndex(Some(&self.b_triv), 0, 10);
                        enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 11);
                        enc.setBuffer_offset_atIndex(Some(&self.b_partners), 0, 12);
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &wf.ctrl, 16, wf_tg,
                        );
                    }
                    if self.has_transmission || self.has_transparent {
                        enc.setComputePipelineState(&wfs.intersect_exact);
                        unsafe {
                            enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                            enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                            enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                            enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                            enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 6);
                            enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                            enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 8);
                            enc.setBuffer_offset_atIndex(Some(&self.b_mats), 0, 9);
                            enc.setBuffer_offset_atIndex(Some(&self.b_triv), 0, 10);
                            enc.setBuffer_offset_atIndex(Some(&self.b_partners), 0, 11);
                            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &wf.ctrl, 64, wf_tg,
                            );
                        }
                    }

                    enc.setComputePipelineState(&wfs.shade);
                    unsafe {
                        enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                        let bufs: [(&Buffer, usize); 23] = [
                            (&self.b_tris, 1),
                            (&self.b_triv, 2),
                            (&self.b_mats, 3),
                            (&self.b_objinv, 4),
                            (&self.b_lights, 5),
                            (&self.b_sel_cdf, 6),
                            (&self.b_sel_pdf, 7),
                            (&self.b_meshl, 8),
                            (&self.b_mesh_alias, 9),
                            (&self.b_t2m, 10),
                            (&self.b_env, 11),
                            (&self.b_env_alias, 12),
                            (&g.tab, 14),
                            (&g.sobol, 15),
                            (&wf.rays, 16),
                            (&wf.hits, 17),
                            (&wf.states, 18),
                            (&wf.outs, 19),
                            (&wf.shadows, 20),
                            (q_in, 21),
                            (q_out, 22),
                            (&wf.ctrl, 23),
                            (&wf.shadows_p, 24),
                        ];
                        for (b, i) in bufs {
                            enc.setBuffer_offset_atIndex(Some(b), 0, i);
                        }
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &wf.ctrl, 16, wf_tg,
                        );
                    }

                    enc.setComputePipelineState(&wfs.shadow);
                    unsafe {
                        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                        enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                        enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                        enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&self.b_mats), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(&wf.shadows), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&wf.shadows_p), 0, 9);
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &wf.ctrl, 32, wf_tg,
                        );
                    }
                }

                enc.setComputePipelineState(&wfc.resolve);
                unsafe {
                    enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                    enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&acc_n), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 6);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: w as usize,
                        height: h as usize,
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
                enc.endEncoding();
                cb.commit();
                cbs.push(cb);
            }
            _wf_guard_hold = Some(wf_guard);
        } else {
            let pso = g.pso(
                self.has_transparent,
                has_volume,
                self.has_transmission,
                self.texture_data.is_some(),
                raster,
                false,
                false,
                false,
                params.precise_hit != 0,
            )?;
            let mut done = 0;
            while done < pass1_spp {
                params.sample_start = sample_start + done;
                params.sample_count = (pass1_spp - done).min(if anim_adaptive > 0. { 4 } else { pass1_spp });
                done += params.sample_count;
                let cb = g.queue.commandBuffer().ok_or("command buffer")?;
                let enc = cb.computeCommandEncoder().ok_or("compute encoder")?;
                enc.setComputePipelineState(pso);
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 19);
                    enc.setBytes_length_atIndex(
                        NonNull::new(&params as *const Params as *mut c_void).unwrap(),
                        std::mem::size_of::<Params>(),
                        1,
                    );
                    let bufs: [(&Buffer, usize); 19] = [
                        (&self.b_tris, 2),
                        (&self.b_triv, 3),
                        (&self.b_mats, 4),
                        (&self.b_objinv, 5),
                        (&self.b_lights, 6),
                        (&self.b_sel_cdf, 7),
                        (&self.b_sel_pdf, 8),
                        (&self.b_meshl, 9),
                        (&self.b_mesh_alias, 10),
                        (&self.b_t2m, 11),
                        (&self.b_env, 12),
                        (&self.b_env_alias, 13),
                        (&g.tab, 15),
                        (&g.sobol, 16),
                        (&g.ftab, 17),
                        (&self.b_p2t, 18),
                        (&acc_c, 20),
                        (&acc_a, 21),
                        (&acc_n, 22),
                    ];
                    for (b, i) in bufs {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    if let Some(t) = &self.texture_data {
                        for (i, b) in [&t.pixels, &t.desc, &t.mats, &t.uv, &t.scene].iter().enumerate() {
                            enc.setBuffer_offset_atIndex(Some(b), 0, 23 + i);
                        }
                    }
                    enc.setBuffer_offset_atIndex(Some(&self.b_partners), 0, 30);
                }
                for a in &self.accels {
                    enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                }
                for vb in &self.vbufs {
                    enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: w as usize,
                        height: h as usize,
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
                enc.endEncoding();
                if history_on && done >= pass1_spp {
                    pending_mega_cb = Some(cb);
                } else {
                    cb.commit();
                    cbs.push(cb);
                }
            }
        }

        if !finalize {
            // Let the GPU pipeline the next sub-step refit + trace on the same queue; wait before mutating shared buffers.
            wait_anim_trace(&cbs, &self.pending_as)?;
            self.profile_trace(&cbs);
            return Ok(None);
        }

        if history_on {
            let hist = self.history.as_mut().unwrap();
            let init_pso = g
                .history_init_pso
                .get_or_init(|| g.make_plain_pso("history_init_ctrl"))
                .as_ref()
                .map_err(|e| e.clone())?;
            let merge_pso = g.history_merge_psos[self.has_transparent as usize]
                .get_or_init(|| g.make_spec_pso("history_merge", self.has_transparent, false, false))
                .as_ref()
                .map_err(|e| e.clone())?;
            let prev = hist.params.unwrap_or(params);
            let hist_cap = neoblender_ir::envvar::var("HIST_CAP")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(total_spp.saturating_sub(base_spp));
            let config = [
                has_prev as u32,
                hist_cap,
                total_spp,
                u32::from(has_prev && refine_spp > 0),
            ];
            let grid_y: u32 = if use_wf { 1 } else { refine_spp.max(1) };
            let cb_hist = match pending_mega_cb.take() {
                Some(cb) => cb,
                None => g.queue.commandBuffer().ok_or("history merge command")?,
            };
            let enc = cb_hist.computeCommandEncoder().ok_or("history merge encoder")?;
            enc.setComputePipelineState(init_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&hist.refine_ctrl), 0, 0);
                enc.setBytes_length_atIndex(NonNull::new(&grid_y as *const u32 as *mut c_void).unwrap(), 4, 1);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            );
            enc.setComputePipelineState(merge_pso);
            unsafe {
                for (i, p) in [&params, &prev].iter().enumerate() {
                    enc.setBytes_length_atIndex(
                        NonNull::new(*p as *const Params as *mut c_void).unwrap(),
                        std::mem::size_of::<Params>(),
                        i,
                    );
                }
                for (b, i) in [
                    (&self.b_tris, 2),
                    (&self.b_triv, 3),
                    (&hist.old_triv, 4),
                    (&self.b_mats, 5),
                    (&self.b_p2t, 6),
                    (&hist.old_hits, 9),
                    (&hist.hits, 10),
                    (&hist.old_c, 11),
                    (&hist.c, 12),
                    (&acc_c, 13),
                    (&acc_a, 14),
                    (&acc_n, 15),
                    (&hist.refine_q, 16),
                    (&hist.refine_ctrl, 17),
                ] {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i);
                }
                enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 7);
                enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 8);
                enc.setBytes_length_atIndex(NonNull::new(config.as_ptr() as *mut c_void).unwrap(), 16, 18);
                enc.setBytes_length_atIndex(NonNull::new(refine_counts.as_ptr() as *mut c_void).unwrap(), 16, 19);
                let guards = guarded.map_or([[0.; 4]; MAX_GLASS_GUARDS], |(_, rects)| rects);
                enc.setBytes_length_atIndex(
                    NonNull::new(guards.as_ptr() as *mut c_void).unwrap(),
                    std::mem::size_of_val(&guards),
                    20,
                );
            }
            for a in &self.accels {
                enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
            }
            for v in &self.vbufs {
                enc.useResource_usage(ProtocolObject::from_ref(&**v), MTLResourceUsage::Read);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: npx,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();

            // The merge shader samples the whole 3x3 neighborhood. Delay
            // writeback until the read-only pass is complete across the grid.
            // Guarded glass never reuses radiance and needs no writeback.
            if has_prev && !moving && hist_cap > 0 {
                let apply = g
                    .history_apply_pso
                    .get_or_init(|| g.make_plain_pso("history_apply"))
                    .as_ref()
                    .map_err(|e| e.clone())?;
                let enc = cb_hist.computeCommandEncoder().ok_or("history apply encoder")?;
                enc.setComputePipelineState(apply);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&hist.c), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 2);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: npx,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.endEncoding();
            }

            // Pass 3: Compacted selective refinement ONLY on rejected / disoccluded / glass pixels.
            // Open a fresh compute encoder so Metal guarantees indirect-argument visibility of refine_ctrl.
            if has_prev && refine_spp > 0 && !use_wf {
                let enc2 = cb_hist.computeCommandEncoder().ok_or("refine encoder")?;
                params.guide_mode = hist_sobol_off << 16;
                let rpso = g.refine_pso(self.has_transparent, has_volume, self.has_transmission, raster)?;
                params.sample_start = pass1_spp;
                params.sample_count = refine_spp;
                // All eight samples belong to one SIMD subgroup. Nonuniform
                // glass counts retain the generic atomic reduction.
                params.pad_g[0] = u32::from(
                    refine_counts[0] == 8
                        && refine_counts[1] == 8
                        && rpso.threadExecutionWidth() % 8 == 0
                        && neoblender_ir::envvar::var("ANIM_REFINE_SIMD").map_or(true, |v| v != "0"),
                );
                enc2.setComputePipelineState(rpso);
                unsafe {
                    enc2.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                    enc2.setAccelerationStructure_atBufferIndex(Some(as_transp), 19);
                    enc2.setBytes_length_atIndex(
                        NonNull::new(&params as *const Params as *mut c_void).unwrap(),
                        std::mem::size_of::<Params>(),
                        1,
                    );
                    let bufs: [(&Buffer, usize); 22] = [
                        (&self.b_tris, 2),
                        (&self.b_triv, 3),
                        (&self.b_mats, 4),
                        (&self.b_objinv, 5),
                        (&self.b_lights, 6),
                        (&self.b_sel_cdf, 7),
                        (&self.b_sel_pdf, 8),
                        (&self.b_meshl, 9),
                        (&self.b_mesh_alias, 10),
                        (&self.b_t2m, 11),
                        (&self.b_env, 12),
                        (&self.b_env_alias, 13),
                        (&g.tab, 15),
                        (&g.sobol, 16),
                        (&g.ftab, 17),
                        (&self.b_p2t, 18),
                        (&acc_c, 20),
                        (&acc_a, 21),
                        (&acc_n, 22),
                        (&hist.refine_q, 23),
                        (&hist.refine_ctrl, 24),
                        (&hist.c, 25),
                    ];
                    for (b, i) in bufs {
                        enc2.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    enc2.setBuffer_offset_atIndex(Some(&self.b_partners), 0, 30);
                    for a in &self.accels {
                        enc2.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                    }
                    for vb in &self.vbufs {
                        enc2.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                    }
                    enc2.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &hist.refine_ctrl,
                        16,
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    );
                    // Generic refinement uses atomic adds from multiple
                    // lanes. Only that path needs a separate finalization.
                    if params.pad_g[0] == 0 {
                        let upd_pso = g
                            .history_update_pso
                            .get_or_init(|| g.make_plain_pso("history_update_refined"))
                            .as_ref()
                            .map_err(|e| e.clone())?;
                        enc2.setComputePipelineState(upd_pso);
                        for (i, b) in [&acc_c, &acc_a, &hist.refine_q, &hist.refine_ctrl, &hist.c]
                            .iter()
                            .enumerate()
                        {
                            enc2.setBuffer_offset_atIndex(Some(b), 0, i);
                        }
                        enc2.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &hist.refine_ctrl,
                            16,
                            MTLSize {
                                width: 64,
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                }
                enc2.endEncoding();
            }
            if !(has_prev && refine_spp > 0 && use_wf) {
                let blit = cb_hist.blitCommandEncoder().ok_or("history triv blit")?;
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &self.b_triv,
                        0,
                        &hist.old_triv,
                        0,
                        self.b_triv.length(),
                    );
                }
                blit.endEncoding();
            }
            cb_hist.commit();
            if neoblender_ir::envvar::var_os("HISTORY_STATS").is_some() {
                wait_anim_command(&cb_hist, "history")?;
                let n_ref = unsafe { *(hist.refine_ctrl.contents().as_ptr() as *const u32) };
                eprintln!(
                    "nb: history_merge frame={} has_prev={} refine={}/{} ({:.1}%)",
                    hist.frame_seq,
                    has_prev,
                    n_ref,
                    npx,
                    100.0 * n_ref as f64 / npx.max(1) as f64
                );
            }
            cbs.push(cb_hist);

            if has_prev && refine_spp > 0 && use_wf {
                params.guide_mode = hist_sobol_off << 16;
                let wfc = g.wf_common()?;
                let wfs = g.wf_spec(
                    self.has_transparent,
                    has_volume,
                    self.has_transmission,
                    raster,
                    false,
                    params.precise_hit != 0,
                )?;
                let wf = _wf_guard_hold.as_ref().unwrap().as_ref().unwrap();
                let max_steps = params.transport.steps(
                    self.max_bounce,
                    self.has_transparent,
                    self.has_transmission,
                    crate::pathtracer::physics_reference(),
                );
                let wf_tg = MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                };
                let mut done = 0u32;
                while done < refine_spp {
                    let refine_base: u32 = done;
                    params.sample_start = pass1_spp + done;
                    params.sample_count = batch.min(refine_spp - done);
                    done += params.sample_count;
                    let cb = g.queue.commandBuffer().ok_or("wf refine command")?;
                    let enc = cb.computeCommandEncoder().ok_or("wf refine encoder")?;
                    for a in &self.accels {
                        enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                    }
                    for vb in &self.vbufs {
                        enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                    }
                    let params_ptr = NonNull::new(&params as *const Params as *mut c_void).unwrap();
                    let params_len = std::mem::size_of::<Params>();

                    enc.setComputePipelineState(&wfc.init);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 0);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                    );

                    enc.setComputePipelineState(&wfc.raygen_refine);
                    unsafe {
                        enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                        enc.setBuffer_offset_atIndex(Some(&g.sobol), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(&g.ftab), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&wf.states), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(&wf.q_a), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(&hist.refine_q), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&hist.refine_ctrl), 0, 9);
                        enc.setBytes_length_atIndex(
                            NonNull::new(&refine_base as *const u32 as *mut c_void).unwrap(),
                            4,
                            10,
                        );
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &hist.refine_ctrl,
                            16,
                            wf_tg,
                        );
                    }

                    for step in 0..max_steps {
                        let (q_in, q_out) = if step % 2 == 0 {
                            (&wf.q_a, &wf.q_b)
                        } else {
                            (&wf.q_b, &wf.q_a)
                        };
                        enc.setComputePipelineState(&wfc.prep_step);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 0);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            MTLSize {
                                width: 1,
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: 1,
                                height: 1,
                                depth: 1,
                            },
                        );

                        enc.setComputePipelineState(&wfs.intersect);
                        unsafe {
                            enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                            enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                            enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                            enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                            enc.setBuffer_offset_atIndex(Some(q_in), 0, 6);
                            enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                            enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 8);
                            enc.setBuffer_offset_atIndex(Some(&self.b_mats), 0, 9);
                            enc.setBuffer_offset_atIndex(Some(&self.b_triv), 0, 10);
                            enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 11);
                            enc.setBuffer_offset_atIndex(Some(&self.b_partners), 0, 12);
                            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &wf.ctrl, 16, wf_tg,
                            );
                        }
                        if self.has_transmission || self.has_transparent {
                            enc.setComputePipelineState(&wfs.intersect_exact);
                            unsafe {
                                enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                                enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                                enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                                enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 3);
                                enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                                enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                                enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 6);
                                enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 7);
                                enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 8);
                                enc.setBuffer_offset_atIndex(Some(&self.b_mats), 0, 9);
                                enc.setBuffer_offset_atIndex(Some(&self.b_triv), 0, 10);
                                enc.setBuffer_offset_atIndex(Some(&self.b_partners), 0, 11);
                                enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                    &wf.ctrl, 64, wf_tg,
                                );
                            }
                        }

                        enc.setComputePipelineState(&wfs.shade);
                        unsafe {
                            enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                            let bufs: [(&Buffer, usize); 23] = [
                                (&self.b_tris, 1),
                                (&self.b_triv, 2),
                                (&self.b_mats, 3),
                                (&self.b_objinv, 4),
                                (&self.b_lights, 5),
                                (&self.b_sel_cdf, 6),
                                (&self.b_sel_pdf, 7),
                                (&self.b_meshl, 8),
                                (&self.b_mesh_alias, 9),
                                (&self.b_t2m, 10),
                                (&self.b_env, 11),
                                (&self.b_env_alias, 12),
                                (&g.tab, 14),
                                (&g.sobol, 15),
                                (&wf.rays, 16),
                                (&wf.hits, 17),
                                (&wf.states, 18),
                                (&wf.outs, 19),
                                (&wf.shadows, 20),
                                (q_in, 21),
                                (q_out, 22),
                                (&wf.ctrl, 23),
                                (&wf.shadows_p, 24),
                            ];
                            for (b, i) in bufs {
                                enc.setBuffer_offset_atIndex(Some(b), 0, i);
                            }
                            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &wf.ctrl, 16, wf_tg,
                            );
                        }

                        enc.setComputePipelineState(&wfs.shadow);
                        unsafe {
                            enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                            enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                            enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                            enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&self.b_mats), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 5);
                            enc.setBuffer_offset_atIndex(Some(&wf.shadows), 0, 6);
                            enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 7);
                            enc.setBuffer_offset_atIndex(Some(&wf.ctrl), 0, 8);
                            enc.setBuffer_offset_atIndex(Some(&wf.shadows_p), 0, 9);
                            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &wf.ctrl, 32, wf_tg,
                            );
                        }
                    }

                    enc.setComputePipelineState(&wfc.resolve_refine);
                    unsafe {
                        enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                        enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&acc_n), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&hist.refine_q), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(&hist.refine_ctrl), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&hist.c), 0, 7);
                        enc.setBytes_length_atIndex(
                            NonNull::new(&refine_base as *const u32 as *mut c_void).unwrap(),
                            4,
                            8,
                        );
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &hist.refine_ctrl,
                            16,
                            wf_tg,
                        );
                    }
                    enc.endEncoding();
                    if done >= refine_spp {
                        let blit = cb.blitCommandEncoder().ok_or("history triv blit")?;
                        unsafe {
                            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                &self.b_triv,
                                0,
                                &hist.old_triv,
                                0,
                                self.b_triv.length(),
                            );
                        }
                        blit.endEncoding();
                    }
                    cb.commit();
                    cbs.push(cb);
                }
            }

            std::mem::swap(&mut hist.hits, &mut hist.old_hits);
            std::mem::swap(&mut hist.c, &mut hist.old_c);
            params.guide_mode = 0;
            hist.params = Some(params);
            hist.frame_seq = hist.frame_seq.wrapping_add(1);
        }
        if self.texture_data.is_none()
            && self.has_ideal_guide
            && guide_mode() != 1
            && sample_start == 0
            && sample_count == total_spp
            && denoise
        {
            cbs.push(enqueue_ideal_guides(
                g,
                params,
                total_spp,
                self.has_transparent,
                self.has_transmission,
                need_temporal_aovs,
                &self.b_tris,
                &self.b_triv,
                &self.b_partners,
                &self.b_lights,
                &self.b_mats,
                &self.b_objinv,
                &self.b_env,
                &self.b_p2t,
                as_opaque,
                as_transp,
                &self.vbufs,
                &acc_a,
                &acc_n,
            )?);
        }
        let inv = if anim_adaptive > 0. || history_on {
            0.
        } else {
            1.0 / total_spp.max(1) as f32
        };
        if let (true, Some((post, cam_post, temporal_post, index))) = (zero_copy, gpu_post.take()) {
            // Diagnostics are opt-in and frame-selective. Unselected frames keep the
            // ordinary one-plane allocation even in a diagnostic run.
            let stage_dump = neoblender_ir::envvar::var_os("ANIM_STAGE_DIR").and_then(|dir| {
                let selected = neoblender_ir::envvar::var("ANIM_STAGE_FRAMES").unwrap_or_else(|_| "0".into());
                selected
                    .split(',')
                    .any(|f| f.trim().parse::<usize>() == Ok(index))
                    .then(|| (std::path::PathBuf::from(dir), index))
            });
            let rgba_bytes = (npx * if stage_dump.is_some() { 12 } else { 4 }).max(16);
            let rgba_buf = {
                let mut pool = self.rgba_pool.lock().map_err(|_| "rgba pool lock")?;
                pool.iter()
                    .position(|b| b.0.length() >= rgba_bytes)
                    .map(|i| pool.swap_remove(i).0)
            };
            let rgba_buf = match rgba_buf {
                Some(b) => b,
                None => dev
                    .newBufferWithLength_options(rgba_bytes, MTLResourceOptions::StorageModeShared)
                    .ok_or("animation rgba buffer")?,
            };
            let overlap = match neoblender_ir::envvar::var("ANIM_OVERLAP").ok().as_deref() {
                Some("1") => true,
                _ => false,
            };
            let dependency = if overlap {
                if self.deferred_event.is_none() {
                    self.deferred_event = dev.newEvent();
                }
                let event = self.deferred_event.as_ref().ok_or("animation GPU event")?;
                self.event_value += 1;
                let signal = g.queue.commandBuffer().ok_or("animation signal command")?;
                signal.encodeSignalEvent_value(event, self.event_value);
                signal.commit();
                // A failed signal must never leave a consumer blocked in a
                // different queue. The next trace can still overlap this NN.
                wait_anim_command(&signal, "signal")?;
                Some((&**event, self.event_value))
            } else {
                None
            };
            // Keep the trace guard alive through all fallible post encoding.
            self.last_trace = cbs.last().cloned();
            let post_hw: f32 = neoblender_ir::envvar::var("POST_HIST_WEIGHT")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(if has_prev && !moving { 0.50 } else { 0.75 });
            let (nn_pending, post_cb) = if denoise && w >= 4 && h >= 4 {
                let inputs = crate::metal_nn::Inputs {
                    color: &acc_c,
                    albedo: &acc_a,
                    normal: &acc_n,
                    stride: 4,
                    inv,
                    scale: None,
                };
                let nn =
                    crate::metal_nn::submit_animation_post(w as usize, h as usize, &inputs, dependency, |cb, out| {
                        post.encode_gpu(
                            cb,
                            Some(out),
                            &acc_c,
                            &acc_a,
                            &acc_n,
                            inv,
                            post_hw,
                            cam_post,
                            temporal_post,
                            stage_dump.is_some(),
                            &rgba_buf,
                        )
                    })?;
                (Some(nn), None)
            } else {
                let q = crate::metal_nn::animation_queue(overlap)?;
                let cb = q.commandBuffer().ok_or("post_only command buffer")?;
                if let Some((event, value)) = dependency {
                    cb.encodeWaitForEvent_value(event, value);
                }
                post.encode_gpu(
                    &cb,
                    None,
                    &acc_c,
                    &acc_a,
                    &acc_n,
                    inv,
                    post_hw,
                    cam_post,
                    temporal_post,
                    stage_dump.is_some(),
                    &rgba_buf,
                )?;
                cb.commit();
                (None, Some(cb))
            };
            return Ok(Some(PendingGpuFrame::Rgba(Box::new(DeferredRgbaFrame {
                cbs: std::mem::take(&mut cbs.0),
                pending_as: self.pending_as.take(),
                nn: nn_pending,
                post_cb,
                _acc: deferred_acc.unwrap(),
                rgba: Some(rgba_buf),
                stage_dump,
                rgba_pool: self.rgba_pool.clone(),
                profile: self.deferred_profile.clone(),
                w,
                h,
            }))));
        }
        if defer {
            // Accumulators are now exclusively owned by this frame. Signal
            // after all trace/guide commands; NN queue waits on the event.
            // No CPU wait here; later frames use a different geometry slot.
            let mut pending = DeferredGpuFrame {
                cbs: std::mem::take(&mut cbs.0),
                pending_as: self.pending_as.take(),
                nn: None,
                acc: deferred_acc.unwrap(),
                profile: self.deferred_profile.clone(),
                npx,
                inv,
                need_temporal_aovs,
            };
            self.last_trace = pending.cbs.last().cloned();
            if denoise && w >= 4 && h >= 4 {
                // Concurrent kernels on different queues can contend for
                // the same GPU. Keep same-queue batching as the default
                // candidate, and expose explicit `overlap` mode for testing.
                let overlap = neoblender_ir::envvar::var("ANIM_GPU_PIPELINE").map_or(false, |v| v == "overlap");
                let dependency = if overlap {
                    if self.deferred_event.is_none() {
                        self.deferred_event = dev.newEvent();
                    }
                    let event = self.deferred_event.as_ref().ok_or("animation GPU event")?;
                    self.event_value += 1;
                    let signal = g.queue.commandBuffer().ok_or("animation signal command")?;
                    signal.encodeSignalEvent_value(event, self.event_value);
                    signal.commit();
                    wait_anim_command(&signal, "signal")?;
                    Some((&**event, self.event_value))
                } else {
                    None
                };
                let inputs = crate::metal_nn::Inputs {
                    color: &acc_c,
                    albedo: &acc_a,
                    normal: &acc_n,
                    stride: 4,
                    inv,
                    scale: None,
                };
                match crate::metal_nn::submit_animation(w as usize, h as usize, &inputs, dependency) {
                    Ok(nn) => pending.nn = Some(nn),
                    Err(e) => {
                        // Preserve denoiser quality on devices that cannot
                        // allocate a second queue/event or private NN plan.
                        // The regular queue submission is behind the trace.
                        crate::metal_nn::warn_once(&e);
                        pending.wait_trace()?;
                        let nn = crate::metal_nn::submit(w as usize, h as usize, &inputs)?;
                        let trace_end = pending.cbs.last().map_or(0.0, |cb| cb.GPUEndTime());
                        let (v, gpu_ms, read_ms, _) = nn.wait_profiled(trace_end)?;
                        let mut deferred = pending.finish()?;
                        deferred.hdr_color = v;
                        self.profile.denoise_gpu_ms += gpu_ms;
                        self.profile.readback_cpu_ms += read_ms;
                        return Ok(Some(PendingGpuFrame::Ready(deferred)));
                    }
                }
            }
            return Ok(Some(PendingGpuFrame::InFlight(Box::new(pending))));
        }
        wait_anim_trace(&cbs, &self.pending_as)?;
        let trace_end = cbs.iter().map(|cb| cb.GPUEndTime()).fold(0.0, f64::max);
        self.profile_trace(&cbs);
        let denoised_opt = if denoise && w >= 4 && h >= 4 {
            let inputs = crate::metal_nn::Inputs {
                color: &acc_c,
                albedo: &acc_a,
                normal: &acc_n,
                stride: 4,
                inv,
                scale: None,
            };
            let pending = crate::metal_nn::submit(w as usize, h as usize, &inputs)?;
            let (v, gpu_ms, read_ms, _) = pending.wait_profiled(trace_end)?;
            self.profile.denoise_gpu_ms += gpu_ms;
            self.profile.readback_cpu_ms += read_ms;
            Some(v)
        } else {
            None
        };

        let read_start = std::time::Instant::now();
        let out = read_anim_acc(acc_ref, npx, inv, need_temporal_aovs, denoised_opt);
        self.profile.readback_cpu_ms += read_start.elapsed().as_secs_f64() * 1e3;
        Ok(Some(PendingGpuFrame::Ready(out)))
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_focus_guards() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        // An otherwise uniform, dark strip. A primary glass sample or a
        // guide edge must keep the corresponding neighbourhood alive.
        let check = |glass: bool, centre: usize, normal_jump: f32, depth_jump: f32| {
            let n = 8f32;
            let params = Params {
                width: 13,
                height: 1,
                guide_mode: 0x800 | 0x1000 | 0x4000 | if glass { 0x8000 } else { 0 },
                adaptive_threshold: 0.05,
                sample_count: n as u32,
                ..Default::default()
            };
            let mut mask = AdaptiveGpu::new(g, 13, true).unwrap();
            let mut sums = [[0f32; 4]; 13];
            sums[centre][3] = 1.;
            mask.half_sum = buf_with(&g.dev, &sums).unwrap();
            let mut guides = [[0., 0., n, n]; 13];
            guides[centre][0] = normal_jump * n;
            guides[centre][3] += depth_jump * n;
            let normals = buf_with(&g.dev, &guides).unwrap();
            let color = buf_with(&g.dev, &[[0f32; 4]; 13]).unwrap();
            let albedo = buf_with(&g.dev, &[[0f32, 0., 0., n]; 13]).unwrap();
            let (_, count) =
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &albedo, &normals, a)).unwrap();
            count
        };
        assert_eq!(check(false, 6, 0., 0.), 0);
        assert_eq!(check(true, 6, 0., 0.), 3);
        assert_eq!(check(true, 0, 0., 0.), 2);
        assert_eq!(check(false, 6, 1., 0.), 7);
        assert_eq!(check(false, 6, 0., 1.), 7);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_diffuse_receivers() {
    // One synthetic seven-pixel strip. The half-buffer error lies between
    // the two thresholds. Verify actual MSL decisions and neighbour masks.
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let remaining = |opt_in: bool, n: f32, mean: f32, moment: f32, mixed: bool| {
            let params = Params {
                width: 7,
                height: 1,
                guide_mode: 0x800 | 0x1000 | if opt_in { 0x2000 } else { 0 },
                adaptive_threshold: 0.05,
                sample_count: n as u32,
                ..Default::default()
            };
            let c = n * mean;
            let half = (c - n * 0.07 * (3. * mean).sqrt() / 3.) * 0.5;
            let color = buf_with(&g.dev, &[[c, c, c, n * moment]; 7]).unwrap();
            let guides = buf_with(&g.dev, &[[0f32, 0., 0., n]; 7]).unwrap();
            let mut a = AdaptiveGpu::new(g, 7, true).unwrap();
            let mut sums = [[half, half, half, n]; 7];
            if mixed {
                sums[3][3] -= 1.;
            }
            a.half_sum = buf_with(&g.dev, &sums).unwrap();
            let (_, count) = crate::metal_still::run(true, 0, |attempt| {
                a.check(g, &params, &color, &guides, &guides, attempt)
            })
            .unwrap();
            count
        };
        // Low variance is eligible only with explicit opt-in at 128+ spp.
        assert_eq!(remaining(false, 128., 0.36, 0.14, false), 7);
        assert_eq!(remaining(true, 112., 0.36, 0.14, false), 7);
        assert_eq!(remaining(true, 128., 0.36, 0.14, false), 0);
        // A single non-matte sample preserves its pixel and both neighbours.
        assert_eq!(remaining(true, 128., 0.36, 0.14, true), 3);
        // Bright spikes and dark areas must use the original convergence rule.
        assert_eq!(remaining(true, 128., 0.36, 0.7, false), 7);
        assert_eq!(remaining(true, 128., 0.005, 0.00004, false), 7);
    });
}

#[cfg(test)]
mod moving_glass_tests {
    use super::*;

    fn camera() -> Camera {
        Camera {
            eye: [0.; 3],
            fwd: [0., 0., 1.],
            right: [1., 0., 0.],
            up: [0., 1., 0.],
            half_w: 1.,
            half_h: 1.,
            aperture: 0.,
            focus: 1.,
        }
    }

    fn point(x: f32, y: f32, z: f32) -> TriV {
        TriV {
            v0: [x, y, z, 0.],
            e1: [0.; 4],
            e2: [0.; 4],
        }
    }

    #[test]
    fn opaque_upload_keeps_group_indices_and_static_gaps() {
        let mut tri = crate::bvh::PackedTri {
            v0: [1., 2., 3.],
            e1: [4., 0., 0.],
            e2: [0., -1., 0.],
            n0: [1., 0., 0.],
            n1: [0., 1., 0.],
            n2: [0., 0., 1.],
            geo_n: [0., 0., -1.],
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx: 7,
            obj_idx: 9,
        };
        let (g, v, xyz) = pack_triangle(&tri, 2., [1., 2., 3.]);
        let mut geom = [g; 25];
        let mut edges = [v; 25];
        let mut vertices = [xyz; 25];
        let tris = std::array::from_fn::<_, 25, _>(|i| {
            tri.v0[0] = i as f32;
            tri.obj_idx = i as u32;
            tri
        });
        pack_opaque_ranges(&tris, &[3..10, 18..25], &mut geom, &mut edges, &mut vertices, 4);
        for i in 0..25 {
            if (3..10).contains(&i) || i >= 18 {
                let x = i as f32;
                assert_eq!(geom[i].obj, i as u32);
                assert_eq!(geom[i].gn, [0., 0., -1., 0.]);
                assert_eq!(edges[i].v0, [x, 2., 3., 0.]);
                assert_eq!(vertices[i], [[x, 2., 3.], [x + 4., 2., 3.], [x, 1., 3.]]);
            } else {
                assert_eq!(geom[i].gn[3], 2.);
                assert_eq!(edges[i].e2[3], 3.);
                assert_eq!(vertices[i], xyz);
            }
        }
    }

    #[test]
    fn packed_normals_round_halfway_outward_including_exponent_carry() {
        for sign in [0u32, 0x8000_0000] {
            let half_sign = (sign >> 16) as u16;
            let half = |bits| f32_to_f16(f32::from_bits(bits | sign)) ^ half_sign;
            for (bits, expected) in [
                (0, 0),
                (0x32ff_ffff, 0),
                (0x3300_0000, 1),
                (0x387f_ffff, 1024),
                (0x477f_efff, 0x7bff),
                (0x477f_f000, 0x7c00),
                (0x7f80_0000, 0x7c00),
                (0x7fc0_0001, 0x7e00),
            ] {
                assert_eq!(half(bits), expected);
            }
            for k in 0x0400u16..0x7c00 {
                let bits = 0x3800_0000 + (u32::from(k) << 13);
                assert_eq!(half(bits), k);
                assert_eq!(half(bits + 0x0fff), k);
                assert_eq!(half(bits + 0x1000), k + 1);
            }
        }
    }

    #[test]
    fn masks_both_endpoints_and_groups_by_object() {
        let mut glass = MovingGlass::default();
        let mut old = point(0., 0., 2.);
        old.e1[0] = -0.1;
        old.e2[1] = 0.04;
        glass.include(8, [0.01, -0.02, 2.], [0.03, 0., 2.], old);
        glass.include(1, [0.7, 0., 2.], [0.72, 0., 2.], point(0.7, 0., 2.));
        glass.include(8, [0., 0., 2.], [0.1, 0., 2.], old);
        let rects = glass.project(&camera(), 800, 800).unwrap();
        // Old/new x = 380,420. Halo = 40 + 4. Old top = 392, new bottom = 404.
        assert_eq!(glass.swept.len(), 2);
        for (x, expected) in rects[0].iter().zip([336., 348., 464., 448.]) {
            assert!((x - expected).abs() < 0.001);
        }
        assert!(rects[1][0] > rects[0][2]);
    }

    #[test]
    fn full_trace_for_large_offscreen_or_ambiguous_refraction() {
        for old in [
            point(1., 0., 2.), // large swept extent
            point(0., 0., 0.),
            point(0., 0., -1.),
            point(f32::NAN, 0., 2.),
        ] {
            let mut glass = MovingGlass::default();
            glass.include(1, [0., 0., 2.], [0.01, 0., 2.], old);
            assert!(glass.project(&camera(), 800, 800).is_none());
        }
        let mut glass = MovingGlass::default();
        glass.include(0, [2.1, 0., 2.], [2.11, 0., 2.], point(2.1, 0., 2.));
        assert!(glass.project(&camera(), 800, 800).is_none());
        let mut glass = MovingGlass::default();
        for i in 0..MAX_GLASS_GUARDS {
            glass.include(i as u32, [0., 0., 2.], [0.01, 0., 2.], point(0., 0., 2.));
        }
        assert!(glass.project(&camera(), 800, 800).is_some());
        let mut lens = camera();
        lens.aperture = 0.05;
        assert!(glass.project(&lens, 800, 800).is_none());
        glass.include(20, [0., 0., 2.], [0.01, 0., 2.], point(0., 0., 2.));
        assert!(glass.project(&camera(), 800, 800).is_none());
    }

    #[test]
    fn wavefront_refine_and_prefix_share_the_allocated_batch() {
        let pixels = 320 * 180;
        // A small frame can refine all eight samples in one dispatch, even
        // with a two-sample prefix. Only active adaptive sampling caps at four.
        assert_eq!(anim_wf_batch(pixels, 2, 8, 0.), 8);
        assert_eq!(anim_wf_batch(pixels, 24, 0, 0.02), 4);
        assert_eq!(anim_wf_batch(1280 * 720, 12, 12, 0.), 1);
        for spp in 12..=128 {
            let (base, extra) = moving_glass_budget(spp).unwrap();
            let batch = anim_wf_batch(pixels, base, extra, 0.);
            let mut samples = Vec::new();
            for (offset, count) in [(0, base), (base, extra)] {
                for done in (0..count).step_by(batch as usize) {
                    let start = offset + done;
                    samples.extend(start..start + batch.min(count - done));
                }
            }
            assert!(samples.into_iter().eq(0..spp));
        }
    }

    #[test]
    fn adaptive_prefix_keeps_a_complete_sample_sequence() {
        assert_eq!(adaptive_glass_budget(24), Some((8, 16)));
        assert_eq!(adaptive_glass_budget(64), Some((32, 32)));
        for spp in 0..=129 {
            let Some((base, extra)) = adaptive_glass_budget(spp) else {
                assert!(!(12..=128).contains(&spp));
                continue;
            };
            assert!(base >= 8 && base * 3 >= spp);
            assert!(base == spp.div_ceil(2) || base.is_power_of_two());
            assert!(extra > 0 && extra <= 255);
            assert_eq!(base + extra, spp);
        }
    }

    #[test]
    fn full_spp_on_rejected_pixels_even_for_odd_budgets() {
        for spp in 12..=128 {
            let (base, extra) = moving_glass_budget(spp).unwrap();
            assert!(base >= 8 && base * 2 >= spp);
            assert!(extra > 0 && extra <= 255);
            assert_eq!(base + extra, spp);
        }
        for spp in [0, 8, 11, 129, u32::MAX] {
            assert!(moving_glass_budget(spp).is_none());
        }
    }
}
