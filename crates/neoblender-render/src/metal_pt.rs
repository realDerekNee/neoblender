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

mod beam;
#[cfg(feature = "still-metallib")]
mod offline;
mod stable;
pub(crate) mod transport;
mod volume_camera;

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

#[path = "metal_caustics.rs"]
mod caustics;

const SRC: &str = include_str!("metal_pt.metal");
const PRECOMPILED_LIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal_pt.metallib"));
/// Paths per command buffer: big enough that path regeneration keeps SIMD lanes busy, small enough that a
/// command buffer stays far below the GPU watchdog (~100 ms on the slowest showcase scene).
const PATHS_PER_DISPATCH: usize = 8_000_000;

// Bit 0 selects the masked acceleration structure. The other bits must
// distinguish all three cases in the geometry cache: both kinds of glass
// need the transmission pipeline, only solid boundaries form contact pairs.
const MASKED: u8 = 1;
const SOLID_GLASS: u8 = 2;
const THIN_SHEET: u8 = 4;

fn surface_class(masked: bool, transmission: f32, thickness: Option<f32>) -> u8 {
    let surface = if transmission <= 1e-5 {
        0
    } else if thickness == Some(0.) {
        THIN_SHEET
    } else {
        SOLID_GLASS
    };
    u8::from(masked) | surface
}

fn surface_classes(ctx: &Ctx, mats: &[MatG]) -> Vec<u8> {
    ctx.mats
        .iter()
        .zip(mats)
        .map(|(mi, m)| {
            surface_class(
                m.flags & (8192 | 131072) != 0
                    || mi.m.ray_hidden != 0
                    || mi.transparency > 0.
                    || mi.maps.as_ref().is_some_and(|a| a.has_alpha()),
                m.p1[2],
                mi.m.thickness,
            )
        })
        .collect()
}

type ContactBuffers = (Vec<(f32, [f32; 3])>, Vec<u32>);

fn paired_flags(tris: &[crate::bvh::PackedTri], classes: &[u8]) -> ContactBuffers {
    contact_update(tris, classes, false).expect("initial contact buffers")
}

// If neither snapshot has an exact partner, the flags depend only on the
// material ids. An incremental session never changes the material table.
fn contact_update(tris: &[crate::bvh::PackedTri], classes: &[u8], was_isolated: bool) -> Option<ContactBuffers> {
    let glass = |i: u32| classes[i as usize] & SOLID_GLASS != 0;
    if crate::contact_pair::isolated_dielectrics(tris, glass) {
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
    fn new(tris: &[crate::bvh::PackedTri], classes: &[u8]) -> Self {
        let mut glass_bounds: Vec<_> = tris
            .iter()
            .filter(|t| classes[t.mat_idx as usize] & SOLID_GLASS != 0)
            .map(|t| t.aabb())
            .collect();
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
        classes: &[u8],
        dirty: &[std::ops::Range<usize>],
    ) -> bool {
        if self.glass_bounds.is_empty() {
            return false;
        }
        if Self::scale(tris) != self.scale {
            return true;
        }
        let margin = self.scale * (512. * f32::EPSILON) + 1. / 65536.;
        let (glo, ghi) = self.glass_overall;
        for r in dirty {
            for i in r.clone() {
                let t = &tris[i];
                if classes[t.mat_idx as usize] & SOLID_GLASS != 0 {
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

// A noisy 2/3-sample pilot is a poor basis for both rejecting history
// and deciding where to stop tracing. In dark indirect light it can
// repeatedly clip the old estimate toward zero. Scale the pilot with the
// requested budget, including at the 7 -> 8 spp history transition.
fn history_budget(spp: u32, base_override: Option<u32>) -> (u32, u32, u32) {
    debug_assert!(spp >= 8);
    let base = base_override.unwrap_or_else(|| (spp - spp / 4).max(8)).clamp(2, spp);
    // The indirect queue stores refinement counts in the high byte.
    let refine = (spp - base).min(255);
    // At most 20% of the linear radiance entering the denoiser is old.
    // The remaining temporal smoothing happens after denoising.
    let cap = (base / 4).min(refine);
    (base, refine, cap)
}

// The final terminate_next ray must still reach emission or the world.
// Opaque paths can use both the diffuse and glossy budgets. The reference
// path has no separate glossy limit. Alpha passes have their own allowance.
#[cfg(test)]
fn wavefront_steps(max_bounce: u32, alpha: bool, transmission: bool, physics: bool) -> usize {
    let transport = crate::pathtracer::transport::Transport {
        diffuse: 4,
        glossy: 4,
        transparent: 8,
        ..Default::default()
    };
    transport.steps(max_bounce, alpha, transmission, physics)
}

#[test]
fn ray_iteration_budgets_cover_all_candidate_loops() {
    assert!(SRC.contains("constant uint BOUNCE_LIMIT = 64u;"));
    assert!(SRC.contains("constant uint QUERY_LIMIT = 4096u;"));
    assert_eq!(wavefront_steps(u32::MAX, true, true, true), 64);
    let mut lines = SRC.lines();
    let mut covered = 0;
    while let Some(line) = lines.next() {
        if line.contains(".next()") {
            assert!(lines.next().unwrap().contains("if (--left == 0u) { q.abort();"));
            covered += 1;
        }
    }
    assert_eq!(covered, 7);
    assert!(SRC.contains("if (alive && guard >= BOUNCE_LIMIT)"));
    assert!(SRC.contains("if (st.guard >= BOUNCE_LIMIT)"));
}

#[test]
fn wavefront_diffuse_and_ray_visibility_are_independent() {
    assert!(SRC.contains("#define WF_DIFFUSE_BIT (1u << 31)"));
    assert!(SRC.contains("(wbits & WF_DIFFUSE_BIT) != 0"));
    assert!(SRC.contains("(diffuse_ray ? WF_DIFFUSE_BIT : 0u)"));
    assert!(SRC.contains("(wbits >> 27) & 15u"));
    assert!(SRC.contains("((rtype & 15u) << 27)"));
    for ray in 0..16u32 {
        for diffuse in [false, true] {
            let flags = (ray << 27) | ((diffuse as u32) << 31) | ((1 << 27) - 1);
            assert_eq!((flags >> 27) & 15, ray);
            assert_eq!(flags >> 31 != 0, diffuse);
        }
    }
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

// Both wavefront dispatches index the same pool as sample * pixel_count + pixel.
// Size once for the larger pass. History can disable adaptive sampling even
// when the environment requested four-sample batches.
fn anim_wf_batch(npx: usize, pass1: u32, refine: u32, adaptive_threshold: f32) -> u32 {
    const WF_MAX_PATHS: usize = 1_310_720;
    ((WF_MAX_PATHS / npx.max(1)) as u32)
        .clamp(1, pass1.max(refine).max(1))
        .min(if adaptive_threshold > 0. { 4 } else { u32::MAX })
}

// A paced animation limits the number of Sobol samples in one submission.
// Leave the adaptive four-sample checkpoint interval intact. Changing that
// interval would change which pixels retire, even with the same seed.
fn animation_batch_limit(paced: bool, adaptive: bool, batch: u32) -> u32 {
    if paced && !adaptive {
        1
    } else {
        batch
    }
}

pub(crate) struct GpuImage {
    /// Per-pixel variance estimate for the mean of a complete adaptive still.
    pub variance: Option<Vec<f32>>,
    /// Projected radiance to add after filtering the path residual.
    pub beam: Option<Vec<[f32; 3]>>,
    /// Completed one-check volume film. Counts use the actual pilot
    /// schedule, never an estimate from the requested sample ceiling.
    pub volume_focus: Option<(u32, Vec<u16>)>,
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
    fog_box: [[f32; 4]; 2],
    volume_bounces: u32,
    medium: Medium,
    limits: [u32; 4],
    controls: [f32; 4],
    curves: [u32; 4],
    fast_gi: [f32; 4],
    packed_refine: u32,
    replay_stride_minus_one: u32,
    replay_offset: u32,
    flight_guide: u32,
    /// Transparent shader limits for production stills. Keep the Metal ABI aligned.
    transparency: [u32; 2],
    ao_factor: f32,
    strand_colors_start: u32, // One-based objinv offset. Zero means no curve lookup.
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
    // RGB transmittance on entry. w = 1 for a sheet, 0 for a solid.
    slab: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<TexMatG>() == 64);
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
struct TextureBuffers {
    pixels: Buffer,
    desc: Buffer,
    mats: Buffer,
    uv: Buffer,
    has_uv: bool,
    scene: Buffer,
}
// MatG.flags[24..=28] holds the five visibility bits. Bit 31 is a curve record.
// The low byte of TexMatG.ids1.w is independent of both and the high level-map index.
const MATERIAL_TINTED_GLOSS: u32 = 1 << 29;
const MATERIAL_NOISE_BUMP: u32 = 1 << 30;
const TEXTURE_ALPHA_GLOSS: u32 = 1 << 3;

// The fused texture path resolves roughness and metallic at the hit
// before deciding whether a captured sheet is smooth enough to pass straight.
fn captured_glass(ctx: &Ctx) -> bool {
    ctx.mats
        .iter()
        .any(|m| m.m.thickness.is_some() && m.m.transmission > 1e-5)
}

fn needs_texture_buffers(ctx: &Ctx) -> bool {
    captured_glass(ctx)
        || ctx.mats.iter().any(|m| m.maps.is_some())
        || ctx.camera_background_map.is_some()
        || ctx.raster_fog.is_some()
}

fn texture_buffers(
    dev: &ProtocolObject<dyn MTLDevice>,
    ctx: &crate::pathtracer::Ctx,
    levels: Option<&std::collections::BTreeMap<usize, crate::textures::LoadedMap>>,
    alpha_gloss: &[usize],
) -> Result<TextureBuffers, String> {
    use crate::textures::LoadedMap;
    let mut pixels = Vec::<u32>::new();
    let mut offsets = std::collections::HashMap::<String, u32>::new();
    let mut desc = Vec::<ImageDescG>::new();
    let mut add = |map: Option<&LoadedMap>| -> Result<u32, String> {
        let Some(map) = map else { return Ok(u32::MAX) };
        let offset = if let Some(&o) = offsets.get(&map.spec.path) {
            o
        } else {
            let o = u32::try_from(pixels.len()).map_err(|_| "texture atlas exceeds u32")?;
            pixels.extend(
                map.image
                    .rgba
                    .chunks_exact(4)
                    .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            );
            offsets.insert(map.spec.path.clone(), o);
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
            slab: v4(mi.m.nominal_transmittance(), f32::from(mi.m.thickness == Some(0.))),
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
        if alpha_gloss.contains(&mats.len()) {
            tm.ids1[3] |= TEXTURE_ALPHA_GLOSS;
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
    // Plain slab data, raster fog and camera backgrounds are independent
    // of the mesh UVs. Prepared exports can use UVs for procedural inputs.
    let has_uv = levels.is_some() || ctx.mats.iter().any(|m| m.maps.is_some());
    let triangles = if has_uv { &ctx.tris[..] } else { &[] };
    let uv: Vec<_> = triangles
        .iter()
        .map(|t| {
            let pair = |a: [f32; 2], b: [f32; 2]| [a[0], a[1], b[0], b[1]];
            TexTriG {
                a: pair(t.uv0, t.extra_uv[0]),
                b: pair(t.uv1, t.extra_uv[1]),
                c: pair(t.uv2, t.extra_uv[2]),
            }
        })
        .collect();
    Ok(TextureBuffers {
        pixels: buf_with(dev, &pixels).ok_or("texture pixels")?,
        desc: buf_with(dev, &desc).ok_or("texture desc")?,
        mats: buf_with(dev, &mats).ok_or("texture mats")?,
        uv: buf_with(dev, &uv).ok_or("texture uv")?,
        has_uv,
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

// The extra half of the diffuse proposal only pays off when its target
// can actually be hit. When clamping is enabled, doubling the throughput
// of the remaining cosine samples can also change the clipped integral.
fn allow_mirror_connection(clamp: [f32; 2], lights: &[LightG]) -> bool {
    clamp == [0.; 2] && lights.iter().any(|l| l.kind == 0 && l.has_spot & 4 == 0)
}

#[test]
fn still_mirror_proposal_requires_reachable_unclipped_emission() {
    let area = LightG::default();
    let invisible = LightG { has_spot: 4, ..area };
    let point = LightG { kind: 1, ..area };
    assert!(!allow_mirror_connection([0.; 2], &[invisible, point]));
    assert!(!allow_mirror_connection([5., 0.], &[area]));
    assert!(!allow_mirror_connection([0., 10.], &[area]));
    assert!(allow_mirror_connection([0.; 2], &[point, invisible, area]));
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

const _: () = assert!(std::mem::size_of::<Params>() == 688);
const _: () = assert!(std::mem::size_of::<TriG>() == 48);
const _: () = assert!(std::mem::size_of::<MatG>() == 96);
const _: () = assert!(std::mem::size_of::<LightG>() == 96);
const _: () = assert!(std::mem::size_of::<MeshL>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Medium {
    offset: u32,
    steps: u32,
    liquid_offset: u32,
    liquid: [[f32; 4]; 7],
}
impl Params {
    // The ordinary shutter owns these four padding lanes. The transport
    // survey uses a different layout and calls animation_params directly.
    fn set_shutter_optics(&mut self, end: &Camera) {
        self.right1[3] = end.half_w;
        self.up1[3] = end.half_h;
        self.eye1[3] = end.aperture;
        self.fwd1[3] = end.focus;
    }

    // Reprojection can map the centre ray, but not the old pixel footprint
    // or the old circle of confusion. A lens edit needs fresh radiance.
    fn same_optics(&self, previous: &Self) -> bool {
        self.half_w == previous.half_w
            && self.half_h == previous.half_h
            && self.aperture == previous.aperture
            && (self.aperture == 0. || self.focus == previous.focus)
    }

    /// Only local, non-nested single scattering has a static distance model.
    /// Procedural fields and all other transport use the general implementation.
    fn single_fog_mode(&self) -> u32 {
        if self.volume_bounces != 0 || self.fog_box[1][0] <= 0. || self.medium.liquid[1][3] > 0. {
            0
        } else if self.medium.steps != 0 && self.fog_box[0][3] > 0. {
            2
        } else if self.medium.steps == 0 && self.fog_box[0][3] == 0. {
            1
        } else {
            0
        }
    }
}

#[test]
fn single_scatter_specialization_excludes_other_transport() {
    let mut p = Params::default();
    assert_eq!(p.single_fog_mode(), 0);
    p.fog_box[1][0] = 1.;
    assert_eq!(p.single_fog_mode(), 1);
    p.fog_box[0][3] = 1.;
    assert_eq!(p.single_fog_mode(), 0);
    p.medium.steps = 40;
    assert_eq!(p.single_fog_mode(), 2);
    p.volume_bounces = 1;
    assert_eq!(p.single_fog_mode(), 0);
    p.volume_bounces = 0;
    p.medium.liquid[1][3] = 1.;
    assert_eq!(p.single_fog_mode(), 0);
}

fn interfaces<'a>(ctx: &'a Ctx<'_>) -> Option<&'a neoblender_ir::Interfaces> {
    ctx.fog_box.as_ref()?.liquid.as_ref()?.interfaces.as_deref()
}
// A 3D texture reuses the grid's native unorm bytes. Hardware trilinear
// filtering keeps the number of quadrature points and their positions.
fn density_texture(
    dev: &ProtocolObject<dyn MTLDevice>,
    data: &[u8],
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let [width, height, depth] = neoblender_ir::FOG_GRID;
    assert_eq!(data.len(), width * height * depth);
    let desc = MTLTextureDescriptor::new();
    desc.setTextureType(MTLTextureType::Type3D);
    desc.setPixelFormat(MTLPixelFormat::R8Unorm);
    // Fixed dimensions [160, 104, 96] fit a 3D texture on every
    // supported device. The complete, nonempty payload is checked above.
    unsafe {
        desc.setWidth(width);
        desc.setHeight(height);
        desc.setDepth(depth);
    }
    desc.setStorageMode(MTLStorageMode::Shared);
    desc.setUsage(MTLTextureUsage::ShaderRead);
    let image = dev.newTextureWithDescriptor(&desc)?;
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize { width, height, depth },
    };
    // The tightly packed X-major slice is exactly one byte per sample.
    // replaceRegion copies all bytes before returning.
    unsafe {
        image.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
            region,
            0,
            0,
            NonNull::from(&data[0]).cast(),
            width,
            width * height,
        );
    }
    Some(image)
}

fn grid_data<'a>(ctx: &'a Ctx<'_>) -> Option<&'a [u8]> {
    let b = ctx.fog_box.as_ref()?;
    (b.voxels.len() == neoblender_ir::FOG_GRID.iter().product::<usize>()).then_some(b.voxels.as_slice())
}
fn medium(ctx: &Ctx) -> Medium {
    let mut m = Medium::default();
    if let Some(b) = &ctx.fog_box {
        if grid_data(ctx).is_some() {
            m.offset = ctx.env.pixels.len() as u32;
            m.steps = b.steps.clamp(4, 64);
        }
        if let Some(mesh) = interfaces(ctx) {
            m.offset = ctx.env.pixels.len() as u32;
            m.liquid_offset = m.offset + mesh.shell.rows().len() as u32;
        }
        if let Some(l) = &b.liquid {
            m.liquid = [
                v4(l.center, l.g),
                v4(l.size.map(|x| x * 0.5), 1.),
                v4(l.shell_center, 0.),
                v4(l.shell_size.map(|x| x * 0.5), 0.),
                v4(l.scatter, 0.),
                v4(l.absorb, 0.),
                l.guide.map_or([0.; 4], |p| v4(p, l.ior)),
            ];
        }
    }
    m
}
// Put all eight U8 corners of one trilinear lookup in adjacent bytes.
// The float4 environment tail is raw storage, never used arithmetically.
// X is even so two cells fill each vector. Unused outer cells are zero.
fn pack_density(grid: &[u8], data: &mut Vec<[f32; 4]>) {
    const D: [usize; 3] = neoblender_ir::FOG_GRID;
    let [w, h, d] = D;
    assert_eq!(w % 2, 0);
    assert_eq!(grid.len(), w * h * d);
    let base = data.len();
    data.resize(base + grid.len() / 2, [0.; 4]);
    for z in 0..d - 1 {
        for y in 0..h - 1 {
            let row = (z * h + y) * w;
            for x in 0..w - 1 {
                let at = row + x;
                let cell = &mut data[base + at / 2];
                for layer in 0..2 {
                    let i = at + layer * w * h;
                    cell[2 * (x % 2) + layer] =
                        f32::from_ne_bytes([grid[i], grid[i + 1], grid[i + w], grid[i + w + 1]]);
                }
            }
        }
    }
}

#[test]
fn density_cells_keep_all_corner_bytes_in_xyz_order() {
    let [w, h, d] = neoblender_ir::FOG_GRID;
    let a: Vec<u8> = (0..w * h * d)
        .map(|i| (i + 43 * (i / w) + 17 * (i / (w * h))) as u8)
        .collect();
    let mut storage = vec![[2.; 4]; 3];
    pack_density(&a, &mut storage);
    assert_eq!(storage[2], [2.; 4]);
    for z in [0, 33, d - 2] {
        for y in [0, 1, h - 2] {
            for x in 0..w - 1 {
                let i = (z * h + y) * w + x;
                for k in 0..8 {
                    let j = i + k % 2 + (k / 2 % 2) * w + (k / 4) * w * h;
                    let bytes = storage[3 + i / 2][2 * (x % 2) + k / 4].to_ne_bytes();
                    assert_eq!(bytes[k % 4], a[j]);
                }
            }
        }
    }
}

// Keep the environment binding layout unchanged. Append densely packed cells
// after the last lat-long pixel; a changing field must never use the sky cache.
fn environment_data(ctx: &Ctx) -> Vec<[f32; 4]> {
    let mut data: Vec<_> = ctx.env.pixels.iter().map(|p| v4(*p, 0.)).collect();
    if let Some(mesh) = interfaces(ctx) {
        data.extend_from_slice(mesh.shell.rows());
        data.extend_from_slice(mesh.liquid.rows());
    } else if let Some(grid) = grid_data(ctx) {
        pack_density(grid, &mut data);
    }
    data
}
fn fog_params(ctx: &Ctx) -> [[f32; 4]; 2] {
    ctx.fog_box.as_ref().map_or([[0.; 4]; 2], |b| {
        [v4(b.center, b.smoke_scale), v4(b.size.map(|s| 0.5 * s), b.phase)]
    })
}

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
    neighbor: bool,
    flat_end: u32,
    plane_edge: u32,
    glass_floor: u32,
    glass_error: bool,
    terminal_budget: u32,
    interior: bool,
    early_span: bool,
    stable_glass: bool,
    bright_glass: bool,
    error_aware: bool,
    indices: Option<Buffer>,
    // Diagnostic readback only. Keep the device's actual index buffer private.
    index_readback: Option<Buffer>,
    half_sum: Buffer,
    active: Buffer,
    own: Buffer,
    count: Buffer,
    check: Pso,
    specular_tags: Option<Buffer>,
    dilate: Pso,
}
impl AdaptiveGpu {
    // Switch only after the last complete pilot group, for this film.
    // The packed library must already have supplied the shading pipeline.
    fn use_specular_budget(&mut self, g: &Gpu, ctrl: &Buffer, npx: usize) -> Result<(), String> {
        if self.indices.is_none() || ctrl.length() != (24 + npx) * 4 {
            return Err("invalid specular budget storage".into());
        }
        let lib = g
            .packed_lib
            .get()
            .ok_or("missing packed library")?
            .as_ref()
            .map_err(Clone::clone)?;
        self.check = g
            .specular_pso
            .get_or_init(|| {
                let f = lib
                    .newFunctionWithName(&NSString::from_str("specular_reserve"))
                    .ok_or("missing specular reserve pass")?;
                g.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| e.to_string())
            })
            .clone()?;
        self.specular_tags = Some(ctrl.clone());
        Ok(())
    }

    fn new(g: &Gpu, npx: usize, compact: bool) -> Result<Self, String> {
        Self::with_reuse(g, npx, compact, false)
    }

    fn with_reuse(g: &Gpu, npx: usize, compact: bool, reuse: bool) -> Result<Self, String> {
        // No function constants. Only the pipelines are immutable. The
        // masks, half sums and indirect indices belong to a single film.
        let build = || {
            Ok((
                g.make_plain_pso("adaptive_check")?,
                g.make_plain_pso("adaptive_dilate")?,
            ))
        };
        let (check, dilate) = if reuse {
            g.adaptive_psos.get_or_init(build).clone()?
        } else {
            build()?
        };
        let private = |bytes| {
            g.dev
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or("adaptive buffer")
        };
        Ok(Self {
            neighbor: false,
            flat_end: 0,
            plane_edge: 0,
            glass_floor: 0,
            glass_error: false,
            terminal_budget: 0,
            interior: false,
            early_span: false,
            stable_glass: false,
            bright_glass: false,
            error_aware: false,
            indices: compact.then(|| private(npx * 4)).transpose()?,
            index_readback: None,
            half_sum: private(npx * 16)?,
            own: private(npx * 4)?,
            active: buf_with(&g.dev, &vec![1u32; npx]).ok_or("adaptive mask")?,
            // [live, reverse leftmost, one past rightmost, decision flags]
            count: buf_with(&g.dev, &[0u32; 4]).ok_or("adaptive count")?,
            check,
            specular_tags: None,
            dilate,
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
        let cb = if self.index_readback.is_some() {
            let desc = MTLCommandBufferDescriptor::new();
            desc.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
            g.queue.commandBufferWithDescriptor(&desc)
        } else {
            g.queue.commandBuffer()
        }
        .ok_or("adaptive command buffer")?;
        self.encode_check(&cb, p, c, a, normals)?;
        if let (Some(dst), Some(src)) = (&self.index_readback, &self.indices) {
            let blit = cb.blitCommandEncoder().ok_or("emitter indices blit")?;
            blit.setLabel(Some(&NSString::from_str("emitter index verification")));
            // SAFETY: buffers are both npx words. The dilate pass precedes this copy.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, 0, dst, 0, src.length());
            }
            blit.endEncoding();
        }
        cb.commit();
        attempt.wait(&cb, "adaptive", (p.sample_start + p.sample_count) as usize)?;
        let n = self.active_count(p)?;
        if let Some(dst) = &self.index_readback {
            let npx = p.width as usize * p.height as usize;
            // SAFETY: completed shared buffers. Only the live prefix is defined.
            let (mask, list) = unsafe {
                (
                    std::slice::from_raw_parts(self.active.contents().as_ptr().cast::<u32>(), npx),
                    std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u32>(), n),
                )
            };
            check_emitter_indices(mask, list)?;
            eprintln!(
                "nb: verified emitter indices after {} live={n}",
                p.sample_start + p.sample_count
            );
        }
        Ok((cb, n))
    }

    fn encode_check(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        p: &Params,
        c: &Buffer,
        a: &Buffer,
        normals: &Buffer,
    ) -> Result<(), String> {
        let npx = p.width as usize * p.height as usize;
        unsafe {
            let flags = u32::from(self.early_span)
                | (u32::from(self.stable_glass) << 2)
                | (u32::from(self.bright_glass) << 3)
                | (u32::from(self.error_aware) << 4)
                | (u32::from(self.neighbor && p.sample_start + p.sample_count == 1) << 5)
                | (u32::from(self.glass_floor > 8 && p.sample_start + p.sample_count < self.glass_floor) << 6)
                | (u32::from(self.interior && p.sample_start + p.sample_count == 48) << 7)
                | (self.flat_end << 8)
                | (self.plane_edge << 16)
                | (u32::from(self.glass_error) << 20)
                | (self.terminal_budget << 21);
            // Shared storage. The previous adaptive command has completed.
            // Bright glass pixels can retire at the first decision. Keep
            // their projected extent when protecting reflected pixels at
            // the second. The adaptive mask belongs to this film only.
            let counts = self.count.contents().as_ptr().cast::<[u32; 4]>();
            let [_, left, right, _] = if self.bright_glass && p.sample_start + p.sample_count > p.adaptive_min_spp {
                counts.read()
            } else {
                [0; 4]
            };
            counts.write([0, left, right, flags]);
        }
        let enc = cb.computeCommandEncoder().ok_or("adaptive encoder")?;
        if self.index_readback.is_some() {
            enc.setLabel(Some(&NSString::from_str("emitter adaptive check")));
        }
        let bind = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>| unsafe {
            enc.setBytes_length_atIndex(
                NonNull::new(p as *const Params as *mut c_void).unwrap(),
                std::mem::size_of::<Params>(),
                0,
            );
        };
        enc.setComputePipelineState(&self.check);
        if let Some(tags) = &self.specular_tags {
            // SAFETY: retained by the film and sized for the full adaptive grid.
            unsafe { enc.setBuffer_offset_atIndex(Some(tags), 0, 8) };
        }
        bind(&enc);
        unsafe {
            for (i, b) in [c, &self.half_sum, a, &self.active, &self.own, normals, &self.count]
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
        if self.index_readback.is_some() {
            enc.setLabel(Some(&NSString::from_str("emitter adaptive dilate")));
        }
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
        Ok(())
    }

    // The caller must have waited for the command containing both encoders.
    fn active_count(&self, p: &Params) -> Result<usize, String> {
        let npx = p.width as usize * p.height as usize;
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
        Ok(n as usize)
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
    flight: OnceLock<Result<[Pso; 2], String>>,
    beam: OnceLock<Result<(Pso, Pso), String>>,
    camera: OnceLock<Result<volume_camera::Kernels, String>>,
}

// Slots with 1..=8 entries have the same ordered local MIS distribution
// as the generic path. Only wf_shade may specialize these choices. The
// environment and emissive mesh remain separate, dynamically tested cases.
const MAX_RECT_ENTRIES: u32 = 8;
#[derive(Clone, Copy, Default)]
struct ShadeSpec {
    inline_rays: bool,
    fixed_lobes: bool,
    directional: bool,
    emitters: bool,
    lobe_limit: u32,
    rect_entries: u32,
    projected: bool,
    animation_lights: u32,
}

impl ShadeSpec {
    fn for_still(fixed_lobes: bool, rect: u8, lights: &[LightG], entries: u32) -> Self {
        let eligible = matches!(rect, 1 | 2)
            && !lights.is_empty()
            && (1..=MAX_RECT_ENTRIES).contains(&entries)
            && lights.len() <= entries as usize
            && lights.iter().all(|l| l.kind == 0);
        Self {
            inline_rays: false,
            fixed_lobes,
            directional: false,
            emitters: false,
            lobe_limit: 0,
            rect_entries: if eligible { entries } else { 0 },
            projected: eligible && rect == 2,
            animation_lights: 0,
        }
    }

    fn cache_group(self) -> usize {
        if self.lobe_limit != 0 {
            debug_assert!(self.directional && !self.fixed_lobes && !self.inline_rays);
            debug_assert!(self.lobe_limit <= 3 && self.rect_entries == 0 && self.animation_lights == 0);
            debug_assert!(!self.emitters && !self.projected);
            return (self.lobe_limit - 1) as usize;
        }
        if self.directional {
            // The authored variant only uses ordinary slots and the original
            // light proposal. Keep it disjoint from reference and animation PSOs.
            debug_assert!(self.fixed_lobes && !self.inline_rays && !self.projected && self.animation_lights == 0);
            return WF_BASE_GROUPS + self.rect_entries as usize;
        }
        let layout = if self.animation_lights != 0 {
            2 * MAX_RECT_ENTRIES + self.animation_lights
        } else if self.projected {
            MAX_RECT_ENTRIES + self.rect_entries
        } else {
            self.rect_entries
        };
        let key = (self.fixed_lobes as usize) | ((layout as usize) << 1);
        key + usize::from(self.inline_rays) * WF_GROUPS
    }
}

#[test]
fn opaque_sort_covers_each_live_id_once_with_separate_reservations() {
    for bits in 0..16 {
        assert_eq!(
            sort_opaque_paths(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 == 0),
            bits == 0
        );
    }
    // Model two independent atomics with opposite SIMD group retirement
    // orders, zero-count groups, skew, and a tail shorter than the SIMD width.
    for n in [0usize, 1, 31, 32, 33, 63, 64, 65, 129, 1023] {
        for threshold in [0, 1, 37, 50, 99, 100] {
            let hit = |id: usize| (id * 61 + 7) % 100 < threshold;
            let mut q = vec![usize::MAX; n];
            for bin in 0..2 {
                let mut head = 0;
                let groups = n.div_ceil(32);
                for group in 0..groups {
                    let start = if bin == 0 { group } else { groups - 1 - group } * 32;
                    for id in start..(start + 32).min(n) {
                        if hit(id) == (bin == 0) {
                            let i = if bin == 0 { head } else { n - 1 - head };
                            assert_eq!(q[i], usize::MAX);
                            q[i] = id;
                            head += 1;
                        }
                    }
                }
            }
            assert!(q.windows(2).all(|pair| hit(pair[0]) || !hit(pair[1])));
            q.sort_unstable();
            assert!(q.into_iter().eq(0..n));
        }
    }
}

#[test]
fn small_area_light_specializations_keep_distinct_cache_slots() {
    let rect = LightG::default();
    let point = LightG { kind: 1, ..rect };
    let slot = |l: &[LightG], n| ShadeSpec::for_still(true, 1, l, n).rect_entries;
    assert_eq!(slot(&[rect, rect], 4), 4); // plus mesh and environment
    assert_eq!(slot(&[rect, point], 2), 0);
    assert_eq!(slot(&[rect, rect], 1), 0);
    assert_eq!(slot(&[], 1), 0);
    assert_eq!(slot(&[rect], MAX_RECT_ENTRIES + 1), 0);
    assert_eq!(ShadeSpec::for_still(true, 0, &[rect], 1).rect_entries, 0);
    for n in 0..=MAX_RECT_ENTRIES {
        for fixed in [false, true] {
            let spec = ShadeSpec::for_still(fixed, 1, &[rect], n);
            assert_eq!(spec.cache_group(), n as usize * 2 + usize::from(fixed));
            let second = ShadeSpec::for_still(fixed, 2, &[rect], n);
            assert_eq!(second.projected, n > 0);
            assert_eq!(
                second.cache_group(),
                spec.cache_group() + if n == 0 { 0 } else { 2 * MAX_RECT_ENTRIES as usize }
            );
            for m in [0, 3, 255] {
                let generic = ShadeSpec::for_still(fixed, m, &[rect], n);
                assert_eq!(generic.cache_group(), usize::from(fixed));
            }
            assert!(!ShadeSpec::for_still(fixed, 2, &[point], n).projected);
        }
    }
}

#[test]
fn projected_rectangles_preserve_support_and_mis_energy() {
    // Reference quadrature over the same discrete proposal as
    // projected_emitter. Condition on arbitrary visibility, emitter
    // integrals and BSDF pdf. Neither pass may assume the other visible.
    let mut state = 0x151c6df5u32;
    let mut uniform = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as f64 / u32::MAX as f64
    };
    for n in 1..=MAX_RECT_ENTRIES as usize {
        for case in 0..1024 {
            let mut w = [0.; 8];
            let mut projected = [0.; 8];
            for i in 0..n {
                if i == 0 || uniform() > 0.25 {
                    w[i] = 10f64.powf(uniform() * 10. - 5.);
                    projected[i] = w[i]
                        * if case % 8 == 0 {
                            0.
                        } else {
                            (2. * uniform() - 1.).max(0.)
                        };
                }
            }
            let mass: f64 = w.iter().sum();
            let projected_mass: f64 = projected.iter().sum();
            let floor = 0.02 / w.iter().filter(|&&x| x > 0.).count() as f64;
            let (mut norm, mut reference, mut expected) = (0., 0., 0.);
            for i in 0..n {
                if w[i] == 0. {
                    continue;
                }
                let p = 0.98 * w[i] / mass + floor;
                let projected = if projected_mass > 0. {
                    0.98 * projected[i] / projected_mass + floor
                } else {
                    p
                };
                let q = 0.25 * p + 0.75 * projected;
                assert!(q > 0. && p / q <= 4.);
                norm += q;
                let bsdf = uniform();
                let f = if uniform() > 0.5 { uniform() } else { 0. };
                let mis = p * p / (p * p + bsdf * bsdf);
                reference += f;
                expected += q * (p / q) * f * mis / p + f * (1. - mis);
            }
            assert!((norm - 1.).abs() < 1e-12);
            assert!((expected - reference).abs() < 1e-12);
        }
    }
}

// Same compute functions as the ordinary opaque path. All four
// stages use wf_shade's binding layout throughout a bounce loop.
struct BoundPsos {
    prepare: Pso,
    hit: Pso,
    visibility: Pso,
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

// Nonzero keeps the precision path. Only bit zero opts into core's
// emitter-first fog estimator. A change of scene units must not select it.
fn hit_modes(core: bool, source_query: bool) -> u32 {
    u32::from(core) | (u32::from(source_query) << 1)
}

#[test]
fn geometry_precision_does_not_select_a_volume_estimator() {
    for core in [false, true] {
        for scale in [1., 16., 1000.] {
            let source = needs_source_query([0., -scale, 0.]);
            let modes = hit_modes(core, source);
            assert_eq!(modes != 0, core || source);
            assert_eq!(modes & 1 != 0, core);
        }
    }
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
// Record the equivalence classes in actual AS order, per opacity class.
struct RefitTopology {
    first: [Vec<u32>; 2],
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
        Some(Self { first })
    }

    fn permits(&self, verts: &[Vec<f32>; 2]) -> bool {
        self.first.iter().zip(verts).all(|(class, xyz)| {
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

struct SceneGpuCache {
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
    key: u128,
    material_key: u128,
    b_mats: Buffer,
    b_objinv: Buffer,
    b_lights: Buffer,
    b_sel_cdf: Buffer,
    b_sel_pdf: Buffer,
    b_meshl: Buffer,
    b_mesh_alias: Buffer,
    b_t2m: Buffer,
}

pub(crate) fn fnv1a_128(parts: &[&[u8]]) -> u128 {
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

/// Hash independent blocks in index order. Light edits still verify the
/// geometry contents, even if a mutable mesh keeps the same allocation.
fn geometry_key(tris: &[crate::bvh::PackedTri], classes: &[u8], core: bool) -> u128 {
    use rayon::prelude::*;
    let data = slice_bytes(tris);
    if !core || data.len() < 1024 * 1024 {
        return fnv1a_128(&[data, classes]);
    }
    let chunks: Vec<u128> = data.par_chunks(256 * 1024).map(|block| fnv1a_128(&[block])).collect();
    fnv1a_128(&[b"geometry-blocks-v1", slice_bytes(&chunks), classes])
}

// Specialize the short selection loop only for small animation light sets.
// Slot zero retains the run-time count and the complete large-panel MIS path.
const FIXED_LIGHTS: usize = 4;
const RIG_FOG: u32 = 4;
const WF_BASE_GROUPS: usize = 2 * (1 + 2 * MAX_RECT_ENTRIES as usize + FIXED_LIGHTS);
const WF_GROUPS: usize = WF_BASE_GROUPS + 1 + MAX_RECT_ENTRIES as usize;
// Six scene bits, two transport bits and two fog bits per shade layout.
const WF_VARIANTS: usize = WF_GROUPS << 10;
type WfSlots = Box<[OnceLock<Result<WfSpecPsos, String>>]>;

fn fixed_light_count(n: u32) -> u32 {
    if n as usize <= FIXED_LIGHTS {
        n
    } else {
        0
    }
}

struct Gpu {
    // Opt-in, single-pixel path audit. The regular metallib contains no logging instructions.
    path_log: Option<std::path::PathBuf>,
    dev: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    animation_queue: OnceLock<Result<Retained<ProtocolObject<dyn MTLCommandQueue>>, String>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    // Match the original device's transport definitions even when a later
    // render first requests an optional wavefront shading pipeline.
    shader_defines: String,
    safe_math: bool,
    still_lib: OnceLock<Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>>,
    packed_lib: OnceLock<Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>>,
    /// Lazy fused pipelines keyed by all function constants, including prepared path features.
    psos: Box<[OnceLock<Result<Pso, String>>]>,
    uniform_psos: [OnceLock<Result<Pso, String>>; 16],
    node_lib: OnceLock<Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>>,
    node_psos: OnceLock<Box<[OnceLock<Result<Pso, String>>]>>,
    /// Wavefront unspecialized helper pipelines.
    wf_common: OnceLock<Result<WfCommonPsos, String>>,
    adaptive_psos: OnceLock<Result<(Pso, Pso), String>>,
    specular_pso: OnceLock<Result<Pso, String>>,
    opaque_bound: OnceLock<Result<BoundPsos, String>>,
    /// Auxiliary coherent ideal-specular guide pass, with/without alpha transparency.
    guide_psos: [OnceLock<Result<Pso, String>>; 2],
    compact_guide_psos: [OnceLock<Result<Pso, String>>; 2],
    mark_guide_psos: [OnceLock<Result<Pso, String>>; 2],
    prep_guide_pso: OnceLock<Result<Pso, String>>,
    stable_pso: OnceLock<Result<Pso, String>>,
    history_init_pso: OnceLock<Result<Pso, String>>,
    history_merge_psos: [OnceLock<Result<Pso, String>>; 2],
    history_apply_pso: OnceLock<Result<Pso, String>>,
    history_update_pso: OnceLock<Result<Pso, String>>,
    render_refine_psos: [OnceLock<Result<Pso, String>>; 32],
    guide_random: Buffer,
    /// Wavefront specialized `(intersect, shade, shadow)` pipelines.
    wf_spec: WfSlots,
    /// Keep the normal pipeline indices and allocation unchanged for all other scenes.
    wf_emitters: OnceLock<WfSlots>,
    /// Two packed layouts. Don't allocate new slots for ordinary materials.
    wf_packed: OnceLock<WfSlots>,
    wf_rig: [OnceLock<WfSlots>; 3],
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
            ShadeSpec::default(),
            false,
            false,
            0,
        )
    }

    // Use the checked graph interpreter already shared with the instanced
    // backend. Only node exports and legacy hair use this library.
    fn node_pso(&self, flags: [bool; 9]) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        let lib = self.node_lib.get_or_init(|| {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(if neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some() {
                MTLMathMode::Safe
            } else {
                MTLMathMode::Fast
            });
            let src = format!(
                "#define NB_NODES 1\n#define NB_PREPARED_GRAPH 1\n#define NB_REF {}\n#define NB_UNCLAMPED {}\n#define NB_RECIPROCAL {}\n#define NB_BLUR {}\n{}",
                u8::from(crate::pathtracer::physics_reference()),
                u8::from(crate::pathtracer::physics_unclamped()),
                u8::from(crate::pathtracer::reciprocal_bsdf()),
                u8::from(crate::pathtracer::filter_glossy()),
                include_str!("huge/base.metal").replace("// NB_NODE_LIBRARY", include_str!("material_nodes.metal"))
            );
            self.dev.newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
                .map_err(|e| format!("Metal graph compile: {}", e.localizedDescription()))
        }).as_ref().map_err(Clone::clone)?;
        let key = flags
            .iter()
            .enumerate()
            .fold(0usize, |k, (i, &b)| k | ((b as usize) << i));
        let psos = self
            .node_psos
            .get_or_init(|| (0..512).map(|_| OnceLock::new()).collect());
        psos[key]
            .get_or_init(|| {
                let fc = MTLFunctionConstantValues::new();
                unsafe {
                    for (i, value) in flags.iter().chain([false].iter()).enumerate() {
                        fc.setConstantValue_type_atIndex(NonNull::from(value).cast(), MTLDataType::Bool, i);
                    }
                    fc.setConstantValue_type_atIndex(NonNull::from(&0u32).cast(), MTLDataType::UInt, 10);
                }
                let f = lib
                    .newFunctionWithName_constantValues_error(&NSString::from_str("render"), &fc)
                    .map_err(|e| format!("Metal graph specialization: {}", e.localizedDescription()))?;
                self.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| format!("Metal graph pipeline: {}", e.localizedDescription()))
            })
            .as_deref()
            .map_err(Clone::clone)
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
        shade: ShadeSpec,
        transport: bool,
        mesh_volume: bool,
        path_features: u32,
    ) -> Result<Pso, String> {
        self.specialize(
            name,
            has_transparent,
            has_volume,
            has_transmission,
            textured,
            raster,
            adaptive,
            lightmix,
            grid,
            source_query,
            shade,
            transport,
            mesh_volume,
            path_features,
            0,
            0,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn specialize(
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
        shade: ShadeSpec,
        transport: bool,
        mesh_volume: bool,
        path_features: u32,
        mask: u32,
        fog_mode: u32,
    ) -> Result<Pso, String> {
        let extras = name == "wf_shade" && (shade.directional || shade.emitters || shade.lobe_limit != 0);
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
            fc.setConstantValue_type_atIndex(
                NonNull::new(&shade.fixed_lobes as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                9,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&shade.rect_entries as *const u32 as *mut c_void).unwrap(),
                MTLDataType::UInt,
                10,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&shade.projected as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                12,
            );
            fc.setConstantValue_type_atIndex(NonNull::from(&transport).cast(), MTLDataType::Bool, 15);
            fc.setConstantValue_type_atIndex(
                NonNull::new(&mesh_volume as *const bool as *mut c_void).unwrap(),
                MTLDataType::Bool,
                11,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::new(&path_features as *const u32 as *mut c_void).unwrap(),
                MTLDataType::UInt,
                13,
            );
            fc.setConstantValue_type_atIndex(NonNull::from(&mask).cast(), MTLDataType::UInt, 14);
            fc.setConstantValue_type_atIndex(NonNull::from(&shade.animation_lights).cast(), MTLDataType::UInt, 16);
            if inline_mode() != 0 {
                fc.setConstantValue_type_atIndex(
                    NonNull::new(&shade.inline_rays as *const bool as *mut c_void).unwrap(),
                    MTLDataType::Bool,
                    17,
                );
            }
            fc.setConstantValue_type_atIndex(NonNull::from(&fog_mode).cast(), MTLDataType::UInt, 18);
            if extras {
                fc.setConstantValue_type_atIndex(NonNull::from(&shade.directional).cast(), MTLDataType::Bool, 19);
                fc.setConstantValue_type_atIndex(NonNull::from(&shade.emitters).cast(), MTLDataType::Bool, 20);
                if shade.lobe_limit != 0 {
                    fc.setConstantValue_type_atIndex(NonNull::from(&shade.lobe_limit).cast(), MTLDataType::UInt, 21);
                    // Like the packed shader library, the selection lives for the
                    // process lifetime. Never change semantics under a cached PSO.
                    static BUMP: OnceLock<bool> = OnceLock::new();
                    if !has_transmission
                        && *BUMP
                            .get_or_init(|| neoblender_ir::envvar::var("STILL_BUMP_VISIBILITY").as_deref() == Ok("1"))
                    {
                        fc.setConstantValue_type_atIndex(NonNull::from(&true).cast(), MTLDataType::Bool, 22);
                    }
                }
            }
        }
        // Setting a function constant to false still changes generic shader
        // compilation. Don't compile the optional code or bind its slots there.
        let lib = if extras {
            let (slot, packed) = if shade.lobe_limit == 0 {
                (&self.still_lib, "")
            } else {
                // Only the proven packed pipeline can see the diffuse shortcut.
                let setting = neoblender_ir::envvar::var("STILL_SIMPLE_DIFFUSE");
                let flags = packed_still_flags(setting.as_deref().ok());
                (&self.packed_lib, flags)
            };
            slot.get_or_init(|| {
                #[cfg(feature = "still-metallib")]
                if let Some(lib) = offline::load(&self.dev, &self.shader_defines, self.safe_math, Some(packed)) {
                    return Ok(lib);
                }
                let src = format!("{}#define NB_STILL_EXTRAS 1\n{packed}{SRC}", self.shader_defines);
                compile_still_library(&self.dev, &src, self.safe_math)
            })
            .as_ref()
            .map_err(Clone::clone)?
        } else {
            &self.lib
        };
        let func = lib
            .newFunctionWithName_constantValues_error(&NSString::from_str(name), &fc)
            .map_err(|e| format!("Metal function {name} specialize failed: {}", e.localizedDescription()))?;
        self.dev
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| format!("Metal pipeline {name} failed: {}", e.localizedDescription()))
    }

    fn make_plain_pso(&self, name: &str) -> Result<Pso, String> {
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
        mesh_volume: bool,
        path_features: u32,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        let idx = (has_transparent as usize)
            | ((has_volume as usize) << 1)
            | ((has_transmission as usize) << 2)
            | ((textured as usize) << 3)
            | ((raster as usize) << 4)
            | ((adaptive as usize) << 5)
            | ((lightmix as usize) << 6)
            | ((grid as usize) << 7)
            | ((source_query as usize) << 8)
            | ((mesh_volume as usize) << 9)
            | ((path_features as usize) << 10);
        self.psos[idx]
            .get_or_init(|| {
                self.make_spec_pso_features(
                    "render",
                    has_transparent,
                    has_volume,
                    has_transmission,
                    textured,
                    raster,
                    adaptive,
                    lightmix,
                    grid,
                    source_query,
                    ShadeSpec::default(),
                    false,
                    mesh_volume,
                    path_features,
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
        mesh_volume: bool,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        let idx = (has_transparent as usize)
            | ((has_volume as usize) << 1)
            | ((has_transmission as usize) << 2)
            | ((raster as usize) << 3)
            | ((mesh_volume as usize) << 4);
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
                    ShadeSpec::default(),
                    false,
                    mesh_volume,
                    0,
                )
            })
            .as_deref()
            .map_err(|e| e.clone())
    }

    // This cache has one key: no transmission, transparency, volume,
    // raster, grids, sorting, source rejection, or in-shader traversal.
    fn opaque_bindings(&self) -> Result<&BoundPsos, String> {
        self.opaque_bound
            .get_or_init(|| {
                let spec = |entry| {
                    self.make_spec_pso_features(
                        entry,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        ShadeSpec::default(),
                        false,
                        false,
                        0,
                    )
                };
                Ok(BoundPsos {
                    prepare: self.make_plain_pso("wf_prep_step_bound")?,
                    hit: spec("wf_intersect_bound")?,
                    visibility: spec("wf_shadow_bound")?,
                })
            })
            .as_ref()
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
                    flight: OnceLock::new(),
                    beam: OnceLock::new(),
                    camera: OnceLock::new(),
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
        shade: ShadeSpec,
        transport: bool,
        mesh_volume: bool,
        fog_mode: u32,
    ) -> Result<&WfSpecPsos, String> {
        let variant = fog_mode;
        if variant > RIG_FOG {
            return Err("unrecognized wavefront fog mode".into());
        }
        let fog_mode = variant & 3;
        let idx = (has_transparent as usize)
            | ((has_volume as usize) << 1)
            | ((has_transmission as usize) << 2)
            | ((raster as usize) << 3)
            | ((grid as usize) << 4)
            | ((source_query as usize) << 5)
            | (((((shade.cache_group() << 2) | fog_mode as usize) << 2)
                | ((mesh_volume as usize) << 1)
                | transport as usize)
                << 6);
        let slots = if variant == RIG_FOG {
            // Different shader even when its density field is homogeneous.
            let (bank, n) = if shade.lobe_limit != 0 {
                (2, 3 << 10)
            } else {
                (usize::from(shade.emitters), self.wf_spec.len())
            };
            self.wf_rig[bank].get_or_init(|| (0..n).map(|_| OnceLock::new()).collect())
        } else if shade.lobe_limit != 0 {
            debug_assert!(shade.lobe_limit <= 3 && (!has_transmission || shade.lobe_limit <= 2));
            self.wf_packed
                .get_or_init(|| (0..(3 << 10)).map(|_| OnceLock::new()).collect())
        } else if shade.emitters {
            self.wf_emitters
                .get_or_init(|| (0..self.wf_spec.len()).map(|_| OnceLock::new()).collect())
        } else {
            &self.wf_spec
        };
        slots[idx]
            .get_or_init(|| {
                let specialize = |name| {
                    self.specialize(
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
                        ShadeSpec::default(),
                        false,
                        mesh_volume,
                        0,
                        0,
                        variant,
                    )
                };
                Ok(WfSpecPsos {
                    intersect: specialize("wf_intersect")?,
                    intersect_exact: specialize("wf_intersect_exact")?,
                    shade: self.specialize(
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
                        shade,
                        transport,
                        mesh_volume,
                        0,
                        0,
                        variant,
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

pub(crate) fn buf_with<T: Copy>(dev: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Option<Buffer> {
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

/// Process-wide opt-out for shared displays and offline validation. Like the
/// device and denoiser caches, this is fixed at first use.
pub(crate) fn disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| neoblender_ir::envvar::var("DISABLE_METAL").as_deref() == Ok("1"))
}

/// `MTLCreateSystemDefaultDevice()`, with Metal (and the Foundation classes the bindings use) loaded here on first
/// GPU use instead of being linked: the `hb` binary is linked with `-dead_strip_dylibs`, so CLI calls that never
/// touch the GPU don't load Metal/Foundation/CoreFoundation at process start (~0.6 ms of every call on an M6).
pub(crate) fn system_default_device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    if disabled() {
        return None;
    }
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

#[allow(clippy::const_is_empty)] // Build script emits an empty sentinel when the Metal CLI is unavailable.
fn load_precompiled_library(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
    if crate::pathtracer::source().is_some() || material_specialization() || curve_specialization()
        || crate::pathtracer::physics_reference() || !crate::pathtracer::reciprocal_bsdf()
        || !crate::pathtracer::filter_glossy() || crate::pathtracer::physics_unclamped()
        // Match the defaults baked into metal_pt.metal.
        || !layer_mean_enabled() || fixed_reference_enabled()
        || PRECOMPILED_LIB.is_empty()
        || neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some()
        || neoblender_ir::envvar::var_os("CLAMP_VALUE").is_some()
        || neoblender_ir::envvar::var_os("FILTER_VALUE").is_some()
        || inline_mode()!=0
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

fn generic_still_source(defines: &str) -> String {
    const RANGES: &[(usize, usize)] = include!(concat!(env!("OUT_DIR"), "/still_ranges.rs"));
    let mut src = String::with_capacity(defines.len() + SRC.len());
    src.push_str(defines);
    for &(start, end) in RANGES {
        src.push_str(&SRC[start..end]);
    }
    src
}

#[test]
fn generic_runtime_and_offline_metal_receive_the_same_source() {
    let body = include_str!(concat!(env!("OUT_DIR"), "/metal_pt.metal"));
    let flags = "#define NB_REF 0\n";
    assert_eq!(generic_still_source(flags).strip_prefix(flags), Some(body));
    for name in [
        "NB_STILL_EXTRAS",
        "NB_PACKED_LOBES",
        "FC_WF_DIRECTIONAL",
        "FC_WF_EMITTERS",
        "FC_WF_LOBE_LIMIT",
    ] {
        assert!(SRC.contains(name) && !body.contains(name), "{name}");
    }
    assert!(!body.contains("WF_BUMP_VISIBILITY") && !body.contains("set_bump_reference"));
}

fn still_metallib_enabled() -> bool {
    neoblender_ir::envvar::var("STILL_METALLIB").as_deref() != Ok("0")
}

fn packed_still_flags(setting: Option<&str>) -> &'static str {
    match setting {
        None | Some("1") => "#define NB_PACKED_LOBES 1\n#define NB_STILL_SIMPLE_DIFFUSE 1\n",
        _ => "#define NB_PACKED_LOBES 1\n",
    }
}

#[test]
fn packed_still_diffuse_defaults_on_and_can_be_disabled() {
    assert_eq!(packed_still_flags(None), packed_still_flags(Some("1")));
    assert!(packed_still_flags(None).contains("NB_STILL_SIMPLE_DIFFUSE"));
    for value in ["0", "", "unknown"] {
        assert_eq!(packed_still_flags(Some(value)), "#define NB_PACKED_LOBES 1\n");
    }
}

fn compile_still_library(
    dev: &ProtocolObject<dyn MTLDevice>,
    src: &str,
    safe_math: bool,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
    let opts = MTLCompileOptions::new();
    opts.setMathMode(if safe_math {
        MTLMathMode::Safe
    } else {
        MTLMathMode::Fast
    });
    let start = std::time::Instant::now();
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
        .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?;
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!("hb: metal library {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
    }
    Ok(lib)
}

fn init() -> Result<Gpu, String> {
    let dev = system_default_device().ok_or("no Metal device")?;
    if !dev.supportsRaytracing() {
        return Err(format!("{} has no ray-tracing support", dev.name()));
    }
    let path_log = std::env::var_os("NB_STILL_PATHS").map(std::path::PathBuf::from);
    let stage = std::env::var("NB_STILL_STAGE_PROBE").ok();
    let safe_math = neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some();
    // Capture settings for lazy libraries even when the base library came
    // from a precompiled metallib. Don't read a later scene's environment.
    let shader_defines = {
        // A scene's pinned clamp / glossy filter values (render_settings) replace the shader's built-in constants.
        let pinned = format!(
            "{}{}",
            neoblender_ir::envvar::var_os("CLAMP_VALUE").map_or(String::new(), |_| format!(
                "#define NB_CLAMP_VALUE {:?}f\n",
                crate::pathtracer::clamp_value()
            )),
            neoblender_ir::envvar::var_os("FILTER_VALUE").map_or(String::new(), |_| format!(
                "#define NB_FILTER_VALUE {:?}f\n",
                crate::pathtracer::filter_value()
            )),
        );
        let pinned = if crate::pathtracer::source().is_some() {
            String::new()
        } else {
            pinned
        };
        let mut src = format!(
            "#define NB_REF {}\n#define NB_UNCLAMPED {}\n#define NB_RECIPROCAL {}\n#define NB_BLUR {}\n#define NB_LAYER_MEAN {}\n#define NB_FIXED_REF {}\n#define NB_MATERIALS {}\n#define NB_CURVES {}\n#define NB_INLINE_OPAQUE {}\n#define NB_GLASS_WALK {}\n#define NB_GLOSSY_LIMIT {}u\n#define NB_FLIGHT_PILOT {}u\n#define NB_MESH_FLIGHT_PILOT {}u\n{pinned}",
            u8::from(crate::pathtracer::physics_reference()),
            u8::from(crate::pathtracer::physics_unclamped()),
            u8::from(crate::pathtracer::reciprocal_bsdf()),
            u8::from(crate::pathtracer::filter_glossy()),
            u8::from(layer_mean_enabled()),
            u8::from(fixed_reference_enabled()),
            u8::from(material_specialization()),
            u8::from(curve_specialization()),
            inline_mode(),
            glass_walk(),
            4u32,
            crate::pathtracer::volume_pilot_samples(false),
            crate::pathtracer::volume_pilot_samples(true),
        );
        if let Some(profile) = crate::pathtracer::source() {
            src.insert_str(0, &profile.definitions());
        }
        if path_log.is_some() {
            src.insert_str(0, "#define NB_PATH_LOG 1\n");
        }
        // Nested cost probes apply only to prepared stills. The normal
        // compiled program contains no diagnostic branches or counters.
        if let Some(stage) = stage.as_deref() {
            let flags = match stage {
                "histogram" => "#define NB_STAGE_HIST 1\n",
                "hit" => "#define NB_STAGE_HIT 1\n",
                "primary" => "#define NB_STAGE_PRIMARY 1\n#define NB_STAGE_NO_SHADOW 1\n",
                "paths" => "#define NB_STAGE_NO_SHADOW 1\n",
                _ => return Err("unknown NB_STILL_STAGE_PROBE".into()),
            };
            eprintln!("nb: diagnostic stage={stage}");
            src.insert_str(0, flags);
        }
        src
    };
    let prebuilt = || {
        // Force both the legacy and exact-preamble loaders off for the
        // untimed source witness, preserving the shader and math mode.
        if !still_metallib_enabled() {
            return None;
        }
        #[cfg(feature = "still-metallib")]
        if let Some(lib) = offline::load(&dev, &shader_defines, safe_math, None) {
            return Some(lib);
        }
        load_precompiled_library(&dev)
    };
    let lib = if let Some(lib) = (path_log.is_none() && stage.is_none()).then(prebuilt).flatten() {
        lib
    } else {
        compile_still_library(&dev, &generic_still_source(&shader_defines), safe_math)?
    };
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
        path_log,
        dev,
        queue,
        animation_queue: OnceLock::new(),
        lib,
        shader_defines,
        safe_math,
        still_lib: OnceLock::new(),
        packed_lib: OnceLock::new(),
        // Three prepared-only shader features. Allocate lazy slots off the stack.
        psos: (0..(1024 * 8)).map(|_| OnceLock::new()).collect(),
        uniform_psos: std::array::from_fn(|_| OnceLock::new()),
        node_lib: OnceLock::new(),
        node_psos: OnceLock::new(),
        wf_common: OnceLock::new(),
        adaptive_psos: OnceLock::new(),
        specular_pso: OnceLock::new(),
        opaque_bound: OnceLock::new(),
        guide_psos: [OnceLock::new(), OnceLock::new()],
        compact_guide_psos: [OnceLock::new(), OnceLock::new()],
        mark_guide_psos: [OnceLock::new(), OnceLock::new()],
        prep_guide_pso: OnceLock::new(),
        stable_pso: OnceLock::new(),
        history_init_pso: OnceLock::new(),
        history_merge_psos: [OnceLock::new(), OnceLock::new()],
        history_apply_pso: OnceLock::new(),
        history_update_pso: OnceLock::new(),
        render_refine_psos: std::array::from_fn(|_| OnceLock::new()),
        guide_random,
        wf_spec: (0..(WF_VARIANTS * if inline_mode() == 0 { 1 } else { 2 }))
            .map(|_| OnceLock::new())
            .collect(),
        wf_emitters: OnceLock::new(),
        wf_packed: OnceLock::new(),
        wf_rig: Default::default(),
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

// Worst case, every pixel wants all eight specular samples. Bound both
// marking and tracing, independently of alpha coverage and of film width.
const GUIDE_PIXELS: u32 = 32_768;
// Limit camera/lens samples AND dispatched SIMD lanes. Each guide sample
// can itself visit up to 32 states in the Fresnel/alpha branch stack.
const GUIDE_WORK: u32 = 65_536;

fn guide_limit(bounded: bool, samples: u32, lanes: u32) -> u32 {
    if bounded {
        GUIDE_PIXELS.min(GUIDE_WORK / samples.max(lanes).max(1))
    } else {
        GUIDE_PIXELS
    }
}

#[derive(Clone, Copy, Debug)]
struct GuideTile {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

#[test]
fn reducing_guide_work_partway_through_a_window_never_revisits_pixels() {
    let (width, height) = (37, 29);
    let mut seen = vec![false; (width * height) as usize];
    let mut cursor = [0, 0];
    let mut index = 0usize;
    loop {
        let limit = [160, 75, 32, 16, 8, 4][index.min(5)];
        let Some(tile) = next_guide_tile(width, height, &mut cursor, limit) else {
            break;
        };
        assert!(tile.w * tile.h <= limit);
        for y in tile.y..tile.y + tile.h {
            for x in tile.x..tile.x + tile.w {
                assert!(!std::mem::replace(&mut seen[(y * width + x) as usize], true));
            }
        }
        index += 1;
    }
    assert!(seen.into_iter().all(|hit| hit));
}

fn next_guide_tile(width: u32, height: u32, cursor: &mut [u32; 2], limit: u32) -> Option<GuideTile> {
    let [x, y] = *cursor;
    if width == 0 || y >= height {
        return None;
    }
    let w = (width - x).min(limit);
    let h = if x == 0 && w == width {
        (limit / width).min(height - y)
    } else {
        1
    };
    *cursor = if x + w == width { [0, y + h] } else { [x + w, y] };
    Some(GuideTile { x, y, w, h })
}

fn guide_tiles(width: u32, height: u32, limit: u32) -> impl Iterator<Item = GuideTile> {
    let mut cursor = [0, 0];
    std::iter::from_fn(move || next_guide_tile(width, height, &mut cursor, limit))
}

#[test]
fn guide_tiles_partition_windows_with_a_fixed_ray_cap() {
    for (w, h) in [
        (0, 0),
        (1, 1),
        (1, 65539),
        (341, 199),
        (1280, 720),
        (3840, 2160),
        (32769, 3),
        (8191, 17),
    ] {
        let mut seen = vec![false; w as usize * h as usize];
        for t in guide_tiles(w, h, GUIDE_PIXELS) {
            assert!(t.w * t.h > 0 && t.w * t.h * 8 <= 262_144 && t.x + t.w <= w && t.y + t.h <= h);
            for y in t.y..t.y + t.h {
                for x in t.x..t.x + t.w {
                    assert!(!std::mem::replace(&mut seen[(y * w + x) as usize], true));
                }
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }
    assert_eq!(guide_tiles(1280, 720, GUIDE_PIXELS).count(), 29);
}

// The direct kernel computes the same center hit and guide samples without
// a shared work list or an indirect dispatch. Keep it as the default for
// every frame. Missing guide tiles have occurred with compact dispatch, even
// when radiance matched exactly. Its packed indices also reserve bit 31.
fn compact_guide_lanes(setting: Option<&str>, width: u32, height: u32) -> u32 {
    if u64::from(width) * u64::from(height) > 1 << 31 {
        return 0;
    }
    setting
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|lanes| lanes.is_power_of_two() && *lanes <= 32)
        .unwrap_or_default()
}

#[test]
fn compact_guides_require_explicit_subgroups_and_representable_indices() {
    for setting in [None, Some("0"), Some(""), Some("3"), Some("64"), Some("auto")] {
        assert_eq!(compact_guide_lanes(setting, 320, 192), 0);
    }
    for lanes in [1, 2, 4, 8, 16, 32] {
        let arg = lanes.to_string();
        assert_eq!(compact_guide_lanes(Some(&arg), 321, 181), lanes);
        assert_eq!(compact_guide_lanes(Some(&arg), 65536, 32768), lanes);
        assert_eq!(compact_guide_lanes(Some(&arg), 65536, 32769), 0);
    }
}

#[test]
fn bounded_guide_tiles_cover_every_lane_once() {
    for samples in [1, 2, 3, 4, 8] {
        for lanes in [0, 1, 2, 4, 8, 16, 32] {
            let limit = guide_limit(true, samples, lanes);
            assert_eq!(guide_limit(false, samples, lanes), GUIDE_PIXELS);
            for (w, h) in [(0, 9), (3, 0), (1, 32769), (257, 259), (1280, 720), (65539, 5)] {
                let mut cursor = 0;
                for t in guide_tiles(w, h, limit) {
                    assert_eq!(t.y * w + t.x, cursor);
                    assert!(t.w > 0 && t.h > 0 && t.w + t.x <= w && t.y + t.h <= h);
                    assert!(t.w == w || t.h == 1);
                    let n = t.w * t.h;
                    assert!(n <= limit && n * samples <= GUIDE_WORK);
                    assert!((n * lanes).div_ceil(128) * 128 <= GUIDE_WORK);
                    cursor += n;
                }
                assert_eq!(cursor, w * h);
            }
        }
    }
}

#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_bounded_guide_drains_and_never_replays() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        for core in [false, true] {
            for keep in [false, true] {
                let mut attempts = 0;
                let mut submitted = 0;
                let result = crate::metal_still::run(core, 0, |a| {
                    attempts += 1;
                    let mut passes = Passes::new(a, keep, false, false);
                    // Real Metal completion, simulated host error. Never submit
                    // invalid GPU work to exercise the non-replay path.
                    let scratch = buf_with(&g.dev, &[0u32; 4]).unwrap();
                    for tile in 0..4 {
                        let cb = g.queue.commandBuffer().unwrap();
                        let blit = cb.blitCommandEncoder().unwrap();
                        blit.fillBuffer_range_value(&scratch, objc2_foundation::NSRange::new(0, 16), 0);
                        blit.endEncoding();
                        if tile == 2 {
                            crate::metal_still::fail_next_traces(1);
                        }
                        passes.before_commit();
                        cb.commit();
                        submitted += 1;
                        passes.submitted_guide(cb.clone(), 1)?;
                        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                        assert_eq!(passes.commands.len(), if keep { tile + 1 } else { 0 });
                    }
                    Ok(())
                });
                assert!(result
                    .unwrap_err()
                    .contains("injected test failure after trace command 3"));
                assert_eq!((attempts, submitted), (1, 3));
            }
        }
    });
}

struct GuidePass {
    mode: u32,
    samples: u32,
    lanes: u32,
    limit: u32,
    bounded: bool,
    // Exclusive to this film, retained up to the last tile's completion.
    scratch: Option<(Buffer, Buffer)>,
}

fn guide_scratch(g: &Gpu, pixels: usize) -> Result<(Buffer, Buffer), String> {
    let queue = g
        .dev
        .newBufferWithLength_options((pixels * 4).max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or("guide queue")?;
    let ctrl = g
        .dev
        .newBufferWithLength_options(16, MTLResourceOptions::StorageModePrivate)
        .ok_or("guide count")?;
    Ok((queue, ctrl))
}

fn guide_pass(
    g: &Gpu,
    params: &Params,
    has_transparent: bool,
    has_transmission: bool,
    anim_temporal: bool,
) -> Result<GuidePass, String> {
    let mode = guide_mode();
    let samples: u32 = match mode {
        2 | 3 => 2,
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
    let lanes = compact_guide_lanes(
        neoblender_ir::envvar::var("GUIDE_COMPACT").ok().as_deref(),
        params.width,
        params.height,
    );
    // Branching guide walks use a private scratch grid and retire it
    // before reuse. Retain the short direct layout for opaque films.
    let bounded =
        has_transmission || has_transparent || neoblender_ir::envvar::var("GUIDE_BOUNDED").as_deref() == Ok("1");
    let limit = guide_limit(bounded, samples, lanes);
    let scratch = if bounded && lanes != 0 {
        Some(guide_scratch(g, limit as usize)?)
    } else {
        None
    };
    Ok(GuidePass {
        mode,
        samples,
        lanes,
        limit,
        bounded,
        scratch,
    })
}

/// Enqueue the auxiliary pass behind radiance accumulation on the same queue.
/// The pass updates only guide RGB; alpha (sample count) and depth remain unchanged.
#[allow(clippy::too_many_arguments)]
fn enqueue_ideal_guides(
    g: &Gpu,
    mut params: Params,
    tile: GuideTile,
    has_transparent: bool,
    pass: &GuidePass,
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
    // These slots are unused by the auxiliary kernels. Film dimensions
    // and window offsets must stay unchanged for lens and sample positions.
    params.pad_g = [tile.x, tile.y];
    params.guide_mode = pass.mode;
    params.sample_count = pass.samples;
    let lanes = pass.lanes;
    let npx = tile.w as usize * tile.h as usize;
    if npx == 0 || npx > pass.limit as usize || tile.x + tile.w > params.width || tile.y + tile.h > params.height {
        return Err("invalid guide tile".into());
    }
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
    let debug = neoblender_ir::envvar::var_os("DEBUG").is_some();
    let cb = if pass.bounded && debug {
        let d = MTLCommandBufferDescriptor::new();
        d.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
        g.queue.commandBufferWithDescriptor(&d)
    } else {
        g.queue.commandBuffer()
    }
    .ok_or("guide command buffer")?;
    if debug || pass.bounded {
        cb.setLabel(Some(&NSString::from_str(&format!(
            "ideal guide {}+{} {}x{} samples={} lanes={} bounded={}",
            tile.x, tile.y, tile.w, tile.h, pass.samples, lanes, pass.bounded
        ))));
    }
    let trace_encoder = || -> Result<_, String> {
        let enc = cb.computeCommandEncoder().ok_or("guide encoder")?;
        for a in [as_opaque, as_transp] {
            enc.useResource_usage(ProtocolObject::from_ref(a), MTLResourceUsage::Read);
        }
        for vb in vbufs {
            enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
        }
        Ok(enc)
    };
    if compact {
        let mark = g.mark_guide_psos[has_transparent as usize]
            .get_or_init(|| g.make_spec_pso("mark_ideal_guides", has_transparent, false, true))
            .as_ref()
            .map_err(|e| e.clone())?;
        let (q, ctrl) = if let Some(scratch) = &pass.scratch {
            scratch.clone()
        } else {
            let mut gp = g.guide_pool.lock().map_err(|_| "guide pool lock")?;
            if gp.as_ref().map_or(true, |p| p.0 < npx) {
                let (q, ctrl) = guide_scratch(g, npx)?;
                *gp = Some((npx, q, ctrl));
            }
            let p = gp.as_ref().unwrap();
            (p.1.clone(), p.2.clone())
        };
        let prep = if pass.bounded {
            None
        } else {
            // Keep the original resource declarations and encoder boundaries
            // in the control, including its pre-blit residency encoder.
            trace_encoder()?.endEncoding();
            Some(
                g.prep_guide_pso
                    .get_or_init(|| g.make_plain_pso("prep_ideal_guides"))
                    .as_ref()
                    .map_err(|e| e.clone())?,
            )
        };
        let blit = cb.blitCommandEncoder().ok_or("guide blit")?;
        blit.fillBuffer_range_value(&ctrl, objc2_foundation::NSRange::new(0, 16), 0);
        blit.endEncoding();
        let enc2 = trace_encoder()?;
        if pass.bounded {
            enc2.setLabel(Some(&NSString::from_str("ideal guide mark")));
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
                width: tile.w as usize,
                height: tile.h as usize,
                depth: 1,
            },
            MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        );
        let enc2 = if let Some(prep) = prep {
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
            enc2
        } else {
            // End the writer before reading the tracked private count and
            // queue. The bounded reader never treats that count as a grid.
            enc2.endEncoding();
            let reader = trace_encoder()?;
            reader.setLabel(Some(&NSString::from_str("ideal guide compact")));
            reader
        };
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
            let group = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            if pass.bounded {
                // One queue entry at most per marker. Inactive lanes return
                // before reading queue[qi]. Preserve full SIMD groups even
                // when a tile contains no qualifying primary intersections.
                let width = (npx * lanes as usize).div_ceil(128);
                enc2.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width,
                        height: 1,
                        depth: 1,
                    },
                    group,
                );
            } else {
                enc2.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&ctrl, 4, group);
            }
        }
        enc2.endEncoding();
        cb.commit();
        return Ok(cb);
    }
    let enc = trace_encoder()?;
    if pass.bounded {
        enc.setLabel(Some(&NSString::from_str("ideal guide direct")));
    }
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
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: tile.w as usize,
            height: tile.h as usize,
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
    let dark = neoblender_ir::envvar::var("CORE_DARK").as_deref() == Ok("1");
    filter_plane(w, h, color, albedo, normal, dark)
}

fn filter_plane(
    w: u32,
    h: u32,
    color: &mut [[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
    dark: bool,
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
        let dim = buf_with(&g.dev, &[w, h, u32::from(dark), 0]).ok_or("residual size")?;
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
fn core_metal_plane_filter_gradients() {
    let (w, h) = (17usize, 49usize);
    let i = 24 * w + 8;
    let guides = vec![[0., 0., 1.]; w * h];
    let ramp = |step: f32| (0..w * h).map(|k| [step * (k / w) as f32; 3]).collect::<Vec<_>>();
    let a = ramp(0.001);
    let c = ramp(0.00005);
    let run = |mut v: Vec<[f32; 3]>, a: &[[f32; 3]], n: &[[f32; 3]]| {
        filter_plane(w as u32, h as u32, &mut v, a, n, true).unwrap();
        v
    };
    let clean = run(c.clone(), &a, &guides);
    assert!((clean[i][0] - c[i][0]).abs() < 1e-7);
    assert_eq!(clean[8], c[8]);
    let mut rows = c;
    for j in i - 8..=i + 8 {
        rows[j][0] += 0.00009;
    }
    let filtered = run(rows.clone(), &a, &guides);
    assert!(filtered[i][0] < rows[i][0] - 0.00006);
    let mut normal = guides.clone();
    normal[i + w][0] = 1.;
    let mut edge = a.clone();
    edge[i - w][1] += 0.05;
    assert_eq!(run(rows.clone(), &edge, &guides)[i], rows[i]);
    assert_eq!(run(rows.clone(), &a, &normal)[i], rows[i]);
    let mut hot = rows.clone();
    hot[i + w] = [0.5; 3];
    assert_eq!(run(hot, &a, &guides)[i], rows[i]);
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

/// Keep postprocessing ordered on one queue across both tracing slots.
/// A display-only pass must not require denoiser weights or NN pipelines.
pub(crate) fn animation_queue(overlap: bool) -> Result<&'static ProtocolObject<dyn MTLCommandQueue>, String> {
    let g = gpu()?;
    if !overlap {
        return Ok(&g.queue);
    }
    g.animation_queue
        .get_or_init(|| g.dev.newCommandQueue().ok_or("Metal animation queue".into()))
        .as_deref()
        .map_err(|e| e.clone())
}

/// The path tracer's command queue (an `id<MTLCommandQueue>`), so OIDN's Metal device can share it.
pub(crate) fn queue_ptr() -> Option<*mut c_void> {
    gpu().ok().map(|g| Retained::as_ptr(&g.queue) as *mut c_void)
}

/// Name of the Metal device if the GPU backend is usable on this machine.
pub fn device_name() -> Option<String> {
    let device = gpu();
    #[cfg(test)]
    match &device {
        Ok(g) => eprintln!("Metal ray tracing available on {}", g.name),
        Err(reason) => eprintln!("Metal ray tracing unavailable, skipping device checks ({reason})"),
    }
    device.ok().map(|g| g.name.clone())
}

// Opt-in product preset. No sampler or denoiser changes. Compilation and
// scene uploads share a single decision, even in a long-lived host.
fn trace_preset() -> bool {
    static PRESET: OnceLock<bool> = OnceLock::new();
    *PRESET.get_or_init(|| {
        crate::renderer_core_enabled() && neoblender_ir::envvar::var("CORE_TRACE").as_deref() == Ok("1")
    })
}

fn sort_opaque_paths(transmission: bool, transparent: bool, volume: bool, ordinary_lights: bool) -> bool {
    // q_exact is free only for opaque geometry. The grid light sampler
    // can exchange samples between lanes and must keep the original order.
    !transmission && !transparent && !volume && ordinary_lights
}

fn check_emitter_indices(mask: &[u32], list: &[u32]) -> Result<(), String> {
    let mut expected: Vec<_> = mask.iter().map(|&v| v != 0).collect();
    for &pixel in list {
        let i = pixel as usize;
        if i >= expected.len() || !expected[i] {
            return Err(format!("invalid, duplicate or retired emitter pixel {pixel}"));
        }
        expected[i] = false;
    }
    if expected.contains(&true) {
        return Err("missing active emitter pixel".into());
    }
    Ok(())
}

#[test]
fn emitter_list_must_permute_only_live_indices() {
    let mask = [1, 0, 1, 1, 0];
    assert!(check_emitter_indices(&mask, &[3, 0, 2]).is_ok());
    assert!(check_emitter_indices(&[0, 0], &[]).is_ok());
    for bad in [&[0, 2, 2][..], &[0, 1, 2], &[0, 2, 5], &[0, 3]] {
        assert!(check_emitter_indices(&mask, bad).is_err());
    }
}

fn can_track_emitters(p: &Params, transmission: bool, transparent: bool, volume: bool) -> bool {
    p.mesh_entry >= 0 && p.guide_mode == 0 && p.flight_guide == 0 && !transmission && !transparent && !volume
}

#[test]
fn emitter_coverage_leaves_other_classifiers_and_media_alone() {
    let mut p = Params {
        mesh_entry: 0,
        ..Default::default()
    };
    for mask in 0..8 {
        assert_eq!(
            can_track_emitters(&p, mask & 1 != 0, mask & 2 != 0, mask & 4 != 0),
            mask == 0
        );
    }
    for mode in [1, 0x40, 0x400, 0x2000, 0x4000, 0x8000, 0x10000] {
        p.guide_mode = mode;
        assert!(!can_track_emitters(&p, false, false, false));
    }
    p.guide_mode = 0;
    p.flight_guide = 1;
    assert!(!can_track_emitters(&p, false, false, false));
    p.flight_guide = 0;
    p.mesh_entry = -1;
    assert!(!can_track_emitters(&p, false, false, false));
}

// Pipeline specialization and material uploads must agree for this process.
// Set NB_CORE_LAYER_MEAN=0 to evaluate the same integral at every hit.
fn layer_mean_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::pathtracer::reciprocal_bsdf() && neoblender_ir::envvar::var("CORE_LAYER_MEAN").as_deref() != Ok("0")
    })
}

// Material means and specialisation are chosen together when compiling
// the physical library. Respect the original layout in all other modes.
fn fixed_reference_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::pathtracer::specialized_transport()
            && layer_mean_enabled()
            && neoblender_ir::envvar::var("CORE_LOBES").map_or_else(|_| trace_preset(), |x| x == "2")
    })
}

fn material_specialization() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        fixed_reference_enabled()
            && crate::renderer_core_enabled()
            && neoblender_ir::envvar::var("CORE_MATERIALS").as_deref() == Ok("1")
    })
}

// Only compile the local walk when requested. Its PSO uses the same
// inline cache group as opaque fusion, never both in one Metal library.
fn glass_walk() -> usize {
    static STEPS: OnceLock<usize> = OnceLock::new();
    *STEPS.get_or_init(|| {
        if !material_specialization() {
            return 0;
        }
        match neoblender_ir::envvar::var("CORE_GLASS_WALK").as_deref() {
            Ok("2") => 2,
            Ok("4") => 4,
            Ok("7") => 7,
            Ok("14") => 14,
            _ => 0,
        }
    })
}

// Process-wide shader variant. Bit 0 traces the closest hit in shade,
// bit 1 traces the one visibility ray there. Still choose the generic
// PSO for any pass with different traversal or queue semantics.
fn inline_mode() -> u8 {
    if glass_walk() != 0 {
        return 3;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        if material_specialization() {
            match neoblender_ir::envvar::var("CORE_INLINE_OPAQUE").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("3") => 3,
                _ => 0,
            }
        } else {
            0
        }
    })
}

#[test]
fn inline_opaque_cache_disjoint() {
    let stride = WF_GROUPS;
    let mut slots = std::collections::BTreeSet::new();
    for inline_rays in [false, true] {
        for fixed_lobes in [false, true] {
            for k in 0..=2 * MAX_RECT_ENTRIES {
                let projected = k > MAX_RECT_ENTRIES;
                let rect_entries = if projected { k - MAX_RECT_ENTRIES } else { k };
                let spec = ShadeSpec {
                    inline_rays,
                    fixed_lobes,
                    rect_entries,
                    projected,
                    ..Default::default()
                };
                assert_eq!(spec.cache_group() / stride, usize::from(inline_rays));
                assert!(slots.insert(spec.cache_group()));
            }
            for animation_lights in 1..=FIXED_LIGHTS as u32 {
                let spec = ShadeSpec {
                    inline_rays,
                    fixed_lobes,
                    animation_lights,
                    ..Default::default()
                };
                assert!(slots.insert(spec.cache_group()));
            }
        }
    }
    assert_eq!(slots.len(), 2 * WF_BASE_GROUPS);
    for rect_entries in 0..=MAX_RECT_ENTRIES {
        let spec = ShadeSpec {
            fixed_lobes: true,
            directional: true,
            rect_entries,
            ..Default::default()
        };
        assert!(slots.insert(spec.cache_group()));
        assert!((spec.cache_group() + 1) << 10 <= WF_VARIANTS);
    }
    for lobe_limit in [1, 2, 3] {
        let spec = ShadeSpec {
            directional: true,
            lobe_limit,
            ..Default::default()
        };
        assert_eq!(spec.cache_group(), (lobe_limit - 1) as usize);
    }
}

fn curve_specialization() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        fixed_reference_enabled()
            && crate::renderer_core_enabled()
            && neoblender_ir::envvar::var("CORE_CURVES").as_deref() == Ok("1")
    })
}

// The ordinary material indices and ABI never change. For a small,
// constant layered material set we append a bounded tail of MatG records
// in this still's private shading buffer. Only flag 31 designates pa as a relative
// record offset, zero for all other producers (including animation).
const CURVE_LEN: usize = crate::microfacet::RES;

#[cfg(test)]
fn coated_records(mats: &[MatG]) -> Option<Vec<MatG>> {
    direction_records(mats, false)
}

fn direction_records(mats: &[MatG], conductors: bool) -> Option<Vec<MatG>> {
    if mats.is_empty() || mats.len() > 256 {
        return None;
    }
    let mut out = None;
    for (i, m) in mats.iter().enumerate() {
        let [metal, ior, trans, coat] = m.p1;
        let (r, cr) = (m.base[3], m.p2[0]);
        // Collapse the two invariant axes of the trilinear reciprocal
        // conductor gain. Leave mapped, mixed, and layered metals alone.
        if conductors
            && m.flags == 0
            && m.proc_ == 0
            && metal == 1.
            && trans == 0.
            && coat == 0.
            && (0.01..=1.).contains(&r)
            && m.base[..3].iter().all(|x| (0.0..=1.).contains(x))
        {
            let data = out.get_or_insert_with(|| mats.to_vec());
            data[i].pa = (data.len() - i) as f32;
            data[i].flags = 1 << 31;
            let sample = |k: usize| {
                let x = (k.min(CURVE_LEN - 1) as f32) / (CURVE_LEN - 1) as f32;
                let [a, b, c] = crate::pathtracer::conductor::gain(r * r, x * x, [m.base[0], m.base[1], m.base[2]]);
                [a, b, c, 0.]
            };
            let mut left = sample(0);
            for t in 1..=CURVE_LEN {
                let right = sample(t);
                data.push(MatG {
                    base: left,
                    p1: right,
                    ..*m
                });
                left = right;
            }
            continue;
        }
        if m.flags != 0
            || m.proc_ != 0
            || metal != 0.
            || trans != 0.
            || !(1.00001..=4.).contains(&ior)
            || !(0.0001..=1.).contains(&coat)
            || !(0.001..=1.).contains(&r)
            || !(0.001..=1.).contains(&cr)
        {
            continue;
        }
        let data = out.get_or_insert_with(|| mats.to_vec());
        let offset = data.len() - i;
        data[i].flags = 1 << 31;
        data[i].pa = offset as f32;
        let sample = |u: f32| {
            let x = (u / (CURVE_LEN - 1) as f32).min(1.);
            crate::pathtracer::coated_direction(r, cr, ior, x * x)
        };
        let mut left = sample(0.);
        for t in 0..CURVE_LEN {
            let mid = sample(t as f32 + 0.5);
            let right = sample((t + 1) as f32);
            let quad = std::array::from_fn(|k| 4. * (mid[k] - 0.5 * (left[k] + right[k])));
            data.push(MatG {
                base: left,
                p1: right,
                p2: quad,
                ..*m
            });
            left = right;
        }
        debug_assert_eq!(i + offset + CURVE_LEN, data.len());
    }
    out
}

#[test]
fn cached_coat_intervals_match_direct_lookup_including_both_endpoints() {
    assert_eq!(CURVE_LEN, 16);
    let mut m = MatG {
        base: [0.; 4],
        p1: [0., 1.5, 0., 1.],
        p2: [0.; 4],
        emis: [0.; 4],
        color2: [0.; 4],
        proc_: 0,
        pscale: 0.,
        pa: 0.,
        flags: 0,
    };
    assert!(coated_records(&[m]).is_none());
    for (r, cr, ior) in [
        (0.34, 0.35, 1.5),
        (0.3, 0.01, 1.5),
        (0.001, 1., 1.01),
        (0.88, 0.47, 2.39),
        (1., 1., 4.),
    ] {
        m.base[3] = r;
        m.p2[0] = cr;
        m.p1[1] = ior;
        assert!(coated_records(&[m; 257]).is_none());
        let src = [m, MatG { flags: 3, ..m }, MatG { proc_: 1, ..m }, m];
        let data = coated_records(&src).unwrap();
        assert_eq!(data.len(), src.len() + 2 * CURVE_LEN);
        assert_eq!((data[1].flags, data[2].flags), (3, 0));
        for i in [0, 3] {
            let base = i + data[i].pa as usize;
            assert!(base >= src.len() && base + CURVE_LEN <= data.len());
            for t in 0..=1024 {
                let mu = t as f32 / 1024.;
                let x = mu.sqrt() * (CURVE_LEN - 1) as f32;
                let u = x.fract();
                let rec = &data[base + x as usize];
                let direct = crate::pathtracer::coated_direction(r, cr, ior, mu);
                for (j, v) in direct.into_iter().enumerate() {
                    let value = (1. - u) * rec.base[j] + u * rec.p1[j] + u * (1. - u) * rec.p2[j];
                    assert!((v - value).abs() < 3.0e-6, "{r} {ior} {mu} {j} {v} {value}");
                }
            }
        }
    }
}

#[test]
fn cached_conductor_uses_the_same_knots_and_direction_on_both_legs() {
    let mut m = MatG {
        base: [0.616, 0.582, 0.544, 0.26],
        p1: [1., 1.5, 0., 0.],
        p2: [0.; 4],
        emis: [0.; 4],
        color2: [0.; 4],
        proc_: 0,
        pscale: 0.,
        pa: 0.,
        flags: 0,
    };
    assert!(direction_records(&[m], false).is_none());
    for r in [0.011, 0.26, 0.71, 1.] {
        m.base[3] = r;
        let src = [
            m,
            MatG { proc_: 1, ..m },
            MatG {
                p1: [1., 1.5, 0., 1.],
                ..m
            },
            MatG { flags: 2, ..m },
            m,
        ];
        let data = direction_records(&src, true).unwrap();
        assert_eq!(data.len(), src.len() + 2 * CURVE_LEN);
        assert_eq!((data[1].flags, data[2].flags, data[3].flags), (0, 0, 2));
        for i in [0, 4] {
            let offset = data[i].pa as usize;
            for t in 0..=1024 {
                let mu = t as f32 / 1024.;
                let x = mu.sqrt() * (CURVE_LEN - 1) as f32;
                let d = &data[i + offset + x as usize];
                let direct = crate::pathtracer::conductor::gain(r * r, mu, [m.base[0], m.base[1], m.base[2]]);
                for (j, expected) in direct.into_iter().enumerate() {
                    let got = d.base[j] + x.fract() * (d.p1[j] - d.base[j]);
                    assert!((expected - got).abs() < 3e-6, "{r} {mu} {expected} {got}");
                }
            }
        }
    }
}

fn material_buffer(
    g: &Gpu,
    mats: &[MatG],
    ctx: &Ctx,
    still: Option<&mut crate::metal_still::StillPressure>,
) -> Result<Buffer, String> {
    let extended = if still.is_some() && curve_specialization() {
        direction_records(mats, material_specialization())
    } else {
        None
    };
    if let Some(data) = extended.as_ref() {
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("nb: coated curve count={}", (data.len() - mats.len()) / CURVE_LEN);
        }
    }
    let buffer = buf_with(&g.dev, extended.as_deref().unwrap_or(mats)).ok_or("material buffer")?;
    if ctx.transport.directional != 0 || !layer_mean_enabled() || !mats.iter().any(|m| m.p1[3] > 1e-5 || m.p1[1] != 1.0)
    {
        return Ok(buffer);
    }
    static PREPARE: OnceLock<Result<Pso, String>> = OnceLock::new();
    let pso = PREPARE
        .get_or_init(|| g.make_plain_pso("prepare_layer_means"))
        .as_ref()
        .map_err(|e| e.clone())?;
    let cb = g.queue.commandBuffer().ok_or("layer mean command")?;
    cb.setLabel(Some(&NSString::from_str("reference layer means")));
    let enc = cb.computeCommandEncoder().ok_or("layer mean encoder")?;
    enc.setComputePipelineState(pso);
    // SAFETY: MatG has the shader's repr(C) layout. The command writes
    // only two padding lanes in the newly allocated private copy, with
    // exactly one invocation per material. The lookup table is read-only.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&buffer), 0, 0);
        enc.setBuffer_offset_atIndex(Some(&g.tab), 0, 1);
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: mats.len(),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        return Err(format!("reference layer means failed: {:?}", cb.error()));
    }
    if let Some(pressure) = still {
        pressure.observe([cb.GPUStartTime(), cb.GPUEndTime()], crate::metal_budget::LIMIT_MS, 0)?;
    }
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!("nb: prepared reference layer means for {} materials", mats.len());
    }
    Ok(buffer)
}

const CURVE_PARAMETERS: u32 = 1 << 19;

fn ordinary_lobes(mats: &[MatG]) -> bool {
    // Only ordinary materials have at most one lobe per kind in 0..=4.
    // Prepared surfaces can push sheen (7) or translucent (8) into a
    // closure with only five slots. They need the packed representation.
    mats.iter().all(|m| m.flags & !3 == 0)
}

// A full conductor or dielectric leaves no substrate. Otherwise a unit
// IOR removes the specular lobe. Zero weights and caustic exclusions can
// only reduce this bound. Reject mixtures, coatings and mapped inputs.
fn packed_lobe_limit(mats: impl Iterator<Item = ([f32; 4], u32, u32)>) -> u32 {
    let mut limit = 0;
    for ([metal, ior, transmission, coat], flags, proc_id) in mats {
        if flags != 0 || proc_id != 0 || coat != 0. || !ior.is_finite() || ior <= 0. {
            return 0;
        }
        if metal == 0. && transmission == 0. {
            limit = limit.max(if ior == 1. { 1 } else { 2 });
        } else if (metal == 0. && transmission == 1.) || (metal == 1. && transmission == 0.) {
            limit = limit.max(1);
        } else {
            return 0;
        }
    }
    limit
}

// In the map-free opaque wavefront, procedural inputs only change base,
// roughness and normal. The coat is additive. A full metal absorbs the
// substrate, otherwise both specular and diffuse must fit. Leave mixed
// conductors and all graph closures on their original shader.
fn opaque_lobe_limit(mats: impl Iterator<Item = ([f32; 4], u32, u32)>) -> u32 {
    let mut limit = 0;
    for ([metal, ior, transmission, coat], flags, proc_id) in mats {
        if flags & !1 != 0
            || proc_id > 6
            || transmission != 0.
            || !ior.is_finite()
            || ior <= 0.
            || !coat.is_finite()
            || !(0.0..=1.0).contains(&coat)
            || !(metal == 0. || metal == 1.)
        {
            return 0;
        }
        let substrate = if metal == 1. || ior == 1. { 1 } else { 2 };
        limit = limit.max(substrate + u32::from(coat > 0.));
    }
    limit
}

#[test]
fn opaque_bound_counts_coating_and_keeps_procedural_surfaces() {
    let fabric = ([0., 1.5, 0., 0.], 1, 1);
    let coat = ([0., 1.5, 0., 1.], 0, 0);
    let alloy = ([1., 1.5, 0., 0.5], 0, 5);
    assert_eq!(opaque_lobe_limit([].into_iter()), 0);
    assert_eq!(opaque_lobe_limit([fabric, alloy].into_iter()), 2);
    assert_eq!(opaque_lobe_limit([coat, alloy, fabric].into_iter()), 3);
    for bad in [
        ([0.5, 1.5, 0., 1.], 0, 0),
        ([0., 1.5, 0.01, 0.], 0, 0),
        ([0., 1.5, 0., f32::NAN], 0, 0),
        ([0., f32::INFINITY, 0., 0.], 0, 0),
        (fabric.0, 2, 0),
        (fabric.0, 256, 1),
        (fabric.0, 0, 7),
    ] {
        assert_eq!(opaque_lobe_limit([fabric, bad].into_iter()), 0);
    }
}

#[test]
fn packed_materials_require_a_proven_limit() {
    let glass = ([0., 1.5, 1., 0.], 0, 0);
    let metal = ([1., 1.3, 0., 0.], 0, 0);
    let matte = ([0., 1., 0., 0.], 0, 0);
    let plastic = ([0., 1.4, 0., 0.], 0, 0);
    assert_eq!(packed_lobe_limit([].into_iter()), 0);
    assert_eq!(packed_lobe_limit([glass, metal, matte].into_iter()), 1);
    assert_eq!(packed_lobe_limit([plastic, glass, matte].into_iter()), 2);
    for excluded in [
        ([0., 1.4, 0.99, 0.], 0, 0),
        ([0.1, 1.4, 0., 0.], 0, 0),
        ([0., 1.4, 1., 0.01], 0, 0),
        ([0., f32::NAN, 0., 0.], 0, 0),
        (glass.0, 1, 0),
        (glass.0, 0, 2),
    ] {
        assert_eq!(packed_lobe_limit([glass, excluded, matte].into_iter()), 0);
    }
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
        ProceduralTex::Grain { scale, amount } => (6, scale, amount, [0.0; 3]),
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
        flags: (mi.bump.is_some() as u32)
            | ((mi.maps.as_ref().is_some_and(|m| m.has_alpha()) as u32) << 1)
            | ((m.ray_hidden & 31) << 24),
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
    // Upper group byte: the ray types that do not see the light (ray visibility).
    g.group = (l.hidden & 31) << 24;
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
    pressure: crate::metal_still::StillPressure,
    limits: [u64; 3],
    backed_off: bool,
    start: u32,
    stride: u32,
    sums: Vec<[f32; 4]>,
}

impl ReferenceProgress {
    // Called only after all work on the segment completed. A failed attempt
    // contributes nothing, just as its partial accumulation is discarded.
    fn collect_limits(&mut self, buf: &Buffer, byte_offset: usize) -> Result<(), String> {
        debug_assert!(buf.length() >= byte_offset + 16);
        // SAFETY: both allocations use StorageModeShared, the offset is a
        // multiple of 16 and the exclusive pool lease still covers readback.
        let words = unsafe {
            buf.contents()
                .as_ptr()
                .cast::<u8>()
                .add(byte_offset)
                .cast::<[u32; 4]>()
                .read()
        };
        if words[3] != 0 {
            return Err("Metal ray limit counter overflow".into());
        }
        for (sum, count) in self.limits.iter_mut().zip(words) {
            *sum += u64::from(count);
        }
        Ok(())
    }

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
    pub(crate) cubic: bool,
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
    /// Curves Info.Intercept is normalized chord length at each key. The
    /// radius is a shading attribute and never contributes to this distance.
    fn intercepts(&self) -> Vec<f32> {
        let mut result = Vec::with_capacity(self.points.len());
        for strand in self.points.chunks_exact(self.stride()) {
            let start = result.len();
            let mut length = 0.0f32;
            result.push(length);
            for pair in strand.windows(2) {
                let [x, y, z, _] = pair[0];
                let [a, b, c, _] = pair[1];
                length += ((x - a) * (x - a) + (y - b) * (y - b) + (z - c) * (z - c)).sqrt();
                result.push(length);
            }
            if length > 0.0 && length.is_finite() {
                for t in &mut result[start..] {
                    *t /= length;
                }
            } else {
                result[start..].fill(0.0);
            }
        }
        result
    }
    fn control_points(&self) -> std::borrow::Cow<'_, [[f32; 4]]> {
        if !self.cubic {
            return self.points.as_slice().into();
        }
        let mut keys = Vec::with_capacity(self.points.len() + 2 * self.roots.len());
        for strand in self.points.chunks_exact(self.stride()) {
            keys.push(strand[0]);
            keys.extend_from_slice(strand);
            keys.push(strand[strand.len() - 1]);
        }
        keys.into()
    }
    fn geometry_key(&self, base: u128) -> u128 {
        fnv1a_128(&[
            b"curves",
            &[self.ribbons as u8, self.cubic as u8],
            &base.to_le_bytes(),
            slice_bytes(&self.points),
            slice_bytes(&self.roots),
        ])
    }
}

#[test]
fn still_curve_intercepts() {
    let set = CurveSet {
        cubic: true,
        ribbons: true,
        material: 0,
        roughness: [0.4, 0.25],
        points: vec![
            [0., 0., 0., 0.1],
            [0., 3., 4., 0.6],
            [15., 3., 4., 0.2],
            [3., 1., 2., 0.1],
            [3., 1., 2., 0.2],
            [3., 1., 2., 0.3],
            [3., 2., 1., 0.3],
            [3., 0., 1., 0.2],
            [3., 0., 1., 0.1],
        ],
        roots: vec![[0., 0.]; 3],
    };
    assert_eq!(set.intercepts(), [0., 0.25, 1., 0., 0., 0., 0., 1., 1.]);
}

#[test]
fn still_curve_shape_cache_key() {
    let mut set = CurveSet {
        cubic: false,
        ribbons: false,
        material: 0,
        roughness: [0.4, 0.],
        points: vec![[0., 0., 0., 0.1], [0., 0., 1., 0.1]],
        roots: vec![[0., 0.]],
    };
    let round = set.geometry_key(0);
    set.ribbons = true;
    assert_ne!(round, set.geometry_key(0));
    let linear = set.geometry_key(0);
    set.cubic = true;
    assert_ne!(linear, set.geometry_key(0));
    set.roots.push([1., 1.]);
    set.points.extend([[0., 1., 2., 0.1], [0., 2., 3., 0.1]]);
    let keys = set.control_points();
    assert_eq!(keys.len(), 8);
    assert_eq!(keys[3], set.points[1]);
    assert_eq!(keys[4], set.points[2]);
}

#[derive(Default)]
pub(crate) struct StillBuffers {
    pub(crate) curves: Option<CurveSet>,
    pub(crate) strand_colors: Vec<[f32; 4]>,
    pub(crate) filter: crate::pathtracer::StillFilter,
    geometry: Option<u128>,
    textures: Option<TextureBuffers>,
    pub(crate) falloff: Vec<[f32; 2]>,
    pub(crate) film: [f32; 3],
    pub(crate) limits: Option<crate::pathtracer::StillLimits>,
    pub(crate) transparent_bounces: Option<u32>,
    pub(crate) ao_factor: Option<f32>,
    pub(crate) camera_glossy: Vec<usize>,
    pub(crate) graph_export: bool,
    pub(crate) legacy_hair: Option<(bool, f32)>,
    pub(crate) node_images: crate::material_nodes::Atlas,
    pub(crate) nodes: Vec<(usize, crate::material_nodes::Program)>,
    no_shadow: Vec<usize>,
    pub(crate) lamp_flags: Vec<(bool, bool, Option<u32>)>,
    pub(crate) glossy: Vec<usize>,
    pub(crate) ramps: Vec<(usize, Vec<[f32; 4]>, Option<[f32; 2]>)>,
    pub(crate) pairs: Vec<(usize, [f32; 15])>,
    pub(crate) beckmann: Vec<usize>,
    pub(crate) sheen: Vec<(usize, [f32; 5])>,
    pub(crate) spec_levels: std::collections::BTreeMap<usize, crate::textures::LoadedMap>,
    pub(crate) filtered: Vec<(usize, f32)>,
    pub(crate) heights: Vec<(usize, [f32; 4])>,
    pub(crate) encoded_bases: Vec<usize>,
    pub(crate) box_frames: Vec<(usize, [[f32; 4]; 6])>,
    pub(crate) two_scales: Vec<(usize, Vec<[f32; 4]>)>,
    pub(crate) noise_bumps: Vec<(usize, [[f32; 4]; 5])>,
    pub(crate) fresnel: Vec<(usize, [f32; 2])>,
    pub(crate) voronoi: Vec<(usize, [[f32; 4]; 6])>,
    pub(crate) card_visibility: Vec<u32>,
    pub(crate) gloss_mix: Vec<(usize, [f32; 4])>,
    pub(crate) smooth_gloss: Vec<usize>,
    pub(crate) tinted_gloss: Vec<usize>,
    pub(crate) alpha_gloss: Vec<usize>,
    pub(crate) translucent: Vec<(usize, [f32; 4])>,
    pub(crate) overlay: Vec<usize>,
    pub(crate) portals: Vec<[[f32; 3]; 3]>,
    pub(crate) scatter: Vec<(usize, crate::pathtracer::ScatterProfile)>,
}
impl StillBuffers {
    pub(crate) fn set_no_shadow(&mut self, indices: Vec<usize>) {
        self.no_shadow = indices;
        self.geometry = None;
    }
    pub(crate) fn enable_cubic_ribbons(&mut self) -> Result<(), String> {
        let curves = self.curves.as_mut().ok_or("missing curve set")?;
        if !curves.ribbons || curves.points.len() + 2 * curves.roots.len() > u32::MAX as usize {
            return Err("invalid cubic ribbon set".into());
        }
        curves.cubic = true;
        self.geometry = None;
        Ok(())
    }
    pub(crate) fn clear_ramps(&mut self) {
        self.ramps.clear();
        self.geometry = None;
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

/// Callers that only consume color can skip ideal-specular retracing and
/// two full-resolution readbacks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StillOutputs {
    Color,
    Guides,
    MetalNn,
}

impl StillOutputs {
    pub(crate) fn new(guides: bool, nn: bool) -> Self {
        if nn {
            Self::MetalNn
        } else if guides || neoblender_ir::envvar::var_os("DUMP_AOV").is_some() {
            Self::Guides
        } else {
            Self::Color
        }
    }
}

#[test]
fn failed_still_filter_cannot_trigger_a_second_gpu_attempt() {
    for stage in ["submission", "completion"] {
        let mut attempts = 0;
        let error = crate::metal_still::run(true, 0, |_| {
            attempts += 1;
            still_filter::<()>(stage, Err("device reset".into()))
        })
        .unwrap_err();
        assert!(error.contains(stage) && error.contains("device reset"));
        assert_eq!(attempts, 1);
    }
}

// A missing result would ask finish_hdr to submit the same NN again.
fn still_filter<T>(stage: &str, result: Result<T, String>) -> Result<T, String> {
    result.map_err(|e| format!("Metal still denoiser {stage} failed: {e}"))
}

/// Trace the selected pixels. With MetalNn, run the denoiser on the same
/// queue directly from the accumulation buffers, at nn_scale if supplied.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    ctx: &Ctx,
    cam: &Camera,
    win: crate::pathtracer::Window,
    spp: u32,
    seed: u32,
    outputs: StillOutputs,
    nn_scale: Option<f32>,
    adaptive: Option<crate::adaptive::Adaptive>,
    plan: Option<&crate::lightmix::GroupPlan>,
    mut still: Option<&mut StillBuffers>,
) -> Result<GpuImage, String> {
    let core = plan.is_some() || crate::renderer_core_enabled();
    let mut progress = ReferenceProgress::new(
        core && spp >= 1024 && plan.is_none() && adaptive.is_none() && outputs != StillOutputs::MetalNn,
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
                    outputs,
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
            let [traversal, shadow, bounce] = progress.limits;
            if progress.limits != [0; 3] || neoblender_ir::envvar::var_os("DEBUG").is_some() {
                eprintln!("nb: ray limits traversal={traversal} shadow={shadow} bounce={bounce}");
            }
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
    outputs: StillOutputs,
    nn_scale: Option<f32>,
    adaptive: Option<crate::adaptive::Adaptive>,
    plan: Option<&crate::lightmix::GroupPlan>,
    mut still: Option<&mut StillBuffers>,
    attempt: &Attempt,
    progress: &mut ReferenceProgress,
) -> Result<Option<GpuImage>, String> {
    let nn = outputs == StillOutputs::MetalNn;
    let guides = outputs != StillOutputs::Color || plan.is_some();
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
    let mut mats: Vec<MatG> = ctx.mats.iter().map(mat_g).collect();
    // Only the prepared still interface can supply curves, random walks
    // or object-space F1 fields. Exact flags are part of the pipeline key.
    let path_features = still.as_ref().map_or(0, |b| {
        u32::from(!b.scatter.is_empty())
            | (u32::from(b.curves.is_some()) << 1)
            | (u32::from(!b.voronoi.is_empty()) << 2)
    });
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
            // color2.w stores the cubic interpolation flag even when it is
            // zero. Keep it out of the reference layer-mean scratch space.
            mats[curves.material as usize].flags |= CURVE_PARAMETERS;
            mats[curves.material as usize].color2 = [
                curves.roughness[0],
                curves.roughness[1],
                curves.ribbons as u8 as f32,
                curves.cubic as u8 as f32,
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
        for &index in &state.smooth_gloss {
            if mats[index].flags & 4096 == 0 {
                return Err("independent gloss normal requires a fixed mix".into());
            }
            mats[index].flags |= 4194304;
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
        for &(index, [blend, gain]) in &state.fresnel {
            if mats[index].flags & (1 | 64 | 256) != 0
                || state.voronoi.iter().any(|(i, _)| *i == index)
                || state.spec_levels.contains_key(&index)
                || state.curves.as_ref().is_some_and(|c| c.material as usize == index)
            {
                return Err("layer Fresnel conflicts with another surface input".into());
            }
            mats[index].flags |= 16384;
            mats[index].pscale = blend;
            mats[index].pa = gain;
        }
        for &index in &state.beckmann {
            mats[index].flags |= 32768 | 32;
        }
        for &index in &state.glossy {
            mats[index].flags |= 32;
        }
        for &index in &state.tinted_gloss {
            if mats[index].flags & 4096 == 0 {
                return Err("textured gloss tint requires a fixed mix".into());
            }
            mats[index].flags |= MATERIAL_TINTED_GLOSS;
        }
        for &index in &state.alpha_gloss {
            if mats[index].flags & (32 | 2) != (32 | 2) {
                return Err("glossy cutout requires texture alpha".into());
            }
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
    let explicit_nodes = still
        .as_ref()
        .is_some_and(|s| !s.nodes.is_empty() || s.legacy_hair.is_some());
    let mut strand_colors_start = 0u32;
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
        for &(index, params) in &state.heights {
            let m = &mut mats[index];
            if m.flags & (1 | 64 | 128 | 16384) != 0 || objinv.len() >= 1 << 24 {
                return Err("height field conflicts with material input".into());
            }
            m.flags |= 524288;
            m.pscale = objinv.len() as f32;
            objinv.push(params);
        }
        for &(index, [r, g, b, factor, blend, gain, rough, coat, coat_rough, sr, sg, sb, sw, rs, metal]) in &state.pairs
        {
            let m = &mut mats[index];
            if m.flags & (1 | 64 | 256 | 512 | 1024 | 4096 | 16384) != 0
                || state.scatter.iter().any(|(i, _)| *i == index)
                || state.voronoi.iter().any(|(i, _)| *i == index)
                || state.curves.as_ref().is_some_and(|c| c.material as usize == index)
            {
                return Err("incompatible dielectric pair".into());
            }
            m.flags |= 65536;
            m.color2 = [r, g, b, factor];
            if objinv.len() >= 1 << 24 {
                return Err("dielectric table offset too large".into());
            }
            m.pa = objinv.len() as f32;
            objinv.push([blend, gain, rs, metal]);
            objinv.push([sr, sg, sb, sw]);
            m.p2[2] = rough;
            m.p2[3] = coat;
            m.p2[0] = coat_rough;
        }
        for (index, table, pane) in &state.ramps {
            let m = &mut mats[*index];
            // A color ramp indexes pa and reads the pre-bump normal. A
            // height field indexes pscale and only affects the later BSDF.
            // Keep the stricter contract for the glass ray-switch variant.
            let allowed = 2 | 8192 | if pane.is_none() { 524288 } else { 0 };
            if m.flags & !allowed != 0
                || objinv.len() >= 1 << 24
                || state.curves.as_ref().is_some_and(|c| c.material as usize == *index)
            {
                return Err("incompatible Facing table".into());
            }
            m.pa = objinv.len() as f32;
            objinv.extend_from_slice(table);
            if let Some([shadow, rough]) = pane {
                if state.curves.is_some() {
                    return Err("shadow glass with curves is unsupported".into());
                }
                m.flags |= 131072;
                m.color2 = [*shadow, *rough, 0., 0.];
            } else {
                m.flags |= 262144;
            }
        }
        for &index in &state.encoded_bases {
            mats[index].flags |= 1048576;
        }
        for (index, table) in &state.two_scales {
            let m = &mut mats[*index];
            if m.flags & !(2 | 8192 | 524288 | 1048576) != 0 || objinv.len() >= 1 << 24 {
                return Err("incompatible two-scale maps".into());
            }
            m.flags |= 8388608;
            m.pa = objinv.len() as f32;
            objinv.extend_from_slice(table);
        }
        for &(index, frame) in &state.box_frames {
            let m = &mut mats[index];
            if m.flags & 65536 == 0 || m.flags & (128 | 524288) != 0 || objinv.len() >= 1 << 24 {
                return Err("box projection requires an independent dielectric pair".into());
            }
            m.flags |= 2097152;
            m.pscale = objinv.len() as f32;
            objinv.extend(frame);
        }
        for &(index, rows) in &state.noise_bumps {
            let m = &mut mats[index];
            // Random walk (4, optionally 2048) stores the profile in color2.
            // Neither variant needs the noise transform's pscale slot.
            if m.flags & !(2 | 4 | 2048 | 8192 | 1048576) != 0 || objinv.len() >= 1 << 24 {
                return Err("incompatible 3D noise bump".into());
            }
            m.flags |= MATERIAL_NOISE_BUMP;
            m.pscale = objinv.len() as f32;
            objinv.extend(rows);
        }
        // Append variable-length color records after the three-row transform table.
        if let Some(curves) = state.curves.as_ref().filter(|_| !state.strand_colors.is_empty()) {
            if objinv.len() >= 1 << 24 || state.strand_colors.len() != 259 + curves.roots.len() * 2 {
                return Err("invalid strand color buffer".into());
            }
            // MatG bits 24..28 are ray visibility. The ramp belongs to the curve collection.
            strand_colors_start = objinv.len() as u32 + 1;
            objinv.extend_from_slice(&state.strand_colors);
        }
    }
    // A legacy production snapshot can also contain integrated-only flags.
    // Only opt into the folded-graph sampler for a compatible node export.
    let nodes = explicit_nodes
        || still.as_ref().is_some_and(|state| {
            state.graph_export
                && state.heights.is_empty()
                && ctx.fog_box.is_none()
                && state.no_shadow.is_empty()
                && state.strand_colors.is_empty()
                && !state.curves.as_ref().is_some_and(|c| c.cubic)
                && mats.iter().all(|m| m.flags & !(0xfff | CURVE_PARAMETERS) == 0)
        });
    if nodes && captured_glass(ctx) {
        return Err("prepared graph materials cannot combine with captured glass".into());
    }
    if let Some(state) = still.as_ref().filter(|_| nodes) {
        // The node-aware fused shader has its own high material flag bits.
        // Never reinterpret integrated-only programs or packed visibility.
        if let Some(curve) = &state.curves {
            if curve.cubic || !state.strand_colors.is_empty() {
                return Err("node strands require linear curves without ramp tables".into());
            }
            let m = &mut mats[curve.material as usize];
            m.flags &= !CURVE_PARAMETERS;
            if let Some((transmit, offset)) = state.legacy_hair {
                m.color2[3] = if transmit { -1. } else { 1. };
                m.pscale = offset;
            }
        }
        if ctx.fog_box.is_some() || !state.no_shadow.is_empty() || mats.iter().any(|m| m.flags & !0xfff != 0) {
            return Err("incompatible production features in a node scene".into());
        }
        let (align, atlas_start) = crate::material_nodes::atlas_layout(
            objinv.len(),
            state.nodes.iter().map(|(_, p)| p.rows.len()),
            state.node_images.rows.len(),
        )?;
        objinv.reserve_exact(atlas_start + state.node_images.rows.len() - objinv.len());
        for (index, program) in &state.nodes {
            objinv.resize(objinv.len().next_multiple_of(align), [0.; 4]);
            let m = &mut mats[*index];
            m.flags |= 4096
                | (u32::from(program.transparent) << 13)
                | (u32::from(program.medium) << 14)
                | (u32::from(program.queries) << 15);
            m.pscale = objinv.len() as f32;
            let start = objinv.len();
            objinv.extend_from_slice(&program.rows);
            objinv[start + 7][2] = (atlas_start - start) as f32;
        }
        objinv.resize(atlas_start, [0.; 4]);
        objinv.extend_from_slice(&state.node_images.rows);
    }
    let ls = &ctx.lights;
    let mut lights: Vec<LightG> = ls.analytic.iter().map(light_g).collect();
    if let Some(state) = &still {
        // Keep bit zero for the spot cone. The card mask is stored separately.
        for (light, &(no_shadow, no_mis, limit)) in lights.iter_mut().zip(&state.lamp_flags) {
            // Bits 3..31 store the first excluded depth. Zero denotes no limit.
            // The path guard itself stops at 64, so larger limits never bind.
            let stop = limit.filter(|&n| n < 64).map_or(0, |n| n + 1);
            light.has_spot |= (u32::from(no_shadow) << 1) | (u32::from(no_mis) << 2) | (stop << 3);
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
            light.group = (light.group & 0xff00_0000) | id;
        }
    }
    // A finite distant disk can be sampled both by its own solid angle and
    // by a continuation ray. Use the strongest eligible sun. All other lamps
    // keep their usual estimators. An ideal directional light has no disk.
    let sun_mode = neoblender_ir::envvar::var("STILL_SUN");
    let sun = if plan.is_none()
        && ctx.fog_density == 0.
        && still.as_ref().is_some_and(|s| s.limits.is_some())
        && !matches!(neoblender_ir::envvar::var("STILL_PROBE").as_deref(), Ok("lamp"))
        && sun_mode.as_deref() != Ok("off")
    {
        lights
            .iter()
            .enumerate()
            .filter(|(_, l)| l.kind == 2 && l.a[3] < 0.999999 && l.has_spot & 4 == 0)
            .max_by(|(_, a), (_, b)| a.le[3].total_cmp(&b.le[3]))
            .map(|(i, _)| i)
    } else {
        None
    };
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

    let (b_env, b_env_alias) = if grid_data(ctx).is_some() || interfaces(ctx).is_some() {
        (
            buf_with(dev, &environment_data(ctx)).ok_or("density buffer")?,
            buf_with(dev, &env.alias).ok_or("alias buffer")?,
        )
    } else {
        let mut cache = g.env_cache.lock().map_err(|_| "env cache lock")?;
        if let Some(c) = cache.as_ref() {
            if Arc::ptr_eq(&c.env, env) {
                (c.env_px.clone(), c.env_alias.clone())
            } else {
                let env_px = environment_data(ctx);
                let b_env = buf_with(dev, &env_px).ok_or("buffer")?;
                let b_env_alias = buf_with(dev, &env.alias).ok_or("buffer")?;
                *cache = Some(EnvGpuCache {
                    env: Arc::clone(env),
                    env_px: b_env.clone(),
                    env_alias: b_env_alias.clone(),
                });
                (b_env, b_env_alias)
            }
        } else {
            let env_px = environment_data(ctx);
            let b_env = buf_with(dev, &env_px).ok_or("buffer")?;
            let b_env_alias = buf_with(dev, &env.alias).ok_or("buffer")?;
            *cache = Some(EnvGpuCache {
                env: Arc::clone(env),
                env_px: b_env.clone(),
                env_alias: b_env_alias.clone(),
            });
            (b_env, b_env_alias)
        }
    };

    // Contact labels and AS membership depend on the triangle stream,
    // alpha, shadow visibility, and dielectric transitions.
    let classes = surface_classes(ctx, &mats);
    let core = attempt.core && !nodes;
    let scene_key = match still.as_deref_mut() {
        Some(state) if core || state.curves.is_some() => *state.geometry.get_or_insert_with(|| {
            let key = geometry_key(tris, &classes, core);
            state.curves.as_ref().map_or(key, |c| c.geometry_key(key))
        }),
        _ => geometry_key(tris, &classes, core),
    };
    let curves = still.as_ref().and_then(|b| b.curves.as_ref());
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
    // In a scene with ray-dependent window visibility, the direct-light
    // shadow ray and BSDF escape path need not see identical radiance.
    // Match the source's non-tree proposal on ordinary portals only.
    let portal_mode = matches!(sampling.as_deref(), Ok("portal" | "portal-mis" | "portal-diffuse"))
        && still.as_ref().is_some_and(|s| s.limits.is_some())
        && di == 0
        && ls.env_entry.is_some()
        && lights.len() > source_count
        && lights[source_count..].iter().all(|l| l.has_spot == 0);
    let mut card_prob = 0.;
    let area_alias;
    let alias = if card_mode || (portal_mode && sampling.as_deref() == Ok("portal") && !meshl.is_empty()) {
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
    let sun = sun.filter(|_| di == 0);
    if let Some(index) = sun {
        let l = &mut lights[index];
        l.d[0] = (std::f32::consts::TAU * (1. - l.a[3])).recip();
        l.d[1] = if sun_mode.as_deref() == Ok("mis") { 0. } else { 1. };
    }
    // Light edits need fresh selection tables, but not another material
    // pass. Include the per-scene switch that controls layer preparation.
    let material_key = fnv1a_128(&[slice_bytes(&mats), &ctx.transport.directional.to_le_bytes()]);
    let shading_key = fnv1a_128(&[
        &[u8::from(di != 0), distribution as u8],
        slice_bytes(&ls.mesh_center),
        slice_bytes(&[ls.mesh_radius, ls.mesh_power, ls.env_irrad]),
        &material_key.to_le_bytes(),
        slice_bytes(&objinv),
        slice_bytes(&lights),
        slice_bytes(&meshl),
        slice_bytes(&ls.sel_cdf),
        slice_bytes(&ls.sel_pdf),
        slice_bytes(alias),
        slice_bytes(&ls.tri_to_mesh),
    ]);
    let upload_shading = |previous: Option<&ShadingBuffers>,
                          pressure: &mut crate::metal_still::StillPressure|
     -> Result<ShadingBuffers, String> {
        let b_mats = match previous.filter(|p| p.material_key == material_key) {
            Some(p) => p.b_mats.clone(),
            None => material_buffer(g, &mats, ctx, Some(pressure))?,
        };
        Ok(ShadingBuffers {
            key: shading_key,
            material_key,
            b_mats,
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
            b_mesh_alias: buf_with(dev, alias).ok_or("buffer")?,
            b_t2m: buf_with(dev, &ls.tri_to_mesh).ok_or("buffer")?,
        })
    };
    let mut resident = g.scene_cache.lock().map_err(|_| "scene cache lock")?;
    // Publish only a completed scene. All early exits leave the cache empty.
    let mut sc_guard = resident.take();
    let mut cache_hit = false;
    if let Some(sc) = sc_guard.as_mut().filter(|sc| sc.key == scene_key) {
        if sc.shading.key == shading_key {
            cache_hit = true;
        } else {
            // Every pipeline includes AS membership and contact classes in
            // scene_key. Ordinary stills can keep their AS too. No rendered
            // pixels, guide histories or per-frame textures live here.
            sc.shading = upload_shading(Some(&sc.shading), &mut progress.pressure)?;
            cache_hit = true;
            if dbg {
                eprintln!("nb: reused Metal AS, updated shading");
            }
        }
    }
    let mut as_build_cb = None;
    if !cache_hit {
        let (mut flags, partners) = paired_flags(tris, &classes);
        let overlays = crate::contact_pair::mark_overlays(tris, &mut flags, |m| classes[m as usize] == 0);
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
        // Also retain source IDs for coincident opaque surfaces. The
        // regular offset can step through the other object's surface.
        let mut large_geometry = overlays;
        let mut verts: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for (i, t) in tris.iter().enumerate() {
            let k = usize::from(classes[t.mat_idx as usize] & MASKED);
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
        // Validate the corner slots against the most recent full build.
        // Rebuild periodically to bound tree degradation after large edits.
        let source = sc_guard.as_ref().filter(|old| {
            curves.is_none()
                && core
                && old.refits.as_ref().is_some_and(|(n, t)| *n < 8 && t.permits(&verts))
                && old.n_opaque as usize == ids[0].len()
                && old.n_transp == ids[1].len()
        });
        let refits = if let Some((n, t)) = source.and_then(|s| s.refits.as_ref()) {
            Some((n + 1, Arc::clone(t)))
        } else if core && curves.is_none() {
            RefitTopology::build(&verts).map(|t| (0, Arc::new(t)))
        } else {
            None
        };
        if dbg && core {
            eprintln!("nb: still AS refit generation {}", refits.as_ref().map_or(0, |p| p.0));
        }
        let mut accels: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>> = Vec::new();
        let mut vbufs: Vec<Buffer> = Vec::new();
        {
            let cb = g.queue.commandBuffer().ok_or("command buffer")?;
            let ae = cb.accelerationStructureCommandEncoder().ok_or("AS encoder")?;
            let mut scratch_bufs = Vec::new();
            for k in 0..2 {
                if ids[k].is_empty() {
                    continue;
                }
                let vb = buf_with(dev, &verts[k]).ok_or("buffer")?;
                let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                geo.setVertexBuffer(Some(&vb));
                geo.setVertexStride(12);
                geo.setTriangleCount(ids[k].len());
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
                if ids[0].is_empty() || !ids[1].is_empty() {
                    return Err("invalid fiber AS layout".into());
                }
                let stride = curve.stride();
                let keys = curve.control_points();
                let key_stride = stride + if curve.cubic { 2 } else { 0 };
                let indices: Vec<u32> = (0..curve.roots.len())
                    .flat_map(|i| (0..stride - 1).map(move |j| (i * key_stride + j) as u32))
                    .collect();
                let points = buf_with(dev, keys.as_ref()).ok_or("curve points")?;
                let starts = buf_with(dev, &indices).ok_or("curve starts")?;
                let geo = MTLAccelerationStructureCurveGeometryDescriptor::descriptor();
                geo.setCurveBasis(if curve.cubic {
                    MTLCurveBasis::CatmullRom
                } else {
                    MTLCurveBasis::Linear
                });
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
                // indices address two or four consecutive keys on one strand.
                unsafe {
                    geo.setSegmentCount(indices.len());
                    geo.setSegmentControlPointCount(if curve.cubic { 4 } else { 2 });
                    geo.setControlPointCount(keys.len());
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
            progress
                .pressure
                .observe([cb.GPUStartTime(), cb.GPUEndTime()], crate::metal_budget::LIMIT_MS, 0)?;
            as_build_cb = Some(cb);
        }
        let has_transparent = !ids[1].is_empty();
        let has_transmission = classes.iter().any(|c| c & (THIN_SHEET | SOLID_GLASS) != 0);
        sc_guard = Some(SceneGpuCache {
            large_geometry,
            key: scene_key,
            refits,
            accels,
            vbufs,
            b_tris: buf_with(dev, &tri_g).ok_or("buffer")?,
            b_triv: if let Some(curve) = curves {
                // The typed triangle array is followed by float4 controls
                // then float2 root coordinates and one float per key.
                let bytes = [
                    slice_bytes(&tri_v),
                    slice_bytes(&curve.points),
                    slice_bytes(&curve.roots),
                    slice_bytes(&curve.intercepts()),
                ]
                .concat();
                buf_with(dev, &bytes).ok_or("curve shading")?
            } else {
                buf_with(dev, &tri_v).ok_or("buffer")?
            },
            shading: upload_shading(sc_guard.as_ref().map(|old| &old.shading), &mut progress.pressure)?,
            b_p2t: buf_with(dev, &prim_to_tri).ok_or("buffer")?,
            b_partners: buf_with(dev, &partners).ok_or("buffer")?,
            has_transparent,
            n_opaque: ids[0].len() as u32,
            n_transp: ids[1].len(),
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
    // A path has at most 64 steps. The audit shader writes 20 float4 records
    // per step after the regular one-pixel accumulator, indexed by absolute sample.
    let path_bytes = if g.path_log.is_some() {
        if npx != 1
            || spp > 64
            || guide
            || plan.is_some()
            || progress.stride != 0
            || adaptive.is_some()
            || !still.as_ref().is_some_and(|s| s.limits.is_some())
        {
            return Err("path audit requires one fixed prepared pixel and at most 64 samples".into());
        }
        spp as usize * 64 * 20 * 16
    } else {
        0
    };
    let bytes = (npx * 16).max(16);
    // Isolate the diagnostic allocation from the ordinary limit counters
    // and the image planes. Max 32 columns, 4 series and 6 lobe maxima.
    const HIST_WORDS: usize = 4 * 32 + 8;
    const HIST_SHARDS: usize = 1024;
    let histogram = std::env::var("NB_STILL_STAGE_PROBE").as_deref() == Ok("histogram");
    let tail_bytes = 16 + if histogram { HIST_WORDS * HIST_SHARDS * 4 } else { 0 };
    let color_bytes = (npx * if guide { 32 } else { 16 }).max(16) + path_bytes + tail_bytes;
    let need_alloc = acc_guard
        .as_ref()
        .map_or(true, |p| p.cap_px < npx || p.acc_c.length() < color_bytes);
    if need_alloc {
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

    if path_bytes != 0 {
        // The buffer is shared and idle between render attempts under acc_pool.
        unsafe {
            std::ptr::write_bytes(acc_c.contents().as_ptr().cast::<u8>().add(16), 0, path_bytes);
        }
    }
    lap("upload", tp);
    let tp = std::time::Instant::now();
    let limits = still.as_ref().and_then(|s| s.limits);
    let glass_guide = if (crate::pathtracer::physics_reference() || crate::pathtracer::reciprocal_bsdf())
        && ls.mirror_plane[..3].iter().any(|&x| x != 0.)
        && allow_mirror_connection(limits.map_or([0.; 2], |v| v.clamp), &lights[..source_count])
    {
        // A negative signed height distinguishes a plane from a glass cone.
        if ls.mirror_plane[3] > 0. {
            ls.mirror_plane.map(|x| -x)
        } else {
            ls.mirror_plane
        }
    } else if crate::pathtracer::physics_reference() {
        [0.; 4]
    } else if core && has_transmission && neoblender_ir::envvar::var("CORE_GI").as_deref() == Ok("glass") {
        glass_proposal(tris, &mats)
    } else {
        [0.; 4]
    };
    let mut params = Params {
        precise_hit: hit_modes(core, source_query),
        guide_mode: (u32::from(ctx.sharp_caustics) << 9) | (u32::from(ctx.delta_glass) << 6),
        glass_guide,
        fog_box: fog_params(ctx),
        volume_bounces: ctx.volume_bounces,
        medium: medium(ctx),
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
        params.strand_colors_start = strand_colors_start;
        params.curves = [c.stride() as u32, c.material, tris.len() as u32, c.points.len() as u32];
    }
    // With no LightMix layers this word is free in prepared stills.
    if let Some(index) = sun {
        params.pad_g[1] = index as u32 + 1;
    }
    if let Some(config) = limits {
        let [a, b, d] = config.bounces;
        params.transport.diffuse = a;
        params.transport.glossy = b;
        params.transport.transmission = d;
        params.limits = [a, b, d, 1 + (lights.len() - source_count) as u32];
        if let Some(limit) = still.as_ref().and_then(|s| s.transparent_bounces) {
            params.transport.transparent = limit;
            params.transparency = [limit, 1];
        }
        params.ao_factor = still.as_ref().and_then(|s| s.ao_factor).unwrap_or(1.);
        // Low bits are available in the fixed-sample still kernel.
        params.guide_mode |= match neoblender_ir::envvar::var("STILL_PROBE").as_deref() {
            Ok("nee") => 1,
            Ok("balance") => 2,
            Ok("independent") => 4,
            Ok("rr") => 8,
            Ok("lamp") => 16,
            Ok("full") => 32,
            Ok("legacy") => 64,
            Ok("walk-qmc") => 128,
            Ok("dwivedi") => 512,
            Ok("walk-both") => 640,
            Ok("walk-cap") => 1024,
            _ => 0,
        };
        let mode = match sampling.as_deref() {
            // Project local light weights onto the previous shading hemisphere.
            // Use a negative mode so the existing global and card PDFs stay intact.
            Ok("projected") if ctx.fog_density == 0.0 && (path_features & 1) != 0 => -1.,
            Ok("1") => 1.,
            Ok("uniform") => 2.,
            Ok("sky") => 4.,
            Ok("mesh") => 5.,
            Ok("paired") => 6.,
            Ok("guided") => 7.,
            Ok("portal-diffuse") if portal_mode => 11.,
            Ok("portal-mis") if portal_mode => 10.,
            _ if portal_mode => 9.,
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
    let has_volume = ctx.fog_box.as_ref().is_some_and(|b| b.liquid.is_some())
        || (ctx.fog_density > 0.0 && ctx.fog_color.iter().any(|&v| v > 0.0));

    if still.as_ref().is_some_and(|s| s.nodes.iter().any(|(_, p)| p.medium)) {
        params.env_solid |= 4;
    }
    // Graph inputs use UV and texture buffers even with an empty image atlas.
    // The legacy strand closure has no UV program or image buffers of its own.
    let textured = still.as_ref().is_some_and(|s| !s.nodes.is_empty())
        || still.as_ref().is_some_and(|s| !s.spec_levels.is_empty())
        || needs_texture_buffers(ctx);
    let native_input = still.is_none();
    let transient;
    let texture_data = if !textured {
        None
    } else if let Some(state) = still {
        if state.textures.is_none() {
            state.textures = Some(texture_buffers(dev, ctx, Some(&state.spec_levels), &state.alpha_gloss)?);
        }
        state.textures.as_ref()
    } else {
        transient = texture_buffers(dev, ctx, None, &[])?;
        Some(&transient)
    };
    let raster = params.raster_lighting.iter().any(|x| *x != 0.);
    // Mega kernel owns the whole sample loop of each pixel, so layer accumulation
    // needs no atomics and never races a wavefront shadow queue.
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
    let preset = core && trace_preset();
    let use_wf = plan.is_none()
        && !nodes
        && limits.is_none()
        && !scattering
        && !textured
        && match neoblender_ir::envvar::var("WAVEFRONT").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => {
                has_transmission
                    || has_transparent
                    || attempt.split_reference(
                        (reference || preset) && !has_volume && !raster && !nn,
                        film_npx,
                        dev.recommendedMaxWorkingSetSize() as usize,
                    )
            }
        };

    let mut _wf_guard_hold = None;
    // Optional focused adaptive schedule, only for single, complete stills.
    // Do not override convergence minimums or combine the two experiments.
    // Single-scatter grids can opt into two budgets. Their density
    // influences the lighting test independently of the surface guides.
    let fog_pilot = use_wf
        && !has_transmission
        && ctx.volume_bounces == 0
        && ctx.fog_box.as_ref().is_some_and(|b| {
            b.liquid.is_none() && (b.smoke_scale == 0. || (params.single_fog_mode() == 2 && spp <= 256))
        });
    let liquid_pilot = use_wf
        && has_transmission
        && ctx
            .fog_box
            .as_ref()
            .is_some_and(|b| b.liquid.is_some() && b.voxels.is_empty())
        && (512..=4096).contains(&spp);
    let prefix = if core
        && !textured
        && plan.is_none()
        && (!has_volume || fog_pilot || liquid_pilot)
        && !raster
        && (!has_transmission || use_wf)
        && (!has_transparent || liquid_pilot)
        // A padded diagnostic window can exercise the same classifier
        // in the test binary. Release builds always require a complete still.
        && (npx == film_npx || (cfg!(test) && std::env::var_os("NB_VOLUME_PROBE").is_some()))
        && spp >= 64
        && neoblender_ir::envvar::var_os("ADAPTIVE_MIN").is_none()
        && neoblender_ir::envvar::var("CORE_DIFFUSE").as_deref() != Ok("1")
    {
        neoblender_ir::envvar::var("CORE_FOCUS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|x| {
                let range = if liquid_pilot { 64..=256 } else { 4..=96 };
                range.contains(x) && x % 4 == 0 && *x < spp
            })
    } else {
        None
    };
    let minimum = neoblender_ir::envvar::var("ADAPTIVE_MIN").ok();
    let neighbor = crate::metal_still::neighbor_requested(
        minimum.as_deref(),
        neoblender_ir::envvar::var("CORE_NEIGHBOR").as_deref() == Ok("1"),
        has_transmission,
    );
    // Keep the product scheduler and the fused eye kernel on the same
    // eligibility path, including unsupported materials and cameras.
    // The specialized programs precompute unblurred material curves and
    // the photon map has no representation for per-event clamping. Keep
    // authored caustic exclusions and filters on the general wavefront.
    let authored = params.transport.directional != 0;
    let sharp_transport = !authored
        || (params.transport.caustics == 3
            && params.transport.inv_blur == 0.
            && params.transport.direct == 0.
            && params.transport.indirect == 0.);
    let studio_scene = core
        && sharp_transport
        && use_wf
        && has_transmission
        && !has_volume
        && !has_transparent
        && !textured
        && !raster
        && plan.is_none()
        && npx == film_npx
        && glass_guide[3] == 0.
        && caustics::studio_requested()
        && !needs_source_query(cam.eye)
        && !(ctx.delta_glass && ctx.stratify_glass)
        && neoblender_ir::envvar::var_os("PROFILE_PASSES").is_none()
        && caustics::studio_supported(&params, &mats, &lights, spp);
    // The glass scheduler reuses the existing class-A sum, second moment
    // and compacted queue. Never shorten an explicit minimum or a reference.
    let caustic =
        core && has_transmission
            && use_wf
            && !has_volume
            && !has_transparent
            && !textured
            && !raster
            && plan.is_none()
            && npx == film_npx
            && prefix.is_none()
            && neoblender_ir::envvar::var_os("ADAPTIVE_MIN").is_none()
            && neoblender_ir::envvar::var("CORE_DIFFUSE").as_deref() != Ok("1")
            && match neoblender_ir::envvar::var("CAUSTICS_ADAPT").as_deref() {
                Ok("1") => crate::metal_still::short_pilot(spp, neoblender_ir::envvar::var("ADAPTIVE").as_deref().ok())
                    .is_some(),
                Ok("2") => {
                    (ctx.sharp_caustics || studio_scene)
                        && (64..=3072).contains(&spp)
                        && adaptive.is_some()
                        && neoblender_ir::envvar::var("ADAPTIVE")
                            .ok()
                            .and_then(|s| s.parse::<f32>().ok())
                            .is_some_and(|v| v.is_finite() && v > 0.)
                }
                _ => false,
            };
    let early = if core
        && use_wf
        && !caustic
        && !studio_scene
        && !raster
        && !has_volume
        && !has_transparent
        && prefix.is_none()
        && npx == film_npx
        && neoblender_ir::envvar::var("CORE_CHECK_EARLY").as_deref() == Ok("1")
    {
        crate::metal_still::early_check(
            spp,
            neoblender_ir::envvar::var("ADAPTIVE").as_deref().ok(),
            if neighbor { Some("4") } else { minimum.as_deref() },
        )
    } else {
        None
    };
    let first = early.map(|(n, _)| n);
    let neighbor = neighbor && first == Some(4);
    let flat_end = if neighbor {
        match neoblender_ir::envvar::var("CORE_PLANE_STOP").as_deref() {
            Ok("4") => 4,
            Ok("8") => 8,
            _ => 0,
        }
    } else {
        0
    };
    let opaque_batch =
        flat_end != 0 && attempt.recovering() && neoblender_ir::envvar::var("CORE_OPAQUE_BATCH").as_deref() == Ok("1");
    let adaptive = adaptive.or_else(|| early.map(|(_, a)| a)).or_else(|| {
        if !caustic {
            prefix?;
        }
        crate::metal_still::short_pilot(spp, neoblender_ir::envvar::var("ADAPTIVE").as_deref().ok())
    });
    let prefix = prefix.filter(|_| adaptive.is_some());
    // Both uniform camera paths check the same two sample classes at the same boundaries.
    let shared_film = neoblender_ir::envvar::var("UNIFORM_CAMERA").as_deref() == Ok("1");
    if shared_film && (!native_input || neoblender_ir::envvar::var("INSTANCED_NOISE").is_err()) {
        return Err("uniform camera requires a native film and an explicit shared target".into());
    }
    let camera = if (has_volume || shared_film) && native_input {
        neoblender_ir::envvar::var("INSTANCED_NOISE")
            .ok()
            .map(|value| {
                if core
                    || !use_wf
                    || adaptive.is_some()
                    || progress.stride != 0
                    || progress.start != 0
                    || win != crate::pathtracer::Window::full(w, h)
                {
                    return Err("shared camera needs a full native wavefront film without legacy adaptation".into());
                }
                let goal = value.parse::<f32>().map_err(|_| "invalid camera target")?;
                volume_camera::Camera::new(g, spp, goal)
            })
            .transpose()?
    } else {
        None
    };
    let rig = has_volume
        && camera.is_some()
        && !has_transparent
        && !has_transmission
        && !raster
        && di == 0
        && params.curves[0] == 0
        && beam::small_rig(&params, &lights[..source_count]);
    let beam = if rig {
        beam::Beam::prepare(g, &params, tris, &mats, &lights[..source_count])?
    } else {
        None
    };
    // In an opaque, native Wavefront film there is no LightMix storage.
    // The 1-based emitter id also tells the shader when projection is active.
    if rig {
        params.pad_g[1] = beam.as_ref().map_or(0, |b| b.light);
    }
    // Carry the source triangle to the first continuation, including for
    // small-coordinate scenes which do not otherwise need a source query.
    let source_query = source_query || beam.is_some();
    params.precise_hit = hit_modes(core, source_query);
    let adaptive_threshold = camera
        .as_ref()
        .map_or_else(|| adaptive.map_or(0., |a| a.threshold), |c| c.plan.target);
    params.adaptive_threshold = adaptive_threshold;
    // The uniform camera owns the mask and has no inline variance check.
    // Mark its local sample indexing explicitly (see wf_raygen).
    params.adaptive_min_spp = if camera.is_some() {
        u32::MAX
    } else {
        adaptive.map_or(0, |a| a.first_check())
    };
    #[cfg(test)]
    let prefix = crate::metal_still::TEST_PREFIX.get().or(prefix);
    // Geometry edges need more paths than a smooth receiver. A very
    // narrow specular reflection needs a third budget, not the same
    // ceiling on every silhouette. Keep the original fixed-spp path.
    let rim = prefix.is_some() && (fog_pilot || liquid_pilot) && spp >= 1024;
    // On bounded, homogeneous single scattering the free-space beam
    // converges before the receiver. Use the pilot to identify the latter,
    // dilate by a pixel, then run the edge and glint checks as before.
    let receiver = if rim && fog_pilot && prefix.is_some_and(|n| n <= 32) {
        64
    } else {
        0
    };
    // Broad transitions cost less than the specular peaks within them.
    let edge_samples = if liquid_pilot { 320 } else { 896 };
    if rim || (liquid_pilot && prefix.is_some()) {
        params.replay_stride_minus_one |= 2;
    }
    let refinement =
        |key| crate::metal_still::refine_stop(prefix, spp, use_wf, neoblender_ir::envvar::var(key).ok().as_deref());
    let refine = refinement("CORE_REFINE").map(|regular| {
        if has_transmission {
            regular
        } else {
            // Only a shorter second decision. Keep the edge budget and
            // full transmissive sampling plan independent of this hint.
            regular.min(refinement("CORE_OPAQUE_REFINE").unwrap_or(regular))
        }
    });
    // At two samples, the only transmissive case allowed to retire a
    // pixel is a flat, almost black margin outside the entire projected
    // glass extent. With no observed transmission retain the whole film.
    let early_span =
        refine.is_some() && has_transmission && neoblender_ir::envvar::var("CORE_EARLY_SPAN").as_deref() == Ok("1");
    let glass_mode = neoblender_ir::envvar::var("CORE_STABLE");
    let surround = prefix.and_then(|n| {
        if early_span && glass_mode.as_deref() == Ok("3") && n > 2 {
            return Some(2);
        }
        neoblender_ir::envvar::var("CORE_SURROUND")
            .ok()?
            .parse::<u32>()
            .ok()
            .filter(|&k| use_wf && !has_transmission && matches!(k, 4 | 8) && k < n)
    });
    // The former CORE_DIM=4 and opaque SURROUND=2 relied on a dark
    // pilot to stop that very same estimator. Both requests now retain
    // the normal pilot. Bit 1 of the adaptive flags remains reserved.
    // Only opt-in full-frame stills with explicit sample budgets.
    // All variants retain both the second moment and class tests.
    let allocation = if caustic
        && plan.is_none()
        && !reference
        && (studio_scene || neoblender_ir::envvar::var("CAUSTICS_TRANSPORT").as_deref() == Ok("cascade"))
        && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
    {
        neoblender_ir::envvar::var("CAUSTICS_ALLOC")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|v| (1..=5).contains(v))
            .unwrap_or(0)
    } else {
        0
    };
    if allocation != 0 {
        eprintln!("caustic-allocation: {allocation}");
        // This is the light group count only in grouped renders. No
        // group buffers or grouped shaders are used in this still path.
        params.pad_g[1] = allocation;
    }
    // Full-coverage primary dielectric pixels and glossy receivers need
    // not have the same maximum budget. The existing W channel marks
    // them independently of radiance. Keep a common observation schedule.
    if caustic
        && studio_scene
        && plan.is_none()
        && prefix.is_none()
        && !reference
        && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
    {
        if let Some(limit) = neoblender_ir::envvar::var("CAUSTICS_DIELECTRIC_CAP")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|v| (64..spp.min(65536)).contains(v))
            .filter(|v| v.is_power_of_two() || (allocation != 0 && v % 3 == 0 && (v / 3).is_power_of_two()))
        {
            params.pad_g[1] |= limit << 16;
            eprintln!("caustic-primary-budget: {limit}");
        }
    }
    let next_stop = |start: u32| match prefix {
        _ if allocation != 0 => crate::metal_still::glass_mid_stop(start, spp),
        _ if caustic => crate::metal_still::glass_stop(start, spp),
        Some(n) if start < n => surround.filter(|&k| start < k).unwrap_or(n),
        Some(_) if start < receiver => receiver,
        Some(_) if rim && start < edge_samples => edge_samples,
        Some(_) => refine.filter(|&n| start < n).unwrap_or(spp),
        None if neighbor && start == 0 => 1,
        None => crate::metal_still::early_stop(first, start)
            .unwrap_or_else(|| adaptive.map_or(spp, |a| a.next_stop(start, spp)))
            .min(spp),
    };
    let check_now = |done: u32| {
        done < spp
            && if allocation != 0 {
                done >= 16 && crate::metal_still::glass_mid_stop(done - 1, spp) == done
            } else if caustic {
                done >= 16 && done.is_power_of_two()
            } else {
                prefix.map_or_else(
                    || {
                        (neighbor && done == 1)
                            || first.is_some_and(|n| done >= n && matches!(done, 4 | 8))
                            || adaptive.is_some_and(|a| a.is_check(done))
                    },
                    |n| {
                        n == done
                            || done == receiver
                            || (rim && done == edge_samples)
                            || Some(done) == refine
                            || Some(done) == surround
                    },
                )
            }
    };
    if caustic {
        params.guide_mode |= 0x400 | 0x8000;
        params.adaptive_min_spp = 16;
    }
    if let Some(n) = prefix {
        params.guide_mode |= 0x4000;
        if has_transmission && !liquid_pilot {
            params.guide_mode |= 0x8000;
        }
        params.adaptive_min_spp = n.max(receiver);
    }
    // Local in-frame path guiding for unclamped diffuse-to-glass paths.
    // No persistent state, no shared samples across frames/checkpoints.
    let guide_words = 24 + 1057 * (w.div_ceil(16) as usize * h.div_ceil(16) as usize);
    let train = core
        && guide_words <= 32 * 1024 * 1024 // cap the optional histogram at 128 MiB
        && ctx.sharp_caustics
        && use_wf
        && has_transmission
        && !has_volume
        && !has_transparent
        && !raster
        && !textured
        && plan.is_none()
        && npx == film_npx
        && glass_guide[3] == 0.
        && (64..1024).contains(&spp)
        && (adaptive.is_none() || caustic)
        && neoblender_ir::envvar::var("CAUSTICS_GUIDE").as_deref() == Ok("1");
    if core && ctx.delta_glass && ctx.stratify_glass && use_wf && !has_transparent && !train {
        params.guide_mode |= 0x20;
    }

    // Keep still flags out of guide_mode (glass, adaptive and Sobol bits).
    // Fused counters follow *all* planes, including the optional audit data.
    let mut controls = acc_c.clone();
    if histogram && (use_wf || limits.is_none() || u64::from(spp) * npx as u64 * 32 > u64::from(u32::MAX)) {
        return Err("histogram requires a bounded fused prepared still".into());
    }
    let mut offset = color_bytes - tail_bytes;
    if !use_wf {
        params.packed_refine = u32::try_from(offset).map_err(|_| "still counter offset")?;
        // SAFETY: exclusive pool lease, tail allocated and checked above.
        unsafe { std::ptr::write_bytes(controls.contents().as_ptr().cast::<u8>().add(offset), 0, tail_bytes) };
    }
    // An independent four-sample check can otherwise retire rare paths
    // behind the bottle and on its receiver. Use the primary glass span
    // only for the first check. Never change a requested minimum of eight.
    let glass_floor = crate::metal_still::glass_floor(
        first,
        has_transmission,
        neoblender_ir::envvar::var("CORE_GLASS_MIN").ok().as_deref(),
    );
    if glass_floor != 0 {
        params.guide_mode |= 0x8000; // class without the short-pilot bit
        if dbg {
            eprintln!("nb: glass span protected through 8 samples");
            if glass_floor > 8 {
                eprintln!("nb: primary glass protected through {} samples", glass_floor.min(spp));
            }
        }
    }
    // Counters use the dedicated word, never set the caustic bit on ordinary films.
    let hdr_guide = core && use_wf && has_transmission && crate::pathtracer::integrated_hdr_requested();
    if hdr_guide {
        params.replay_stride_minus_one |= 1; // HDR guide bit on the wavefront still path only.
        if dbg {
            eprintln!("nb: integrated HDR path guides");
        }
    }
    let profile_passes = use_wf && neoblender_ir::envvar::var_os("PROFILE_PASSES").is_some();
    // The wavefront queue stores pixel indices. The fused kernel can
    // also consume those indices after a pilot check. A prepared still
    // can opt in at multiple checkpoints. Rebuild from the monotonically
    // shrinking active mask each time. Use the original film coordinate
    // for random numbers and accumulation, even in the final partial row.
    let pack_prepared = limits.is_some()
        && plan.is_none()
        && progress.stride == 0
        && neoblender_ir::envvar::var("CORE_PACK").as_deref() == Ok("1");
    let texture_bands = core
        && attempt.recovering()
        && textured
        && !has_volume
        && plan.is_none()
        && !use_wf
        && neoblender_ir::envvar::var("CORE_BANDS").as_deref() == Ok("bounded");
    // A thin emitter can keep only a few thousand lanes active for many
    // groups. Use the existing compact list and original physical indices.
    let track_emitters = !core
        && use_wf
        && adaptive.is_some()
        && !raster
        && !nodes
        && !crate::pathtracer::physics_reference()
        && can_track_emitters(&params, has_transmission, has_transparent, has_volume)
        && neoblender_ir::envvar::var("STILL_EMITTER_COVERAGE").as_deref() == Ok("1");
    if track_emitters && dbg {
        eprintln!("nb: tracking camera-visible emitters");
    }
    let sparse = !core
        && use_wf
        && adaptive.is_some()
        && !raster
        && !nodes
        && !has_transmission
        && !has_transparent
        && !has_volume
        && params.mesh_entry < 0
        && !crate::pathtracer::physics_reference()
        && params.guide_mode == 0
        && params.flight_guide == 0
        && progress.stride == 0
        && progress.start == 0
        && !attempt.recovering()
        && npx == film_npx
        && neoblender_ir::envvar::var("STILL_SPARSE").as_deref() == Ok("1");
    // Only an opt-in packed, ordinary adaptive film may use the
    // spare non-replay word and the separate primary material tags.
    let specular_budget = adaptive.and_then(|a| {
        if core
            || !use_wf
            || !has_transmission
            || has_volume
            || has_transparent
            || raster
            || nodes
            || nn
            || textured
            || !authored
            || di != 0
            || params.mesh_entry >= 0
            || params.guide_mode != 0
            || params.flight_guide != 0
            || params.replay_stride_minus_one != 0
            || progress.start != 0
            || progress.stride != 0
            || attempt.recovering()
            || npx != film_npx
            || npx > 4_194_304
        {
            return None;
        }
        let from = neoblender_ir::envvar::var("STILL_RESERVE_FROM").ok()?;
        let kind = neoblender_ir::envvar::var("STILL_RESERVE").ok()?;
        if neoblender_ir::envvar::var("STILL_LOBE_LIMIT").as_deref() != Ok("1")
            || neoblender_ir::envvar::var("STILL_SPECIALIZE").as_deref() == Ok("1")
            || crate::pathtracer::physics_reference()
            || !crate::pathtracer::reciprocal_bsdf()
            || !ordinary_lobes(&mats)
            || packed_lobe_limit(mats.iter().map(|m| (m.p1, m.flags, m.proc_))) == 0
        {
            return None;
        }
        let thin = neoblender_ir::envvar::var("STILL_THIN").as_deref() == Ok("1");
        crate::metal_still::SpecularBudget::new(a, spp, &from, &kind, thin)
    });
    // Keep the original convergence test and film groups. A mostly
    // inactive, ordinary opaque film can launch only the surviving
    // indices, avoiding both dead work and a misleading dense rate.
    let pack_opaque = !core
        && use_wf
        && adaptive.is_some()
        && !raster
        && !nodes
        && !has_transmission
        && !has_transparent
        && !has_volume
        && params.mesh_entry < 0
        && !crate::pathtracer::physics_reference()
        && params.guide_mode == 0
        && params.flight_guide == 0
        && progress.stride == 0
        && progress.start == 0
        && !attempt.recovering()
        && npx == film_npx
        && !profile_passes
        && !track_emitters
        && !sparse;
    let compact = (core || pack_opaque || track_emitters || sparse || specular_budget.is_some())
        && (use_wf || prefix.is_some() || pack_prepared || texture_bands)
        // In a bounded medium, the wavefront path queue also has two shadow
        // slots per path. Never compact the fused or unbounded volume path.
        && (!has_volume || (use_wf && ctx.fog_box.is_some()))
        && adaptive.is_some()
        && neoblender_ir::envvar::var("CORE_PACK").as_deref() != Ok("0");
    #[cfg(test)]
    let compact = compact && !crate::metal_still::TEST_DENSE.get();
    let specular_budget = specular_budget.filter(|_| compact);
    let mut adaptive_gpu = (adaptive.is_some() || camera.is_some())
        .then(|| {
            if sparse && compact {
                if dbg {
                    eprintln!("nb: compact opaque still with cached adaptive pipelines");
                }
                AdaptiveGpu::with_reuse(g, npx, true, true)
            } else {
                AdaptiveGpu::new(g, npx, compact)
            }
        })
        .transpose()?;
    if let Some(mask) = adaptive_gpu.as_mut() {
        mask.neighbor = neighbor;
        mask.flat_end = flat_end;
        if flat_end != 0 && !has_transmission {
            mask.plane_edge = match neoblender_ir::envvar::var("CORE_PLANE_EDGE").as_deref() {
                Ok("1") => 1,                                     // eight-pixel ring
                Ok("2") => 2,                                     // two rings, redistribute dim surfaces
                Ok("3") => 3,                                     // one ring, redistribute dim surfaces
                Ok("4") => 4,                                     // two rings, retain original dim threshold
                Ok("5") if spp >= 32 && progress.start == 0 => 5, // flat surface between opposed edges
                _ => 0,
            };
            if dbg && mask.plane_edge != 0 {
                eprintln!("nb: plane edge mode={}", mask.plane_edge);
            }
        }
        if dbg && flat_end > 0 {
            eprintln!("nb: plane samples={flat_end} sparse_batch={opaque_batch}");
        }
        mask.glass_floor = glass_floor;
        mask.interior =
            glass_floor == 48 && hdr_guide && neoblender_ir::envvar::var("CORE_GLASS_INTERIOR").as_deref() == Ok("1");
        if dbg && mask.interior {
            eprintln!("nb: fixed 48 for sparse glass interiors");
        }
        if dbg && neighbor {
            eprintln!("nb: neighbor allocation before split checks");
        }
        mask.error_aware = refine.is_some()
            && prefix.is_some_and(|p| p >= 8)
            && use_wf
            && neoblender_ir::envvar::var("CORE_ERROR").as_deref() == Ok("1");
        if dbg && mask.error_aware {
            eprintln!("nb: adaptive relative error active");
        }
        if refine.is_some() && has_transmission {
            // Keep these flags local to the adaptive mask. The upper
            // guide bits encode the Sobol offset.
            mask.early_span = early_span;
            mask.stable_glass = matches!(glass_mode.as_deref(), Ok("1" | "2" | "3"));
            mask.bright_glass = early_span && matches!(glass_mode.as_deref(), Ok("2" | "3"));
        }
    }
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
    let diagnostic = (core || track_emitters)
        .then(|| neoblender_ir::envvar::var("CORE_DIAGNOSTICS").ok())
        .flatten()
        .filter(|mode| core || matches!(mode.as_str(), "1" | "encoders"));
    // Short replays only. A failed command identifies the individual dispatch
    // and bounce. Never use these serialized times as production results.
    let isolate_stages = use_wf && diagnostic.as_deref() == Some("stages");
    // Keep one command buffer per wavefront batch but request execution
    // status per encoder. Unlike "stages", no CPU fence between bounces.
    let stage_encoders = use_wf && !profile_passes && diagnostic.as_deref() == Some("encoders");
    let details = (isolate_stages || stage_encoders || diagnostic.as_deref() == Some("1")).then(|| {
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
    // The opt-in emitter path also runs with CORE=0. Retire the command
    // before reusing the queues and control words, including the dense
    // prefix. Don't change the film's accumulation group to do so.
    let mut passes = Passes::new(
        attempt,
        dbg || profile_passes,
        reference,
        progress.backed_off || track_emitters,
    );
    // The next grid depends on the completed interval, including for
    // ordinary non-core films. No speculative backlog on the desktop.
    passes.isolate();
    passes.pressure = progress.pressure;
    // A fresh compact pilot is mandatory. Never reroute a resumed film,
    // animation or diagnostic through a different intersection pipeline.
    let walk = glass_walk() != 0
        && compact
        && attempt.recovering()
        && hdr_guide
        && glass_floor == 8
        && progress.start == 0
        && spp >= 64
        && film_npx == npx
        && params.max_bounce <= 12
        && !has_transparent
        && !has_volume
        && !source_query
        && !raster
        && !textured
        && di == 0
        && !profile_passes
        && diagnostic.is_none()
        && neoblender_ir::envvar::var("CORE_GLASS_ERROR").as_deref() == Ok("1");
    if (flat_end > 0 || walk)
        && attempt.recovering()
        && neoblender_ir::envvar::var("CORE_PACE_BUSY").as_deref() == Ok("1")
    {
        passes.count_serial_gpu_time();
        if dbg {
            eprintln!("nb: serial active time, 5 ms burst, 10 ms wall guard");
        }
    }
    if details.is_some() {
        passes.isolate();
        if track_emitters && compact {
            let mask = adaptive_gpu.as_mut().ok_or("missing emitter mask")?;
            mask.index_readback = Some(buf_with(dev, &vec![0u32; npx]).ok_or("emitter index staging")?);
        }
    }
    let mut pass_labels = Vec::new();
    // Retain indices only for the debug counters. Never split the eye
    // dispatches or add additional synchronization for profiling.
    let mut eye_checks = Vec::new();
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
        let transport_eligible = core
            && sharp_transport
            && use_wf
            && !train
            && params.guide_mode & 0x20 == 0
            && has_transmission
            && !has_volume
            && !has_transparent
            && !raster
            && !textured
            && plan.is_none()
            && npx == film_npx
            && glass_guide[3] == 0.;
        let transport = if transport_eligible && ctx.sharp_caustics {
            caustics::plan(&params, tris, &mats, &lights)
        } else {
            None
        };
        // Mirror-only specialization of the fused walk. It has its own
        // PSO and never shares a photon table or a guide with the glass paths.
        let plane = if core
            && sharp_transport
            && ctx.sharp_caustics
            && ctx.delta_glass
            && !has_transmission
            && !has_volume
            && !has_transparent
            && !train
            && !raster
            && !textured
            && plan.is_none()
            && npx == film_npx
            && !profile_passes
            && !needs_source_query(cam.eye)
            && neoblender_ir::envvar::var("CAUSTICS_MIRROR").as_deref() != Ok("0")
        {
            caustics::mirror_plane(&params, tris, &mats, &lights, spp)
        } else {
            None
        };
        let mirror = plane.is_some();
        let studio = mirror || (transport_eligible && studio_scene);
        let directions = !mirror && studio && neoblender_ir::envvar::var("CAUSTICS_DIRECTIONS").as_deref() == Ok("1");
        let curves = if studio
            && params.transport.inv_blur == 0.
            && !mirror
            && mats.len() <= 4096
            && neoblender_ir::envvar::var("CAUSTICS_CURVES").as_deref() == Ok("1")
        {
            eprintln!("caustic-curves: {} materials", mats.len());
            Some(buf_with(dev, &caustics::studio_curves(&mats, authored)).ok_or("studio curves")?)
        } else {
            None
        };
        let eye_clock = std::time::Instant::now();
        let eye = if studio {
            if let Some(nh) = plane {
                params.glass_guide = nh;
            }
            if !mirror && !directions && neoblender_ir::envvar::var("CAUSTICS_CHORD").as_deref() == Ok("1") {
                if let Some(ball) = caustics::interior_ball(tris, &mats, &lights) {
                    params.glass_guide = ball;
                    params.pad_g[1] |= 32;
                    eprintln!("caustic-chord: radius {}", ball[3].sqrt());
                }
            }
            if !mirror && params.aperture == 0. {
                match neoblender_ir::envvar::var("CAUSTICS_PINHOLE").as_deref() {
                    Ok("1") => {
                        params.pad_g[1] |= 64;
                        eprintln!("caustic-pinhole: camera lobe");
                    }
                    Ok("2") => {
                        params.pad_g[1] |= 64 | 128;
                        eprintln!("caustic-pinhole: camera direction");
                    }
                    Ok("3") if !directions => {
                        params.pad_g[1] |= 64 | 256;
                        eprintln!("caustic-pinhole: BSDF to glass");
                    }
                    Ok("4") if !directions => {
                        params.pad_g[1] |= 64 | 512;
                        eprintln!("caustic-pinhole: camera to glass");
                    }
                    Ok("5") if !directions => {
                        params.pad_g[1] |= 64 | 1024;
                        eprintln!("caustic-pinhole: stratified glass survival");
                    }
                    _ => {}
                }
            }
            if params.pad_g[1] & 64 != 0 && !mirror && params.aperture == 0. {
                if let Ok(n @ (4 | 8)) = neoblender_ir::envvar::var("CAUSTICS_ORDER")
                    .unwrap_or_default()
                    .parse::<u32>()
                {
                    params.pad_g[1] |= n << 11;
                    eprintln!("caustic-order: {n} samples");
                } else if !directions
                    && prefix.is_none()
                    && spp % 16 == 0
                    && neoblender_ir::envvar::var("CAUSTICS_ORDER").as_deref() == Ok("cross")
                {
                    params.pad_g[1] |= 1 << 15;
                    eprintln!("caustic-order: 16 samples across dispatches");
                }
            }
            if !mirror
                && !directions
                && params.pad_g[1] & 1024 == 0
                && neoblender_ir::envvar::var("CAUSTICS_CONDITIONAL").as_deref() == Ok("1")
            {
                params.pad_g[1] |= 2048;
                eprintln!("caustic-conditional: integrate glass survival");
            }
            if !mirror && neoblender_ir::envvar::var("CAUSTICS_FINE").as_deref() == Ok("1") {
                params.guide_mode |= 1;
            }
            // Studio has no alpha transparency, raster import or volume grids. Its unused
            // function constants specialize direct-light and compensation
            // code only. A different class must never reuse a cached PSO.
            let class = if curves.is_some()
                && crate::pathtracer::reciprocal_bsdf()
                && params.transport.inv_blur == 0.
                && neoblender_ir::envvar::var("CAUSTICS_SPECIALIZE").as_deref() == Ok("1")
            {
                caustics::studio_class(&mats).min(if ctx.delta_glass { 3 } else { 2 })
            } else {
                0
            };
            if class != 0 {
                eprintln!("caustic-specialized: class={class}");
            }
            // No volumes in studio. Its volume function constant selects
            // R7's directional model, so the cache must also distinguish it.
            static STUDIO: [OnceLock<Result<Pso, String>>; 22] = [const { OnceLock::new() }; 22];
            if !mirror && neoblender_ir::envvar::var("CAUSTICS_STRATIFY").as_deref() == Ok("1") {
                params.guide_mode |= 0x20;
                if neoblender_ir::envvar::var("CAUSTICS_PAIR").as_deref() == Ok("1") {
                    params.pad_g[1] |= 16;
                    eprintln!("caustic-pair: two-coordinate VNDF");
                }
            }
            eprintln!(
                "caustic-eye: {} lights={} aperture={}",
                if mirror { "mirror" } else { "studio" },
                lights.len(),
                params.aperture
            );
            Some(
                STUDIO[11 * usize::from(authored)
                    + if mirror {
                        10
                    } else {
                        usize::from(directions) + 2 * (usize::from(curves.is_some()) + class)
                    }]
                .get_or_init(|| {
                    g.make_spec_pso_features(
                        "studio_eye",
                        class == 3,
                        authored,
                        !mirror,
                        curves.is_some(),
                        class >= 1,
                        false,
                        false,
                        class == 2,
                        true,
                        ShadeSpec::default(),
                        directions,
                        false,
                        0,
                    )
                })
                .as_ref()
                .map_err(Clone::clone)?,
            )
        } else if !needs_source_query(cam.eye)
            && !profile_passes
            && transport.as_ref().is_some_and(|map| map.fused(&params, spp))
        {
            static EYE: OnceLock<Result<Pso, String>> = OnceLock::new();
            eprintln!("caustic-eye: fused");
            Some(
                // R6's reciprocal residual calls eval_lobe, which uses
                // FC_HAS_TRANSMISSION even in the compact camera walk.
                EYE.get_or_init(|| g.make_spec_pso("caustic_eye", false, false, true))
                    .as_ref()
                    .map_err(Clone::clone)?,
            )
        } else {
            None
        };
        if dbg && eye.is_some() {
            lap("eye pipeline", eye_clock);
        }
        let wf_clock = std::time::Instant::now();
        // A fused eye never dispatches the separate intersection, material
        // or shadow passes. A studio eye generates rays as well. Only the
        // reduction is shared in that case, with exactly the same PSO.
        let lean = eye.is_some() && !mirror && neoblender_ir::envvar::var("CAUSTICS_LEAN").as_deref() == Ok("1");
        let direct = lean && studio;
        let wfc = if direct { None } else { Some(g.wf_common()?) };
        let resolve = if let Some(common) = wfc {
            &common.resolve
        } else {
            static RESOLVE: OnceLock<Result<Pso, String>> = OnceLock::new();
            RESOLVE
                .get_or_init(|| g.make_plain_pso("wf_resolve"))
                .as_ref()
                .map_err(Clone::clone)?
        };
        let fixed = fixed_reference_enabled()
            || neoblender_ir::envvar::var("CORE_LOBES")
                .map_or_else(|_| preset && !crate::pathtracer::physics_reference(), |x| x == "1");
        let sort = core
            && sort_opaque_paths(has_transmission, has_transparent, has_volume, di == 0)
            && neoblender_ir::envvar::var("CORE_SORT").map_or_else(|_| preset, |x| x == "hits");
        if sort {
            params.packed_refine |= 2; // SORT_OPAQUE
        }
        if dbg {
            eprintln!(
                "nb: trace preset={preset} fixed={fixed} sort_hits={sort} materials={}",
                material_specialization()
            );
            eprintln!(
                "nb: transport reference={} reciprocal={} unclamped={} filter_glossy={}",
                crate::pathtracer::physics_reference(),
                crate::pathtracer::reciprocal_bsdf(),
                crate::pathtracer::physics_unclamped(),
                crate::pathtracer::filter_glossy()
            );
        }
        // The scene owns its directional BSDF, including blur and caustic
        // exclusions. Only specialize the already selected closure model.
        // The caustic proposal and delta helpers address packed slot zero.
        let simple = !ctx.delta_glass && !train && !studio && transport.is_none();
        let can_specialize = !core
            && authored
            && simple
            && di == 0
            && !has_volume
            && !has_transparent
            && !textured
            && !raster
            && !nodes
            && ordinary_lobes(&mats)
            && crate::pathtracer::reciprocal_bsdf();
        let directional = can_specialize && neoblender_ir::envvar::var("STILL_SPECIALIZE").as_deref() == Ok("1");
        let lobe_limit = if can_specialize
            && has_transmission
            && !directional
            && !walk
            && !crate::pathtracer::physics_reference()
            && progress.stride == 0
            && neoblender_ir::envvar::var("STILL_LOBE_LIMIT").as_deref() == Ok("1")
        {
            packed_lobe_limit(mats.iter().map(|m| (m.p1, m.flags, m.proc_)))
        } else if can_specialize
            && !has_transmission
            && !directional
            && !track_emitters
            && !walk
            && !crate::pathtracer::physics_reference()
            && progress.stride == 0
            && !attempt.recovering()
            && !lean
            && !preset
            && flat_end == 0
            && neoblender_ir::envvar::var("STILL_OPAQUE_LOBES").as_deref() == Ok("1")
            && !matches!(neoblender_ir::envvar::var("CORE_RECT").as_deref(), Ok("1" | "2"))
        {
            opaque_lobe_limit(mats.iter().map(|m| (m.p1, m.flags, m.proc_)))
        } else {
            0
        };
        let mut shade = ShadeSpec::for_still(
            directional || (core && simple && fixed && ordinary_lobes(&mats)),
            match neoblender_ir::envvar::var("CORE_RECT").as_deref() {
                _ if directional => 1,
                Ok("2") if core && di == 0 && !has_transmission && !has_volume => 2,
                Ok("1" | "2") if core && di == 0 => 1,
                // Constant loop bounds, same light proposals and PDFs.
                Err(_) if preset && di == 0 && !has_transmission && !has_volume => 1,
                _ => 0,
            },
            &lights,
            params.n_sel,
        );
        shade.directional = directional || lobe_limit != 0;
        shade.lobe_limit = lobe_limit;
        if dbg && lobe_limit != 0 {
            eprintln!("nb: packed directional lobe limit={lobe_limit}");
        }
        shade.emitters = track_emitters;
        if dbg && directional {
            eprintln!("nb: specialized directional BSDF");
        }
        let inline = if walk {
            3
        } else if glass_walk() == 0
            && flat_end != 0
            && !sort
            && !raster
            && !source_query
            && !profile_passes
            && diagnostic.is_none()
            && sort_opaque_paths(has_transmission, has_transparent, has_volume, di == 0)
        {
            inline_mode()
        } else {
            0
        };
        shade.inline_rays = inline != 0;
        if dbg && walk {
            eprintln!("nb: glass walk steps={} depth={}", glass_walk(), params.max_bounce);
        } else if dbg && shade.inline_rays {
            eprintln!("nb: in-shade opaque mode={inline}");
        }
        if shade.rect_entries != 0 && neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!(
                "nb: fixed local entries {} projected {}",
                shade.rect_entries, shade.projected
            );
        }
        let field = if params.single_fog_mode() == 2 && !crate::pathtracer::physics_reference() {
            grid_data(ctx).and_then(|d| density_texture(dev, d))
        } else {
            None
        };
        let wfs = if lean {
            None
        } else {
            Some(g.wf_spec(
                has_transparent,
                has_volume,
                has_transmission,
                raster,
                di != 0,
                source_query,
                shade,
                transport.is_some(),
                params.medium.liquid_offset != 0,
                if rig {
                    RIG_FOG
                } else if field.is_some() {
                    3
                } else {
                    params.single_fog_mode()
                },
            )?)
        };
        if dbg && eye.is_some() {
            lap("wf pipelines", wf_clock);
        }
        let wf_cap = attempt.wavefront_capacity(dev.recommendedMaxWorkingSetSize() as usize);
        // A window fits several of the full frame's passes into one; wf_resolve still adds them pass by pass.
        let film_batch = attempt.batch(wf_cap, film_npx, spp);
        let max_b = if core
            && adaptive.is_none()
            && plan.is_none()
            && !has_volume
            && !progress.backed_off
            && diagnostic.is_none()
            && neoblender_ir::envvar::var("CORE_BUNDLE").as_deref() == Ok("1")
        {
            attempt.bundled_batch(wf_cap, npx, spp, film_batch, progress.stride)
        } else {
            attempt.batch(wf_cap, npx, spp)
        };
        batch = film_batch.max(max_b / film_batch * film_batch);
        if compact || batch > film_batch {
            params.sample_group = film_batch;
        }
        let need_paths = npx * batch as usize;
        // Plain wavefront stills have no cross-strip state. The whole film
        // retains its batch size, but each command reuses the same queue.
        // Volume history, compact passes and specialized eye programs have
        // their own indexing, launch limits and checkpoint rules.
        let local =
            !core && !compact && !has_volume && !attempt.recovering() && eye.is_none() && !train && !profile_passes;
        let queue_limit = if local {
            neoblender_ir::envvar::var("WF_TILE_PATHS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(if need_paths <= 393_216 {
                    0
                } else {
                    crate::metal_still::TRACE_PATHS
                })
        } else {
            0
        };
        #[cfg(test)]
        let queue_limit = if local {
            crate::metal_still::TEST_BUDGET
                .get()
                .map_or(queue_limit, |n| n as usize)
        } else {
            queue_limit
        };
        let queue_paths = crate::metal_still::queue_capacity(w as usize, npx, batch as usize, queue_limit);
        let tiled = queue_paths < need_paths;
        if dbg {
            eprintln!("nb: wavefront queue paths={queue_paths} full={need_paths} tiled={tiled}");
        }
        // Full stills only. Adaptive/classification buffers have independent
        // meanings. No previous-frame or reference image is involved.
        let flight_history = if core
            && has_transparent
            && params.medium.liquid[1][3] > 0.
            && progress.stride == 0
            && s0 == 0
            // The liquid pilot never uses half-buffer error. History
            // collection must finish before the first compact dispatch.
            && (adaptive_gpu.is_none() || (liquid_pilot && prefix.is_some()))
            && params.volume_bounces > 0
            && spp >= 16
        {
            // Bit 9 of guide_mode is sharp_caustics, independent of this allocation.
            params.flight_guide = 1;
            // Two accumulators per pixel. In capped mode cache the prior
            // separately and share scratch with the separable pilot filter.
            let slots = if crate::pathtracer::physics_unclamped() {
                2 * npx + need_paths
            } else {
                3 * npx + need_paths.max(2 * npx)
            };
            Some(
                dev.newBufferWithLength_options(slots * 16, MTLResourceOptions::StorageModePrivate)
                    .ok_or("volume guide allocation failed")?,
            )
        } else {
            None
        };
        // History scratch is indexed by the dense film, never by a packed lane.
        let history_stop = prefix.unwrap_or(128).min(128);
        let pilot = crate::pathtracer::volume_pilot_samples(params.medium.liquid_offset != 0).min(history_stop);
        let update_flight = if !crate::pathtracer::physics_unclamped() && flight_history.is_some() {
            Some(
                wfc.ok_or("flight guide requires wavefront pipelines")?
                    .flight
                    .get_or_init(|| {
                        Ok([
                            g.make_plain_pso("wf_flight_rows")?,
                            g.make_plain_pso("wf_flight_columns")?,
                        ])
                    })
                    .as_ref()
                    .map_err(|e| e.clone())?,
            )
        } else {
            None
        };
        let need_shadows = if has_volume { queue_paths * 2 } else { queue_paths };
        let mut wf_guard = g.wf_pool.lock().map_err(|_| "wf pool lock")?;
        let need_alloc = wf_guard.as_ref().map_or(true, |p| {
            if direct {
                p.outs.length() < queue_paths * 32
            } else {
                p.cap_paths < queue_paths || p.shadows.length() < need_shadows * 48
            }
        });
        if need_alloc {
            let mk = |bytes: usize| {
                dev.newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
                    .ok_or("wf buffer")
            };
            // A reduced pool advertises zero wavefront capacity, so
            // ordinary still and movie paths cannot reuse its empty queues.
            let outs = mk(queue_paths * 32)?;
            let capacity = if direct { 0 } else { queue_paths };
            let need_shadows = if direct { 0 } else { need_shadows };
            *wf_guard = Some(WfPool {
                cap_paths: capacity,
                rays: mk(capacity * 32)?,
                hits: mk(capacity * 16)?,
                states: mk(capacity * 48)?,
                outs,
                shadows: mk(need_shadows * 48)?,
                shadows_p: mk(need_shadows * 16)?,
                q_a: mk(capacity * 4)?,
                q_b: mk(capacity * 4)?,
                q_exact: mk(capacity * 4)?,
                ctrl: mk(96)?,
            });
        }
        let wf = wf_guard.as_ref().unwrap();
        let max_steps = params.transport.steps(
            ctx.max_bounce,
            has_transparent,
            has_transmission || (has_volume && ctx.volume_bounces > 0),
            crate::pathtracer::physics_reference(),
        );
        if lean {
            eprintln!("caustic-lean: direct={direct} output_bytes={}", wf.outs.length());
        }
        if dbg {
            eprintln!(
                "hb: metal wf    shade_tg {} tris {} (transparent {}, trans {}, vol {}, steps {}, batch {}, adapt {:.3}, cache_hit {})",
                eye.unwrap_or_else(|| &wfs.unwrap().shade).maxTotalThreadsPerThreadgroup(),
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
        // wf_init resets only the first 20 words. The optional tail holds
        // one total, 32 row masses and a 32x32 conditional PMF per tile.
        let guide = if directions {
            caustics::direction_map(tris, &mats)
        } else {
            None
        };
        let ctrl = if let Some(map) = guide {
            params.guide_mode |= 2;
            map.build(g, sc, params)?
        } else if let Some(transport) = transport {
            let flags = transport.flag();
            params.guide_mode |= flags;
            if flags & 2 != 0 && neoblender_ir::envvar::var("CAUSTICS_STRATIFY").as_deref() == Ok("1") {
                params.guide_mode |= 0x20;
            }
            if flags == 2 {
                eprintln!("caustic-single: BSDF only");
                buf_with(dev, &[0u32; 24]).ok_or("still controls")?
            } else {
                if neoblender_ir::envvar::var("CAUSTICS_SINGLE").as_deref() == Ok("1") {
                    params.guide_mode |= 2;
                }
                transport.build(g, sc, params)?
            }
        } else if train {
            params.guide_mode |= 0x80;
            buf_with(dev, &vec![0u32; guide_words + 4]).ok_or("caustic guide allocation")?
        } else if let Some(b) = specular_budget {
            debug_assert!(lobe_limit != 0 && compact && eye.is_none());
            params.replay_stride_minus_one = b.word();
            if dbg {
                eprintln!("nb: specular reserve from={} mask={} cap={spp}", b.first, b.mask);
            }
            // wf_init owns words 0..20. The final four words are always
            // reserved for the shared fault counters, including short films.
            buf_with(dev, &vec![0u32; 24 + npx]).ok_or("specular tag allocation")?
        } else {
            buf_with(dev, &[0u32; 24]).ok_or("still controls")?
        };
        // Caustic map headers already use words 20..24. All still control
        // allocations provide a dedicated shared tail outside those tables.
        controls = ctrl.clone();
        offset = ctrl.length() - 16;
        params.packed_refine |= u32::try_from(offset).map_err(|_| "wavefront counter offset")?;
        // SAFETY: this shared tail is outside caustic and dispatch state.
        unsafe { std::ptr::write_bytes(controls.contents().as_ptr().cast::<u8>().add(offset), 0, 16) };
        if dbg && eye.is_some() {
            lap("before walk", tp);
        }
        let mut shaded_paths = 0u64;
        let mut live = npx;
        let serial_tiles = track_emitters
            || (attempt.recovering() && (core || neoblender_ir::envvar::var_os("CORE_TRACE_PATHS").is_some()));
        let path_cap = if serial_tiles {
            neoblender_ir::envvar::var("CORE_TRACE_PATHS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(crate::metal_still::TRACE_PATHS)
                .clamp(32_768, crate::metal_still::TRACE_PATHS)
        } else if tiled {
            queue_paths
        } else {
            0
        };
        let path_cap = if track_emitters {
            path_cap.min(crate::metal_still::EMITTER_PATHS)
        } else {
            path_cap
        };
        // A short, already-serial opaque pass can run the error check
        // behind its final resolve. Keep emitter checks separate.
        let serial_join = serial_tiles
            && !track_emitters
            && ((flat_end > 0 && !has_transmission) || walk)
            && !profile_passes
            && diagnostic.is_none()
            && neoblender_ir::envvar::var("CORE_JOIN_CHECK").as_deref() == Ok("1");
        // On ordinary opaque films the last strip and its short
        // convergence check can retire together on one fence.
        let join = serial_join
            || (!serial_tiles
                && !profile_passes
                && diagnostic.is_none()
                && !has_transmission
                && !has_transparent
                && !has_volume
                && adaptive_gpu.is_some());
        let overlap = serial_join && neoblender_ir::envvar::var("CORE_OVERLAP").as_deref() == Ok("1");
        let split_gap = overlap && neoblender_ir::envvar::var("CORE_DEADLINE").as_deref() == Ok("1");
        if overlap {
            passes.overlap_encoding(split_gap);
        }
        let clock = serial_tiles && dbg && neoblender_ir::envvar::var("CORE_CLOCK").as_deref() == Ok("1");
        let bound = (serial_join
            && !sort
            && !source_query
            && inline == 0
            && !raster
            && sort_opaque_paths(has_transmission, has_transparent, has_volume, di == 0)
            && neoblender_ir::envvar::var("CORE_BOUND").as_deref() == Ok("1"))
        .then(|| g.opaque_bindings())
        .transpose()?;
        if bound.is_some() && dbg {
            eprintln!("nb: shared opaque bindings");
        }
        // Preserve the sampler, path cap, queue length, physical pixel and
        // summation order. Only change the order compact paths reach the
        // hardware. A separate dense launch is still coherent in image space.
        let packets = if walk {
            match neoblender_ir::envvar::var("CORE_GLASS_PACKETS").as_deref() {
                Ok("row") => 1,
                Ok("64") => 6,
                Ok("256") => 8,
                _ => 0,
            }
        } else {
            0
        };
        if packets != 0 && dbg {
            eprintln!("nb: coherent compact packets shift={packets}");
        }
        let mut encode_ms = 0.;
        let mut commit_ms = 0.;
        let mut wait_ms = 0.;
        let mut joined = 0;
        // Pilot budgets require the same short serial commands and soft limit as
        // deep glass. Never enable the mask on an unbounded or resumed stream.
        let glass_error = serial_tiles
            && glass_floor == 8
            && hdr_guide
            && s0 == 0
            && spp >= 64
            && adaptive_gpu.is_some()
            && neoblender_ir::envvar::var("CORE_GLASS_ERROR").as_deref() == Ok("1");
        // The one-sample pilot is independent of the ordinary four-sample
        // split, and is allowed only on the exterior of the glass span.
        let margin = glass_error
            && walk
            && first == Some(4)
            && neoblender_ir::envvar::var("CORE_GLASS_MARGIN").as_deref() == Ok("1");
        let next_stop = |start| if margin && start == 0 { 1 } else { next_stop(start) };
        let check_now = |done| (margin && done == 1) || check_now(done);
        if let Some(mask) = adaptive_gpu.as_mut() {
            mask.glass_error = glass_error;
            if margin {
                mask.neighbor = true;
                if dbg {
                    eprintln!("nb: exterior glass pilot with padded span");
                }
            }
            if walk && glass_error && spp >= 96 {
                mask.terminal_budget = match neoblender_ir::envvar::var("CORE_GLASS_BALANCE").as_deref() {
                    Ok("32") => 32,
                    Ok("48") => 48,
                    _ => 0,
                };
                if dbg && mask.terminal_budget != 0 {
                    eprintln!("nb: glass terminal={} primary=32/64", mask.terminal_budget);
                }
            }
        }
        let guarded_glass = serial_tiles && (glass_floor >= 48 || glass_error);
        if walk && !glass_error {
            return Err("glass walk requires a bounded pilot".into());
        }
        let path_cap = if walk {
            // Even the pilot uses the smaller refill limit.
            path_cap.min(crate::metal_still::GLASS_REFILL)
        } else if guarded_glass {
            crate::metal_still::glass_tile_cap(path_cap, s0)
        } else {
            path_cap
        };
        let soft_ms = if guarded_glass {
            crate::metal_still::GLASS_SOFT_MS
        } else if serial_tiles {
            crate::metal_still::TRACE_SOFT_MS
        } else {
            crate::metal_budget::LIMIT_MS
        };
        let mut glass_refill = (0usize, 0usize, 0f64);
        let mut scheduler = if serial_tiles {
            let grow = !guarded_glass && core && neoblender_ir::envvar::var("CORE_TILE_ADAPT").as_deref() == Ok("1");
            crate::metal_budget::Budget::guarded(path_cap, grow)
        } else {
            crate::metal_budget::Budget::wave(has_transmission || has_volume || has_transparent)
        };
        let mut budget = scheduler.paths(1);
        let mut floor = budget;
        let mut increases = 0_u32;
        let mut next_row = 0;
        let mut pass_cap = 0;
        let mut was_packed = false;
        let mut tile_count = 0usize;
        let mut max_paths = 0usize;
        let mut max_ms = 0f64;
        while s0 < stop {
            params.sample_start = s0;
            // Keep the original film's reduction order and never cross a
            // convergence check, even if two passes now fit in one dispatch.
            // Spatial coherence matters more than compaction for a nearly full frame.
            let packed = compact && live <= if pack_opaque { npx / 3 } else { npx * 3 / 4 };
            if packed && !was_packed && !serial_tiles {
                scheduler.restrict(1 << 19);
            }
            was_packed = packed;
            let lanes = if packed { live } else { npx };
            let total_rows = lanes.div_ceil(w as usize);
            params.pad_g[0] = if packed { live as u32 } else { 0 };
            let coherent = packed && packets != 0;
            params.transport.packet_shift = if coherent { packets } else { 0 };
            // Freeze the depth across a pass, even if the previous
            // strip made the serial scheduler change its row budget.
            if next_row == 0 {
                pass_cap = budget.min(need_paths);
            }
            let samples = if pack_opaque {
                batch
            } else if track_emitters || specular_budget.is_some_and(|b| s0 < b.first) {
                // Do not combine additional groups at the sparse transition.
                // The same physical pixels get the same ordered samples.
                film_batch
            } else if packed {
                let packed_samples = attempt.packed_batch(need_paths, live, spp, film_batch);
                if specular_budget.is_some() {
                    // Do not combine groups above one million live paths.
                    // Keep the original film group and pool capacity limits.
                    let groups = (1_048_576 / live.max(1) / film_batch as usize).clamp(1, 4);
                    packed_samples.min(groups as u32 * film_batch)
                } else if sparse {
                    // Repack at most two complete groups. The original pool
                    // and the next convergence boundary still cap work, and
                    // wf_resolve_range adds each film group separately.
                    packed_samples.min(2 * film_batch)
                } else if has_volume {
                    // A sparse set of surviving rays may concentrate on
                    // refractive edges. Limit work per encoder as well as
                    // queue capacity. Never change the reduction group.
                    // A small tail can combine more *groups* while still
                    // staying inside the existing four-group path allowance
                    // for a full 128k edge pass. No extra allocation,
                    // no change to sample order, or to the dense pass.
                    let groups = if (rim || liquid_pilot) && prefix.is_some() {
                        (524288 / live.max(1) / film_batch as usize).clamp(4, 32) as u32
                    } else {
                        4
                    };
                    packed_samples.min(film_batch * groups)
                } else if walk && film_batch == 1 {
                    crate::metal_still::walk_batch(packed_samples, w as usize, pass_cap)
                } else if opaque_batch {
                    crate::metal_still::opaque_batch(packed_samples, live, pass_cap, film_batch, spp)
                } else {
                    packed_samples
                }
            } else {
                batch
            };
            // A region may fit many film samples into one batch. Do not
            // skip the refresh that would run at this sample in a still.
            let mut until = next_stop(s0);
            if let Some(b) = specular_budget {
                until = b.next_stop(s0, until, spp);
            }
            if update_flight.is_some() && s0 < history_stop {
                until = until.min((s0 + 1).next_power_of_two().max(pilot));
            }
            params.sample_count = samples.min(until - s0);
            if let Some(c) = &camera {
                params.sample_count = c.limit(s0, params.sample_count);
            }
            // The guide is read-only after the pilot. Never read bins
            // still being updated by another lane in the same dispatch.
            if train && s0 < 32 {
                params.sample_count = params.sample_count.min(32 - s0);
            }
            if dbg && eye.is_some() {
                shaded_paths += live as u64 * params.sample_count as u64;
            }
            debug_assert!(params.sample_count > 0 && lanes * params.sample_count as usize <= need_paths);
            let mask =
                adaptive_gpu
                    .as_ref()
                    .map_or(&acc_a, |a| if packed { a.indices.as_ref().unwrap() } else { &a.active });
            // Each command resolves a disjoint strip of the film.
            // Convergence and checkpoints can only observe a complete pass.
            let depth = params.sample_count as usize;
            if guarded_glass {
                scheduler.restrict(crate::metal_still::glass_tile_cap(budget, s0));
            }
            // Strip the expanded queue, never the convergence or reduction group.
            // A dense strip reuses its queue for every command. The time
            // predictor can grow past that allocation after a fast strip.
            budget = scheduler.paths(w as usize * depth).min(queue_paths);
            if serial_tiles && budget > path_cap {
                return Err("one row exceeds the serial path limit".to_owned());
            }
            budget = passes.pressure.bound(budget, w as usize * depth);
            let rows = if packed {
                crate::metal_still::compact_rows(w as usize, lanes - next_row * w as usize, depth, budget)?
            } else {
                crate::metal_still::trace_rows(w as usize, total_rows - next_row, depth, budget)?
            };
            params.replay_offset = next_row as u32;
            if tiled {
                // Compact launches store their active count in this slot.
                // A dense strip stores the distance between sample planes.
                debug_assert!(!compact && params.guide_mode & 0x1000 == 0);
                let stride = rows * w as usize;
                debug_assert!(stride * depth <= queue_paths);
                params.pad_g[0] = u32::try_from(stride).map_err(|_| "wavefront strip stride")?;
            }
            let first_row = next_row;
            next_row += rows;
            let paths = (lanes - first_row * w as usize).min(rows * w as usize) * depth;
            let pass_end = s0 + params.sample_count;
            // This path is strictly opaque, with at most one surface shadow
            // per path. Intersect, shade and shadow check ctrl[2], ctrl[2]
            // and ctrl[1] before fetching. Dispatch a fixed upper bound so
            // no mutable indirect arguments are consumed, even at zero live
            // secondary rays. The exact/volume paths retain their old grids.
            let direct_groups = if track_emitters {
                Some(crate::metal_still::emitter_groups(
                    lanes,
                    first_row * w as usize,
                    rows * w as usize,
                    depth,
                    need_paths,
                    budget,
                )?)
            } else {
                None
            };
            let begin_encoding = clock.then(std::time::Instant::now);
            let new_command = || -> Result<_, String> {
                let cb = trace_command()?;
                if let Some(groups) = direct_groups {
                    cb.setLabel(Some(&NSString::from_str(&format!(
                        "emitter spp {s0}..{pass_end} live {live} lanes {lanes} rows {first_row}+{rows} groups {groups}"
                    ))));
                } else if core || dbg {
                    cb.setLabel(Some(&NSString::from_str(&format!(
                        "wf spp {}..{pass_end} lanes {lanes} rows {first_row}+{rows}",
                        params.sample_start
                    ))));
                }
                Ok(cb)
            };
            let new_encoder = |cb: &ProtocolObject<dyn MTLCommandBuffer>| -> Result<_, String> {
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
                Ok(enc)
            };
            let mut cb = new_command()?;
            let mut enc = new_encoder(&cb)?;
            if dbg && stage_encoders && params.sample_start == progress.start {
                eprintln!("nb: wavefront per-stage encoder diagnostics, {max_steps} steps per command");
            }
            // Both diagnostics change the schedule. Exclude them from timings.
            macro_rules! split_pass {
                ($label:expr, $step:expr) => {
                    if profile_passes || isolate_stages || stage_encoders {
                        if isolate_stages || stage_encoders {
                            let stage = ["queues", "intersect", "shade", "shadow", "exact"][$label];
                            let label = NSString::from_str(&format!(
                                "wf spp {}..{pass_end} live {live} lanes {lanes} rows {first_row}+{rows} step {} {stage}",
                                params.sample_start, $step
                            ));
                            if isolate_stages {
                                cb.setLabel(Some(&label));
                            }
                            enc.setLabel(Some(&label));
                        }
                        enc.endEncoding();
                        if !stage_encoders {
                            cb.commit();
                            passes.submitted_grid(cb, soft_ms, paths)?;
                            if profile_passes {
                                pass_labels.push($label);
                            }
                            cb = new_command()?;
                        }
                        enc = new_encoder(&cb)?;
                    }
                };
            }
            let params_ptr = NonNull::new(&params as *const Params as *mut c_void).unwrap();
            let params_len = std::mem::size_of::<Params>();

            let strip = MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            };
            let tg8 = MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            };
            // The studio walk generates its own camera ray. Its only
            // persistent per-path record is the ordinary WfOut.
            if !studio {
                let wfc = wfc.unwrap();
                if s0 == 0 && first_row == 0 {
                    if let Some(b) = &beam {
                        for start in (0..b.count).step_by(b.batch) {
                            b.encode(
                                &enc,
                                &params,
                                [b_tris, b_triv, b_mats, b_lights, &g.tab],
                                as_opaque,
                                b_p2t,
                                start,
                            );
                            enc.endEncoding();
                            passes.before_commit();
                            cb.commit();
                            passes.submitted_grid(cb, soft_ms, paths)?;
                            if profile_passes {
                                pass_labels.push(2);
                            }
                            cb = new_command()?;
                            enc = new_encoder(&cb)?;
                        }
                        for first in (0..npx).step_by(beam::RESOLVE_BATCH) {
                            b.resolve(&enc, &params, first, npx);
                            enc.endEncoding();
                            passes.before_commit();
                            cb.commit();
                            passes.submitted_grid(cb, soft_ms, paths)?;
                            if profile_passes {
                                pass_labels.push(2);
                            }
                            cb = new_command()?;
                            enc = new_encoder(&cb)?;
                        }
                    }
                }
                // 1. wf_init
                enc.setComputePipelineState(&wfc.init);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 0);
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
                    enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 7);
                    enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 8);
                    enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 9);
                    enc.setBuffer_offset_atIndex(Some(mask), 0, 10);
                }
                let gx = (w as usize).div_ceil(8);
                let gy = rows.div_ceil(8);
                if coherent || (rows % 8 != 0 && next_row < total_rows) {
                    // A wide row can force a sub-group-height tile. Never
                    // generate padded rays belonging to the following tile.
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: w as usize,
                            height: rows,
                            depth,
                        },
                        if coherent { strip } else { tg8 },
                    );
                } else {
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: gx,
                            height: gy,
                            depth,
                        },
                        tg8,
                    );
                }
            }
            // 3. Wavefront bounce loop (indirect dispatch, zero CPU sync)
            let wf_tg = MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            };
            let dispatch_queue = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, offset: usize| {
                if let Some(width) = direct_groups {
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width,
                            height: 1,
                            depth: 1,
                        },
                        wf_tg,
                    );
                } else {
                    // SAFETY: offsets 16 and 32 select the prepared 3-word
                    // intersection and visibility grids in the control block.
                    unsafe {
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &ctrl, offset, wf_tg,
                        );
                    }
                }
            };
            let bind_shading = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, q_in: &Buffer, q_out: &Buffer| unsafe {
                let bufs: [(&Buffer, usize); 24] = [
                    (b_tris, 1),
                    (b_triv, 2),
                    (b_mats, 3),
                    (b_objinv, 4),
                    (b_lights, 5),
                    (b_sel_cdf, 6),
                    (b_sel_pdf, 7),
                    (b_meshl, 8),
                    (b_mesh_alias, 9),
                    (b_t2m, 10),
                    (&b_env, 11),
                    (&b_env_alias, 12),
                    (
                        beam.as_ref()
                            .map(|b| &b.film)
                            .or(flight_history.as_ref())
                            .unwrap_or(&acc_c),
                        13,
                    ),
                    (&g.tab, 14),
                    (&g.sobol, 15),
                    (&wf.rays, 16),
                    (&wf.hits, 17),
                    (&wf.states, 18),
                    (&wf.outs, 19),
                    (&wf.shadows, 20),
                    (if sort { &wf.q_exact } else { q_in }, 21),
                    (q_out, 22),
                    (&controls, 23),
                    (&wf.shadows_p, 24),
                ];
                for (b, i) in bufs {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i);
                }
            };
            if bound.is_some() {
                // setBytes copies these parameters. No storage or queue is
                // reused by a different command until Passes has drained it.
                unsafe {
                    enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                    bind_shading(&enc, &wf.q_a, &wf.q_b);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 25);
                    enc.setBuffer_offset_atIndex(Some(b_p2t), 0, 26);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 27);
                    enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 28);
                    enc.setBuffer_offset_atIndex(Some(b_partners), 0, 29);
                }
            }
            if let Some(pipeline) = eye {
                enc.setComputePipelineState(pipeline);
                unsafe {
                    enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                    enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 1);
                    enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 2);
                    for (i, b) in [
                        b_tris,
                        b_triv,
                        b_mats,
                        b_p2t,
                        b_lights,
                        &g.sobol,
                        &g.tab,
                        if studio { &g.ftab } else { &wf.rays },
                        if studio { mask } else { &wf.states },
                        &wf.outs,
                    ]
                    .iter()
                    .enumerate()
                    {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i + 3);
                    }
                    if studio {
                        enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 13);
                        enc.setBuffer_offset_atIndex(Some(curves.as_ref().unwrap_or(&g.tab)), 0, 14);
                    }
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: lanes * params.sample_count as usize,
                        height: 1,
                        depth: 1,
                    },
                    wf_tg,
                );
            }
            let rounds = if walk {
                max_steps.div_ceil(glass_walk())
            } else {
                max_steps
            };
            for step in 0..if eye.is_some() { 0 } else { rounds } {
                let (wfc, wfs) = (wfc.unwrap(), wfs.unwrap());
                let (q_in, q_out) = if step % 2 == 0 {
                    (&wf.q_a, &wf.q_b)
                } else {
                    (&wf.q_b, &wf.q_a)
                };

                if let Some(k) = bound {
                    // Keep separate traversal and visibility pipelines. Metal
                    // serial dispatch ordering is the same as below.
                    let one = MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    };
                    enc.setComputePipelineState(&k.prepare);
                    enc.dispatchThreads_threadsPerThreadgroup(one, one);
                    unsafe {
                        if step != 0 {
                            enc.setBuffer_offset_atIndex(Some(q_in), 0, 21);
                            enc.setBuffer_offset_atIndex(Some(q_out), 0, 22);
                        }
                        for (pso, offset) in [(&k.hit, 16), (&wfs.shade, 16), (&k.visibility, 32)] {
                            enc.setComputePipelineState(pso);
                            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &controls, offset, wf_tg,
                            );
                        }
                    }
                    continue;
                }
                enc.setComputePipelineState(&wfc.prep_step);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 0);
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

                split_pass!(0usize, step);

                // wf_intersect (fast hardware pass) + optional wf_intersect_exact (contact/exact continuation)
                if inline & 1 == 0 {
                    enc.setComputePipelineState(&wfs.intersect);
                    unsafe {
                        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                        enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                        enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                        enc.setBuffer_offset_atIndex(Some(&b_p2t), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(q_in), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(&b_tris), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&b_mats), 0, 9);
                        enc.setBuffer_offset_atIndex(Some(&b_triv), 0, 10);
                        enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 11);
                        enc.setBuffer_offset_atIndex(Some(&b_partners), 0, 12);
                        dispatch_queue(&enc, 16);
                    }
                }
                if !walk && (has_transmission || has_transparent) && step > 0 {
                    split_pass!(1usize, step);
                    enc.setComputePipelineState(&wfs.intersect_exact);
                    unsafe {
                        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
                        enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 1);
                        enc.setBytes_length_atIndex(params_ptr, params_len, 2);
                        enc.setBuffer_offset_atIndex(Some(&b_p2t), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&wf.rays), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(&wf.hits), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(&wf.q_exact), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(&b_tris), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&b_mats), 0, 9);
                        enc.setBuffer_offset_atIndex(Some(&b_triv), 0, 10);
                        enc.setBuffer_offset_atIndex(Some(&b_partners), 0, 11);
                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &ctrl, 64, wf_tg,
                        );
                    }
                    split_pass!(4usize, step);
                } else {
                    // Without a second dispatch the fast traversal is the
                    // entire pass, including on opaque wavefront renders.
                    split_pass!(1usize, step);
                }

                // wf_shade
                enc.setComputePipelineState(&wfs.shade);
                unsafe {
                    if let Some(tex) = &field {
                        enc.setTexture_atIndex(Some(tex), 0);
                    }
                    if shade.inline_rays || rig {
                        enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 25);
                        enc.setBuffer_offset_atIndex(Some(&b_p2t), 0, 26);
                        if walk {
                            enc.setBuffer_offset_atIndex(Some(b_partners), 0, 27);
                        }
                    }
                    enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                    bind_shading(&enc, q_in, q_out);
                    dispatch_queue(&enc, 16);
                }

                split_pass!(2usize, step);

                // wf_shadow (one surface ray per path, plus volume rays only on the indirect path)
                if inline & 2 == 0 {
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
                        enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&wf.shadows_p), 0, 9);
                        enc.setBuffer_offset_atIndex(Some(flight_history.as_ref().unwrap_or(&acc_c)), 0, 10);
                        dispatch_queue(&enc, 32);
                    }
                }
                split_pass!(3usize, step);
            }

            // 4. wf_resolve
            if isolate_stages || stage_encoders {
                let label = NSString::from_str(&format!(
                    "wf spp {}..{pass_end} live {live} lanes {lanes} rows {first_row}+{rows} resolve",
                    params.sample_start
                ));
                if isolate_stages {
                    cb.setLabel(Some(&label));
                }
                enc.setLabel(Some(&label));
            }
            enc.setComputePipelineState(resolve);
            unsafe {
                enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                enc.setBuffer_offset_atIndex(Some(&wf.outs), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&acc_c), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&acc_a), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&acc_n), 0, 4);
                enc.setBuffer_offset_atIndex(
                    Some(
                        flight_history
                            .as_ref()
                            .unwrap_or_else(|| adaptive_gpu.as_ref().map_or(&acc_c, |a| &a.half_sum)),
                    ),
                    0,
                    5,
                );
                enc.setBuffer_offset_atIndex(Some(mask), 0, 6);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: w as usize,
                    height: rows,
                    depth: 1,
                },
                if coherent { strip } else { tg8 },
            );
            if let Some(c) = &camera {
                c.encode(
                    &enc,
                    &params,
                    rows,
                    &acc_c,
                    &acc_a,
                    adaptive_gpu.as_ref().unwrap(),
                    beam.as_ref().map(|b| &b.film),
                );
            }
            if (pilot..=history_stop).contains(&s0) && (s0.is_power_of_two() || s0 == history_stop) && s0 < spp {
                if let Some(passes) = update_flight {
                    for pass in passes {
                        enc.setComputePipelineState(pass);
                        unsafe {
                            enc.setBytes_length_atIndex(params_ptr, params_len, 0);
                            enc.setBuffer_offset_atIndex(flight_history.as_deref(), 0, 1);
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
                    }
                }
            }
            enc.endEncoding();
            let append_check = join && next_row == total_rows && adaptive.is_some() && check_now(pass_end);
            if append_check {
                // Previous checks have completed. The resolve above uses
                // the old active list. The two new encoders read only
                // after that resolve, then publish the next list.
                let mut p = params;
                p.replay_offset = 0;
                adaptive_gpu
                    .as_ref()
                    .unwrap()
                    .encode_check(&cb, &p, &acc_c, &acc_a, &acc_n)?;
                joined += 1;
            }
            let command = cb.clone();
            if let Some(t) = begin_encoding {
                encode_ms += t.elapsed().as_secs_f64() * 1000.;
            }
            passes.before_commit();
            if track_emitters && details.is_some() {
                eprintln!(
                    "nb: submit tile={} {}",
                    tile_count + 1,
                    cb.label().ok_or("missing emitter label")?
                );
            }
            let begin_commit = clock.then(std::time::Instant::now);
            cb.commit();
            if let Some(t) = begin_commit {
                commit_ms += t.elapsed().as_secs_f64() * 1000.;
            }
            let begin_wait = clock.then(std::time::Instant::now);
            let idle = passes.idle;
            passes.submitted_grid(cb, soft_ms, paths)?;
            if let Some(t) = begin_wait {
                wait_ms += (t.elapsed().saturating_sub(passes.idle - idle)).as_secs_f64() * 1000.;
            }
            if profile_passes {
                pass_labels.push(0usize);
            }
            {
                // The command has already retired and passed its status
                // and pressure checks. Predict the next grid from its time.
                let elapsed = (command.GPUEndTime() - command.GPUStartTime()) * 1000.;
                tile_count += 1;
                if track_emitters {
                    // SAFETY: the shared control block contains >=20 u32s.
                    // This stream retires each command before the next writer.
                    let words = unsafe { std::slice::from_raw_parts(ctrl.contents().as_ptr().cast::<u32>(), 20) };
                    if words[..3].iter().any(|&n| n as usize > paths) {
                        return Err(format!(
                            "invalid emitter queue counts after tile {tile_count}: {:?}",
                            &words[..3]
                        ));
                    }
                    if details.is_some() {
                        eprintln!(
                            "nb: completed tile={tile_count} paths={paths} last_queues={:?} gpu_ms={elapsed:.4}",
                            &words[..3]
                        );
                    }
                }
                max_paths = max_paths.max(paths);
                max_ms = max_ms.max(elapsed);
                if guarded_glass && s0 >= 4 {
                    glass_refill.0 += 1;
                    glass_refill.1 = glass_refill.1.max(paths);
                    glass_refill.2 = glass_refill.2.max(elapsed);
                }
                let updated = if guarded_glass && elapsed > 4. {
                    scheduler.restrict((budget / 2).max(w as usize * 8));
                    scheduler.paths(1)
                } else {
                    scheduler.after(budget, w as usize * depth, paths, elapsed)
                };
                let updated = passes.pressure.bound(updated, w as usize * depth);
                floor = floor.min(updated);
                increases += u32::from(updated > budget);
                budget = updated;
            }
            if next_row < total_rows {
                continue;
            }
            next_row = 0;
            params.replay_offset = 0;
            if tiled {
                params.pad_g[0] = 0;
            }
            s0 = pass_end;
            if camera.as_ref().is_some_and(|c| c.plan.check(s0)) {
                // A later dilation may revive individual pixels. No pixel
                // can revive when the complete filtered mask is empty.
                command.waitUntilCompleted();
                let active = &adaptive_gpu.as_ref().unwrap().active;
                // SAFETY: the command has completed. The mask owns one shared entry per pixel.
                let pixels = unsafe { std::slice::from_raw_parts(active.contents().as_ptr().cast::<u32>(), npx) };
                if pixels.iter().all(|&v| v == 0) {
                    break;
                }
            }
            if let Some(a) = adaptive.filter(|_| check_now(s0) && specular_budget.is_none_or(|b| b.check(s0))) {
                debug_assert!(a.threshold > 0.);
                let gpu = adaptive_gpu.as_mut().unwrap();
                if specular_budget.is_some_and(|b| s0 == b.first) {
                    debug_assert!(!append_check);
                    gpu.use_specular_budget(g, &ctrl, npx)?;
                }
                let active_count = if append_check {
                    // Serial Passes::submitted has waited for this command.
                    gpu.active_count(&params)?
                } else {
                    let (cb, n) = gpu.check(g, &params, &acc_c, &acc_a, &acc_n, attempt)?;
                    if dbg && eye.is_some() {
                        eye_checks.push(passes.commands.len());
                    }
                    passes.submitted(cb)?;
                    if profile_passes {
                        pass_labels.push(0usize);
                    }
                    n
                };
                if dbg {
                    eprintln!("nb: active {active_count}/{npx} after {s0}");
                }
                if glass_error && dbg && s0 == 8 {
                    // GPU check is complete here. The common path needs no readback.
                    let tags = unsafe { std::slice::from_raw_parts(gpu.active.contents().as_ptr().cast::<u32>(), npx) };
                    let mut counts = [0usize; 3];
                    for &tag in tags {
                        match tag {
                            16 => counts[0] += 1,
                            32 => counts[1] += 1,
                            64 => counts[2] += 1,
                            _ => (),
                        }
                    }
                    eprintln!("nb: masked glass 16={} 32={} 64={}", counts[0], counts[1], counts[2]);
                }
                live = active_count;
                if live == 0 {
                    break;
                }
            }
        }
        if dbg && eye.is_some() {
            eprintln!("nb: eye samples {shaded_paths}");
        }
        // No idle credit crosses the trace boundary or reaches the next frame.
        passes.before_commit();
        if clock {
            if split_gap {
                let slack = passes.least_slack.map_or(0., |v| v.as_secs_f64() * 1e6);
                eprintln!("nb: serial deadline min_slack_us={slack:.3} requested_ms=3");
            }
            let idle_ms = passes.idle.as_secs_f64() * 1000.;
            eprintln!("nb: submit overlap={overlap} encode={encode_ms:.5} commit={commit_ms:.5} wait={wait_ms:.5} idle={idle_ms:.5}");
        }
        if serial_tiles && dbg {
            if join {
                eprintln!("nb: adaptive checks appended={joined}");
            }
            if guarded_glass {
                let (n, peak, ms) = glass_refill;
                // Preserve the field parsed by existing glass audit scripts.
                eprintln!("nb: glass refill tiles={n} max_paths={peak} max_ms={ms:.4} stop_ms={soft_ms} policy=soft");
            }
            eprintln!("nb: trace tiles={tile_count} path_cap={path_cap} final_cap={budget} max_paths={max_paths} max_ms={max_ms:.4} floor={floor} increases={increases}");
        }
        if specular_budget.is_some() {
            params.replay_stride_minus_one = 0;
        }
        _wf_guard_hold = Some(wf_guard);
    } else {
        let pso = if nodes {
            g.node_pso([
                has_transparent,
                has_volume,
                has_transmission,
                textured,
                raster,
                adaptive.is_some(),
                plan.is_some(),
                di != 0,
                source_query,
            ])?
        } else {
            g.pso(
                has_transparent,
                has_volume,
                has_transmission,
                textured,
                raster,
                adaptive.is_some(),
                plan.is_some(),
                di != 0,
                source_query,
                params.medium.liquid_offset != 0,
                path_features,
            )?
        };
        // --- dispatch: a few samples per command buffer keeps each one far below the GPU watchdog ----
        let max_b = if scattering {
            1
        } else {
            attempt.batch(attempt.paths(PATHS_PER_DISPATCH), film_npx, spp)
        };
        batch = if texture_bands {
            crate::metal_still::texture_samples(w, max_b)?
        } else {
            max_b
        };
        let mut bounds = (0usize, 0usize, 0f64);
        let mut scheduler = crate::metal_budget::Budget::fused();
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
            Ok("small") => 131_072,
            _ if progress.backed_off || scattering => 131_072,
            // Avoid a second, underfilled dispatch on small opaque previews.
            // Large frames and more expensive materials keep the tighter cap.
            _ if !core
                && !has_transmission
                && !has_transparent
                && !has_volume
                && !textured
                && npx * batch as usize <= 524_288 =>
            {
                524_288
            }
            _ => 393_216,
        };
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
            let band = if texture_bands {
                crate::metal_still::trace_rows(
                    w as usize,
                    dispatch_rows as usize,
                    params.sample_count as usize,
                    crate::metal_still::GLASS_REFILL,
                )? as u32
            } else {
                attempt.band_rows(w, dispatch_rows, params.sample_count, budget)
            };
            let stride = w as usize * params.sample_count as usize;
            let mut first = 0;
            while first < dispatch_rows {
                let capacity = passes
                    .pressure
                    .bound(scheduler.paths(stride).min(band as usize * stride), stride)
                    / stride;
                let rows = band.min(dispatch_rows - first).min(capacity as u32);
                params.sample_group = first;
                let cb = trace_command()?;
                if core || dbg {
                    cb.setLabel(Some(&NSString::from_str(&format!(
                        "fused spp {}..{s0} rows {first}..{}",
                        params.sample_start,
                        first + rows
                    ))));
                }
                let enc = cb.computeCommandEncoder().ok_or("compute encoder")?;
                if details.is_some() {
                    enc.setLabel(cb.label().as_deref());
                }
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
                enc.endEncoding();
                let command = cb.clone();
                cb.commit();
                let paths = stride * rows as usize;
                let soft_ms = if texture_bands {
                    crate::metal_still::GLASS_SOFT_MS
                } else {
                    crate::metal_budget::LIMIT_MS
                };
                passes.submitted_grid(cb, soft_ms, paths)?;
                let elapsed = 1000. * (command.GPUEndTime() - command.GPUStartTime());
                scheduler.observe(paths, elapsed);
                first += rows;
                if texture_bands {
                    bounds.0 += 1;
                    bounds.1 = bounds.1.max(paths);
                    bounds.2 = bounds.2.max(elapsed);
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
        if texture_bands && dbg {
            let (n, paths, ms) = bounds;
            eprintln!("nb: texture bands={n} max_paths={paths} max_ms={ms:.4} compact={compact}");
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
                elapsed[(elapsed.len() * 99).div_ceil(100) - 1]
            );
        }
    }
    if progress.stride != 0 && s0 < spp {
        passes.finish()?;
        progress.pressure = passes.pressure;
        progress.collect_limits(&controls, offset)?;
        progress.save(acc_ref, npx, s0);
        *resident = sc_guard;
        return Ok(None);
    }
    let has_guides = guides && !hdr_guide && !textured && needs_ideal_guides(&mats) && guide_mode() != 1;
    let glass_detail = has_guides
        && !core
        && use_wf
        && !nodes
        && !raster
        && !nn
        && !has_volume
        && !has_transparent
        && has_transmission
        && !crate::pathtracer::physics_reference()
        && npx == film_npx
        && progress.stride == 0
        && adaptive.is_some()
        && spp >= 64
        && matches!(
            neoblender_ir::envvar::var("STILL_GLASS_DETAIL").as_deref(),
            Ok("1" | "edge" | "rgb" | "tangent" | "contrast" | "full")
        )
        && mats.iter().any(|m| m.p1[2] > 0.5 && m.base[3] == 0.);
    if glass_detail && dbg {
        eprintln!("nb: variance-aware glass detail");
    }
    let mut guide_commands = 0;
    let mut guide_limit = GUIDE_PIXELS;
    if has_guides {
        let pass = guide_pass(g, &params, has_transparent, has_transmission, false)?;
        guide_limit = pass.limit;
        if pass.bounded {
            passes.finish()?;
            if dbg {
                eprintln!(
                    "nb: bounded guides samples={} lanes={} inflight=1",
                    pass.samples, pass.lanes
                );
            }
        }
        let mut cursor = [0, 0];
        let stride = pass.samples.max(pass.lanes).max(1) as usize;
        loop {
            let limit = passes.pressure.bound(pass.limit as usize * stride, stride) / stride;
            let Some(tile) = next_guide_tile(params.width, params.height, &mut cursor, limit as u32) else {
                break;
            };
            guide_commands += 1;
            if pass.bounded {
                passes.before_commit();
            }
            let cb = enqueue_ideal_guides(
                g,
                params,
                tile,
                has_transparent,
                &pass,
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
            )?;
            passes.submitted_guide(cb, tile.w as usize * tile.h as usize * stride)?;
        }
    }
    let inv = if adaptive_threshold > 0.0 {
        0.0
    } else {
        1.0 / spp as f32
    };
    // Reject a failed trace before downstream work acquires the shared NN plan.
    passes.finish()?;
    if dbg {
        if let Some(c) = &camera {
            c.verify(&params, &acc_a)?;
        }
    }
    progress.collect_limits(&controls, offset)?;
    if histogram {
        // SAFETY: all encoders completed. The exclusive shared tail after
        // the 16-byte fault counters was allocated and zeroed above.
        let shards = unsafe {
            std::slice::from_raw_parts(
                controls
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset + 16)
                    .cast::<[u32; HIST_WORDS]>(),
                HIST_SHARDS,
            )
        };
        let mut counts = [0u64; HIST_WORDS];
        for shard in shards {
            for (i, (&n, sum)) in shard.iter().zip(&mut counts).enumerate() {
                let n = u64::from(n);
                *sum = if i < 128 { *sum + n } else { (*sum).max(n) };
            }
        }
        eprintln!("NB_BOUNCE_HIST {counts:?}");
    }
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
            smooth_glints: false,
        };
        Some(still_filter(
            "submission",
            crate::metal_nn::submit(w as usize, h as usize, &inputs),
        )?)
    } else {
        None
    };
    if dbg {
        // Measure the full start-to-end span, never subtract overlaps.
        // Include the AS build, projection, all trace and guide commands.
        let mut max_ms = 0.0_f64;
        let mut valid = true;
        for cb in as_build_cb.iter().chain(cbs.iter()) {
            let start = cb.GPUStartTime();
            let ms = 1000. * (cb.GPUEndTime() - start);
            valid &= start > 0. && ms.is_finite() && ms > 0.;
            max_ms = max_ms.max(ms);
        }
        #[cfg(feature = "bench-oidn-commands")]
        if let Some(cb) = cbs.first() {
            crate::oidn::commands::install(cb);
        }
        let count = cbs.len() + usize::from(as_build_cb.is_some());
        eprintln!("NB_METAL_COMMANDS {{\"count\":{count},\"max_ms\":{max_ms},\"valid\":{valid}}}");
        let as_end = as_build_cb.as_ref().map_or(0.0, |cb| cb.GPUEndTime());
        let as_ms = as_build_cb
            .as_ref()
            .map_or(0.0, |cb| gpu_elapsed(std::slice::from_ref(cb), 0.0));
        let gpu_ms = gpu_elapsed(cbs, as_end);
        if !eye_checks.is_empty() {
            let ms = eye_checks
                .iter()
                .map(|&i| {
                    let prev = if i == 0 { as_end } else { cbs[i - 1].GPUEndTime() };
                    gpu_elapsed(&cbs[i..=i], prev)
                })
                .sum::<f64>();
            eprintln!("hb: eye checks   {ms:.3} ms");
        }
        if guide_commands != 0 {
            let (trace, guides) = cbs.split_at(cbs.len() - guide_commands);
            let prior = trace.last().map_or(as_end, |cb| cb.GPUEndTime());
            let guide_ms = gpu_elapsed(guides, prior);
            let slowest = guides
                .iter()
                .map(|cb| 1000.0 * (cb.GPUEndTime() - cb.GPUStartTime()))
                .fold(0.0, f64::max);
            eprintln!("nb: guide commands={guide_commands} pixel_cap={guide_limit} max_ms={slowest:.4}");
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
    if let Some(root) = &g.path_log {
        // All command buffers have completed. This is not used in timing trials.
        let bytes = unsafe { std::slice::from_raw_parts(acc_c.contents().as_ptr().cast::<u8>().add(16), path_bytes) };
        std::fs::write(root.join(format!("paths-{}-{}-{seed}.bin", win.x, win.y)), bytes).map_err(|e| e.to_string())?;
        let names = ctx
            .mats
            .iter()
            .map(|m| m.m.name.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(root.join("materials.txt"), names).map_err(|e| e.to_string())?;
    }
    lap("gpu render", tp);
    let tp = std::time::Instant::now();
    let trace_end = cbs.iter().map(|cb| cb.GPUEndTime()).fold(0.0, f64::max);
    let mut denoise_scale = None;
    let denoised = if let Some(p) = pending {
        let (v, gpu_ms, read_ms, scale) = still_filter("completion", p.wait_profiled(trace_end))?;
        if dbg {
            eprintln!("hb: metal-nn gpu  {gpu_ms:7.2} ms");
            eprintln!("hb: nn readback   {read_ms:7.2} ms");
        }
        denoise_scale = Some(scale);
        Some(v)
    } else {
        None
    };
    let denoise_ms = if denoised.is_some() {
        tp.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    if denoised.is_some() {
        lap("metal-nn", tp);
    }
    let tp = std::time::Instant::now();
    #[cfg(test)]
    if let (Ok(path), Ok(_)) = (std::env::var("NB_DUMP_AOV"), std::env::var("NB_VOLUME_PROBE")) {
        // Same completed float4 buffer used below for normalizing the film.
        let values = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
        let bytes: Vec<_> = values.iter().flat_map(|p| (p[3] as u16).to_le_bytes()).collect();
        std::fs::write(format!("{path}.samples"), bytes).unwrap();
        if std::env::var_os("NB_PROBE_VARIANCE").is_some() {
            let v = unsafe { std::slice::from_raw_parts(acc_c.contents().as_ptr().cast::<[f32; 4]>(), npx) };
            let bytes: Vec<_> = v.iter().flat_map(|p| p[3].to_le_bytes()).collect();
            std::fs::write(format!("{path}.moment"), bytes).unwrap();
        }
    }
    let read = |b: &Buffer| -> Vec<[f32; 3]> {
        let s = unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const [f32; 4], npx) };
        if adaptive_threshold > 0.0 {
            let sa = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr() as *const [f32; 4], npx) };
            if flat_end > 0 && s.len() >= 262144 {
                // Each input is an immutable completed float4 plane. The
                // output is densely packed for OIDN, in original pixel order.
                use rayon::prelude::*;
                return s
                    .par_iter()
                    .zip(sa.par_iter())
                    .with_min_len(32768)
                    .map(|(p, a)| {
                        let k = 1.0 / a[3].max(1.0);
                        [p[0] * k, p[1] * k, p[2] * k]
                    })
                    .collect();
            }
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
    // The queue has drained. The tail of this buffer is a per-triangle
    // coverage table and must never be copied to the display film.
    let direct = beam.map(|b| b.download(npx));
    let out = if need {
        GpuImage {
            variance: glass_detail.then(|| {
                // The wavefront already accumulated squared luminance and the
                // count for each pixel. Both shared buffers have retired.
                let c = unsafe { std::slice::from_raw_parts(acc_c.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                let a = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                c.iter()
                    .zip(a)
                    .map(|(v, n)| crate::metal_still::mean_variance(*v, n[3]))
                    .collect()
            }),
            beam: direct,
            volume_focus: prefix.filter(|_| has_volume).map(|base| {
                // The GPU has finished. The same float4 is read below for
                // normalization. Keep the count only for focused volumes.
                let values = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                (base, values.iter().map(|a| a[3] as u16).collect())
            }),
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
            albedo: if guides { read(&acc_a) } else { Vec::new() },
            normal: if guides {
                let mut guides = read(&acc_n);
                // Only the shared native camera guarantees a full wavefront
                // film. Other backends may already have camera-space guides.
                if camera.is_some() {
                    volume_camera::camera_normals(&mut guides, [cam.right, cam.up, cam.fwd]);
                    if dbg {
                        eprintln!("nb: native guide normal camera_forward_z");
                    }
                }
                guides
            } else {
                Vec::new()
            },
            denoised,
            denoise_ms,
            denoise_scale,
        }
    } else {
        GpuImage {
            variance: None,
            beam: direct,
            volume_focus: None,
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

fn completed(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), String> {
    if cb.status() == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let msg = cb
        .error()
        .map(|e| e.localizedDescription().to_string())
        .unwrap_or_else(|| format!("{:?}", cb.status()));
    Err(format!("Metal animation render failed: {msg}"))
}

pub(crate) enum TraceFailure {
    // A failed build/refit can leave geometry out of sync with the CPU.
    Fatal(String),
    // Only sample buffers have been written. Display history has not advanced.
    Incomplete(String),
}

// A denoiser error cannot be corrected by resubmitting the path samples.
fn animation_filter<T>(stage: &str, result: Result<T, String>) -> Result<T, TraceFailure> {
    result.map_err(|e| TraceFailure::Fatal(format!("animation denoiser {stage} failed: {e}")))
}

impl std::fmt::Display for TraceFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fatal(message) | Self::Incomplete(message) => f.write_str(message),
        }
    }
}

impl From<String> for TraceFailure {
    fn from(message: String) -> Self {
        Self::Fatal(message)
    }
}

impl From<&str> for TraceFailure {
    fn from(message: &str) -> Self {
        Self::Fatal(message.into())
    }
}

// A failed dispatch may have updated any subset of its pixels. Replaying
// just that sample can count it twice. Rewind the shutter, including scene
// updates, and let sample zero overwrite all three accumulated planes.
pub(crate) fn trace_shutter<T>(
    samples: u32,
    steps: usize,
    mut trace: impl FnMut(usize, u32, u32, bool) -> Result<Option<T>, TraceFailure>,
) -> Result<T, String> {
    let steps = steps.min(samples as usize);
    if steps == 0 {
        return Err("empty shutter".into());
    }
    let (base, extra) = (samples / steps as u32, samples % steps as u32);
    'attempt: for attempt in 0..=1 {
        let mut start = 0;
        for i in 0..steps {
            let count = base + u32::from((i as u32) < extra);
            let last = i + 1 == steps;
            match trace(i, start, count, last) {
                Ok(Some(frame)) if last => return Ok(frame),
                Ok(None) if !last => start += count,
                Ok(_) => return Err("unexpected shutter output".into()),
                Err(TraceFailure::Incomplete(e)) if attempt == 0 => {
                    eprintln!("nb: retrying Metal shutter from sample zero at sample {start} ({e})");
                    continue 'attempt;
                }
                Err(TraceFailure::Incomplete(e) | TraceFailure::Fatal(e)) => return Err(e),
            }
        }
    }
    Err("missing shutter output".into())
}

// Fixed-rate shutter passes store the exact integer sample count in albedo.w.
// A skipped first dispatch can leave the previous frame there (counts > spp).
fn check_shutter_counts(albedo: &[[f32; 4]], spp: u32) -> Result<(), String> {
    if let Some((i, a)) = albedo.iter().enumerate().find(|(_, a)| a[3] != spp as f32) {
        return Err(format!(
            "shutter pixel {i} accumulated {} samples, expected {spp}",
            a[3]
        ));
    }
    Ok(())
}

// An aborted intersection can also return a miss with a valid sample
// count. Replay one ray per tile in a separate dispatch and compare before
// accepting any part of the shutter. The probes never enter the image.
#[derive(Clone, Copy)]
struct ShutterGrid {
    width: u32,
    height: u32,
}

impl ShutterGrid {
    const STRIDE: u32 = 64;

    fn len(self) -> usize {
        (self.width.div_ceil(Self::STRIDE) as usize) * (self.height.div_ceil(Self::STRIDE) as usize)
    }

    fn params(self, mut p: Params) -> Params {
        // Retain the sensor and origin of region renders when replaying their pixels.
        p.width = self.width.div_ceil(Self::STRIDE);
        p.height = self.height.div_ceil(Self::STRIDE);
        p.win_x += (self.width - 1) % Self::STRIDE;
        p.win_y += (self.height - 1) % Self::STRIDE;
        p.replay_stride_minus_one = Self::STRIDE - 1;
        p.replay_offset = self.width * self.height;
        p
    }

    fn check(self, plane: &[[f32; 4]]) -> Result<(), String> {
        let (image, checks) = plane.split_at(self.width as usize * self.height as usize);
        let mut i = 0;
        let step = Self::STRIDE as usize;
        for y in ((self.height as usize - 1) % step..self.height as usize).step_by(step) {
            for x in ((self.width as usize - 1) % step..self.width as usize).step_by(step) {
                if image[y * self.width as usize + x] != checks[i] {
                    return Err(format!("shutter replay mismatch at ({x}, {y})"));
                }
                i += 1;
            }
        }
        Ok(())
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

// No scene IDs. These are compile-time proofs about immutable buffers, not
// heuristics about the visible portion of the image. Zero selects the generic shader.
fn material_program(mats: &[MatG], lights: &[LightG], no_mesh_lights: bool, solid: bool) -> u32 {
    if !no_mesh_lights
        || !solid
        || !mats.iter().all(|m| {
            m.flags & !3u32 == 0
                && m.proc_ == 0
                && m.p1[2] == 0.0
                && m.p1[3] == 0.0
                && m.p2[1] == 0.0
                && m.emis == [0.0; 4]
        })
    {
        return 0;
    }
    1 | if mats.iter().all(|m| m.p1[0] == 0.0) { 2 } else { 0 }
        | if lights.iter().all(|l| l.kind == 0) {
            4
        } else if lights.iter().all(|l| l.kind == 2) {
            8
        } else {
            0
        }
}

/// Persistent Metal animation session: builds hardware acceleration structures (with `Refit` usage)
/// and uploads static buffers ONCE, then incrementally patches only dirty object triangle ranges
/// and refits the AS in-place per frame / motion-blur sub-step.
pub(crate) struct GpuAnimSession {
    g: &'static Gpu,
    light_inputs: Option<crate::pathtracer::AnimLightInputs>,
    accels: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>>,
    descs: Vec<Retained<MTLPrimitiveAccelerationStructureDescriptor>>,
    refit_scratches: Vec<Buffer>,
    vbufs: Vec<Buffer>,
    b_tris: Buffer,
    b_triv: Buffer,
    classes: Vec<u8>,
    material_program: u32,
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
    mirror_plane: [f32; 4],
    n_sel: u32,
    max_bounce: u32,
    transport: crate::pathtracer::transport::Transport,
    fog_color: [f32; 3],
    fog_density: f32,
    fog_box: [[f32; 4]; 2],
    volume_bounces: u32,
    medium: Medium,
    fog_anisotropy: f32,
    refit_count: u32,
    pending_as: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, bool)>,
    profile: GpuAnimProfile,
    deferred_profile: Arc<Mutex<GpuAnimProfile>>,
    deferred_accs: Arc<Mutex<Vec<AccPool>>>,
    shutter_acc: Option<AnimAcc>,
    stable: Option<stable::State>,
    rgba_pool: Arc<Mutex<Vec<SendBuffer>>>,
    deferred_event: Option<Retained<ProtocolObject<dyn MTLEvent>>>,
    event_value: u64,
    last_trace: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pub(crate) allow_sample_reuse: bool,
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
    pub full_spp_frames: usize,
    pub sample_reuse_frames: usize,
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
        self.full_spp_frames += other.full_spp_frames;
        self.sample_reuse_frames += other.sample_reuse_frames;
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
    let v1 = std::array::from_fn(|i| t.v0[i] + t.e1[i]);
    let v2 = std::array::from_fn(|i| t.v0[i] + t.e2[i]);
    (g, v, [t.v0, v1, v2])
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

// Give the opaque AS builder a stable spatial ordering even when nearby
// faces of a folded mesh are far apart in the source. Hardware may choose
// either primitive at equal distance. Keep neighboring faces together, with
// the source slot breaking ties. This reduces dependence on parallel build
// order; it is not an ordering guarantee from the Metal intersector.
//
// Change only the index stream. The parallel refit writer still updates
// vertices in scene order, and primitive IDs still map to original materials.
fn spatial_indices(vertices: &[f32], ids: &mut [u32]) -> Option<Vec<[u32; 3]>> {
    if ids.len() < 2 || ids.len() > u32::MAX as usize / 3 {
        return None;
    }
    debug_assert_eq!(vertices.len(), ids.len() * 9);
    let center = |v: &[f32]| -> [f32; 3] { std::array::from_fn(|k| (v[k] + v[k + 3] + v[k + 6]) / 3.0) };
    let mut lo = [f32::MAX; 3];
    let mut hi = [-f32::MAX; 3];
    for tri in vertices.chunks_exact(9) {
        let c = center(tri);
        for k in 0..3 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    // Separate the 16 bits of one Morton coordinate by two zero bits.
    fn spread(v: u16) -> u64 {
        let mut x = u64::from(v);
        x = (x | (x << 16)) & 0x0000_0000_ff00_00ff;
        x = (x | (x << 8)) & 0x0000_00f0_0f00_f00f;
        x = (x | (x << 4)) & 0x0000_0c30_c30c_30c3;
        (x | (x << 2)) & 0x0000_2492_4924_9249
    }
    let mut order: Vec<_> = vertices
        .chunks_exact(9)
        .enumerate()
        .map(|(i, tri)| {
            let c = center(tri);
            let mut code = 0;
            for k in 0..3 {
                let u = (c[k] - lo[k]) / (hi[k] - lo[k]).max(f32::MIN_POSITIVE);
                code |= spread((u * 65535.) as u16) << k;
            }
            (code, i as u32, ids[i])
        })
        .collect();
    order.sort_unstable();
    Some(
        order
            .into_iter()
            .zip(ids)
            .map(|((_, slot, source), id)| {
                *id = source;
                let base = slot * 3;
                [base, base + 1, base + 2]
            })
            .collect(),
    )
}

impl GpuAnimSession {
    pub(crate) fn packet_program(&self) -> Option<u32> {
        if self.texture_data.is_some()
            || self.has_transparent
            || self.has_transmission
            || self.fog_density > 0.0
            || self.raster_lighting.iter().any(|x| *x != 0.0)
            || neoblender_ir::envvar::var("WAVEFRONT").as_deref() == Ok("1")
        {
            return None;
        }
        // Keep the same supported set. For byte-sensitive exports, use
        // the ordinary shader or retain all opaque lobe arithmetic.
        Some(match neoblender_ir::envvar::var("ANIM_PACKET_PROGRAM").as_deref() {
            Ok("common" | "scalar") => 0,
            Ok("lobes") => self.material_program & !2,
            _ => self.material_program,
        })
    }

    pub(crate) fn begin_stable_shutter(&mut self, frame: usize, packet: u32, spp: u32, aperture: f32) {
        if let Some(state) = &mut self.stable {
            state.begin(frame, packet, spp, aperture);
        }
    }

    /// The shot kernel uses the exact triangle and vertex normals of the PT.
    /// Opaque primitives precede the masked group in the shared primitive map.
    pub(crate) fn bind_shot_normals(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) -> u32 {
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&self.b_tris), 0, 9);
            enc.setBuffer_offset_atIndex(Some(&self.b_p2t), 0, 10);
        }
        self.n_opaque
    }

    /// Shared attribute buffers for the opt-in reflection survey. Keep the
    /// texture slots bound even in procedural scenes (the kernel guards reads).
    pub(crate) fn bind_shot_materials(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) -> bool {
        let t = self.texture_data.as_ref();
        let fallback = &self.b_mats;
        let buffers = t.map_or([fallback; 4], |t| [&t.pixels, &t.desc, &t.mats, &t.uv]);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(fallback), 0, 11);
            for (i, buf) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(buf), 0, 12 + i);
            }
        }
        t.is_some_and(|t| t.has_uv)
    }

    /// Replay uses the nearest geometric surface for projection only. Shading
    /// (including cutouts and refraction) comes from the full path tracer.
    pub(crate) fn bind_shot_geometry(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        index: usize,
        layered: bool,
    ) -> Result<bool, String> {
        if !layered && (self.has_transparent || self.has_transmission) {
            return Err("shot cache requires opaque geometry for translation".into());
        }
        let opaque = self.group_slot[0].ok_or("shot needs a solid background mesh")?;
        let other = self.group_slot[1];
        for (slot, binding) in [(opaque, index), (other.unwrap_or(opaque), 7)] {
            let accel = &self.accels[slot];
            unsafe { enc.setAccelerationStructure_atBufferIndex(Some(accel), binding) };
            enc.useResource_usage(ProtocolObject::from_ref(&**accel), MTLResourceUsage::Read);
        }
        for vb in &self.vbufs {
            enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
        }
        Ok(other.is_some())
    }

    fn mesh_lights(ls: &crate::pathtracer::LightSet) -> Vec<MeshL> {
        ls.mesh
            .iter()
            .map(|m| MeshL {
                tri: m.tri,
                area: m.area,
                pm: m.pm,
                _pad1: 0,
                le: v4(m.le, 0.0),
            })
            .collect()
    }

    pub(crate) fn new(ctx: &Ctx, had_opaque_ties: bool) -> Result<Self, String> {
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
        let meshl = Self::mesh_lights(ls);
        let env = &ctx.env;
        let env_px = environment_data(ctx);
        let b_env = buf_with(dev, &env_px).ok_or("buffer")?;
        let b_env_alias = buf_with(dev, &env.alias).ok_or("buffer")?;

        let classes = surface_classes(ctx, &mats);
        let (flags, partners) = paired_flags(tris, &classes);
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
            let k = usize::from(classes[t.mat_idx as usize] & MASKED);
            let local_idx = ids[k].len() as u32;
            tri_to_slot.push((k as u8, local_idx));
            let v1 = [t.v0[0] + t.e1[0], t.v0[1] + t.e1[1], t.v0[2] + t.e1[2]];
            let v2 = [t.v0[0] + t.e2[0], t.v0[1] + t.e2[1], t.v0[2] + t.e2[2]];
            verts[k].extend_from_slice(&t.v0);
            verts[k].extend_from_slice(&v1);
            verts[k].extend_from_slice(&v2);
            ids[k].push(i as u32);
        }
        let has_transmission = classes.iter().any(|c| c & (THIN_SHEET | SOLID_GLASS) != 0);
        // Preserve the original non-indexed path unless the mesh scan found
        // coincident faces. Spatial ordering can cost throughput on clean
        // meshes and Metal makes no guarantee about equal-distance hits.
        let opaque_indices = if had_opaque_ties && ids[1].is_empty() && !has_transmission {
            spatial_indices(&verts[0], &mut ids[0])
        } else {
            None
        };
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
                let mut usage = MTLAccelerationStructureUsage::Refit;
                if let Some(indices) = &opaque_indices {
                    let ib = buf_with(dev, indices).ok_or("triangle index buffer")?;
                    geo.setIndexType(MTLIndexType::UInt32);
                    geo.setIndexBuffer(Some(&ib));
                    if objc2::available!(macos = 26.0) {
                        usage |= MTLAccelerationStructureUsage::PreferFastIntersection;
                    }
                }
                desc.setUsage(usage);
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
            light_inputs: crate::pathtracer::AnimLightInputs::new(&ctx.mats, &ctx.env, ctx.raster_emission_visible),
            accels,
            descs,
            refit_scratches,
            vbufs,
            b_tris: buf_with(dev, &tri_g).ok_or("buffer")?,
            b_triv: buf_with(dev, &tri_v).ok_or("buffer")?,
            material_program: material_program(
                &mats,
                &lights,
                meshl.is_empty() && ls.mesh_entry.is_none(),
                env.solid.is_some(),
            ),
            b_mats: material_buffer(g, &mats, ctx, None)?,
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
            has_transmission,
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
            mirror_plane: ls.mirror_plane,
            n_sel: ls.sel_pdf.len() as u32,
            max_bounce: ctx.max_bounce,
            transport: ctx.transport,
            fog_color: ctx.fog_color,
            fog_density: ctx.fog_density,
            fog_box: fog_params(ctx),
            volume_bounces: ctx.volume_bounces,
            medium: medium(ctx),
            fog_anisotropy: ctx.fog_anisotropy,
            refit_count: 0,
            pending_as: None,
            deferred_profile: Arc::new(Mutex::new(GpuAnimProfile::default())),
            deferred_accs: Arc::new(Mutex::new(Vec::new())),
            shutter_acc: None,
            stable: stable::State::requested(),
            rgba_pool: Arc::new(Mutex::new(Vec::new())),
            deferred_event: None,
            event_value: 0,
            last_trace: None,
            allow_sample_reuse: neoblender_ir::envvar::var("ANIM_TEMPORAL_REUSE").map_or(true, |v| v == "1"),
            history: None,
            moving_glass: MovingGlass::default(),
            // The initial partner flags already describe these triangles.
            // Seed the broad phase here so that the first off-camera light
            // update need not repeat a full dielectric contact sweep.
            contact_cache: has_transmission.then(|| ContactCache::new(tris, &classes)),
            classes,
            no_contact_pairs: flags.iter().all(|f| f.0 < 2.),
            texture_data: if needs_texture_buffers(ctx) {
                Some(texture_buffers(dev, ctx, None, &[])?)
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

    /// Forward draws and reverse MIS must use the same pose. Build every
    /// replacement before publishing any of them, including empty tables
    /// when the last emitter collapses to zero area.
    fn replace_mesh_lights(&mut self, ls: &crate::pathtracer::LightSet) -> Result<(), String> {
        let dev = &*self.g.dev;
        let mesh = Self::mesh_lights(ls);
        let cdf = buf_with(dev, &ls.sel_cdf).ok_or("animation light CDF")?;
        let pdf = buf_with(dev, &ls.sel_pdf).ok_or("animation light PDF")?;
        let emitters = buf_with(dev, &mesh).ok_or("animation mesh lights")?;
        let alias = buf_with(dev, &ls.mesh_alias).ok_or("animation light aliases")?;
        let reverse = buf_with(dev, &ls.tri_to_mesh).ok_or("animation reverse light indices")?;
        self.b_sel_cdf = cdf;
        self.b_sel_pdf = pdf;
        self.b_meshl = emitters;
        self.b_mesh_alias = alias;
        self.b_t2m = reverse;
        self.n_mesh = mesh.len() as u32;
        self.n_sel = ls.sel_pdf.len() as u32;
        self.env_entry = ls.env_entry.map_or(-1, |i| i as i32);
        self.mesh_entry = ls.mesh_entry.map_or(-1, |i| i as i32);
        self.mesh_sphere = v4(ls.mesh_center, ls.mesh_radius);
        self.light_irrad = [ls.env_irrad, ls.mesh_power, 0., 0.];
        self.mirror_plane = ls.mirror_plane;
        // A first-frame proof of no mesh lights cannot survive an emitter
        // expanding from zero area. Use the generic material program.
        self.material_program = 0;
        // A moving light changes radiance even on static receivers outside
        // its swept bounds. Never export the slot's old radiance to a peer.
        self.history = None;
        self.stable = None;
        self.allow_sample_reuse = false;
        Ok(())
    }

    /// Incrementally patch ONLY dirty triangle ranges into GPU shared buffers and refit affected ASes in-place.
    pub(crate) fn update_dirty(
        &mut self,
        scene: &neoblender_ir::Scene,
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
        if let Some(state) = &mut self.stable {
            if !dirty_ranges.is_empty() {
                // Old and new bounds must both be collected before the refit.
                let old = unsafe { std::slice::from_raw_parts(tri_v_ptr, tris.len()) };
                state.moved(tris, old, dirty_ranges);
            }
        }
        let flags = if self.has_transmission && !dirty_ranges.is_empty() {
            let classes = &self.classes;
            let old = unsafe { std::slice::from_raw_parts(tri_v_ptr, tris.len()) };
            for ti in dirty_ranges.iter().cloned().flatten() {
                let tri = &tris[ti];
                if classes[tri.mat_idx as usize] & (THIN_SHEET | SOLID_GLASS) != 0 {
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
                    .is_none_or(|c| c.invalidated(tris, old, classes, dirty_ranges))
            {
                // Rebuilding the stationary-glass spatial grid on every
                // moving frame sorts thousands of bounds that never get
                // queried. Lazily recreate it once the glass comes to rest.
                self.contact_cache = (!moving).then(|| ContactCache::new(tris, classes));
                let update = contact_update(tris, classes, self.no_contact_pairs);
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
        // Only this slot owns these buffers. Its last reader has completed.
        if let Some(lights) = self
            .light_inputs
            .as_ref()
            .and_then(|inputs| inputs.refresh(scene, tris, dirty_ranges))
        {
            self.replace_mesh_lights(&lights)?;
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
        // A refractor split across the opaque and masked acceleration
        // structures can revisit a pose after disjoint per-slot refits. Make
        // traversal bounds depend on this pose only, even on the last frame.
        // Retain both slots and their independent accumulation leases. Static
        // holds returned above and other scene types keep the periodic refit.
        let do_rebuild = (self.has_transmission && self.has_transparent) || self.refit_count % 24 == 0;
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

    fn profile_trace(&mut self, cbs: &[Retained<ProtocolObject<dyn MTLCommandBuffer>>]) {
        profile_trace_commands(&mut self.profile, cbs, self.pending_as.take());
    }

    fn finish_trace(&mut self, cbs: &TraceCommands) -> Result<(), TraceFailure> {
        if let Some(last) = cbs.last() {
            last.waitUntilCompleted();
        }
        // An earlier command on the same queue may have failed even if the
        // last one completed. Never retry a partial geometry update in place.
        if let Some((cb, _)) = &self.pending_as {
            cb.waitUntilCompleted();
            completed(cb)?;
        }
        self.profile_trace(cbs);
        for cb in cbs.iter() {
            completed(cb).map_err(TraceFailure::Incomplete)?;
        }
        Ok(())
    }

    pub(crate) fn profile(&self) -> GpuAnimProfile {
        let mut p = self.profile.clone();
        if let Ok(deferred) = self.deferred_profile.lock() {
            p.add(&deferred);
        }
        p
    }

    #[allow(clippy::too_many_arguments)]
    fn animation_params(
        &self,
        cam0: &Camera,
        cam1: Option<&Camera>,
        win: crate::pathtracer::Window,
        sample_start: u32,
        sample_count: u32,
        total_spp: u32,
        seed: u32,
        anim_adaptive: f32,
    ) -> Params {
        let (w, h) = (win.w, win.h);
        Params {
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
            pixel_spread: 2.0 * cam0.half_h / win.film_h as f32,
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
            win_x: win.x,
            win_y: win.y,
            film_w: win.film_w,
            film_h: win.film_h,
            sample_group: 0,
            pad_g: [0; 2],
            precise_hit: hit_modes(crate::renderer_core_enabled(), false),
            fog_box: self.fog_box,
            volume_bounces: self.volume_bounces,
            medium: self.medium,
            limits: [0; 4],
            controls: [0.; 4],
            curves: [0; 4],
            fast_gi: [0.; 4],
            transparency: [0; 2],
            ao_factor: 1.,
            strand_colors_start: 0,
            flight_guide: 0,
            packed_refine: 0,
            replay_stride_minus_one: 0,
            replay_offset: 0,
            glass_guide: if (crate::pathtracer::physics_reference() || crate::pathtracer::reciprocal_bsdf())
                && self.mirror_plane[..3].iter().any(|&x| x != 0.)
            {
                // A negative signed height distinguishes a plane from a glass cone.
                if self.mirror_plane[3] > 0. {
                    self.mirror_plane.map(|x| -x)
                } else {
                    self.mirror_plane
                }
            } else if crate::pathtracer::physics_reference() {
                [0.; 4]
            } else {
                [0.; 4]
            },
        }
    }

    /// Trace `[sample_start .. sample_start + sample_count)` samples (optionally with continuous camera
    /// shutter blur between `cam0` and `cam1`). When `finalize` is true, optionally runs Metal NN denoise
    /// and returns `(hdr_color, albedo, normal, depth)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn trace_substep(
        &mut self,
        cam0: &Camera,
        cam1: Option<&Camera>,
        win: crate::pathtracer::Window,
        sample_start: u32,
        sample_count: u32,
        total_spp: u32,
        shutter_weight: f32,
        seed: u32,
        denoise: bool,
        separate_filter: bool,
        repair: Option<temporal::Repair<'_>>,
        finalize: bool,
        need_temporal_aovs: bool,
        defer: bool,
        ordered: bool,
        mut gpu_post: Option<(
            &mut crate::metal_post::MetalPost,
            crate::temporal::CameraFrame,
            bool,
            usize,
        )>,
    ) -> Result<Option<PendingGpuFrame>, TraceFailure> {
        let (w, h) = (win.w, win.h);
        let use_nn = denoise && !separate_filter && w >= 4 && h >= 4;
        if use_nn {
            crate::metal_nn::check_animation_size(w as usize, h as usize)?;
        }
        let g = self.g;
        let dev = &*g.dev;
        let npx = (w as usize) * (h as usize);
        let zero_copy = gpu_post.is_some() && finalize && sample_start == 0 && sample_count == total_spp;
        let defer = (defer || zero_copy) && finalize && sample_start == 0 && sample_count == total_spp;
        let has_volume =
            self.medium.liquid[1][3] > 0. || (self.fog_density > 0.0 && self.fog_color.iter().any(|&v| v > 0.0));
        let use_wf = self.texture_data.is_none()
            && (repair.is_some()
                || match neoblender_ir::envvar::var("WAVEFRONT").ok().as_deref() {
                    Some("0") => false,
                    Some("1") => true,
                    _ => self.has_transmission || self.has_transparent || has_volume,
                });

        let grid = ShutterGrid { width: w, height: h };
        let check_grid =
            repair.is_none() && !use_wf && sample_count < total_spp && npx <= u32::MAX as usize - grid.len();
        let capacity = npx + if check_grid { grid.len() } else { 0 };
        // A shutter owns its accumulator across calls. The still-render pool
        // is unlocked between substeps and can be overwritten by other sessions.
        let acc = if sample_start == 0 {
            AnimAcc::new(g, &self.deferred_accs, capacity)?
        } else {
            self.shutter_acc.take().ok_or("missing shutter accumulator")?
        };
        let acc_ref = acc.acc.as_ref().unwrap();
        if acc_ref.cap_px < capacity {
            return Err("shutter dimensions changed".into());
        }
        let (acc_c, acc_a, acc_n) = (acc_ref.acc_c.clone(), acc_ref.acc_a.clone(), acc_ref.acc_n.clone());

        let (as_opaque, as_transp) = match (self.group_slot[0], self.group_slot[1]) {
            (Some(a), Some(b)) => (&self.accels[a], &self.accels[b]),
            (Some(a), None) => (&self.accels[a], &self.accels[a]),
            (None, Some(b)) => (&self.accels[b], &self.accels[b]),
            (None, None) => return Err("empty AS".into()),
        };

        let anim_adaptive = if sample_start == 0 && sample_count == total_spp && finalize && denoise && cam1.is_none() {
            neoblender_ir::envvar::var("ANIM_ADAPTIVE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.)
                .unwrap_or(0.)
        } else {
            0.
        };
        let mut params = self.animation_params(
            cam0,
            cam1,
            win,
            sample_start,
            sample_count,
            total_spp,
            seed,
            anim_adaptive,
        );
        // Keep the original interval's weight across all command splits.
        // fwd.xyz is the camera axis. fwd1.w carries the ending focus.
        params.fwd[3] = shutter_weight;
        if let Some(end) = cam1 {
            params.set_shutter_optics(end);
        }
        // The fused shader reserves the all-ones row offset for shutter
        // packets. Continue the previous sum in sequential sample order.
        if ordered && shutter_weight == 0. && !use_wf && sample_count < total_spp {
            params.sample_group = u32::MAX;
        }
        let raster = self.raster_lighting.iter().any(|x| *x != 0.);
        let lanes = repair.as_ref().map_or(npx, |r| {
            // A converged observation can have a uniform check prefix and
            // no suffix jobs. The gather still resolves the previous sums.
            match r.plan.live() {
                0 if r.plan.prefix > 0 && r.gather.is_some() => npx,
                live => live,
            }
        });
        // Interior repairs have no prefix. Observations can start with a
        // full image then continue the Sobol sequence on selected pixels.
        let prefix = repair.as_ref().map_or(0, |r| r.plan.prefix);
        // An observation with a raw history gather can dispatch just
        // the changed pixels and still produce a full denoiser input.
        let observation = prefix > 0 || repair.as_ref().is_some_and(|r| r.gather.is_some());
        if repair.is_some() {
            if self.texture_data.is_some()
                || lanes == 0
                || lanes > npx
                || sample_start != 0
                || prefix >= sample_count
                || observation != finalize
                || (!observation && denoise)
                || defer
                || !separate_filter && need_temporal_aovs
            {
                return Err("invalid temporal repair pass".into());
            }
            params.adaptive_threshold = 0.;
        }
        let mut cbs = TraceCommands::default();
        let moving = !self.moving_glass.swept.is_empty();
        let eligible = self.allow_sample_reuse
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
        let history_on = eligible && !separate_filter && (!moving || guarded.is_some());
        let mut refine_counts = [0u32; 4];
        let (has_prev, pass1_spp, history_limit, refine_spp, hist_sobol_off) = if history_on {
            if self.history.as_ref().is_none_or(|x| x.cap != npx) {
                self.history = Some(AnimHistory::new(dev, npx, self.b_triv.length())?);
            }
            let hist = self.history.as_ref().unwrap();
            let has_prev = hist.params.as_ref().is_some_and(|old| params.same_optics(old));
            let (base, refine, refine_glass, cap) = if let Some(((base, extra), _)) = guarded {
                (base, extra, extra, 0)
            } else {
                let requested_base = neoblender_ir::envvar::var("ANIM_BASE_SPP")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok());
                let (base, remaining, cap) = history_budget(total_spp, requested_base);
                let refine = neoblender_ir::envvar::var("ANIM_REFINE_SPP")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(remaining)
                    .min(remaining);
                // Primary-visible transmissive pixels may refine with a different count (queue entries carry it).
                let refine_glass = neoblender_ir::envvar::var("ANIM_REFINE_GLASS")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(refine)
                    .min(total_spp.saturating_sub(base))
                    .min(255);
                (base, refine, refine_glass, cap)
            };
            refine_counts = [refine.min(255), refine_glass, self.moving_glass.swept.len() as u32, 0];
            let refine = refine.max(refine_glass);
            let pass1 = if has_prev { base } else { total_spp };
            // A rejected pixel consumes the suffix too. Do not reuse its
            // Sobol indices in the next pilot.
            let stride = total_spp.checked_next_power_of_two().unwrap_or(1 << 14);
            // Guarded frames keep the full-frame seed and ordered sample prefix.
            let sobol_off = if moving {
                0
            } else {
                params.seed = 42;
                hist.frame_seq.wrapping_mul(stride) & 0x3fff
            };
            params.adaptive_threshold = 0.;
            params.guide_mode = sobol_off << 16;
            (has_prev, pass1, cap, refine, sobol_off)
        } else {
            self.history = None;
            (false, sample_count, 0, 0, 0)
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
        let paced = neoblender_ir::envvar::var("CORE_PACED").as_deref() == Ok("1");
        let batch = animation_batch_limit(
            paced,
            params.adaptive_threshold > 0.,
            anim_wf_batch(lanes, pass1_spp, refine_spp, params.adaptive_threshold),
        );
        if use_wf || repair.is_some() {
            let wfc = g.wf_common()?;
            let wfs = g.wf_spec(
                self.has_transparent,
                has_volume,
                self.has_transmission,
                raster,
                false,
                params.precise_hit != 0,
                ShadeSpec {
                    animation_lights: if repair.is_some() {
                        fixed_light_count(params.n_sel)
                    } else {
                        0
                    },
                    ..Default::default()
                },
                false,
                params.medium.liquid_offset != 0,
                params.single_fog_mode(),
            )?;
            let full_batch = animation_batch_limit(paced, false, anim_wf_batch(npx, prefix, 0, 0.));
            let need_paths = (lanes * batch as usize).max(if prefix > 0 { npx * full_batch as usize } else { 0 });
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
                self.has_transmission || (has_volume && self.volume_bounces > 0),
                crate::pathtracer::physics_reference(),
            );
            let indices = repair.as_ref().map_or(&acc_a, |r| r.indices);
            let plan = repair.as_ref().map(|r| &r.plan);
            // A sparse repair may reuse the pool allocated for a full observation.
            // Never allocate extra space or expose stale lanes from a different image.
            let available = need_paths.max(wf.cap_paths.min(npx));
            let compact_limit = if paced { batch } else { u32::MAX };
            for step in temporal::batches(plan, npx, pass1_spp, batch, full_batch, available, compact_limit) {
                params.sample_start = sample_start + step.start;
                params.sample_count = step.samples;
                let rows = if step.live == 0 {
                    h as usize
                } else {
                    // Importance-sample the pixel filter only at silhouette
                    // repairs. Smooth radiance probes need uniform paths.
                    params.guide_mode = if !observation && step.offset == 0 {
                        0x1_1000
                    } else {
                        0x1000
                    };
                    params.pad_g[0] = step.live as u32;
                    step.live.div_ceil(w as usize)
                };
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
                    enc.setBuffer_offset_atIndex(Some(indices), step.offset, 10);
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
                        let bufs: [(&Buffer, usize); 24] = [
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
                            (&self.b_env, 13),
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
                        enc.setBuffer_offset_atIndex(Some(&self.b_env), 0, 10);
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
                    enc.setBuffer_offset_atIndex(Some(indices), step.offset, 6);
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
                cbs.push(cb);
            }
            _wf_guard_hold = Some(wf_guard);
        } else {
            if check_grid && total_spp == 64 {
                if let Some(state) = &mut self.stable {
                    state.prepare(g, &mut params, acc_ref, &self.b_lights, grid, &mut cbs)?;
                }
            }
            let mask =
                if ordered && params.precise_hit == 0 && params.medium.liquid_offset == 0 && !has_volume && !raster {
                    self.packet_program().unwrap_or(0)
                } else {
                    0
                };
            let pso = if mask != 0 {
                debug_assert_eq!(self.packet_program(), Some(mask));
                g.uniform_psos[mask as usize]
                    .get_or_init(|| {
                        g.specialize(
                            "render",
                            false,
                            false,
                            false,
                            false,
                            false,
                            false,
                            false,
                            false,
                            false,
                            ShadeSpec::default(),
                            false,
                            false,
                            0,
                            mask,
                            0,
                        )
                    })
                    .as_deref()
                    .map_err(|e| e.clone())?
            } else {
                g.pso(
                    self.has_transparent,
                    has_volume,
                    self.has_transmission,
                    self.texture_data.is_some(),
                    raster,
                    false,
                    false,
                    false,
                    params.precise_hit != 0,
                    params.medium.liquid_offset != 0,
                    0,
                )?
            };
            let mut done = 0;
            while done < pass1_spp {
                params.sample_start = sample_start + done;
                let limit = if anim_adaptive > 0. { 4 } else { pass1_spp };
                params.sample_count = (pass1_spp - done).min(animation_batch_limit(paced, anim_adaptive > 0., limit));
                done += params.sample_count;
                let cb = g.queue.commandBuffer().ok_or("command buffer")?;
                if paced {
                    cb.setLabel(Some(&NSString::from_str("nb.anim.trace")));
                }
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
                if check_grid {
                    let check = grid.params(params);
                    unsafe {
                        enc.setBytes_length_atIndex(NonNull::from(&check).cast(), std::mem::size_of::<Params>(), 1);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: check.width as usize,
                            height: check.height as usize,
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
                if history_on && done >= pass1_spp {
                    pending_mega_cb = Some(cb);
                } else {
                    cb.commit();
                    cbs.push(cb);
                }
            }
        }

        if observation {
            params.guide_mode = 0;
            params.pad_g[0] = 0;
        }
        // Check each completed substep so a bad early dispatch does not
        // waste the remaining samples. No CPU reads on deferred commands.
        let check_replay = || -> Result<(), TraceFailure> {
            if check_grid {
                for buf in [&acc_n, &acc_a, &acc_c] {
                    // The accumulator lease covers the image and grid. Its only
                    // writer has completed and the next step has not begun.
                    let plane =
                        unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<[f32; 4]>(), capacity) };
                    grid.check(plane).map_err(TraceFailure::Incomplete)?;
                }
            }
            Ok(())
        };
        if !finalize {
            self.finish_trace(&cbs)?;
            check_replay()?;
            if let Some(pass) = repair {
                pass.finish(&acc_c);
            } else {
                self.shutter_acc = Some(acc);
            }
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
                .unwrap_or(history_limit);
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
                let rpso = g.refine_pso(
                    self.has_transparent,
                    has_volume,
                    self.has_transmission,
                    raster,
                    params.medium.liquid_offset != 0,
                )?;
                params.sample_start = pass1_spp;
                params.sample_count = refine_spp;
                // All eight samples belong to one SIMD subgroup. Nonuniform
                // glass counts retain the generic atomic reduction.
                params.packed_refine = u32::from(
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
                    if params.packed_refine == 0 {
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
                    ShadeSpec::default(),
                    false,
                    params.medium.liquid_offset != 0,
                    params.single_fog_mode(),
                )?;
                let wf = _wf_guard_hold.as_ref().unwrap().as_ref().unwrap();
                let max_steps = params.transport.steps(
                    self.max_bounce,
                    self.has_transparent,
                    self.has_transmission || (has_volume && self.volume_bounces > 0),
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
                            let bufs: [(&Buffer, usize); 24] = [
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
                                (&self.b_env, 13),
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
                            enc.setBuffer_offset_atIndex(Some(&self.b_env), 0, 10);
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
        // Count complete uniform dispatches separately from shortened
        // history passes, adaptive tracing, substeps and regional repairs.
        if finalize && sample_start == 0 && sample_count == total_spp && repair.is_none() {
            if has_prev {
                self.profile.sample_reuse_frames += 1;
            } else if anim_adaptive == 0. && pass1_spp == total_spp {
                if neoblender_ir::envvar::var_os("ANIM_SPP_STATS").is_some() {
                    // Diagnostic only. Wait before reading the shared count plane
                    // and before the ideal-guide pass or any postprocessing.
                    for cb in cbs.iter() {
                        wait_anim_command(cb, "sample audit")?;
                    }
                    // SAFETY: this frame owns all npx float4 entries, initialized
                    // by the completed trace. Their w component counts new paths.
                    let counts =
                        unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
                    if counts.iter().any(|p| p[3] != total_spp as f32) {
                        return Err(format!("nonuniform animation sample count, expected {total_spp}").into());
                    }
                    eprintln!("nb: verified {npx} pixels at {total_spp} fresh spp");
                }
                self.profile.full_spp_frames += 1;
            }
        }
        if self.texture_data.is_none()
            && self.has_ideal_guide
            && !observation
            && guide_mode() != 1
            && sample_start == 0
            && sample_count == total_spp
            && denoise
        {
            let pass = guide_pass(
                g,
                &params,
                self.has_transparent,
                self.has_transmission,
                need_temporal_aovs,
            )?;
            if pass.bounded {
                wait_anim_trace(&cbs, &self.pending_as)?;
            }
            for tile in guide_tiles(params.width, params.height, pass.limit) {
                let cb = enqueue_ideal_guides(
                    g,
                    params,
                    tile,
                    self.has_transparent,
                    &pass,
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
                )?;
                if pass.bounded {
                    wait_anim_command(&cb, "ideal guide")?;
                }
                cbs.push(cb);
            }
        }
        let inv = if observation || anim_adaptive > 0. || history_on {
            0.
        } else {
            1.0 / total_spp.max(1) as f32
        };
        // Only complete, independent animation traces have unbiased second
        // moments and a common path count here. History and sparse repair
        // carry different statistics and use their own reconstruction.
        let smooth_glints = inv > 0.
            && total_spp >= 32
            && finalize
            && sample_start == 0
            && sample_count == total_spp
            && repair.is_none()
            && !separate_filter;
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
                .unwrap_or(0.75);
            let (nn_pending, post_cb) = if use_nn {
                let inputs = crate::metal_nn::Inputs {
                    color: &acc_c,
                    albedo: &acc_a,
                    normal: &acc_n,
                    stride: 4,
                    inv,
                    scale: None,
                    smooth_glints,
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
                let q = animation_queue(overlap)?;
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
                _acc: acc,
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
                acc,
                profile: self.deferred_profile.clone(),
                npx,
                inv,
                need_temporal_aovs,
            };
            self.last_trace = pending.cbs.last().cloned();
            if use_nn {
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
                    smooth_glints,
                };
                match crate::metal_nn::submit_animation(w as usize, h as usize, &inputs, dependency) {
                    Ok(nn) => pending.nn = Some(nn),
                    Err(e) => {
                        // Preserve denoiser quality on devices that cannot
                        // allocate a second queue/event or private NN plan.
                        // The regular queue submission is behind the trace.
                        eprintln!("nb: animation NN overlap unavailable ({e}), using the shared Metal queue");
                        pending.wait_trace()?;
                        let nn =
                            animation_filter("submission", crate::metal_nn::submit(w as usize, h as usize, &inputs))?;
                        let trace_end = pending.cbs.last().map_or(0.0, |cb| cb.GPUEndTime());
                        let (v, gpu_ms, read_ms, _) = animation_filter("completion", nn.wait_profiled(trace_end))?;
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
        // Validate current coverage before any historical radiance enters
        // the denoiser. This command shares the trace queue and fence.
        if let Some(gather) = repair.as_ref().and_then(|r| r.gather.as_ref()) {
            cbs.push(gather.encode(g, acc_ref)?);
        }
        // A silently undenoised anchor contaminates every recovered segment.
        // Ordinary film exports retain their usual fallback policy.
        let strict = neoblender_ir::envvar::var_os("ANIM_SHOT_STORE").is_some();
        self.finish_trace(&cbs)?;
        check_replay()?;
        if sample_start != 0 {
            // Full shutter weight, including any validated history. The
            // fresh-path ledger is separate from these normalization weights.
            let counts = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
            check_shutter_counts(counts, total_spp).map_err(TraceFailure::Incomplete)?;
            // Report observed counts only after the complete slot-by-slot check.
            // A history weight must never be advertised as a fresh path count.
            if self.stable.is_none() && neoblender_ir::envvar::var("ANIM_LOG_COUNTS").as_deref() == Ok("1") {
                eprintln!("verified_shutter {} {}", counts.len(), counts[0][3] as u32);
            }
        }
        // Opt-in first-frame diagnostics compare *before* neural filtering.
        if let Some(dir) = neoblender_ir::envvar::var_os("ANIM_SHUTTER_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            if !dir.join("c.f32").exists() {
                for (name, buf) in [("a", &acc_a), ("n", &acc_n), ("c", &acc_c)] {
                    // SAFETY: all trace writers have completed and the lease
                    // covers four 32-bit components per film pixel.
                    let raw = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), npx * 16) };
                    let mut file =
                        std::fs::File::create_new(dir.join(format!("{name}.f32"))).map_err(|e| e.to_string())?;
                    std::io::Write::write_all(&mut file, raw).map_err(|e| e.to_string())?;
                }
            }
        }
        let pending = if use_nn {
            let inputs = crate::metal_nn::Inputs {
                color: &acc_c,
                albedo: &acc_a,
                normal: &acc_n,
                stride: 4,
                inv,
                scale: None,
                smooth_glints,
            };
            // read_anim_acc(None) returns unfiltered pixels. There is no
            // OIDN pass here, so never report that result as a denoised film.
            Some(animation_filter(
                "submission",
                crate::metal_nn::submit(w as usize, h as usize, &inputs),
            )?)
        } else {
            None
        };
        let trace_end = cbs.iter().map(|cb| cb.GPUEndTime()).fold(0.0, f64::max);
        let denoised_opt = if let Some(p) = pending {
            let (v, gpu_ms, read_ms, _) = animation_filter("completion", p.wait_profiled(trace_end))?;
            self.profile.denoise_gpu_ms += gpu_ms;
            self.profile.readback_cpu_ms += read_ms;
            Some(v)
        } else {
            None
        };

        let read_start = std::time::Instant::now();
        if strict && inv > 0. && neoblender_ir::envvar::var("ANIM_SHOT_VERIFY").is_ok_and(|v| v == "1" || v == "counts")
        {
            // SAFETY: trace and NN writers have completed. This is the same
            // shared buffer and length consumed by read_anim_acc below.
            let counts = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr().cast::<[f32; 4]>(), npx) };
            if let Some(index) = counts.iter().position(|x| x[3] != total_spp as f32) {
                return Err(format!("incomplete shot pixel {index}: {} of {total_spp}", counts[index][3]).into());
            }
        }
        let out = read_anim_acc(acc_ref, npx, inv, need_temporal_aovs, denoised_opt);
        self.profile.readback_cpu_ms += read_start.elapsed().as_secs_f64() * 1e3;
        if check_grid && total_spp == 64 {
            if let Some(state) = &mut self.stable {
                state.finish(params, acc)?;
            }
        }
        Ok(Some(PendingGpuFrame::Ready(out)))
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_emitter_pipelines_do_not_leak_across_stills() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        for directional in [false, true] {
            let lookup = |emitters| {
                let shade = ShadeSpec {
                    fixed_lobes: directional,
                    directional,
                    emitters,
                    ..Default::default()
                };
                g.wf_spec(false, false, false, false, false, false, shade, false, false, 0)
                    .unwrap()
            };
            let loaded = g.still_lib.get().is_some();
            let packed_loaded = g.packed_lib.get().is_some();
            let off = lookup(false);
            assert_eq!(g.still_lib.get().is_some(), loaded || directional);
            let on = lookup(true);
            assert!(matches!(g.still_lib.get(), Some(Ok(_))));
            assert_eq!(g.packed_lib.get().is_some(), packed_loaded);
            assert!(!std::ptr::eq(off, on));
            assert!(std::ptr::eq(off, lookup(false)));
            assert!(std::ptr::eq(on, lookup(true)));
        }
        let transmission = |lobe_limit| {
            let shade = ShadeSpec {
                directional: lobe_limit != 0,
                lobe_limit,
                ..Default::default()
            };
            g.wf_spec(false, false, true, false, false, false, shade, false, false, 0)
                .unwrap()
        };
        let generic = transmission(0);
        let glass = transmission(1);
        assert!(g.packed_lib.get().is_some_and(Result::is_ok));
        let layered = transmission(2);
        assert!(!std::ptr::eq(generic, glass));
        assert!(!std::ptr::eq(generic, layered));
        assert!(!std::ptr::eq(glass, layered));
        assert!(std::ptr::eq(generic, transmission(0)));
        assert!(std::ptr::eq(glass, transmission(1)));
        assert!(std::ptr::eq(layered, transmission(2)));
        let opaque = |lobe_limit| {
            let shade = ShadeSpec {
                directional: true,
                lobe_limit,
                ..Default::default()
            };
            g.wf_spec(false, false, false, false, false, false, shade, false, false, 0)
                .unwrap()
        };
        let triple = opaque(3);
        assert!(!std::ptr::eq(triple, layered));
        for n in [1, 2] {
            let plain = opaque(n);
            assert!(!std::ptr::eq(plain, transmission(n)));
            assert!(!std::ptr::eq(plain, triple));
            assert!(std::ptr::eq(plain, opaque(n)));
        }
        assert!(std::ptr::eq(triple, opaque(3)));
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn layered_transmission_keeps_unlit_samples_and_their_neighbours() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let check = |mode: u32, marker: Option<usize>, done: u32| {
            let params = Params {
                width: 5,
                height: 5,
                guide_mode: 0x800 | mode,
                sample_start: done - 16,
                sample_count: 16,
                adaptive_min_spp: 16,
                adaptive_threshold: 0.015,
                ..Default::default()
            };
            let mut mask = AdaptiveGpu::new(g, 25, mode & 0x1000 != 0).unwrap();
            // Even perfect agreement between two black halves is insufficient
            // once any camera path has observed a stack of interfaces.
            let mut halves = [[0f32; 4]; 25];
            if let Some(i) = marker {
                halves[i][3] = 1.;
            }
            mask.half_sum = buf_with(&g.dev, &halves).unwrap();
            let color = buf_with(&g.dev, &[[0f32; 4]; 25]).unwrap();
            let guides = buf_with(&g.dev, &[[0f32, 0., 0., done as f32]; 25]).unwrap();
            let (_, count) =
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &guides, &guides, a)).unwrap();
            count
        };
        for mode in [0, 0x1000, 0x1060] {
            assert_eq!(check(mode, None, 16), 0);
            assert_eq!(check(mode, Some(12), 16), 9);
            assert_eq!(check(mode, Some(0), 16), 4);
            assert_eq!(check(mode, Some(12), 304), 9);
        }
        // The receiver experiment owns this channel and must retain its own stopping rule.
        assert_eq!(check(0x2000, Some(12), 16), 0);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_specular_budget_obeys_material_noise_and_pixel_identity() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let shade = ShadeSpec {
            directional: true,
            lobe_limit: 2,
            ..Default::default()
        };
        g.wf_spec(false, false, true, false, false, false, shade, false, false, 0)
            .unwrap();
        let run = |select: u32, tag: u32, variance: f32, active: bool, index: usize| {
            let params = Params {
                width: 5,
                height: 5,
                guide_mode: 0x1800,
                sample_start: 240,
                sample_count: 16,
                adaptive_threshold: 0.025,
                replay_stride_minus_one: (256 << 8) | (select << 2),
                packed_refine: (20 + 25) * 4,
                ..Default::default()
            };
            let mut control = [0u32; 24 + 25];
            control[20 + index] = tag;
            control[20 + 25..].fill(u32::MAX);
            let ctrl = buf_with(&g.dev, &control).unwrap();
            let mut gpu = AdaptiveGpu::new(g, 25, true).unwrap();
            gpu.use_specular_budget(g, &ctrl, 25).unwrap();
            let mut active_pixels = [1u32; 25];
            active_pixels[index] = u32::from(active);
            gpu.active = buf_with(&g.dev, &active_pixels).unwrap();
            gpu.half_sum = buf_with(&g.dev, &[[12.8f32, 12.8, 12.8, 0.]; 25]).unwrap();
            let mut color = [[25.6f32, 25.6, 25.6, 2.56]; 25];
            color[index][3] += 256. * 255. * variance;
            let color = buf_with(&g.dev, &color).unwrap();
            let aov = buf_with(&g.dev, &[[0f32, 0., 0., 256.]; 25]).unwrap();
            let (_, n) = crate::metal_still::run(true, 0, |a| gpu.check(g, &params, &color, &aov, &aov, a)).unwrap();
            // SAFETY: the check and dilation have completed on this shared allocation.
            let after = unsafe { std::slice::from_raw_parts(ctrl.contents().as_ptr().cast::<u32>(), control.len()) };
            assert_eq!(after, control);
            n
        };
        assert_eq!(run(1, 1, 0.001, true, 12), 9);
        assert_eq!(run(1, 2, 0.001, true, 12), 0);
        assert_eq!(run(2, 2, 0.001, true, 0), 4);
        assert_eq!(run(3, 1, 0., true, 12), 0);
        assert_eq!(run(3, 2, 0.001, false, 12), 0);
        assert_eq!(run(3, 0, 0.001, true, 12), 0);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_caustic_mask() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let count = |n: f32, glass: f32, spike: bool, sharp: bool, chromatic: bool| {
            let params = Params {
                width: 7,
                height: 1,
                guide_mode: 0x800 | 0x1000 | 0x400 | 0x8000 | if sharp { 0x200 } else { 0 },
                sample_count: n as u32,
                adaptive_threshold: 0.1,
                ..Default::default()
            };
            let mut mask = AdaptiveGpu::new(g, 7, true).unwrap();
            let mut halves = [[0.5 * n, 0.5 * n, 0.5 * n, 0.]; 7];
            halves[3][3] = glass;
            if chromatic {
                halves[3][0] = 0.;
            }
            mask.half_sum = buf_with(&g.dev, &halves).unwrap();
            let mut sum = [[n, n, n, n]; 7];
            if spike {
                sum[3][3] = 20. * n;
            }
            let color = buf_with(&g.dev, &sum).unwrap();
            let guides = buf_with(&g.dev, &[[0., 0., 0., n]; 7]).unwrap();
            let (_, k) =
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &guides, &guides, a)).unwrap();
            k
        };
        assert_eq!(count(16., 0., false, false, false), 0);
        assert_eq!(count(16., 0., false, true, false), 7);
        assert_eq!(count(32., 32., false, false, false), 3);
        assert_eq!(count(64., 64., false, false, false), 3);
        assert_eq!(count(32., 0., false, true, false), 7);
        assert_eq!(count(64., 0., false, true, false), 0);
        assert_eq!(count(64., 63., false, false, false), 3);
        assert_eq!(count(128., 63., false, false, false), 0);
        assert_eq!(count(128., 0., true, false, false), 3);
        assert_eq!(count(128., 0., false, false, true), 3);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires a queued Metal ray-tracing GPU"]
fn core_metal_plane_proximity() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        const W: usize = 35;
        const C: usize = W * W / 2;
        let probe = |mode, offset: usize, centre, opposed| {
            let mut gpu = AdaptiveGpu::new(g, W * W, true).unwrap();
            gpu.flat_end = 4;
            gpu.plane_edge = mode;
            gpu.neighbor = true;
            let mut radiance = vec![[0.2f32; 4]; W * W];
            radiance[C][0] = centre;
            radiance[C - 1][0] = 0.5;
            let color = buf_with(&g.dev, &radiance).unwrap();
            let albedo = buf_with(&g.dev, &vec![[0.2f32, 0.2, 0.2, 1.]; W * W]).unwrap();
            let mut normals = vec![[0f32, 0., 1., 0.]; W * W];
            normals[C + offset] = [1., 0., 0., 0.];
            if opposed {
                normals[C - offset] = [1., 0., 0., 0.];
            }
            let normals = buf_with(&g.dev, &normals).unwrap();
            let p = Params {
                width: W as u32,
                height: W as u32,
                guide_mode: 0x1800,
                adaptive_threshold: 0.45,
                sample_count: 1,
                ..Default::default()
            };
            crate::metal_still::run(true, 0, |a| gpu.check(g, &p, &color, &albedo, &normals, a)).unwrap();
            // Each call completes the command before reading this shared mask.
            let tag = |m: &AdaptiveGpu| unsafe { m.active.contents().as_ptr().cast::<u32>().add(C).read() };
            let pilot = tag(&gpu);
            if opposed && offset == 8 {
                let zeros = buf_with(&g.dev, &vec![[0f32; 4]; W * W]).unwrap();
                gpu.half_sum = zeros.clone();
                for (start, count, expected) in [(1, 15, 3), (16, 16, 0)] {
                    let p = Params {
                        width: W as u32,
                        height: W as u32,
                        guide_mode: 0x1800,
                        adaptive_threshold: 0.45,
                        sample_start: start,
                        sample_count: count,
                        ..Default::default()
                    };
                    crate::metal_still::run(true, 0, |a| gpu.check(g, &p, &zeros, &albedo, &normals, a)).unwrap();
                    assert_eq!(tag(&gpu), expected);
                }
            }
            pilot
        };
        assert_eq!(probe(0, 8, 0., false), 2);
        assert_eq!(probe(1, 8, 0., false), 1);
        assert_eq!(probe(1, 8, 2., false), 1);
        assert_eq!(probe(1, 10, 0., false), 2);
        assert_eq!(probe(5, 8, 0., false), 1);
        assert_eq!(probe(5, 8, 0., true), 3);
        assert_eq!(probe(5, 8 * W, 100., true), 3);
        assert_eq!(probe(5, 8 * (W + 1), 0., true), 3);
        assert_eq!(probe(5, 8 * (W - 1), 0., true), 3);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires a queued Metal ray-tracing GPU"]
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
        // A miss stores 65000 rounded to half, not zero. One real
        // receiver, including a hit without a usable normal, keeps the
        // pixel and both immediate neighbours in the ray queue.
        for (depth, normal, expected) in [(64992., 0., 0), (4., 0., 3), (64992., 1., 3)] {
            let params = Params {
                width: 13,
                height: 1,
                guide_mode: 0x800 | 0x1000 | 0x4000,
                adaptive_threshold: 0.05,
                // The geometry-only volume pilot is separate from Studio's dark
                // receiver rule. Set the same mode bit as the production rim pass.
                replay_stride_minus_one: 2,
                adaptive_min_spp: 64,
                sample_count: 16,
                ..Default::default()
            };
            let mask = AdaptiveGpu::new(g, 13, true).unwrap();
            let mut guides = [[0f32, 0., 0., 64992. * 16.]; 13];
            guides[6] = [normal, 0., 0., depth * 16.];
            let normals = buf_with(&g.dev, &guides).unwrap();
            let color = buf_with(&g.dev, &[[0f32; 4]; 13]).unwrap();
            let albedo = buf_with(&g.dev, &[[0f32, 0., 0., 16.]; 13]).unwrap();
            let (_, count) =
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &albedo, &normals, a)).unwrap();
            assert_eq!(count, expected);
        }
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_refinement_never_reactivates_a_stopped_pixel() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let p = Params {
            width: 13,
            height: 1,
            guide_mode: 0x800 | 0x1000 | 0x4000 | 0x8000,
            adaptive_min_spp: 8,
            sample_count: 64,
            ..Default::default()
        };
        let active: [u32; 13] = std::array::from_fn(|i| u32::from((3..10).contains(&i)));
        let a = active.map(|x| if x == 1 { 64. } else { 8. });
        let color = buf_with(&g.dev, &[[0f32; 4]; 13]).unwrap();
        let albedo = buf_with(&g.dev, &a.map(|n| [n, n, n, n])).unwrap();
        let check = |jump: f32, transmission: bool| {
            let mut guide = a.map(|n| [0f32, 0., n, n]);
            guide[6][0] = jump * 64.;
            let normals = buf_with(&g.dev, &guide).unwrap();
            let mut gpu = AdaptiveGpu::new(g, 13, true).unwrap();
            let mut sum = [[0f32; 4]; 13];
            if transmission {
                sum[3][3] = 1.;
            }
            gpu.half_sum = buf_with(&g.dev, &sum).unwrap();
            gpu.active = buf_with(&g.dev, &active).unwrap();
            // Production indices live in private storage. Use shared storage
            // here for CPU inspection after the command has completed.
            gpu.indices = Some(buf_with(&g.dev, &[u32::MAX; 13]).unwrap());
            let (_, count) =
                crate::metal_still::run(true, 0, |a| gpu.check(g, &p, &color, &albedo, &normals, a)).unwrap();
            // check() completed the command and the queue lives through this copy.
            let mut indices = unsafe {
                std::slice::from_raw_parts(gpu.indices.as_ref().unwrap().contents().as_ptr().cast::<u32>(), count)
            }
            .to_vec();
            indices.sort_unstable();
            indices
        };
        assert!(check(0., false).is_empty());
        assert!(check(0.1, false).is_empty());
        assert_eq!(check(0., true), [3, 4]);
        assert_eq!(check(1., false), [3, 4, 5, 6, 7, 8, 9]);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_reflected_detail_mask() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let p = Params {
            width: 129,
            height: 1,
            guide_mode: 0xc800,
            adaptive_min_spp: 8,
            sample_start: 60,
            sample_count: 4,
            ..Default::default()
        };
        let guides = buf_with(&g.dev, &[[0f32, 0., 64., 64.]; 129]).unwrap();
        let run = |transmitted: &[usize], dim: &[usize], pilot: bool, early: bool| {
            let mut p = p;
            if pilot {
                p.sample_start = 0;
                p.sample_count = 8;
            }
            let mut mask = AdaptiveGpu::new(g, 129, false).unwrap();
            mask.early_span = early;
            let mut sums = [[0f32; 4]; 129];
            for &index in transmitted {
                sums[index][3] = 1.;
            }
            mask.half_sum = buf_with(&g.dev, &sums).unwrap();
            let mut rgb = [[0f32; 4]; 129];
            for &index in dim {
                rgb[index][0] = 0.001 * 64.;
            }
            let color = buf_with(&g.dev, &rgb).unwrap();
            let (_, n) = crate::metal_still::run(true, 0, |a| mask.check(g, &p, &color, &guides, &guides, a)).unwrap();
            n
        };
        assert_eq!(run(&[64], &[8, 120], true, false), 9);
        assert_eq!(run(&[64], &[8, 120], true, true), 3);
        assert_eq!(run(&[], &[8, 120], true, true), 6);
        let check = |t: &[usize], d: &[usize]| run(t, d, false, false);
        assert_eq!(check(&[20, 100], &[1, 64, 127]), 9); // quiet centre protected, distant margins stop
        assert_eq!(check(&[], &[1, 64, 127]), 9); // no span, conservative fallback
        assert_eq!(check(&[0, 128], &[64]), 7); // edge of film, only two neighbours each
        assert_eq!(check(&[64], &[8, 120]), 3);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_cached_adaptive_pipelines_keep_masks_private() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let a = AdaptiveGpu::with_reuse(g, 129, true, true).unwrap();
        let b = AdaptiveGpu::with_reuse(g, 31, true, true).unwrap();
        assert!(std::ptr::eq(&*a.check, &*b.check));
        assert!(std::ptr::eq(&*a.dilate, &*b.dilate));
        assert!(!std::ptr::eq(&*a.active, &*b.active));
        assert!(!std::ptr::eq(&*a.half_sum, &*b.half_sum));
        assert_eq!(a.indices.unwrap().length(), 129 * 4);
        assert_eq!(b.indices.unwrap().length(), 31 * 4);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_glass_margins_require_a_span_and_dark_neighbours() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let p = Params {
            width: 129,
            height: 1,
            guide_mode: 0xc800,
            sample_count: 2,
            adaptive_min_spp: 12,
            ..Default::default()
        };
        let guides = buf_with(&g.dev, &[[0f32, 0., 0., 2.]; 129]).unwrap();
        let run = |ids: &[usize], hot: f32| {
            let mut mask = AdaptiveGpu::new(g, 129, false).unwrap();
            mask.early_span = true;
            mask.bright_glass = true;
            let mut half = [[0f32; 4]; 129];
            for &id in ids {
                half[id][3] = 1.;
            }
            mask.half_sum = buf_with(&g.dev, &half).unwrap();
            let mut c = [[0f32; 4]; 129];
            c[4][0] = hot * 2.;
            let rgb = buf_with(&g.dev, &c).unwrap();
            crate::metal_still::run(true, 0, |t| mask.check(g, &p, &rgb, &guides, &guides, t))
                .unwrap()
                .1
        };
        assert_eq!(run(&[], 0.), 129);
        assert_eq!(run(&[64], 0.), 17);
        assert_eq!(run(&[64], 0.001), 20);
        assert_eq!(run(&[32, 96], 0.), 81);
        assert_eq!(run(&[0, 128], 0.), 129);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_bright_glass_keeps_dark_gaps_and_mixed_primary_samples() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let run = |enabled, n: f32, energy: f32, through: f32, center: f32, z: f32, m2: f32| {
            let p = Params {
                width: 15,
                height: 1,
                guide_mode: 0xc800,
                sample_count: n as u32,
                adaptive_min_spp: 12,
                ..Default::default()
            };
            let mut mask = AdaptiveGpu::new(g, 15, false).unwrap();
            mask.stable_glass = true;
            mask.early_span = true;
            mask.bright_glass = enabled;
            let mut half = [[0.5 * n * energy, 0.5 * n * energy, 0.5 * n * energy, n]; 15];
            half[7] = [0.5 * n * center, 0.5 * n * center, 0.5 * n * center, n * through];
            mask.half_sum = buf_with(&g.dev, &half).unwrap();
            let mut colors = [[n * energy, n * energy, n * energy, n * energy * energy]; 15];
            colors[7] = [center * n, center * n, center * n, m2 * n];
            let c = buf_with(&g.dev, &colors).unwrap();
            let a = buf_with(&g.dev, &[[0., 0., 0., n]; 15]).unwrap();
            let mut ns = [[0., 0., n, n]; 15];
            ns[7][3] = z * n;
            let normal = buf_with(&g.dev, &ns).unwrap();
            crate::metal_still::run(true, 0, |t| mask.check(g, &p, &c, &a, &normal, t))
                .unwrap()
                .1
        };
        assert_eq!(run(false, 12., 2., 1., 2., 1., 4.), 15);
        assert_eq!(run(true, 8., 2., 1., 2., 1., 4.), 15);
        assert_eq!(run(true, 12., 2., 1., 2., 1., 4.), 0);
        assert_eq!(run(true, 12., 0.1, 1., 0.1, 1., 0.01), 15);
        assert_eq!(run(true, 12., 2., 0.5, 2., 1., 4.), 3);
        assert_eq!(run(true, 12., 2., 1., 2., 1., 40.), 3);
        assert_eq!(run(true, 12., 2., 1., 2., 2., 4.), 7);
        assert_eq!(run(true, 12., 2., 1., 0.1, 1., 0.01), 7);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_stable_glass_requires_uniform_guides_and_both_error_checks() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let live = |enabled, n: f32, primary: f32, class: f32, moment: f32, edge: f32| {
            let p = Params {
                width: 15,
                height: 1,
                sample_count: n as u32,
                adaptive_min_spp: 12,
                guide_mode: 0xc800,
                ..Default::default()
            };
            let mut mask = AdaptiveGpu::new(g, 15, false).unwrap();
            mask.stable_glass = enabled;
            let mut half = [[n * 0.5, n * 0.5, n * 0.5, n]; 15];
            half[7] = [class * n, class * n, class * n, primary * n];
            mask.half_sum = buf_with(&g.dev, &half).unwrap();
            let mut color = [[n; 4]; 15];
            color[7][3] = moment * n;
            let c = buf_with(&g.dev, &color).unwrap();
            let a = buf_with(&g.dev, &[[0., 0., 0., n]; 15]).unwrap();
            let mut guides = [[0., 0., n, n]; 15];
            guides[7][3] += edge * n;
            let norm = buf_with(&g.dev, &guides).unwrap();
            crate::metal_still::run(true, 0, |t| mask.check(g, &p, &c, &a, &norm, t))
                .unwrap()
                .1
        };
        assert_eq!(live(false, 80., 1., 0.5, 1., 0.), 15);
        assert_eq!(live(true, 12., 1., 0.5, 1., 0.), 15);
        assert_eq!(live(true, 80., 1., 0.5, 1., 0.), 0);
        assert_eq!(live(true, 80., 0.9, 0.5, 1., 0.), 3);
        assert_eq!(live(true, 80., 1., 0.8, 1.5, 0.), 3);
        assert_eq!(live(true, 80., 1., 0.5, 4., 0.), 3);
        assert_eq!(live(true, 80., 1., 0.5, 1., 0.2), 7);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_surround_requires_consistent_illumination() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let p = Params {
            width: 15,
            height: 1,
            sample_count: 4,
            adaptive_min_spp: 12,
            guide_mode: 0x4800,
            ..Default::default()
        };
        let run = |spp, a: f32, c: f32, centre: f32| {
            let m = spp as f32;
            let p = Params { sample_count: spp, ..p };
            let n = buf_with(&g.dev, &[[0f32, 0., m, m]; 15]).unwrap();
            let mut mask = AdaptiveGpu::new(g, 15, false).unwrap();
            mask.half_sum = buf_with(&g.dev, &[[0f32; 4]; 15]).unwrap();
            let a = buf_with(&g.dev, &[[m * a, m * a, m * a, m]; 15]).unwrap();
            let mut rgb = [[m * c; 4]; 15];
            rgb[7] = [m * centre; 4];
            let c = buf_with(&g.dev, &rgb).unwrap();
            let (_, count) = crate::metal_still::run(true, 0, |t| mask.check(g, &p, &c, &a, &n, t)).unwrap();
            count
        };
        // Even if invoked early, a matched low radiance must not retire
        // either side of the old 0.70 albedo discontinuity (audit P7).
        for spp in [2, 4, 8] {
            for a in [0.01, 0.024, 0.026, 0.5, 0.69, 0.7, 0.71, 0.8] {
                assert_eq!(run(spp, a, 0.005, 0.005), 15);
                assert_eq!(run(spp, a, 0.005, 0.25), 15);
            }
        }
        assert_eq!(run(2, 0.8, 1., 1.), 15);
        assert_eq!(run(8, 0.8, 1., 1.), 0);
        let check = |a, c, centre| run(4, a, c, centre);
        assert_eq!(check(0.01, 0.005, 0.005), 15);
        assert_eq!(check(0.01, 0.005, 0.25), 15);
        assert_eq!(check(0.8, 1., 1.), 0);
        assert_eq!(check(0.8, 1., 0.001), 3);
        assert_eq!(check(0.1, 0.01, 0.01), 15);
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn core_metal_focus_liquid_neighbors() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let check = |center: usize, rare: bool, rim: bool, strong: bool| {
            let n = if rim { 640f32 } else { 144f32 };
            let mut params = Params {
                width: 17,
                height: 1,
                guide_mode: 0x800 | 0x1000 | 0x4000,
                adaptive_threshold: 0.05,
                sample_count: n as u32,
                ..Default::default()
            };
            if rim {
                params.replay_stride_minus_one |= 2;
                params.sample_start = 560;
                params.sample_count = 80;
                params.adaptive_min_spp = 80;
            } else {
                params.medium.liquid[1][3] = 1.;
            }
            let mut mask = AdaptiveGpu::new(g, 17, true).unwrap();
            mask.half_sum = buf_with(&g.dev, &[[0f32; 4]; 17]).unwrap();
            let mut sums = [[0f32; 4]; 17];
            let total = if strong {
                800.
            } else if rim && rare {
                4. * n
            } else {
                3. * n
            };
            sums[center] = [
                total,
                total,
                total,
                if rare { total * total } else { total * total / n },
            ];
            let color = buf_with(&g.dev, &sums).unwrap();
            let normals = buf_with(&g.dev, &[[0f32; 4]; 17]).unwrap();
            let albedo = buf_with(&g.dev, &[[0f32, 0., 0., n]; 17]).unwrap();
            let (_, count) =
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &albedo, &normals, a)).unwrap();
            // A lone sample may schedule neighboring pixels but cannot
            // choose its own denominator, even at a film boundary.
            let active = unsafe { std::slice::from_raw_parts(mask.active.contents().as_ptr().cast::<u32>(), 17) };
            assert_eq!(active[center], 0);
            assert_eq!(active.iter().filter(|&&v| v != 0).count(), count as usize);
            count
        };
        assert_eq!(check(8, false, false, false), 0);
        // Two rings, each dilated by one pixel. Do not reinstate
        // the old nine-pixel fringe or clamp it onto the film edge.
        let expected = |x: i32| {
            (0i32..17)
                .filter(|&i| (0..17).any(|p: i32| (i - p).abs() <= 1 && matches!((p - x).abs(), 3 | 6)))
                .count()
        };
        assert_eq!(expected(8), 12);
        assert_eq!(expected(0), 6);
        for i in [0, 1, 6, 7, 8, 9, 10, 15, 16] {
            assert_eq!(check(i, true, false, false), expected(i as i32));
        }
        // A rare, energetic event reaches the far tier. A bright
        // constant emitter cannot trigger it. The source itself is
        // excluded even at the edge by the same non-clamped stencil.
        assert_eq!(check(0, true, false, true), 15);
        assert_eq!(check(0, false, false, true), 0);
        assert_eq!(check(8, true, false, true), 12);
        // On the second check only the two pixels on either side remain
        // active. The center alone cannot prolong its own sampling.
        assert_eq!(check(8, false, true, false), 0);
        assert_eq!(check(8, true, true, false), 4);
        assert_eq!(check(0, true, true, false), 2);
        // An isolated cluster of noisy paths beside a stable interface:
        // the pilot schedules only the intermediate tier. Even a new
        // bright path in that tier cannot change its predetermined stop.
        let mut params = Params {
            width: 17,
            height: 17,
            guide_mode: 0x800 | 0x1000 | 0x4000,
            adaptive_threshold: 0.05,
            sample_count: 144,
            adaptive_min_spp: 144,
            ..Default::default()
        };
        params.medium.liquid[1][3] = 1.;
        let mask = AdaptiveGpu::new(g, 289, true).unwrap();
        let mut c = [[36f32, 36., 36., 9.]; 289];
        for y in (2..=14).step_by(3) {
            for x in (2..=5).step_by(3) {
                c[y * 17 + x][3] = 36. * 36.;
            }
        }
        let a = buf_with(&g.dev, &[[0f32, 0., 0., 144.]; 289]).unwrap();
        let color = buf_with(&g.dev, &c).unwrap();
        let (_, first) = crate::metal_still::run(true, 0, |r| mask.check(g, &params, &color, &a, &a, r)).unwrap();
        assert!(first > 0 && first < 289);
        let active = unsafe { std::slice::from_raw_parts(mask.active.contents().as_ptr().cast::<u32>(), 289) };
        assert_eq!(active[8 * 17 + 8], 2);
        params.sample_start = 312;
        params.sample_count = 8;
        c[8 * 17 + 5] = [900., 900., 900., 810000.];
        let color = buf_with(&g.dev, &c).unwrap();
        let (_, last) = crate::metal_still::run(true, 0, |r| mask.check(g, &params, &color, &a, &a, r)).unwrap();
        assert_eq!(last, 0);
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
mod shutter_tests {
    use super::*;

    #[test]
    fn failed_animation_filter_cannot_publish_an_unfiltered_frame_or_retry() {
        for stage in ["submission", "completion"] {
            let mut submissions = 0;
            let result = trace_shutter(2, 1, |_, _, _, _| {
                submissions += 1;
                let frame = animation_filter::<()>(stage, Err("mock NN refused 96 x 64".into()))?;
                Ok(Some(frame))
            });
            assert_eq!(submissions, 1);
            assert_eq!(
                result.unwrap_err(),
                format!("animation denoiser {stage} failed: mock NN refused 96 x 64")
            );
        }
    }

    #[test]
    fn gpu_matches_cpu_shutter_uploads_optics_without_changing_pose() {
        let end = Camera {
            eye: [1., 2., 3.],
            fwd: [0., 0., -1.],
            right: [1., 0., 0.],
            up: [0., 1., 0.],
            half_w: 0.6,
            half_h: 0.4,
            aperture: 0.025,
            focus: 2.5,
        };
        let mut p = Params {
            eye1: v4(end.eye, 0.),
            fwd1: v4(end.fwd, 0.),
            right1: v4(end.right, 0.),
            up1: v4(end.up, 0.),
            ..Default::default()
        };
        p.set_shutter_optics(&end);
        assert_eq!(p.eye1, [1., 2., 3., 0.025]);
        assert_eq!(p.fwd1, [0., 0., -1., 2.5]);
        assert_eq!(p.right1, [1., 0., 0., 0.6]);
        assert_eq!(p.up1, [0., 1., 0., 0.4]);
    }

    #[test]
    fn gpu_matches_cpu_shutter_lens_changes_require_fresh_radiance() {
        let p = Params {
            half_w: 0.6,
            half_h: 0.4,
            aperture: 0.025,
            focus: 2.5,
            ..Default::default()
        };
        assert!(p.same_optics(&Params { eye: [1.; 4], ..p }));
        for changed in [
            Params { half_w: 0.3, ..p },
            Params { half_h: 0.2, ..p },
            Params { aperture: 0., ..p },
            Params { focus: 5., ..p },
        ] {
            assert!(!p.same_optics(&changed));
        }
        let pinhole = Params { aperture: 0., ..p };
        assert!(pinhole.same_optics(&Params { focus: 5., ..pinhole }));
    }

    #[test]
    fn fixed_shutter_specializes_only_proven_features() {
        let plain = MatG {
            base: [0.; 4],
            p1: [0.; 4],
            p2: [0.; 4],
            emis: [0.; 4],
            color2: [0.; 4],
            proc_: 0,
            pscale: 0.,
            pa: 0.,
            flags: 0,
        };
        let rect = LightG::default();
        let sun = LightG {
            kind: 2,
            ..LightG::default()
        };
        assert!(ordinary_lobes(&[plain, MatG { flags: 3, ..plain }]));
        for flags in [64, 256, 512, 4096, 65536, CURVE_PARAMETERS] {
            let prepared = MatG { flags, ..plain };
            assert!(!ordinary_lobes(&[plain, prepared]));
            assert_eq!(material_program(&[prepared], &[rect], true, true), 0);
        }
        assert_eq!(material_program(&[plain], &[rect], true, true), 7);
        assert_eq!(material_program(&[plain], &[sun], true, true), 11);
        assert_eq!(material_program(&[plain], &[sun, rect], true, true), 3);
        let mut metal = plain;
        metal.p1[0] = 0.2;
        assert_eq!(material_program(&[plain, metal], &[rect], true, true), 5);
        assert_eq!(material_program(&[plain], &[rect], true, false), 0);
        assert_eq!(material_program(&[plain], &[rect], false, true), 0);
        for extra in [
            MatG { proc_: 1, ..plain },
            MatG {
                emis: [0., 0., 0.2, 0.],
                ..plain
            },
            MatG {
                p1: [0., 1., 0., 0.01],
                ..plain
            },
            MatG {
                p1: [0., 1., 0.01, 0.],
                ..plain
            },
            MatG {
                p2: [0., 0.1, 0., 0.],
                ..plain
            },
        ] {
            assert_eq!(material_program(&[plain, extra], &[rect], true, true), 0);
        }
    }

    #[test]
    fn gpu_matches_cpu_shutter_keeps_indexed_refits_in_scene_order() {
        let mut ids = [50, 31, 17, 2, 0];
        let mut vertices = Vec::new();
        for point in [[0., 0., 1.], [0., 1., 0.], [1., 0., 0.], [0.; 3], [1., 0., 0.]] {
            for _ in 0..3 {
                vertices.extend_from_slice(&point);
            }
        }
        let indices = spatial_indices(&vertices, &mut ids).unwrap();
        assert_eq!(ids, [2, 17, 0, 31, 50]);
        assert_eq!(indices, [[9, 10, 11], [6, 7, 8], [12, 13, 14], [3, 4, 5], [0, 1, 2]]);
        // A scene-order edit still targets the same rendered primitive.
        vertices[0] = -5.;
        assert_eq!(vertices[indices[4][0] as usize * 3], -5.);
        assert!(spatial_indices(&[], &mut []).is_none());
    }

    #[test]
    fn gpu_matches_cpu_shutter_checks_rays_even_when_counts_are_complete() {
        for (width, height) in [(1, 1), (63, 65), (128, 96), (193, 117)] {
            let grid = ShutterGrid { width, height };
            let p = grid.params(Params::default());
            let n = (width * height) as usize;
            assert_eq!(p.replay_offset as usize, n);
            let mut plane: Vec<_> = (0..n).map(|i| [i as f32, 1., 0., 64.]).collect();
            for y in 0..p.height {
                for x in 0..p.width {
                    let pitch = p.replay_stride_minus_one + 1;
                    let pixel = (y * pitch + p.win_y) * width + x * pitch + p.win_x;
                    plane.push(plane[pixel as usize]);
                }
            }
            assert_eq!(plane.len(), n + grid.len());
            grid.check(&plane).unwrap();
            plane[n - 1][0] = -1.;
            check_shutter_counts(&plane[..n], 64).unwrap();
            assert!(grid.check(&plane).is_err());
        }
    }

    #[test]
    fn gpu_matches_cpu_shutter_replays_all_samples_after_partial_writes() {
        // Model a completed dispatch leaving an old half-frame (127 samples)
        // or skipping a later addition (63). Also cover a reported command
        // failure after partial writes, including the final substep.
        for (at, reported) in [(0, false), (17, false), (0, true), (17, true), (63, true)] {
            let mut counts = [[64.; 4]; 2];
            let mut attempts = 0;
            let mut calls = 0;
            let frame = trace_shutter(64, 64, |i, start, count, last| {
                calls += 1;
                attempts += usize::from(i == 0);
                assert_eq!((start, count), (i as u32, 1));
                let fail = attempts == 1 && i == at;
                for pixel in &mut counts[..if fail { 1 } else { 2 }] {
                    if start == 0 {
                        pixel[3] = 0.;
                    }
                    pixel[3] += count as f32;
                }
                if fail && reported {
                    return Err(TraceFailure::Incomplete("aborted".into()));
                }
                if last {
                    check_shutter_counts(&counts, 64).map_err(TraceFailure::Incomplete)?;
                }
                Ok(last.then_some(counts))
            })
            .unwrap();
            assert_eq!(attempts, 2);
            assert_eq!(calls, 64 + if reported { at + 1 } else { 64 });
            assert_eq!(frame, [[64.; 4]; 2]);
        }
    }

    #[test]
    fn gpu_matches_cpu_shutter_bounds_retries_and_preserves_uneven_budgets() {
        let mut calls = Vec::new();
        let result = trace_shutter::<()>(8, 3, |i, start, count, last| {
            calls.push((i, start, count));
            if last {
                return Err(TraceFailure::Incomplete("lost".into()));
            }
            Ok(None)
        });
        assert_eq!(result.unwrap_err(), "lost");
        assert_eq!(calls, [(0, 0, 3), (1, 3, 3), (2, 6, 2)].repeat(2));
        let mut calls = 0;
        let result = trace_shutter::<()>(64, 64, |_, _, _, _| {
            calls += 1;
            Err(TraceFailure::Fatal("bad geometry".into()))
        });
        assert_eq!(result.unwrap_err(), "bad geometry");
        assert_eq!(calls, 1);
        assert!(check_shutter_counts(&[[f32::NAN; 4]], 64).is_err());
    }
}

#[cfg(test)]
mod moving_glass_tests {
    use super::*;

    #[test]
    fn history_budgets_preserve_the_threshold_and_bound_old_radiance() {
        assert_eq!(history_budget(8, None), (8, 0, 0));
        assert_eq!(history_budget(12, None), (9, 3, 2));
        assert_eq!(history_budget(64, None), (48, 16, 12));
        for spp in 8..=256 {
            let (base, extra, cap) = history_budget(spp, None);
            assert!(base >= 8 && base * 4 >= 3 * spp);
            assert_eq!(base + extra, spp);
            assert!(cap <= extra && cap * 4 <= base);
        }
        assert_eq!(history_budget(64, Some(64)), (64, 0, 0));
        assert_eq!(history_budget(1024, Some(1)), (2, 255, 0));
    }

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
    fn paced_focus_preserves_adaptive_checks_and_bounds_full_passes() {
        let adaptive = anim_wf_batch(224 * 128, 16, 0, 0.01);
        assert_eq!(animation_batch_limit(true, true, adaptive), 4);
        assert_eq!(animation_batch_limit(false, false, 16), 16);
        let step = animation_batch_limit(true, false, 16);
        let samples = temporal::batches(None, 224 * 128, 16, step, step, 224 * 128, step)
            .map(|b| (b.start, b.samples))
            .collect::<Vec<_>>();
        assert_eq!(samples, (0..16).map(|i| (i, 1)).collect::<Vec<_>>());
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

#[path = "metal_temporal.rs"]
pub(crate) mod temporal;

#[cfg(test)]
#[path = "pathtracer/flight_test.rs"]
mod flight_test;
#[cfg(test)]
#[test]
#[ignore = "run under the shared Metal queue"]
fn core_metal_budget_masks() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let check = |w: usize, h: usize, samples: u32, bright: bool, hits: &[usize], floor: u32| {
            let n = w * h;
            let pilot = samples == 1;
            let params = Params {
                width: w as u32,
                height: h as u32,
                guide_mode: 0x1800
                    | if pilot && floor == 8 {
                        0x8080
                    } else if pilot {
                        0
                    } else {
                        0x8000
                    },
                adaptive_threshold: 0.25,
                sample_count: samples,
                adaptive_min_spp: 16,
                ..Default::default()
            };
            let mut mask = AdaptiveGpu::new(g, n, true).unwrap();
            mask.neighbor = pilot;
            mask.glass_error = pilot && floor == 8;
            mask.glass_floor = floor;
            let mut tagged = vec![[0f32; 4]; n];
            for &i in hits {
                tagged[i][3] = 1.;
            }
            mask.half_sum = buf_with(&g.dev, &tagged).unwrap();
            let mut rgb = vec![[0f32; 4]; n];
            if bright {
                rgb[n / 2][0] = 50.;
            }
            let color = buf_with(&g.dev, &rgb).unwrap();
            let aux = buf_with(&g.dev, &vec![[0., 0., 0., samples as f32]; n]).unwrap();
            let (_, count) =
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &aux, &aux, a)).unwrap();
            count
        };
        let test = |w, h, samples, bright, hits: &[usize]| check(w, h, samples, bright, hits, 0);
        // A single bright centre changes its two rings only. No second
        // dilation and no invocation can access outside the film.
        assert_eq!(test(17, 17, 1, false, &[]), 17 * 17 - 11 * 11);
        // The 35x11 zero neighbourhood can stop only outside x=[12,28].
        // A missed or absent object must leave every lane active.
        assert_eq!(check(41, 17, 1, false, &[], 8), 41 * 17);
        assert_eq!(check(41, 17, 1, false, &[8 * 41 + 20], 8), 41 * 17 - 18 * 11);
        assert_eq!(test(17, 17, 1, true, &[]), 17 * 17 - 11 * 11 + 16);
        assert_eq!(test(5, 2, 1, false, &[]), 10);
        // Mark a planar interior from the 16 surrounding probes.
        // A very bright centre changes its neighbours' decisions but
        // does not change its own tag. On pass two only the tag is read.
        for floor in [4, 8] {
            let w = 11usize;
            let n = w * w;
            let mut mask = AdaptiveGpu::new(g, n, true).unwrap();
            mask.neighbor = true;
            mask.flat_end = floor;
            let mut colors = vec![[0f32; 4]; n];
            for (i, v) in colors.iter_mut().enumerate() {
                v[0] = (i % 3) as f32 * 0.2;
            }
            colors[n / 2][0] = 50.;
            let c = buf_with(&g.dev, &colors).unwrap();
            mask.half_sum = buf_with(&g.dev, &vec![[0f32; 4]; n]).unwrap();
            for step in [1, 4, 8] {
                let params = Params {
                    width: w as u32,
                    height: w as u32,
                    guide_mode: 0x1800,
                    adaptive_threshold: 0.4,
                    sample_start: step - 1,
                    sample_count: 1,
                    ..Default::default()
                };
                let aux = buf_with(&g.dev, &vec![[0f32, 0., 0., step as f32]; n]).unwrap();
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &c, &aux, &aux, a)).unwrap();
                let tag = unsafe { mask.active.contents().as_ptr().cast::<u32>().add(n / 2).read() };
                assert_eq!(tag, if step < floor { 2 } else { 0 });
            }
        }
        // A bright centre alone must not promote itself to the second
        // prefix in a sparse glass interior. A mixed primary hit must.
        let w = 9;
        let n = w * w;
        let mut mask = AdaptiveGpu::new(g, n, true).unwrap();
        mask.glass_floor = 48;
        mask.interior = true;
        let params = Params {
            width: w as u32,
            height: w as u32,
            guide_mode: 0x9880,
            adaptive_threshold: 0.1,
            sample_start: 40,
            sample_count: 8,
            ..Default::default()
        };
        let mut rgb = vec![[0f32; 4]; n];
        rgb[n / 2][0] = 200.;
        let color = buf_with(&g.dev, &rgb).unwrap();
        let aux = buf_with(&g.dev, &vec![[0f32, 0., 0., 48.]; n]).unwrap();
        let mut counts = vec![[0f32, 0., 0., 48.]; n];
        for primary in [48., 47.] {
            counts[n / 2][3] = primary;
            mask.half_sum = buf_with(&g.dev, &counts).unwrap();
            mask.active = buf_with(&g.dev, &vec![1u32; n]).unwrap();
            crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &aux, &aux, a)).unwrap();
            let centre = unsafe { mask.active.contents().as_ptr().cast::<u32>().add(n / 2).read() };
            assert_eq!(centre, u32::from(primary < 48.));
        }
        // A hot centre cannot change its own target. A dark neighbourhood
        // needs a 64-sample prefix even when both halves are exactly zero.
        for (lum, second, expected, cap) in [
            (0f32, 0f32, 64, 0),
            (8., 8., 16, 0),
            (8., 24., 32, 0),
            (8., 56., 64, 0),
            (0., 0., 64, 32),
            (8., 8., 32, 32),
            (8., 24., 64, 48),
            (8., 56., 64, 48),
        ] {
            let mut mask = AdaptiveGpu::new(g, n, true).unwrap();
            mask.glass_error = true;
            mask.terminal_budget = cap;
            let mut rgb = vec![[lum, lum, lum, second]; n];
            rgb[n / 2] = [128., 128., 128., 16384.];
            let color = buf_with(&g.dev, &rgb).unwrap();
            for step in [8, 16, 32, 48, 64] {
                let params = Params {
                    width: w as u32,
                    height: w as u32,
                    guide_mode: 0x9880,
                    adaptive_threshold: 0.1,
                    sample_start: step - 1,
                    sample_count: 1,
                    ..Default::default()
                };
                let aux = buf_with(&g.dev, &vec![[0f32, 0., 0., step as f32]; n]).unwrap();
                mask.half_sum = aux.clone();
                crate::metal_still::run(true, 0, |a| mask.check(g, &params, &color, &aux, &aux, a)).unwrap();
                let tag = unsafe { mask.active.contents().as_ptr().cast::<u32>().add(n / 2).read() };
                assert_eq!(tag, if step < expected { expected } else { 0 });
            }
        }
        // An isolated terminal pixel can stop at the cap, without
        // making the adjacent guided receiver converge. A single mixed
        // neighbour must revoke the cap.
        for mixed in [false, true] {
            let mut mask = AdaptiveGpu::new(g, n, true).unwrap();
            mask.glass_error = true;
            mask.terminal_budget = 32;
            let params = Params {
                width: w as u32,
                height: w as u32,
                guide_mode: 0x9880,
                adaptive_threshold: 0.1,
                sample_start: 16,
                sample_count: 16,
                ..Default::default()
            };
            let mut rgb = vec![[0f32; 4]; n];
            rgb[n / 2][0] = 128.;
            let c = buf_with(&g.dev, &rgb).unwrap();
            let aux = buf_with(&g.dev, &vec![[0f32, 0., 0., 32.]; n]).unwrap();
            let mut guides = vec![[0f32; 4]; n];
            guides[n / 2 + 2][0] = 32.;
            let normals = buf_with(&g.dev, &guides).unwrap();
            let mut half = vec![[0f32; 4]; n];
            half[n / 2 - 1][3] = if mixed { 1. } else { 0. };
            mask.half_sum = buf_with(&g.dev, &half).unwrap();
            crate::metal_still::run(true, 0, |a| mask.check(g, &params, &c, &aux, &normals, a)).unwrap();
            let tags = unsafe { std::slice::from_raw_parts(mask.active.contents().as_ptr().cast::<u32>(), n) };
            assert_eq!(tags[n / 2], u32::from(mixed));
            assert_eq!(tags[n / 2 + 1], 1);
        }
        // Projected interval [25,61] plus eight pixels on either side.
        assert_eq!(test(97, 1, 4, false, &[25, 61]), 53);
        assert_eq!(test(97, 1, 4, false, &[0]), 9);
        assert_eq!(test(97, 1, 4, false, &[]), 97);
        assert_eq!(test(97, 1, 8, false, &[25, 61]), 0);
        // After the eight-sample span only actual hits and their 3x3
        // neighbourhood remain. Keep a black pixel even if both halves
        // are zero. Masks cannot reactivate pixels once retired.
        for floor in [48, 96] {
            for samples in [8, 16, 32, 48, 64, 80, 96] {
                let keep = usize::from(samples < floor);
                assert_eq!(check(97, 1, samples, false, &[0, 61], floor), 5 * keep);
                assert_eq!(check(13, 9, samples, false, &[58], floor), 9 * keep);
                assert_eq!(check(13, 9, samples, false, &[], floor), 0);
            }
        }
    });
}

#[cfg(feature = "huge-scenes")]
pub(crate) fn shading_tables() -> Vec<f32> {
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
    // Node glass also uses reflection tables with filtering enabled.
    {
        tab.extend_from_slice(crate::microfacet::reflection_tables());
        tab.extend_from_slice(crate::pathtracer::coat::data());
        tab.extend_from_slice(crate::pathtracer::conductor::data());
    }
    tab
}
