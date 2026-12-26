//! NVIDIA backend for the path tracer (`--features cuda`): OptiX (RT-core) intersection + CUDA shading.
//!
//! `cuda/nb_pt.cu` is a line-by-line port of `metal_pt.metal`, so all three devices (CPU, Metal, NVIDIA) trace the
//! same prepared scene with the same Sobol sampler, Principled closure, light set, world map and AgX view
//! transform. This file packs the scene exactly like `metal_pt.rs` (same 48/96/96/32-byte records and 272-byte
//! `Params`) and drives the C++ host shim `cuda/nb_host.cpp` (CUDA driver + OptiX, both loaded at run time, so a
//! `cuda` build still runs, on the CPU, where there is no NVIDIA driver).
//!
//! Denoising runs on the GPU right behind the trace with the OptiX AOV denoiser (albedo + normal guides) or OIDN on
//! the CUDA device, followed by the display transform (AgX through Blender's LUT), so a still comes back as RGBA8.
//!
//! Environment: `HB_CUDA_DEVICE=<ordinal>`, `HB_CUDA_DEBUG=1` (OptiX log), `HB_DEBUG=1` (timings).

use std::ffi::c_char;
use std::sync::{Mutex, OnceLock};

use neoblender_ir::ProceduralTex;

use crate::microfacet::tables;
use crate::pathtracer::{filter_table, Ctx, LightShape};
use crate::sampler::SOBOL_BYTES;

const PTX_PT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nb_pt.ptx"));
/// Optional OptiX modules, compiled by OptiX only when used: the ideal-specular guide pass, and the diagnostic
/// megakernel (HB_CUDA_WAVEFRONT=0).
const PTX_PT_G: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nb_pt_g.ptx"));
const PTX_PT_MK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nb_pt_mk.ptx"));
/// Wavefront kernels per feature combination (bit 0 alpha transparency, 1 volume, 2 transmission), then the extended
/// kernels for captured three.js scenes (image maps, camera background, source-light replay, depth fog). Fatbins with
/// machine code for the common GPU generations plus PTX (build.rs, `NB_CUDA_SASS`).
const PTX_KERNELS: [&[u8]; 9] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_0.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_1.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_2.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_3.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_4.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_5.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_6.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_7.fatbin")),
    include_bytes!(concat!(env!("OUT_DIR"), "/nb_wf_8.fatbin")),
];
/// Paths per wavefront batch: 16M (~17 spp at 720p, ~4.7 GB of path records) keeps the late bounces' queues full
/// and launches few; 13-17% faster than 4M at 128 spp on an RTX PRO 6000. Each launch is still one bounce step, far
/// below the ~2 s Windows display watchdog.
const PATHS_PER_LAUNCH: usize = 16 << 20;

/// Paths per launch (`NB_WF_PATHS` overrides, for experiments with larger wavefront batches).
fn paths_per_launch() -> usize {
    neoblender_ir::envvar::var("WF_PATHS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(PATHS_PER_LAUNCH)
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

pub(crate) struct GpuImage {
    /// Per-pixel averages (empty when the denoiser ran and the raw AOVs are not needed).
    pub color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// Output of the OptiX denoiser when requested and successful.
    pub denoised: Option<Vec<[f32; 3]>>,
    /// GPU time of the denoiser (0 without it).
    pub denoise_ms: f64,
    /// Which GPU denoiser produced `denoised`.
    pub denoiser: &'static str,
    /// Display-transformed RGBA8 (when a GPU display transform was requested and available); `denoised` /
    /// `color` are then not read back.
    pub rgba: Option<Vec<u8>>,
}

/// GPU display transform code for `view` (1 Standard, 2 AgX through Blender's LUT), uploading the LUT on first use;
/// None when only the CPU can do it (analytic AgX fallback).
fn gpu_display(view: crate::tonemap::ViewTransform) -> Option<u32> {
    match view {
        crate::tonemap::ViewTransform::Standard => Some(1),
        crate::tonemap::ViewTransform::AgX => {
            static LUT_OK: OnceLock<bool> = OnceLock::new();
            let ok = *LUT_OK.get_or_init(|| {
                let Some((n, data)) = crate::tonemap::agx_lut() else {
                    return false;
                };
                let m: Vec<f32> = crate::tonemap::AGX_REC709_TO_EGAMUT.iter().flatten().copied().collect();
                let (lo, hi) = crate::tonemap::AGX_LOG2_RANGE;
                let mut err = [0u8; 512];
                unsafe {
                    sys::nbc_set_agx_lut(
                        n as u32,
                        data.as_ptr() as *const f32,
                        m.as_ptr(),
                        lo,
                        hi,
                        err.as_mut_ptr() as *mut c_char,
                        err.len() as i32,
                    ) == 0
                }
            });
            ok.then_some(2)
        }
        // The three.js source transfer curves stay on the CPU.
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Packed scene records (identical to metal_pt.rs)
// ---------------------------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Params {
    width: u32,
    height: u32,
    sample_start: u32,
    sample_count: u32,
    seed: u32,
    max_bounce: u32,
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
    pad_a1: u32,
    eye1: [f32; 4],
    fwd1: [f32; 4],
    right1: [f32; 4],
    up1: [f32; 4],
    camera_bg: [f32; 4],
    raster_lighting: [f32; 4],
    fog: [f32; 4],
    fog_color: [f32; 4],
    tex_bg: u32,
    /// Region renders (nb_shared.h): window origin `x | y << 16` and frame size `w | h << 16`; 0 = whole frame.
    win_xy: u32,
    film_wh: u32,
    pad_t: u32,
    env_irrad: f32,
    mesh_power: f32,
    light_mode: u32,
    n_lightw: u32,
    mesh_sphere: [f32; 4],
    lightw: [LightW; MAX_LIGHTW],
}

/// Local light-selection record of an analytic light (nb_shared.h NbLightW), kept in the launch parameters.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LightW {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
}
const MAX_LIGHTW: usize = 16;

/// The local-selection records of the first MAX_LIGHTW analytic lights (selection is local only up to 16 entries,
/// so whenever it applies every analytic light is here) and how many there are.
fn light_w(ctx: &Ctx) -> ([LightW; MAX_LIGHTW], u32) {
    let lum = |c: [f32; 3]| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(1e-8);
    let mut out = [LightW::default(); MAX_LIGHTW];
    for (w, l) in out.iter_mut().zip(&ctx.lights.analytic) {
        *w = match l.shape {
            LightShape::Rect { c, lu, lv, n, .. } => LightW {
                a: v4(c, lum(l.le)),
                b: v4(n, lu * lv),
                c: [0.0; 4],
            },
            LightShape::Point { p, r, spot } => {
                let (axis, cos_half, smooth) = spot.unwrap_or(([0.0; 3], 0.0, 0.0));
                LightW {
                    a: v4(p, lum(l.le)),
                    b: v4(axis, r),
                    c: [1.0, spot.is_some() as u32 as f32, cos_half, smooth],
                }
            }
            LightShape::Sun { .. } => LightW {
                a: [0.0, 0.0, 0.0, lum(l.le)],
                b: [0.0; 4],
                c: [2.0, 0.0, 0.0, 0.0],
            },
        };
    }
    (out, ctx.lights.analytic.len().min(MAX_LIGHTW) as u32)
}

/// `NB_LIGHT_SELECTION=global`: the scene-wide power CDF instead of position-aware selection (diagnostic A/B).
fn light_mode() -> u32 {
    neoblender_ir::envvar::var("LIGHT_SELECTION").is_ok_and(|v| v.eq_ignore_ascii_case("global")) as u32
}

// Image maps match nb_shared.h. CUDA stores slab data separately from TexMatG.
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

/// Image maps of a scene: deduplicated RGBA8 atlas, image table, per-material and per-triangle records, and the
/// camera background image (`u32::MAX` = none).
struct TexPack {
    px: Vec<u32>,
    desc: Vec<ImageDescG>,
    mats: Vec<TexMatG>,
    uv: Vec<TexTriG>,
    bg: u32,
}

fn pack_textures(ctx: &Ctx) -> Option<TexPack> {
    use crate::textures::LoadedMap;
    if !ctx.mats.iter().any(|m| m.maps.is_some()) && ctx.camera_background_map.is_none() {
        return None;
    }
    let mut px = Vec::<u32>::new();
    let mut offsets = std::collections::HashMap::<String, u32>::new();
    let mut desc = Vec::<ImageDescG>::new();
    let mut add = |map: Option<&LoadedMap>| -> u32 {
        let Some(map) = map else { return u32::MAX };
        let offset = *offsets.entry(map.spec.path.clone()).or_insert_with(|| {
            let o = px.len() as u32;
            px.extend(
                map.image
                    .rgba
                    .chunks_exact(4)
                    .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            );
            o
        });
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
        desc.push(ImageDescG {
            info: [offset, map.image.width, map.image.height, flags],
            row0: [m[0], m[3], m[6], 0.0],
            row1: [m[1], m[4], m[7], 0.0],
        });
        desc.len() as u32 - 1
    };
    let mut mats = Vec::with_capacity(ctx.mats.len());
    for mi in &ctx.mats {
        let mut tm = TexMatG {
            ids0: [u32::MAX; 4],
            ids1: [u32::MAX, u32::MAX, u32::MAX, 0],
            factors: [1.0, 1.0, 0.0, 0.0],
        };
        if let Some(m) = &mi.maps {
            tm.ids0 = [
                add(m.base.as_ref()),
                add(m.rough.as_ref()),
                add(m.metallic.as_ref()),
                add(m.emission.as_ref()),
            ];
            tm.ids1 = [
                add(m.alpha.as_ref()),
                add(m.normal.as_ref()),
                add(m.ao.as_ref()),
                1 | ((m.transparent as u32) << 1) | ((m.unlit as u32) << 2),
            ];
            tm.factors = [m.scale[0], m.scale[1], m.ao_strength, m.alpha_test];
        }
        mats.push(tm);
    }
    let bg = add(ctx.camera_background_map.as_ref());
    if px.is_empty() {
        // Maps whose images failed to load: keep the buffers non-empty so the device pointers are valid.
        px.push(u32::MAX);
    }
    let pair = |a: [f32; 2], b: [f32; 2]| [a[0], a[1], b[0], b[1]];
    let uv = ctx
        .tris
        .iter()
        .map(|t| TexTriG {
            a: pair(t.uv0, t.extra_uv[0]),
            b: pair(t.uv1, t.extra_uv[1]),
            c: pair(t.uv2, t.extra_uv[2]),
        })
        .collect();
    if desc.is_empty() {
        desc.push(ImageDescG {
            info: [0, 1, 1, 0],
            row0: [1.0, 0.0, 0.0, 0.0],
            row1: [0.0, 1.0, 0.0, 0.0],
        });
    }
    Some(TexPack { px, desc, mats, uv, bg })
}

/// Alpha transparency of a material, including image-map alpha (cutout or blended), which puts its triangles in
/// the any-hit acceleration structure even at opacity 1.
fn mat_transparent(mi: &crate::pathtracer::MatInfo) -> bool {
    mi.transparency > 0.0 || mi.maps.as_ref().is_some_and(|m| m.transparent || m.alpha_test > 0.0)
}

/// Captured physical thickness per material (`NbLaunch::mat_thin`): glass tint on entry, w = thickness (-1 none).
/// Empty when no material has one.
fn pack_thin(ctx: &Ctx) -> Vec<[f32; 4]> {
    if !ctx.mats.iter().any(|m| m.m.thickness.is_some()) {
        return Vec::new();
    }
    ctx.mats
        .iter()
        .map(|m| match m.m.thickness {
            Some(t) => v4(m.m.nominal_transmittance(), t.max(0.0)),
            None => [1.0, 1.0, 1.0, -1.0],
        })
        .collect()
}

/// Scene features only the extended kernels implement (docs/PBR_PARITY.md rounds 8-9).
fn needs_ext(ctx: &Ctx) -> bool {
    ctx.mats.iter().any(|m| m.maps.is_some() || m.m.thickness.is_some())
        || ctx.camera_background.is_some()
        || ctx.camera_background_map.is_some()
        || ctx.raster_fog.is_some()
        || ctx.raster_ambient.iter().any(|x| *x != 0.0)
        || ctx.raster_emission_visible
        || ctx.raster_direct_rough
}

/// Identity of the image maps (paths and sampling settings) for the scene cache key.
fn maps_key(ctx: &Ctx) -> Vec<u8> {
    let mut k = String::new();
    for m in ctx.mats.iter().filter_map(|m| m.maps.as_ref()) {
        for map in [&m.base, &m.rough, &m.metallic, &m.emission, &m.alpha, &m.normal, &m.ao] {
            if let Some(map) = map {
                k.push_str(&format!("{:?};", map.spec));
            } else {
                k.push_str("-;");
            }
        }
        k.push_str(&format!(
            "{:?}{:?}{:?}{:?}{:?}|",
            m.scale, m.ao_strength, m.alpha_test, m.transparent, m.unlit
        ));
    }
    if let Some(bg) = &ctx.camera_background_map {
        k.push_str(&format!("bg{:?}", bg.spec));
    }
    k.into_bytes()
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let m = mant + 0x1000;
    if (m & 0x0080_0000) != 0 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | ((m >> 13) as u16)
    }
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LightG {
    kind: u32,
    has_spot: u32,
    _pad: [u32; 2],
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

const _: () = assert!(std::mem::size_of::<Params>() == 1152);
const _: () = assert!(std::mem::size_of::<ImageDescG>() == 48);
const _: () = assert!(std::mem::size_of::<TexMatG>() == 48);
const _: () = assert!(std::mem::size_of::<TexTriG>() == 48);
const _: () = assert!(std::mem::size_of::<RenderDesc>() == 1296);
const _: () = assert!(std::mem::size_of::<RenderOut>() == 112);
const _: () = assert!(std::mem::size_of::<TriG>() == 48);
const _: () = assert!(std::mem::size_of::<TriV>() == 48);
const _: () = assert!(std::mem::size_of::<MatG>() == 96);
const _: () = assert!(std::mem::size_of::<LightG>() == 96);
const _: () = assert!(std::mem::size_of::<MeshL>() == 32);

fn v4(a: [f32; 3], w: f32) -> [f32; 4] {
    [a[0], a[1], a[2], w]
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
        // No CUDA kernel for it yet: the base colour only.
        ProceduralTex::Grain { .. } => (0, 0.0, 0.0, [0.0; 3]),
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
        flags: mi.bump.is_some() as u32,
    }
}

fn light_g(l: &crate::pathtracer::AnalyticLight) -> LightG {
    let mut g = LightG {
        le: v4(l.le, 0.0),
        ..Default::default()
    };
    match l.shape {
        LightShape::Rect { c, u, v, lu, lv, n } => {
            g.kind = 0;
            g.a = v4(c, lu);
            g.b = v4(u, lv);
            g.c = v4(v, 0.0);
            g.d = v4(n, 0.0);
        }
        LightShape::Point { p, r, spot } => {
            g.kind = 1;
            g.a = v4(p, r);
            if let Some((axis, cos_half, smooth)) = spot {
                g.has_spot = 1;
                g.b = v4(axis, cos_half);
                g.c = [smooth, 0.0, 0.0, 0.0];
            }
        }
        LightShape::Sun { d, cos_half, frame } => {
            g.kind = 2;
            g.a = v4(d, cos_half);
            g.b = v4(frame.0, 0.0);
            g.c = v4(frame.1, 0.0);
        }
    }
    g
}

fn tri_g(t: &crate::bvh::PackedTri) -> TriG {
    TriG {
        gn: v4(t.geo_n, 0.0),
        n0: h4(t.n0),
        n1: h4(t.n1),
        n2: h4(t.n2),
        mat: t.mat_idx,
        obj: t.obj_idx,
    }
}

fn tri_v(t: &crate::bvh::PackedTri) -> TriV {
    TriV {
        v0: v4(t.v0, 0.0),
        e1: v4(t.e1, 0.0),
        e2: v4(t.e2, 0.0),
    }
}

fn tri_verts(t: &crate::bvh::PackedTri) -> [f32; 9] {
    [
        t.v0[0],
        t.v0[1],
        t.v0[2],
        t.v0[0] + t.e1[0],
        t.v0[1] + t.e1[1],
        t.v0[2] + t.e1[2],
        t.v0[0] + t.e2[0],
        t.v0[1] + t.e2[1],
        t.v0[2] + t.e2[2],
    ]
}

fn needs_ideal_guides(mats: &[MatG]) -> bool {
    mats.iter()
        .any(|m| m.base[3] <= 0.075 && (m.p1[0] > 0.5 || m.p1[2] > 0.5))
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

/// Cheap identity of a world map: the cached `EnvMap` allocation plus its size, strength and a sparse sample of
/// texels (hashing all 1024x512 texels would cost milliseconds per render).
fn env_key(env: &std::sync::Arc<crate::envmap::EnvMap>) -> Vec<u8> {
    let mut k = Vec::with_capacity(64 + 12 * 64);
    k.extend_from_slice(&(std::sync::Arc::as_ptr(env) as usize as u64).to_le_bytes());
    k.extend_from_slice(&(env.width as u64).to_le_bytes());
    k.extend_from_slice(&(env.height as u64).to_le_bytes());
    k.extend_from_slice(&env.strength.to_le_bytes());
    let n = env.pixels.len();
    for i in (0..n).step_by((n / 61).max(1)) {
        for c in env.pixels[i] {
            k.extend_from_slice(&c.to_le_bytes());
        }
    }
    k
}

fn slice_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

// ---------------------------------------------------------------------------------------------------------------
// FFI (cuda/nb_host.h)
// ---------------------------------------------------------------------------------------------------------------

#[repr(C)]
struct SceneDesc {
    tris: *const TriG,
    triv: *const TriV,
    n_tris: u32,
    mats: *const MatG,
    n_mats: u32,
    objinv: *const f32,
    n_objinv_rows: u32,
    lights: *const LightG,
    n_lights: u32,
    sel_cdf: *const f32,
    n_sel_cdf: u32,
    sel_pdf: *const f32,
    n_sel_pdf: u32,
    meshl: *const MeshL,
    n_meshl: u32,
    mesh_alias: *const crate::envmap::AliasEntry,
    n_mesh_alias: u32,
    tri_to_mesh: *const u32,
    n_tri_to_mesh: u32,
    prim_to_tri: *const u32,
    n_prim_to_tri: u32,
    verts: [*const f32; 2],
    n_group_tris: [u32; 2],
    env_px: *const f32,
    n_env_px: u32,
    env_alias: *const crate::envmap::AliasEntry,
    n_env_alias: u32,
    allow_update: u32,
    tex_px: *const u32,
    n_tex_px: u32,
    tex_desc: *const ImageDescG,
    n_tex_desc: u32,
    tex_mats: *const TexMatG,
    n_tex_mats: u32,
    tex_uv: *const TexTriG,
    n_tex_uv: u32,
    mat_thin: *const f32,
    n_mat_thin: u32,
    contact_tri: *const u32,
    n_contact_tri: u32,
    contact_lists: *const ContactListG,
    n_contact_lists: u32,
    contact_idx: *const u32,
    n_contact_idx: u32,
}

#[repr(C)]
struct BufWrite {
    buf: u32,
    pad: u32,
    offset: u64,
    size: u64,
    src: *const u8,
}

const BUF_TRIS: u32 = 0;
const BUF_TRIV: u32 = 1;
const BUF_VERTS0: u32 = 2;
const BUF_OBJINV: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RenderDesc {
    p: Params,
    sample_start: u32,
    sample_count: u32,
    batch: u32,
    total_spp: u32,
    fc_transparent: u32,
    fc_volume: u32,
    fc_transmission: u32,
    guides: u32,
    guide_spp: u32,
    finalize: u32,
    denoiser: u32,
    adaptive: u32,
    want_raw: u32,
    want_depth: u32,
    oidn_quality: i32,
    display: u32,
    exposure_k: f32,
    temporal: u32,
    tcam: [f32; 14],
    adapt_threshold: f32,
    adapt_first: u32,
    adapt_step: u32,
    fc_ext: u32,
}

#[repr(C)]
struct RenderOut {
    color: *mut f32,
    albedo: *mut f32,
    normal: *mut f32,
    depth: *mut f32,
    denoised: *mut f32,
    rgba: *mut u8,
    trace_ms: f64,
    guide_ms: f64,
    denoise_ms: f64,
    readback_ms: f64,
    refit_ms: f64,
    denoised_ok: i32,
    rgba_ok: i32,
    adapt_checks: u32,
    adapt_active_end: u32,
    adapt_samples: u64,
}

impl Default for RenderOut {
    fn default() -> Self {
        Self {
            color: std::ptr::null_mut(),
            albedo: std::ptr::null_mut(),
            normal: std::ptr::null_mut(),
            depth: std::ptr::null_mut(),
            denoised: std::ptr::null_mut(),
            rgba: std::ptr::null_mut(),
            trace_ms: 0.0,
            guide_ms: 0.0,
            denoise_ms: 0.0,
            readback_ms: 0.0,
            refit_ms: 0.0,
            denoised_ok: 0,
            rgba_ok: 0,
            adapt_checks: 0,
            adapt_active_end: 0,
            adapt_samples: 0,
        }
    }
}

#[repr(C)]
struct RawScene {
    _p: [u8; 0],
}

#[cfg(nb_cuda_built)]
mod sys {
    use super::*;
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn nbc_init(
            ptx_pt: *const c_char,
            ptx_pt_len: usize,
            ptx_kernels: *const *const c_char,
            ptx_kernels_len: *const usize,
            tab: *const f32,
            n_tab: usize,
            sobol: *const u32,
            n_sobol: usize,
            ftab: *const f32,
            n_ftab: usize,
            guide_random: *const f32,
            n_guide_random: usize,
            err: *mut c_char,
            errlen: i32,
        ) -> i32;
        pub fn nbc_device_name(out: *mut c_char, len: i32) -> i32;
        pub fn nbc_set_extra_ptx(kind: u32, ptx: *const c_char, len: usize) -> i32;
        pub fn nbc_prewarm(variant: u32, err: *mut c_char, errlen: i32) -> i32;
        pub fn nbc_oidn_load(lib_path: *const c_char, err: *mut c_char, errlen: i32) -> i32;
        pub fn nbc_set_agx_lut(
            n: u32,
            data: *const f32,
            rec709_to_egamut: *const f32,
            log2_min: f32,
            log2_max: f32,
            err: *mut c_char,
            errlen: i32,
        ) -> i32;
        pub fn nbc_scene_create(
            d: *const SceneDesc,
            build_ms: *mut f64,
            err: *mut c_char,
            errlen: i32,
        ) -> *mut RawScene;
        pub fn nbc_scene_destroy(s: *mut RawScene);
        pub fn nbc_scene_update(
            s: *mut RawScene,
            writes: *const BufWrite,
            n: u32,
            group_mask: u32,
            rebuild: i32,
            err: *mut c_char,
            errlen: i32,
        ) -> i32;
        pub fn nbc_render(
            s: *mut RawScene,
            rd: *const RenderDesc,
            out: *mut RenderOut,
            err: *mut c_char,
            errlen: i32,
        ) -> i32;
    }
}

/// Without the CUDA toolkit at build time the backend compiles to stubs that report it unavailable.
#[cfg(not(nb_cuda_built))]
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
mod sys {
    use super::*;
    fn msg(err: *mut c_char, errlen: i32) {
        let m = b"built without the CUDA toolkit / OptiX headers (set CUDA_PATH and OPTIX_ROOT and rebuild)\0";
        if !err.is_null() && errlen > 0 {
            let n = m.len().min(errlen as usize);
            unsafe { std::ptr::copy_nonoverlapping(m.as_ptr() as *const c_char, err, n) };
            unsafe { *err.add(n - 1) = 0 };
        }
    }
    pub unsafe fn nbc_init(
        _: *const c_char,
        _: usize,
        _: *const *const c_char,
        _: *const usize,
        _: *const f32,
        _: usize,
        _: *const u32,
        _: usize,
        _: *const f32,
        _: usize,
        _: *const f32,
        _: usize,
        err: *mut c_char,
        errlen: i32,
    ) -> i32 {
        msg(err, errlen);
        1
    }
    pub unsafe fn nbc_device_name(_: *mut c_char, _: i32) -> i32 {
        1
    }
    pub unsafe fn nbc_set_extra_ptx(_: u32, _: *const c_char, _: usize) -> i32 {
        1
    }
    pub unsafe fn nbc_prewarm(_: u32, err: *mut c_char, errlen: i32) -> i32 {
        msg(err, errlen);
        1
    }
    pub unsafe fn nbc_oidn_load(_: *const c_char, err: *mut c_char, errlen: i32) -> i32 {
        msg(err, errlen);
        1
    }
    pub unsafe fn nbc_set_agx_lut(
        _: u32,
        _: *const f32,
        _: *const f32,
        _: f32,
        _: f32,
        err: *mut c_char,
        errlen: i32,
    ) -> i32 {
        msg(err, errlen);
        1
    }
    pub unsafe fn nbc_scene_create(_: *const SceneDesc, _: *mut f64, err: *mut c_char, errlen: i32) -> *mut RawScene {
        msg(err, errlen);
        std::ptr::null_mut()
    }
    pub unsafe fn nbc_scene_destroy(_: *mut RawScene) {}
    pub unsafe fn nbc_scene_update(
        _: *mut RawScene,
        _: *const BufWrite,
        _: u32,
        _: u32,
        _: i32,
        err: *mut c_char,
        errlen: i32,
    ) -> i32 {
        msg(err, errlen);
        1
    }
    pub unsafe fn nbc_render(
        _: *mut RawScene,
        _: *const RenderDesc,
        _: *mut RenderOut,
        err: *mut c_char,
        errlen: i32,
    ) -> i32 {
        msg(err, errlen);
        1
    }
}

fn err_string(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

fn init() -> Result<String, String> {
    let t = tables();
    let mut tab: Vec<f32> = Vec::new();
    tab.extend_from_slice(&t.e);
    tab.extend_from_slice(&t.e_avg);
    tab.extend_from_slice(&t.s_ior);
    tab.extend_from_slice(&t.glass_e);
    tab.extend_from_slice(&t.glass_e_inv);
    tab.extend_from_slice(&t.glass_e_avg);
    tab.extend_from_slice(&t.glass_e_inv_avg);
    let sobol: Vec<u32> = SOBOL_BYTES.iter().flatten().flatten().copied().collect();
    let ftab = filter_table();
    // Coherent auxiliary guide samples, independent of pixel, frame and scene (same table as metal_pt.rs):
    // 34 float4 per sample, 2 camera + 32 path steps.
    let guide_random: Vec<[f32; 4]> = (0..32)
        .flat_map(|si| {
            let mut cam = crate::sampler::Sampler::new(0, 0, 0x41f236a9, si);
            let mut path = crate::sampler::Sampler::new(0, 0, 0x2dc842a9, si);
            std::iter::once(cam.next4())
                .chain(std::iter::once([cam.next1(), 0.0, 0.0, 0.0]))
                .chain((0..32).map(move |_| path.next4()))
        })
        .collect();
    // nvcc writes NUL-free PTX text; OptiX and the CUDA JIT want a terminating NUL in the string they parse.
    let mut pt = PTX_PT.to_vec();
    if !pt.is_empty() {
        pt.push(0);
    }
    let pk: Vec<Vec<u8>> = PTX_KERNELS
        .iter()
        .map(|p| {
            let mut v = p.to_vec();
            if !v.is_empty() {
                v.push(0);
            }
            v
        })
        .collect();
    let pk_ptr: Vec<*const c_char> = pk.iter().map(|v| v.as_ptr() as *const c_char).collect();
    let pk_len: Vec<usize> = pk.iter().map(|v| v.len().saturating_sub(1)).collect();
    let mut err = [0u8; 2048];
    let r = unsafe {
        sys::nbc_init(
            pt.as_ptr() as *const c_char,
            pt.len().saturating_sub(1),
            pk_ptr.as_ptr(),
            pk_len.as_ptr(),
            tab.as_ptr(),
            tab.len(),
            sobol.as_ptr(),
            sobol.len(),
            ftab.as_ptr(),
            ftab.len(),
            guide_random.as_ptr() as *const f32,
            guide_random.len() * 4,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if r != 0 {
        return Err(err_string(&err));
    }
    for (kind, ptx) in [(1u32, PTX_PT_G), (2, PTX_PT_MK)] {
        if !ptx.is_empty() {
            let mut v = ptx.to_vec();
            v.push(0);
            unsafe { sys::nbc_set_extra_ptx(kind, v.as_ptr() as *const c_char, v.len()) };
        }
    }
    let mut name = [0u8; 256];
    unsafe { sys::nbc_device_name(name.as_mut_ptr() as *mut c_char, name.len() as i32) };
    Ok(err_string(&name))
}

fn gpu() -> Result<&'static str, String> {
    static G: OnceLock<Result<String, String>> = OnceLock::new();
    G.get_or_init(init).as_deref().map_err(|e| e.clone())
}

/// Name of the NVIDIA GPU the path tracer would use, if any.
pub fn device_name() -> Option<String> {
    gpu().ok().map(|s| s.to_string())
}

/// The NVIDIA backend's state: GPU name, or why it is unavailable (no driver, built without the toolkit, ...).
pub(crate) fn status() -> Result<String, String> {
    gpu().map(str::to_string)
}

/// Whether the GPU OIDN (CUDA device) loaded.
pub(crate) fn oidn_cuda_ready() -> bool {
    oidn_ready()
}

/// Compile every kernel variant now (16 OptiX pipelines, 9 wavefront modules), so no later render waits for it;
/// the driver and OptiX keep the results in their disk caches. Returns the time spent in ms.
pub(crate) fn prewarm_all() -> Result<f64, String> {
    gpu()?;
    let t = std::time::Instant::now();
    for v in 0..16u32 {
        let mut err = [0u8; 1024];
        if unsafe { sys::nbc_prewarm(v, err.as_mut_ptr() as *mut c_char, err.len() as i32) } != 0 {
            return Err(err_string(&err));
        }
    }
    Ok(t.elapsed().as_secs_f64() * 1e3)
}

/// Whether the NVIDIA backend is usable (initialises CUDA + OptiX on first call).
pub(crate) fn available() -> bool {
    if neoblender_ir::envvar::var("DEVICE")
        .map(|v| v.eq_ignore_ascii_case("cpu"))
        .unwrap_or(false)
    {
        return false;
    }
    gpu().is_ok()
}

/// GPU denoiser for NVIDIA renders: the OptiX AOV denoiser (default), or `HB_DENOISER=oidn` for Intel OIDN on the
/// CUDA device (the network Cycles uses; needs OIDN 2.x with its CUDA module, e.g. Blender's copy: `HB_OIDN_LIB`,
/// else found next to `NEOBLENDER_BLENDER`). On the Pro 6000 bench scenes at 720p both take 1-2 ms and the OptiX one
/// is closer to NeoBlender's converged image at every sample count up to 128 (bench/nvidia_vs_cycles.py).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GpuDenoiser {
    Optix,
    Oidn,
}

impl GpuDenoiser {
    pub(crate) fn name(self) -> &'static str {
        match self {
            GpuDenoiser::Optix => "optix",
            GpuDenoiser::Oidn => "oidn-cuda",
        }
    }
}

fn oidn_candidates() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = neoblender_ir::envvar::var("OIDN_LIB") {
        v.push(std::path::PathBuf::from(p));
    }
    for var in ["NEOBLENDER_BLENDER", "HYPERBLEND_BLENDER"] {
        if let Some(b) = std::env::var_os(var) {
            let dir = std::path::Path::new(&b)
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_default();
            v.push(dir.join("lib/libOpenImageDenoise.so.2"));
            v.push(dir.join("blender.shared/OpenImageDenoise.dll"));
            v.push(dir.join("OpenImageDenoise.dll"));
        }
    }
    v
}

fn oidn_ready() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        if gpu().is_err() {
            return false;
        }
        let mut last = String::new();
        for p in oidn_candidates() {
            if !p.is_file() {
                continue;
            }
            let c = std::ffi::CString::new(p.to_string_lossy().as_bytes()).unwrap_or_default();
            let mut err = [0u8; 1024];
            let r = unsafe { sys::nbc_oidn_load(c.as_ptr(), err.as_mut_ptr() as *mut c_char, err.len() as i32) };
            if r == 0 {
                return true;
            }
            last = err_string(&err);
            // The shim loads OIDN once; a failure is final for this process.
            break;
        }
        if neoblender_ir::envvar::var_os("DEBUG").is_some() && !last.is_empty() {
            eprintln!("hb: OIDN on CUDA unavailable ({last}); using the OptiX denoiser");
        }
        false
    })
}

pub(crate) fn pick_denoiser() -> GpuDenoiser {
    match neoblender_ir::envvar::var("DENOISER")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "oidn" | "quality" | "oidn-cuda" if oidn_ready() => GpuDenoiser::Oidn,
        _ => GpuDenoiser::Optix,
    }
}

/// OIDN network for a sample count (same rule as `oidn.rs`): "fast" at preview budgets, "high" above 64 spp;
/// `HB_OIDN_QUALITY=fast|balanced|high` overrides.
fn oidn_quality(spp: u32) -> i32 {
    if neoblender_ir::envvar::var("DENOISER")
        .map(|d| d.eq_ignore_ascii_case("quality"))
        .unwrap_or(false)
    {
        return 6;
    }
    match neoblender_ir::envvar::var("OIDN_QUALITY")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "fast" => 4,
        "balanced" => 5,
        "high" => 6,
        _ => {
            if spp <= 64 {
                4
            } else {
                6
            }
        }
    }
}

/// Scene handle owned by the Rust side (destroyed on drop).
struct Scene {
    raw: *mut RawScene,
}
unsafe impl Send for Scene {}
impl Drop for Scene {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sys::nbc_scene_destroy(self.raw) };
        }
    }
}

/// Everything the kernels need besides the camera, packed once per scene.
struct Packed {
    tri_g: Vec<TriG>,
    tri_v: Vec<TriV>,
    mats: Vec<MatG>,
    objinv: Vec<[f32; 4]>,
    lights: Vec<LightG>,
    meshl: Vec<MeshL>,
    verts: [Vec<f32>; 2],
    prim_to_tri: Vec<u32>,
    /// Scene triangle -> (group, index within the group).
    tri_to_slot: Vec<(u8, u32)>,
    n_opaque: u32,
    n_transp: u32,
    tex: Option<TexPack>,
    thin: Vec<[f32; 4]>,
    contacts: ContactPack,
}

/// Round 13 contact table for the device (empty when no triangle is flagged), built by the shared contact_pair.rs
/// on the GPU triangle order: per triangle `flag << 30 | list` (nb_shared.h NB_NO_LIST = none), the partner lists and
/// their triangle ids.
#[derive(Default)]
struct ContactPack {
    tri: Vec<u32>,
    lists: Vec<ContactListG>,
    ids: Vec<u32>,
}

const NO_CONTACT_LIST: u32 = 0x3fff_ffff;

/// nb_shared.h NbContactList: partners `ids[first..first + count]` and their bounding box, grown by the largest
/// per-partner tolerance of the device partner_at (1e-4 of a partner's extent + 1e-6), so the box test is exact.
#[repr(C)]
#[derive(Clone, Copy)]
struct ContactListG {
    lo: [f32; 3],
    first: u32,
    hi: [f32; 3],
    count: u32,
}

/// Guide samples per pixel (PBR_PARITY round 14, pathtracer.rs cpu_ideal_guide): 8 with physical transmission and no
/// alpha transparency, else 2.
fn guide_samples(ctx: &Ctx) -> u32 {
    let has_transp = ctx
        .mats
        .iter()
        .any(|m| m.transparency > 0.0 || m.maps.as_ref().is_some_and(|mp| mp.has_alpha()));
    let has_transm = ctx.mats.iter().any(|m| m.m.transmission > 1e-5);
    if !has_transm || has_transp {
        2
    } else {
        8
    }
}

fn pack_contacts(ctx: &Ctx) -> ContactPack {
    if neoblender_ir::envvar::var("CONTACTS").is_ok_and(|v| v == "0") {
        return ContactPack::default();
    }
    // Same dielectric predicate as Ctx::contact_pairs (pathtracer.rs).
    let pairs = crate::contact_pair::build(&ctx.tris, |m| {
        let m = &ctx.mats[m as usize].m;
        m.transmission > 1e-5 && m.thickness != Some(0.)
    });
    if !pairs.flags.iter().any(|&f| f > 0.5) {
        return ContactPack::default();
    }
    let mut lists = Vec::new();
    let mut ids = Vec::new();
    let tri = pairs
        .flags
        .iter()
        .zip(&pairs.partners)
        .map(|(&f, p)| {
            let flag = (f.round().clamp(0.0, 2.0) as u32) << 30;
            if p.is_empty() {
                return flag | NO_CONTACT_LIST;
            }
            let (mut lo, mut hi, mut tol) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0f32);
            for &t in p {
                let v = tri_verts(&ctx.tris[t as usize]);
                let tlo: [f32; 3] = std::array::from_fn(|a| v[a].min(v[a + 3]).min(v[a + 6]));
                let thi: [f32; 3] = std::array::from_fn(|a| v[a].max(v[a + 3]).max(v[a + 6]));
                let ext = (0..3).map(|a| thi[a] - tlo[a]).fold(1e-6f32, f32::max);
                tol = tol.max(1e-4 * ext + 1e-6);
                lo = std::array::from_fn(|a| lo[a].min(tlo[a]));
                hi = std::array::from_fn(|a| hi[a].max(thi[a]));
            }
            // Twice the tolerance: margin for the rounding of the device's comparisons.
            lists.push(ContactListG {
                lo: lo.map(|x| x - 2.0 * tol),
                first: ids.len() as u32,
                hi: hi.map(|x| x + 2.0 * tol),
                count: p.len() as u32,
            });
            ids.extend_from_slice(p);
            flag | (lists.len() as u32 - 1)
        })
        .collect();
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        let n = |v: f32| pairs.flags.iter().filter(|&&f| (f - v).abs() < 0.5).count();
        eprintln!(
            "hb: cuda contacts: {} near, {} paired of {} triangles, {} partner links",
            n(1.0),
            n(2.0),
            pairs.flags.len(),
            ids.len()
        );
    }
    ContactPack { tri, lists, ids }
}

fn pack(ctx: &Ctx) -> Packed {
    let tris = &ctx.tris;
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
    let mut verts: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut tri_to_slot = Vec::with_capacity(tris.len());
    for (i, t) in tris.iter().enumerate() {
        let k = mat_transparent(&ctx.mats[t.mat_idx as usize]) as usize;
        tri_to_slot.push((k as u8, ids[k].len() as u32));
        verts[k].extend_from_slice(&tri_verts(t));
        ids[k].push(i as u32);
    }
    let prim_to_tri: Vec<u32> = ids[0].iter().chain(ids[1].iter()).copied().collect();
    Packed {
        tri_g: tris.iter().map(tri_g).collect(),
        tri_v: tris.iter().map(tri_v).collect(),
        mats,
        objinv,
        lights,
        meshl,
        n_opaque: ids[0].len() as u32,
        n_transp: ids[1].len() as u32,
        verts,
        prim_to_tri,
        tri_to_slot,
        tex: pack_textures(ctx),
        thin: pack_thin(ctx),
        contacts: pack_contacts(ctx),
    }
}

fn create_scene(ctx: &Ctx, pk: &Packed, allow_update: bool) -> Result<(Scene, f64), String> {
    let ls = &ctx.lights;
    let env = &ctx.env;
    let env_px: Vec<[f32; 4]> = env.pixels.iter().map(|p| v4(*p, 0.0)).collect();
    let desc = SceneDesc {
        tris: pk.tri_g.as_ptr(),
        triv: pk.tri_v.as_ptr(),
        n_tris: pk.tri_g.len() as u32,
        mats: pk.mats.as_ptr(),
        n_mats: pk.mats.len() as u32,
        objinv: pk.objinv.as_ptr() as *const f32,
        n_objinv_rows: pk.objinv.len() as u32,
        lights: pk.lights.as_ptr(),
        n_lights: pk.lights.len() as u32,
        sel_cdf: ls.sel_cdf.as_ptr(),
        n_sel_cdf: ls.sel_cdf.len() as u32,
        sel_pdf: ls.sel_pdf.as_ptr(),
        n_sel_pdf: ls.sel_pdf.len() as u32,
        meshl: pk.meshl.as_ptr(),
        n_meshl: pk.meshl.len() as u32,
        mesh_alias: ls.mesh_alias.as_ptr(),
        n_mesh_alias: ls.mesh_alias.len() as u32,
        tri_to_mesh: ls.tri_to_mesh.as_ptr(),
        n_tri_to_mesh: ls.tri_to_mesh.len() as u32,
        prim_to_tri: pk.prim_to_tri.as_ptr(),
        n_prim_to_tri: pk.prim_to_tri.len() as u32,
        verts: [pk.verts[0].as_ptr(), pk.verts[1].as_ptr()],
        n_group_tris: [pk.n_opaque, pk.n_transp],
        env_px: env_px.as_ptr() as *const f32,
        n_env_px: env_px.len() as u32,
        env_alias: env.alias.as_ptr(),
        n_env_alias: env.alias.len() as u32,
        allow_update: allow_update as u32,
        tex_px: pk.tex.as_ref().map_or(std::ptr::null(), |t| t.px.as_ptr()),
        n_tex_px: pk.tex.as_ref().map_or(0, |t| t.px.len() as u32),
        tex_desc: pk.tex.as_ref().map_or(std::ptr::null(), |t| t.desc.as_ptr()),
        n_tex_desc: pk.tex.as_ref().map_or(0, |t| t.desc.len() as u32),
        tex_mats: pk.tex.as_ref().map_or(std::ptr::null(), |t| t.mats.as_ptr()),
        n_tex_mats: pk.tex.as_ref().map_or(0, |t| t.mats.len() as u32),
        tex_uv: pk.tex.as_ref().map_or(std::ptr::null(), |t| t.uv.as_ptr()),
        n_tex_uv: pk.tex.as_ref().map_or(0, |t| t.uv.len() as u32),
        mat_thin: pk.thin.as_ptr() as *const f32,
        n_mat_thin: pk.thin.len() as u32,
        contact_tri: pk.contacts.tri.as_ptr(),
        n_contact_tri: pk.contacts.tri.len() as u32,
        contact_lists: pk.contacts.lists.as_ptr(),
        n_contact_lists: pk.contacts.lists.len() as u32,
        contact_idx: pk.contacts.ids.as_ptr(),
        n_contact_idx: pk.contacts.ids.len() as u32,
    };
    let mut err = [0u8; 2048];
    let mut build_ms = 0.0f64;
    let raw = unsafe { sys::nbc_scene_create(&desc, &mut build_ms, err.as_mut_ptr() as *mut c_char, err.len() as i32) };
    if raw.is_null() {
        return Err(err_string(&err));
    }
    Ok((Scene { raw }, build_ms))
}

struct CachedScene {
    key: u128,
    scene: Scene,
    has_transparent: bool,
    has_transmission: bool,
    needs_guides: bool,
    n_opaque: u32,
    tex_bg: u32,
}

fn base_params(
    ctx: &Ctx,
    cam: &Camera,
    w: u32,
    h: u32,
    seed: u32,
    n_lights: u32,
    n_mesh: u32,
    n_opaque: u32,
    has_transparent: bool,
) -> Params {
    let ls = &ctx.lights;
    let env = &ctx.env;
    Params {
        width: w,
        height: h,
        seed,
        max_bounce: ctx.max_bounce,
        n_lights,
        n_mesh,
        env_entry: ls.env_entry.map_or(-1, |e| e as i32),
        mesh_entry: ls.mesh_entry.map_or(-1, |e| e as i32),
        env_w: env.width as u32,
        env_h: env.height as u32,
        env_strength: env.strength,
        env_total: env.sampling_integral(),
        env_solid: env.device_kind(),
        n_sel: ls.sel_pdf.len() as u32,
        env_solid_color: v4(env.solid.unwrap_or([0.0; 3]), env.rotation_turns),
        eye: v4(cam.eye, 0.0),
        fwd: v4(cam.fwd, 0.0),
        right: v4(cam.right, 0.0),
        up: v4(cam.up, 0.0),
        half_w: cam.half_w,
        half_h: cam.half_h,
        aperture: cam.aperture,
        focus: cam.focus,
        pixel_spread: ctx.pixel_spread,
        fog_anisotropy: ctx.fog_anisotropy,
        has_transparent: has_transparent as u32,
        n_opaque,
        fog_color_density: v4(ctx.fog_color, ctx.fog_density),
        camera_bg: v4(
            ctx.camera_background.unwrap_or([0.0; 3]),
            ctx.camera_background.is_some() as u32 as f32,
        ),
        raster_lighting: v4(
            ctx.raster_ambient,
            ((ctx.raster_emission_visible as u32) | ((ctx.raster_direct_rough as u32) << 1)) as f32,
        ),
        fog: ctx
            .raster_fog
            .as_ref()
            .map_or([0.0; 4], |f| [f.near, f.far, f.density, 1.0]),
        fog_color: ctx.raster_fog.as_ref().map_or([0.0; 4], |f| v4(f.color, 0.0)),
        tex_bg: u32::MAX,
        env_irrad: ls.env_irrad,
        mesh_power: ls.mesh_power,
        mesh_sphere: v4(ls.mesh_center, ls.mesh_radius),
        light_mode: light_mode(),
        n_lightw: light_w(ctx).1,
        lightw: light_w(ctx).0,
        ..Default::default()
    }
}

fn to_rgb(v: Vec<f32>) -> Vec<[f32; 3]> {
    debug_assert!(v.len() % 3 == 0);
    let mut v = std::mem::ManuallyDrop::new(v);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    if cap % 3 == 0 {
        // Same allocation reinterpreted: [f32; 3] has the alignment of f32.
        unsafe { Vec::from_raw_parts(ptr as *mut [f32; 3], len / 3, cap / 3) }
    } else {
        let s = unsafe { std::slice::from_raw_parts(ptr, len) };
        let out = s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        unsafe { drop(Vec::from_raw_parts(ptr, len, cap)) };
        out
    }
}

fn run(scene: *mut RawScene, rd: &RenderDesc, out: &mut RenderOut) -> Result<(), String> {
    let mut err = [0u8; 2048];
    let r = unsafe { sys::nbc_render(scene, rd, out, err.as_mut_ptr() as *mut c_char, err.len() as i32) };
    if r != 0 {
        return Err(err_string(&err));
    }
    Ok(())
}

/// Render `spp` samples per pixel on the GPU. Returns per-pixel averages of radiance, denoiser albedo and
/// denoiser normal, laid out like the CPU path's buffers; with `denoise`, the OptiX denoiser runs right behind the
/// trace and only its output comes back.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    ctx: &Ctx,
    cam: &Camera,
    win: crate::pathtracer::Window,
    spp: u32,
    seed: u32,
    denoise: bool,
    display: Option<(crate::tonemap::ViewTransform, f32)>,
    adaptive: Option<crate::adaptive::Adaptive>,
) -> Result<GpuImage, String> {
    ctx.validate_cuda_visibility()?;
    if ctx.fog_box.is_some() || (ctx.volume_bounces > 0 && ctx.fog_density > 0.) {
        return Err("local volumes and volume bounces require CPU or Metal".into());
    }
    static CACHE: Mutex<Option<CachedScene>> = Mutex::new(None);
    // Buffers and launches cover the window (the whole frame unless a region is rendered); batch sizes follow
    // the whole frame so every pixel accumulates its samples in the same groups as in a full render.
    let (w, h) = (win.w, win.h);
    let windowed = win != crate::pathtracer::Window::full(win.film_w, win.film_h);
    if windowed && (win.film_w > 0xffff || win.film_h > 0xffff) {
        return Err("region renders on NVIDIA support frames up to 65535 pixels a side".into());
    }
    let dbg = neoblender_ir::envvar::var_os("DEBUG").is_some();
    let tp = std::time::Instant::now();
    gpu()?;
    if ctx.tris.is_empty() {
        return Err("empty scene".into());
    }
    if dbg {
        eprintln!("hb: cuda init     {:7.2} ms", tp.elapsed().as_secs_f64() * 1e3);
    }
    let tp = std::time::Instant::now();
    let ls = &ctx.lights;
    // Cheap key first (raw scene data), packing only on a miss.
    let objinv_flat: Vec<[f32; 4]> = ctx.obj_inv.iter().flat_map(|m| m.iter().copied()).collect();
    let mats: Vec<MatG> = ctx.mats.iter().map(mat_g).collect();
    let lights: Vec<LightG> = ls.analytic.iter().map(light_g).collect();
    let key = fnv1a_128(&[
        slice_bytes(&ctx.tris),
        slice_bytes(&mats),
        slice_bytes(&objinv_flat),
        slice_bytes(&lights),
        slice_bytes(&ls.sel_cdf),
        slice_bytes(&ls.sel_pdf),
        slice_bytes(&ls.mesh_alias),
        slice_bytes(&ls.tri_to_mesh),
        &env_key(&ctx.env),
        &maps_key(ctx),
        slice_bytes(&pack_thin(ctx)),
    ]);
    let mut guard = CACHE.lock().map_err(|_| "cuda scene cache lock")?;
    let hit = guard.as_ref().is_some_and(|c| c.key == key);
    if !hit {
        *guard = None;
        let pk = pack(ctx);
        let (scene, build_ms) = create_scene(ctx, &pk, false)?;
        if dbg {
            eprintln!("hb: cuda AS build {build_ms:7.2} ms ({} tris)", pk.tri_g.len());
        }
        *guard = Some(CachedScene {
            key,
            scene,
            has_transparent: pk.n_transp > 0,
            has_transmission: pk.mats.iter().any(|m| m.p1[2] > 1e-5),
            // Like Metal: no auxiliary ideal guides in textured scenes (the main path's texture AOVs are used).
            needs_guides: needs_ideal_guides(&pk.mats)
                && !ctx.mats.iter().any(|m| m.maps.is_some() || m.m.thickness.is_some())
                && ctx.camera_background_map.is_none()
                && ctx.raster_fog.is_none(),
            n_opaque: pk.n_opaque,
            tex_bg: pk.tex.as_ref().map_or(u32::MAX, |t| t.bg),
        });
    }
    let sc = guard.as_ref().unwrap();
    if dbg {
        eprintln!(
            "hb: cuda upload   {:7.2} ms (cache {})",
            tp.elapsed().as_secs_f64() * 1e3,
            if hit { "hit" } else { "miss" }
        );
    }

    let npx = (w as usize) * (h as usize);
    let has_volume = ctx.fog_density > 0.0 && ctx.fog_color.iter().any(|&v| v > 0.0);
    let mut p = base_params(
        ctx,
        cam,
        w,
        h,
        seed,
        lights.len() as u32,
        ls.mesh.len() as u32,
        sc.n_opaque,
        sc.has_transparent,
    );
    p.tex_bg = sc.tex_bg;
    if windowed {
        p.win_xy = win.x | (win.y << 16);
        p.film_wh = win.film_w | (win.film_h << 16);
    }
    // Adaptive sampling (crate::adaptive) runs in the wavefront's host loop; the per-pixel rule fields of the
    // packed params are not used by the CUDA kernels.
    p.adaptive_threshold = 0.0;
    p.adaptive_min_spp = spp;
    let batch = ((paths_per_launch() / win.film_npx().max(1)) as u32).clamp(1, spp);
    let dump = neoblender_ir::envvar::var_os("DUMP_AOV").is_some();
    let disp = if dump
        || neoblender_ir::envvar::var("GPU_DISPLAY")
            .map(|v| v == "0")
            .unwrap_or(false)
    {
        None
    } else {
        display.and_then(|(v, e)| gpu_display(v).map(|m| (m, e.exp2())))
    };
    let want_raw = (!denoise && disp.is_none()) || dump;
    let dn_kind = if denoise { pick_denoiser() } else { GpuDenoiser::Optix };
    let rd = RenderDesc {
        p,
        sample_start: 0,
        sample_count: spp,
        batch,
        total_spp: spp,
        fc_transparent: sc.has_transparent as u32,
        fc_volume: has_volume as u32,
        fc_transmission: sc.has_transmission as u32,
        guides: sc.needs_guides as u32,
        guide_spp: guide_samples(ctx),
        finalize: 1,
        denoiser: if !denoise {
            0
        } else if dn_kind == GpuDenoiser::Oidn {
            2
        } else {
            1
        },
        adaptive: adaptive.is_some() as u32,
        want_raw: want_raw as u32,
        want_depth: 0,
        oidn_quality: oidn_quality(spp),
        display: disp.map_or(0, |d| d.0),
        exposure_k: disp.map_or(1.0, |d| d.1),
        temporal: 0,
        tcam: [0.0; 14],
        adapt_threshold: adaptive.map_or(0.0, |a| a.threshold),
        adapt_first: adaptive.map_or(0, |a| a.first_check()),
        adapt_step: adaptive.map_or(0, |a| a.step),
        fc_ext: needs_ext(ctx) as u32,
    };
    let mut color = Vec::new();
    let mut albedo = Vec::new();
    let mut normal = Vec::new();
    let mut den = Vec::new();
    let mut out = RenderOut::default();
    if want_raw {
        color = vec![0.0f32; npx * 3];
        albedo = vec![0.0f32; npx * 3];
        normal = vec![0.0f32; npx * 3];
        out.color = color.as_mut_ptr();
        out.albedo = albedo.as_mut_ptr();
        out.normal = normal.as_mut_ptr();
    }
    if denoise && disp.is_none() {
        den = vec![0.0f32; npx * 3];
        out.denoised = den.as_mut_ptr();
    }
    let mut rgba = Vec::new();
    if disp.is_some() {
        rgba = vec![0u8; npx * 4];
        out.rgba = rgba.as_mut_ptr();
    }
    let tp = std::time::Instant::now();
    run(sc.scene.raw, &rd, &mut out)?;
    if dbg {
        eprintln!(
            "hb: cuda kernel   {:7.2} ms ({batch} spp per launch); guides {:.2} ms",
            out.trace_ms, out.guide_ms
        );
        if let Some(a) = adaptive {
            eprintln!(
                "hb: cuda adaptive threshold {:.3}, first check {} spp, {} checks, {:.1}% pixels active at the end, \
                 {:.1} spp on average",
                a.threshold,
                a.first_check(),
                out.adapt_checks,
                100.0 * out.adapt_active_end as f64 / npx.max(1) as f64,
                out.adapt_samples as f64 / npx.max(1) as f64
            );
        }
        if denoise {
            eprintln!("hb: {} denoise {:7.2} ms", dn_kind.name(), out.denoise_ms);
        }
        eprintln!(
            "hb: cuda render   {:7.2} ms wall (readback {:.2} ms)",
            tp.elapsed().as_secs_f64() * 1e3,
            out.readback_ms
        );
    }
    let denoised = (denoise && out.denoised_ok != 0 && disp.is_none()).then(|| to_rgb(den));
    let rgba = (out.rgba_ok != 0).then_some(rgba);
    Ok(GpuImage {
        color: to_rgb(color),
        albedo: to_rgb(albedo),
        normal: to_rgb(normal),
        denoise_ms: if denoise { out.denoise_ms } else { 0.0 },
        denoised,
        denoiser: dn_kind.name(),
        rgba,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Animation sessions
// ---------------------------------------------------------------------------------------------------------------

/// Output of a single incremental animation frame: either the final RGBA8 (temporal filter and AgX display transform
/// done on the GPU) or the HDR frame and its AOVs for the CPU post-process.
pub(crate) struct AnimFrameGpu {
    pub hdr_color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub depth: Vec<f32>,
    pub rgba: Option<Vec<u8>>,
}

#[derive(Clone, Debug, Default)]
pub struct GpuAnimProfile {
    pub build_gpu_ms: f64,
    pub refit_gpu_ms: f64,
    pub trace_gpu_ms: f64,
    pub denoise_gpu_ms: f64,
    pub readback_cpu_ms: f64,
    pub builds: usize,
    pub refits: usize,
}

/// Persistent animation session: uploads the scene and builds refittable acceleration structures once, then per
/// frame / motion-blur sub-step writes only the dirty triangle ranges and refits in place (full rebuild every 24
/// updates, like the Metal session, to keep traversal quality).
pub(crate) struct GpuAnimSession {
    scene: Scene,
    emitters: crate::pathtracer::AnimEmitters,
    /// Scene template for the per-frame launch parameters (camera comes per sub-step).
    lights_n: u32,
    mesh_n: u32,
    env_entry: i32,
    mesh_entry: i32,
    env_hdri: bool,
    env_w: u32,
    env_h: u32,
    env_strength: f32,
    env_total: f32,
    env_solid: u32,
    env_solid_color: [f32; 4],
    n_sel: u32,
    max_bounce: u32,
    fog_color: [f32; 3],
    fog_density: f32,
    fog_anisotropy: f32,
    tri_to_slot: Vec<(u8, u32)>,
    has_transparent: bool,
    has_transmission: bool,
    has_ideal_guide: bool,
    n_opaque: u32,
    /// Captured three.js scene features (extended kernels): camera background, source-light replay, depth fog,
    /// background image index.
    ext: bool,
    camera_bg: [f32; 4],
    raster_lighting: [f32; 4],
    fog: [f32; 4],
    fog_rgb: [f32; 4],
    tex_bg: u32,
    /// Position-aware light selection terms (round 14).
    env_irrad: f32,
    mesh_power: f32,
    mesh_sphere: [f32; 4],
    lightw: [LightW; MAX_LIGHTW],
    n_lightw: u32,
    guide_spp: u32,
    refit_count: u32,
    pending_rebuild: bool,
    pub(crate) profile: GpuAnimProfile,
}

impl GpuAnimSession {
    pub(crate) fn new(ctx: &Ctx) -> Result<Self, String> {
        ctx.validate_cuda_visibility()?;
        if ctx.fog_box.is_some() || (ctx.volume_bounces > 0 && ctx.fog_density > 0.) {
            return Err("local volumes and volume bounces require CPU or Metal".into());
        }
        gpu()?;
        if ctx.tris.is_empty() {
            return Err("empty scene".into());
        }
        let pk = pack(ctx);
        let (scene, build_ms) = create_scene(ctx, &pk, true)?;
        let ls = &ctx.lights;
        let env = &ctx.env;
        let textured = ctx.mats.iter().any(|m| m.maps.is_some() || m.m.thickness.is_some())
            || ctx.camera_background_map.is_some()
            || ctx.raster_fog.is_some();
        let cam0 = Camera {
            eye: [0.0; 3],
            fwd: [0.0; 3],
            right: [0.0; 3],
            up: [0.0; 3],
            half_w: 0.0,
            half_h: 0.0,
            aperture: 0.0,
            focus: 0.0,
        };
        let ext_p = base_params(ctx, &cam0, 1, 1, 0, 0, 0, 0, false);
        Ok(Self {
            scene,
            emitters: crate::pathtracer::AnimEmitters::new(&ctx.mats, ctx.raster_emission_visible),
            lights_n: pk.lights.len() as u32,
            mesh_n: pk.meshl.len() as u32,
            env_entry: ls.env_entry.map_or(-1, |e| e as i32),
            mesh_entry: ls.mesh_entry.map_or(-1, |e| e as i32),
            env_hdri: env.device_kind() == 2,
            env_w: env.width as u32,
            env_h: env.height as u32,
            env_strength: env.strength,
            env_total: env.sampling_integral(),
            env_solid: env.solid.is_some() as u32,
            env_solid_color: v4(env.solid.unwrap_or([0.0; 3]), env.rotation_turns),
            n_sel: ls.sel_pdf.len() as u32,
            max_bounce: ctx.max_bounce,
            fog_color: ctx.fog_color,
            fog_density: ctx.fog_density,
            fog_anisotropy: ctx.fog_anisotropy,
            has_transparent: pk.n_transp > 0,
            has_transmission: pk.mats.iter().any(|m| m.p1[2] > 1e-5),
            has_ideal_guide: needs_ideal_guides(&pk.mats) && !textured,
            n_opaque: pk.n_opaque,
            ext: needs_ext(ctx),
            camera_bg: ext_p.camera_bg,
            raster_lighting: ext_p.raster_lighting,
            fog: ext_p.fog,
            fog_rgb: ext_p.fog_color,
            tex_bg: pk.tex.as_ref().map_or(u32::MAX, |t| t.bg),
            env_irrad: ls.env_irrad,
            mesh_power: ls.mesh_power,
            mesh_sphere: v4(ls.mesh_center, ls.mesh_radius),
            lightw: light_w(ctx).0,
            n_lightw: light_w(ctx).1,
            guide_spp: guide_samples(ctx),
            tri_to_slot: pk.tri_to_slot,
            refit_count: 0,
            pending_rebuild: false,
            profile: GpuAnimProfile {
                build_gpu_ms: build_ms,
                builds: 1,
                ..Default::default()
            },
        })
    }

    /// Write only the dirty triangle ranges and refit the affected acceleration structures.
    pub(crate) fn update_dirty(
        &mut self,
        tris: &[crate::bvh::PackedTri],
        obj_inv: &[[[f32; 4]; 3]],
        dirty_ranges: &[std::ops::Range<usize>],
    ) -> Result<(), String> {
        if dirty_ranges.is_empty() {
            return Ok(());
        }
        // The update ABI only patches geometry. A moving emitter needs
        // a new selection table and reciprocal mesh-light probabilities.
        if self.emitters.moved(tris, dirty_ranges) {
            return Err("CUDA animation does not support moving mesh lights".into());
        }
        // Staging copies for this update (the shim copies them before returning).
        let mut tg: Vec<TriG> = Vec::new();
        let mut tv: Vec<TriV> = Vec::new();
        let mut vs: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        // (buffer, byte offset, staging start index, count)
        let mut spans: Vec<(u32, u64, usize, usize)> = Vec::new();
        let mut group_mask = 0u32;
        for r in dirty_ranges {
            if r.is_empty() {
                continue;
            }
            let s0 = tg.len();
            for t in &tris[r.clone()] {
                tg.push(tri_g(t));
                tv.push(tri_v(t));
            }
            spans.push((BUF_TRIS, (r.start * 48) as u64, s0, r.len()));
            spans.push((BUF_TRIV, (r.start * 48) as u64, s0, r.len()));
            // Vertex buffers: contiguous runs of local indices per group.
            let mut run: Option<(u8, u32, usize, usize)> = None; // (group, first local, staging start, count)
            for ti in r.clone() {
                let (grp, local) = self.tri_to_slot[ti];
                group_mask |= 1 << grp;
                let gi = grp as usize;
                match run {
                    Some((g, l0, st, n)) if g == grp && l0 + n as u32 == local => {
                        run = Some((g, l0, st, n + 1));
                    }
                    _ => {
                        if let Some((g, l0, st, n)) = run {
                            spans.push((BUF_VERTS0 + g as u32, l0 as u64 * 36, st, n));
                        }
                        run = Some((grp, local, vs[gi].len() / 9, 1));
                    }
                }
                vs[gi].extend_from_slice(&tri_verts(&tris[ti]));
            }
            if let Some((g, l0, st, n)) = run {
                spans.push((BUF_VERTS0 + g as u32, l0 as u64 * 36, st, n));
            }
        }
        let objinv: Vec<[f32; 4]> = obj_inv.iter().flat_map(|m| m.iter().copied()).collect();
        let mut writes: Vec<BufWrite> = spans
            .iter()
            .map(|&(buf, off, st, n)| {
                let (src, size): (*const u8, usize) = match buf {
                    BUF_TRIS => (tg[st..].as_ptr() as *const u8, n * 48),
                    BUF_TRIV => (tv[st..].as_ptr() as *const u8, n * 48),
                    _ => {
                        let gi = (buf - BUF_VERTS0) as usize;
                        (vs[gi][st * 9..].as_ptr() as *const u8, n * 36)
                    }
                };
                BufWrite {
                    buf,
                    pad: 0,
                    offset: off,
                    size: size as u64,
                    src,
                }
            })
            .collect();
        writes.push(BufWrite {
            buf: BUF_OBJINV,
            pad: 0,
            offset: 0,
            size: (objinv.len() * 16) as u64,
            src: objinv.as_ptr() as *const u8,
        });
        self.refit_count = self.refit_count.wrapping_add(1);
        let rebuild = self.refit_count % 24 == 0
            || neoblender_ir::envvar::var("CUDA_REBUILD")
                .map(|v| v == "1")
                .unwrap_or(false);
        let mut err = [0u8; 2048];
        let r = unsafe {
            sys::nbc_scene_update(
                self.scene.raw,
                writes.as_ptr(),
                writes.len() as u32,
                group_mask,
                rebuild as i32,
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            return Err(err_string(&err));
        }
        self.pending_rebuild = rebuild;
        Ok(())
    }

    /// Trace `[sample_start .. sample_start + sample_count)` samples (optionally with continuous camera shutter
    /// blur between `cam0` and `cam1`). With `finalize`, denoises and returns `(hdr, albedo, normal, depth)`.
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
        shutter_weight: f32,
        seed: u32,
        denoise: bool,
        finalize: bool,
        need_temporal_aovs: bool,
        default_display: bool,
        frame_cam: &crate::temporal::CameraFrame,
    ) -> Result<Option<AnimFrameGpu>, String> {
        let npx = (w as usize) * (h as usize);
        // Finish the frame on the GPU (temporal filter + AgX display transform) unless HB_GPU_DISPLAY=0 or the AgX
        // LUT is unavailable; then the HDR frame and AOVs go to the CPU post-process as before.
        let gpu_finish = default_display
            && finalize
            && !neoblender_ir::envvar::var("GPU_DISPLAY")
                .map(|v| v == "0")
                .unwrap_or(false)
            && gpu_display(crate::tonemap::ViewTransform::AgX).is_some();
        let has_volume = self.fog_density > 0.0 && self.fog_color.iter().any(|&v| v > 0.0);
        let p = Params {
            width: w,
            height: h,
            sample_start,
            sample_count,
            seed,
            max_bounce: self.max_bounce,
            n_lights: self.lights_n,
            n_mesh: self.mesh_n,
            env_entry: self.env_entry,
            mesh_entry: self.mesh_entry,
            env_w: self.env_w,
            env_h: self.env_h,
            env_strength: self.env_strength,
            env_total: self.env_total,
            env_solid: if self.env_hdri { 2 } else { self.env_solid },
            n_sel: self.n_sel,
            env_solid_color: self.env_solid_color,
            eye: v4(cam0.eye, 0.0),
            // Preserve the time interval's weight across split launches.
            fwd: v4(cam0.fwd, shutter_weight),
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
            adaptive_threshold: 0.0,
            adaptive_min_spp: total_spp,
            has_cam_motion: cam1.is_some() as u32,
            pad_a1: 0,
            // Pack the end-of-shutter optics in the unused w lanes (NbParams).
            eye1: cam1.map_or([0.0; 4], |c| v4(c.eye, c.aperture)),
            fwd1: cam1.map_or([0.0; 4], |c| v4(c.fwd, c.focus)),
            right1: cam1.map_or([0.0; 4], |c| v4(c.right, c.half_w)),
            up1: cam1.map_or([0.0; 4], |c| v4(c.up, c.half_h)),
            camera_bg: self.camera_bg,
            raster_lighting: self.raster_lighting,
            fog: self.fog,
            fog_color: self.fog_rgb,
            tex_bg: self.tex_bg,
            win_xy: 0,
            film_wh: 0,
            pad_t: 0,
            env_irrad: self.env_irrad,
            mesh_power: self.mesh_power,
            light_mode: light_mode(),
            n_lightw: self.n_lightw,
            mesh_sphere: self.mesh_sphere,
            lightw: self.lightw,
        };
        let max_b = ((paths_per_launch() / npx.max(1)) as u32).clamp(1, sample_count.max(1));
        let dn = finalize && denoise && w >= 4 && h >= 4;
        let dn_kind = if dn { pick_denoiser() } else { GpuDenoiser::Optix };
        let rd = RenderDesc {
            p,
            sample_start,
            sample_count,
            batch: max_b,
            total_spp,
            fc_transparent: self.has_transparent as u32,
            fc_volume: has_volume as u32,
            fc_transmission: self.has_transmission as u32,
            guides: (self.has_ideal_guide && sample_start == 0 && sample_count == total_spp && denoise) as u32,
            guide_spp: self.guide_spp,
            finalize: finalize as u32,
            denoiser: if !dn {
                0
            } else if dn_kind == GpuDenoiser::Oidn {
                2
            } else {
                1
            },
            adaptive: 0,
            want_raw: (finalize && !gpu_finish && (!dn || need_temporal_aovs)) as u32,
            want_depth: (finalize && !gpu_finish && need_temporal_aovs) as u32,
            oidn_quality: oidn_quality(total_spp),
            display: if gpu_finish { 2 } else { 0 },
            exposure_k: 1.0,
            temporal: (gpu_finish && need_temporal_aovs) as u32,
            tcam: {
                let c = frame_cam;
                [
                    c.eye[0], c.eye[1], c.eye[2], c.fwd[0], c.fwd[1], c.fwd[2], c.right[0], c.right[1], c.right[2],
                    c.up[0], c.up[1], c.up[2], c.half_w, c.half_h,
                ]
            },
            adapt_threshold: 0.0,
            adapt_first: 0,
            adapt_step: 0,
            fc_ext: self.ext as u32,
        };
        let mut out = RenderOut::default();
        let (mut color, mut albedo, mut normal, mut depth, mut den) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if rd.want_raw != 0 {
            color = vec![0.0f32; npx * 3];
            albedo = vec![0.0f32; npx * 3];
            normal = vec![0.0f32; npx * 3];
            out.color = color.as_mut_ptr();
            out.albedo = albedo.as_mut_ptr();
            out.normal = normal.as_mut_ptr();
        }
        if rd.want_depth != 0 {
            depth = vec![0.0f32; npx];
            out.depth = depth.as_mut_ptr();
        }
        if dn && !gpu_finish {
            den = vec![0.0f32; npx * 3];
            out.denoised = den.as_mut_ptr();
        }
        let mut rgba = Vec::new();
        if gpu_finish {
            rgba = vec![0u8; npx * 4];
            out.rgba = rgba.as_mut_ptr();
        }
        let t0 = std::time::Instant::now();
        run(self.scene.raw, &rd, &mut out)?;
        if out.refit_ms > 0.0 || self.pending_rebuild {
            if self.pending_rebuild {
                self.profile.build_gpu_ms += out.refit_ms;
                self.profile.builds += 1;
            } else {
                self.profile.refit_gpu_ms += out.refit_ms;
                self.profile.refits += 1;
            }
            self.pending_rebuild = false;
        }
        self.profile.trace_gpu_ms += out.trace_ms + out.guide_ms;
        self.profile.denoise_gpu_ms += out.denoise_ms;
        if !finalize {
            return Ok(None);
        }
        let rb = std::time::Instant::now();
        if gpu_finish && out.rgba_ok != 0 {
            self.profile.readback_cpu_ms += out.readback_ms;
            return Ok(Some(AnimFrameGpu {
                hdr_color: Vec::new(),
                albedo: Vec::new(),
                normal: Vec::new(),
                depth: Vec::new(),
                rgba: Some(rgba),
            }));
        }
        let hdr = if dn && out.denoised_ok != 0 {
            to_rgb(den)
        } else {
            to_rgb(color)
        };
        let (albedo, normal) = if need_temporal_aovs {
            let nrm: Vec<[f32; 3]> = to_rgb(normal)
                .into_iter()
                .map(|n| {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if l > 1e-6 {
                        [n[0] / l, n[1] / l, n[2] / l]
                    } else {
                        [0.0; 3]
                    }
                })
                .collect();
            (to_rgb(albedo), nrm)
        } else {
            (Vec::new(), Vec::new())
        };
        self.profile.readback_cpu_ms += out.readback_ms + rb.elapsed().as_secs_f64() * 1e3;
        let _ = t0;
        Ok(Some(AnimFrameGpu {
            hdr_color: hdr,
            albedo,
            normal,
            depth,
            rgba: None,
        }))
    }
}
