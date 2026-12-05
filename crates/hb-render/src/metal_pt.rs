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

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use hb_ir::ProceduralTex;

use crate::microfacet::tables;
use crate::pathtracer::{filter_table, Ctx, LightShape};
use crate::sampler::SOBOL_BYTES;

const SRC: &str = include_str!("metal_pt.metal");
/// Paths per command buffer: big enough that path regeneration keeps SIMD lanes busy, small enough that a
/// command buffer stays far below the GPU watchdog (~100 ms on the slowest showcase scene).
const PATHS_PER_DISPATCH: usize = 8_000_000;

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
    /// Per-pixel averages (empty when the Metal denoiser ran and the raw AOVs are not needed).
    pub color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// Output of the Metal UNet denoiser (`metal_nn`) when requested and successful.
    pub denoised: Option<Vec<[f32; 3]>>,
    /// Wall time from the end of the trace to the denoised image on the CPU (0 without the denoiser).
    pub denoise_ms: f64,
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
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TriG {
    n0: [f32; 4],
    n1: [f32; 4],
    n2: [f32; 4],
    gn: [f32; 4],
    mat: u32,
    obj: u32,
    _pad: [u32; 2],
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
    _pad: [u32; 2],
    le: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Params>() == 192);
const _: () = assert!(std::mem::size_of::<TriG>() == 80);
const _: () = assert!(std::mem::size_of::<MatG>() == 96);
const _: () = assert!(std::mem::size_of::<LightG>() == 96);
const _: () = assert!(std::mem::size_of::<MeshL>() == 32);

fn v4(a: [f32; 3], w: f32) -> [f32; 4] {
    [a[0], a[1], a[2], w]
}

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct Gpu {
    dev: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Static lookup tables (identical for every render).
    tab: Buffer,
    sobol: Buffer,
    ftab: Buffer,
    name: String,
}

// Metal devices, queues, pipeline states and buffers are thread-safe objects; buffers here are
// written once at creation and only read afterwards.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn buf_with<T: Copy>(dev: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Option<Buffer> {
    let len = std::mem::size_of_val(data);
    if len == 0 {
        // Metal rejects zero-length buffers; bind a small dummy that is never indexed.
        return dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared);
    }
    unsafe { dev.newBufferWithBytes_length_options(NonNull::new(data.as_ptr() as *mut c_void)?, len, MTLResourceOptions::StorageModeShared) }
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
        if dlopen(c"/System/Library/Frameworks/Foundation.framework/Foundation".as_ptr(), RTLD_NOW | RTLD_GLOBAL).is_null() {
            return None;
        }
        let metal = dlopen(c"/System/Library/Frameworks/Metal.framework/Metal".as_ptr(), RTLD_NOW | RTLD_GLOBAL);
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

fn init() -> Result<Gpu, String> {
    let dev = system_default_device().ok_or("no Metal device")?;
    if !dev.supportsRaytracing() {
        return Err(format!("{} has no ray-tracing support", dev.name()));
    }
    let opts = MTLCompileOptions::new();
    // Bit-faithful port of the CPU math: no fast-math reassociation / approximate transcendentals.
    opts.setMathMode(MTLMathMode::Safe);
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(SRC), Some(&opts))
        .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?;
    let func = lib.newFunctionWithName(&NSString::from_str("render")).ok_or("kernel `render` missing")?;
    let pso = dev
        .newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| format!("Metal pipeline failed: {}", e.localizedDescription()))?;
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
    let sobol: Vec<u32> = SOBOL_BYTES.iter().flatten().flatten().copied().collect();
    let tab = buf_with(&dev, &tab).ok_or("buffer")?;
    let sobol = buf_with(&dev, &sobol).ok_or("buffer")?;
    let ftab = buf_with(&dev, filter_table()).ok_or("buffer")?;
    let name = dev.name().to_string();
    Ok(Gpu { dev, queue, pso, tab, sobol, ftab, name })
}

fn gpu() -> Result<&'static Gpu, String> {
    static G: OnceLock<Result<Gpu, String>> = OnceLock::new();
    G.get_or_init(init).as_ref().map_err(|e| e.clone())
}

/// The tracer's device and command queue, shared with the Metal denoiser (`metal_nn`).
pub(crate) fn device_queue() -> Result<(&'static ProtocolObject<dyn MTLDevice>, &'static ProtocolObject<dyn MTLCommandQueue>), String> {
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
        ProceduralTex::WoodGrain { scale, ring_scale, color2 } => (3, scale, ring_scale, color2),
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
        flags: mi.bump.is_some() as u32,
    }
}

fn light_g(l: &crate::pathtracer::AnalyticLight) -> LightG {
    let mut g = LightG { le: v4(l.le, 0.0), ..Default::default() };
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

/// Render `spp` samples per pixel on the GPU. Returns per-pixel averages of radiance, denoiser albedo
/// and denoiser normal, laid out like the CPU path's buffers. With `nn`, the Metal UNet denoiser runs right
/// behind the trace on the same queue, straight from the accumulation buffers.
pub(crate) fn render(ctx: &Ctx, cam: &Camera, w: u32, h: u32, spp: u32, seed: u32, nn: bool) -> Result<GpuImage, String> {
    let dbg = std::env::var_os("HB_DEBUG").is_some();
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
    let tris = &ctx.bvh.tris;
    if tris.is_empty() {
        return Err("empty scene".into());
    }

    // --- scene buffers -------------------------------------------------------------------------
    let tri_g: Vec<TriG> = tris
        .iter()
        .map(|t| TriG { n0: v4(t.n0, 0.0), n1: v4(t.n1, 0.0), n2: v4(t.n2, 0.0), gn: v4(t.geo_n, 0.0), mat: t.mat_idx, obj: t.obj_idx, _pad: [0; 2] })
        .collect();
    let tri_v: Vec<TriV> = tris.iter().map(|t| TriV { v0: v4(t.v0, 0.0), e1: v4(t.e1, 0.0), e2: v4(t.e2, 0.0) }).collect();
    let mats: Vec<MatG> = ctx.mats.iter().map(mat_g).collect();
    let objinv: Vec<[f32; 4]> = ctx.obj_inv.iter().flat_map(|m| m.iter().copied()).collect();
    let ls = &ctx.lights;
    let lights: Vec<LightG> = ls.analytic.iter().map(light_g).collect();
    let meshl: Vec<MeshL> = ls.mesh.iter().map(|m| MeshL { tri: m.tri, area: m.area, _pad: [0; 2], le: v4(m.le, 0.0) }).collect();
    let env = &ctx.env;
    let env_px: Vec<[f32; 4]> = env.pixels.iter().map(|p| v4(*p, 0.0)).collect();

    // --- acceleration structure: opaque + alpha-transparent geometries -------------------------
    let mut verts: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for (i, t) in tris.iter().enumerate() {
        let k = (ctx.mats[t.mat_idx as usize].transparency > 0.0) as usize;
        let v1 = [t.v0[0] + t.e1[0], t.v0[1] + t.e1[1], t.v0[2] + t.e1[2]];
        let v2 = [t.v0[0] + t.e2[0], t.v0[1] + t.e2[1], t.v0[2] + t.e2[2]];
        verts[k].extend_from_slice(&t.v0);
        verts[k].extend_from_slice(&v1);
        verts[k].extend_from_slice(&v2);
        ids[k].push(i as u32);
    }
    let prim_to_tri: Vec<u32> = ids[0].iter().chain(ids[1].iter()).copied().collect();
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
            let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
            let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
            let accel = dev.newAccelerationStructureWithSize(sizes.accelerationStructureSize).ok_or("acceleration structure alloc")?;
            let scratch = dev
                .newBufferWithLength_options(sizes.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
                .ok_or("scratch alloc")?;
            ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &desc, &scratch, 0);
            scratch_bufs.push(scratch);
            accels.push(accel);
            vbufs.push(vb);
        }
        ae.endEncoding();
        cb.commit();
        // The render command buffers below are on the same queue, so they run after the build.
    }
    // Slot 0 = opaque, slot 19 = transparent; an absent one is bound to the other (flags keep it unused).
    let (as_opaque, as_transp) = match (ids[0].is_empty(), ids[1].is_empty()) {
        (false, false) => (&accels[0], &accels[1]),
        _ => (&accels[0], &accels[0]),
    };

    let b_tris = buf_with(dev, &tri_g).ok_or("buffer")?;
    let b_triv = buf_with(dev, &tri_v).ok_or("buffer")?;
    let b_mats = buf_with(dev, &mats).ok_or("buffer")?;
    let b_objinv = buf_with(dev, &objinv).ok_or("buffer")?;
    let b_lights = buf_with(dev, &lights).ok_or("buffer")?;
    let b_sel_cdf = buf_with(dev, &ls.sel_cdf).ok_or("buffer")?;
    let b_sel_pdf = buf_with(dev, &ls.sel_pdf).ok_or("buffer")?;
    let b_meshl = buf_with(dev, &meshl).ok_or("buffer")?;
    let b_mesh_cdf = buf_with(dev, &ls.mesh_cdf).ok_or("buffer")?;
    let b_t2m = buf_with(dev, &ls.tri_to_mesh).ok_or("buffer")?;
    let b_env = buf_with(dev, &env_px).ok_or("buffer")?;
    let b_marg = buf_with(dev, &env.marginal_cdf).ok_or("buffer")?;
    let b_cond = buf_with(dev, &env.conditional_cdf).ok_or("buffer")?;
    let b_p2t = buf_with(dev, &prim_to_tri).ok_or("buffer")?;

    let npx = (w as usize) * (h as usize);
    let zero = vec![[0.0f32; 4]; npx];
    let acc_c = buf_with(dev, &zero).ok_or("buffer")?;
    let acc_a = buf_with(dev, &zero).ok_or("buffer")?;
    let acc_n = buf_with(dev, &zero).ok_or("buffer")?;
    drop(zero);

    lap("upload", tp);
    let tp = std::time::Instant::now();
    let mut params = Params {
        width: w,
        height: h,
        seed,
        max_bounce: ctx.max_bounce,
        n_lights: lights.len() as u32,
        n_mesh: meshl.len() as u32,
        env_entry: ls.env_entry.map_or(-1, |e| e as i32),
        mesh_entry: ls.mesh_entry.map_or(-1, |e| e as i32),
        env_w: env.width as u32,
        env_h: env.height as u32,
        env_strength: env.strength,
        env_total: env.total,
        env_solid: env.solid.is_some() as u32,
        n_sel: ls.sel_pdf.len() as u32,
        env_solid_color: v4(env.solid.unwrap_or([0.0; 3]), 0.0),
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
        has_transparent: !ids[1].is_empty() as u32,
        n_opaque: ids[0].len() as u32,
        fog_color_density: v4(ctx.fog_color, ctx.fog_density),
        ..Default::default()
    };

    // --- dispatch: a few samples per command buffer keeps each one far below the GPU watchdog ----
    let batch = ((PATHS_PER_DISPATCH / npx.max(1)) as u32).clamp(1, spp);
    let tew = g.pso.threadExecutionWidth().max(1);
    if dbg {
        eprintln!("hb: metal pso   maxThreads/tg {} simd {} tris {} (transparent {})", g.pso.maxTotalThreadsPerThreadgroup(), tew, tris.len(), ids[1].len());
    }
    // 8x8 pixel tiles: each 32-wide SIMD group covers a compact 8x4 block, so camera rays and first hits
    // stay coherent (6% faster than 32x8 rows on the showcase scenes).
    let (tg_w, tg_h) = (8usize, 8usize);
    let mut cbs = Vec::new();
    let mut s0 = 0u32;
    while s0 < spp {
        params.sample_start = s0;
        params.sample_count = batch.min(spp - s0);
        s0 += params.sample_count;
        let cb = g.queue.commandBuffer().ok_or("command buffer")?;
        let enc = cb.computeCommandEncoder().ok_or("compute encoder")?;
        enc.setComputePipelineState(&g.pso);
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(as_opaque), 0);
            enc.setAccelerationStructure_atBufferIndex(Some(as_transp), 19);
            enc.setBytes_length_atIndex(NonNull::new(&params as *const Params as *mut c_void).unwrap(), std::mem::size_of::<Params>(), 1);
            let bufs: [(&Buffer, usize); 20] = [
                (&b_tris, 2), (&b_triv, 3), (&b_mats, 4), (&b_objinv, 5), (&b_lights, 6), (&b_sel_cdf, 7), (&b_sel_pdf, 8), (&b_meshl, 9),
                (&b_mesh_cdf, 10), (&b_t2m, 11), (&b_env, 12), (&b_marg, 13), (&b_cond, 14), (&g.tab, 15), (&g.sobol, 16), (&g.ftab, 17),
                (&b_p2t, 18), (&acc_c, 20), (&acc_a, 21), (&acc_n, 22),
            ];
            for (b, i) in bufs {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
        }
        for a in &accels {
            enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
        }
        for vb in &vbufs {
            enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: w as usize, height: h as usize, depth: 1 },
            MTLSize { width: tg_w, height: tg_h, depth: 1 },
        );
        enc.endEncoding();
        cb.commit();
        cbs.push(cb);
    }
    let inv = 1.0 / spp as f32;
    let pending = if nn {
        // Same scaling as the CPU readback below (`sum * (1 / spp)` in f32), applied on the GPU.
        let inputs = crate::metal_nn::Inputs { color: &acc_c, albedo: &acc_a, normal: &acc_n, stride: 4, inv };
        crate::metal_nn::submit(w as usize, h as usize, &inputs).map_err(|e| crate::metal_nn::warn_once(&e)).ok()
    } else {
        None
    };
    cbs.last().ok_or("no samples")?.waitUntilCompleted();
    for cb in &cbs {
        if cb.status() == MTLCommandBufferStatus::Error {
            let msg = cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            return Err(format!("Metal render failed: {msg}"));
        }
    }
    if dbg {
        let gpu_ms: f64 = cbs.iter().map(|cb| (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3).sum();
        eprintln!("hb: gpu kernel   {gpu_ms:7.2} ms ({} command buffers, {batch} spp each)", cbs.len());
    }

    lap("gpu render", tp);
    let tp = std::time::Instant::now();
    let trace_end = cbs.iter().map(|cb| cb.GPUEndTime()).fold(0.0, f64::max);
    let denoised = pending.and_then(|p| match p.wait(trace_end) {
        Ok((v, gpu_ms)) => {
            if dbg {
                eprintln!("hb: metal-nn gpu  {gpu_ms:7.2} ms");
            }
            Some(v)
        }
        Err(e) => {
            crate::metal_nn::warn_once(&e);
            None
        }
    });
    let denoise_ms = if denoised.is_some() { tp.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
    if denoised.is_some() {
        lap("metal-nn", tp);
    }
    let tp = std::time::Instant::now();
    let read = |b: &Buffer| -> Vec<[f32; 3]> {
        let s = unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const [f32; 4], npx) };
        s.iter().map(|p| [p[0] * inv, p[1] * inv, p[2] * inv]).collect()
    };
    // The raw AOVs are only needed without a denoised image (or to dump them).
    let need = denoised.is_none() || std::env::var_os("HB_DUMP_AOV").is_some();
    let out = if need {
        GpuImage { color: read(&acc_c), albedo: read(&acc_a), normal: read(&acc_n), denoised, denoise_ms }
    } else {
        GpuImage { color: Vec::new(), albedo: Vec::new(), normal: Vec::new(), denoised, denoise_ms }
    };
    if need {
        lap("readback", tp);
    }
    Ok(out)
}
