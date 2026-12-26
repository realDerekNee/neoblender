//! NeoBlender path tracer, written to converge to the same image Blender Cycles renders from the exported
//! `.blend` (same lights, same Principled BSDF layering, same world, same view transform).
//!
//! Features (mirroring Cycles 5.x defaults):
//! * Owen-scrambled Sobol sampling, Blackman-Harris 1.5 px pixel filter (importance sampled)
//! * Principled BSDF: coat -> emission -> metal (F82, multiscatter GGX) -> glass (sqrt(base) tint per
//!   refraction) -> dielectric specular (layer albedo) -> Lambert diffuse; alpha as transparent pass-through
//! * Next-event estimation with power-heuristic MIS: area lights (spherical-rectangle sampling, hittable by
//!   non-camera rays), point/spot/sun, emissive triangles, importance-sampled world map
//! * Product: per-scene Cycles transport. Physics reference retains the strict R6 integrator.
//! * Object-space procedural textures + bump identical to the node graphs the bridge writes
//! * Denoising with OIDN's RT network: as Metal compute kernels (`metal_nn`, default for GPU previews) or
//!   Intel OIDN itself (`oidn`), A-Trous fallback (`HB_DENOISER`); AgX Base display transform

use crate::bvh::{flatten_scene_tris, render_tris, resolve_camera, Bvh, PackedTri};
use crate::bvh4::Bvh4;
use crate::clock::Instant;
use crate::cycles_tex::{graph_from_fac, material_bump, noise_graph_fac, noise_graph_roughness};
use crate::denoiser::{denoise_atrous, DenoiseBuffers};
use crate::envmap::{build_alias_table, cached_env_map, AliasEntry, EnvMap};
use crate::image::ImageBuffer;
use crate::microfacet::{
    energy_multiplier, f0_from_ior, fresnel_dielectric, fresnel_dielectric_fss, ggx_alpha, ggx_d_aniso, ggx_d_at,
    ggx_lambda, ggx_lambda_aniso, glass_energy_multiplier, sample_vndf, sample_vndf_aniso, tables,
};
use crate::sampler::Sampler;
use crate::textures::{LoadedMaps, Surface, TextureLoader};
use crate::tonemap::{display_rgba8, ViewTransform};
use neoblender_ir::{EvaluatedFrame, LightKind, Material, ProceduralTex, Scene, Vec3};
use rayon::prelude::*;
use std::f32::consts::{FRAC_1_PI, PI, TAU};
use std::sync::{Arc, OnceLock};

mod guided_chroma;
mod nested_faces;
pub(crate) mod transport;
use transport::Transport;
pub(crate) mod coat;
pub(crate) mod conductor;
mod source_settings;
pub(crate) use source_settings::source;
mod cpu_emitters;
mod cpu_film;
mod cpu_lightmix;
pub use cpu_film::{ContactShadow, FilmBackground};
mod cpu_samples;
mod cpu_shutter;
pub use cpu_shutter::CameraSequence;
mod cpu_temporal;
pub(crate) mod defocus;
use cpu_samples::CpuSamples;
mod glass_flux;
mod layer_mean;
mod preview;
use cpu_lightmix::{Emitter, Record};
pub use preview::{CpuPreview, PreviewCamera, PreviewFilter};

// Read once per process, just like Metal pipeline specialization. Controls
// deliberately stay separate so a clamp ablation keeps identical filtering.
pub(crate) fn physics_reference() -> bool {
    static OPT: OnceLock<bool> = OnceLock::new();
    *OPT.get_or_init(|| neoblender_ir::envvar::var("PHYSICS_REFERENCE").as_deref() == Ok("1"))
}

// The audit mode has a reciprocal closure. A Cycles comparison sometimes
// needs its directional multiscatter and layer conventions at *the same*
// unclamped bounce limits. Keep this separate from the integrator switches.
pub(crate) fn cycles_bsdf() -> bool {
    static OPT: OnceLock<bool> = OnceLock::new();
    *OPT.get_or_init(|| physics_reference() && neoblender_ir::envvar::var("CYCLES_BSDF").as_deref() == Ok("1"))
}

// Transport choices are independent of the glossy bounce cap in product.
// Keep the old model available for frozen draws and for single-variable controls.
pub(crate) fn reciprocal_bsdf() -> bool {
    static OPT: OnceLock<bool> = OnceLock::new();
    *OPT.get_or_init(|| {
        (physics_reference() || neoblender_ir::envvar::var("LEGACY_TRANSPORT").as_deref() != Ok("1")) && !cycles_bsdf()
    })
}

// The R6 product preset shares the reciprocal closure. Allow its explicit
// still preset to reuse the physical layer integrals and the same optional
// glass reconstruction without changing its eight-event glossy limit.
fn use_shared_model(reference: bool, reciprocal: bool, preset: bool, unclamped: bool, blur: bool) -> bool {
    reciprocal && (reference || (preset && unclamped && !blur))
}

pub(crate) fn specialized_transport() -> bool {
    use_shared_model(
        physics_reference(),
        reciprocal_bsdf(),
        crate::renderer_core_enabled() && neoblender_ir::envvar::var("CORE_TRACE").as_deref() == Ok("1"),
        physics_unclamped(),
        filter_glossy(),
    )
}

#[test]
fn r6_product_specialization_needs_an_explicit_unclamped_reciprocal_preset() {
    assert!(use_shared_model(true, true, false, true, false));
    assert!(use_shared_model(false, true, true, true, false));
    assert!(!use_shared_model(false, true, false, true, false));
    assert!(!use_shared_model(false, true, true, false, false));
    assert!(!use_shared_model(false, true, true, true, true));
    for reference in [false, true] {
        assert!(!use_shared_model(reference, false, true, true, false));
    }
}

pub(crate) fn filter_glossy() -> bool {
    !physics_reference()
}

/// Compatibility entry point. Resolution now happens on each scene.
pub fn apply_render_settings(_scene: &Scene) {}

/// Indirect clamp value: the scene's (`apply_render_settings`) or the built-in 30.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn clamp_value() -> f32 {
    static OPT: OnceLock<f32> = OnceLock::new();
    *OPT.get_or_init(|| {
        neoblender_ir::envvar::var("CLAMP_VALUE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30.)
    })
}

/// Filter Glossy value: the scene's or the built-in 1.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn filter_value() -> f32 {
    static OPT: OnceLock<f32> = OnceLock::new();
    *OPT.get_or_init(|| {
        neoblender_ir::envvar::var("FILTER_VALUE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.)
    })
}

pub(crate) fn physics_unclamped() -> bool {
    physics_reference() || neoblender_ir::envvar::var("PHYSICS_UNCLAMPED").as_deref() == Ok("1")
}

#[derive(Debug, Clone)]
pub struct PathTraceOptions {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// Optional total sample count on directly visible transmissive surfaces.
    /// Values above `samples` select CPU tracing in auto mode and are
    /// rejected by GPU-only APIs. Zero uses the normal budget.
    pub glass_samples: u32,
    /// Total bounce limit (Cycles "Total", default 12).
    pub max_bounces: u32,
    pub denoise: bool,
    pub seed: u64,
    pub view: ViewTransform,
    pub exposure: f32,
    /// Where to trace: `Auto` uses the Metal GPU when available (override with `HB_DEVICE=cpu|gpu`).
    pub device: RenderDevice,
    /// Trace only this rectangle of the `width` x `height` frame: same camera, same per-pixel samples, and the
    /// image returned is the rectangle. `None` traces the whole frame. Region renders (`crate::region`) add a
    /// margin for the denoiser and pass the full frame's [`Self::denoise_scale`]; post effects that spread light
    /// over the frame (bloom) are not applied to a window.
    pub window: Option<PixelRect>,
    /// Denoiser input scale (the autoexposure of OIDN and of the Metal UNet) to use instead of measuring it on
    /// the traced pixels. A window must denoise with its full frame's value ([`PathTraceStats::denoise_scale`]).
    pub denoise_scale: Option<f32>,
}

/// A rectangle of the frame in pixels, origin at the top left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// The traced part of the frame: pixels `[x, x + w) x [y, y + h)` of a `film_w x film_h` frame. Camera rays and
/// per-pixel samplers use frame coordinates; buffers are `w x h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Window {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub film_w: u32,
    pub film_h: u32,
}

impl Window {
    pub(crate) fn full(w: u32, h: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            w,
            h,
            film_w: w,
            film_h: h,
        }
    }

    /// `rect` clamped to a `film_w x film_h` frame (at least one pixel).
    fn new(film_w: u32, film_h: u32, rect: Option<PixelRect>) -> Self {
        let Some(r) = rect else {
            return Self::full(film_w, film_h);
        };
        let x = r.x.min(film_w - 1);
        let y = r.y.min(film_h - 1);
        Self {
            x,
            y,
            w: r.w.clamp(1, film_w - x),
            h: r.h.clamp(1, film_h - y),
            film_w,
            film_h,
        }
    }

    pub(crate) fn film_npx(&self) -> usize {
        self.film_w as usize * self.film_h as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderDevice {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

impl RenderDevice {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "gpu" | "metal" | "cuda" | "optix" | "nvidia" => Some(Self::Gpu),
            _ => None,
        }
    }

    /// `Auto` resolved through `HB_DEVICE`; still `Auto` if unset.
    pub(crate) fn resolve(self) -> Self {
        if self != Self::Auto {
            return self;
        }
        neoblender_ir::envvar::var("DEVICE")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// Default samples per pixel for the built-in path tracer (agent previews; denoised). 12 spp keeps
/// persistent servers on the GPU denoiser (it is used up to 16 spp) and is within ~1 dB of 32 spp.
pub const PREVIEW_SPP: u32 = 12;
/// Default samples for Blender Cycles / EEVEE renders (final images).
pub const BLENDER_SPP: u32 = 32;

/// Samples per pixel of a named quality tier (`--quality`, MCP `quality`): `draft` for a look in a fraction of a
/// second, `preview` the default, `final` for delivery (adaptive sampling stops converged pixels early).
pub fn quality_samples(name: &str) -> Option<u32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "draft" | "fast" => Some(4),
        "preview" | "default" => Some(PREVIEW_SPP),
        "final" | "high" | "best" => Some(FINAL_SPP),
        _ => None,
    }
}
/// Samples of `--quality final`.
pub const FINAL_SPP: u32 = 128;

impl PathTraceOptions {
    pub(crate) fn trace_device(&self) -> Result<RenderDevice, String> {
        if self.glass_samples > self.samples.max(1) && self.device != RenderDevice::Gpu {
            Ok(RenderDevice::Cpu)
        } else {
            self.gpu_compatible_device()
        }
    }

    // Prepared stills and the strict tracing API must check Auto as well.
    fn gpu_compatible_device(&self) -> Result<RenderDevice, String> {
        if self.glass_samples > self.samples.max(1) {
            return Err("GPU tracing does not support extra glass samples. Use CPU or auto.".into());
        }
        Ok(self.device.resolve())
    }
}

#[test]
fn extra_glass_samples_require_cpu_before_any_gpu_work() {
    let mut opts = PathTraceOptions {
        samples: 4,
        glass_samples: 5,
        device: RenderDevice::Gpu,
        ..Default::default()
    };
    assert!(opts.trace_device().unwrap_err().contains("glass"));
    opts.device = RenderDevice::Auto;
    assert_eq!(opts.trace_device(), Ok(RenderDevice::Cpu));
    assert!(opts.gpu_compatible_device().unwrap_err().contains("glass"));
    opts.device = RenderDevice::Gpu;
    opts.glass_samples = 4;
    assert_eq!(opts.trace_device(), Ok(RenderDevice::Gpu));
}

impl Default for PathTraceOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            samples: PREVIEW_SPP,
            glass_samples: 0,
            max_bounces: 12,
            denoise: true,
            seed: 42,
            view: ViewTransform::AgX,
            exposure: 0.0,
            device: RenderDevice::Auto,
            window: None,
            denoise_scale: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PathTraceStats {
    pub trace_ms: f64,
    pub denoise_ms: f64,
    pub denoiser: &'static str,
    /// "metal", "optix" (NVIDIA, `--features cuda`) or "cpu"
    pub device: &'static str,
    /// Input scale the denoiser ran with (OIDN / Metal UNet autoexposure, or the one passed in
    /// [`PathTraceOptions::denoise_scale`]); `None` for A-Trous, OptiX or no denoiser.
    pub denoise_scale: Option<f32>,
}

// Cycles defaults (Blender 5.x)
#[cfg(test)]
const MAX_TRANSPARENT: u32 = 8;
const COAT_IOR: f32 = 1.5;
const WEIGHT_CUTOFF: f32 = 1e-5;
/// Above this sample count a GPU-traced frame keeps OIDN on the CPU even when its Metal device is ready.
const GPU_DENOISE_MAX_SPP: u32 = 16;
/// The Metal UNet runs OIDN's "fast" network, which `oidn::quality_for` uses up to this sample count; above
/// it the default stays OIDN's "high" network.
const NN_MAX_SPP: u32 = 64;
/// Largest image the Metal UNet takes in one pass (OIDN's default maximum tile, 2160 x 2160); larger ones
/// default to OIDN, which tiles them.
pub(crate) const NN_MAX_PIXELS: usize = 2160 * 2160;

/// Denoiser choice: `NB_DENOISER=metal-nn|oidn|atrous|guided`. Default: the Metal UNet for GPU renders at preview
/// sample counts (same network and output as OIDN "fast", ~3 ms instead of ~75 ms on the CPU), OIDN
/// otherwise and whenever OIDN-specific settings (`HB_OIDN_QUALITY`, `HB_OIDN_PREFILTER`) ask for more.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Denoiser {
    MetalNn,
    Oidn,
    OidnQuality,
    Atrous,
    Guided,
}

pub(crate) fn denoise_disabled_by_env() -> bool {
    matches!(
        neoblender_ir::envvar::var("DENOISER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "none" | "off" | "0"
    )
}

#[cfg(any(test, target_os = "macos"))]
pub(crate) fn explicit_video_filter(name: Option<&str>) -> bool {
    matches!(
        name.unwrap_or_default().to_ascii_lowercase().as_str(),
        "oidn" | "quality" | "atrous" | "a-trous" | "guided"
    )
}

fn pick_denoiser(gpu_trace: bool, spp: u32, pixels: usize, transmissive: bool) -> Denoiser {
    match neoblender_ir::envvar::var("DENOISER")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "metal-nn" | "metal_nn" | "metalnn" | "nn" | "metal" => Denoiser::MetalNn,
        "oidn" => Denoiser::Oidn,
        "quality" => Denoiser::OidnQuality,
        "atrous" | "a-trous" => Denoiser::Atrous,
        "guided" => Denoiser::Guided,
        _ => {
            let oidn_custom = neoblender_ir::envvar::var("OIDN_QUALITY")
                .map(|q| !q.eq_ignore_ascii_case("fast"))
                .unwrap_or(false)
                || neoblender_ir::envvar::var("OIDN_PREFILTER")
                    .map(|m| m.eq_ignore_ascii_case("accurate"))
                    .unwrap_or(false);
            if transmissive && spp >= 24 && !oidn_custom && crate::oidn::device_kind().is_some() {
                Denoiser::OidnQuality
            } else if cfg!(target_os = "macos")
                && gpu_trace
                && spp <= NN_MAX_SPP
                && pixels <= NN_MAX_PIXELS
                && !oidn_custom
            {
                Denoiser::MetalNn
            } else {
                Denoiser::Oidn
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// small vector helpers
// ---------------------------------------------------------------------------------------------

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn mul(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}
#[inline]
fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn neg(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}
#[inline]
fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = len(a);
    if l > 1e-20 {
        scale(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}
#[inline]
fn avg(a: [f32; 3]) -> f32 {
    (a[0] + a[1] + a[2]) * (1.0 / 3.0)
}
#[inline]
fn maxc(a: [f32; 3]) -> f32 {
    a[0].max(a[1]).max(a[2])
}
#[inline]
fn lum(a: [f32; 3]) -> f32 {
    0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]
}
#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline]
fn is_zero(a: [f32; 3]) -> bool {
    a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0
}

#[inline]
fn make_frame(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    // Duff et al. 2017 branchless ONB
    let s = 1.0f32.copysign(n[2]);
    let a = -1.0 / (s + n[2]);
    let b = n[0] * n[1] * a;
    (
        [1.0 + s * n[0] * n[0] * a, s * b, -s * n[0]],
        [b, s + n[1] * n[1] * a, -n[1]],
    )
}
/// Cycles `make_orthonormals_tangent`: Y = normalize(N x T), X = Y x N (T projected onto the
/// plane of N); falls back to an arbitrary frame for a degenerate tangent.
#[inline]
fn tangent_frame(n: [f32; 3], t: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let y = cross(n, t);
    let l = len(y);
    if l <= 1e-12 {
        return make_frame(n);
    }
    let y = scale(y, 1.0 / l);
    (cross(y, n), y)
}
#[inline]
fn to_local(v: [f32; 3], t: [f32; 3], b: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    [dot(v, t), dot(v, b), dot(v, n)]
}
#[inline]
fn to_world(v: [f32; 3], t: [f32; 3], b: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    [
        v[0] * t[0] + v[1] * b[0] + v[2] * n[0],
        v[0] * t[1] + v[1] * b[1] + v[2] * n[1],
        v[0] * t[2] + v[1] * b[2] + v[2] * n[2],
    ]
}

#[inline]
fn power_heuristic(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let b2 = b * b;
    if a2 + b2 <= 0.0 || !a2.is_finite() {
        return 1.0;
    }
    a2 / (a2 + b2)
}

#[inline]
fn sample_disk(u1: f32, u2: f32) -> (f32, f32) {
    // concentric mapping
    let a = 2.0 * u1 - 1.0;
    let b = 2.0 * u2 - 1.0;
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, phi) = if a * a > b * b {
        (a, (PI / 4.0) * (b / a))
    } else {
        (b, (PI / 2.0) - (PI / 4.0) * (a / b))
    };
    (r * phi.cos(), r * phi.sin())
}

#[inline]
fn sample_cos_hemisphere(u1: f32, u2: f32) -> [f32; 3] {
    let (x, y) = sample_disk(u1, u2);
    [x, y, (1.0 - x * x - y * y).max(0.0).sqrt()]
}

#[inline]
fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-6);
    (1.0 - g2) / (4.0 * PI * denom * denom.sqrt())
}

/// Cycles `ensure_valid_specular_reflection`: bend the shading normal so both `i` and the mirror
/// direction of `i` stay above the geometric surface (preventing black grazing silhouettes on curved meshes).
fn ensure_valid_specular_reflection(ng: [f32; 3], i: [f32; 3], mut n: [f32; 3]) -> [f32; 3] {
    let iz = dot(i, ng);
    if iz <= 0.0 {
        return ng;
    }
    let mut ndi = dot(n, i);
    if ndi <= 1e-4 {
        // Smooth normal leans away from viewer at a grazing silhouette: blend minimally toward `ng`.
        let t = ((1e-3 - ndi) / (iz - ndi).max(1e-6)).clamp(0.0, 1.0);
        n = normalize(add(scale(n, 1.0 - t), scale(ng, t)));
        ndi = dot(n, i);
    }
    let r = sub(scale(n, 2.0 * ndi), i);
    let threshold = (0.9 * iz).min(0.01);
    if dot(ng, r) >= threshold {
        return n;
    }
    let xv = sub(n, scale(ng, dot(n, ng)));
    if dot(xv, xv) < 1e-12 {
        return ng;
    }
    let x = normalize(xv);
    let ix = dot(i, x);
    let a = ix * ix + iz * iz;
    let b = 2.0 * (a + iz * threshold);
    let c = (threshold + iz) * (threshold + iz);
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    let nz2 = if ix < 0.0 {
        0.25 * (b + disc) / a
    } else {
        0.25 * (b - disc) / a
    };
    let nx = (1.0 - nz2).max(0.0).sqrt();
    let nz = nz2.max(0.0).sqrt();
    normalize(add(scale(x, nx), scale(ng, nz)))
}

// ---------------------------------------------------------------------------------------------
// Pixel filter (Blackman-Harris, Cycles filter_width = 1.5 radius => full support [-1.5, +1.5])
// ---------------------------------------------------------------------------------------------

const FILTER_WIDTH: f32 = 3.0;
const FILTER_TABLE: usize = 1024;

pub(crate) fn filter_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        let n = 4096usize;
        let half = 0.5 * FILTER_WIDTH;
        let f = |x: f32| {
            let v = TAU * (x / FILTER_WIDTH + 0.5);
            (0.35875 - 0.48829 * v.cos() + 0.14128 * (2.0 * v).cos() - 0.01168 * (3.0 * v).cos()).max(0.0)
        };
        let mut cdf = vec![0.0f32; n + 1];
        for i in 0..n {
            let x = -half + (i as f32 + 0.5) / n as f32 * FILTER_WIDTH;
            cdf[i + 1] = cdf[i] + f(x);
        }
        let total = cdf[n];
        let mut table = vec![0.0f32; FILTER_TABLE];
        let mut j = 0usize;
        for (k, t) in table.iter_mut().enumerate() {
            let u = (k as f32 + 0.5) / FILTER_TABLE as f32 * total;
            while j < n && cdf[j + 1] < u {
                j += 1;
            }
            let seg = (cdf[j + 1] - cdf[j]).max(1e-20);
            let frac = ((u - cdf[j]) / seg).clamp(0.0, 1.0);
            *t = -half + (j as f32 + frac) / n as f32 * FILTER_WIDTH;
        }
        table
    })
}

#[inline]
fn filter_offset(u: f32) -> f32 {
    let t = filter_table();
    let x = u * (FILTER_TABLE - 1) as f32;
    let i = (x as usize).min(FILTER_TABLE - 2);
    let f = x - i as f32;
    t[i] * (1.0 - f) + t[i + 1] * f
}

// ---------------------------------------------------------------------------------------------
// BVH queries with self-intersection skipping
// ---------------------------------------------------------------------------------------------

#[inline]
fn inv_dir(d: [f32; 3]) -> [f32; 3] {
    crate::bvh::ray_inverse(d)
}

struct Hit {
    t: f32,
    u: f32,
    v: f32,
    tri: u32,
}

#[inline]
fn intersect(bvh: &Bvh4, o: [f32; 3], d: [f32; 3], t_max: f32, skip: u32) -> Option<Hit> {
    bvh.intersect(o, d, inv_dir(d), t_max, skip)
        .map(|(t, u, v, tri)| Hit { t, u, v, tri })
}

/// Shadow-ray transmittance: only the alpha-transparent part of surfaces lets light through
/// (Cycles: glass/transmission blocks shadow rays). Returns 0 on any fully opaque hit.
fn shadow(
    bvh: &Bvh4,
    materials: Option<(&[PackedTri], &[MatInfo])>,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
    skip: u32,
    skip2: u32,
    transparent_bounces: u32,
    max_transparent: u32,
) -> f32 {
    let Some((tris, mats)) = materials else {
        return bvh.transmittance(o, d, inv_dir(d), t_max, skip, skip2, 0, |_, _| Some(0.));
    };
    bvh.transmittance(
        o,
        d,
        inv_dir(d),
        t_max,
        skip,
        skip2,
        max_transparent.saturating_sub(transparent_bounces),
        |i, uv| {
            let t = &tris[i as usize];
            let m = &mats[t.mat_idx as usize];
            if m.m.ray_hidden & neoblender_ir::RayVisibility::SHADOW != 0 {
                return None;
            }
            Some(m.alpha_pass(t, uv))
        },
    )
}

#[inline]
fn offset_origin(p: [f32; 3], ng: [f32; 3], toward: [f32; 3]) -> [f32; 3] {
    // Tiny scale-aware push along the geometric normal on the side of the new ray; the hit triangle is
    // additionally skipped, so this only guards against neighbouring triangles.
    let s = 1e-5 * (1.0 + p[0].abs().max(p[1].abs()).max(p[2].abs()));
    let side = if dot(ng, toward) >= 0.0 { s } else { -s };
    add(p, scale(ng, side))
}

// ---------------------------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------------------------

pub(crate) enum LightShape {
    /// Rectangle: centre, unit axes, sizes, emitting normal (towards target).
    Rect {
        c: [f32; 3],
        u: [f32; 3],
        v: [f32; 3],
        lu: f32,
        lv: f32,
        n: [f32; 3],
    },
    /// Point / spot: position, radius, optional spot (axis, cos_half, smooth).
    Point {
        p: [f32; 3],
        r: f32,
        spot: Option<([f32; 3], f32, f32)>,
    },
    /// Distant light: direction towards the sun, cos of the half angle.
    Sun {
        d: [f32; 3],
        cos_half: f32,
        frame: ([f32; 3], [f32; 3]),
    },
}

pub(crate) struct AnalyticLight {
    pub(crate) shape: LightShape,
    /// Radiance (rect / sphere) or the ratio of radiance to cone PDF (sun).
    pub(crate) le: [f32; 3],
    /// Seen by glossy lobes (Blender ray visibility `visible_glossy`). Off: the light reaches only diffuse
    /// lobes, through next-event estimation, and neither shows up in mirrors nor leaves highlights.
    pub(crate) glossy: bool,
    /// Ray types that do not see the light (RayVisibility bits, from `Scene::ray_visibility`): its direct light
    /// skips lobes of those kinds and rays of those kinds pass through it. `glossy` is false iff GLOSSY is set.
    pub(crate) hidden: u32,
    // Factor independent of the current shading position for local selection.
    selection_scale: f32,
}

impl AnalyticLight {
    fn new(shape: LightShape, le: [f32; 3], hidden: u32) -> Self {
        let y = lum(le);
        let selection_scale = match shape {
            LightShape::Rect { lu, lv, .. } => y.max(1e-8) * (lu * lv),
            LightShape::Point { r, .. } if r > 0. => y.max(1e-8) * PI * r * r,
            LightShape::Point { .. } => y.max(1e-8),
            LightShape::Sun { cos_half, .. } => (y * (0.5 * (1. + cos_half))).max(1e-8),
        };
        let glossy = hidden & neoblender_ir::RayVisibility::GLOSSY == 0;
        Self {
            shape,
            le,
            glossy,
            hidden,
            selection_scale,
        }
    }
}

pub(crate) struct MeshLight {
    pub(crate) tri: u32,
    pub(crate) area: f32,
    pub(crate) pm: f32,
    pub(crate) le: [f32; 3],
    /// Ray types that do not see the emitter (its material's `ray_hidden`).
    pub(crate) hidden: u32,
}

pub(crate) struct LightSet {
    flat_lights: bool,
    opaque_shadows: bool,
    cpu_emitters: cpu_emitters::Index,
    // Normal and plane distance of one mirror, a proposal only. Visibility,
    // actual materials, finite extent and multiple hits stay in the tracer.
    pub(crate) mirror_plane: [f32; 4],
    pub(crate) analytic: Vec<AnalyticLight>,
    pub(crate) mesh: Vec<MeshLight>,
    pub(crate) mesh_alias: Vec<AliasEntry>,
    /// tri index -> mesh light index
    pub(crate) tri_to_mesh: Vec<u32>,
    /// fallback selection CDF over [analytic..., env, mesh-group] when n > MAX_LOCAL_LIGHTS
    pub(crate) sel_cdf: Vec<f32>,
    pub(crate) sel_pdf: Vec<f32>,
    pub(crate) env_entry: Option<usize>,
    pub(crate) mesh_entry: Option<usize>,
    /// Local light-selection weight of the environment: `ENV_LOCAL_WEIGHT_SCALE` (2) times its
    /// hemisphere-averaged irradiance [W/m^2] (`0.25 * env.power()`). The global fallback CDF keeps the
    /// unscaled irradiance.
    pub(crate) env_irrad: f32,
    /// Total radiant flux [W] of emissive mesh triangles (`sum(area * lum(le)) * 2 * PI`).
    pub(crate) mesh_power: f32,
    /// Bounding sphere of emissive mesh triangles for local irradiance importance sampling.
    pub(crate) mesh_center: [f32; 3],
    pub(crate) mesh_radius: f32,
}

enum RectQuery {
    Draw(f32, f32),
    Hit([f32; 3]),
}

/// Ureña et al. (2013) spherical rectangle, with uniform area sampling when
/// the solid angle is too small to evaluate stably. Both return a density
/// w.r.t. solid angle at the actual point sampled or intersected.
fn rect_sample(
    p: [f32; 3],
    c: [f32; 3],
    axu: [f32; 3],
    lu: f32,
    axv: [f32; 3],
    lv: f32,
    query: RectQuery,
) -> ([f32; 3], f32) {
    let corner = sub(sub(c, scale(axu, lu * 0.5)), scale(axv, lv * 0.5));
    let x = axu;
    let y = axv;
    let mut z = cross(x, y);
    let dir = sub(corner, p);
    let mut z0 = dot(dir, z);
    if z0 > 0.0 {
        z = neg(z);
        z0 = -z0;
    }
    let x0 = dot(dir, x);
    let y0 = dot(dir, y);
    let x1 = x0 + lu;
    let y1 = y0 + lv;
    let diff = [x0 - x1, y1 - y0, x1 - x0, y0 - y1];
    let base = [y0, x1, y1, x0];
    let mut nz = [0.0f32; 4];
    for k in 0..4 {
        let v = base[k] * diff[k];
        nz[k] = v / (z0 * z0 * diff[k] * diff[k] + v * v).sqrt().max(1e-30);
    }
    let sacos = |v: f32| v.clamp(-1.0, 1.0).acos();
    let g0 = sacos(-nz[0] * nz[1]);
    let g1 = sacos(-nz[1] * nz[2]);
    let g2 = sacos(-nz[2] * nz[3]);
    let g3 = sacos(-nz[3] * nz[0]);
    let b0 = nz[0];
    let b1 = nz[2];
    let b0sq = b0 * b0;
    let k = TAU - g2 - g3;
    let s = g0 + g1 - k;
    // The difference of order-π angles can round to zero for distant
    // emitters. Use the same fallback in both directions of MIS. The
    // Jacobian is |q-p|³ / (area * distance_to_plane), not a constant.
    if !(s > 1e-3) {
        let q = match query {
            RectQuery::Draw(a, b) => add(c, add(scale(x, lu * (a - 0.5)), scale(y, lv * (b - 0.5)))),
            RectQuery::Hit(q) => q,
        };
        let d2 = dot(sub(q, p), sub(q, p));
        let denom = lu * lv * dot(sub(c, p), z).abs();
        return (q, if denom > 0.0 { d2 * d2.sqrt() / denom } else { 0.0 });
    }
    let mut out = c;
    if let RectQuery::Draw(r1, r2) = query {
        let au = r1 * s + k;
        let fu = (au.cos() * b0 - b1) / au.sin();
        let mut cu = 1.0 / (fu * fu + b0sq).sqrt() * if fu > 0.0 { 1.0 } else { -1.0 };
        cu = cu.clamp(-1.0, 1.0);
        let mut xu = -(cu * z0) / (1.0 - cu * cu).sqrt().max(1e-7);
        xu = xu.clamp(x0, x1);
        let z0sq = z0 * z0;
        let dd = (xu * xu + z0sq).sqrt();
        let h0 = y0 / (dd * dd + y0 * y0).sqrt();
        let h1 = y1 / (dd * dd + y1 * y1).sqrt();
        let hv = h0 + r2 * (h1 - h0);
        let hv2 = hv * hv;
        let yv = if hv2 < 1.0 - 1e-6 {
            (hv * dd) / (1.0 - hv2).sqrt()
        } else {
            y1
        };
        out = add(add(add(p, scale(x, xu)), scale(y, yv)), scale(z, z0));
    }
    (out, 1.0 / s)
}

#[test]
fn physics_rect_tiny_emitter_area_pdf() {
    // Even on axis the spherical excess can be below a float ulp.
    // Also exercise an oblique strip where the area Jacobian varies.
    for (size, origin) in [([0.001, 0.001], [0., 0., 0.]), ([1.2, 0.001], [1., 0.5, 0.])] {
        let mut scene = Scene::new();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        scene.lights.push(neoblender_ir::Light {
            id: "source".into(),
            energy: 10.,
            color: [1.; 3],
            kind: LightKind::Area {
                position: [0., 0., 4.],
                target: [0.; 3],
                size,
            },
        });
        let env = cached_env_map(&scene.environment);
        let ls = build_lights(&scene, &[], 2., &[], &env);
        let LightShape::Rect { c, u, v, lu, lv, n } = ls.analytic[0].shape else {
            unreachable!()
        };
        for (a, b) in [(0.05, 0.25), (0.5, 0.5), (0.95, 0.75)] {
            let s = sample_light(&ls, &env, &[], &[], origin, [0.5, a, b, 0.]).unwrap();
            let hit_pdf = |o| {
                let t = rect_intersect(o, s.dir, c, u, v, lu, lv, n).unwrap();
                let q = RectQuery::Hit(add(o, scale(s.dir, t)));
                rect_sample(origin, c, u, lu, v, lv, q).1
            };
            assert!(s.mis && s.pdf.is_finite() && s.pdf > 0.);
            let area = (size[0] * size[1]) as f32;
            let expected = s.dist * s.dist / (area * s.dir[2]);
            assert!((s.pdf / expected - 1.).abs() < 1e-5);
            assert!((hit_pdf(origin) / s.pdf - 1.).abs() < 1e-5);
            let through = add(origin, scale(s.dir, 1.));
            assert!((hit_pdf(through) / s.pdf - 1.).abs() < 1e-5);
        }
    }
}

/// Ray / rectangle light intersection (front face only). Returns t.
fn rect_intersect(
    o: [f32; 3],
    d: [f32; 3],
    c: [f32; 3],
    u: [f32; 3],
    v: [f32; 3],
    lu: f32,
    lv: f32,
    n: [f32; 3],
) -> Option<f32> {
    let dn = dot(d, n);
    if dn >= 0.0 {
        return None; // light emits along n; must be hit against it
    }
    let t = dot(sub(c, o), n) / dn;
    if !(t > 0.0) {
        return None;
    }
    let q = sub(add(o, scale(d, t)), c);
    if dot(q, u).abs() <= lu * 0.5 && dot(q, v).abs() <= lv * 0.5 {
        Some(t)
    } else {
        None
    }
}

/// Blender `_look_at_euler` axes: x = fwd x up, y = z x x, z = -fwd.
fn look_at_axes(pos: [f32; 3], target: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let mut fwd = sub(target, pos);
    if len(fwd) < 1e-8 {
        fwd = [0.0, 1.0, 0.0];
    }
    let fwd = normalize(fwd);
    let mut up = [0.0f32, 0.0, 1.0];
    if dot(fwd, up).abs() > 0.999 {
        up = if fwd[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
    }
    let z = neg(fwd);
    let x = normalize(cross(fwd, up));
    let y = normalize(cross(z, x));
    (x, y, fwd)
}

fn scene_radius_from_tris(tris: &[PackedTri]) -> f32 {
    if tris.is_empty() {
        return 5.0;
    }
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for t in tris {
        let (mn, mx) = t.aabb();
        for k in 0..3 {
            if mn[k] < bmin[k] {
                bmin[k] = mn[k];
            }
            if mx[k] > bmax[k] {
                bmax[k] = mx[k];
            }
        }
    }
    0.5 * len(sub(bmax, bmin)).max(1.0)
}

fn build_lights(scene: &Scene, tris: &[PackedTri], radius: f32, mats: &[MatInfo], env: &EnvMap) -> LightSet {
    build_light_table(scene, tris, radius, mats, env, false)
}

// Index the materials, not the first frame's mesh table. A zero-area
// emitter can enter the distribution when its object scales up.
#[cfg(any(test, target_os = "macos", feature = "cuda"))]
pub(crate) struct AnimEmitters(Vec<bool>);

#[cfg(any(test, target_os = "macos", feature = "cuda"))]
impl AnimEmitters {
    pub(crate) fn new(mats: &[MatInfo], visible_only: bool) -> Self {
        if visible_only || mats.iter().all(|m| is_zero(m.emission)) {
            return Self(Vec::new());
        }
        // Same eligibility as build_lights without emission-map sampling.
        let mask: Vec<_> = mats
            .iter()
            .map(|m| {
                !is_zero(m.emission)
                    && !m.maps.as_ref().is_some_and(LoadedMaps::spatial_emission)
                    && (m.transparency < 1. || m.maps.as_ref().is_some_and(LoadedMaps::has_alpha))
            })
            .collect();
        Self(if mask.contains(&true) { mask } else { Vec::new() })
    }

    pub(crate) fn moved(&self, tris: &[PackedTri], dirty: &[std::ops::Range<usize>]) -> bool {
        !self.0.is_empty()
            && dirty
                .iter()
                .any(|range| tris[range.clone()].iter().any(|tri| self.0[tri.mat_idx as usize]))
    }
}

// Keep the same material and environment snapshot as the resident GPU.
// Texture pixels and the environment are reference counted.
#[cfg(any(test, target_os = "macos"))]
pub(crate) struct AnimLightInputs {
    emitters: AnimEmitters,
    mats: Vec<MatInfo>,
    env: Arc<EnvMap>,
}

#[cfg(any(test, target_os = "macos"))]
impl AnimLightInputs {
    pub(crate) fn new(mats: &[MatInfo], env: &Arc<EnvMap>, visible_only: bool) -> Option<Self> {
        let emitters = AnimEmitters::new(mats, visible_only);
        (!emitters.0.is_empty()).then(|| Self {
            emitters,
            mats: mats.to_vec(),
            env: Arc::clone(env),
        })
    }

    pub(crate) fn refresh(
        &self,
        scene: &Scene,
        tris: &[PackedTri],
        dirty: &[std::ops::Range<usize>],
    ) -> Option<LightSet> {
        self.emitters
            .moved(tris, dirty)
            .then(|| build_lights(scene, tris, scene_radius_from_tris(tris), &self.mats, &self.env))
    }
}

#[test]
fn animated_emitter_refresh_matches_a_fresh_pose_including_zero_area() {
    let mut scene = Scene::new();
    scene.environment.preset = neoblender_ir::EnvPreset::Solid;
    scene.lights.push(neoblender_ir::Light {
        id: "sun".into(),
        energy: 1.,
        color: [1.; 3],
        kind: LightKind::Sun {
            direction: [0., 0., -1.],
            angle_deg: 0.,
        },
    });
    let env = cached_env_map(&scene.environment);
    let lamp = Material {
        emission: [1.; 3],
        emission_strength: 1.,
        ..Default::default()
    };
    let mut textures = TextureLoader::default();
    let mats = [
        MatInfo::load(Material::default(), &mut textures),
        MatInfo::load(lamp, &mut textures),
    ];
    assert!(AnimLightInputs::new(&mats[..1], &env, false).is_none());
    assert!(AnimLightInputs::new(&mats, &env, true).is_none());
    let inputs = AnimLightInputs::new(&mats, &env, false).unwrap();
    let lamp = PackedTri {
        mat_idx: 1,
        e1: [1., 0., 0.],
        e2: [0., 1., 0.],
        ..Default::default()
    };
    let mut tris = [PackedTri::default(), lamp, lamp];
    let dirty = [0..1, 2..3];
    assert!(inputs.refresh(&scene, &tris, &[]).is_none());
    assert!(inputs.refresh(&scene, &tris, std::slice::from_ref(&(0..1))).is_none());
    let original = inputs.refresh(&scene, &tris, &dirty).unwrap();
    assert_eq!(original.mesh[1].pm, 0.5);
    // Scale the second lamp 4x along both tangents and move it.
    tris[2].v0 = [2., 0., 0.];
    tris[2].e1[0] = 4.;
    tris[2].e2[1] = 4.;
    let scaled = inputs.refresh(&scene, &tris, &dirty).unwrap();
    let fresh = build_lights(&scene, &tris, scene_radius_from_tris(&tris), &mats, &env);
    assert_eq!(scaled.sel_cdf, fresh.sel_cdf);
    assert_eq!(scaled.sel_pdf, fresh.sel_pdf);
    assert_eq!(scaled.tri_to_mesh, [u32::MAX, 0, 1]);
    assert_eq!(scaled.mesh[1].area, 8.);
    assert!((scaled.mesh[1].pm - 16. / 17.).abs() < 1e-6);
    assert_eq!(scaled.mesh_alias[0].alias, 1);
    assert!((scaled.mesh_alias[0].prob - 2. / 17.).abs() < 1e-6);
    assert!((scaled.mesh_power / original.mesh_power - 8.5).abs() < 1e-5);
    assert_eq!(scaled.mesh_center, [3., 2., 0.]);
    assert!((scaled.mesh_radius - 13f32.sqrt()).abs() < 1e-6);
    // Losing and regaining all mesh emitters changes the selection count.
    tris[1].e1 = [0.; 3];
    tris[2].e1 = [0.; 3];
    let empty = inputs.refresh(&scene, &tris, &dirty).unwrap();
    assert!(empty.mesh_entry.is_none() && empty.mesh_alias.is_empty());
    assert_eq!(empty.tri_to_mesh, [u32::MAX; 3]);
    assert_eq!(empty.sel_pdf, [1.]);
    tris[2] = lamp;
    let restored = inputs.refresh(&scene, &tris, &dirty).unwrap();
    assert_eq!(restored.mesh_entry, Some(1));
    assert_eq!(restored.tri_to_mesh, [u32::MAX, u32::MAX, 0]);
    assert_eq!(restored.mesh[0].pm, 1.);
}

// For power selection only. Both MIS estimators use the actual texture at
// the sampled barycentrics, and the same nonzero triangle probability.
fn textured_power(map: &crate::textures::LoadedMap, tri: &PackedTri, le: [f32; 3], side: usize) -> f32 {
    let mut sum = 0.;
    for i in 0..side {
        for j in 0..side {
            let mut a = (i as f32 + 0.5) / side as f32;
            let mut b = (j as f32 + 0.5) / side as f32;
            if a + b > 1. {
                a = 1. - a;
                b = 1. - b;
            }
            let [r, g, b, _] = map.at_hit(tri, a, b);
            sum += lum(mul(le, [r, g, b]));
        }
    }
    (sum / (side * side) as f32).max(0.001 * lum(le))
}

fn build_light_table(
    scene: &Scene,
    tris: &[PackedTri],
    radius: f32,
    mats: &[MatInfo],
    env: &EnvMap,
    sample_emission_maps: bool,
) -> LightSet {
    let mut analytic = Vec::new();
    let mut powers: Vec<f32> = Vec::new();
    let disk = PI * radius * radius;
    for l in &scene.lights {
        if l.energy <= 0.0 {
            continue;
        }
        let hidden = !scene.visibility(&l.id).bits() & neoblender_ir::RayVisibility::ALL;
        let col = l.color;
        let p = l.energy;
        match l.kind {
            LightKind::Area { position, target, size } => {
                let pos = [position[0] as f32, position[1] as f32, position[2] as f32];
                let tgt = [target[0] as f32, target[1] as f32, target[2] as f32];
                let (x, y, fwd) = look_at_axes(pos, tgt);
                let lu = (size[0] as f32).max(1e-4);
                let lv = (size[1] as f32).max(1e-4);
                let area = lu * lv;
                let rad = p / (PI * area);
                analytic.push(AnalyticLight::new(
                    LightShape::Rect {
                        c: pos,
                        u: x,
                        v: y,
                        lu,
                        lv,
                        n: fwd,
                    },
                    scale(col, rad),
                    hidden,
                ));
                powers.push(p * lum(col).max(1e-6));
            }
            LightKind::Point { position, radius: r } => {
                let r = (r as f32).max(0.0);
                let intensity = p / (4.0 * PI);
                let le = if r > 0.0 { intensity / (PI * r * r) } else { intensity };
                analytic.push(AnalyticLight::new(
                    LightShape::Point {
                        p: [position[0] as f32, position[1] as f32, position[2] as f32],
                        r,
                        spot: None,
                    },
                    scale(col, le),
                    hidden,
                ));
                powers.push(p * lum(col).max(1e-6));
            }
            LightKind::Spot {
                position,
                target,
                spot_deg,
                blend,
            } => {
                let pos = [position[0] as f32, position[1] as f32, position[2] as f32];
                let tgt = [target[0] as f32, target[1] as f32, target[2] as f32];
                let axis = normalize(sub(tgt, pos));
                let half = (spot_deg as f32).clamp(1.0, 180.0).to_radians() * 0.5;
                let cos_half = half.cos();
                let smooth = (1.0 - cos_half) * (blend as f32).clamp(0.0, 1.0);
                // Blender spot default radius 0.1 is not exposed in the IR; use a point source.
                let intensity = p / (4.0 * PI);
                analytic.push(AnalyticLight::new(
                    LightShape::Point {
                        p: pos,
                        r: 0.0,
                        spot: Some((axis, cos_half, smooth)),
                    },
                    scale(col, intensity),
                    hidden,
                ));
                powers.push(p * lum(col).max(1e-6) * (1.0 - cos_half).max(0.05));
            }
            LightKind::Sun { direction, angle_deg } => {
                let d = normalize([-(direction[0] as f32), -(direction[1] as f32), -(direction[2] as f32)]);
                let half = ((angle_deg as f32).clamp(0.0, 180.0) * 0.5).to_radians();
                // E = π sin²(half) L, whereas the uniform cone subtends
                // 2π(1 - cos(half)). Store L / pdf, continuous at angle 0.
                let cos_half = half.cos();
                analytic.push(AnalyticLight::new(
                    LightShape::Sun {
                        d,
                        cos_half,
                        frame: make_frame(d),
                    },
                    scale(scale(col, p), 2.0 / (1.0 + cos_half)),
                    hidden,
                ));
                powers.push(p * lum(col).max(1e-6) * disk);
            }
        }
    }
    // emissive triangles (double sided, like Cycles' auto emission sampling for Principled emission)
    let raster_emission = scene
        .environment
        .raster_lighting
        .as_ref()
        .is_some_and(|r| r.emission_visible_only);
    let mut mesh = Vec::new();
    let mut tri_to_mesh = vec![u32::MAX; tris.len()];
    // Most scenes only have analytic lights. Keep one sentinel per
    // triangle for device uploads, without streaming through a large mesh.
    let skip_mesh = raster_emission || (mats.len() < tris.len() && mats.iter().all(|m| is_zero(m.emission)));
    let candidates = if skip_mesh { &[][..] } else { tris };
    for (i, tri) in candidates.iter().enumerate() {
        let m = &mats[tri.mat_idx as usize];
        if is_zero(m.emission) {
            continue;
        }
        if let Some(maps) = m.maps.as_ref().filter(|m| m.spatial_emission()) {
            // Cutouts need the same stochastic coverage at light samples and
            // surface hits. Keep their existing BSDF-only estimator.
            if !sample_emission_maps || maps.unlit || maps.has_alpha() || m.transparency != 0. {
                continue;
            }
        }
        // A BSDF hit stochastically passes through the emitter. Direct light
        // sampling skips its triangle during the shadow test, so integrate the
        // same constant coverage here. Keep the hit emission unscaled. A
        // texture or alpha test cannot be reduced to one coverage per triangle.
        let le = if m.maps.as_ref().is_some_and(LoadedMaps::has_alpha) {
            m.emission
        } else {
            scale(m.emission, 1.0 - m.transparency)
        };
        let area = 0.5 * len(cross(tri.e1, tri.e2));
        if is_zero(le) || area <= 0.0 {
            continue;
        }
        tri_to_mesh[i] = mesh.len() as u32;
        mesh.push(MeshLight {
            tri: i as u32,
            area,
            pm: 0.0,
            le,
            hidden: m.m.ray_hidden,
        });
    }
    // Without a light tree Cycles splits the selection mass evenly between
    // mesh and analytic lights and picks mesh triangles in proportion to area.
    // Prepared emission-map estimators use the same radiance-weighted
    // triangle table for forward draws, reverse MIS and portal mixtures.
    // Their sampling proxy is not a Cycles mesh-light distribution.
    let flat_lights =
        transport::Transport::resolve(scene).flat_lights != 0 && (!sample_emission_maps || mesh.is_empty());
    let mut emitted_power = 0.0f32;
    let mut mesh_weights = Vec::with_capacity(mesh.len());
    let mut acc = 0.0f32;
    let mut mb_min = [f32::INFINITY; 3];
    let mut mb_max = [f32::NEG_INFINITY; 3];
    for ml in &mesh {
        let tri = &tris[ml.tri as usize];
        let emission = mats[tri.mat_idx as usize]
            .maps
            .as_ref()
            .and_then(|m| m.emission.as_ref());
        let power = emission.map_or_else(
            || lum(ml.le),
            |map| textured_power(map, tri, ml.le, if mesh.len() <= 128 { 16 } else { 2 }),
        );
        let flux = ml.area * power.max(1e-8);
        emitted_power += flux;
        let wt = if flat_lights { ml.area } else { flux };
        mesh_weights.push(wt);
        acc += wt;
        let t = &tris[ml.tri as usize];
        let v1 = add(t.v0, t.e1);
        let v2 = add(t.v0, t.e2);
        for v in [t.v0, v1, v2] {
            for k in 0..3 {
                mb_min[k] = mb_min[k].min(v[k]);
                mb_max[k] = mb_max[k].max(v[k]);
            }
        }
    }
    let (mesh_center, mesh_radius) = if mesh.is_empty() {
        ([0.0; 3], 0.0)
    } else {
        let c = scale(add(mb_min, mb_max), 0.5);
        let r = 0.5 * len(sub(mb_max, mb_min));
        (c, r)
    };
    let mesh_power = emitted_power * PI * 2.0;
    if acc > 0.0 {
        for (ml, &wt) in mesh.iter_mut().zip(mesh_weights.iter()) {
            ml.pm = wt / acc;
        }
    }
    let mesh_alias = build_alias_table(&mesh_weights);
    let mut env_entry = None;
    let mut env_irrad = 0.0f32;
    // Like Cycles' automatic world sampling, a constant (untextured) world is not light-sampled: its light arrives
    // through BSDF-sampled rays alone (MIS weight 1). Besides suiting a constant world, this keeps parity where
    // Cycles' eval admits refraction pairs no microfacet produces (eval_lobe): light sampling picks those up.
    let constant_world =
        scene.environment.preset == neoblender_ir::EnvPreset::Solid && scene.environment.hdri_path.is_none();
    if !env.is_black()
        && (scene.environment.fog_density <= 0.0 || scene.environment.fog_box.is_some())
        && !constant_world
    {
        env_entry = Some(powers.len());
        let irrad = env.power() * 0.25;
        powers.push(irrad * disk);
        env_irrad = irrad * ENV_LOCAL_WEIGHT_SCALE;
    }
    let mut mesh_entry = None;
    if !mesh.is_empty() {
        mesh_entry = Some(powers.len());
        powers.push(mesh_power);
    }
    let n = powers.len();
    let total: f32 = powers.iter().sum();
    let mut sel_pdf = vec![0.0f32; n];
    for (i, p) in powers.iter().enumerate() {
        let pw = if total > 0.0 { p / total } else { 1.0 / n as f32 };
        sel_pdf[i] = if flat_lights {
            flat_light_mass(n, mesh_entry, i)
        } else {
            0.5 * pw + 0.5 / n as f32
        };
    }
    let mut sel_cdf = vec![0.0f32; n + 1];
    for i in 0..n {
        sel_cdf[i + 1] = sel_cdf[i] + sel_pdf[i];
    }
    if n > 0 {
        let t = sel_cdf[n];
        for v in sel_cdf.iter_mut() {
            *v /= t;
        }
        for v in sel_pdf.iter_mut() {
            *v /= t;
        }
    }
    let mut mirror_plane = [0.; 4];
    if (physics_reference() || reciprocal_bsdf()) && neoblender_ir::envvar::var("PHYSICS_CONNECT").as_deref() != Ok("0")
    {
        let mut largest = 0.;
        for tri in tris {
            let info = &mats[tri.mat_idx as usize];
            let m = &info.m;
            // A constant metal socket on a cutout, a transmission mix or
            // a texture-driven surface is not evidence of a planar mirror.
            if m.metallic >= 1.
                && m.roughness == 0.
                && info.transparency == 0.
                && m.transmission == 0.
                && info.maps.is_none()
                && !info.has_proc
                && info.bump.is_none()
            {
                let a = cross(tri.e1, tri.e2);
                let area2 = dot(a, a);
                if area2 > largest {
                    largest = area2;
                    let n = normalize(a);
                    mirror_plane = [n[0], n[1], n[2], dot(n, tri.v0)];
                }
            }
        }
    }
    LightSet {
        flat_lights,
        opaque_shadows: mats.iter().all(MatInfo::opaque_shadow),
        cpu_emitters: cpu_emitters::Index::build(&analytic),
        mirror_plane,
        analytic,
        mesh,
        mesh_alias,
        tri_to_mesh,
        sel_cdf,
        sel_pdf,
        env_entry,
        mesh_entry,
        env_irrad,
        mesh_power,
        mesh_center,
        mesh_radius,
    }
}

#[test]
fn physics_sun_projected_energy() {
    for angle_deg in [0., 0.53, 60., 120., 180.] {
        let mut scene = Scene::new();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        scene.lights.push(neoblender_ir::Light {
            id: "sun".into(),
            energy: 10.,
            color: [1.; 3],
            kind: LightKind::Sun {
                direction: [0., 0., -1.],
                angle_deg,
            },
        });
        let env = cached_env_map(&scene.environment);
        let ls = build_lights(&scene, &[], 2., &[], &env);
        let origin = [0.; 3];
        let n = 256;
        let mut energy = 0.;
        for i in 0..n {
            let u = [0.5, (i as f32 + 0.5) / n as f32, 0.25, 0.5];
            let sample = sample_light(&ls, &env, &[], &[], origin, u).unwrap();
            energy += sample.le[0] * sample.dir[2] / sample.pdf;
        }
        assert!((energy / n as f32 - 10.).abs() < 0.0001);
        assert!((light_local_weight(&ls, origin, 0) - 10.).abs() < 0.0001);
    }
}

const MAX_LOCAL_LIGHTS: usize = 16;
/// R16: the environment's local light-selection weight is 2x its hemisphere-average irradiance
/// (`0.25 * env.power()`). Only the selection probability changes (unbiased; MIS uses the same weights).
/// Measured raw (no denoiser) at 16/64 spp on CPU, 3 seeds: flange +0.72/+0.61 dB, pavilion +0.22/+0.22 dB;
/// 4x helps flange more but costs pavilion. Backends read the scaled `LightSet::env_irrad`.
const ENV_LOCAL_WEIGHT_SCALE: f32 = 2.0;
const LIGHT_MIX_FLOOR: f32 = 0.02;

/// Local irradiance estimate [W/m^2] of light entry `idx` at world point `p`.
/// Returns 0.0 only when the light's contribution at `p` is guaranteed zero
/// (behind a one-sided rect light or strictly outside a spotlight cone).
#[inline]
pub(crate) fn light_local_weight(ls: &LightSet, p: [f32; 3], idx: usize) -> f32 {
    let Some(l) = ls.analytic.get(idx) else {
        if Some(idx) == ls.env_entry {
            return ls.env_irrad;
        }
        debug_assert_eq!(Some(idx), ls.mesh_entry);
        let d = (len(sub(ls.mesh_center, p)) - ls.mesh_radius).max(ls.mesh_radius.max(0.25));
        return ls.mesh_power / (4.0 * PI * d * d);
    };
    match l.shape {
        LightShape::Rect { c, lu, lv, n, .. } => {
            let dot_front = dot(sub(p, c), n);
            if dot_front <= 0.0 {
                return 0.0;
            }
            let area = lu * lv;
            let to = sub(c, p);
            let dist2 = dot(to, to);
            let d2 = dist2.max(0.25 * area);
            let cos_e = (dot_front / (dist2 + 1e-12).sqrt()).max(0.05);
            l.selection_scale * cos_e / d2
        }
        LightShape::Point { p: lp, r, spot } => {
            let to = sub(lp, p);
            let dist2 = dot(to, to);
            let d2 = dist2.max((r * r).max(1e-4));
            let mut att = 1.0f32;
            if let Some((axis, cos_half, smooth)) = spot {
                let dist = dist2.max(1e-12).sqrt();
                let mut cs = dot(sub(p, lp), axis) / dist;
                if r > 0.0 {
                    let sin_e = (r / dist).min(1.0);
                    let cos_e = (1.0 - sin_e * sin_e).max(0.0).sqrt();
                    let sin_i = (1.0 - cs * cs).max(0.0).sqrt();
                    cs = (cs * cos_e + sin_i * sin_e).min(1.0);
                }
                att = if smooth > 0.0 {
                    let t = ((cs - cos_half) / smooth).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else if cs > cos_half {
                    1.0
                } else {
                    0.0
                };
                if att <= 0.0 {
                    return 0.0;
                }
            }
            l.selection_scale * att / d2
        }
        // Retain the unprojected strength for selecting the light.
        LightShape::Sun { .. } => l.selection_scale,
    }
}

// First pick a power-CDF block, then redistribute *only* its original
// mass. This bounds work for very large rigs without shading every lamp.
// The same routine evaluates the returned ray at the last scattering point.
const PANEL_BLOCK: usize = 128;

#[inline(never)]
fn panel_distribution(ls: &LightSet, p: [f32; 3], target: usize, draw: Option<f32>) -> (usize, f32) {
    let start = target / PANEL_BLOCK * PANEL_BLOCK;
    let end = (start + PANEL_BLOCK).min(ls.sel_pdf.len());
    let base = ls.sel_cdf[start];
    let limit = ls.sel_cdf[end];
    let Some(panels) = ls.cpu_emitters.panels(target) else {
        return (target, ls.sel_pdf[target]);
    };
    let mut sums = [0.; PANEL_BLOCK];
    let mut sum = 0.;
    for i in start..end {
        sum += match panels.get(i - start) {
            Some(Some(panel)) => panel.weight(p),
            _ => light_local_weight(ls, p, i),
        };
        sums[i - start] = sum;
    }
    if !sum.is_finite() || sum <= 0. {
        return (target, ls.sel_pdf[target]);
    }
    // Integrate a small uniform component for grazing geometry and MIS
    // support. Return the width of the actual, rounded CDF interval.
    let scale = (1. - LIGHT_MIX_FLOOR) / sum;
    let floor = LIGHT_MIX_FLOOR / (end - start) as f32;
    let boundary = |slot: usize| {
        if slot == start {
            return base;
        }
        if slot == end {
            return limit;
        }
        let t = sums[slot - start - 1] * scale + (slot - start) as f32 * floor;
        (base + (limit - base) * t).min(limit)
    };
    // The prefix remains in source order. Evaluate only the two boundaries
    // for a known emitter, or find the first upper bound strictly above u.
    let mut slot = target;
    if let Some(u) = draw {
        let mut left = start;
        let mut right = end;
        while left < right {
            let mid = left + (right - left) / 2;
            if u < boundary(mid + 1) {
                right = mid;
            } else {
                left = mid + 1;
            }
        }
        if left == end {
            return (target, 0.);
        }
        slot = left;
    }
    (slot, boundary(slot + 1) - boundary(slot))
}

#[inline]
fn flat_light_mass(n: usize, mesh: Option<usize>, slot: usize) -> f32 {
    if n == 0 || slot >= n {
        return 0.;
    }
    match mesh {
        Some(i) if n > 1 && i == slot => 0.5,
        Some(_) if n > 1 => 0.5 / (n - 1) as f32,
        _ => 1. / n as f32,
    }
}

#[test]
fn r8_flat_selection_is_normalized_and_supports_mesh_only() {
    assert_eq!(flat_light_mass(0, None, 0), 0.);
    assert_eq!(flat_light_mass(1, Some(0), 0), 1.);
    assert_eq!(flat_light_mass(3, Some(2), 1), 0.25);
    assert_eq!(flat_light_mass(3, Some(2), 2), 0.5);
    for n in 1..=128 {
        for mesh in [None, Some(n - 1)] {
            let mass: f32 = (0..n).map(|i| flat_light_mass(n, mesh, i)).sum();
            assert!((mass - 1.).abs() < 2.0e-5);
        }
    }
}

/// Exact discrete selection probability for light entry `target` at world point `p`.
/// Must match `select_light` identically for unbiased MIS.
#[inline]
fn light_sel_pdf(ls: &LightSet, p: [f32; 3], target: usize) -> f32 {
    let n = ls.sel_pdf.len();
    if ls.flat_lights {
        return ls.sel_pdf.get(target).copied().unwrap_or(0.);
    }
    if n == 0 {
        return 0.0;
    }
    if n > MAX_LOCAL_LIGHTS {
        return panel_distribution(ls, p, target, None).1;
    }
    if n == 1 {
        return if light_local_weight(ls, p, 0) > 0.0 { 1.0 } else { 0.0 };
    }
    let mut sum_w = 0.0f32;
    let mut n_pos = 0u32;
    let mut tw = 0.0f32;
    for i in 0..n {
        let w = light_local_weight(ls, p, i);
        if w > 0.0 {
            sum_w += w;
            n_pos += 1;
            if i == target {
                tw = w;
            }
        }
    }
    if sum_w <= 0.0 || n_pos == 0 || tw <= 0.0 {
        return 0.0;
    }
    (1.0 - LIGHT_MIX_FLOOR) * (tw / sum_w) + LIGHT_MIX_FLOOR / (n_pos as f32)
}

#[inline]
fn select_light(ls: &LightSet, p: [f32; 3], u: f32) -> Option<(usize, f32)> {
    let n = ls.sel_pdf.len();
    if ls.flat_lights && n > 0 {
        let idx = find_cdf(&ls.sel_cdf, u);
        return Some((idx, ls.sel_pdf[idx]));
    }
    if n == 0 {
        return None;
    }
    if n > MAX_LOCAL_LIGHTS {
        let idx = find_cdf(&ls.sel_cdf, u);
        let (idx, psel) = panel_distribution(ls, p, idx, Some(u));
        return (psel > 0.0).then_some((idx, psel));
    }
    if n == 1 {
        return (light_local_weight(ls, p, 0) > 0.0).then_some((0, 1.0));
    }
    let mut ws = [0.0f32; MAX_LOCAL_LIGHTS];
    let mut sum_w = 0.0f32;
    let mut n_pos = 0u32;
    let mut last_pos = 0usize;
    for (i, slot) in ws.iter_mut().enumerate().take(n) {
        let w = light_local_weight(ls, p, i);
        *slot = w;
        if w > 0.0 {
            sum_w += w;
            n_pos += 1;
            last_pos = i;
        }
    }
    if sum_w <= 0.0 || n_pos == 0 {
        return None;
    }
    let inv_sum = (1.0 - LIGHT_MIX_FLOOR) / sum_w;
    let floor_p = LIGHT_MIX_FLOOR / (n_pos as f32);
    let mut acc = 0.0f32;
    for (i, &w) in ws.iter().enumerate().take(n) {
        if w > 0.0 {
            let prob = w * inv_sum + floor_p;
            acc += prob;
            if u < acc || i == last_pos {
                return Some((i, prob));
            }
        }
    }
    None
}

#[inline]
fn find_cdf(cdf: &[f32], u: f32) -> usize {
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
    lo.min(n.saturating_sub(1))
}

struct LightSample {
    emitter: Emitter,
    dir: [f32; 3],
    dist: f32,
    le: [f32; 3],
    /// solid-angle pdf including selection probability
    pdf: f32,
    /// whether BSDF-sampled rays can also hit this light (MIS applies)
    mis: bool,
    skip_tri: u32,
    /// Ray types that do not see this light: its direct light skips lobes of those kinds (ray visibility).
    hidden: u32,
}

/// Density w.r.t. solid angle, before discrete light selection. A distant
/// emitter is only hit on escape and has infinite distance.
struct AnalyticHit {
    dist: f32,
    le: [f32; 3],
    pdf: f32,
}

fn sun_hit(cone_weight: [f32; 3], cos_half: f32) -> AnalyticHit {
    // Recover radiance from the weight used for cone sampling.
    let pdf = 1.0 / (TAU * (1.0 - cos_half));
    AnalyticHit {
        dist: f32::INFINITY,
        le: scale(cone_weight, pdf),
        pdf,
    }
}

fn disk_pdf(r: f32, d2: f32, cos: f32) -> f32 {
    d2 / (PI * r * r * cos.max(1e-6))
}

/// Keep the source of the BSDF ray for MIS and disk orientation even after
/// passing through alpha. Intersect from the current ray origin to avoid
/// counting a light in front of a transparent layer twice.
fn round_light_hit(l: &AnalyticLight, o: [f32; 3], d: [f32; 3], source: [f32; 3], limit: f32) -> Option<AnalyticHit> {
    match l.shape {
        LightShape::Point { p, r, spot: None } if r > 0.0 => {
            let axis = normalize(sub(p, source));
            let cos = dot(d, axis);
            if cos <= 0.0 {
                return None;
            }
            let to = sub(p, o);
            let dist = dot(to, axis) / cos;
            let delta = sub(scale(d, dist), to);
            if dist <= 0.0 || dist >= limit || dot(delta, delta) > r * r {
                return None;
            }
            let full = sub(add(o, scale(d, dist)), source);
            Some(AnalyticHit {
                dist,
                le: l.le,
                pdf: disk_pdf(r, dot(full, full), cos),
            })
        }
        LightShape::Sun { d: axis, cos_half, .. }
            if limit.is_infinite() && cos_half < 1.0 && dot(d, axis) >= cos_half =>
        {
            Some(sun_hit(l.le, cos_half))
        }
        _ => None, // Rectangles have their own sampler. Delta lights are not hittable.
    }
}

fn sample_light(
    ls: &LightSet,
    env: &EnvMap,
    tris: &[PackedTri],
    mats: &[MatInfo],
    p: [f32; 3],
    u: [f32; 4],
) -> Option<LightSample> {
    let (idx, psel) = select_light(ls, p, u[0])?;
    if Some(idx) == ls.env_entry {
        // The world has no mesh triangle to select. Use the remaining
        // scrambled Sobol dimension to resolve the alias threshold.
        let (d, le, pdf) = env.sample_refined(u[1], u[2], u[3])?;
        return Some(LightSample {
            emitter: Emitter::World,
            dir: d,
            dist: f32::INFINITY,
            le,
            pdf: pdf * psel,
            mis: true,
            skip_tri: u32::MAX,
            hidden: 0,
        });
    }
    if Some(idx) == ls.mesh_entry {
        let nm = ls.mesh_alias.len();
        if nm == 0 {
            return None;
        }
        let scaled = u[3] * nm as f32;
        let bucket = (scaled as usize).min(nm - 1);
        let rem = (scaled - bucket as f32).clamp(0.0, 1.0);
        let e = ls.mesh_alias[bucket];
        let mi = if rem < e.prob { bucket } else { e.alias as usize };
        let ml = &ls.mesh[mi];
        let pm = ml.pm;
        let tri = &tris[ml.tri as usize];
        let (mut a, mut b) = (u[1], u[2]);
        if a + b > 1.0 {
            a = 1.0 - a;
            b = 1.0 - b;
        }
        let q = add(add(tri.v0, scale(tri.e1, a)), scale(tri.e2, b));
        let to = sub(q, p);
        let d2 = dot(to, to);
        if d2 <= 1e-12 {
            return None;
        }
        let dist = d2.sqrt();
        let dir = scale(to, 1.0 / dist);
        let cos_l = dot(tri.geo_n, dir).abs();
        if cos_l <= 1e-6 {
            return None;
        }
        let pdf = psel * pm / ml.area * d2 / cos_l;
        let material = &mats[tri.mat_idx as usize];
        let mut le = ml.le;
        if let Some(maps) = &material.maps {
            if let Some(map) = &maps.emission {
                let [r, g, b, _] = map.at_hit(tri, a, b);
                le = mul(le, [r, g, b]);
            }
            // Shadow rays skip the emitter triangle. Integrate its cutout
            // or blend at the sampled point, using the same UVs as a hit.
            // Constant alpha was already applied when building the table.
            if maps.has_alpha() {
                le = scale(le, 1. - maps.transparency(&material.m, tri, a, b));
            }
        }
        return Some(LightSample {
            emitter: Emitter::Mesh,
            dir,
            dist,
            le,
            pdf,
            mis: true,
            skip_tri: ml.tri,
            hidden: ml.hidden,
        });
    }
    let l = &ls.analytic[idx];
    match &l.shape {
        LightShape::Rect {
            c,
            u: au,
            v: av,
            lu,
            lv,
            n: ln,
        } => {
            if dot(sub(p, *c), *ln) <= 0.0 {
                return None; // behind the emitter
            }
            let (q, pdf) = rect_sample(p, *c, *au, *lu, *av, *lv, RectQuery::Draw(u[1], u[2]));
            if pdf <= 0.0 {
                return None;
            }
            let to = sub(q, p);
            let dist = len(to);
            if dist <= 1e-7 {
                return None;
            }
            let dir = scale(to, 1.0 / dist);
            Some(LightSample {
                emitter: Emitter::Analytic(idx as u32),
                dir,
                dist,
                le: l.le,
                pdf: pdf * psel,
                // BSDF-sampled rays of the kinds that see the light pick it up: MIS on.
                mis: true,
                skip_tri: u32::MAX,
                hidden: l.hidden,
            })
        }
        LightShape::Point { p: lp, r, spot } => {
            let mut q = *lp;
            let lightn = normalize(sub(p, *lp));
            if *r > 0.0 {
                // oriented disk facing the shading point (Cycles point light with soft falloff)
                let (t, b) = make_frame(lightn);
                let (dx, dy) = sample_disk(u[1], u[2]);
                q = add(q, add(scale(t, dx * r), scale(b, dy * r)));
            }
            let to = sub(q, p);
            let d2 = dot(to, to);
            if d2 <= 1e-12 {
                return None;
            }
            let dist = d2.sqrt();
            let dir = scale(to, 1.0 / dist);
            let mut le = l.le;
            if let Some((axis, cos_half, smooth)) = spot {
                let c = dot(neg(dir), *axis);
                let att = if *smooth > 0.0 {
                    let t = ((c - cos_half) / smooth).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else if c > *cos_half {
                    1.0
                } else {
                    0.0
                };
                if att <= 0.0 {
                    return None;
                }
                le = scale(le, att);
            }
            let pdf = if *r > 0.0 {
                disk_pdf(*r, d2, dot(lightn, neg(dir)).abs())
            } else {
                d2
            };
            Some(LightSample {
                emitter: Emitter::Analytic(idx as u32),
                dir,
                dist,
                le,
                pdf: pdf * psel,
                mis: *r > 0.0 && spot.is_none(),
                skip_tri: u32::MAX,
                hidden: l.hidden,
            })
        }
        LightShape::Sun { d, cos_half, frame } => {
            let (dir, le, pdf) = if *cos_half < 1.0 {
                let dz = (1.0 - cos_half) * u[1];
                let r = (dz * (2.0 - dz)).sqrt();
                let phi = TAU * u[2];
                let dir = normalize(to_world([r * phi.cos(), r * phi.sin(), 1.0 - dz], frame.0, frame.1, *d));
                let sun = sun_hit(l.le, *cos_half);
                (dir, sun.le, sun.pdf)
            } else {
                (*d, l.le, 1.0)
            };
            Some(LightSample {
                emitter: Emitter::Analytic(idx as u32),
                dir,
                dist: f32::INFINITY,
                le,
                pdf: pdf * psel,
                mis: *cos_half < 1.0,
                skip_tri: u32::MAX,
                hidden: l.hidden,
            })
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Materials / Principled closure
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct MatInfo {
    pub(crate) m: Material,
    pub(crate) emission: [f32; 3],
    /// alpha-transparent fraction (1 - alpha)
    pub(crate) transparency: f32,
    pub(crate) bump: Option<(f32, f32)>,
    pub(crate) has_proc: bool,
    pub(crate) maps: Option<LoadedMaps>,
}

impl MatInfo {
    fn load(m: Material, textures: &mut TextureLoader) -> Self {
        Self {
            emission: scale(m.emission, m.emission_strength.max(0.0)),
            transparency: (1.0 - m.alpha.clamp(0.0, 1.0)).clamp(0.0, 1.0),
            bump: material_bump(&m),
            has_proc: !matches!(m.procedural, ProceduralTex::None),
            maps: m.maps.as_ref().map(|s| textures.maps(s)),
            m,
        }
    }

    // Transmission still blocks a shadow ray. Alpha and visibility can change that.
    fn opaque_shadow(&self) -> bool {
        self.transparency == 0.
            && self.m.ray_hidden & neoblender_ir::RayVisibility::SHADOW == 0
            && !self.maps.as_ref().is_some_and(|m| m.has_alpha())
    }

    fn alpha_pass(&self, tri: &PackedTri, uv: Option<[f32; 2]>) -> f32 {
        match &self.maps {
            Some(m) if m.has_alpha() => uv.map_or(1.0, |[u, v]| m.transparency(&self.m, tri, u, v)),
            _ => self.transparency,
        }
    }
    fn surface(&self, tri: &PackedTri, u: f32, v: f32, base: [f32; 3], rough: f32, n: [f32; 3]) -> Surface {
        let surf = Surface {
            base,
            rough,
            metallic: self.m.metallic,
            emission: self.emission,
            normal: n,
        };
        self.maps.as_ref().map_or(surf, |m| m.shade(&self.m, tri, u, v, surf))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum LobeKind {
    Diffuse,
    Spec,
    Metal,
    Coat,
    Glass,
}

#[derive(Clone, Copy)]
struct Lobe {
    kind: LobeKind,
    n: [f32; 3],
    /// Sampling distribution and PDF, broadened by Filter Glossy.
    alpha: f32,
    /// Original GGX width for guides, energy compensation and the
    /// reciprocal exit integral. Matches Lobe.intrinsic in Metal.
    intrinsic: f32,
    /// ior used for Fresnel (relative for glass: inverted on back faces)
    eta: f32,
    f0: [f32; 3],
    tint_t: [f32; 3],
    weight: [f32; 3],
    sw: f32,
    /// Directional and mean residual energy for the incident ray that
    /// built this closure. Sampling and both MIS evaluations share it.
    incident_loss: (f32, f32),
    albedo: [f32; 3],
    /// Principled anisotropy: (tangent, alpha along it, alpha across it); `alpha` is unused then.
    aniso: Option<([f32; 3], f32, f32)>,
}

/// A guide follows only nearly perfect GGX paths (perceptual roughness <= 0.075).
const GUIDE_ROUGHNESS: f32 = 0.075;

fn is_delta_guide(l: &Lobe) -> bool {
    l.kind != LobeKind::Diffuse && l.intrinsic <= GUIDE_ROUGHNESS * GUIDE_ROUGHNESS
}

const MAX_LOBES: usize = 5;

struct Closure {
    directional: bool,
    reciprocal: bool,
    caustics: u32,
    // Initialize only active lobes. Most surfaces use one or two of the five slots.
    lobes: arrayvec::ArrayVec<Lobe, MAX_LOBES>,
    sw_sum: f32,
    emission: [f32; 3],
    ng: [f32; 3],
}

#[cfg(test)]
const EMPTY_LOBE: Lobe = Lobe {
    kind: LobeKind::Diffuse,
    n: [0.0, 0.0, 1.0],
    alpha: 0.0,
    intrinsic: 0.0,
    eta: 1.0,
    f0: [0.0; 3],
    tint_t: [1.0; 3],
    weight: [0.0; 3],
    sw: 0.0,
    incident_loss: (0., 0.),
    albedo: [0.0; 3],
    aniso: None,
};

impl Closure {
    fn push(&mut self, l: Lobe) {
        if l.sw > 0.0 {
            self.lobes.push(l);
            self.sw_sum += l.sw;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn build_closure(
    mi: &MatInfo,
    base: [f32; 3],
    rough: f32,
    metallic: f32,
    emission: [f32; 3],
    n: [f32; 3],
    ng: [f32; 3],
    wi: [f32; 3],
    backfacing: bool,
    blur: f32,
    tangent: Option<[f32; 3]>,
) -> Closure {
    build_closure_for_ray(
        false, 3, mi, base, rough, metallic, emission, n, ng, wi, backfacing, blur, tangent,
    )
}

fn build_closure_for_ray(
    directional: bool,
    caustics: u32,
    mi: &MatInfo,
    base: [f32; 3],
    rough: f32,
    metallic: f32,
    emission: [f32; 3],
    n: [f32; 3],
    ng: [f32; 3],
    wi: [f32; 3],
    backfacing: bool,
    blur: f32,
    tangent: Option<[f32; 3]>,
) -> Closure {
    let reciprocal = reciprocal_bsdf() && !directional;
    let m = &mi.m;
    let t = tables();
    let mut c = Closure {
        directional,
        reciprocal,
        caustics,
        lobes: arrayvec::ArrayVec::new(),
        sw_sum: 0.0,
        emission: [0.0; 3],
        ng,
    };
    if mi.maps.as_ref().is_some_and(|m| m.unlit) {
        c.emission = emission;
        return c;
    }
    let mut w = [1.0f32; 3];
    let rough = rough.clamp(0.0, 1.0);
    let alpha0 = rough * rough;
    let blur_alpha = |a: f32| a.max(blur);
    // Cycles Principled: aspect = sqrt(1 - 0.9 a); alpha_x = r^2/aspect along T, alpha_y = r^2*aspect.
    // Energy tables index (alpha_x*alpha_y)^(1/4) = roughness, so compensation is unchanged.
    let aniso = match tangent {
        Some(t) if m.anisotropic > 0.0 => {
            let aspect = (1.0 - m.anisotropic.clamp(0.0, 1.0) * 0.9).sqrt();
            Some((t, blur_alpha(alpha0 / aspect), blur_alpha(alpha0 * aspect)))
        }
        _ => None,
    };

    // The coat and the substrate use the same adjusted shading normal.
    let sn = ensure_valid_specular_reflection(ng, wi, n);
    let mu = dot(wi, sn).max(0.0);

    // Coat
    let coat_w = if reciprocal {
        m.clearcoat.clamp(0., 1.)
    } else {
        m.clearcoat.max(0.)
    };
    if caustics & 1 != 0 && coat_w > WEIGHT_CUTOFF {
        let cr = m.clearcoat_roughness.clamp(0.0, 1.0);
        let ca = cr * cr;
        let f0 = f0_from_ior(COAT_IOR);
        let (albedo, incident_loss) = if reciprocal {
            layer_energy(ca, mu, COAT_IOR)
        } else {
            (lerp(f0, 1.0, t.s_ior(ca, mu, COAT_IOR)), (0., 0.))
        };
        let em = if reciprocal {
            [1.; 3]
        } else {
            energy_multiplier(ca, mu, [fresnel_dielectric_fss(COAT_IOR); 3])
        };
        let cw = scale(w, coat_w);
        c.push(Lobe {
            kind: LobeKind::Coat,
            incident_loss,
            n: sn,
            alpha: blur_alpha(ca),
            intrinsic: ca,
            eta: COAT_IOR,
            f0: [f0; 3],
            tint_t: [1.0; 3],
            weight: mul(cw, em),
            sw: avg(cw) * albedo,
            albedo: scale(cw, albedo),
            aniso: None,
        });
        let a = coat_w * albedo;
        w = [
            (w[0] - a * w[0]).max(0.0),
            (w[1] - a * w[1]).max(0.0),
            (w[2] - a * w[2]).max(0.0),
        ];
    }

    let coat_entry = w[0];
    // Emission (attenuated by coat)
    if !is_zero(emission) {
        c.emission = mul(emission, w);
    }

    let clamped_base = [
        base[0].clamp(0.0, 1.0),
        base[1].clamp(0.0, 1.0),
        base[2].clamp(0.0, 1.0),
    ];

    // Metal (F82-tint with white tint == Schlick on base colour)
    let metallic = metallic.clamp(0.0, 1.0);
    if metallic > WEIGHT_CUTOFF {
        let fss = [
            lerp(clamped_base[0], 1.0, 1.0 / 21.0),
            lerp(clamped_base[1], 1.0, 1.0 / 21.0),
            lerp(clamped_base[2], 1.0, 1.0 / 21.0),
        ];
        let em = if reciprocal {
            [1.; 3]
        } else {
            energy_multiplier(alpha0, mu, fss)
        };
        let mw = scale(w, metallic);
        let s = (1.0 - mu).powi(5);
        let alb = [
            lerp(clamped_base[0], 1.0, s),
            lerp(clamped_base[1], 1.0, s),
            lerp(clamped_base[2], 1.0, s),
        ];
        c.push(Lobe {
            kind: LobeKind::Metal,
            incident_loss: if reciprocal && alpha0 > 1e-4 {
                missing_energy(t.e(alpha0, mu))
            } else {
                (0., 0.)
            },
            n: sn,
            alpha: blur_alpha(alpha0),
            intrinsic: alpha0,
            eta: 1.0,
            f0: clamped_base,
            tint_t: [1.0; 3],
            weight: mul(mw, em),
            sw: avg(mw) * avg(alb),
            albedo: mul(mw, alb),
            aniso,
        });
        w = scale(w, 1.0 - metallic);
    }

    // Glass (Multiscatter GGX energy compensation matching Cycles Principled transmission)
    let ior = m.ior.max(1e-5);
    let trans = m.transmission.clamp(0.0, 1.0);
    if trans > WEIGHT_CUTOFF {
        let tw = scale(w, trans);
        let mut tint_t = [clamped_base[0].sqrt(), clamped_base[1].sqrt(), clamped_base[2].sqrt()];
        // Three.js specifies nominal slab distance in its screen-space volume
        // approximation. Apply its Beer–Lambert loss on entry only, not twice
        // at a closed object's front and rear interfaces. DSL materials have
        // no thickness hint; their original solid-interface behavior is unchanged.
        if !backfacing && m.thickness.is_some() {
            tint_t = mul(tint_t, m.nominal_transmittance());
        }
        let eta = if backfacing { 1.0 / ior } else { ior };
        let em = if reciprocal || eta == 1.0 {
            [1.; 3]
        } else if directional {
            crate::microfacet::cycles_glass_multiplier(alpha0, mu, eta, tint_t)
        } else {
            glass_energy_multiplier(alpha0, mu, eta, tint_t)
        };
        let refl = lerp(f0_from_ior(ior), 1.0, t.s_ior(alpha0, mu, ior.max(1.0 / ior)));
        let alb = refl + (1.0 - refl) * avg(tint_t);
        c.push(Lobe {
            kind: LobeKind::Glass,
            incident_loss: if reciprocal && alpha0 > 1e-4 && eta != 1. {
                crate::microfacet::glass_reflection_loss(alpha0, mu, eta)
            } else {
                (0., 0.)
            },
            n: sn,
            alpha: blur_alpha(alpha0),
            intrinsic: alpha0,
            eta,
            f0: [f0_from_ior(ior); 3],
            tint_t,
            weight: mul(tw, em),
            sw: avg(tw) * alb,
            albedo: scale(tw, alb),
            aniso: None,
        });
        w = scale(w, 1.0 - trans);
    }

    // A transparent coat does not replace the substrate interface. Keep
    // w = (1 - coat * Rcoat) * (1 - metallic) * (1 - transmission).
    // Dielectric specular (specular IOR level 0.5, white tint)
    if caustics & 1 != 0 && (ior - 1.0).abs() > 1e-6 && maxc(w) > 0.0 {
        let f0 = f0_from_ior(ior);
        let em = if reciprocal {
            [1.; 3]
        } else {
            energy_multiplier(alpha0, mu, [fresnel_dielectric_fss(ior); 3])
        };
        // Cycles (Multiscatter GGX) folds the multi-bounce Fresnel darkening em / energy_scale = em * E into the
        // specular closure's weight, so its sample weight, albedo and the layer taken off the base carry it too
        // (closure_layer_albedo); the bare single-scatter estimate over-darkened rough bases (roughness 1: -2.4%).
        let (layer, incident_loss) = if reciprocal {
            layer_energy(alpha0, mu, ior)
        } else {
            let s = t.s_ior(alpha0, mu, ior.max(1.0 / ior));
            (lerp(f0, 1.0, s) * em[0] * t.e(alpha0, mu).0, (0., 0.))
        };
        // Specular sampling uses the unoccluded proposal. Its albedo
        // and the remaining diffuse budget use the escaping fraction.
        let escaped = if reciprocal && coat_w > WEIGHT_CUTOFF {
            let cr = m.clearcoat_roughness.clamp(0., 1.);
            let blocked = coat::loss(alpha0, mu, ior, cr * cr).0;
            (layer - coat_w * blocked / coat_entry.max(1e-8)).max(0.)
        } else {
            layer
        };
        c.push(Lobe {
            kind: LobeKind::Spec,
            incident_loss,
            n: sn,
            alpha: blur_alpha(alpha0),
            intrinsic: alpha0,
            eta: ior,
            f0: [f0; 3],
            tint_t: [1.0; 3],
            weight: mul(w, em),
            sw: avg(w) * layer,
            albedo: scale(w, escaped),
            aniso,
        });
        w = [
            (w[0] * (1.0 - escaped)).max(0.0),
            (w[1] * (1.0 - escaped)).max(0.0),
            (w[2] * (1.0 - escaped)).max(0.0),
        ];
    }

    // Diffuse
    let dw = mul([base[0].max(0.0), base[1].max(0.0), base[2].max(0.0)], w);
    if maxc(dw) > 0.0 {
        c.push(Lobe {
            kind: LobeKind::Diffuse,
            n,
            alpha: 1.0,
            intrinsic: 1.0,
            eta: 1.0,
            f0: [0.0; 3],
            tint_t: [1.0; 3],
            weight: dw,
            incident_loss: (0., 0.),
            sw: avg(dw),
            albedo: dw,
            aniso: None,
        });
    }
    if caustics != 3 {
        for l in &mut c.lobes {
            let blocked = match l.kind {
                LobeKind::Metal | LobeKind::Spec | LobeKind::Coat => caustics & 1 == 0,
                LobeKind::Glass => caustics == 0,
                _ => false,
            };
            if blocked {
                c.sw_sum -= l.sw;
                l.sw = 0.;
                l.weight = [0.; 3];
            }
        }
    }
    c
}

/// f * cos(theta_o) and pdf of one lobe. `wi` = towards viewer, `wo` = towards light.
#[inline]
#[cfg(test)]
fn eval_lobe(l: &Lobe, wi: [f32; 3], wo: [f32; 3], trans: bool) -> ([f32; 3], f32) {
    eval_lobe_for_ray(false, l, wi, wo, trans)
}
fn eval_lobe_for_ray(directional: bool, l: &Lobe, wi: [f32; 3], wo: [f32; 3], geo_trans: bool) -> ([f32; 3], f32) {
    let n = l.n;
    if l.kind != LobeKind::Diffuse && l.alpha == 0. {
        return ([0.; 3], 0.);
    }
    match l.kind {
        LobeKind::Diffuse => {
            if geo_trans {
                return ([0.0; 3], 0.0);
            }
            let c = dot(n, wo);
            if c <= 0.0 {
                return ([0.0; 3], 0.0);
            }
            (scale(l.weight, c * FRAC_1_PI), c * FRAC_1_PI)
        }
        LobeKind::Spec | LobeKind::Metal | LobeKind::Coat => {
            if geo_trans {
                return ([0.0; 3], 0.0);
            }
            let cni = dot(n, wi);
            let cno = dot(n, wo);
            if cni <= 0.0 || cno <= 0.0 {
                return ([0.0; 3], 0.0);
            }
            let h = normalize(add(wi, wo));
            let chi = dot(h, wi).max(0.0);
            let f: [f32; 3] = match l.kind {
                LobeKind::Metal => {
                    let s = (1.0 - chi).powi(5);
                    [lerp(l.f0[0], 1.0, s), lerp(l.f0[1], 1.0, s), lerp(l.f0[2], 1.0, s)]
                }
                _ => {
                    let (fr, _) = fresnel_dielectric(chi, l.eta);
                    [fr; 3]
                }
            };
            let (d, li, lo) = if let Some((t, ax, ay)) = l.aniso {
                let (x, y) = tangent_frame(n, t);
                let (ax, ay) = (ggx_alpha(ax), ggx_alpha(ay));
                let local = |v: [f32; 3]| [dot(v, x), dot(v, y), dot(v, n)];
                (
                    ggx_d_aniso(local(h), ax, ay),
                    ggx_lambda_aniso(local(wi), ax, ay),
                    ggx_lambda_aniso(local(wo), ax, ay),
                )
            } else {
                let alpha = ggx_alpha(l.alpha);
                let a2 = alpha * alpha;
                (ggx_d_at(n, h, a2), ggx_lambda(cni, a2), ggx_lambda(cno, a2))
            };
            let common = d / cni * 0.25;
            let pdf = common / (1.0 + li);
            let g = common / (1.0 + li + lo);
            (mul(l.weight, scale(f, g)), pdf)
        }
        LobeKind::Glass => {
            let cni = dot(n, wi);
            if cni <= 0.0 {
                return ([0.0; 3], 0.0);
            }
            let cno = dot(n, wo);
            let is_trans = cno < 0.0;
            if is_trans != geo_trans {
                return ([0.0; 3], 0.0);
            }
            let eta = l.eta;
            // At equal indices the outgoing direction is independent of the facet.
            // There is no continuous component for NEE or mixture evaluation.
            if eta == 1.0 {
                return ([0.; 3], 0.);
            }
            let hu = if is_trans {
                neg(add(scale(wo, eta), wi))
            } else {
                add(wi, wo)
            };
            let hl = len(hu);
            if hl <= 1e-12 {
                return ([0.0; 3], 0.0);
            }
            // The product model retains Cycles' absolute-cosine evaluation.
            // In the reference model another proposal (the multiple-scatter
            // cosine) also samples transmission. It can reach directions no
            // VNDF refraction can produce. They have zero single-scatter
            // density and value. H can point either way when exiting.
            let h = scale(hu, 1.0 / hl);
            let chi = dot(h, wi);
            let cho = dot(h, wo);
            if !directional
                && (physics_reference() || reciprocal_bsdf())
                && is_trans
                && (chi * cho >= 0. || chi * dot(h, n) <= 0.)
            {
                return ([0.; 3], 0.);
            }
            let (fr, _) = fresnel_dielectric(chi.abs(), eta);
            let refl = [fr; 3];
            let tr = scale(l.tint_t, 1.0 - fr);
            let pr = avg(refl) / (avg(refl) + avg(tr)).max(1e-12);
            let alpha = ggx_alpha(l.alpha);
            let a2 = alpha * alpha;
            let d = ggx_d_at(n, h, a2);
            let li = ggx_lambda(cni, a2);
            let lo = ggx_lambda(cno, a2);
            let common = d / cni
                * if is_trans {
                    (eta / hl) * (eta / hl) * (chi * cho).abs()
                } else {
                    0.25
                };
            let lobe_pdf = if is_trans { 1.0 - pr } else { pr };
            let pdf = common * lobe_pdf / (1.0 + li);
            let g = common / (1.0 + li + lo);
            (mul(l.weight, scale(if is_trans { tr } else { refl }, g)), pdf)
        }
    }
}

// Separable multiple scattering. The cosine-weighted hemispherical
// average of (1-Eo) is 1-Eavg. Integrating the added lobe therefore
// restores exactly Fms*(1-Ei) in the continuous table model.
fn multi_tint(f: f32, e_avg: f32) -> f32 {
    // This is an additive lobe, not a multiplier on a tinted single bounce.
    // The shortest returning path encounters the interface twice. Each
    // additional bounce contributes one more factor f * (1 - Eavg).
    f * f * e_avg / (1. - f * (1. - e_avg)).max(1e-6)
}

#[inline]
pub(crate) fn layer_reflection(alpha: f32, mu: f32, eta: f32) -> f32 {
    layer_energy(alpha, mu, eta).0
}

#[inline]
fn missing_energy((e, ea): (f32, f32)) -> (f32, f32) {
    ((1. - e).max(0.), (1. - ea).max(0.))
}

// The same GGX lookup supplies the layer reflectance and the residual
// used to sample its multiple-scattering lobe.
#[inline]
fn layer_energy(alpha: f32, mu: f32, eta: f32) -> (f32, (f32, f32)) {
    // A delta mirror escapes with its exact Fresnel mass. The first
    // roughness row of the GGX table still represents a finite lobe.
    if alpha == 0. {
        return (fresnel_dielectric(mu, eta).0, (0., 0.));
    }
    let t = tables();
    let (e, ea) = t.e(alpha, mu);
    let s = t.s_ior(alpha, mu, eta.max(1. / eta));
    let single = lerp(f0_from_ior(eta), 1., s);
    let multi = multi_tint(fresnel_dielectric_fss(eta), ea);
    let loss = if alpha > 1e-4 {
        missing_energy((e, ea))
    } else {
        (0., 0.)
    };
    (lerp(multi, single, e).clamp(0., 1.), loss)
}

// For fixed nonzero roughness both single-scatter tables are piecewise
// linear in sqrt(mu). Their product in layer_reflection is quadratic on
// the same intervals. coat::loss is linear with a constant mean term.
#[cfg(target_os = "macos")]
pub(crate) fn coated_direction(rough: f32, cr: f32, ior: f32, mu: f32) -> [f32; 4] {
    let (a, b) = coat::loss(rough * rough, mu, ior, cr * cr);
    [
        layer_reflection(cr * cr, mu, COAT_IOR),
        layer_reflection(rough * rough, mu, ior),
        a,
        b,
    ]
}

// Upper layers are visited before the lobes below them. On a
// reciprocal path the GGX lookup needed for multiple scattering can
// also supply the reflectance used on exit. The values are local to
// one outgoing direction and must never survive a change of light.
#[derive(Default)]
struct ExitLayers {
    coat: Option<f32>,
    spec: Option<f32>,
}

impl ExitLayers {
    #[inline]
    fn outgoing_loss(&mut self, c: &Closure, l: &Lobe, mu: f32) -> f32 {
        let slot = match l.kind {
            LobeKind::Coat if c.lobes.len() > 1 => &mut self.coat,
            LobeKind::Spec if c.lobes.last().is_some_and(|v| v.kind == LobeKind::Diffuse) => &mut self.spec,
            _ => return residual_energy(l, mu).0,
        };
        let (reflection, loss) = layer_energy(l.intrinsic, mu, l.eta);
        *slot = Some(reflection);
        loss.0
    }
}

// For a buried glossy reflection use the largest reciprocal transmission
// bounded by the coat on both legs: min(Ti, To). This coincides with Ti
// in the smooth mirror limit. The incident factor Ti = 1 - coat.sw is
// already in the lobe weight. Do not normalize a narrow specular peak
// using a cosine-hemisphere mean, which over-attenuates grazing mirrors.
//
// Diffuse receives T = (1 - c * Rcoat) * (1 - Rspec) + c * L on entry.
// L is the specular flux blocked on exit (see coat.rs). Apply T(wo)/<T>
// using the same redistribution and quadrature in both directions.
fn exit_layer(c: &Closure, kind: LobeKind, wo: [f32; 3]) -> f32 {
    exit_with_layers(c, kind, wo, &ExitLayers::default())
}

fn exit_with_layers(c: &Closure, kind: LobeKind, wo: [f32; 3], layers: &ExitLayers) -> f32 {
    if !c.reciprocal {
        return 1.;
    }
    if kind == LobeKind::Coat {
        return 1.;
    }
    // The packed order starts with coat when present.
    let lobes = c.lobes.as_slice();
    let coat = lobes.first().filter(|l| l.kind == LobeKind::Coat);
    let mut exit = 1.0_f32;
    if let Some(l) = coat {
        exit -= l.weight[0]
            * layers
                .coat
                .unwrap_or_else(|| layer_reflection(l.intrinsic, dot(wo, l.n).abs(), l.eta));
        if kind == LobeKind::Spec {
            let entry = 1. - l.sw;
            return if entry > 0. { exit.min(entry) / entry } else { 0. };
        }
    }
    let spec = if kind == LobeKind::Diffuse {
        lobes.iter().find(|l| l.kind == LobeKind::Spec)
    } else {
        None
    };
    let mut returned_mean = 0.;
    if let Some(l) = spec {
        let mu = dot(wo, l.n).abs();
        let mut escaped = layers.spec.unwrap_or_else(|| layer_reflection(l.intrinsic, mu, l.eta));
        if let Some(upper) = coat {
            let (blocked, mean) = coat::loss(l.intrinsic, mu, l.eta, upper.intrinsic);
            if exit > 0. {
                escaped = (escaped - upper.weight[0] * blocked / exit).max(0.);
            }
            returned_mean = upper.weight[0] * mean;
        }
        exit *= 1. - escaped;
    }
    if coat.is_none() && spec.is_none() {
        return 1.;
    }
    let mean = layer_mean::transmission(coat, spec) + returned_mean;
    exit.max(0.) / mean.max(1e-6)
}

fn residual_energy(l: &Lobe, mu: f32) -> (f32, f32) {
    if l.kind == LobeKind::Diffuse || l.intrinsic <= 1e-4 {
        return (0., 0.);
    }
    let (e, ea) = if l.kind == LobeKind::Glass {
        if l.eta == 1. {
            return (0., 0.);
        }
        return crate::microfacet::glass_reflection_loss(l.intrinsic, mu, l.eta);
    } else {
        tables().e(l.intrinsic, mu)
    };
    missing_energy((e, ea))
}

// Use the exterior direction to normalise transmission in *both* transport
// directions. The same multiplicative factor preserves the Snell Jacobian.
// Pure reflection gets the complementary energy as a symmetric additive lobe.
fn glass_gain(l: &Lobe, wi: [f32; 3], wo: [f32; 3]) -> [f32; 3] {
    let mu = if l.eta >= 1. { dot(l.n, wi) } else { -dot(l.n, wo) };
    glass_energy_multiplier(l.intrinsic, mu.max(0.), l.eta.max(1. / l.eta), l.tint_t)
}

#[cfg(test)]
fn compensated_lobe(c: &Closure, l: &Lobe, wi: [f32; 3], wo: [f32; 3], trans: bool) -> ([f32; 3], f32) {
    evaluate_layer(c, l, wi, wo, trans, &mut ExitLayers::default())
}

fn evaluate_layer(
    c: &Closure,
    l: &Lobe,
    wi: [f32; 3],
    wo: [f32; 3],
    trans: bool,
    layers: &mut ExitLayers,
) -> ([f32; 3], f32) {
    // Only glass has support below the geometric surface. On the
    // reflection side the residual cosine lobe vanishes below the shading
    // normal as well. Reject these directions before fetching any tables.
    if (trans && l.kind != LobeKind::Glass)
        || (!trans && dot(l.n, wo) < 0.)
        || (l.kind == LobeKind::Glass && c.caustics & (if trans { 2 } else { 1 }) == 0)
    {
        return ([0.; 3], 0.);
    }
    let (mut f, mut pdf) = eval_lobe_for_ray(c.directional, l, wi, wo, trans);
    if !c.reciprocal {
        return (f, pdf);
    }
    let (di, da) = l.incident_loss;
    // Mixture probability identical to sample_closure. On transmission
    // only the VNDF proposal has support. Its value includes glass_gain.
    let p = di.min(0.9);
    pdf *= 1. - p;
    let mu = if trans { -dot(l.n, wo) } else { dot(l.n, wo) };
    if l.kind == LobeKind::Metal && l.aniso.is_none() {
        if !trans && mu > 0. && l.intrinsic > 1e-4 {
            pdf += p * mu * FRAC_1_PI;
            let [x, y] = conductor::gains(l.intrinsic, [dot(l.n, wi), mu], l.f0);
            f = mul(f, mul(x, y));
        }
    } else if trans && l.kind == LobeKind::Glass && l.eta != 1. {
        f = mul(f, glass_gain(l, wi, wo));
    } else if !trans && mu > 0. && di > 0. {
        pdf += p * mu * FRAC_1_PI;
        let out = layers.outgoing_loss(c, l, mu);
        let factor = di * out * mu * FRAC_1_PI / da.max(1e-8);
        let fresnel = fresnel_dielectric_fss(l.eta);
        let color = match l.kind {
            LobeKind::Metal => l.f0.map(|x| lerp(x, 1., 1. / 21.)),
            LobeKind::Glass => l.tint_t.map(|x| lerp(x, 1., fresnel)),
            _ => [fresnel; 3],
        };
        let ms = color.map(|x| multi_tint(x, 1. - da));
        f = add(f, scale(mul(l.weight, ms), factor));
    }
    (scale(f, exit_with_layers(c, l.kind, wo, layers)), pdf)
}

/// Full closure evaluation with one-sample MIS over lobes.
fn eval_closure(c: &Closure, wi: [f32; 3], wo: [f32; 3]) -> ([f32; 3], f32) {
    let geo_trans = dot(c.ng, wo) < 0.0;
    let mut f = [0.0f32; 3];
    let mut pdf = 0.0f32;
    let mut layers = ExitLayers::default();
    for l in &c.lobes {
        let (fl, pl) = evaluate_layer(c, l, wi, wo, geo_trans, &mut layers);
        f = add(f, fl);
        pdf += l.sw * pl;
    }
    (f, if c.sw_sum > 0.0 { pdf / c.sw_sum } else { 0.0 })
}

/// The ray type a lobe sends or takes direct light through (ray visibility): diffuse, glossy, or transmission for
/// glass refraction.
fn lobe_ray(kind: LobeKind, geo_trans: bool) -> u32 {
    match kind {
        LobeKind::Diffuse => neoblender_ir::RayVisibility::DIFFUSE,
        LobeKind::Glass if geo_trans => neoblender_ir::RayVisibility::TRANSMISSION,
        _ => neoblender_ir::RayVisibility::GLOSSY,
    }
}

/// `eval_closure` without the lobes whose ray type is in `hidden` (a light those rays do not see).
fn eval_closure_masked(c: &Closure, wi: [f32; 3], wo: [f32; 3], hidden: u32) -> ([f32; 3], f32) {
    let geo_trans = dot(c.ng, wo) < 0.0;
    let mut f = [0.0f32; 3];
    let mut pdf = 0.0f32;
    let mut layers = ExitLayers::default();
    for l in c.lobes.iter().filter(|l| lobe_ray(l.kind, geo_trans) & hidden == 0) {
        let (fl, pl) = evaluate_layer(c, l, wi, wo, geo_trans, &mut layers);
        f = add(f, fl);
        pdf += l.sw * pl;
    }
    (f, if c.sw_sum > 0.0 { pdf / c.sw_sum } else { 0.0 })
}

#[derive(Clone, Copy, PartialEq)]
enum Label {
    Diffuse,
    Glossy,
    Transmit,
    StraightThrough,
    Refract,
    Mirror,
}

#[test]
fn physics_matched_glass_uses_discrete_mass() {
    let n = [0., 0., 1.];
    let wi = [0.6, 0., 0.8];
    let mut c = Closure {
        directional: false,
        reciprocal: reciprocal_bsdf(),
        caustics: 3,
        lobes: arrayvec::ArrayVec::new(),
        ng: n,
        sw_sum: 0.,
        emission: [0.; 3],
    };
    c.push(Lobe {
        kind: LobeKind::Glass,
        sw: 0.25,
        weight: [0.25; 3],
        tint_t: [1., 0.5, 0.],
        ..EMPTY_LOBE
    });
    c.push(Lobe {
        sw: 0.75,
        weight: [0.75; 3],
        ..EMPTY_LOBE
    });
    let (wo, f, mass, label) = sample_closure(&c, wi, [0.1; 4], None).unwrap();
    assert!(label == Label::StraightThrough);
    assert_eq!(wo, neg(wi));
    assert_eq!(mass, 0.25);
    assert_eq!(f, [0.25, 0.125, 0.]);
    assert_eq!(eval_closure(&c, wi, wo), ([0.; 3], 0.));
}

// Conditional CDF inversion leaves a uniform variate for the next
// discrete choice without reusing the original, unconditioned uniform.
fn glass_residual(u: f32, mass: f32, label: Label) -> f32 {
    let v = if label == Label::Glossy {
        u / mass
    } else {
        1. - (1. - u) / mass
    };
    v.clamp(0., 1. - 0.5 * f32::EPSILON)
}

// A single perfectly smooth interface has discrete reflection/refraction
// masses. This is not a finite-width GGX PDF and must not enter light MIS.
fn sample_delta_glass(c: &Closure, wi: [f32; 3], u: f32) -> Option<([f32; 3], [f32; 3], f32, Label)> {
    let l = &c.lobes[0];
    let chi = dot(wi, l.n);
    if chi <= 0.0 {
        return None;
    }
    if l.eta == 1. {
        return Some((neg(wi), mul(l.weight, l.tint_t), 1., Label::StraightThrough));
    }
    let (fr, ct) = fresnel_dielectric(chi, l.eta);
    let tr = scale(l.tint_t, 1.0 - fr);
    let pr = fr / (fr + avg(tr)).max(1e-12);
    let (wo, f, mass, label) = if u < pr {
        (sub(scale(l.n, 2.0 * chi), wi), scale(l.weight, fr), pr, Label::Glossy)
    } else {
        let inv = l.eta.recip();
        let d = normalize(sub(scale(l.n, chi * inv - ct), scale(wi, inv)));
        (d, mul(l.weight, tr), 1.0 - pr, Label::Transmit)
    };
    (mass > 0.0 && (label == Label::Transmit) == (dot(c.ng, wo) < 0.)).then_some((wo, f, mass, label))
}

#[test]
fn delta_glass_fresnel_mass_tir_and_tint() {
    let n = [0., 0., 1.];
    let mut c = Closure {
        directional: false,
        reciprocal: reciprocal_bsdf(),
        caustics: 3,
        lobes: arrayvec::ArrayVec::new(),
        sw_sum: 0.,
        emission: [0.; 3],
        ng: n,
    };
    c.push(Lobe {
        kind: LobeKind::Glass,
        n,
        eta: 1.5,
        tint_t: [1.; 3],
        weight: [1.; 3],
        sw: 1.,
        ..EMPTY_LOBE
    });
    let (r, fr, pr, label) = sample_delta_glass(&c, n, 0.).unwrap();
    assert!(label == Label::Glossy);
    assert_eq!(r, n);
    assert!((pr - 0.04).abs() < 1e-6);
    let (t, ft, pt, label) = sample_delta_glass(&c, n, 0.5).unwrap();
    assert!(label == Label::Transmit);
    assert_eq!(t, [0., 0., -1.]);
    assert_eq!(add(fr, ft), [1.; 3]);
    assert_eq!(pr + pt, 1.);
    c.lobes[0].tint_t = [1., 0.5, 0.25];
    let (_, fr, pr, _) = sample_delta_glass(&c, n, 0.).unwrap();
    let (_, ft, pt, _) = sample_delta_glass(&c, n, 0.9999).unwrap();
    assert_eq!(pr + pt, 1.);
    for (got, want) in add(fr, ft).into_iter().zip([1., 0.52, 0.28]) {
        assert!((got - want).abs() < 1e-6);
    }
    c.lobes[0].eta = 1. / 1.5;
    let (_, f, mass, label) = sample_delta_glass(&c, [0.8, 0., 0.6], 0.99999).unwrap();
    assert!(label == Label::Glossy);
    assert_eq!((f, mass), ([1.; 3], 1.));
}

#[test]
fn delta_glass_conditional_sample_frequencies() {
    let a = 0.04f32;
    let b = 0.18f32;
    let mut counts = [0; 4];
    for i in 0..100000 {
        let u = (i as f32 + 0.5) / 100000.;
        let (label, mass, bin) = if u < a {
            (Label::Glossy, a, 0)
        } else {
            (Label::Transmit, 1. - a, 2)
        };
        let v = glass_residual(u, mass, label);
        assert!((0.0..1.).contains(&v));
        counts[bin + usize::from(v >= b)] += 1;
    }
    assert_eq!(counts, [720, 3280, 17280, 78720]);
}

// Propose an area sample at the lamp end of a diffuse -> mirror -> light path.
// Fold the ray across the plane to evaluate the solid-angle density even
// when the cosine technique won the coin flip. Both techniques retain support
// through the cosine half. Correct the conditional proposal only, leaving
// the complementary NEE weights unchanged.
fn mirror_proposal(
    lights: &LightSet,
    p: [f32; 3],
    n: [f32; 3],
    u: [f32; 4],
    mut wo: [f32; 3],
) -> Option<([f32; 3], f32)> {
    let [x, y, z, h] = lights.mirror_plane;
    let m = [x, y, z];
    if dot(m, m) < 0.5 {
        return Some((wo, 1.));
    }
    let fold = |d| sub(d, scale(m, 2. * dot(m, d)));
    let origin = add(p, scale(m, 2. * (h - dot(m, p))));
    for light in &lights.analytic {
        let LightShape::Rect {
            c,
            u: a,
            v: b,
            lu,
            lv,
            n: normal,
        } = light.shape
        else {
            continue;
        };
        let v = sub(c, origin);
        let height = dot(v, normal);
        if lu * lv <= 0. || height.abs() < 1e-6 {
            continue;
        }
        let lamp = u[3] < 0.5;
        if lamp {
            let q = add(scale(a, lu * (u[1] - 0.5)), scale(b, lv * (u[2] - 0.5)));
            wo = normalize(fold(add(v, q)));
        }
        let cos = dot(n, wo) * FRAC_1_PI;
        if cos <= 0. {
            return None;
        }
        let dir = fold(wo);
        let d = dot(dir, normal);
        let t = if d != 0. { height / d } else { 0. };
        let off = sub(scale(dir, t), v);
        let inside = dot(off, a).abs() <= lu * 0.5 && dot(off, b).abs() <= lv * 0.5;
        let q = if t > 0. && (lamp || inside) {
            t * t / (lu * lv * d.abs())
        } else {
            0.
        };
        return Some((wo, 2. * cos / (cos + q)));
    }
    Some((wo, 1.))
}

/// Sample the closure. Returns (wo, f*cos, pdf, label).
fn sample_closure(
    c: &Closure,
    wi: [f32; 3],
    u: [f32; 4],
    guide: Option<(&LightSet, [f32; 3])>,
) -> Option<([f32; 3], [f32; 3], f32, Label)> {
    if c.lobes.is_empty() || c.sw_sum <= 0.0 {
        return None;
    }
    // pick lobe
    let target = u[0] * c.sw_sum;
    let mut acc = 0.0;
    let mut li = c.lobes.len() - 1;
    for (i, l) in c.lobes.iter().enumerate() {
        acc += l.sw;
        if target < acc {
            li = i;
            break;
        }
    }
    let l = &c.lobes[li];
    if l.kind == LobeKind::Metal && l.alpha == 0. {
        let cosine = dot(wi, l.n).clamp(0., 1.);
        let wo = sub(scale(l.n, 2. * cosine), wi);
        if dot(wo, c.ng) <= 0. {
            return None;
        }
        let tint = l.f0.map(|v| lerp(v, 1., (1. - cosine).powi(5)));
        return Some((wo, mul(l.weight, tint), l.sw / c.sw_sum, Label::Mirror));
    }
    if l.kind == LobeKind::Glass && l.eta == 1.0 {
        if c.caustics & 2 == 0 {
            return None;
        }
        // Only the lobe-selection mass enters throughput. H = -(wi + wo)
        // would be zero, or dominated by normalization roundoff.
        return Some((
            neg(wi),
            mul(l.weight, l.tint_t),
            l.sw / c.sw_sum,
            Label::StraightThrough,
        ));
    }
    // Exact smooth boundaries carry probability mass. A finite GGX peak
    // would pair with NEE for a point source even though both are delta.
    if l.kind != LobeKind::Diffuse && l.alpha == 0. {
        let ci = dot(wi, l.n).clamp(0., 1.);
        let (fr, ct) = fresnel_dielectric(ci, l.eta);
        let mut wo = sub(scale(l.n, 2. * ci), wi);
        let mut value = [fr; 3];
        let mut mass = l.sw / c.sw_sum;
        let mut label = Label::Mirror;
        if l.kind == LobeKind::Glass {
            let tr = scale(l.tint_t, 1. - fr);
            let pr = fr / (fr + avg(tr)).max(1e-12);
            if u[3] < pr {
                mass *= pr;
            } else {
                wo = normalize(sub(scale(l.n, ci / l.eta - ct), scale(wi, 1. / l.eta)));
                value = tr;
                mass *= 1. - pr;
                label = Label::Refract;
            }
        }
        if (dot(c.ng, wo) < 0.) != (label == Label::Refract) || mass <= 0. {
            return None;
        }
        if l.kind == LobeKind::Glass && c.caustics & (if label == Label::Refract { 2 } else { 1 }) == 0 {
            return None;
        }
        let f = scale(mul(l.weight, value), exit_layer(c, l.kind, wo));
        return Some((wo, f, mass, label));
    }
    let (t, b) = match l.aniso {
        Some((tan, _, _)) => tangent_frame(l.n, tan),
        None => make_frame(l.n),
    };
    let mut u = u;
    let prob = l.incident_loss.0.min(0.9);
    let (wo, label) = match l.kind {
        _ if u[1] < prob => {
            let wo = to_world(sample_cos_hemisphere(u[1] / prob, u[2]), t, b, l.n);
            (wo, Label::Glossy)
        }
        LobeKind::Diffuse => (to_world(sample_cos_hemisphere(u[1], u[2]), t, b, l.n), Label::Diffuse),
        LobeKind::Spec | LobeKind::Metal | LobeKind::Coat | LobeKind::Glass => {
            u[1] = (u[1] - prob) / (1. - prob);
            let wil = to_local(wi, t, b, l.n);
            if wil[2] <= 0.0 {
                return None;
            }
            let hl = match l.aniso {
                Some((_, ax, ay)) => sample_vndf_aniso(wil, ggx_alpha(ax), ggx_alpha(ay), u[1], u[2]),
                None => sample_vndf(wil, ggx_alpha(l.alpha), u[1], u[2]),
            };
            let h = to_world(hl, t, b, l.n);
            let chi = dot(wi, h);
            if chi <= 0.0 {
                return None;
            }
            if l.kind == LobeKind::Glass {
                let (fr, cos_t) = fresnel_dielectric(chi, l.eta);
                let refl = fr;
                let tr = avg(scale(l.tint_t, 1.0 - fr));
                let pr = refl / (refl + tr).max(1e-12);
                if u[3] < pr {
                    (sub(scale(h, 2.0 * chi), wi), Label::Glossy)
                } else {
                    let inv = 1.0 / l.eta;
                    let wo = sub(scale(h, chi * inv - cos_t), scale(wi, inv));
                    (normalize(wo), Label::Transmit)
                }
            } else {
                (sub(scale(h, 2.0 * chi), wi), Label::Glossy)
            }
        }
    };
    let (wo, correction) = match guide {
        Some((ls, p)) if label == Label::Diffuse && (physics_reference() || reciprocal_bsdf()) => {
            mirror_proposal(ls, p, l.n, u, wo)?
        }
        _ => (wo, 1.),
    };
    // geometric validity
    let gtrans = dot(c.ng, wo) < 0.0;
    if (label == Label::Transmit) != gtrans {
        return None;
    }
    let (f, pdf) = eval_closure(c, wi, wo);
    if !(pdf > 0.0) || is_zero(f) {
        return None;
    }
    Some((wo, scale(f, correction), pdf, label))
}

// ---------------------------------------------------------------------------------------------
// Render
// ---------------------------------------------------------------------------------------------

pub(crate) struct Ctx<'a> {
    pub(crate) tris: Vec<PackedTri>,
    /// Built only when running on CPU (skipped completely on Metal GPU renders).
    cpu_bvh: OnceLock<crate::bvh::CpuBvh>,
    bvh4: OnceLock<Arc<Bvh4>>,
    contacts: OnceLock<Arc<crate::contact_pair::ContactPairs>>,
    pub(crate) mats: Vec<MatInfo>,
    pub(crate) obj_inv: Vec<[[f32; 4]; 3]>,
    /// Per object: Blender auto texture space (centre, 1 / (2 * half size)) for generated coordinates.
    pub(crate) obj_tex: Vec<[f32; 6]>,
    pub(crate) env: std::sync::Arc<EnvMap>,
    pub(crate) lights: LightSet,
    pub(crate) max_bounce: u32,
    pub(crate) transport: Transport,
    // Still-only calibration switch. Keep the legacy Cycles defaults everywhere else.
    pub(crate) sharp_caustics: bool,
    pub(crate) delta_glass: bool,
    pub(crate) stratify_glass: bool,
    pub(crate) pixel_spread: f32,
    pub(crate) camera_background: Option<[f32; 3]>,
    pub(crate) camera_background_map: Option<crate::textures::LoadedMap>,
    camera_basis: Option<([f32; 3], [f32; 3], [f32; 3], f32, f32)>,
    pub(crate) raster_fog: Option<neoblender_ir::RasterFog>,
    pub(crate) raster_ambient: [f32; 3],
    pub(crate) raster_emission_visible: bool,
    pub(crate) raster_direct_rough: bool,
    pub(crate) volume_bounces: u32,
    pub(crate) fog_box: Option<neoblender_ir::FogBox>,
    pub(crate) fog_density: f32,
    pub(crate) fog_color: [f32; 3],
    pub(crate) fog_anisotropy: f32,
    _p: std::marker::PhantomData<&'a ()>,
}

/// All CPU traversal inputs for a render pass. Borrow the tables
/// together after lazy construction, before launching pixel workers.
struct CpuTrace<'a> {
    ctx: &'a Ctx<'a>,
    bvh: &'a Bvh4,
    tris: &'a [PackedTri],
    pairs: &'a crate::contact_pair::ContactPairs,
    shadow: Option<(&'a [PackedTri], &'a [MatInfo])>,
}

impl<'a> CpuTrace<'a> {
    fn new(ctx: &'a Ctx<'a>) -> Self {
        // The first contact-table query may build and reorder the BVH.
        // Only read its triangle slice and material lookup afterwards.
        let pairs = ctx.contact_pairs();
        Self {
            ctx,
            bvh: ctx.bvh4(),
            tris: ctx.cpu_tris(),
            pairs,
            shadow: ctx.shadow_materials(),
        }
    }

    /// Exact substrate/dielectric ordering, with zero-distance partner hits
    /// generated only at validated overlapping points.
    fn beauty_hit(&self, o: [f32; 3], d: [f32; 3], skip: u32, source: Option<u32>) -> Option<Hit> {
        let pairs = self.pairs;
        let tris = self.tris;
        if let Some(source) = source {
            if let Some((tri, u, v)) = crate::contact_pair::partner_at(tris, pairs, source, o) {
                if dot(tris[source as usize].geo_n, d) > 0. {
                    return Some(Hit { t: 0., u, v, tri });
                }
            }
        }
        let h = intersect(self.bvh, o, d, f32::INFINITY, skip)?;
        if pairs.flags[h.tri as usize] > 1.5
            && self.ctx.mats[tris[h.tri as usize].mat_idx as usize].m.transmission <= WEIGHT_CUTOFF
        {
            let t = &tris[h.tri as usize];
            let p = add(t.v0, add(scale(t.e1, h.u), scale(t.e2, h.v)));
            if let Some((tri, u, v)) = crate::contact_pair::partner_at(tris, pairs, h.tri, p) {
                if dot(d, tris[tri as usize].geo_n) > 0. {
                    return Some(Hit { t: h.t, u, v, tri });
                }
            }
        }
        Some(h)
    }
}

const CUDA_VISIBILITY_ERROR: &str = "CUDA does not support ray_visibility masks. Use CPU or Metal.";

/// Check the explicit GPU path before exporting a companion asset, evaluating
/// the timeline or opening an encoder. Auto can still fall back to the CPU.
pub fn validate_gpu_visibility(scene: &Scene, device: RenderDevice) -> Result<(), String> {
    check_gpu_visibility(scene, device, || {
        // Follow gpu_device_name's Metal-first selection on dual-backend builds.
        #[cfg(all(feature = "cuda", target_os = "macos"))]
        if crate::metal_pt::device_name().is_some() {
            return false;
        }
        #[cfg(feature = "cuda")]
        {
            crate::cuda_pt::device_name().is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    })
}

fn check_gpu_visibility(
    scene: &Scene,
    device: RenderDevice,
    cuda_selected: impl FnOnce() -> bool,
) -> Result<(), String> {
    // Native scene documents may already carry per-material masks. DSL
    // object and analytic light masks live in the visibility table instead.
    if device == RenderDevice::Gpu
        && (scene.ray_visibility.values().any(|v| !v.is_all()) || scene.materials.values().any(|m| m.ray_hidden != 0))
        && cuda_selected()
    {
        return Err(CUDA_VISIBILITY_ERROR.into());
    }
    Ok(())
}

impl Ctx<'_> {
    // The NVIDIA material and analytic light records currently have no ray
    // masks. Mesh emitters carry the same masks as their source materials.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn validate_cuda_visibility(&self) -> Result<(), String> {
        if self.mats.iter().any(|m| m.m.ray_hidden != 0) || self.lights.analytic.iter().any(|l| l.hidden != 0) {
            return Err(CUDA_VISIBILITY_ERROR.into());
        }
        Ok(())
    }

    fn contact_pairs(&self) -> &crate::contact_pair::ContactPairs {
        self.contacts.get_or_init(|| {
            // Contacts must use the BVH's final triangle order. With no
            // solid dielectric, skip both per-triangle partner lists.
            let bvh = self.cpu_tree();
            self.bvh4.get_or_init(|| bvh.wide());
            let solid = |mi: &MatInfo| mi.m.transmission > WEIGHT_CUTOFF && mi.m.thickness != Some(0.);
            if self.mats.iter().any(solid) {
                bvh.contacts(|i| solid(&self.mats[i as usize]))
            } else {
                Arc::new(crate::contact_pair::ContactPairs::none(bvh.tree().tris.len()))
            }
        })
    }

    #[inline]
    fn camera_radiance(&self, d: [f32; 3]) -> [f32; 3] {
        if let (Some(map), Some((fwd, right, up, hw, hh))) = (&self.camera_background_map, self.camera_basis) {
            let k = dot(d, fwd).max(1e-6);
            let v = map.sample([0.5 + 0.5 * dot(d, right) / (k * hw), 0.5 - 0.5 * dot(d, up) / (k * hh)]);
            [v[0], v[1], v[2]]
        } else {
            self.camera_background.unwrap_or_else(|| self.env.eval(d))
        }
    }

    #[inline]
    fn cpu_tree(&self) -> &crate::bvh::CpuBvh {
        self.cpu_bvh.get_or_init(|| Bvh::build(self.tris.clone()).into())
    }

    #[inline]
    fn bvh4(&self) -> &Bvh4 {
        self.bvh4.get_or_init(|| self.cpu_tree().wide())
    }

    #[inline]
    fn cpu_tris(&self) -> &[PackedTri] {
        self.cpu_bvh.get().map_or(&self.tris, |b| &b.tree().tris)
    }

    #[inline]
    fn shadow_materials(&self) -> Option<(&[PackedTri], &[MatInfo])> {
        (!self.lights.opaque_shadows).then(|| (self.cpu_tris(), self.mats.as_slice()))
    }
}

#[inline]
pub(crate) fn xform_point(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

#[inline]
fn xform_dir(m: &[[f32; 4]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Blender's auto texture space per object (`BKE_mesh_texspace_calc`): generated coordinates are
/// (co - centre) / (2 * size) + 0.5 with size = half the mesh bounds, zero sizes set to 1.
pub(crate) fn object_texspaces(scene: &Scene, obj_ids: &[String]) -> Vec<[f32; 6]> {
    // Only the unlinked Principled tangent reads these bounds.
    if !scene.materials.values().any(|m| m.anisotropic > 0.0) {
        return Vec::new();
    }
    let mut bounds = std::collections::HashMap::new();
    obj_ids
        .iter()
        .map(|id| {
            let Some(b) = scene.objects.get(id).and_then(|o| {
                // Compute the radial tangent origin in the same frame as the
                // point transformed by texture_inverse, once per shared mesh.
                let key = o.mesh_id.as_str();
                if let Some(b) = bounds.get(key) {
                    return Some(*b);
                }
                let mesh = scene.meshes.get(key)?;
                let b = mesh
                    .texture_space()
                    .map_or_else(|| mesh.aabb(), |f| mesh.transformed_aabb(f));
                bounds.insert(key, b);
                Some(b)
            }) else {
                return [0.0, 0.0, 0.0, 0.5, 0.5, 0.5];
            };
            let (lo, hi) = (b.min.to_array(), b.max.to_array());
            let mut t = [0.0f32; 6];
            for a in 0..3 {
                let mut size = (hi[a] - lo[a]) * 0.5;
                if size == 0.0 {
                    size = 1.0;
                } else if size.abs() < 1e-5 {
                    size = 1e-5f64.copysign(size);
                }
                t[a] = ((lo[a] + hi[a]) * 0.5) as f32;
                t[3 + a] = (0.5 / size) as f32;
            }
            t
        })
        .collect()
}

/// Tangent Cycles feeds an unlinked Principled `Tangent` (Geometry node / `primitive_tangent`):
/// radial about object Z in generated coordinates, normal-transformed to world, then made
/// perpendicular to the shading normal.
fn principled_tangent(ctx: &Ctx, obj_idx: u32, p: [f32; 3], n: [f32; 3]) -> Option<[f32; 3]> {
    let inv = ctx.obj_inv.get(obj_idx as usize)?;
    let tex = ctx.obj_tex.get(obj_idx as usize)?;
    let co = xform_point(inv, p);
    let g = [(co[0] - tex[0]) * tex[3], (co[1] - tex[1]) * tex[4]];
    let t_obj = [-g[1], g[0], 0.0];
    // object_normal_transform: inverse-transpose of the object matrix.
    let t = [
        inv[0][0] * t_obj[0] + inv[1][0] * t_obj[1] + inv[2][0] * t_obj[2],
        inv[0][1] * t_obj[0] + inv[1][1] * t_obj[1] + inv[2][1] * t_obj[2],
        inv[0][2] * t_obj[0] + inv[1][2] * t_obj[1] + inv[2][2] * t_obj[2],
    ];
    let c = cross(t, n);
    let l = len(c);
    if l <= 1e-12 {
        return None;
    }
    Some(cross(n, scale(c, 1.0 / l)))
}

/// Object-space texture graph shared by the raster preview and path tracer.
#[inline]
pub(crate) fn sample_procedural(
    mat: &Material,
    bump: Option<(f32, f32)>,
    inv: &[[f32; 4]; 3],
    p: [f32; 3],
    n: &mut [f32; 3],
    eps: f32,
    pitch: f32,
) -> ([f32; 3], f32) {
    let co = xform_point(inv, p);
    let hc = if let Some((strength, distance)) = bump {
        let (tt, bb) = make_frame(*n);
        let x = add(co, xform_dir(inv, scale(tt, eps)));
        let y = add(co, xform_dir(inv, scale(bb, eps)));
        let [hc, hx, hy] = crate::cycles_tex::heights_at(&mat.procedural, [co, x, y], pitch);
        let grad = add(scale(tt, (hx - hc) / eps), scale(bb, (hy - hc) / eps));
        let nb = normalize(sub(*n, scale(grad, distance)));
        *n = normalize(add(scale(nb, strength), scale(*n, 1.0 - strength)));
        hc
    } else {
        crate::cycles_tex::heights_at(&mat.procedural, [co], pitch)[0]
    };
    let ts = graph_from_fac(&mat.procedural, mat.base_color, mat.roughness, hc);
    (ts.albedo, ts.roughness)
}

#[inline]
fn procedural_shading(
    mi: &MatInfo,
    inv: &[[f32; 4]; 3],
    p: [f32; 3],
    n: &mut [f32; 3],
    eps: f32,
    bump_on: bool,
) -> ([f32; 3], f32) {
    sample_procedural(&mi.m, mi.bump.filter(|_| bump_on), inv, p, n, eps, 0.)
}

/// Captured bpy noise graph at a hit: returns the Principled roughness and applies the Bump
/// node to `n` like the procedural presets (Cycles bump: heights at P + filter_width * dP).
#[allow(clippy::too_many_arguments)]
fn noise_graph_shading(
    ctx: &Ctx,
    g: &neoblender_ir::NoiseGraph,
    obj_idx: u32,
    p: [f32; 3],
    n: &mut [f32; 3],
    path_len: f32,
    bump_on: bool,
    unlinked_rough: f32,
) -> f32 {
    let Some(inv) = ctx.obj_inv.get(obj_idx as usize) else {
        return unlinked_rough;
    };
    let co = xform_point(inv, p);
    let hc = if let (Some(b), true) = (g.bump, bump_on) {
        let eps = (b.filter_width * path_len * ctx.pixel_spread).max(1e-5);
        let (tt, bb) = make_frame(*n);
        let x = add(co, xform_dir(inv, scale(tt, eps)));
        let y = add(co, xform_dir(inv, scale(bb, eps)));
        let [hc, hx, hy] = crate::cycles_tex::graph_samples(g, [co, x, y]);
        let grad = add(scale(tt, (hx - hc) / eps), scale(bb, (hy - hc) / eps));
        let nb = normalize(sub(*n, scale(grad, b.distance)));
        let s = b.strength.max(0.0);
        *n = normalize(add(scale(nb, s), scale(*n, 1.0 - s)));
        hc
    } else {
        noise_graph_fac(g, co)
    };
    noise_graph_roughness(g, hc, unlinked_rough)
}

fn object_inverses(scene: &Scene, frame: &EvaluatedFrame, obj_ids: &[String]) -> Vec<[[f32; 4]; 3]> {
    let mapped = scene.meshes.values().any(|m| m.texture_space().is_some());
    obj_ids
        .iter()
        .map(|id| {
            let world = frame
                .object_world
                .get(id)
                .copied()
                .or_else(|| scene.objects.get(id).map(|o| o.transform.to_mat4()))
                .unwrap_or(neoblender_ir::Mat4::IDENTITY);
            let space = if mapped {
                scene
                    .objects
                    .get(id)
                    .and_then(|obj| scene.meshes.get(&obj.mesh_id))
                    .and_then(|mesh| mesh.texture_space())
            } else {
                None
            };
            crate::bvh::texture_inverse(&world, space)
        })
        .collect()
}

#[inline]
fn add_clamped(transport: Transport, l: &mut [f32; 3], c: [f32; 3], bounce_for_clamp: i32) -> [f32; 3] {
    if !(c[0].is_finite() && c[1].is_finite() && c[2].is_finite()) {
        return [0.; 3];
    }
    let c = transport.clamp(c, bounce_for_clamp);
    *l = add(*l, c);
    c
}

#[derive(Default)]
struct PathOut {
    sharp_caustics: bool,
    l: [f32; 3],
    albedo: [f32; 3],
    normal: [f32; 3],
}

/// Diagnostic path partition by the first non-transparent camera-visible
/// dielectric interaction. The reflection component includes the non-transmitting
/// surface lobes of mixed dielectric materials. Alpha passthrough does not set a
/// branch; a subsequent opaque hit or miss remains in Other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(usize)]
enum GlassBranch {
    #[default]
    Other = 0,
    Reflection = 1,
    Transmission = 2,
}

impl GlassBranch {
    fn at_hit(self, camera_ray: bool, glass: bool, transmitted: bool) -> Self {
        if camera_ray && glass {
            if transmitted {
                Self::Transmission
            } else {
                Self::Reflection
            }
        } else {
            self
        }
    }
}

#[derive(Default)]
struct GlassSplitSample {
    color: [[f32; 3]; 3],
    branch: GlassBranch,
    primary: volume::PrimarySample,
}

/// Keep the ordinary estimator unchanged. The const-specialized non-diagnostic
/// path does not accumulate any per-component data.
#[inline]
fn add_path_contribution<const SPLIT: bool>(
    transport: Transport,
    out: &mut PathOut,
    branch: GlassBranch,
    split: &mut GlassSplitSample,
    c: [f32; 3],
    bounce: i32,
) -> [f32; 3] {
    let bounce = if out.sharp_caustics && transport.directional == 0 {
        0
    } else {
        bounce
    };
    let rgb = add_clamped(transport, &mut out.l, c, bounce);
    if SPLIT {
        let layer = &mut split.color[branch as usize];
        *layer = add(*layer, rgb);
    }
    rgb
}

#[derive(Clone, Copy, Default)]
struct GlassSplitPixel {
    color: [[f32; 3]; 3],
    lum2: [f32; 3],
    albedo: [[f32; 3]; 3],
    normal: [[f32; 3]; 3],
    guide_n: [f32; 3],
}

impl GlassSplitPixel {
    fn add(&mut self, path: &PathOut, split: &GlassSplitSample) {
        for k in 0..3 {
            self.color[k] = add(self.color[k], split.color[k]);
            let l = dot(split.color[k], [0.2126, 0.7152, 0.0722]);
            self.lum2[k] += l * l;
        }
        // These guides are conditional on the continuation branch, not
        // on independently sampled first-interface direct lighting.
        let k = split.branch as usize;
        self.albedo[k] = add(self.albedo[k], path.albedo);
        self.normal[k] = add(self.normal[k], path.normal);
        self.guide_n[k] += 1.0;
    }

    fn finish(&mut self, spp: u32) {
        let inv = 1.0 / spp as f32;
        for k in 0..3 {
            self.color[k] = scale(self.color[k], inv);
            self.lum2[k] *= inv;
            let g = 1.0 / self.guide_n[k].max(1.0);
            self.albedo[k] = scale(self.albedo[k], g);
            self.normal[k] = scale(self.normal[k], g);
        }
    }
}

#[test]
fn glass_split_routes_first_interface_and_preserves_clamped_sum() {
    use GlassBranch::*;
    assert_eq!(Other.at_hit(true, true, false), Reflection);
    assert_eq!(Other.at_hit(true, true, true), Transmission);
    assert_eq!(Other.at_hit(true, false, true), Other);
    assert_eq!(Transmission.at_hit(false, true, false), Transmission);
    assert_eq!(Reflection.at_hit(false, true, true), Reflection);
    let mut out = PathOut {
        sharp_caustics: false,
        l: [0.0; 3],
        albedo: [0.0; 3],
        normal: [0.0; 3],
    };
    let mut split = GlassSplitSample::default();
    add_path_contribution::<true>(Transport::default(), &mut out, Other, &mut split, [1.0, 2.0, 3.0], 0);
    add_path_contribution::<true>(
        Transport::default(),
        &mut out,
        Reflection,
        &mut split,
        [20.0, 30.0, 40.0],
        2,
    );
    add_path_contribution::<true>(
        Transport::default(),
        &mut out,
        Transmission,
        &mut split,
        [0.5, 1.0, 0.0],
        1,
    );
    let sum = add(add(split.color[0], split.color[1]), split.color[2]);
    for k in 0..3 {
        assert!((sum[k] - out.l[k]).abs() < 1e-6);
    }
    let mut px = GlassSplitPixel::default();
    split.branch = Transmission;
    px.add(&out, &split);
    px.finish(1);
    assert_eq!(px.color, split.color);
    assert_eq!(px.guide_n, [0.0, 0.0, 1.0]);
}

#[cfg(test)]
mod infinity_test;
#[cfg(test)]
mod replay_test;
mod volume;
#[cfg(target_os = "macos")]
pub(crate) use volume::pilot_samples as volume_pilot_samples;
#[cfg(test)]
mod volume_branch;
#[cfg(test)]
mod volume_probe;

/// Evaluate equiangular sampling PDF on `[0, t_geo]` for a light centered at `lp`.
#[inline]
fn vol_eq_pdf(o: [f32; 3], d: [f32; 3], t_geo: f32, lp: [f32; 3], t: f32) -> f32 {
    let to_l = sub(lp, o);
    let delta = dot(to_l, d);
    let d_sq = (dot(to_l, to_l) - delta * delta).max(1e-8);
    let big_d = d_sq.sqrt();
    let ta = (-delta).atan2(big_d);
    let tb = if t_geo.is_finite() {
        (t_geo - delta).atan2(big_d)
    } else {
        std::f32::consts::FRAC_PI_2
    };
    let dt = tb - ta;
    if dt <= 1e-6 {
        return 0.0;
    }
    let dist_sq = d_sq + (t - delta) * (t - delta);
    big_d / (dt * dist_sq)
}

// Extinction is per *scene unit*. A fixed threshold changes a non-empty
// infinite medium into vacuum when a metre scene is expressed in mm.
#[inline]
fn has_extinction(sigma: [f32; 3]) -> bool {
    maxc(sigma) > 0.0
}

#[test]
fn physics_mist_is_unit_independent() {
    assert!(!has_extinction([0.; 3]));
    for k in [1.0, 0.01, 0.001] {
        let sigma = scale([0., 0.8, 1.], 0.0005 * k);
        assert!(has_extinction(sigma));
        assert_eq!(fog_transmittance(sigma, f32::INFINITY), [1., 0., 0.]);
        let tr = fog_transmittance(sigma, 2000. / k);
        assert!((tr[2] - (-1.0f32).exp()).abs() < 1e-6);
    }
}

// Beer-Lambert at infinity is a channel-wise limit. Avoid 0 * infinity.
#[inline]
fn fog_transmittance(sigma: [f32; 3], distance: f32) -> [f32; 3] {
    if distance.is_finite() {
        sigma.map(|s| (-s * distance).exp())
    } else {
        sigma.map(|s| if s == 0.0 { 1.0 } else { 0.0 })
    }
}

#[test]
fn physics_fog_infinite_clear_channel() {
    let sigma = [0., 0.5, 1.];
    assert_eq!(fog_transmittance(sigma, f32::INFINITY), [1., 0., 0.]);
    let d = [0., 0., 1.];
    assert_eq!(volume::transmit(None, sigma, [0.; 3], d, f32::INFINITY), [1., 0., 0.]);
    let (weight, scatter) = volume::flight([1.; 3], None, sigma, [0.; 3], d, f32::INFINITY, 0., [0.1; 4], &mut None);
    assert_eq!(weight, [3., 0., 0.]); // Escape sampled in just one channel out of three.
    assert!(scatter.is_none());
    assert_eq!(fog_transmittance(sigma, 2.), [1., (-1.0f32).exp(), (-2.0f32).exp()]);
}

/// Sample a single-scattering distance along `(o, d)` in `[0, t_geo]` using a 50/50 mixture of
/// truncated exponential and equiangular sampling toward finite analytic lights.
/// Cycles `ShaderNodeVolumeScatter` has `sigma_s = sigma_t = fog_color * fog_density` (RGB).
/// Returns `Some((t, weight_rgb))` where `weight_rgb = sigma_t * exp(-sigma_t * t) / pdf(t)`.
#[inline]
fn sample_vol_distance(ctx: &Ctx, o: [f32; 3], d: [f32; 3], t_geo: f32, u0: f32, u1: f32) -> Option<(f32, [f32; 3])> {
    let sigma_t = scale(ctx.fog_color, ctx.fog_density);
    if let Some(b) = &ctx.fog_box {
        let (near, far) = volume::segment(b, o, d, t_geo)?;
        let t = near + u1 * (far - near);
        let s = volume::source(b, sigma_t, add(o, scale(d, t)));
        let tr = volume::transmit(Some(b), sigma_t, o, d, t);
        return Some((t, scale(mul(s, tr), far - near)));
    }
    let d_guide = avg(sigma_t);
    if d_guide <= 0.0 {
        return None;
    }
    let tr_guide = if t_geo.is_finite() {
        (-d_guide * t_geo).exp()
    } else {
        0.0
    };
    let c_exp = 1.0 - tr_guide;
    if c_exp <= 1e-7 {
        return None;
    }
    // Count finite analytic lights (Rect / Point / Spot) for equiangular sampling.
    let mut n_fin = 0usize;
    for l in &ctx.lights.analytic {
        if matches!(l.shape, LightShape::Rect { .. } | LightShape::Point { .. }) {
            n_fin += 1;
        }
    }
    let t_cap = if t_geo.is_finite() { t_geo * (1.0 - 1e-5) } else { 1e9 };
    let t = if n_fin == 0 || u0 < 0.5 {
        let ts = -((1.0 - u1 * c_exp).max(1e-7).ln()) / d_guide;
        ts.clamp(1e-6_f32.min(t_cap), t_cap)
    } else {
        let pick = (((u0 - 0.5) * 2.0) * n_fin as f32).min((n_fin - 1) as f32) as usize;
        let mut idx = 0usize;
        let mut lp = [0.0f32; 3];
        for l in &ctx.lights.analytic {
            match l.shape {
                LightShape::Rect { c, .. } => {
                    if idx == pick {
                        lp = c;
                        break;
                    }
                    idx += 1;
                }
                LightShape::Point { p, .. } => {
                    if idx == pick {
                        lp = p;
                        break;
                    }
                    idx += 1;
                }
                LightShape::Sun { .. } => {}
            }
        }
        let to_l = sub(lp, o);
        let delta = dot(to_l, d);
        let d_sq = (dot(to_l, to_l) - delta * delta).max(1e-8);
        let big_d = d_sq.sqrt();
        let ta = (-delta).atan2(big_d);
        let tb = if t_geo.is_finite() {
            (t_geo - delta).atan2(big_d)
        } else {
            std::f32::consts::FRAC_PI_2
        };
        let ts = delta + big_d * (ta + u1 * (tb - ta)).tan();
        ts.clamp(1e-6_f32.min(t_cap), t_cap)
    };
    let p_exp = d_guide * (-d_guide * t).exp() / c_exp;
    let pdf_t = if n_fin == 0 {
        p_exp
    } else {
        let mut eq_sum = 0.0f32;
        for l in &ctx.lights.analytic {
            match l.shape {
                LightShape::Rect { c, .. } => eq_sum += vol_eq_pdf(o, d, t_geo, c, t),
                LightShape::Point { p, .. } => eq_sum += vol_eq_pdf(o, d, t_geo, p, t),
                LightShape::Sun { .. } => {}
            }
        }
        0.5 * p_exp + 0.5 * (eq_sum / n_fin as f32)
    };
    if !(pdf_t > 1e-12) {
        return None;
    }
    let tr_v = volume::transmit(None, sigma_t, o, d, t);
    Some((t, scale(mul(sigma_t, tr_v), 1.0 / pdf_t)))
}

// Follow ideal (zero microfacet roughness) guide rays independently of noisy
// radiance paths. Deterministic alpha and Fresnel branches retain coherent
// contours. No light sampling, Russian roulette, or indirect glossy blur.
fn specular_guide(ctx: &Ctx, o0: [f32; 3], d0: [f32; 3], first: Option<Hit>) -> ([f32; 3], [f32; 3]) {
    use neoblender_ir::RayVisibility;

    struct Branch {
        o: [f32; 3],
        d: [f32; 3],
        tp: [f32; 3],
        skip: u32,
        contact: Option<u32>,
        step: u32,
        ray: u32,
        path_len: f32,
    }
    let mut alb = [0.0f32; 3];
    let mut nsum = [0.0f32; 3];
    let mut stack: Vec<Branch> = Vec::with_capacity(6);
    let mut o = o0;
    let mut d = d0;
    let mut tp = [1.0f32; 3];
    let mut skip = u32::MAX;
    let mut contact: Option<u32> = None;
    let mut step = 0u32;
    let mut ray = RayVisibility::CAMERA;
    let mut path_len = 0.;
    let mut hit = first;
    let mut have_hit = true;
    let mut budget = 0u32;
    let trace = CpuTrace::new(ctx);

    while budget < 32 {
        budget += 1;
        if !have_hit {
            hit = trace.beauty_hit(o, d, skip, contact.take());
            have_hit = true;
        }
        let mut pop = false;
        let t_geo = hit.as_ref().map(|h| h.t).unwrap_or(f32::INFINITY);
        if ray != RayVisibility::CAMERA {
            let mut t_lt = t_geo;
            let mut hit_le: Option<[f32; 3]> = None;
            for l in ctx.lights.analytic.iter().filter(|l| l.hidden & ray == 0) {
                if let LightShape::Rect { c, u, v, lu, lv, n } = &l.shape {
                    if let Some(tl) = rect_intersect(o, d, *c, *u, *v, *lu, *lv, *n) {
                        if tl < t_lt {
                            t_lt = tl;
                            hit_le = Some(l.le);
                        }
                    }
                } else if let Some(hit) = round_light_hit(l, o, d, o, t_lt) {
                    t_lt = hit.dist;
                    hit_le = Some(hit.le);
                }
            }
            if let Some(le) = hit_le {
                alb = add(alb, mul(tp, le.map(|v| v.min(4.0))));
                pop = true;
            }
        }
        if !pop && (hit.is_none() || step >= 12) {
            let le = if ray == RayVisibility::CAMERA {
                ctx.camera_radiance(d)
            } else {
                ctx.env.eval(d)
            };
            alb = add(alb, mul(tp, le.map(|v| v.min(4.0))));
            pop = true;
        }
        if !pop {
            let h = hit.as_ref().unwrap();
            let tri = &trace.tris[h.tri as usize];
            let mi = &ctx.mats[tri.mat_idx as usize];
            let contact_flag = trace.pairs.flags[h.tri as usize];
            let p = if contact_flag > 1.5 {
                add(tri.v0, add(scale(tri.e1, h.u), scale(tri.e2, h.v)))
            } else {
                add(o, scale(d, h.t))
            };
            path_len += h.t;
            // Null events preserve the incoming ray type even after a
            // sheet or a cutout has advanced the origin and path length.
            let a_pass = if mi.m.ray_hidden & ray != 0 {
                1.
            } else {
                mi.alpha_pass(tri, Some([h.u, h.v])).clamp(0.0, 1.0)
            };
            let a_surf = 1.0 - a_pass;
            if a_pass > 1e-4 {
                let pass_tp = scale(tp, a_pass);
                let pass_contact = (contact_flag > 1.5).then_some(h.tri);
                if a_surf <= 1e-4 {
                    o = p;
                    skip = h.tri;
                    contact = pass_contact;
                    step += 1;
                    have_hit = false;
                    continue;
                }
                if maxc(pass_tp) >= 0.02 && stack.len() < 6 {
                    stack.push(Branch {
                        o: p,
                        d,
                        tp: pass_tp,
                        skip: h.tri,
                        contact: pass_contact,
                        step: step + 1,
                        ray,
                        path_len,
                    });
                }
                tp = scale(tp, a_surf);
            }
            if maxc(tp) < 0.015 {
                pop = true;
            } else {
                let wi = neg(d);
                let backfacing = dot(tri.geo_n, wi) < 0.0;
                let ng = if backfacing { neg(tri.geo_n) } else { tri.geo_n };
                let mut n = tri.interpolate_normal(h.u, h.v);
                let (base, rough) = if mi.has_proc {
                    procedural_shading(
                        mi,
                        &ctx.obj_inv[tri.obj_idx as usize],
                        p,
                        &mut n,
                        (0.1 * path_len * ctx.pixel_spread).max(1e-5),
                        true,
                    )
                } else if let Some(g) = &mi.m.graph {
                    let r = noise_graph_shading(ctx, g, tri.obj_idx, p, &mut n, path_len, true, mi.m.roughness);
                    (mi.m.base_color, r)
                } else {
                    (mi.m.base_color, mi.m.roughness)
                };
                let surf = mi.surface(tri, h.u, h.v, base, rough, n);
                n = surf.normal;
                if backfacing {
                    n = neg(n);
                }
                let tangent = (mi.m.anisotropic > 0.0)
                    .then(|| principled_tangent(ctx, tri.obj_idx, p, n))
                    .flatten();
                let cl = build_closure_for_ray(
                    ctx.transport.directional != 0,
                    3,
                    mi,
                    surf.base,
                    surf.rough,
                    surf.metallic,
                    surf.emission,
                    n,
                    ng,
                    wi,
                    backfacing,
                    0.0,
                    tangent,
                );
                let mut diff_alb = [0.0; 3];
                let mut spec_alb = [0.0; 3];
                let mut lnsum = [0.0; 3];
                let mut spec_w = 0.0;
                let mut glass_lobe = None;
                let mut spec_lobe = None;
                for l in &cl.lobes {
                    if is_delta_guide(l) {
                        spec_alb = add(spec_alb, l.albedo);
                        spec_w += l.sw;
                        if l.kind == LobeKind::Glass {
                            glass_lobe = Some(l);
                        } else if spec_lobe.is_none() {
                            spec_lobe = Some(l);
                        }
                    } else {
                        diff_alb = add(diff_alb, l.albedo);
                    }
                    lnsum = add(lnsum, scale(l.n, l.sw));
                }
                if spec_w <= 0.0 || spec_w < 0.75 * cl.sw_sum || maxc(cl.emission) > 0.0 {
                    let hit_alb = add(diff_alb, cl.emission).map(|v| v.min(4.0));
                    alb = add(alb, mul(tp, hit_alb));
                    let hn = normalize(if dot(lnsum, lnsum) > 0.0 { lnsum } else { n });
                    nsum = add(nsum, scale(hn, avg(tp)));
                    pop = true;
                } else {
                    let l = glass_lobe.or(spec_lobe).expect("positive delta lobe");
                    let ci = dot(wi, l.n).max(0.0);
                    let refl = sub(scale(l.n, 2.0 * ci), wi);
                    let use_exact = (mi.m.transmission > WEIGHT_CUTOFF && contact_flag > 0.5) || contact_flag > 1.5;
                    let next_tp = mul(tp, spec_alb);
                    if l.kind == LobeKind::Glass {
                        let (fr, ct) = fresnel_dielectric(ci, l.eta);
                        let pr = fr / (fr + (1.0 - fr) * avg(l.tint_t)).max(1e-12);
                        let refr_dir = if ct > 0.0 {
                            let inv = 1.0 / l.eta;
                            let rr = normalize(sub(scale(l.n, ci * inv - ct), scale(wi, inv)));
                            (dot(ng, rr) < 0.0).then_some(rr)
                        } else {
                            None
                        };
                        if let Some(refr) = refr_dir {
                            let r_tp = scale(next_tp, pr);
                            let t_tp = scale(next_tp, 1.0 - pr);
                            if maxc(r_tp) >= 0.01 && stack.len() < 6 {
                                stack.push(Branch {
                                    o: if use_exact { p } else { offset_origin(p, ng, refl) },
                                    d: refl,
                                    tp: r_tp,
                                    skip: if use_exact { h.tri } else { u32::MAX },
                                    contact: use_exact.then_some(h.tri),
                                    step: step + 1,
                                    ray: RayVisibility::GLOSSY,
                                    path_len,
                                });
                            }
                            if maxc(t_tp) >= 0.015 {
                                o = if use_exact { p } else { offset_origin(p, ng, refr) };
                                d = refr;
                                ray = RayVisibility::TRANSMISSION;
                                tp = t_tp;
                                skip = if use_exact { h.tri } else { u32::MAX };
                                contact = use_exact.then_some(h.tri);
                                step += 1;
                                have_hit = false;
                                continue;
                            }
                            pop = true;
                        } else if maxc(next_tp) >= 0.015 {
                            o = if use_exact { p } else { offset_origin(p, ng, refl) };
                            d = refl;
                            ray = RayVisibility::GLOSSY;
                            tp = next_tp;
                            skip = if use_exact { h.tri } else { u32::MAX };
                            contact = use_exact.then_some(h.tri);
                            step += 1;
                            have_hit = false;
                            continue;
                        } else {
                            pop = true;
                        }
                    } else if maxc(next_tp) >= 0.015 {
                        o = if use_exact { p } else { offset_origin(p, ng, refl) };
                        d = refl;
                        ray = RayVisibility::GLOSSY;
                        tp = next_tp;
                        skip = if use_exact { h.tri } else { u32::MAX };
                        contact = use_exact.then_some(h.tri);
                        step += 1;
                        have_hit = false;
                        continue;
                    } else {
                        pop = true;
                    }
                }
            }
        }
        if pop {
            if let Some(b) = stack.pop() {
                o = b.o;
                d = b.d;
                tp = b.tp;
                skip = b.skip;
                contact = b.contact;
                step = b.step;
                ray = b.ray;
                path_len = b.path_len;
                have_hit = false;
            } else {
                break;
            }
        }
    }
    let nrm = if dot(nsum, nsum) > 1e-12 {
        normalize(nsum)
    } else {
        [0.0; 3]
    };
    (alb, nrm)
}

#[cfg(test)]
mod guide_tests {
    use super::*;

    #[test]
    fn cuda_rejects_camera_and_light_masks_before_upload() {
        let validate = |visibility: &str| {
            let mut session = neoblender_dsl::SceneSession::new();
            let source = format!(
                r#"cover=box(1,1,1)
light_area("key",pos=(0,-3,3),target=(0,0,0),size=(1,1),energy=50)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
{visibility}
"#
            );
            session.eval_script(&source, true).unwrap();
            let scene = &session.scene;
            let frame = neoblender_kernel::evaluate_frame(scene, 0.);
            let (ctx, ..) = prepare_still(scene, &frame, &PathTraceOptions::default(), false, false, |_, _| {});
            let upload = ctx.validate_cuda_visibility();
            assert_eq!(check_gpu_visibility(scene, RenderDevice::Gpu, || true), upload);
            check_gpu_visibility(scene, RenderDevice::Gpu, || false).unwrap();
            for device in [RenderDevice::Auto, RenderDevice::Cpu] {
                check_gpu_visibility(scene, device, || panic!("unexpected GPU probe")).unwrap();
            }
            upload
        };
        validate("").unwrap();
        validate(r#"ray_visibility("cover",camera=true)"#).unwrap();
        for mask in [
            r#"ray_visibility("cover",camera=false)"#,
            r#"ray_visibility("cover",shadow=false)"#,
            r#"ray_visibility("key",glossy=false)"#,
        ] {
            assert!(validate(mask).unwrap_err().contains("ray_visibility"));
        }

        let mut scene = Scene::default();
        scene.ray_visibility.insert("cover".into(), Default::default());
        check_gpu_visibility(&scene, RenderDevice::Gpu, || panic!("all rays visible")).unwrap();
        scene.materials.entry("cover".into()).or_default().ray_hidden = neoblender_ir::RayVisibility::SHADOW;
        assert_eq!(
            check_gpu_visibility(&scene, RenderDevice::Gpu, || true).unwrap_err(),
            CUDA_VISIBILITY_ERROR
        );
    }

    #[test]
    fn isolated_surfaces_need_no_cpu_partner_lists() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script("a = sphere(0.4, segs=12, rings=6) | mat(\"studio_clay\")", true)
            .unwrap();
        let scene = &mut session.scene;
        let id = scene.objects["a"].material_id.clone();
        for (transmission, thickness) in [(0., None), (1., Some(0.)), (1., None)] {
            let m = scene.materials.get_mut(&id).unwrap();
            m.transmission = transmission;
            m.thickness = thickness;
            let preview = Progressive::new(scene, &EvaluatedFrame::default(), 3);
            let pairs = preview.ctx.contact_pairs();
            assert!(preview.ctx.bvh4.get().is_some());
            assert!(preview.triangles() > 0);
            assert_eq!(pairs.flags, vec![0.; preview.triangles()]);
            assert!(pairs.partners.is_empty());
            assert!(pairs.near_partners.is_empty());
        }
    }

    #[test]
    fn mesh_emitter_uses_alpha_coverage_once() {
        let mut scene = Scene::new();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        scene.environment.strength = 0.;
        let env = cached_env_map(&scene.environment);
        let tri = PackedTri {
            v0: [-1., -1., 2.],
            e1: [2., 0., 0.],
            e2: [1., 2., 0.],
            n0: [0., 0., 1.],
            n1: [0., 0., 1.],
            n2: [0., 0., 1.],
            geo_n: [0., 0., 1.],
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx: 0,
            obj_idx: 0,
        };
        let dark = MatInfo::load(Material::default(), &mut TextureLoader::default());
        let lights = build_lights(&scene, &[tri; 8], 2., &[dark], &env);
        assert!(lights.mesh.is_empty());
        assert_eq!(lights.tri_to_mesh, vec![u32::MAX; 8]);
        let emission = [8., 4., 2.];
        for alpha in [1., 0.25, 0.] {
            let emitter = MatInfo {
                m: Material {
                    alpha,
                    emission,
                    emission_strength: 1.,
                    ..Material::default()
                },
                emission,
                transparency: 1. - alpha,
                maps: None,
                bump: None,
                has_proc: false,
            };
            let mats = [emitter];
            let lights = build_lights(&scene, &[tri], 2., &mats, &env);
            if alpha == 0. {
                assert!(lights.mesh_entry.is_none());
                assert_eq!(lights.tri_to_mesh[0], u32::MAX);
                continue;
            }
            // CPU and Metal consume the same light table. On a hit the
            // surviving opaque branch retains its full radiance.
            assert_eq!(lights.mesh[0].le, scale(emission, alpha));
            let hit = mats[0].surface(&tri, 0.2, 0.3, [0.; 3], 0., tri.geo_n);
            assert_eq!(hit.emission, emission);
        }
    }

    #[test]
    fn a_fully_masked_lamp_cannot_illuminate_a_wall() {
        let render = |mask| {
            let mut session = neoblender_dsl::SceneSession::new();
            session
                .scene
                .images
                .insert("mask", 1, 1, vec![0, mask, 0, 255])
                .unwrap();
            session
                .eval_script(
                    r#"
env("solid",color=#000000,strength=0)
wall = box(10,.1,10) | mat("matte_white")
lamp = box(1,.02,1) | move(0,-1,0) | mat("emissive_cyan",emission_strength=12,alpha_map="mask",alpha_mode="mask")
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
"#,
                    true,
                )
                .unwrap();
            let scene = &session.scene;
            let frame = neoblender_kernel::evaluate_frame(scene, 0.);
            let opts = PathTraceOptions {
                width: 32,
                height: 24,
                device: RenderDevice::Cpu,
                samples: 4,
                denoise: false,
                ..Default::default()
            };
            crate::render_hdr_grouped(scene, &frame, &opts, &Default::default())
                .unwrap()
                .raw
        };
        assert!(render(255).iter().any(|&p| maxc(p) > 0.));
        assert!(render(0).iter().all(|&p| p == [0.; 3]));
    }

    #[test]
    fn mesh_emitter_map_matches_hits_and_preserves_pdf_support() {
        let mut scene = Scene::new();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        scene.environment.strength = 0.;
        let env = cached_env_map(&scene.environment);
        let tri = PackedTri {
            v0: [0., 0., 1.],
            e1: [1., 0., 0.],
            e2: [0., 1., 0.],
            n0: [0., 0., 1.],
            n1: [0., 0., 1.],
            n2: [0., 0., 1.],
            geo_n: [0., 0., 1.],
            uv0: [0., 0.],
            uv1: [1., 0.],
            uv2: [0., 1.],
            extra_uv: [[0.; 2]; 3],
            mat_idx: 0,
            obj_idx: 0,
        };
        let mut maps = TextureLoader::default().maps(&neoblender_ir::MaterialMaps::default());
        maps.emission = Some(crate::textures::LoadedMap {
            spec: neoblender_ir::ImageMap {
                path: String::new(),
                transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                wrap_s: 1001,
                wrap_t: 1001,
                flip_y: false,
                srgb: false,
                channel: 0,
                uv_set: 0,
                nearest: true,
            },
            image: std::sync::Arc::new(crate::textures::Image {
                width: 2,
                height: 1,
                rgba: vec![0, 0, 0, 255, 255, 0, 255, 255],
            }),
        });
        let mut mats = [MatInfo {
            m: Material::default(),
            emission: [8., 4., 2.],
            transparency: 0.,
            maps: Some(maps),
            bump: None,
            has_proc: false,
        }];
        let lights = build_light_table(&scene, &[tri], 2., &mats, &env, true);
        assert_eq!(lights.mesh.len(), 1);
        assert_eq!(lights.mesh[0].pm, 1.);
        for (u, expected) in [(0.25, [0.; 3]), (0.75, [8., 0., 2.])] {
            let sample = sample_light(&lights, &env, &[tri], &mats, [0.; 3], [0.5, u, 0.125, 0.5]).unwrap();
            let hit = mats[0].surface(&tri, u, 0.125, [0.; 3], 0., tri.geo_n);
            assert_eq!(sample.le, expected);
            assert_eq!(sample.le, hit.emission);
            assert!((sample.pdf - 2. * sample.dist.powi(2) / sample.dir[2]).abs() < 1e-5);
        }
        assert!(build_lights(&scene, &[tri], 2., &mats, &env).mesh.is_empty());
        assert!(lights.opaque_shadows);
        mats[0].maps.as_mut().unwrap().alpha_test = 0.5;
        let masked = build_light_table(&scene, &[tri], 2., &mats, &env, true);
        assert!(masked.mesh.is_empty());
        assert!(!masked.opaque_shadows);

        // A constant emitter with a separate opacity map is sampled
        // directly. Check both texels and scalar alpha under blending.
        let maps = mats[0].maps.as_mut().unwrap();
        maps.base = maps.emission.take();
        maps.base.as_mut().unwrap().image = std::sync::Arc::new(crate::textures::Image {
            width: 2,
            height: 1,
            rgba: vec![255, 255, 255, 0, 255, 255, 255, 255],
        });
        maps.alpha_test = 0.;
        maps.transparent = true;
        mats[0].m.alpha = 0.25;
        mats[0].transparency = 0.75;
        let blend = build_light_table(&scene, &[tri], 2., &mats, &env, true);
        for (u, expected) in [(0.25, [0.; 3]), (0.75, [2., 1., 0.5])] {
            let sample = sample_light(&blend, &env, &[tri], &mats, [0.; 3], [0.5, u, 0.125, 0.5]).unwrap();
            assert_eq!(sample.le, expected);
        }
    }

    #[test]
    fn opaque_shadow_shortcut_preserves_endpoints_and_skips() {
        let tri = |z| PackedTri {
            v0: [-1., -1., z],
            e1: [2., 0., 0.],
            e2: [1., 2., 0.],
            ..Default::default()
        };
        let bvh = Bvh::build(vec![tri(0.), tri(1.)]);
        let wide = Bvh4::from_bvh(&bvh);
        let glass = Material {
            alpha: 1.,
            ..Material::preset("glass")
        };
        let mut mats = [MatInfo::load(glass, &mut TextureLoader::default())];
        let scene = Scene::new();
        let env = cached_env_map(&scene.environment);
        let opaque = |m: &[MatInfo]| build_lights(&scene, &bvh.tris, 2., m, &env).opaque_shadows;
        assert!(opaque(&mats));
        let dir = [-0., 0., 1.];
        for start in [0., -1e-6, -1e-5, -1.] {
            for limit in [0.5, 1., 2.] {
                for (skip, skip2) in [(u32::MAX, u32::MAX), (1, 0), (0, 1), (u32::MAX, 1), (1, u32::MAX)] {
                    let vis = |materials| shadow(&wide, materials, [0., 0., start], dir, limit, skip, skip2, 0, 0);
                    assert_eq!(vis(None), vis(Some((&bvh.tris, &mats))));
                }
            }
        }
        mats[0].m.ray_hidden = neoblender_ir::RayVisibility::SHADOW;
        assert!(!opaque(&mats));
        let through = |m: &[MatInfo]| {
            shadow(
                &wide,
                Some((&bvh.tris, m)),
                [0., 0., -1.],
                dir,
                3.,
                u32::MAX,
                u32::MAX,
                0,
                0,
            )
        };
        assert_eq!(
            through(&mats),
            1.,
            "shadow-hidden surfaces cannot exhaust a zero budget"
        );
        mats[0].m.ray_hidden = 0;
        mats[0].transparency = 1.;
        assert_eq!(through(&mats), 0., "visible null surfaces still count");
        mats[0].transparency = 0.001;
        assert!(!opaque(&mats));
    }

    #[test]
    fn shadow_inherits_transparent_bounce_budget() {
        let make_tri = |z| PackedTri {
            v0: [-1., -1., z],
            e1: [2., 0., 0.],
            e2: [1., 2., 0.],
            n0: [0., 0., 1.],
            n1: [0., 0., 1.],
            n2: [0., 0., 1.],
            geo_n: [0., 0., 1.],
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx: 0,
            obj_idx: 0,
        };
        let bvh = Bvh::build(vec![make_tri(1.), make_tri(2.)]);
        let bvh4 = Bvh4::from_bvh(&bvh);
        let mats = [MatInfo {
            m: Material::preset("glass"),
            transparency: 0.75,
            emission: [0.; 3],
            bump: None,
            maps: None,
            has_proc: false,
        }];
        let visibility = |prior, distance| {
            shadow(
                &bvh4,
                Some((&bvh.tris, &mats)),
                [0.; 3],
                [0., 0., 1.],
                distance,
                u32::MAX,
                u32::MAX,
                prior,
                MAX_TRANSPARENT,
            )
        };
        assert_eq!(visibility(0, 3.), 0.75 * 0.75);
        assert_eq!(visibility(MAX_TRANSPARENT - 2, 3.), 0.75 * 0.75);
        assert_eq!(visibility(MAX_TRANSPARENT - 1, 3.), 0.);
        assert_eq!(visibility(MAX_TRANSPARENT, 0.5), 1.);
        assert_eq!(visibility(MAX_TRANSPARENT, 1.5), 0.);
    }

    // A completely null sheet does not change a BSDF-to-light path density.
    // Place it between the receiving surface and the emitter, not the camera.
    #[test]
    fn null_sheet_preserves_area_light_mis() {
        let tri = |z, mat_idx| PackedTri {
            v0: [-100., -100., z],
            e1: [200., 0., 0.],
            e2: [100., 200., 0.],
            n0: [0., 0., 1.],
            n1: [0., 0., 1.],
            n2: [0., 0., 1.],
            geo_n: [0., 0., 1.],
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx,
            obj_idx: 0,
        };
        let render = |with_sheet| {
            let mut scene = neoblender_ir::Scene::new();
            scene.environment.preset = neoblender_ir::EnvPreset::Solid;
            scene.environment.strength = 0.;
            scene.lights.push(neoblender_ir::Light {
                id: "area".into(),
                kind: neoblender_ir::LightKind::Area {
                    position: [0., 0., 2.],
                    target: [0., 0., 0.],
                    size: [2., 2.],
                },
                color: [1.; 3],
                energy: 2.,
            });
            let mut recv = Material::preset("studio_clay");
            recv.base_color = [0.7; 3];
            recv.roughness = 0.8;
            let mut null = Material::preset("glass");
            null.alpha = 0.;
            let mat = |m, transparency| MatInfo {
                m,
                transparency,
                emission: [0.; 3],
                bump: None,
                maps: None,
                has_proc: false,
            };
            let mats = vec![mat(recv, 0.), mat(null, 1.)];
            let mut tris = vec![tri(0., 0)];
            if with_sheet {
                tris.push(tri(1.5, 1));
            }
            let bvh = Bvh::build(tris);
            let env = cached_env_map(&scene.environment);
            let lights = build_lights(&scene, &bvh.tris, 2., &mats, &env);
            let ctx = Ctx {
                tris: Vec::new(),
                cpu_bvh: OnceLock::from(crate::bvh::CpuBvh::from(bvh)),
                bvh4: OnceLock::new(),
                contacts: OnceLock::new(),
                mats,
                obj_inv: Vec::new(),
                obj_tex: Vec::new(),
                env,
                lights,
                transport: Transport::resolve(&Scene::default()),
                max_bounce: 4,
                delta_glass: false,
                stratify_glass: false,
                sharp_caustics: false,
                pixel_spread: 0.001,
                camera_background: None,
                camera_background_map: None,
                camera_basis: None,
                raster_fog: None,
                raster_ambient: [0.; 3],
                raster_emission_visible: false,
                raster_direct_rough: false,
                volume_bounces: 0,
                fog_box: None,
                fog_density: 0.,
                fog_color: [0.; 3],
                fog_anisotropy: 0.,
                _p: std::marker::PhantomData,
            };
            let mut sum = 0.0f64;
            for si in 0..8192 {
                let mut sample = Sampler::new(0, 0, 0x2dc842a9, si);
                let mut split = GlassSplitSample::default();
                sum += trace_path::<false>(
                    &CpuTrace::new(&ctx),
                    [0., 0., 0.5],
                    [0., 0., -1.],
                    &mut sample,
                    &mut split,
                    CpuGuideMode::Off,
                )
                .l[0] as f64;
            }
            sum / 8192.
        };
        let clear = render(false);
        let with_sheet = render(true);
        assert!(clear > 0.);
        assert!((with_sheet / clear - 1.).abs() < 0.002, "{clear} vs {with_sheet}");
    }

    // Oblique rays distinguish the true refracted and reflected target from
    // straight-through background. The red rough-metal target must terminate
    // the guide at roughness 0.12; the old alpha threshold passed through it.
    #[test]
    fn ideal_samples_are_coherent_and_only_for_standard_guides() {
        let mut mats = [MatInfo {
            m: Material {
                transmission: 1.,
                roughness: 0.01,
                ..Material::default()
            },
            emission: [0.; 3],
            transparency: 0.,
            bump: None,
            has_proc: false,
            maps: None,
        }];
        for mode in [CpuGuideMode::Off, CpuGuideMode::Hdr] {
            assert!(ideal_guide_samples(&mats, mode).is_empty());
        }
        let glass = ideal_guide_samples(&mats, CpuGuideMode::Standard);
        assert_eq!(glass.len(), 8);
        for (si, offsets) in glass.iter().enumerate() {
            let [x, y, u, v] = Sampler::new(0, 0, 0x41f236a9, si as u32).next4();
            assert_eq!(*offsets, [filter_offset(x), filter_offset(y), u, v]);
        }
        mats[0].transparency = 0.3;
        assert_eq!(ideal_guide_samples(&mats, CpuGuideMode::Standard), glass[..2]);
        mats[0].transparency = 0.;
        mats[0].m.transmission = 0.;
        mats[0].m.metallic = 1.;
        assert_eq!(ideal_guide_samples(&mats, CpuGuideMode::Standard), glass[..2]);
        mats[0].m.roughness = 0.5;
        assert!(ideal_guide_samples(&mats, CpuGuideMode::Standard).is_empty());
    }

    #[test]
    fn camera_hidden_mirror_does_not_replace_wall_guides() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
env("solid",color=#000000,strength=0)
wall=box(10,.1,10) | mat("matte_white")
cover=box(10,.1,10) | move(0,-2,0) | mat("mirror",roughness=.01)
ray_visibility("cover",camera=false)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        let opts = PathTraceOptions {
            width: 9,
            height: 9,
            device: RenderDevice::Cpu,
            samples: 2,
            denoise: false,
            ..Default::default()
        };
        let film = crate::render_hdr_grouped(scene, &frame, &opts, &Default::default()).unwrap();
        let i = film.raw.len() / 2;
        assert!(film.albedo[i][0] > 0.5, "{:?}", film.albedo[i]);
        assert!(film.normal[i][1] < -0.9, "{:?}", film.normal[i]);
    }

    #[test]
    fn ideal_glass_and_mirror_guide_hit_rough_surface() {
        fn tri(z: f32, x: f32, r: f32, mat: u32, normal: [f32; 3]) -> PackedTri {
            PackedTri {
                v0: [x - r, -r, z],
                e1: [2.0 * r, 0.0, 0.0],
                e2: [r, 2.0 * r, 0.0],
                n0: normal,
                n1: normal,
                n2: normal,
                geo_n: normal,
                uv0: [0.0; 2],
                uv1: [0.0; 2],
                uv2: [0.0; 2],
                extra_uv: [[0.; 2]; 3],
                mat_idx: mat,
                obj_idx: 0,
            }
        }
        fn mat(m: Material) -> MatInfo {
            MatInfo {
                m,
                emission: [0.0; 3],
                transparency: 0.0,
                bump: None,
                has_proc: false,
                maps: None,
            }
        }
        for glass in [true, false] {
            let mut scene = neoblender_ir::Scene::new();
            scene.environment.preset = neoblender_ir::EnvPreset::Solid;
            scene.environment.strength = 0.0;
            let mut front = if glass {
                Material::preset("clear_glass")
            } else {
                Material::preset("mirror")
            };
            front.base_color = [1.0; 3];
            front.alpha = 1.0;
            front.roughness = 0.02;
            if glass {
                front.transmission = 1.0;
                front.ior = 1.5;
            }
            let back = Material {
                base_color: [0.9, 0.07, 0.02],
                roughness: 0.12,
                ..Material::preset("gold")
            };
            let target = if glass {
                tri(-1.0, 0.4364, 0.15, 1, [0.0, 0.0, 1.0])
            } else {
                tri(1.0, 0.75, 0.15, 1, [0.0, 0.0, -1.0])
            };
            let tris = vec![tri(0.0, 0.0, 2.0, 0, [0.0, 0.0, 1.0]), target];
            let mats = vec![mat(front), mat(back)];
            let env = cached_env_map(&scene.environment);
            // `cpu_tris()` uses the BVH's reordered triangles, as with scene renders.
            let bvh = Bvh::build(tris);
            let lights = build_lights(&scene, &bvh.tris, 2.0, &mats, &env);
            let mut ctx = Ctx {
                tris: Vec::new(),
                cpu_bvh: OnceLock::from(crate::bvh::CpuBvh::from(bvh)),
                bvh4: OnceLock::new(),
                contacts: OnceLock::new(),
                mats,
                obj_inv: Vec::new(),
                obj_tex: Vec::new(),
                env,
                lights,
                transport: Transport::resolve(&Scene::default()),
                max_bounce: 12,
                delta_glass: false,
                stratify_glass: false,
                sharp_caustics: false,
                pixel_spread: 0.001,
                camera_background: None,
                camera_background_map: None,
                camera_basis: None,
                raster_fog: None,
                raster_ambient: [0.; 3],
                raster_emission_visible: false,
                raster_direct_rough: false,
                volume_bounces: 0,
                fog_box: None,
                fog_density: 0.0,
                fog_color: [0.0; 3],
                fog_anisotropy: 0.0,
                _p: std::marker::PhantomData,
            };
            let o = [-0.75, 0.0, 1.0];
            let d = [0.6, 0.0, -0.8];
            let first = intersect(ctx.bvh4(), o, d, f32::INFINITY, u32::MAX);
            let (alb, nrm) = specular_guide(&ctx, o, d, first);
            assert!(alb[0] > 0.65 && alb[1] < 0.2, "glass={glass}: {alb:?}");
            assert!(nrm[2] * if glass { 1.0 } else { -1.0 } > 0.8, "glass={glass}: {nrm:?}");

            ctx.mats[1].m.ray_hidden = if glass {
                neoblender_ir::RayVisibility::TRANSMISSION
            } else {
                neoblender_ir::RayVisibility::GLOSSY
            };
            let first = intersect(ctx.bvh4(), o, d, f32::INFINITY, u32::MAX);
            assert_eq!(specular_guide(&ctx, o, d, first), ([0.; 3], [0.; 3]));
        }
    }
}

// A rejected alpha hit is still a surface event for path survival. Delaying
// this until the next opaque hit changes how often indirect light is clamped.
fn survive_surface(tp: &mut [f32; 3], s: &mut Sampler, interval_mass: Option<f32>) -> bool {
    let prob = interval_mass.unwrap_or_else(|| maxc(*tp).sqrt().min(1.));
    if prob <= 0. {
        return false;
    }
    if prob < 1. {
        if s.next1() >= prob {
            return false;
        }
        *tp = scale(*tp, 1. / prob);
    }
    true
}

// Keep the emitter and specular throughput coupled to the path for the
// denoising guide. This never changes radiance, BSDF sampling or visibility.
// An explicit guide mode wins. Only select this for transmissive stills.
pub(crate) fn integrated_hdr_requested() -> bool {
    neoblender_ir::envvar::var("CORE_GUIDE_HDR").as_deref() == Ok("1")
        && neoblender_ir::envvar::var_os("GUIDE_MODE").is_none()
}

fn cpu_hdr_guide(ctx: &Ctx) -> bool {
    crate::renderer_core_enabled() && integrated_hdr_requested() && ctx.mats.iter().any(|m| m.m.transmission > 1e-5)
}

#[inline]
fn path_guide(tp: [f32; 3], value: [f32; 3], hdr: bool) -> [f32; 3] {
    if hdr {
        // Match the finite range of the wavefront queue's half3 payload.
        mul(tp, value).map(|v| v.min(65_504.0))
    } else {
        mul(tp, value.map(|v| v.min(4.0)))
    }
}

#[test]
fn hdr_guide_keeps_throughput_before_half_conversion() {
    let value = [32., 3., 1e8];
    let tp = [0.25, 0.5, 0.75];
    assert_eq!(path_guide(tp, value, false), [1., 1.5, 3.]);
    assert_eq!(path_guide(tp, value, true), [8., 1.5, 65_504.]);
    assert_eq!(path_guide(tp, [0.; 3], true), [0.; 3]);
}

#[inline]
fn trace_path<const SPLIT: bool>(
    trace: &CpuTrace,
    o: [f32; 3],
    d: [f32; 3],
    s: &mut Sampler,
    split: &mut GlassSplitSample,
    guides: CpuGuideMode,
) -> PathOut {
    trace_recorded::<SPLIT>(trace, o, d, s, split, guides, &mut ())
}

fn trace_recorded<const SPLIT: bool>(
    trace: &CpuTrace,
    mut o: [f32; 3],
    mut d: [f32; 3],
    s: &mut Sampler,
    split: &mut GlassSplitSample,
    guides: CpuGuideMode,
    band: &mut impl Record,
) -> PathOut {
    let ctx = trace.ctx;
    let mut depth = 65000.0f32;
    let hdr = guides == CpuGuideMode::Hdr;
    let mut out = PathOut {
        sharp_caustics: ctx.sharp_caustics,
        ..Default::default()
    };
    let mut tp = [1.0f32; 3];
    let mut bounce: u32 = 0;
    let (mut n_diff, mut n_gloss, mut n_trans, mut n_transp) = (0u32, 0u32, 0u32, 0u32);
    let mut camera_ray = true;
    // Used only by the coverage recorder. A pass through cutout alpha does
    // not claim a pixel. A physical sheet can transmit straight through
    // while remaining a visible surface, so camera_ray alone isn't enough.
    let mut covered = false;
    // Ray type of the current segment (ray visibility): camera, then the kind of lobe it left through.
    let mut rtype = neoblender_ir::RayVisibility::CAMERA;
    let mut prev_alpha = false;
    let mut n_vol = 0;
    // Previous BSDF pdf (0 => camera, -1 => phase, direct emitters handled by NEE). Null/alpha events keep the
    // original scattering point for light MIS.
    let mut residual = None;
    let mut mis_pdf = 0.0f32;
    let mut mis_origin = o;
    let mut min_ray_pdf = f32::MAX;
    let mut skip = u32::MAX;
    let mut contact_source = None;
    let mut terminate_next = false;
    let mut diffuse_ray = false;
    let mut aov_open = guides != CpuGuideMode::Off;
    let mut aov_tp = [1.0f32; 3];
    let mut path_len = 0.0f32;
    let mut raster_depth = None;

    loop {
        let mut interval_mass = None;
        let hit = trace.beauty_hit(o, d, skip, contact_source.take());
        let t_geo = hit.as_ref().map(|h| h.t).unwrap_or(f32::INFINITY);

        // Homogeneous world volume matching Cycles `ShaderNodeVolumeScatter`:
        // pure scattering `sigma_s = sigma_t = fog_color * fog_density`.
        // Deterministic per-channel transmittance + 50/50 truncated-exp / equiangular MIS for single
        // scattering (`volume_bounces = 0`) eliminates Bernoulli coin-flip noise and 1/r^2 spot singularities.
        let sigma_t = scale(ctx.fog_color, ctx.fog_density);
        let medium = ctx.fog_box.as_ref();
        // Clear film rejects volume scenes up front. Keep the medium
        // estimator out of both shaded and visibility-only film paths.
        let has_vol =
            !band.clear_background() && (has_extinction(sigma_t) || medium.is_some_and(|b| b.liquid.is_some()));

        // The volume direct estimator already includes directly visible emitters.
        if !camera_ray && mis_pdf >= 0. {
            for li in ctx.lights.cpu_emitters.candidates(o, d, t_geo) {
                let l = &ctx.lights.analytic[li];
                if l.hidden & rtype != 0 {
                    continue; // this ray type does not see the light (it reaches surfaces only through NEE)
                }
                let mut found = None;
                if let LightShape::Rect { c, u, v, lu, lv, n } = &l.shape {
                    if let Some(t) = rect_intersect(o, d, *c, *u, *v, *lu, *lv, *n) {
                        if t < t_geo {
                            let hit = RectQuery::Hit(add(o, scale(d, t)));
                            let (_, pdf_sa) = rect_sample(mis_origin, *c, *u, *lu, *v, *lv, hit);
                            let lp = pdf_sa * light_sel_pdf(&ctx.lights, mis_origin, li);
                            let w = if mis_pdf > 0.0 {
                                power_heuristic(mis_pdf, lp)
                            } else {
                                1.0
                            };
                            found = Some((t, l.le, w));
                        }
                    }
                } else if let Some(hit) = round_light_hit(l, o, d, mis_origin, t_geo) {
                    let w = if mis_pdf > 0.0 {
                        power_heuristic(mis_pdf, hit.pdf * light_sel_pdf(&ctx.lights, mis_origin, li))
                    } else {
                        1.0
                    };
                    found = Some((hit.dist, hit.le, w));
                }
                if let Some((t, le, w)) = found {
                    let mut c_lt = scale(mul(tp, le), w);
                    if has_vol {
                        let tr = volume::transmit(medium, sigma_t, o, d, t);
                        c_lt = mul(c_lt, tr);
                    }
                    #[cfg(test)]
                    let before = c_lt;
                    if !ctx.sharp_caustics && bounce > 1 && volume::roulette_depth(prev_alpha, bounce, n_transp) {
                        if let Some(b) = medium {
                            let sample = !terminate_next && n_vol < ctx.volume_bounces && bounce < ctx.max_bounce;
                            c_lt = volume::forward_emitter_with_limit(
                                ctx.transport.indirect,
                                b,
                                o,
                                d,
                                t,
                                tp,
                                c_lt,
                                sigma_t,
                                sample,
                            );
                        }
                    }
                    #[cfg(test)]
                    replay_test::record([
                        o[0],
                        o[1],
                        o[2],
                        d[0],
                        d[1],
                        d[2],
                        t,
                        tp[0],
                        tp[1],
                        tp[2],
                        w * le[0],
                        w * le[1],
                        w * le[2],
                        before[0],
                        before[1],
                        before[2],
                        c_lt[0],
                        c_lt[1],
                        c_lt[2],
                        bounce as f32,
                        u32::from(prev_alpha) as f32,
                        n_transp as f32,
                        n_vol as f32,
                        u32::from(terminate_next) as f32,
                    ]);
                    let rgb = add_path_contribution::<SPLIT>(
                        ctx.transport,
                        &mut out,
                        split.branch,
                        split,
                        c_lt,
                        bounce as i32 - 1,
                    );
                    band.contribution(Emitter::Analytic(li as u32), rgb);
                    if aov_open {
                        out.albedo = path_guide(aov_tp, le, hdr);
                        aov_open = false;
                    }
                }
            }
        }

        // Integrate direct in-scattering over the whole segment, independent of free flight.
        if has_vol {
            if !terminate_next {
                let u0 = s.next1();
                let u1 = s.next1();
                let u_light = s.next4();
                if let Some((t_vol, vol_w)) = sample_vol_distance(ctx, o, d, t_geo, u0, u1) {
                    let pv = add(o, scale(d, t_vol));
                    if let Some(ls) = sample_light(&ctx.lights, &ctx.env, trace.tris, &ctx.mats, pv, u_light) {
                        if ls.pdf > 0.0 && !is_zero(ls.le) {
                            let tr_med = volume::transmit(medium, sigma_t, pv, ls.dir, ls.dist);
                            if maxc(tr_med) > 1e-6 {
                                let tmax = ls.dist * (1.0 - 1e-4);
                                let vis = shadow(
                                    trace.bvh,
                                    trace.shadow,
                                    pv,
                                    ls.dir,
                                    tmax,
                                    u32::MAX,
                                    ls.skip_tri,
                                    n_transp,
                                    ctx.transport.transparent,
                                );
                                if vis > 0.0 {
                                    let ph = hg_phase(dot(d, ls.dir), volume::phase(medium, pv, ctx.fog_anisotropy));
                                    // Phase continuations suppress emitter hits already covered here.
                                    let c = scale(mul(mul(mul(tp, vol_w), tr_med), ls.le), ph * vis / ls.pdf);
                                    let rgb = add_path_contribution::<SPLIT>(
                                        ctx.transport,
                                        &mut out,
                                        split.branch,
                                        split,
                                        c,
                                        bounce as i32,
                                    );
                                    band.contribution(ls.emitter, rgb);
                                }
                            }
                        }
                    }
                }
            }
            let tr_geo = if !terminate_next && n_vol < ctx.volume_bounces && bounce < ctx.max_bounce {
                if volume::roulette_depth(prev_alpha, bounce, n_transp) && medium.is_some_and(|b| b.liquid.is_some()) {
                    interval_mass = Some(1.);
                }
                let guide = bounce == 0 && split.primary.prior.is_some();
                if guide {
                    split.primary.direct = out.l;
                }
                let (weight, scatter) = volume::flight_with_primary(
                    tp,
                    medium,
                    sigma_t,
                    o,
                    d,
                    t_geo,
                    ctx.fog_anisotropy,
                    s.next4(),
                    guide.then_some(&mut split.primary),
                    &mut interval_mass,
                );
                if guide {
                    split.primary.scatter = scatter.is_some();
                }
                if let Some((t, wo)) = scatter {
                    tp = mul(tp, weight);
                    if interval_mass.is_some() && !survive_surface(&mut tp, s, interval_mass) {
                        break;
                    }
                    o = add(o, scale(d, t));
                    min_ray_pdf = volume::filter_pdf(medium, o, ctx.fog_anisotropy, d, wo, min_ray_pdf);
                    d = wo;
                    prev_alpha = false;
                    n_vol += 1;
                    bounce += 1;
                    path_len += t;
                    mis_pdf = -1.;
                    mis_origin = o;
                    skip = u32::MAX;
                    camera_ray = false;
                    aov_open = false;
                    continue;
                }
                weight
            } else {
                volume::transmit(medium, sigma_t, o, d, t_geo)
            };
            if maxc(tr_geo) <= 1e-8 {
                break;
            }
            tp = mul(tp, tr_geo);
        }

        let Some(h) = hit else {
            if !covered && band.clear_background() {
                break;
            }
            let (le, w) = if let Some(e) = ctx.lights.env_entry.filter(|_| !camera_ray && mis_pdf > 0.) {
                let (le, pdf) = ctx.env.eval_pdf(d);
                (
                    le,
                    power_heuristic(mis_pdf, pdf * light_sel_pdf(&ctx.lights, mis_origin, e)),
                )
            } else {
                let le = if camera_ray {
                    ctx.camera_radiance(d)
                } else {
                    ctx.env.eval(d)
                };
                let w = if mis_pdf < 0. && ctx.lights.env_entry.is_some() {
                    0.
                } else {
                    1.
                };
                (le, w)
            };
            let rgb = add_path_contribution::<SPLIT>(
                ctx.transport,
                &mut out,
                split.branch,
                split,
                scale(mul(tp, le), w),
                bounce as i32 - 1,
            );
            band.contribution(Emitter::World, rgb);
            if aov_open {
                out.albedo = path_guide(aov_tp, le, hdr);
            }
            break;
        };

        let tri = &trace.tris[h.tri as usize];
        let mi = &ctx.mats[tri.mat_idx as usize];
        let contact_flag = trace.pairs.flags[h.tri as usize];
        let p = if contact_flag > 1.5 {
            add(tri.v0, add(scale(tri.e1, h.u), scale(tri.e2, h.v)))
        } else {
            add(o, scale(d, h.t))
        };
        path_len += h.t;
        let wi = neg(d);
        let backfacing = dot(tri.geo_n, wi) < 0.0;
        let ng = if backfacing { neg(tri.geo_n) } else { tri.geo_n };
        let mut n = tri.interpolate_normal(h.u, h.v);

        let rr = volume::roulette_depth(has_vol && prev_alpha, bounce, n_transp);
        prev_alpha = false;
        // Alpha: stochastic transparent pass-through (keeps ray type and MIS state, like Cycles); a surface this ray
        // type does not see (ray visibility) passes it always.
        let pass = if mi.m.ray_hidden & rtype != 0 {
            1.0
        } else {
            mi.alpha_pass(tri, Some([h.u, h.v]))
        };
        if pass > 0.0 {
            let ua = s.next1();
            if ua < pass {
                if has_vol && rr && !survive_surface(&mut tp, s, interval_mass) {
                    break;
                }
                prev_alpha = true;
                n_transp += 1;
                if n_transp > ctx.transport.transparent {
                    break;
                }
                if contact_flag > 1.5 {
                    if dot(tri.geo_n, d) > 0. {
                        contact_source = Some(h.tri);
                        o = p;
                    } else {
                        o = offset_origin(p, ng, d);
                    }
                } else {
                    o = p;
                }
                skip = h.tri;
                continue;
            }
        }
        // Only accepted camera hits contribute a lens footprint. Resolve
        // it after all null-surface continuations, before recording coverage.
        if !covered && camera_ray {
            band.primary(path_len, d);
        }

        // Depth is the distance from the camera to the first accepted
        // surface. Null layers move the origin, and a physical thin sheet
        // can continue straight through while still covering the pixel.
        if camera_ray && !covered {
            depth = path_len.min(65000.);
        }
        covered = true;
        if band.coverage_only() {
            break;
        }
        if camera_ray && ctx.raster_fog.is_some() && raster_depth.is_none() {
            raster_depth = Some(path_len * ctx.camera_basis.map_or(1., |b| dot(d, b.0)));
        }
        // Textures in object space + bump. Bump is skipped once the path has scattered diffusely
        // (min_ray_pdf < 1, same signal Cycles uses for filter-glossy): it cannot be resolved in indirect
        // light and costs two extra texture-graph evaluations per hit.
        let (base, rough) = if mi.has_proc {
            procedural_shading(
                mi,
                &ctx.obj_inv[tri.obj_idx as usize],
                p,
                &mut n,
                (0.1 * path_len * ctx.pixel_spread).max(1e-5),
                min_ray_pdf >= 1.0,
            )
        } else if let Some(g) = &mi.m.graph {
            let r = noise_graph_shading(
                ctx,
                g,
                tri.obj_idx,
                p,
                &mut n,
                path_len,
                min_ray_pdf >= 1.0,
                mi.m.roughness,
            );
            (mi.m.base_color, r)
        } else {
            (mi.m.base_color, mi.m.roughness)
        };
        let surf = mi.surface(tri, h.u, h.v, base, rough, n);
        n = surf.normal;
        if backfacing {
            n = neg(n);
        }

        if mi.m.thickness == Some(0.0)
            && mi.m.transmission >= 0.999
            && surf.metallic <= 0.001
            && surf.rough <= 0.001
            && mi.m.clearcoat <= 0.001
        {
            // Smooth, zero-thickness sheet: no second refraction or finite medium.
            // Both polygon orientations are incident from the surrounding medium.
            let sn = ensure_valid_specular_reflection(ng, wi, n);
            let (f, _) = fresnel_dielectric(dot(wi, sn).max(0.), mi.m.ior.max(1.001));
            if s.next1() < f {
                let wo = normalize(sub(scale(sn, 2. * dot(wi, sn)), wi));
                if dot(wo, ng) <= 0. {
                    break;
                }
                d = wo;
                camera_ray = false;
                rtype = neoblender_ir::RayVisibility::GLOSSY;
                mis_pdf = 0.;
                mis_origin = p;
                bounce += 1;
                n_gloss += 1;
                diffuse_ray = false;
                if bounce > ctx.max_bounce || (!physics_reference() && n_gloss > ctx.transport.glossy) {
                    break;
                }
                o = offset_origin(p, ng, wo);
            } else {
                tp = mul(tp, surf.base);
                o = offset_origin(p, ng, d);
                n_transp += 1;
            }
            skip = h.tri;
            // Keep the R6 sheet cutoff in strict mode. In product a straight
            // pass consumes only the separate transparent budget.
            if (physics_reference() && bounce >= ctx.max_bounce) || n_transp > ctx.transport.transparent {
                break;
            }
            continue;
        }

        // Filter glossy
        let blur_pdf = ctx.transport.inv_blur * min_ray_pdf;
        let blur =
            if ctx.transport.inv_blur > 0. && (ctx.transport.directional != 0 || !ctx.sharp_caustics) && blur_pdf < 1.0
            {
                (1.0 - blur_pdf).sqrt() * 0.5
            } else {
                0.0
            };

        let cl = build_closure_for_ray(
            ctx.transport.directional != 0,
            if diffuse_ray { ctx.transport.caustics } else { 3 },
            mi,
            surf.base,
            surf.rough,
            surf.metallic,
            surf.emission,
            n,
            ng,
            wi,
            backfacing,
            blur,
            (mi.m.anisotropic > 0.0)
                .then(|| principled_tangent(ctx, tri.obj_idx, p, n))
                .flatten(),
        );

        // Source raster ambient is not a specular environment. Preserve its
        // diffuse term on camera-visible surfaces without injecting a GI source.
        if camera_ray && !is_zero(ctx.raster_ambient) && !mi.maps.as_ref().is_some_and(|m| m.unlit) {
            let rgb = add_path_contribution::<SPLIT>(
                ctx.transport,
                &mut out,
                split.branch,
                split,
                mul(
                    tp,
                    mul(
                        ctx.raster_ambient,
                        scale(surf.base, (1. - surf.metallic) * (1. - mi.m.transmission)),
                    ),
                ),
                bounce as i32 - 1,
            );
            band.contribution(Emitter::World, rgb);
        }
        // Emission (surface hit)
        if !is_zero(cl.emission) && (!ctx.raster_emission_visible || camera_ray) {
            let w = if camera_ray || mis_pdf == 0.0 {
                1.0
            } else if let (Some(me), Some(&mli)) = (ctx.lights.mesh_entry, ctx.lights.tri_to_mesh.get(h.tri as usize)) {
                if mli != u32::MAX && mis_pdf < 0.0 {
                    0.
                } else if mli != u32::MAX {
                    let ml = &ctx.lights.mesh[mli as usize];
                    let pm = ml.pm;
                    let cos_l = dot(tri.geo_n, d).abs().max(1e-6);
                    let delta = sub(p, mis_origin);
                    let lp = light_sel_pdf(&ctx.lights, mis_origin, me) * pm / ml.area * dot(delta, delta) / cos_l;
                    power_heuristic(mis_pdf, lp)
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let rgb = add_path_contribution::<SPLIT>(
                ctx.transport,
                &mut out,
                split.branch,
                split,
                scale(mul(tp, cl.emission), w),
                bounce as i32 - 1,
            );
            band.contribution(Emitter::Mesh, rgb);
        }

        // Denoising features: follow near-delta specular chains. `intrinsic` is
        // GGX alpha (perceptual roughness squared), not perceptual roughness.
        // Comparing it to 0.075 directly incorrectly classified roughness up
        // to sqrt(0.075) as a perfect mirror, including softly reflecting metals.
        if aov_open {
            let mut diff_alb = [0.0f32; 3];
            let mut spec_alb = [0.0f32; 3];
            let mut sum_w = 0.0f32;
            let mut nonspec_w = 0.0f32;
            let mut nsum = [0.0f32; 3];
            for l in &cl.lobes {
                if !is_delta_guide(l) {
                    diff_alb = add(diff_alb, l.albedo);
                    nonspec_w += l.sw;
                } else {
                    spec_alb = add(spec_alb, l.albedo);
                }
                nsum = add(nsum, scale(l.n, l.sw));
                sum_w += l.sw;
            }
            if sum_w == 0.0 || nonspec_w * 4.0 > sum_w || maxc(cl.emission) > 0.0 {
                out.albedo = path_guide(aov_tp, add(diff_alb, cl.emission), hdr);
                out.normal = normalize(if dot(nsum, nsum) > 0.0 { nsum } else { n });
                aov_open = false;
            } else {
                aov_tp = mul(aov_tp, spec_alb);
            }
        }

        if terminate_next {
            break;
        }

        // Russian roulette (Cycles: after min_bounce = 1)
        if rr && !survive_surface(&mut tp, s, interval_mass) {
            break;
        }

        if cl.lobes.is_empty() {
            break;
        }

        let direct_only = ctx.raster_direct_rough && surf.rough > GUIDE_ROUGHNESS && mi.m.transmission <= WEIGHT_CUTOFF;
        let u_light = s.next4();
        let u_bsdf = s.next4();

        let delta = ctx.delta_glass
            && cl.lobes.len() == 1
            && cl.lobes[0].kind == LobeKind::Glass
            && cl.lobes[0].alpha == 0.
            && cl.lobes[0].eta != 1.;
        // No continuous next-event sample at an ideal interface.
        let light = if delta {
            None
        } else {
            sample_light(&ctx.lights, &ctx.env, trace.tris, &ctx.mats, p, u_light)
        };
        if let Some(ls) = light {
            if ls.pdf > 0.0 && !is_zero(ls.le) {
                let (f, bpdf) = if ls.hidden == 0 {
                    eval_closure(&cl, wi, ls.dir)
                } else {
                    eval_closure_masked(&cl, wi, ls.dir, ls.hidden)
                };
                if !is_zero(f) {
                    let tmax = if ls.dist.is_finite() {
                        ls.dist * (1.0 - 1e-4)
                    } else {
                        f32::INFINITY
                    };
                    // Start at `p` (un-offset): `bvh4::transmittance` skips `h.tri` and uses tmin=-1e-6 for
                    // transparent surfaces (catching coplanar glass resting on opaque geometry) and tmin=1e-5 for opaque.
                    let tr_med = if has_vol {
                        volume::transmit(medium, sigma_t, p, ls.dir, ls.dist)
                    } else {
                        [1.; 3]
                    };
                    if maxc(tr_med) > 1e-6 {
                        let vis = shadow(
                            trace.bvh,
                            trace.shadow,
                            p,
                            ls.dir,
                            tmax,
                            h.tri,
                            ls.skip_tri,
                            n_transp,
                            ctx.transport.transparent,
                        );
                        if vis > 0.0 {
                            let w = if ls.mis && !direct_only {
                                power_heuristic(ls.pdf, bpdf)
                            } else {
                                1.0
                            };
                            let c = scale(mul(mul(mul(tp, tr_med), f), ls.le), vis * w / ls.pdf);
                            let branch = if SPLIT {
                                split.branch.at_hit(
                                    camera_ray,
                                    mi.m.transmission > WEIGHT_CUTOFF,
                                    dot(ng, ls.dir) < 0.0,
                                )
                            } else {
                                GlassBranch::Other
                            };
                            let rgb = add_path_contribution::<SPLIT>(
                                ctx.transport,
                                &mut out,
                                branch,
                                split,
                                c,
                                bounce as i32,
                            );
                            band.contribution(ls.emitter, rgb);
                        }
                    }
                }
            }
        }

        if direct_only {
            break;
        }
        // BSDF sampling
        let u = residual.take().unwrap_or(u_bsdf[3]);
        let event = if delta {
            sample_delta_glass(&cl, wi, u)
        } else {
            sample_closure(&cl, wi, u_bsdf, Some((&ctx.lights, p)))
        };
        let Some((wo, f, pdf, label)) = event else {
            break;
        };
        if SPLIT {
            split.branch = split.branch.at_hit(
                camera_ray,
                mi.m.transmission > WEIGHT_CUTOFF,
                matches!(label, Label::Transmit | Label::Refract | Label::StraightThrough),
            );
        }
        tp = mul(tp, scale(f, 1.0 / pdf));
        if maxc(tp) <= 0.0 || !tp[0].is_finite() {
            break;
        }
        diffuse_ray = label == Label::Diffuse;
        bounce += 1;
        if bounce > ctx.max_bounce {
            terminate_next = true;
        }
        match label {
            Label::Diffuse => {
                n_diff += 1;
                if n_diff > ctx.transport.diffuse {
                    terminate_next = true;
                }
            }
            Label::Glossy | Label::Mirror => {
                n_gloss += 1;
                // Internal reflection in rough glass needs the full path
                // budget. Keep the four-bounce product cap unchanged.
                if !physics_reference() && n_gloss > ctx.transport.glossy {
                    terminate_next = true;
                }
            }
            Label::Transmit | Label::Refract | Label::StraightThrough => {
                n_trans += 1;
                if n_trans > ctx.transport.transmission {
                    terminate_next = true;
                }
            }
        }
        if delta && ctx.stratify_glass {
            residual = Some(glass_residual(u, pdf, label));
        }
        let discrete = delta || matches!(label, Label::Refract | Label::StraightThrough | Label::Mirror);
        mis_pdf = if discrete { 0. } else { pdf };
        if !discrete {
            min_ray_pdf = min_ray_pdf.min(pdf);
        }
        camera_ray = false;
        rtype = match label {
            Label::Diffuse => neoblender_ir::RayVisibility::DIFFUSE,
            Label::Glossy | Label::Mirror => neoblender_ir::RayVisibility::GLOSSY,
            Label::Refract | Label::Transmit | Label::StraightThrough => neoblender_ir::RayVisibility::TRANSMISSION,
        };
        if contact_flag > 1.5
            && dot(tri.geo_n, wo) > 0.
            && crate::contact_pair::partner_at(trace.tris, trace.pairs, h.tri, p).is_some()
        {
            o = p;
            contact_source = Some(h.tri);
        } else if contact_flag > 0.5
            && contact_flag < 1.5
            && mi.m.transmission > WEIGHT_CUTOFF
            && h.u.min(h.v).min(1. - h.u - h.v) > 2e-7
        {
            o = add(tri.v0, add(scale(tri.e1, h.u), scale(tri.e2, h.v)));
        } else {
            o = offset_origin(p, ng, wo);
        }
        mis_origin = o;
        d = wo;
        skip = h.tri;
    }
    if let (Some(fog), Some(z)) = (&ctx.raster_fog, raster_depth) {
        let a = if fog.density > 0. {
            1. - (-(fog.density * z).powi(2)).exp()
        } else {
            let t = ((z - fog.near) / (fog.far - fog.near).max(1e-6)).clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        out.l = add(scale(out.l, 1. - a), scale(fog.color, a));
    }
    if covered {
        band.covered();
    }
    band.depth(depth);
    out
}

pub fn render_pathtrace(scene: &Scene, frame: &EvaluatedFrame, opts: &PathTraceOptions) -> ImageBuffer {
    render_pathtrace_with_stats(scene, frame, opts).0
}

pub fn render_pathtrace_with_stats(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
) -> (ImageBuffer, PathTraceStats) {
    let result = render_pathtrace_traced(scene, frame, opts);
    apply_still_look(scene, opts, result)
}

/// Like render_pathtrace_with_stats, but fail before a CPU trace when no
/// GPU can complete the job. Useful for benchmarks and long references.
pub fn render_pathtrace_gpu_only(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
) -> Result<(ImageBuffer, PathTraceStats), String> {
    #[cfg(target_os = "macos")]
    if opts.window.is_none()
        && opts.denoise
        && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
        && neoblender_ir::envvar::var("CAUSTICS_TRANSPORT").as_deref() == Ok("studio")
    {
        if let Ok(raw) = neoblender_ir::envvar::var("CAUSTICS_PARTS") {
            let parts = raw.parse::<u32>().map_err(|_| "bad CAUSTICS_PARTS")?;
            if !(2..=4).contains(&parts) || !(128..=1536).contains(&opts.samples) {
                return Err("independent studio films require 2-4 parts with 128-1536 samples per part".into());
            }
            let mut pass = opts.clone();
            let mut accumulator = FilmMean::default();
            let mut trace_ms = 0.;
            let mut denoise_ms = 0.;
            for k in 0..parts {
                pass.seed = opts.seed.wrapping_add(u64::from(k) * 1009);
                eprintln!("caustic-part: {} of {} seed={}", k + 1, parts, pass.seed);
                let (im, mut st) = try_trace(scene, frame, &pass, true, Some(FilmPass::Mean(&mut accumulator)), None)?;
                if st.device != "metal" || st.denoiser != "oidn-quality-metal" || accumulator.count != k + 1 {
                    return Err("independent studio parts require successful Metal and OIDN quality".into());
                }
                trace_ms += st.trace_ms;
                denoise_ms += st.denoise_ms;
                if k + 1 == parts {
                    st.trace_ms = trace_ms;
                    st.denoise_ms = denoise_ms;
                    // No single denoiser exposure describes the combined film.
                    st.denoise_scale = None;
                    return Ok(apply_still_look(scene, opts, (im, st)));
                }
            }
        }
    }
    try_trace(scene, frame, opts, true, None, None).map(|result| apply_still_look(scene, opts, result))
}

/// Equal-weight, independent, denoised scene-linear films. The last
/// part is replaced with the mean before any display transform. Keep
/// all state on this call so failed or unrelated frames cannot mix.
#[derive(Default)]
struct FilmMean {
    count: u32,
    sum: Vec<[f64; 3]>,
}

impl FilmMean {
    fn add(&mut self, film: &mut [[f32; 3]]) {
        if self.count == 0 {
            self.sum.resize(film.len(), [0.; 3]);
        }
        assert_eq!(self.sum.len(), film.len());
        self.count += 1;
        let scale = 1. / self.count as f64;
        for (sum, rgb) in self.sum.iter_mut().zip(film) {
            for c in 0..3 {
                sum[c] += f64::from(rgb[c]);
                rgb[c] = (sum[c] * scale) as f32;
            }
        }
    }
}

#[test]
fn independent_linear_film_keeps_highlights() {
    let mut a = FilmMean::default();
    let mut x = [[12., 0., 0.5], [2., 1., -0.5]];
    a.add(&mut x);
    let mut y = [[0., 2., 0.5], [4., 1., 0.]];
    a.add(&mut y);
    assert_eq!(y, [[6., 1., 0.5], [3., 1., -0.25]]);
    let mut z = [[0., 1., 0.5], [3., 4., 0.5]];
    a.add(&mut z);
    assert_eq!(z, [[4., 1., 0.5], [3., 2., 0.]]);
}

fn apply_still_look(
    scene: &Scene,
    opts: &PathTraceOptions,
    (mut img, stats): (ImageBuffer, PathTraceStats),
) -> (ImageBuffer, PathTraceStats) {
    if let Some(look) = &scene.environment.look {
        // A region render's window gets the frame's vignette, fringes and grain, pixel for pixel.
        let win = Window::new(opts.width.max(1), opts.height.max(1), opts.window);
        let bounds = [win.x, win.y, win.film_w, win.film_h];
        if !(crate::renderer_core_enabled()
            && neoblender_ir::envvar::var("CORE_VIGNETTE").as_deref() == Ok("1")
            && crate::look::vignette_only(&mut img, look, bounds))
        {
            crate::look::apply_look_in_frame(&mut img, look, opts.seed, bounds);
        }
    }
    (img, stats)
}

#[cfg(target_os = "macos")]
mod prepared;
#[cfg(target_os = "macos")]
pub use prepared::{AreaProfile, PreparedMetalStill, ScatterProfile, StillFilter, StillLimits, VoronoiSurface};

// Both the lens displacement and the focus plane live in the same coordinates as the mesh.
fn lens_in_scene_units(cam: &neoblender_ir::Camera, units: neoblender_ir::Units, distance: f64) -> (f32, f32) {
    let dof = cam.dof_fstop.map(|fs| (cam.dof_focus_dist.unwrap_or(distance), fs));
    lens_settings(cam.lens_mm, units, dof)
}

fn lens_settings(lens_mm: f64, units: neoblender_ir::Units, dof: Option<(f64, f64)>) -> (f32, f32) {
    match dof {
        Some((distance, fs)) if fs > 0.0 => {
            let metres_per_unit = units.to_meters_scale();
            let focal = (lens_mm * 0.001).max(1e-3) / metres_per_unit;
            // A user-specified macro focus can be closer than 5 cm. Guard
            // degenerate inputs without pushing a positive focus plane away.
            let focus = distance.max(1e-6 / metres_per_unit);
            ((0.5 * focal / fs.max(0.1)) as f32, focus as f32)
        }
        _ => (0.0, 1.0),
    }
}

#[test]
fn physics_lens_scale_is_invariant() {
    use neoblender_ir::{Camera, Units};
    let mut cam = Camera {
        lens_mm: 100.,
        dof_fstop: Some(2.),
        ..Default::default()
    };
    for units in [
        Units::Meters,
        Units::Millimeters,
        Units::Centimeters,
        Units::Feet,
        Units::Inches,
    ] {
        let m = units.to_meters_scale() as f32;
        let (r, f) = lens_in_scene_units(&cam, units, 2. / units.to_meters_scale());
        assert!((r * m - 0.025).abs() < 1e-6);
        assert!((f * m - 2.).abs() < 1e-6);
    }
    cam.dof_focus_dist = Some(20.);
    assert_eq!(lens_in_scene_units(&cam, Units::Millimeters, 1000.).1, 20.);
    cam.dof_focus_dist = Some(0.02);
    assert_eq!(lens_in_scene_units(&cam, Units::Meters, 1.).1, 0.02);
    cam.dof_fstop = None;
    assert_eq!(lens_in_scene_units(&cam, Units::Millimeters, 1000.), (0., 1.));
}

fn still_camera(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> (crate::haze::CameraRays, f32, f32) {
    let (eye, target, up, cam) = resolve_camera(scene, frame, aspect, None);
    project_camera(eye, target, up, &cam, scene.units, aspect)
}

// Preserve the still renderer's pole fallback, field-of-view clamp and
// thin-lens arithmetic for a preview reframed after its scene is gone.
fn project_camera(
    eye: Vec3,
    target: Vec3,
    up: Vec3,
    cam: &neoblender_ir::Camera,
    units: neoblender_ir::Units,
    aspect: f64,
) -> (crate::haze::CameraRays, f32, f32) {
    let forward = (target - eye).normalized();
    let up_ref = if forward.dot(up).abs() > 0.999 {
        if forward.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        }
    } else {
        up
    };
    let right = forward.cross(up_ref).normalized();
    let cam_up = right.cross(forward).normalized();
    let fov_y = cam.fov_y_rad(aspect).clamp(0.01, 3.0);
    let half_h = (fov_y * 0.5).tan() as f32;
    let half_w = half_h * aspect as f32;
    let eye_f = [eye.x as f32, eye.y as f32, eye.z as f32];
    let fwd_f = [forward.x as f32, forward.y as f32, forward.z as f32];
    let right_f = [right.x as f32, right.y as f32, right.z as f32];
    let up_f = [cam_up.x as f32, cam_up.y as f32, cam_up.z as f32];
    let (aperture, focus) = lens_in_scene_units(cam, units, (target - eye).length());

    // Camera-ray additions after the denoiser (crate::haze): haze / fog and the sky's sun disc.
    let post_rays = crate::haze::CameraRays {
        eye: eye_f,
        fwd: fwd_f,
        right: right_f,
        up: up_f,
        half_w,
        half_h,
    };
    (post_rays, aperture, focus)
}

fn prepare_still(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    want_cpu_bvh: bool,
    sample_emission_maps: bool,
    lap: impl Fn(&str, Instant),
) -> (Ctx<'static>, crate::haze::CameraRays, f32, f32) {
    prepare_still_with_motion(scene, frame, opts, want_cpu_bvh, sample_emission_maps, lap, None)
}

fn prepare_still_with_motion(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    want_cpu_bvh: bool,
    sample_emission_maps: bool,
    lap: impl Fn(&str, Instant),
    prepared_geometry: Option<crate::bvh::motion::Geometry>,
) -> (Ctx<'static>, crate::haze::CameraRays, f32, f32) {
    let (w, h) = (opts.width.max(1), opts.height.max(1));
    let aspect = w as f64 / h as f64;
    let tp = Instant::now();
    let (tris, cpu_bvh, materials, obj_ids, scene_radius) = if want_cpu_bvh {
        let (bvh, materials, obj_ids) = prepared_geometry.unwrap_or_else(|| Bvh::build_scene_still(scene, frame));
        let radius = if let Some(root) = bvh.tree().nodes.first() {
            0.5 * len(sub(root.aabb_max, root.aabb_min)).max(1.0)
        } else {
            5.0
        };
        let lock = OnceLock::new();
        let _ = lock.set(bvh);
        (Vec::new(), lock, materials, obj_ids, radius)
    } else {
        // On the GPU (Metal / OptiX), skip the CPU SAH BVH completely (GPU builds its own hardware AS).
        let (mut tris, materials, obj_ids) = flatten_scene_tris(scene, frame);
        // Prepared imports can have auxiliary arrays indexed by original
        // face number. Keep that contract, even when this option is set.
        if !sample_emission_maps && neoblender_ir::envvar::var("STILL_NESTED_FACES").as_deref() == Ok("1") {
            let count = nested_faces::partition(&mut tris, &materials);
            if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                eprintln!("nb: partitioned {count} nested opaque faces");
            }
        }
        let radius = scene_radius_from_tris(&tris);
        (tris, OnceLock::new(), materials, obj_ids, radius)
    };
    lap("bvh", tp);
    let tp = Instant::now();
    let mut textures = TextureLoader::default().with_scene(scene);
    let mats: Vec<MatInfo> = materials.into_iter().map(|m| MatInfo::load(m, &mut textures)).collect();
    let obj_inv = object_inverses(scene, frame, &obj_ids);
    let obj_tex = object_texspaces(scene, &obj_ids);
    let env = cached_env_map(&scene.environment);
    lap("mats+env", tp);
    let tp = Instant::now();
    let active_tris = cpu_bvh.get().map_or(&tris[..], |b| &b.tree().tris[..]);
    let lights = build_light_table(scene, active_tris, scene_radius, &mats, &env, sample_emission_maps);
    let _ = tables();
    lap("lights+tables", tp);

    let (post_rays, aperture, focus) = still_camera(scene, frame, aspect);
    let crate::haze::CameraRays {
        fwd: fwd_f,
        right: right_f,
        up: up_f,
        half_w,
        half_h,
        ..
    } = post_rays;
    let ctx = Ctx {
        tris,
        cpu_bvh,
        bvh4: OnceLock::new(),
        contacts: OnceLock::new(),
        mats,
        obj_inv,
        obj_tex,
        env,
        transport: Transport {
            flat_lights: u32::from(lights.flat_lights),
            ..Transport::resolve(scene)
        },
        lights,
        max_bounce: Transport::depth(scene, opts.max_bounces),
        delta_glass: neoblender_ir::envvar::var("CAUSTICS_DELTA").as_deref() == Ok("1"),
        stratify_glass: neoblender_ir::envvar::var("CAUSTICS_CHAIN").as_deref() == Ok("1"),
        sharp_caustics: neoblender_ir::envvar::var("CAUSTICS_SHARP").as_deref() == Ok("1"),
        pixel_spread: 2.0 * half_h / h as f32,
        camera_background: scene.environment.camera_background,
        camera_background_map: scene
            .environment
            .camera_background_map
            .as_ref()
            .and_then(|spec| textures.load(spec)),
        camera_basis: Some((fwd_f, right_f, up_f, half_w, half_h)),
        raster_fog: scene.environment.raster_fog.clone(),
        raster_ambient: scene
            .environment
            .raster_lighting
            .as_ref()
            .map_or([0.; 3], |r| r.ambient),
        raster_emission_visible: scene
            .environment
            .raster_lighting
            .as_ref()
            .is_some_and(|r| r.emission_visible_only),
        raster_direct_rough: scene
            .environment
            .raster_lighting
            .as_ref()
            .is_some_and(|r| r.direct_rough),
        volume_bounces: if physics_reference() {
            scene.environment.volume_bounces.min(4)
        } else {
            scene.cycles.map_or_else(
                || source().map_or(scene.environment.volume_bounces.min(4), |s| s.volume),
                |c| c.volume_bounces,
            )
        },
        fog_box: scene.environment.fog_box.clone(),
        fog_density: scene.environment.fog_density.max(0.0),
        fog_color: scene.environment.fog_color,
        fog_anisotropy: scene.environment.fog_anisotropy.clamp(-0.95, 0.95),
        _p: std::marker::PhantomData,
    };

    (ctx, post_rays, aperture, focus)
}

/// The path-traced picture before `look(...)` (applied by [`render_pathtrace_with_stats`] for stills and by the
/// video writer per frame).
fn render_pathtrace_traced(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
) -> (ImageBuffer, PathTraceStats) {
    try_trace(scene, frame, opts, false, None, None).expect("CPU fallback always enabled")
}

enum FilmPass<'a> {
    // Only the multi-part Metal caustic pass accumulates independent films.
    #[cfg(target_os = "macos")]
    Mean(&'a mut FilmMean),
    Pair(&'a mut cpu_temporal::History),
}

fn try_trace(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    require_gpu: bool,
    pass: Option<FilmPass<'_>>,
    cpu_movie: Option<&mut cpu_shutter::Prepared>,
) -> Result<(ImageBuffer, PathTraceStats), String> {
    let t0 = Instant::now();
    let w = opts.width.max(1);
    let h = opts.height.max(1);
    let spp = opts.samples.max(1);

    let win = Window::new(w, h, opts.window);

    let dbg = neoblender_ir::envvar::var_os("DEBUG").is_some();
    let lap = |what: &str, t: Instant| {
        if dbg {
            eprintln!("hb: {what:<14} {:7.2} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    };
    // The infallible API promises CPU fallback. Honor the requested
    // samples there and make any change of explicit device visible.
    let device = if require_gpu {
        opts.gpu_compatible_device()?
    } else {
        opts.trace_device().unwrap_or_else(|error| {
            eprintln!("nb: {error} Falling back to CPU.");
            RenderDevice::Cpu
        })
    };
    if require_gpu && (device == RenderDevice::Cpu || !gpu_backend_available()) {
        return Err("no compatible GPU path tracer for this scene".into());
    }
    if require_gpu {
        validate_gpu_visibility(scene, RenderDevice::Gpu)?;
    }
    let mut fresh;
    let (ctx, post_rays, aperture, focus) = if let Some(movie) = cpu_movie {
        movie.prepare(
            scene,
            std::borrow::Cow::Borrowed(frame),
            opts,
            device == RenderDevice::Cpu,
        )
    } else {
        let (built, rays, aperture, focus) = prepare_still(
            scene,
            frame,
            opts,
            device == RenderDevice::Cpu || !gpu_backend_available(),
            device == RenderDevice::Cpu,
            lap,
        );
        fresh = built;
        (&mut fresh, rays, aperture, focus)
    };
    let crate::haze::CameraRays {
        eye: eye_f,
        fwd: fwd_f,
        right: right_f,
        up: up_f,
        half_w,
        half_h,
    } = post_rays;
    let post_wanted = crate::haze::wanted(scene, &post_rays, w, h);
    let transmissive = ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
    let seed = (opts.seed as u32) ^ ((opts.seed >> 32) as u32);

    // Decided on the whole frame, so a window samples exactly as the full render does.
    let denoise_frame = opts.denoise && w >= 4 && h >= 4 && !denoise_disabled_by_env();
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
    let denoise = denoise_frame && win.w >= 4 && win.h >= 4;
    // Shared Cycles-style criterion (crate::adaptive), used by every backend.
    let adaptive = crate::adaptive::Adaptive::for_still(spp, denoise_frame);
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut gpu_out = None;
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut passes = None;
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut pre_denoised: Option<PreDenoised> = None;
    #[cfg(target_os = "macos")]
    if device != RenderDevice::Cpu && !crate::metal_pt::disabled() {
        let cam = crate::metal_pt::Camera {
            eye: eye_f,
            fwd: fwd_f,
            right: right_f,
            up: up_f,
            half_w,
            half_h,
            aperture,
            focus,
        };
        let nn = denoise && pick_denoiser(true, spp, win.film_npx(), transmissive) == Denoiser::MetalNn;
        // Limit overlap to the same full-frame, balanced quality plan
        // that denoise_scaled will request. Never reuse prior frame guides.
        let _early_plan = (denoise
            && transmissive
            && spp >= 128
            && opts.denoise_scale.is_none()
            && crate::renderer_core_enabled()
            && matches!(neoblender_ir::envvar::var("CAUSTICS_OVERLAP").as_deref(), Ok("1" | "2"))
            && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
            && pick_denoiser(true, spp, win.film_npx(), true) == Denoiser::OidnQuality
            && still_guide_policy(
                true,
                spp,
                neoblender_ir::envvar::var("CORE_AUX").as_deref().ok(),
                neoblender_ir::envvar::var_os("OIDN_PREFILTER").is_some()
                    || neoblender_ir::envvar::var_os("OIDN_DEVICE").is_some(),
                win.w == w && win.h == h,
                neoblender_ir::envvar::var("CORE_LOW_AUX").as_deref() == Ok("1"),
            ) == OidnDevice::PreferMetalBalancedGuides)
            .then(|| crate::oidn::prepare_glass_plan(w as usize, h as usize));
        let outputs = crate::metal_pt::StillOutputs::new(denoise, nn);
        match crate::metal_pt::render(
            ctx,
            &cam,
            win,
            spp,
            seed,
            outputs,
            opts.denoise_scale,
            adaptive,
            None,
            None,
        ) {
            Ok(g) => {
                pre_denoised = g.denoised.map(|v| PreDenoised {
                    hdr: v,
                    ms: g.denoise_ms,
                    scale: g.denoise_scale,
                });
                passes = Some(StillPasses {
                    volume_focus: g.volume_focus,
                    variance: g.variance,
                    direct_beam: g.beam,
                });
                gpu_out = Some((g.color, g.albedo, g.normal));
            }
            Err(e) => {
                if require_gpu {
                    return Err(e);
                }
                if device == RenderDevice::Gpu || neoblender_ir::envvar::var_os("DEBUG").is_some() {
                    eprintln!("hb: GPU path tracer unavailable ({e}); using CPU");
                }
            }
        }
    }
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut used_device = if gpu_out.is_some() { "metal" } else { "cpu" };
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut cuda_denoiser: &'static str = "optix";
    #[cfg(feature = "cuda")]
    if gpu_out.is_none() && device != RenderDevice::Cpu {
        let cam = crate::cuda_pt::Camera {
            eye: eye_f,
            fwd: fwd_f,
            right: right_f,
            up: up_f,
            half_w,
            half_h,
            aperture,
            focus,
        };
        let gpu_denoise = denoise && cuda_gpu_denoise();
        match crate::cuda_pt::render(
            ctx,
            &cam,
            win,
            spp,
            seed,
            gpu_denoise,
            // The display transform runs on the GPU too unless a CPU denoiser, the CPU bloom or the haze still has to
            // run.
            ((!denoise || gpu_denoise) && scene.environment.bloom.is_none() && !post_wanted)
                .then_some((opts.view, opts.exposure)),
            adaptive,
        ) {
            Ok(g) => {
                if let Some(rgba) = g.rgba {
                    // Denoised and display-transformed on the GPU: nothing left for the CPU.
                    let img = ImageBuffer {
                        width: win.w,
                        height: win.h,
                        rgba,
                    };
                    let trace_ms = t0.elapsed().as_secs_f64() * 1000.0 - g.denoise_ms;
                    return Ok((
                        img,
                        PathTraceStats {
                            trace_ms,
                            denoise_ms: g.denoise_ms,
                            denoiser: if gpu_denoise { g.denoiser } else { "none" },
                            device: "optix",
                            denoise_scale: None,
                        },
                    ));
                }
                if g.denoised.is_some() {
                    cuda_denoiser = g.denoiser;
                }
                pre_denoised = g.denoised.map(|v| PreDenoised {
                    hdr: v,
                    ms: g.denoise_ms,
                    scale: None,
                });
                gpu_out = Some((g.color, g.albedo, g.normal));
                used_device = "optix";
            }
            Err(e) => {
                if require_gpu {
                    return Err(e);
                }
                if device == RenderDevice::Gpu || neoblender_ir::envvar::var_os("DEBUG").is_some() {
                    eprintln!("hb: NVIDIA path tracer unavailable ({e}); using CPU");
                }
            }
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    if device == RenderDevice::Gpu {
        eprintln!("hb: GPU path tracer needs macOS + Metal or an NVIDIA build (--features cuda); using CPU");
    }
    let (accumulator, history) = match pass {
        #[cfg(target_os = "macos")]
        Some(FilmPass::Mean(mean)) => (Some(mean), None),
        Some(FilmPass::Pair(history)) => (None, Some(history)),
        None => (None, None),
    };
    let mut observation_ms = 0.;
    let mut lens = defocus::Film::default();
    let (color, albedo, normal) = match gpu_out {
        Some(g) => g,
        None if require_gpu => return Err("GPU tracing failed".into()),
        None => {
            // If GPU fallback occurred after skipping CPU BVH, build the CPU BVH and rebuild mesh light indices.
            if ctx.cpu_bvh.get().is_none() {
                let bvh = Bvh::build_still(std::mem::take(&mut ctx.tris));
                let radius = bvh
                    .tree()
                    .nodes
                    .first()
                    .map_or(5.0, |r| 0.5 * len(sub(r.aabb_max, r.aabb_min)).max(1.0));
                ctx.lights = build_lights(scene, &bvh.tree().tris, radius, &ctx.mats, &ctx.env);
                let _ = ctx.cpu_bvh.set(bvh);
            }
            let mut samples = CpuSamples::still(ctx, spp, opts.glass_samples);
            if let Some(history) = history {
                debug_assert!(opts.window.is_none());
                // Keep the shared BVH build in the trace timings. Warm
                // the wide tree before the first parallel centre query.
                let _ = ctx.bvh4();
                observation_ms = history.observe(scene, frame, ctx, &post_rays, (aperture, focus), &mut samples);
            }
            render_cpu(
                ctx,
                win,
                samples,
                seed,
                eye_f,
                fwd_f,
                right_f,
                up_f,
                half_w,
                half_h,
                aperture,
                focus,
                adaptive,
                denoise || neoblender_ir::envvar::var_os("DUMP_AOV").is_some(),
                denoise.then_some(&mut lens),
            )
        }
    };
    // Haze / ground fog and the sky's sun disc (crate::haze): first hits from the CPU BVH of the same triangles, on
    // every backend.
    let tp = Instant::now();
    let post = if post_wanted {
        let owned;
        let bvh = match ctx.cpu_bvh.get() {
            Some(b) => b.tree(),
            None => {
                owned = Bvh::build(ctx.tris.clone());
                &owned
            }
        };
        crate::haze::CameraPost::compute(scene, &ctx.env, bvh, &post_rays, win)
    } else {
        None
    };
    lap("haze+sun", tp);
    let trace_ms = t0.elapsed().as_secs_f64() * 1000.0 - pre_denoised.as_ref().map_or(0.0, |p| p.ms) - observation_ms;
    let (img, mut st) = finish_render(
        opts,
        win,
        spp,
        color,
        albedo,
        normal,
        pre_denoised,
        trace_ms,
        used_device,
        transmissive,
        scene.environment.fog_box.as_ref(),
        passes,
        scene.environment.bloom.as_ref(),
        post.as_ref(),
        Some(FilmState {
            lens,
            accumulator,
            shutter: Vec::new(),
        }),
    );
    if used_device == "optix" && st.denoiser == "optix" {
        st.denoiser = cuda_denoiser;
    }
    Ok((img, st))
}

/// Camera of a [`Progressive`] pass: a pinhole or thin lens in NeoBlender's Z-up world. `half_w` and
/// `half_h` are the tangents of half the horizontal and vertical field of view; `fwd`, `right` and `up`
/// are unit vectors.
#[derive(Debug, Clone, Copy)]
pub struct ProgressiveCamera {
    pub eye: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub half_w: f32,
    pub half_h: f32,
    /// Lens radius in scene units (0 = pinhole).
    pub aperture: f32,
    pub focus: f32,
}

/// Above this many triangles [`Progressive`] skips coincident-contact pairing (see `contact_pair`).
pub const PROGRESSIVE_CONTACT_LIMIT: usize = 150_000;

/// A viewer's own registered images. Two views may use the same names
/// without sharing mutable state. Dropping the view releases its assets.
#[derive(Default)]
pub struct ProgressiveAssets {
    textures: TextureLoader,
    worlds: std::collections::HashMap<String, Arc<EnvMap>>,
}

impl ProgressiveAssets {
    /// Register a top-to-bottom RGBA8 texture in this view.
    pub fn add_image(&mut self, path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
        self.textures.add_image(path, width, height, rgba)
    }

    /// Register an equirectangular world. Its sampling table depends on
    /// the source pixels alone and can outlive lighting edits.
    pub fn add_hdr(&mut self, path: &str, width: usize, height: usize, rgb: Vec<[f32; 3]>) -> Result<(), String> {
        let map = EnvMap::from_registered(path, width, height, rgb)?;
        self.worlds.insert(path.to_owned(), Arc::new(map));
        Ok(())
    }

    fn world(&mut self, env: &neoblender_ir::Environment) -> Arc<EnvMap> {
        let Some(map) = env.hdri_path.as_ref().and_then(|p| self.worlds.get_mut(p)) else {
            return cached_env_map(env);
        };
        let strength = env.strength.max(0.);
        let rotation = EnvMap::rotation(env.hdri_rotation_deg);
        if map.strength.to_bits() != strength.to_bits() || map.rotation_turns.to_bits() != rotation.to_bits() {
            let current = Arc::make_mut(map);
            current.strength = strength;
            current.rotation_turns = rotation;
        }
        map.clone()
    }
}

/// Geometry, material assignments and traversal data of a progressive
/// view. The underlying meshes and object transforms remain fixed while
/// the viewer changes lamps, world settings, images and bounce depth.
pub struct ProgressiveGeometry {
    tree: crate::bvh::CpuBvh,
    wide: OnceLock<Arc<Bvh4>>,
    contacts: OnceLock<Arc<crate::contact_pair::ContactPairs>>,
    materials: Vec<Material>,
    obj_inv: Vec<[[f32; 4]; 3]>,
    obj_tex: Vec<[f32; 6]>,
}

impl ProgressiveGeometry {
    /// Snapshot all geometry and material specifications for this frame.
    pub fn new(scene: &Scene, frame: &EvaluatedFrame) -> Self {
        let (raw, materials, ids) = render_tris(scene, frame);
        let tree = Bvh::build(raw);
        Self {
            tree: tree.into(),
            wide: OnceLock::new(),
            contacts: OnceLock::new(),
            materials,
            obj_inv: object_inverses(scene, frame, &ids),
            obj_tex: object_texspaces(scene, &ids),
        }
    }

    /// Apply the lighting and render settings of `scene` to this snapshot.
    /// Create a new snapshot for mesh, transform or material definition edits.
    pub fn prepare(self, scene: &Scene, max_bounces: u32, assets: &mut ProgressiveAssets) -> Progressive {
        Progressive::from_geometry(self, scene, max_bounces, assets)
    }
}

/// A scene prepared once for progressive CPU rendering: the BVH, materials, lights and world map are
/// built by [`Progressive::new`], then every [`Progressive::render_rows`] call traces `spp` more samples
/// per pixel for a band of rows, from any camera. Interactive viewers (browsers, where WebAssembly has no
/// threads) run one per worker, split the rows between them and keep the running sums, so the picture
/// refines while the camera rests and starts over when it moves. Same kernel, materials and lights as
/// [`render_pathtrace`] on the CPU, without adaptive sampling or the denoiser.
pub struct Progressive {
    ctx: Ctx<'static>,
    tris: usize,
    // Each worker can ask for many disjoint bands of the same camera.
    // Also remember a fully occupied film, to avoid retrying projection.
    background: Option<(CpuCam, Option<cpu_film::WorldTiles>)>,
}

impl Progressive {
    /// Keep the named lights out of glossy reflections (Blender's `visible_glossy` off): they still light
    /// surfaces, through their diffuse lobes only.
    pub fn hide_in_glossy(&mut self, scene: &Scene, ids: &[String]) {
        // `build_lights` makes one analytic light per scene light with energy, in order.
        let lit = scene.lights.iter().filter(|l| l.energy > 0.0);
        for (al, l) in self.ctx.lights.analytic.iter_mut().zip(lit) {
            al.glossy = !ids.iter().any(|id| *id == l.id);
            if al.glossy {
                al.hidden &= !neoblender_ir::RayVisibility::GLOSSY;
            } else {
                al.hidden |= neoblender_ir::RayVisibility::GLOSSY;
            }
        }
    }

    pub fn new(scene: &Scene, frame: &EvaluatedFrame, max_bounces: u32) -> Self {
        ProgressiveGeometry::new(scene, frame).prepare(scene, max_bounces, &mut ProgressiveAssets::default())
    }

    /// Release the current images and lighting while retaining geometry
    /// for the next preparation. The contact table depends on the stored
    /// material definitions, not texture pixels or lights.
    pub fn into_geometry(self) -> ProgressiveGeometry {
        let ctx = self.ctx;
        ProgressiveGeometry {
            tree: ctx.cpu_bvh.into_inner().expect("progressive CPU tree"),
            wide: ctx.bvh4,
            contacts: ctx.contacts,
            materials: ctx.mats.into_iter().map(|mi| mi.m).collect(),
            obj_inv: ctx.obj_inv,
            obj_tex: ctx.obj_tex,
        }
    }

    fn from_geometry(
        geometry: ProgressiveGeometry,
        scene: &Scene,
        max_bounces: u32,
        assets: &mut ProgressiveAssets,
    ) -> Self {
        let ProgressiveGeometry {
            tree,
            wide,
            contacts,
            materials,
            obj_inv,
            obj_tex,
        } = geometry;
        let bvh = tree.tree();
        let radius = bvh
            .nodes
            .first()
            .map_or(5.0, |root| 0.5 * len(sub(root.aabb_max, root.aabb_min)).max(1.0));
        let mut textures = assets.textures.clone().with_scene(scene);
        let mats: Vec<MatInfo> = materials.into_iter().map(|m| MatInfo::load(m, &mut textures)).collect();
        let env = assets.world(&scene.environment);
        let lights = build_lights(scene, &bvh.tris, radius, &mats, &env);
        let _ = tables();
        let tris = bvh.tris.len();
        let ctx = Ctx {
            tris: Vec::new(),
            cpu_bvh: OnceLock::from(tree),
            bvh4: wide,
            contacts,
            mats,
            obj_inv,
            obj_tex,
            env,
            lights,
            transport: Transport::resolve(scene),
            max_bounce: Transport::depth(scene, max_bounces),
            delta_glass: false,
            stratify_glass: false,
            sharp_caustics: false,
            pixel_spread: 0.002,
            camera_background: scene.environment.camera_background,
            camera_background_map: scene
                .environment
                .camera_background_map
                .as_ref()
                .and_then(|spec| textures.load(spec)),
            camera_basis: None,
            raster_fog: scene.environment.raster_fog.clone(),
            raster_ambient: scene
                .environment
                .raster_lighting
                .as_ref()
                .map_or([0.; 3], |r| r.ambient),
            raster_emission_visible: scene
                .environment
                .raster_lighting
                .as_ref()
                .is_some_and(|r| r.emission_visible_only),
            raster_direct_rough: scene
                .environment
                .raster_lighting
                .as_ref()
                .is_some_and(|r| r.direct_rough),
            volume_bounces: if physics_reference() {
                scene.environment.volume_bounces.min(4)
            } else {
                scene.cycles.map_or_else(
                    || source().map_or(scene.environment.volume_bounces.min(4), |s| s.volume),
                    |c| c.volume_bounces,
                )
            },
            fog_box: scene.environment.fog_box.clone(),
            fog_density: scene.environment.fog_density.max(0.0),
            fog_color: scene.environment.fog_color,
            fog_anisotropy: scene.environment.fog_anisotropy.clamp(-0.95, 0.95),
            _p: std::marker::PhantomData,
        };
        // Build the 4-wide BVH and the contact pairs now, so the first pass is not the slow one. Exact
        // coincident-contact resolution costs seconds per worker on large scenes in WebAssembly (OGIVE,
        // 375k triangles: ~20 s): past PROGRESSIVE_CONTACT_LIMIT triangles the viewer goes without it.
        if tris > PROGRESSIVE_CONTACT_LIMIT && ctx.contacts.get().is_none() {
            let _ = ctx.bvh4();
            let _ = ctx
                .contacts
                .set(Arc::new(crate::contact_pair::ContactPairs::none(tris)));
        }
        let _ = ctx.contact_pairs();
        Self {
            ctx,
            tris,
            background: None,
        }
    }

    /// Triangles in the prepared scene.
    pub fn triangles(&self) -> usize {
        self.tris
    }

    /// Trace samples `sample_base .. sample_base + spp` of every pixel in rows `y0 .. y1` of a `w` x `h`
    /// image. Returns the per-pixel sums (not averages), row-major from `y0`, 9 floats per pixel: linear
    /// scene-referred radiance RGB, then the denoiser guides albedo RGB and normal XYZ. Equal `seed` and
    /// sample indices give equal samples, so passes from different workers never repeat each other.
    #[allow(clippy::too_many_arguments)]
    pub fn render_rows(
        &mut self,
        cam: &ProgressiveCamera,
        w: u32,
        h: u32,
        y0: u32,
        y1: u32,
        spp: u32,
        seed: u32,
        sample_base: u32,
    ) -> Vec<f32> {
        let (w, h) = (w.max(1), h.max(1));
        self.ctx.pixel_spread = 2.0 * cam.half_h / h as f32;
        self.ctx.camera_basis = Some((cam.fwd, cam.right, cam.up, cam.half_w, cam.half_h));
        let c = CpuCam {
            w,
            h,
            win: Window::full(w, h),
            eye: cam.eye,
            fwd: cam.fwd,
            right: cam.right,
            up: cam.up,
            half_w: cam.half_w,
            half_h: cam.half_h,
            aperture: cam.aperture,
            focus: cam.focus.max(1e-3),
        };
        let y1 = y1.min(h);
        let rows = y1.saturating_sub(y0) as usize;
        let wu = w as usize;
        let mut out = vec![0.0f32; rows * wu * 9];
        let range = sample_base..sample_base.saturating_add(spp);
        if rows == 0 || range.is_empty() {
            return out;
        }
        if self.background.as_ref().is_none_or(|(last, _)| *last != c) {
            let tiles = cpu_film::WorldTiles::for_rows(&self.ctx, &c);
            self.background = Some((c, tiles));
        }
        let (c, tiles) = self.background.as_mut().unwrap();
        if let Some(bg) = tiles {
            bg.begin_band(range.clone());
        }
        let trace = CpuTrace::new(&self.ctx);
        for (r, py) in (y0..y1).enumerate() {
            for px in 0..wu {
                let offset = (r * wu + px) * 9;
                if let Some(bg) = tiles.as_ref().and_then(|t| t.at(py as usize * wu + px)) {
                    let sums = bg.accumulate::<false>(
                        &self.ctx,
                        c,
                        py as usize * wu + px,
                        seed,
                        range.clone(),
                        Default::default(),
                    );
                    out[offset..offset + 3].copy_from_slice(&sums.color);
                    out[offset + 3..offset + 6].copy_from_slice(&sums.albedo);
                    continue;
                }
                let mut sc = [0.0f32; 3];
                let mut sa = [0.0f32; 3];
                let mut sn = [0.0f32; 3];
                for si in range.clone() {
                    let (mut s, o, d) = c.ray(px, py as usize, seed, si);
                    let mut split = GlassSplitSample::default();
                    let p = trace_path::<false>(&trace, o, d, &mut s, &mut split, CpuGuideMode::Standard);
                    if p.l.iter().all(|v| v.is_finite()) {
                        sc = add(sc, p.l);
                    }
                    sa = add(sa, p.albedo);
                    sn = add(sn, p.normal);
                }
                out[offset..offset + 3].copy_from_slice(&sc);
                out[offset + 3..offset + 6].copy_from_slice(&sa);
                out[offset + 6..offset + 9].copy_from_slice(&sn);
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CpuGuideMode {
    Off,
    Standard,
    Hdr,
}

impl CpuGuideMode {
    fn for_render(ctx: &Ctx, guides: bool) -> Self {
        if !guides {
            Self::Off
        } else if cpu_hdr_guide(ctx) {
            Self::Hdr
        } else {
            Self::Standard
        }
    }
}

struct CpuGuidePlanes {
    albedo: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
}

type CpuGuideChunk<'a> = (&'a mut [[f32; 3]], &'a mut [[f32; 3]]);

impl CpuGuidePlanes {
    fn new(pixels: usize, mode: CpuGuideMode) -> Self {
        let n = if mode == CpuGuideMode::Off { 0 } else { pixels };
        Self {
            albedo: vec![[0.; 3]; n],
            normal: vec![[0.; 3]; n],
        }
    }

    // Zipping against a zero-length plane would also drop all radiance
    // chunks. Emit one empty option per work item for a color-only render.
    fn chunks(&mut self, span: usize, count: usize) -> impl IndexedParallelIterator<Item = Option<CpuGuideChunk<'_>>> {
        self.chunks_in(0..self.albedo.len(), span, count)
    }

    fn chunks_in(
        &mut self,
        range: std::ops::Range<usize>,
        span: usize,
        count: usize,
    ) -> impl IndexedParallelIterator<Item = Option<CpuGuideChunk<'_>>> {
        use rayon::iter::Either;
        if self.albedo.is_empty() {
            Either::Left((0..count).into_par_iter().map(|_| None))
        } else {
            Either::Right(
                self.albedo[range.clone()]
                    .par_chunks_mut(span)
                    .zip(self.normal[range].par_chunks_mut(span))
                    .map(Some),
            )
        }
    }
}

#[test]
fn cpu_raw_window_keeps_radiance_without_guide_storage() {
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(
            r##"
env("studio_softbox")
floor = plane(5, 5) | mat("checker")
ball = sphere(0.5, segs=16, rings=10) | ground() | mat("clear_glass", roughness=0.02)
cam("hero", pos=(1.5,-2.3,1.4), target=(0,0,0.35), lens=42, dof_fstop=2.8, dof_focus=3.0)
"##,
            true,
        )
        .unwrap();
    let scene = &session.scene;
    let frame = neoblender_kernel::evaluate_frame(scene, 0.);
    let opts = PathTraceOptions {
        width: 45,
        height: 39,
        device: RenderDevice::Cpu,
        ..Default::default()
    };
    let (ctx, cam, aperture, focus) = prepare_still(scene, &frame, &opts, true, true, |_, _| {});
    let win = Window::new(
        45,
        39,
        Some(PixelRect {
            x: 5,
            y: 8,
            w: 33,
            h: 21,
        }),
    );
    for (spp, adaptive) in [
        (4, None),
        (37, Some(crate::adaptive::Adaptive::new(37, 0.02, 4).unwrap())),
    ] {
        let render = |guides| {
            render_cpu(
                &ctx,
                win,
                CpuSamples::still(&ctx, spp, 0),
                77,
                cam.eye,
                cam.fwd,
                cam.right,
                cam.up,
                cam.half_w,
                cam.half_h,
                aperture,
                focus,
                adaptive,
                guides,
                None,
            )
        };
        let (rgb, a, n) = render(false);
        assert_eq!(rgb.len(), 33 * 21);
        assert_eq!((a.capacity(), n.capacity()), (0, 0));
        let (guided, a, n) = render(true);
        assert_eq!((a.len(), n.len()), (rgb.len(), rgb.len()));
        assert!(a.iter().flatten().any(|v| *v > 0.));
        assert!(n.iter().flatten().any(|v| *v != 0.));
        assert!(rgb == guided, "guide selection changed radiance at {spp} spp");
    }
}

#[test]
fn cpu_spans_keep_film_coordinates_and_adaptive_guide_sums() {
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(
            r#"
env("studio_softbox")
floor = plane(4, 4) | mat("checker")
ball = sphere(0.5, segs=16, rings=12) | ground() | mat("gold", roughness=0.04)
cam("hero", pos=(1.5,-2.3,1.4), target=(0,0,0.35), lens=42, dof_fstop=2.8, dof_focus=3)
"#,
            true,
        )
        .unwrap();
    let scene = &session.scene;
    let frame = neoblender_kernel::evaluate_frame(scene, 0.);
    let opts = PathTraceOptions {
        width: 79,
        height: 39,
        device: RenderDevice::Cpu,
        ..Default::default()
    };
    let (ctx, cam, aperture, focus) = prepare_still(scene, &frame, &opts, true, true, |_, _| {});
    let render = |win, adaptive| {
        let (c, a, n) = render_cpu(
            &ctx,
            win,
            CpuSamples::still(&ctx, if adaptive { 37 } else { 3 }, 0),
            77,
            cam.eye,
            cam.fwd,
            cam.right,
            cam.up,
            cam.half_w,
            cam.half_h,
            aperture,
            focus,
            if adaptive {
                crate::adaptive::Adaptive::new(37, 0.02, 4)
            } else {
                None
            },
            true,
            None,
        );
        [c, a, n]
    };
    let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
    let (one, many) = (pool(1), pool(4));
    let full = one.install(|| render(Window::full(79, 39), false));
    for (x, y, w, h) in [(7, 17, 67, 1), (11, 15, 61, 9), (2, 10, 3, 27), (67, 36, 20, 4)] {
        let win = Window::new(79, 39, Some(PixelRect { x, y, w, h }));
        let cropped = many.install(|| render(win, false));
        for (source, part) in full.iter().zip(cropped) {
            assert_eq!(part.len(), (win.w * win.h) as usize);
            for (row, pixels) in part.chunks(win.w as usize).enumerate() {
                let first = (row + win.y as usize) * 79 + win.x as usize;
                assert_eq!(pixels, &source[first..first + pixels.len()]);
            }
        }
        // Adaptive dilation is local to the crop. Compare the same region
        // using different worker counts and therefore different span sizes.
        assert!(one.install(|| render(win, true)) == many.install(|| render(win, true)));
    }
}

fn wants_ideal_guide(m: &MatInfo) -> bool {
    m.m.roughness <= GUIDE_ROUGHNESS && (m.m.transmission > 0.5 || m.m.metallic > 0.5)
}

/// Pinhole / thin-lens camera of the CPU still renderer. `w x h` is the frame; the traced pixels are those of
/// `win` (the whole frame unless a region is rendered), addressed by frame coordinates.
#[derive(PartialEq)]
struct CpuCam {
    w: u32,
    h: u32,
    win: Window,
    eye: [f32; 3],
    fwd: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    half_w: f32,
    half_h: f32,
    aperture: f32,
    focus: f32,
}

impl CpuCam {
    fn from_rays(win: Window, rays: &crate::haze::CameraRays, aperture: f32, focus: f32) -> Self {
        Self {
            w: win.film_w,
            h: win.film_h,
            win,
            eye: rays.eye,
            fwd: rays.fwd,
            right: rays.right,
            up: rays.up,
            half_w: rays.half_w,
            half_h: rays.half_h,
            aperture,
            focus,
        }
    }

    // One task per scanline leaves most workers idle on short, wide
    // windows. Split those into flat spans. A span may cross
    // a row boundary, so derive the frame coordinates from the pixel index.
    fn work_span(&self) -> usize {
        let (w, h) = (self.win.w as usize, self.win.h as usize);
        let jobs = rayon::current_num_threads() * 8;
        if h >= jobs || w <= 8 {
            w
        } else {
            (w * h).div_ceil(jobs).max(8).min(w)
        }
    }

    #[inline]
    fn frame_xy(&self, i: usize) -> (usize, usize) {
        let width = self.win.w as usize;
        (self.win.x as usize + i % width, self.win.y as usize + i / width)
    }

    /// Camera direction through the film point (fx, fy) in pixels.
    #[inline]
    fn dir(&self, fx: f32, fy: f32) -> [f32; 3] {
        let sx = (2.0 * fx / self.w as f32 - 1.0) * self.half_w;
        let sy = (1.0 - 2.0 * fy / self.h as f32) * self.half_h;
        normalize(add(add(self.fwd, scale(self.right, sx)), scale(self.up, sy)))
    }

    /// Ray through the film point for lens sample (u, v).
    #[inline]
    fn lens(&self, dir: [f32; 3], u: f32, v: f32) -> ([f32; 3], [f32; 3]) {
        if self.aperture > 0.0 {
            let (dx, dy) = sample_disk(u, v);
            let lens = add(
                scale(self.right, dx * self.aperture),
                scale(self.up, dy * self.aperture),
            );
            let ft = self.focus / dot(dir, self.fwd).max(1e-6);
            let pf = add(self.eye, scale(dir, ft));
            let ro = add(self.eye, lens);
            (ro, normalize(sub(pf, ro)))
        } else {
            (self.eye, dir)
        }
    }

    /// Camera sample `si` of pixel (px, py): the pixel's sampler (past the four camera dimensions) and the ray.
    #[inline]
    fn ray(&self, px: usize, py: usize, seed: u32, si: u32) -> (Sampler, [f32; 3], [f32; 3]) {
        let mut s = Sampler::new(px as u32, py as u32, seed, si);
        let uc = s.next4();
        let fx = px as f32 + 0.5 + filter_offset(uc[0]);
        let fy = py as f32 + 0.5 + filter_offset(uc[1]);
        let (o, d) = self.lens(self.dir(fx, fy), uc[2], uc[3]);
        (s, o, d)
    }
}

// All pixels use the same lens samples and subpixel offsets. Choose the
// pattern once per render, including for scenes with many alpha textures.
fn ideal_guide_samples(mats: &[MatInfo], mode: CpuGuideMode) -> Vec<[f32; 4]> {
    if mode != CpuGuideMode::Standard || !mats.iter().any(wants_ideal_guide) {
        return Vec::new();
    }
    let has_transm = mats.iter().any(|m| m.m.transmission > 1e-5);
    let has_transp = mats
        .iter()
        .any(|m| m.transparency > 0.0 || m.maps.as_ref().is_some_and(|mp| mp.has_alpha()));
    let count = if !has_transm || has_transp { 2 } else { 8 };
    (0..count)
        .map(|si| {
            let [x, y, u, v] = Sampler::new(0, 0, 0x41f236a9, si).next4();
            [filter_offset(x), filter_offset(y), u, v]
        })
        .collect()
}

/// Recompute the guide AOVs of pixels whose center ray sees smooth glass or mirror.
/// Return the albedo and normal sums scaled to the pixel's actual sample count.
fn cpu_ideal_guide(
    ctx: &Ctx,
    cam: &CpuCam,
    px: usize,
    py: usize,
    samples: &[[f32; 4]],
    n: f32,
    observed: Option<cpu_samples::Targets>,
) -> Option<([f32; 3], [f32; 3])> {
    let selected = match observed {
        Some(targets) => targets.guide(),
        None => {
            let dir = cam.dir(px as f32 + 0.5, py as f32 + 0.5);
            let center = intersect(ctx.bvh4(), cam.eye, dir, f32::INFINITY, u32::MAX)?;
            wants_ideal_guide(&ctx.mats[ctx.cpu_tris()[center.tri as usize].mat_idx as usize])
        }
    };
    if !selected {
        return None;
    }
    let mut sa = [0.0f32; 3];
    let mut sn = [0.0f32; 3];
    for &[dx, dy, u, v] in samples {
        let fx = px as f32 + 0.5 + dx;
        let fy = py as f32 + 0.5 + dy;
        let (o, d) = cam.lens(cam.dir(fx, fy), u, v);
        let first = intersect(ctx.bvh4(), o, d, f32::INFINITY, u32::MAX);
        let (a, nn) = specular_guide(ctx, o, d, first);
        sa = add(sa, a);
        sn = add(sn, nn);
    }
    let weight = n / samples.len() as f32;
    Some((scale(sa, weight), scale(sn, weight)))
}

/// CPU still render with adaptive sampling (crate::adaptive): every active pixel takes the samples up to the next
/// convergence check, then the shared criterion and neighbourhood rule decide which pixels continue. Each pixel's
/// samples are the same Sobol indices as without adaptive sampling; it just stops earlier.
fn render_cpu_adaptive(
    ctx: &Ctx,
    cam: &CpuCam,
    mut samples: CpuSamples,
    seed: u32,
    mode: CpuGuideMode,
    ideal: &[[f32; 4]],
    a: crate::adaptive::Adaptive,
    layers: &mut impl cpu_lightmix::Layers,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    #[derive(Clone, Copy, Default)]
    struct Px {
        c: [f32; 3],
        half: [f32; 3],
        count: u32,
    }
    let (wu, hu) = (cam.win.w as usize, cam.win.h as usize);
    let span = cam.work_span();
    let count = (wu * hu).div_ceil(span);
    // Keep guide sums in their final planes, outside the convergence
    // state. This also avoids allocating either plane for raw renders.
    let mut planes = CpuGuidePlanes::new(wu * hu, mode);
    let spp = samples.base.end;
    samples.prepare_adaptive(ctx, cam);
    let mut px = vec![Px::default(); wu * hu];
    let mut active = vec![true; wu * hu];
    let trace = CpuTrace::new(ctx);
    let mut world = layers.world_tiles(ctx, cam, mode);
    let mut done = 0u32;
    while done < spp {
        let stop = a.next_stop(done, spp);
        if let Some(world) = &mut world {
            world.advance::<true>(done..stop);
        }
        px.par_chunks_mut(span)
            .zip(active.par_chunks(span))
            .zip(planes.chunks(span, count))
            .zip(layers.bands(span, count))
            .enumerate()
            .for_each(|(chunk, (((row, act), mut guides), mut band))| {
                for (x, p) in row.iter_mut().enumerate() {
                    if !act[x] {
                        continue;
                    }
                    if band.empty(x) {
                        // Retain exactly the convergence behaviour of zero
                        // radiance paths, including the neighbour test.
                        p.count = stop;
                        continue;
                    }
                    let index = chunk * span + x;
                    if let Some(sky) = world.as_ref().and_then(|w| w.at(index)) {
                        let prefix = cpu_film::WorldSums {
                            color: p.c,
                            half: p.half,
                            albedo: guides.as_ref().map_or([0.; 3], |(a, _)| a[x]),
                            ..Default::default()
                        };
                        let sum = sky.accumulate::<true>(ctx, cam, index, seed, done..stop, prefix);
                        p.c = sum.color;
                        p.half = sum.half;
                        p.count = stop;
                        band.world_sums(x, sum.color, sum.depth);
                        if let Some((a, _)) = guides.as_mut() {
                            a[x] = sum.albedo;
                        }
                        continue;
                    }
                    let (fx, fy) = cam.frame_xy(index);
                    // Continue the same Sobol prefix on the last pass. All
                    // pixels still participate in the usual neighbor checks.
                    let stop = if stop == spp {
                        samples.extra(index).unwrap_or(stop)
                    } else {
                        stop
                    };
                    band.pixel(x);
                    for si in done..stop {
                        let (mut s, o, d) = cam.ray(fx, fy, seed, si);
                        let r = trace_recorded::<false>(
                            &trace,
                            o,
                            d,
                            &mut s,
                            &mut GlassSplitSample::default(),
                            mode,
                            &mut band,
                        );
                        p.c = add(p.c, r.l);
                        if crate::adaptive::is_class_a(si) {
                            p.half = add(p.half, r.l);
                        }
                        if let Some((a, n)) = guides.as_mut() {
                            a[x] = add(a[x], r.albedo);
                            n[x] = add(n[x], r.normal);
                        }
                    }
                    p.count = stop;
                }
            });
        done = stop;
        if done < spp && a.is_check(done) {
            let own: Vec<bool> = px
                .par_iter()
                .zip(active.par_iter())
                .map(|(p, &act)| !act || a.converged(p.c, p.half, p.count as f32))
                .collect();
            let conv = crate::adaptive::dilate(wu, hu, &own);
            for (i, (act, conv)) in active.iter_mut().zip(conv).enumerate() {
                *act &= !conv || samples.extra(i).is_some();
            }
            let n_active = active.iter().filter(|&&x| x).count();
            if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                eprintln!(
                    "hb: adaptive after {done:4} spp: {:5.1}% of pixels still active",
                    100.0 * n_active as f64 / active.len().max(1) as f64
                );
            }
            if n_active == 0 {
                break;
            }
        }
    }
    let mut color = vec![[0.0f32; 3]; wu * hu];
    color
        .par_chunks_mut(span)
        .zip(planes.chunks(span, count))
        .zip(layers.bands(span, count))
        .enumerate()
        .for_each(|(chunk, ((rc, mut guides), mut band))| {
            for x in 0..rc.len() {
                let index = chunk * span + x;
                let p = &px[index];
                let n = band.adaptive_samples(x, p.count.max(1), spp, || {
                    cpu_film::extra_hits(&trace, cam, index, seed, p.count..spp)
                }) as f32;
                rc[x] = scale(p.c, 1.0 / n);
                band.normalize(x, 1.0 / n);
                if let Some((ra, rn)) = guides.as_mut() {
                    if !ideal.is_empty() && world.as_ref().and_then(|w| w.at(index)).is_none() {
                        let (fx, fy) = cam.frame_xy(index);
                        if let Some((ga, gn)) = cpu_ideal_guide(ctx, cam, fx, fy, ideal, n, samples.targets(index)) {
                            ra[x] = ga;
                            rn[x] = gn;
                        }
                    }
                    ra[x] = scale(ra[x], 1.0 / n);
                    rn[x] = scale(rn[x], 1.0 / n);
                }
            }
        });
    (color, planes.albedo, planes.normal)
}

fn prepare_cpu_tables(ctx: &Ctx) {
    // Build contact data before workers enter the pixel loop. Its own
    // parallel queries need the pool free of threads waiting on OnceLock.
    let _ = ctx.contact_pairs();
    // Load once before launching pixel jobs. Otherwise an empty cache can
    // start the same parallel build on many Rayon workers at first hit.
    if ctx.transport.directional == 0 && reciprocal_bsdf() {
        if ctx
            .mats
            .iter()
            .any(|m| m.m.metallic > WEIGHT_CUTOFF && m.m.anisotropic == 0.)
        {
            conductor::data();
        }
        if ctx
            .mats
            .iter()
            .any(|m| m.m.clearcoat > WEIGHT_CUTOFF && m.m.metallic < 1.)
        {
            coat::data();
        }
        if ctx
            .mats
            .iter()
            .any(|m| m.m.transmission > WEIGHT_CUTOFF && m.m.ior != 1.)
        {
            crate::microfacet::reflection_tables();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_cpu(
    ctx: &Ctx,
    win: Window,
    samples: CpuSamples,
    seed: u32,
    eye_f: [f32; 3],
    fwd_f: [f32; 3],
    right_f: [f32; 3],
    up_f: [f32; 3],
    half_w: f32,
    half_h: f32,
    aperture: f32,
    focus: f32,
    adaptive: Option<crate::adaptive::Adaptive>,
    guides: bool,
    lens: Option<&mut defocus::Film>,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    prepare_cpu_tables(ctx);
    let split = neoblender_ir::envvar::var_os("GLASS_SPLIT");
    let mode = CpuGuideMode::for_render(ctx, guides);
    let ideal = ideal_guide_samples(&ctx.mats, mode);
    let cam = CpuCam {
        w: win.film_w,
        h: win.film_h,
        win,
        eye: eye_f,
        fwd: fwd_f,
        right: right_f,
        up: up_f,
        half_w,
        half_h,
        aperture,
        focus,
    };
    if let Some(path) = split {
        return render_cpu_impl::<true>(ctx, &cam, samples, seed, Some(path), mode, &ideal, &mut ());
    }
    if let Some(lens) = lens.filter(|_| guides && cam.aperture > 0. && cam.focus > 0.) {
        *lens = defocus::Film::new(&cam, true);
        if let Some(a) = adaptive {
            render_cpu_adaptive(ctx, &cam, samples, seed, mode, &ideal, a, lens)
        } else {
            render_cpu_impl::<false>(ctx, &cam, samples, seed, None, mode, &ideal, lens)
        }
    } else if let Some(a) = adaptive {
        render_cpu_adaptive(ctx, &cam, samples, seed, mode, &ideal, a, &mut ())
    } else {
        render_cpu_impl::<false>(ctx, &cam, samples, seed, None, mode, &ideal, &mut ())
    }
}

fn render_cpu_impl<const SPLIT: bool>(
    ctx: &Ctx,
    cam: &CpuCam,
    samples: CpuSamples,
    seed: u32,
    split_path: Option<std::ffi::OsString>,
    mode: CpuGuideMode,
    ideal: &[[f32; 4]],
    layers: &mut impl cpu_lightmix::Layers,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let spp = samples.base.end - samples.base.start;
    let win = cam.win;
    let (w, h) = (win.w, win.h);
    let wu = w as usize;
    let npx = wu * h as usize;
    let mut color = vec![[0.0f32; 3]; npx];
    let mut planes = CpuGuidePlanes::new(npx, mode);
    // The optional diagnostic allocates three component estimators. Rows are
    // exclusive to rayon workers; the normal CPU renderer allocates none.
    let split_rows = SPLIT.then(|| {
        (0..h)
            .map(|_| std::sync::Mutex::new(vec![GlassSplitPixel::default(); wu]))
            .collect::<Vec<_>>()
    });
    let inv_spp = 1.0 / spp as f32;
    let primary = ctx.volume_bounces > 0
        && ctx.fog_box.as_ref().is_some_and(|b| b.liquid.is_some())
        && !physics_unclamped()
        && spp >= 16;
    let mesh = ctx
        .fog_box
        .as_ref()
        .and_then(|b| b.liquid.as_ref())
        .is_some_and(|l| l.interfaces.is_some());
    let step = volume::pilot_samples(mesh);
    // The diagnostic and volume history own whole rows.
    let span = if SPLIT || primary { wu } else { cam.work_span() };
    let count = npx.div_ceil(span);
    let trace = CpuTrace::new(ctx);
    let mut world = if SPLIT {
        None
    } else {
        layers.world_tiles(ctx, cam, mode)
    };
    if let Some(world) = &mut world {
        world.advance::<false>(samples.base.clone());
    }
    let stride = if primary { wu } else { 1 };
    let mut history = vec![volume::PrimaryHistory::default(); count * stride];
    let mut prior = vec![];
    let mut start = 0;
    while start < spp {
        let end = if !primary || start >= 128 {
            spp
        } else {
            (2 * start).max(step).min(spp)
        };
        color
            .par_chunks_mut(span)
            .zip(planes.chunks(span, count))
            .zip(history.par_chunks_mut(stride))
            .zip(layers.bands(span, count))
            .enumerate()
            .for_each(|(chunk, (((rc, mut guides), history_row), mut band))| {
                let mut split_row = split_rows.as_ref().map(|rows| rows[chunk].lock().unwrap());
                for px in 0..rc.len() {
                    if band.empty(px) {
                        continue;
                    }
                    let index = chunk * span + px;
                    if let Some(sky) = world.as_ref().and_then(|w| w.at(index)) {
                        let sum =
                            sky.accumulate::<false>(ctx, cam, index, seed, samples.base.clone(), Default::default());
                        rc[px] = scale(sum.color, inv_spp);
                        band.world_sums(px, sum.color, sum.depth);
                        band.normalize(px, inv_spp);
                        if let Some((ra, _)) = guides.as_mut() {
                            ra[px] = scale(sum.albedo, inv_spp);
                        }
                        continue;
                    }
                    let (fx, fy) = cam.frame_xy(index);
                    let mut sc = rc[px];
                    let (mut sa, mut sn) = guides.as_ref().map_or(([0.; 3], [0.; 3]), |(a, n)| (a[px], n[px]));
                    band.pixel(px);
                    let mut stats = split_row.as_ref().map_or_else(GlassSplitPixel::default, |row| row[px]);
                    let (range, targets) = samples.at(ctx, cam, index);
                    let local = range.end - range.start;
                    let finish = if end == spp { local } else { end.min(local) };
                    for si in start..finish {
                        let (mut s, o, d) = cam.ray(fx, fy, seed, range.start + si);
                        let mut path_split = GlassSplitSample::default();
                        if primary {
                            path_split.primary.prior = Some(if start == 0 { [-1.; 3] } else { prior[index] });
                        }
                        let r = trace_recorded::<SPLIT>(&trace, o, d, &mut s, &mut path_split, mode, &mut band);
                        if primary && end < spp {
                            history_row[px].record(&path_split.primary, r.l);
                        }
                        sc = add(sc, r.l);
                        if guides.is_some() {
                            sa = add(sa, r.albedo);
                            sn = add(sn, r.normal);
                        }
                        if SPLIT {
                            stats.add(&r, &path_split);
                        }
                    }
                    if end == spp && !ideal.is_empty() {
                        if let Some((ga, gn)) = cpu_ideal_guide(ctx, cam, fx, fy, ideal, local as f32, targets) {
                            sa = ga;
                            sn = gn;
                        }
                    }
                    let inv_spp = if end != spp {
                        1.
                    } else {
                        let weight = band.color_samples(px, local);
                        if weight == spp {
                            inv_spp
                        } else {
                            1. / weight as f32
                        }
                    };
                    if end == spp {
                        band.normalize(px, inv_spp);
                    }
                    rc[px] = scale(sc, inv_spp);
                    if let Some((ra, rn)) = guides.as_mut() {
                        ra[px] = scale(sa, inv_spp);
                        rn[px] = scale(sn, inv_spp);
                    }
                    if let Some(row) = split_row.as_mut() {
                        if end == spp {
                            stats.finish(local);
                        }
                        row[px] = stats;
                    }
                }
            });
        if end < spp {
            prior = volume::primary_priors(&history, wu);
        }
        start = end;
    }
    if let (Some(rows), Some(prefix)) = (split_rows, split_path) {
        // Pixel-major, then branch-major (Other, Reflection, Transmission):
        // color RGB, E[luminance^2], conditional guide albedo RGB,
        // conditional guide normal RGB, guide sample count. f32 little-endian.
        let mut bytes = Vec::with_capacity(20 + npx * 3 * 11 * 4);
        bytes.extend_from_slice(b"NBG1");
        for v in [w, h, spp, 3] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for row in rows {
            for px in row.into_inner().unwrap() {
                for k in 0..3 {
                    for v in px.color[k]
                        .into_iter()
                        .chain([px.lum2[k]])
                        .chain(px.albedo[k])
                        .chain(px.normal[k])
                        .chain([px.guide_n[k]])
                    {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        let mut path = std::path::PathBuf::from(prefix);
        path.as_mut_os_string().push(".glass.aov");
        if let Err(e) = std::fs::write(&path, bytes) {
            eprintln!("nb: NB_GLASS_SPLIT: {e}");
        }
    }
    (color, planes.albedo, planes.normal)
}

/// Start initialising the Metal path tracer (device, shader, tables) on a background thread, so the first
/// render does not pay for it. No-op when `HB_DEVICE=cpu` or without Metal.
pub fn prewarm_gpu() {
    prewarm_gpu_for_still(true, 1, 1);
}

/// Overlap a one-shot render's device start-up with scene evaluation. Skip
/// denoiser compilation when this request cannot use the preview network.
/// Scene-dependent decisions (e.g. glass) are still made after evaluation.
pub fn prewarm_gpu_for_still(denoise: bool, samples: u32, pixels: usize) {
    #[cfg(not(target_os = "macos"))]
    let _ = (denoise, samples, pixels);
    #[cfg(feature = "cuda")]
    if RenderDevice::Auto.resolve() != RenderDevice::Cpu {
        std::thread::spawn(|| {
            let _ = crate::cuda_pt::device_name();
        });
    }
    #[cfg(target_os = "macos")]
    if RenderDevice::Auto.resolve() != RenderDevice::Cpu && !crate::metal_pt::disabled() {
        std::thread::spawn(move || {
            let _ = crate::metal_pt::device_name();
            if denoise && !denoise_disabled_by_env() && pick_denoiser(true, samples, pixels, false) == Denoiser::MetalNn
            {
                let _ = crate::metal_nn::prewarm();
            }
        });
    }
}

/// Setup for long-running processes (MCP / HTTP servers, many-frame renders): prewarm the GPU tracer and
/// let OIDN move to the GPU per image size once its kernels are built in the background.
pub fn prepare_persistent() {
    prepare_resident();
    crate::oidn::enable_gpu_assist();
}

/// Output-neutral warm-up for a resident process whose renders must stay byte-identical to a fresh one-shot
/// process (`neoblender daemon`): start every GPU back end now, without any switch that changes which device or
/// denoiser a render picks (unlike [`prepare_persistent`], whose OIDN GPU assist does). Device back ends hook
/// their start-up in here (through [`prewarm_gpu`]); callers that need the warm-up finished render once afterwards.
pub fn prepare_resident() {
    prewarm_gpu();
}

/// Undo the per-process switches of [`prepare_persistent`], so the next render picks devices and denoisers
/// exactly as a fresh one-shot process would. Warm devices and caches stay. Used by the CLI daemon between
/// requests (an `--mp4-pathtrace` request calls [`prepare_persistent`]).
pub fn leave_persistent() {
    crate::oidn::disable_gpu_assist();
}

/// Denoise linear HDR `color` with OIDN's "fast" RT network running as Metal compute kernels (macOS).
/// Returns the denoised image and the GPU time of the denoise command buffer in ms.
pub fn denoise_metal_nn(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
) -> Result<(Vec<[f32; 3]>, f64), String> {
    #[cfg(target_os = "macos")]
    {
        crate::metal_nn::denoise(w, h, color, albedo, normal)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (w, h, color, albedo, normal);
        Err("the Metal denoiser needs macOS".into())
    }
}

/// Name of the Metal GPU the path tracer would use, if any.
pub fn gpu_device_name() -> Option<String> {
    #[cfg(target_os = "macos")]
    if let Some(n) = crate::metal_pt::device_name() {
        return Some(n);
    }
    #[cfg(feature = "cuda")]
    if let Some(n) = crate::cuda_pt::device_name() {
        return Some(n);
    }
    None
}

/// Whether a GPU path tracer (Metal on macOS, OptiX with `--features cuda`) can run here. On macOS this is assumed
/// (the Metal device is probed lazily, as before); the NVIDIA backend is initialised by this call.
pub(crate) fn gpu_backend_available() -> bool {
    #[cfg(target_os = "macos")]
    if !crate::metal_pt::disabled() {
        return true;
    }
    #[cfg(feature = "cuda")]
    if crate::cuda_pt::available() {
        return true;
    }
    false
}

/// Denoise NVIDIA renders on the GPU (OIDN on the CUDA device, or the OptiX AOV denoiser; see
/// `cuda_pt::pick_denoiser`) unless `HB_DENOISER` asks for A-Trous / none.
#[cfg(feature = "cuda")]
fn cuda_gpu_denoise() -> bool {
    !matches!(
        neoblender_ir::envvar::var("DENOISER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "atrous" | "a-trous" | "guided" | "none" | "off" | "0"
    )
}

/// An image a GPU tracer already denoised: the HDR pixels, the wall time and the denoiser's input scale.
struct PreDenoised {
    hdr: Vec<[f32; 3]>,
    ms: f64,
    scale: Option<f32>,
}

/// Optional data available to a display filter in addition to the raw planes.
enum FilterInput {
    Ready(PreDenoised),
    Guides { aperture: Vec<u8>, shutter: Vec<u8> },
}

#[derive(Default)]
struct FilmState<'a> {
    lens: defocus::Film,
    shutter: Vec<u8>,
    accumulator: Option<&'a mut FilmMean>,
}

/// The Metal UNet on CPU-side buffers with an optional fixed input scale; returns the image and the scale used.
fn metal_nn_scaled(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
    scale: Option<f32>,
) -> Result<(Vec<[f32; 3]>, f32), String> {
    #[cfg(target_os = "macos")]
    {
        crate::metal_nn::denoise_scaled(w, h, color, albedo, normal, scale).map(|(v, _, s)| (v, s))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (w, h, color, albedo, normal, scale);
        Err("the Metal denoiser needs macOS".into())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Still,
    // Sparse temporal observations share the still colour network.
    TemporalKey,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    Capture,
    Interactive,
    Quality,
}

impl Output {
    fn edit(quality: bool) -> Self {
        if quality {
            return Self::Quality;
        }
        match neoblender_ir::envvar::var("CORE_RELIGHT").as_deref() {
            Ok("quality") => Self::Quality,
            Ok("capture") => Self::Still,
            _ => Self::Interactive,
        }
    }

    fn filter(self, metal: bool, spp: u32, pixels: usize, transmissive: bool) -> Denoiser {
        if matches!(self, Self::Interactive | Self::Quality)
            && metal
            && ["DENOISER", "OIDN_DEVICE", "OIDN_QUALITY", "OIDN_PREFILTER"]
                .iter()
                .all(|key| neoblender_ir::envvar::var_os(key).is_none())
        {
            if self == Self::Interactive && spp <= NN_MAX_SPP && pixels <= NN_MAX_PIXELS {
                return Denoiser::MetalNn;
            }
            return Denoiser::OidnQuality;
        }
        pick_denoiser(metal, spp, pixels, transmissive)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OidnDevice {
    Primary,
    Assist,
    PreferMetal,
    PreferMetalCleanGuides,
    PreferMetalPlane,
    PreferMetalBalancedGuides,
    // Only compress quiet margins. Use the accurate network for both
    // auxiliary images on a packed frame and on a full-frame fallback.
    PreferMetalPacked,
    // Only on a detected band with both guides at the final (128+) budget.
    // Keep the normal input, skip its RT prefilter, and prefilter albedo.
    PreferMetalAlbedo,
    Edit,
}

// Only opt-in, high-quality Metal stills select these guide policies.
// Respect explicit OIDN overrides. Low-sample packing requires a second opt-in,
// and only applies to full-frame, high-quality stills with a viable band.
fn still_guide_policy(
    transmission: bool,
    spp: u32,
    mode: Option<&str>,
    explicit: bool,
    full: bool,
    low: bool,
) -> OidnDevice {
    if low && !explicit && full && spp >= 4 {
        match mode {
            Some("albedo") => return OidnDevice::PreferMetalAlbedo,
            Some("packed") => return OidnDevice::PreferMetalPacked,
            _ => {}
        }
    }
    if explicit || spp < 64 {
        return OidnDevice::PreferMetal;
    }
    match (mode, transmission) {
        (Some("albedo"), _) if full && spp >= 128 => OidnDevice::PreferMetalAlbedo,
        (Some("packed"), _) if full => OidnDevice::PreferMetalPacked,
        (Some("clean"), false) => OidnDevice::PreferMetalCleanGuides,
        (Some("selective"), false) if full => OidnDevice::PreferMetalPlane,
        (Some("selective"), true) if full && spp >= 128 => OidnDevice::PreferMetalBalancedGuides,
        _ => OidnDevice::PreferMetal,
    }
}

#[test]
fn still_guides_lower_budget_keeps_explicit_overrides_and_window_fallbacks() {
    use OidnDevice::*;
    for glass in [false, true] {
        for samples in [1, 3, 4, 16, 32, 64, 96, 128] {
            for (mode, expected) in [("albedo", PreferMetalAlbedo), ("packed", PreferMetalPacked)] {
                let select = |explicit, full| still_guide_policy(glass, samples, Some(mode), explicit, full, true);
                assert_eq!(select(true, true), PreferMetal);
                assert_eq!(select(false, false), PreferMetal);
                assert_eq!(select(false, true), if samples < 4 { PreferMetal } else { expected });
            }
            for mode in [None, Some("selective"), Some("clean"), Some("unknown")] {
                assert_eq!(
                    still_guide_policy(glass, samples, mode, false, true, true),
                    still_guide_policy(glass, samples, mode, false, true, false)
                );
            }
        }
    }
}

#[test]
fn still_guides_require_opt_in_and_respect_explicit_controls() {
    use OidnDevice::*;
    for glass in [true, false] {
        for n in [1, 63, 64, 127, 128, 8192] {
            for mode in [
                None,
                Some("full"),
                Some("clean"),
                Some("selective"),
                Some("packed"),
                Some("albedo"),
                Some("unknown"),
            ] {
                for full in [true, false] {
                    assert_eq!(still_guide_policy(glass, n, mode, true, full, false), PreferMetal);
                    let policy = still_guide_policy(glass, n, mode, false, full, false);
                    let eligible = mode == Some("selective") && n >= 64 && full;
                    assert_eq!(
                        policy == PreferMetalCleanGuides,
                        mode == Some("clean") && !glass && n >= 64
                    );
                    assert_eq!(policy == PreferMetalBalancedGuides, eligible && glass && n >= 128);
                    assert_eq!(policy == PreferMetalPlane, eligible && !glass);
                    assert_eq!(policy == PreferMetalAlbedo, mode == Some("albedo") && n >= 128 && full);
                    assert_eq!(policy == PreferMetalPacked, mode == Some("packed") && n >= 64 && full);
                    assert!(matches!(
                        policy,
                        PreferMetal
                            | PreferMetalCleanGuides
                            | PreferMetalPlane
                            | PreferMetalBalancedGuides
                            | PreferMetalPacked
                            | PreferMetalAlbedo
                    ));
                }
            }
        }
    }
}

/// Preserve the DC component of a well-sampled, uniform receiver through
/// denoising. An opaque full-frame pass has the unfiltered film available.
/// An isolated hot sample must never tint the rest of the frame. Fade
/// continuously with guide variation, peak/mean ratio and gain size.
/// No reference image, absolute albedo, exposure or previous frame enters.
#[cfg(any(test, target_os = "macos"))]
fn preserve_receiver_mean(
    raw: &[[f32; 3]],
    filtered: &mut [[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
) -> bool {
    let len = raw.len();
    if len == 0 || [filtered.len(), albedo.len(), normal.len()] != [len; 3] {
        return false;
    }
    let fade = |x: f32, lo: f32, hi: f32| ((hi - x) / (hi - lo)).clamp(0., 1.);
    let variation = |i: usize| {
        let mut step = 0f32;
        for k in 0..3 {
            let a = (albedo[i][k] - albedo[0][k]).abs();
            let n = (normal[i][k] - normal[0][k]).abs();
            if !(a.is_finite() && n.is_finite()) {
                return f32::INFINITY;
            }
            step = step.max(a).max(n);
        }
        step
    };
    // Cheap rejection for ordinary multi-object pictures. This is only
    // a veto: a successful frame still has every single guide checked.
    let width = 0.02;
    if (1..=16).any(|i| variation(i * (len - 1) / 16) >= width) {
        return false;
    }
    let mut spread = 0f32;
    let mut src = [0f64; 3];
    let mut dst = [0f64; 3];
    let mut peak = [0f32; 3];
    for (i, (x, y)) in raw.iter().zip(filtered.iter()).enumerate() {
        spread = spread.max(variation(i));
        if spread >= width {
            return false;
        }
        for k in 0..3 {
            if !x[k].is_finite() || !y[k].is_finite() || x[k] < 0. || y[k] < 0. {
                return false;
            }
            src[k] += f64::from(x[k]);
            dst[k] += f64::from(y[k]);
            peak[k] = peak[k].max(x[k]).max(y[k]);
        }
    }
    let mut gain = [1f32; 3];
    let mut weight = fade(spread, 0.002, width);
    for k in 0..3 {
        if src[k] == 0. && dst[k] == 0. {
            continue;
        }
        if src[k] <= 0. || dst[k] <= 0. || peak[k] > f32::MAX / 2. {
            return false;
        }
        let change = (src[k] / dst[k] - 1.) as f32;
        let ratio = (f64::from(peak[k]) * len as f64 / src[k].min(dst[k])) as f32;
        weight = weight.min(fade(ratio, 4., 8.)).min(fade(change.abs(), 0.03, 0.06));
        gain[k] += change;
    }
    if weight <= 0. {
        return false;
    }
    // Keep the full correction for well-sampled frames. Fade its influence
    // on small films without switching at one pixel of extra coverage.
    let t = (len as f32 / 4096.).min(1.);
    weight *= t * t * (3. - 2. * t);
    let scale = gain.map(|x| 1. + (x - 1.) * weight);
    for v in filtered {
        for k in 0..3 {
            v[k] *= scale[k];
        }
    }
    true
}

#[test]
fn mean_check_keeps_linear_dc_and_rejects_unsafe_frames() {
    let mut src = vec![[1., 0.5, 0.]; 4096];
    let original = vec![[0.98, 0.51, 0.]; src.len()];
    let mut guide = vec![[0.69; 3]; src.len()];
    let normals = vec![[0., 0., 1.]; src.len()];
    for albedo in [0.69, 0.70, 0.71, 0.8] {
        guide.fill([albedo; 3]);
        let mut v = original.clone();
        assert!(preserve_receiver_mean(&src, &mut v, &guide, &normals));
        for q in v {
            assert!((q[0] - 1.).abs() < 1e-6 && (q[1] - 0.5).abs() < 1e-6 && q[2] == 0.);
        }
    }
    let mut v = original.clone();
    guide[123][0] += 0.05;
    assert!(!preserve_receiver_mean(&src, &mut v, &guide, &normals));
    guide[123] = guide[0];
    for bad in [40., f32::NAN, -1., f32::INFINITY] {
        src[123][0] = bad;
        assert!(!preserve_receiver_mean(&src, &mut v, &guide, &normals));
    }
    src.fill([2., 0.5, 0.]);
    assert!(!preserve_receiver_mean(&src, &mut v, &guide, &normals));
    assert_eq!(original, v);
}

#[test]
fn mean_check_varies_continuously_with_frame_size() {
    fn result(len: usize) -> f32 {
        let guide = vec![[0.43; 3]; len];
        let raw = vec![[1.; 3]; len];
        let mut filtered = vec![[0.98; 3]; len];
        let changed = preserve_receiver_mean(&raw, &mut filtered, &guide, &guide);
        if len == 0 {
            assert!(!changed);
            return 0.;
        }
        filtered[0][0]
    }
    assert_eq!(result(0), 0.);
    assert_eq!(result(1), 0.98);
    assert!((result(2048) - 0.99).abs() < 1e-6);
    assert!((result(4095) - result(4096)).abs() < 1e-6);
    assert!((result(4096) - 1.).abs() < 1e-6);
    assert_eq!(result(4096), result(4097));
}

// Single-step, symmetric diffusion of a reconstructed HDR glass film.
// The same pair coefficient is used from both ends. Hence the two
// opposite fluxes cancel in each RGB channel, including at the boundary.
// Affinity is GM / AM of the two intensities. It vanishes across a black
// silhouette. A step of 1/8 retains at least half the centre weight.
// Only a complete still has all neighbours. Do not invent a window halo.
fn glass_resolve(src: &[[f32; 3]], width: usize) -> Vec<[f32; 3]> {
    use rayon::prelude::*;
    assert!(width > 0 && src.len().is_multiple_of(width));
    let mut out = vec![[0.; 3]; src.len()];
    let amplitude = |p: [f32; 3]| (p[0] + p[1] + p[2]).max(0.).sqrt();
    out.par_chunks_mut(width).enumerate().for_each(|(row, line)| {
        for (x, pixel) in line.iter_mut().enumerate() {
            let i = row * width + x;
            let a = src[i];
            *pixel = a;
            let y = amplitude(a);
            if y <= 0. {
                continue;
            }
            let mut pair = |b: [f32; 3]| {
                let v = amplitude(b);
                let sum = y * y + v * v;
                if sum.is_finite() && sum > 0. {
                    let w = (0.25 * y) * v / sum;
                    for k in 0..3 {
                        pixel[k] += (b[k] - a[k]) * w;
                    }
                }
            };
            if x > 0 {
                pair(src[i - 1]);
            }
            if x + 1 < width {
                pair(src[i + 1]);
            }
            if i >= width {
                pair(src[i - width]);
            }
            if i + width < src.len() {
                pair(src[i + width]);
            }
        }
    });
    out
}

#[test]
fn glass_resolve_preserves_channel_flux_and_dark_boundaries() {
    for (w, h) in [(1, 1), (7, 1), (1, 9), (63, 63), (112, 53)] {
        let v: Vec<_> = (0..w * h)
            .map(|i| {
                if i % 3 == 0 {
                    [0.; 3]
                } else {
                    [(i % 31) as f32, (i % 7) as f32 * 1024., 1.0e-5]
                }
            })
            .collect();
        let u = glass_resolve(&v, w);
        for k in 0..3 {
            let sum = |img: &[[f32; 3]]| img.iter().map(|p| f64::from(p[k])).sum::<f64>();
            assert!((sum(&u) - sum(&v)).abs() <= sum(&v) * 1.0e-6 + 1.0e-15);
            for (a, b) in v.iter().zip(&u) {
                assert!(b[k].is_finite() && b[k] >= 0.5 * a[k] - 1.0e-6);
                if *a == [0.; 3] {
                    assert_eq!(a, b);
                }
            }
        }
        let white = vec![[3., 7., 32.]; w * h];
        assert_eq!(glass_resolve(&white, w), white);
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_hdr(
    output: Output,
    opts: &PathTraceOptions,
    win: Window,
    spp: u32,
    color: std::borrow::Cow<'_, [[f32; 3]]>,
    albedo: std::borrow::Cow<'_, [[f32; 3]]>,
    normal: std::borrow::Cow<'_, [[f32; 3]]>,
    filter_input: Option<FilterInput>,
    trace_ms: f64,
    device: &'static str,
    transmissive: bool,
) -> (Vec<[f32; 3]>, PathTraceStats) {
    // Buffers cover the window (the whole frame unless a region is rendered).
    let (w, h) = (win.w, win.h);
    let wu = w as usize;
    if let Some(p) = neoblender_ir::envvar::var_os("DUMP_AOV") {
        // Debug: raw denoiser inputs (u32 w, u32 h, then color, albedo, normal as f32 RGB) for offline
        // denoiser validation (bench/denoise_quality.py).
        let mut b: Vec<u8> = Vec::with_capacity(8 + 36 * color.len());
        b.extend_from_slice(&w.to_le_bytes());
        b.extend_from_slice(&h.to_le_bytes());
        for buf in [&color, &albedo, &normal] {
            for px in buf.iter() {
                for v in px {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut path = std::path::PathBuf::from(p);
        path.as_mut_os_string().push(".aov");
        if let Err(e) = std::fs::write(&path, b) {
            eprintln!("hb: HB_DUMP_AOV: {e}");
        }
    }

    let t1 = Instant::now();
    let mut denoiser = "none";
    let mut denoise_ms = 0.0;
    let mut denoise_scale = None;
    let final_hdr = if let Some(FilterInput::Ready(pre)) = filter_input {
        // Denoised on the GPU right behind the trace (metal_pt::render / cuda_pt::render).
        denoiser = if device == "optix" { "optix" } else { "metal-nn" };
        denoise_ms = pre.ms;
        denoise_scale = pre.scale;
        pre.hdr
    } else if opts.denoise && w >= 4 && h >= 4 && !denoise_disabled_by_env() {
        // Chosen for the whole frame, so a window is denoised by the same network as its frame.
        let choice = output.filter(device == "metal", spp, win.film_npx(), transmissive);
        let mut out = None;
        if choice == Denoiser::MetalNn {
            match metal_nn_scaled(wu, h as usize, &color, &albedo, &normal, opts.denoise_scale) {
                Ok((v, scale)) => {
                    denoiser = "metal-nn";
                    denoise_scale = Some(scale);
                    out = Some(v);
                }
                Err(e) => {
                    #[cfg(target_os = "macos")]
                    crate::metal_nn::warn_once(&e);
                    #[cfg(not(target_os = "macos"))]
                    eprintln!("hb: {e}; using OIDN");
                }
            }
        }
        if out.is_none() && !matches!(choice, Denoiser::Atrous | Denoiser::Guided) {
            // OIDN on Metal saves ~50 ms per 640x480 frame, but measured on Apple M6 it also slows the next
            // GPU trace (up to 1.5x, GPU clock governor), so it only pays off for preview sample counts. A
            // fixed per-request rule (not a timing threshold, which flip-flops between devices).
            let policy = if !matches!(output, Output::Still | Output::TemporalKey) && device == "metal" {
                OidnDevice::Edit
            } else if device == "metal" && choice == Denoiser::OidnQuality && crate::renderer_core_enabled() {
                // The temporal queue has already sampled the primary
                // contours at high density. Only change the guide policy
                // for that path. Explicit still/denoiser controls win.
                if output == Output::TemporalKey
                    && transmissive
                    && spp >= 64
                    && [
                        "DENOISER",
                        "OIDN_PREFILTER",
                        "OIDN_QUALITY",
                        "OIDN_DEVICE",
                        "CORE_AUX",
                        "DUMP_AOV",
                    ]
                    .iter()
                    .all(|key| neoblender_ir::envvar::var_os(key).is_none())
                {
                    OidnDevice::PreferMetalBalancedGuides
                } else {
                    still_guide_policy(
                        transmissive,
                        spp,
                        neoblender_ir::envvar::var("CORE_AUX").as_deref().ok(),
                        neoblender_ir::envvar::var_os("OIDN_PREFILTER").is_some()
                            || neoblender_ir::envvar::var_os("OIDN_DEVICE").is_some(),
                        win.w == win.film_w && win.h == win.film_h,
                        neoblender_ir::envvar::var("CORE_LOW_AUX").as_deref() == Ok("1"),
                    )
                }
            } else if device != "metal" || spp <= GPU_DENOISE_MAX_SPP {
                OidnDevice::Assist
            } else {
                OidnDevice::Primary
            };
            if let Some((v, on)) = crate::oidn::denoise_scaled(
                wu,
                h as usize,
                &color,
                Some(&albedo),
                Some(&normal),
                spp,
                policy,
                choice == Denoiser::OidnQuality,
                opts.denoise_scale,
                (output == Output::Still).then_some(opts.seed),
            ) {
                denoiser = if on.starts_with("oidn-packed-") || on == "oidn-full-joint-metal" {
                    on
                } else if choice == Denoiser::OidnQuality && on == "metal" {
                    "oidn-quality-metal"
                } else if choice == Denoiser::OidnQuality {
                    "oidn-quality"
                } else if on == "metal" {
                    "oidn-metal"
                } else {
                    "oidn"
                };
                // OIDN does not report its autoexposure; the same measurement, for region renders to reuse.
                denoise_scale = Some(
                    opts.denoise_scale
                        .unwrap_or_else(|| crate::denoiser::oidn_autoexposure(wu, h as usize, &color)),
                );
                #[cfg(target_os = "macos")]
                let v = if policy == OidnDevice::PreferMetalPlane && on == "metal" {
                    let mut v = v;
                    if let Err(e) = crate::metal_pt::smooth_plane(w, h, &mut v, &albedo, &normal) {
                        eprintln!("nb: {e}, preserving original OIDN output");
                    } else {
                        let corrected = preserve_receiver_mean(&color, &mut v, &albedo, &normal);
                        if corrected && neoblender_ir::envvar::var_os("DEBUG").is_some() {
                            eprintln!("nb: preserving uniform receiver mean");
                        }
                    }
                    v
                } else {
                    v
                };
                #[cfg(target_os = "macos")]
                let v = if policy == OidnDevice::PreferMetalBalancedGuides
                    && on == "metal"
                    && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
                {
                    let mut v = v;
                    if neoblender_ir::envvar::var("CAUSTICS_RECEIVER").as_deref() == Ok("1")
                        && neoblender_ir::envvar::var("CAUSTICS_TRANSPORT").as_deref() == Ok("studio")
                    {
                        let start = std::time::Instant::now();
                        if let Err(e) = crate::metal_pt::smooth_plane(w, h, &mut v, &albedo, &normal) {
                            eprintln!("nb: {e}, preserving original OIDN output");
                        } else {
                            eprintln!("caustic-receiver: {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    match neoblender_ir::envvar::var("CAUSTICS_LOCAL_GAIN").as_deref() {
                        Ok("1" | "2") => {
                            let radius = if neoblender_ir::envvar::var("CAUSTICS_LOCAL_GAIN").as_deref() == Ok("1") {
                                1
                            } else {
                                2
                            };
                            let start = std::time::Instant::now();
                            let v = crate::metal_still::local_gain(wu, &color, &v, radius);
                            eprintln!(
                                "caustic-local-gain: {radius} {:.2} ms",
                                start.elapsed().as_secs_f64() * 1e3
                            );
                            v
                        }
                        _ => v,
                    }
                } else {
                    v
                };
                let mut v = v;
                if output == Output::Still
                    && !transmissive
                    && choice == Denoiser::OidnQuality
                    && win.w == win.film_w
                    && win.h == win.film_h
                    && neoblender_ir::envvar::var("STILL_GUIDED_CHROMA").as_deref() == Ok("1")
                {
                    let start = Instant::now();
                    guided_chroma::apply(wu, &color, &albedo, &mut v);
                    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                        eprintln!("nb: guided chroma {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
                    }
                }
                if output == Output::Still
                    && transmissive
                    && choice == Denoiser::OidnQuality
                    && spp >= 64
                    && win.w == win.film_w
                    && win.h == win.film_h
                    && crate::renderer_core_enabled()
                    && integrated_hdr_requested()
                    && neoblender_ir::envvar::var("CORE_GLASS_FLUX").as_deref() == Ok("1")
                {
                    let start = Instant::now();
                    let compact = neoblender_ir::envvar::var("CORE_GLASS_GRID").as_deref() == Ok("compact");
                    let changed = if compact {
                        glass_flux::compact(&color, &normal, &mut v, wu)
                    } else {
                        glass_flux::correct(&color, &normal, &mut v, wu)
                    };
                    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                        let ms = start.elapsed().as_secs_f64() * 1e3;
                        eprintln!("nb: glass flux {changed} pixels {ms:.4} ms compact={compact}");
                    }
                }
                out = Some(v);
            }
        }
        out.unwrap_or_else(|| {
            let (mut color, mut albedo, mut normal) = (color, albedo, normal);
            let mut radius = Vec::new();
            if let Some(FilterInput::Guides { aperture, shutter }) = filter_input {
                if choice == Denoiser::Guided && !shutter.is_empty() {
                    cpu_shutter::coverage::prepare(wu, spp, &aperture, shutter, color.to_mut(), &albedo, &normal);
                }
                if !aperture.is_empty() {
                    defocus::prepare(
                        wu,
                        spp,
                        choice == Denoiser::Guided,
                        &aperture,
                        color.to_mut(),
                        albedo.to_mut(),
                        normal.to_mut(),
                    );
                    radius = aperture;
                }
            }
            let bufs = crate::denoiser::Planes {
                width: w,
                height: h,
                color: &color,
                albedo: &albedo,
                normal: &normal,
                depth: &[],
            };
            if choice == Denoiser::Guided {
                denoiser = "guided";
                bufs.guided_with_radius(spp, &radius)
            } else {
                denoiser = "atrous";
                bufs.atrous(4)
            }
        })
    } else {
        color.into_owned()
    };
    if denoiser != "none" && denoise_ms == 0.0 {
        denoise_ms = t1.elapsed().as_secs_f64() * 1000.0;
    }
    let final_hdr = if output == Output::Still
        && transmissive
        && spp >= 64
        && (physics_reference() || specialized_transport())
        && win.w == win.film_w
        && win.h == win.film_h
        && (denoiser.starts_with("oidn") || denoiser == "metal-nn")
        && neoblender_ir::envvar::var("GLASS_RESOLVE").as_deref() == Ok("1")
    {
        let start = Instant::now();
        let film = glass_resolve(&final_hdr, wu);
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        denoise_ms += elapsed;
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("nb: glass resolve {elapsed:.4} ms");
        }
        film
    } else {
        final_hdr
    };

    (
        final_hdr,
        PathTraceStats {
            trace_ms,
            denoise_ms,
            denoiser,
            device,
            denoise_scale,
        },
    )
}

/// Auxiliary scene-linear passes that only Metal stills can supply.
#[derive(Default)]
struct StillPasses {
    volume_focus: Option<(u32, Vec<u16>)>,
    variance: Option<Vec<f32>>,
    direct_beam: Option<Vec<[f32; 3]>>,
}

#[allow(clippy::too_many_arguments)]
fn finish_render(
    opts: &PathTraceOptions,
    win: Window,
    spp: u32,
    color: Vec<[f32; 3]>,
    albedo: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
    pre_denoised: Option<PreDenoised>,
    trace_ms: f64,
    device: &'static str,
    transmissive: bool,
    fog: Option<&neoblender_ir::FogBox>,
    passes: Option<StillPasses>,
    bloom: Option<&neoblender_ir::BloomSettings>,
    post: Option<&crate::haze::CameraPost>,
    state: Option<FilmState<'_>>,
) -> (ImageBuffer, PathTraceStats) {
    let StillPasses {
        volume_focus,
        variance,
        direct_beam,
    } = passes.unwrap_or_default();
    // Both glass detail and volume refinement need the original noisy film.
    // Hand ownership to finish_hdr in the common case so the raw path can
    // postprocess the traced radiance in place.
    let refine = fog.filter(|_| spp >= 64 && crate::renderer_core_enabled());
    let mut noisy = color;
    let input = if refine.is_some() || variance.is_some() {
        std::borrow::Cow::Borrowed(noisy.as_slice())
    } else {
        std::borrow::Cow::Owned(std::mem::take(&mut noisy))
    };
    let FilmState {
        lens,
        shutter,
        accumulator,
    } = state.unwrap_or_default();
    let filter_input = pre_denoised.map(FilterInput::Ready).or_else(|| {
        (!lens.radius.is_empty() || !shutter.is_empty()).then_some(FilterInput::Guides {
            aperture: lens.radius,
            shutter,
        })
    });
    let (mut final_hdr, mut stats) = finish_hdr(
        Output::Still,
        opts,
        win,
        spp,
        input,
        albedo.into(),
        normal.into(),
        filter_input,
        trace_ms,
        device,
        transmissive,
    );
    let (w, h) = (win.w, win.h);
    #[cfg(target_os = "macos")]
    if let Some(variance) = variance.filter(|_| stats.denoiser == "oidn-quality-metal") {
        let start = Instant::now();
        let detail = neoblender_ir::envvar::var("STILL_GLASS_DETAIL");
        let (line, chroma) = match detail.as_deref() {
            Ok("tangent") => (true, false),
            Ok("contrast") => (false, true),
            Ok("full") => (true, true),
            _ => (false, false),
        };
        if line || chroma || matches!(detail.as_deref(), Ok("edge" | "rgb")) {
            crate::metal_still::edge_detail(w as usize, &noisy, &variance, &mut final_hdr);
            if line || chroma || detail.as_deref() == Ok("rgb") {
                crate::metal_still::reduce_ringing(w as usize, &noisy, &variance, &mut final_hdr);
            }
            if line || chroma {
                crate::metal_still::glass_residuals(w as usize, &noisy, &variance, &mut final_hdr, line, chroma);
            }
        } else {
            crate::metal_still::glass_detail(w as usize, &noisy, &variance, &mut final_hdr);
        }
        stats.denoise_ms += start.elapsed().as_secs_f64() * 1e3;
    }
    if let Some(medium) = refine.filter(|_| stats.denoiser.starts_with("oidn-quality")) {
        let start = Instant::now();
        let (base, counts) = volume_focus.unwrap_or((spp, Vec::new()));
        #[cfg(test)]
        if let (Ok(path), Ok(_)) = (std::env::var("NB_DUMP_AOV"), std::env::var("NB_VOLUME_PROBE")) {
            let bytes: Vec<_> = final_hdr
                .iter()
                .flat_map(|p| p.map(f32::to_le_bytes))
                .flatten()
                .collect();
            std::fs::write(format!("{path}.clean"), bytes).unwrap();
        }
        volume::refine(&mut final_hdr, &noisy, medium, base, w as usize, &counts);
        stats.denoise_ms += start.elapsed().as_secs_f64() * 1000.;
    }
    // Keep resolved highlights out of the residual denoiser. Recombine
    // in scene linear, before camera effects, exposure and bloom.
    if let Some(beam) = direct_beam {
        debug_assert_eq!(beam.len(), final_hdr.len());
        for (c, src) in final_hdr.iter_mut().zip(beam) {
            for k in 0..3 {
                c[k] += src[k];
            }
        }
    }
    if let Some(post) = post {
        post.apply(&mut final_hdr);
    }
    // Bloom spreads light over the whole frame, so it cannot run on a window (region renders refuse it).
    if let Some(bloom) = bloom.filter(|_| win == Window::full(win.film_w, win.film_h)) {
        crate::bloom::apply(&mut final_hdr, w as usize, h as usize, bloom);
    }
    if let Some(accumulator) = accumulator {
        accumulator.add(&mut final_hdr);
    }
    let image = to_image(opts, w, h, &final_hdr);
    #[cfg(feature = "bench-linear")]
    LINEAR_CAPTURE.with(|slot| {
        if slot.take().is_some() {
            slot.set(Some(final_hdr));
        }
    });
    (image, stats)
}

// The benchmark arms only the final frame. Move the buffer after display conversion.
// Encoding and writing evidence happen after the render timer stops.
#[cfg(feature = "bench-linear")]
thread_local! {
    static LINEAR_CAPTURE: std::cell::Cell<Option<Vec<[f32; 3]>>> = const { std::cell::Cell::new(None) };
}

#[cfg(feature = "bench-linear")]
#[doc(hidden)]
pub fn arm_linear_capture() {
    LINEAR_CAPTURE.with(|slot| assert!(slot.replace(Some(Vec::new())).is_none()));
}

#[cfg(feature = "bench-linear")]
#[doc(hidden)]
pub fn take_linear_capture() -> Option<Vec<[f32; 3]>> {
    LINEAR_CAPTURE.with(|slot| slot.take().filter(|v| !v.is_empty()))
}

pub(crate) fn display_hdr(
    opts: &PathTraceOptions,
    hdr: &[[f32; 3]],
    bloom: Option<&neoblender_ir::BloomSettings>,
) -> ImageBuffer {
    let (w, h) = (opts.width.max(1), opts.height.max(1));
    if let Some(bloom) = bloom {
        let mut tmp = hdr.to_vec();
        crate::bloom::apply(&mut tmp, w as usize, h as usize, bloom);
        to_image(opts, w, h, &tmp)
    } else {
        to_image(opts, w, h, hdr)
    }
}

// Every row of the E-Gamut matrix is nonnegative with row sum
// below 1.001. With no exposure gain these channels already land in
// the LUT's lower log2 clamp, independent of the actual LUT contents.
// Derive the displayed black from the LUT too. The HDR film is untouched.
const AGX_FLOOR_BOUND: f32 = 0.00016;

fn display_agx_floor(w: u32, h: u32, hdr: &[[f32; 3]]) -> ImageBuffer {
    let black = display_rgba8([0.; 3], ViewTransform::AgX, 0.);
    let mut rgba = vec![0; hdr.len() * 4];
    rgba.par_chunks_mut(4 * 1024)
        .zip(hdr.par_chunks(1024))
        .for_each(|(block, src)| {
            for (dst, &pixel) in block.chunks_exact_mut(4).zip(src) {
                let p = if pixel[0] <= AGX_FLOOR_BOUND && pixel[1] <= AGX_FLOOR_BOUND && pixel[2] <= AGX_FLOOR_BOUND {
                    black
                } else {
                    display_rgba8(pixel, ViewTransform::AgX, 0.)
                };
                dst.copy_from_slice(&p);
            }
        });
    ImageBuffer {
        width: w,
        height: h,
        rgba,
    }
}

#[test]
fn agx_floor_bound_and_rgba_are_exact() {
    let limit = crate::tonemap::AGX_LOG2_RANGE.0.exp2();
    for row in crate::tonemap::AGX_REC709_TO_EGAMUT {
        assert!(row.iter().all(|&t| t >= 0.));
        assert!(row.iter().sum::<f32>() < 1.001);
        assert!(AGX_FLOOR_BOUND * 1.002 < limit);
    }
    if !crate::tonemap::agx_is_exact() {
        return;
    }
    let values = [
        -0.1,
        0.,
        1e-8,
        AGX_FLOOR_BOUND.next_down(),
        AGX_FLOOR_BOUND,
        AGX_FLOOR_BOUND.next_up(),
        limit,
        limit * 1.05,
        0.2,
        1.,
        55.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut hdr = Vec::new();
    for r in values {
        for g in values {
            for b in values {
                hdr.push([r, g, b]);
            }
        }
    }
    let out = display_agx_floor(values.len() as u32, values.len().pow(2) as u32, &hdr);
    for (&c, bytes) in hdr.iter().zip(out.rgba.chunks_exact(4)) {
        assert_eq!(bytes, display_rgba8(c, ViewTransform::AgX, 0.));
    }
}

fn to_image(opts: &PathTraceOptions, w: u32, h: u32, final_hdr: &[[f32; 3]]) -> ImageBuffer {
    if crate::renderer_core_enabled()
        && neoblender_ir::envvar::var("CORE_AGX_FLOOR").as_deref() == Ok("1")
        && opts.view == ViewTransform::AgX
        && opts.exposure == 0.
        && crate::tonemap::agx_is_exact()
        && final_hdr.len() == w as usize * h as usize
    {
        return display_agx_floor(w, h, final_hdr);
    }
    crate::tonemap::display_image(w, h, final_hdr, opts.view, opts.exposure)
}

pub(crate) fn relight_hdr(
    frame: &crate::HdrFrame,
    mixed: Vec<[f32; 3]>,
    quality: bool,
) -> Result<(Vec<[f32; 3]>, PathTraceStats), String> {
    let opts = &frame.opts;
    if mixed.iter().flatten().any(|v| !v.is_finite()) {
        return Err("non-finite radiance after mixing".into());
    }
    Ok(finish_hdr(
        Output::edit(quality),
        opts,
        Window::full(frame.width, frame.height),
        opts.samples.max(1),
        mixed.into(),
        frame.albedo.as_slice().into(),
        frame.normal.as_slice().into(),
        None,
        0.,
        frame.stats.device,
        frame.transmissive,
    ))
}

pub(crate) fn capture_hdr(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    plan: crate::lightmix::GroupPlan,
) -> Result<crate::HdrFrame, String> {
    let device = opts.trace_device()?;
    #[cfg(target_os = "macos")]
    if device != RenderDevice::Cpu && !crate::metal_pt::disabled() {
        return capture_metal(scene, frame, opts, plan);
    }
    if device == RenderDevice::Gpu {
        return Err("GPU LightMix requires a Metal-compatible scene and device".into());
    }
    cpu_lightmix::capture(scene, frame, opts, plan)
}

#[cfg(target_os = "macos")]
fn capture_metal(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    plan: crate::lightmix::GroupPlan,
) -> Result<crate::HdrFrame, String> {
    let t = Instant::now();
    let (ctx, cam, aperture, focus) = prepare_still(scene, frame, opts, false, false, |_, _| {});
    let (width, height) = (opts.width.max(1), opts.height.max(1));
    if crate::haze::wanted(scene, &cam, width, height) {
        return Err("LightMix cannot separate camera-space haze or sun-disc post effects".into());
    }
    let transmissive = ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
    let win = Window::full(width, height);
    let camera = crate::metal_pt::Camera {
        eye: cam.eye,
        fwd: cam.fwd,
        right: cam.right,
        up: cam.up,
        half_w: cam.half_w,
        half_h: cam.half_h,
        aperture,
        focus,
    };
    let seed = (opts.seed as u32) ^ ((opts.seed >> 32) as u32);
    let spp = opts.samples.max(1);
    let denoise = opts.denoise && width >= 4 && height >= 4 && !denoise_disabled_by_env();
    let adaptive = crate::adaptive::Adaptive::for_still(spp, denoise);
    let nn = denoise && pick_denoiser(true, spp, win.film_npx(), transmissive) == Denoiser::MetalNn;
    let g = crate::metal_pt::render(
        &ctx,
        &camera,
        win,
        spp,
        seed,
        crate::metal_pt::StillOutputs::new(true, nn),
        opts.denoise_scale,
        adaptive,
        Some(&plan),
        None,
    )?;
    let pre = g.denoised.map(|hdr| PreDenoised {
        hdr,
        ms: g.denoise_ms,
        scale: g.denoise_scale,
    });
    let trace_ms = t.elapsed().as_secs_f64() * 1000. - g.denoise_ms;
    let (beauty, stats) = finish_hdr(
        Output::Capture,
        opts,
        win,
        spp,
        g.color.as_slice().into(),
        g.albedo.as_slice().into(),
        g.normal.as_slice().into(),
        pre.map(FilterInput::Ready),
        trace_ms,
        "metal",
        transmissive,
    );
    Ok(crate::HdrFrame {
        width,
        height,
        beauty,
        raw: g.color,
        albedo: g.albedo,
        normal: g.normal,
        depth: g.depth,
        groups: plan.names.into_iter().zip(g.groups).collect(),
        stats,
        opts: PathTraceOptions {
            width,
            height,
            samples: opts.samples.max(1),
            ..opts.clone()
        },
        transmissive,
        look: scene.environment.look,
        bloom: scene.environment.bloom.clone(),
    })
}

/// Cumulative metrics from an incremental multi-frame animation sequence render.
/// Host, device and encoder intervals can overlap. Use wall time around the
/// whole render call for throughput, not the sum of the stage counters.
#[derive(Debug, Clone, Default)]
pub struct AnimRenderStats {
    /// Last resolved image filter, including OIDN device and fallbacks.
    pub denoiser: &'static str,
    /// Adaptive observations, including those processed in a sliding window.
    pub temporal_keys: usize,
    /// Of those observations, how many were filtered with object motion?
    pub temporal_motion_frames: usize,
    /// Pixels queued for extra paths in the observations.
    pub temporal_focus_pixels: usize,
    /// Pixels using neighbouring observations. For static sets, excludes
    /// direct repair and light probes, and includes the lit residual pass.
    pub temporal_history_pixels: usize,
    /// Minimum across reconstructed or motion-filtered frames. Excludes holds.
    pub temporal_min_history_pixels: usize,
    /// Primary path allocations, including all queue tiers and first-frame
    /// initialization. The optional lower resolution guide is counted separately.
    pub temporal_observation_paths: u64,
    pub temporal_guide_paths: u64,
    pub temporal_repair_paths: u64,
    /// Normal prefix, maximum total at focus pixels, and the optional guide.
    pub temporal_base_spp: u32,
    pub temporal_detail_spp: u32,
    pub temporal_guide_spp: u32,
    pub temporal_guide_divisor: u32,
    pub temporal_interiors: usize,
    pub temporal_repaired_pixels: usize,
    /// Maximum paths per sparse repair pixel, zero for a normal video.
    pub temporal_repair_spp: u32,
    /// Synchronous HDR filter wall time outside the fused GPU path.
    pub filter_host_ms: f64,
    /// Wall time for bidirectional reconstruction including sparse tracing.
    pub reproject_host_ms: f64,
    pub frames_rendered: usize,
    pub total_tris: usize,
    pub total_moved_tris: usize,
    /// Host update call, including waiting to reuse a geometry slot.
    pub update_ms: f64,
    /// Time waiting to overwrite the previous trace's Metal geometry buffers.
    pub slot_wait_ms: f64,
    /// Host completion + validation of deferred Metal outputs, excluding readback.
    pub deferred_wait_ms: f64,
    /// Host trace calls, including any synchronous work. See trace_gpu_ms for device time.
    pub trace_ms: f64,
    /// Wall time in CPU fallback rendering or parallel studio batches.
    pub render_cpu_ms: f64,
    /// Frames delivered through the CPU, including exact holds.
    pub cpu_frames: usize,
    /// Additional independently traced CPU observations before an aligned
    /// cut. Included in CPU time, excluded from delivered frame counts.
    pub cpu_preroll_frames: usize,
    /// Additional independently traced observation after an aligned cut
    /// in centred mode. It is never written to the movie.
    pub cpu_postroll_frames: usize,
    /// Filtered CPU frames delivered from exact holds before the film look.
    pub cpu_filter_reuse_frames: usize,
    /// Non-incremental GPU frames lack the animation session's device timestamps.
    pub single_frame_gpu_ms: f64,
    pub single_frame_gpu_frames: usize,
    /// CPU temporal filter only. GPU postprocessing can include temporal filtering.
    pub temporal_ms: f64,
    /// Host-side tone mapping or standalone Metal postprocess call.
    pub tone_ms: f64,
    pub write_ms: f64,
    pub encoder_flush_ms: f64,
    pub build_gpu_ms: f64,
    pub refit_gpu_ms: f64,
    pub trace_gpu_ms: f64,
    /// Includes postprocessing if fused into the denoiser submission.
    pub denoise_gpu_ms: f64,
    pub readback_cpu_ms: f64,
    pub builds: usize,
    pub refits: usize,
    pub used_gpu: bool,
    /// Geometry slots allocated. The auto scheduler may keep the second idle.
    pub gpu_pipeline_slots: usize,
    /// Online throughput estimates and counts, only for auto-tuned exports.
    pub schedule: Option<crate::ScheduleStats>,
    pub nn_overlap_window_ms: f64,
    pub static_reuse_frames: usize,
    pub moving_glass_adaptive_frames: usize,
    pub moving_glass_full_frames: usize,
    /// Complete incremental Metal frames with a uniform, full path count.
    pub full_spp_frames: usize,
    /// Frames eligible to replace new paths with reprojected raw radiance.
    pub sample_reuse_frames: usize,
}

impl AnimRenderStats {
    /// Geometry transform, upload and AS preparation on the host, excluding
    /// the explicit Metal slot fence. Keep update_ms inclusive for existing callers.
    pub fn geometry_update_ms(&self) -> f64 {
        (self.update_ms - self.slot_wait_ms).max(0.0)
    }
}

#[cfg(any(test, target_os = "macos", feature = "cuda"))]
pub(crate) fn resolve_gpu_camera(
    scene: &Scene,
    frame: &EvaluatedFrame,
    aspect: f64,
) -> (crate::temporal::CameraFrame, f32, f32) {
    let (rays, aperture, focus) = still_camera(scene, frame, aspect);
    let cf = crate::temporal::CameraFrame {
        eye: rays.eye,
        fwd: rays.fwd,
        right: rays.right,
        up: rays.up,
        half_w: rays.half_w,
        half_h: rays.half_h,
    };
    (cf, aperture, focus)
}

#[test]
fn gpu_camera_uses_the_evaluated_lens_focus_and_aperture() {
    let scene = Scene {
        units: neoblender_ir::Units::Meters,
        ..Default::default()
    };
    let mut frame = EvaluatedFrame {
        camera_pos: [0., -5., 0.],
        ..Default::default()
    };
    for (lens, fstop, focus) in [(36., 2., 1.5), (72., 8., 4.)] {
        frame.camera_optics = neoblender_ir::CameraOptics {
            lens_mm: Some(lens),
            fstop: Some(fstop),
            focus_distance: Some(focus),
        };
        let (cam, radius, distance) = resolve_gpu_camera(&scene, &frame, 2.);
        assert!((cam.half_w - (18. / lens) as f32).abs() < 1e-6);
        assert_eq!(cam.half_h, cam.half_w * 0.5);
        assert!((radius - (0.0005 * lens / fstop) as f32).abs() < 1e-6);
        assert_eq!(distance, focus as f32);
    }
}

// The ordered writer may be several frames behind the tracer. Carry the
// actual thin-lens state with each result, including cached static frames.
#[cfg(any(target_os = "macos", feature = "cuda"))]
type PostCamera = (crate::temporal::CameraFrame, [f32; 2]);

/// Frame-owned output or in-flight GPU leases. The ordered writer waits for
/// completion before reading and never shares a writable accumulator.
pub(crate) enum PendingAnimFrame {
    Ready(ImageBuffer),
    CpuHold(std::sync::Arc<ImageBuffer>),
    #[cfg(target_os = "macos")]
    Gpu(crate::metal_pt::PendingGpuFrame, PostCamera),
    #[cfg(target_os = "macos")]
    GpuRgba(Box<crate::metal_pt::DeferredRgbaFrame>),
    #[cfg(target_os = "macos")]
    GpuCache {
        epoch: usize,
        phase: usize,
        // First use owns a GPU result. A subsequent equal state/seed uses
        // the cached radiance/AOV, not the prior display-converted image.
        source: Option<(crate::metal_pt::PendingGpuFrame, PostCamera)>,
    },
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda_pt::AnimFrameGpu, PostCamera),
}

/// Serial, ordered history and display conversion, independent of the incremental tracer.
/// Moving this to a worker lets frame N+1 trace while frame N is temporally filtered and encoded.
pub(crate) struct AnimPostprocess {
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    display: (ViewTransform, f32),
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    temporal: Option<crate::temporal::TemporalFilter>,
    #[cfg(target_os = "macos")]
    metal_post: Option<crate::metal_post::MetalPost>,
    #[cfg(target_os = "macos")]
    static_epoch: Option<usize>,
    #[cfg(target_os = "macos")]
    static_cache: [Option<(crate::metal_pt::AnimFrameGpu, PostCamera)>; 4],
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    width: u32,
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    height: u32,
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    lens: crate::temporal::LensHistory,
    pub(crate) temporal_ms: f64,
    pub(crate) tone_ms: f64,
}

impl AnimPostprocess {
    fn new(_width: u32, _height: u32, _temporal_stability: bool, _metal_session: bool) -> Self {
        Self {
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            display: (ViewTransform::AgX, 0.),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            lens: Default::default(),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            temporal: _temporal_stability
                .then(|| crate::temporal::TemporalFilter::new(_width as usize, _height as usize)),
            #[cfg(target_os = "macos")]
            metal_post: if _metal_session
                && _temporal_stability
                && neoblender_ir::envvar::var("ANIM_GPU_POST").map_or(true, |s| s != "0")
            {
                crate::metal_post::MetalPost::new(_width, _height)
                    .map_err(|e| eprintln!("hb: GPU postprocess: {e}"))
                    .ok()
            } else {
                None
            },
            #[cfg(target_os = "macos")]
            static_epoch: None,
            #[cfg(target_os = "macos")]
            static_cache: std::array::from_fn(|_| None),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            width: _width,
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            height: _height,
            temporal_ms: 0.0,
            tone_ms: 0.0,
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn finish(&mut self, pending: PendingAnimFrame) -> Result<ImageBuffer, String> {
        self.finish_for_video(pending, false)
    }

    pub(crate) fn finish_for_video(
        &mut self,
        pending: PendingAnimFrame,
        _require_gpu: bool,
    ) -> Result<ImageBuffer, String> {
        match pending {
            PendingAnimFrame::Ready(img) => Ok(img),
            PendingAnimFrame::CpuHold(shared) => Ok(std::sync::Arc::unwrap_or_clone(shared)),
            #[cfg(target_os = "macos")]
            PendingAnimFrame::Gpu(frame, cam) => self.finish_gpu(frame.finish()?, cam, _require_gpu),
            #[cfg(target_os = "macos")]
            PendingAnimFrame::GpuRgba(mut frame) => frame.finish_image(),
            #[cfg(target_os = "macos")]
            PendingAnimFrame::GpuCache { epoch, phase, source } => {
                if self.static_epoch != Some(epoch) {
                    self.static_epoch = Some(epoch);
                    self.static_cache = std::array::from_fn(|_| None);
                }
                let (frame, cam) = if let Some((pending, cam)) = source {
                    let frame = pending.finish()?;
                    self.static_cache[phase] = Some((frame.clone(), cam));
                    (frame, cam)
                } else {
                    self.static_cache[phase]
                        .as_ref()
                        .ok_or("missing static radiance frame")?
                        .clone()
                };
                self.finish_gpu(frame, cam, _require_gpu)
            }
            #[cfg(feature = "cuda")]
            PendingAnimFrame::Cuda(frame_out, camera) => Ok(self.finish_cuda(frame_out, camera)),
        }
    }

    #[cfg(target_os = "macos")]
    fn finish_gpu(
        &mut self,
        frame_out: crate::metal_pt::AnimFrameGpu,
        (cam_main, lens): PostCamera,
        require_gpu: bool,
    ) -> Result<ImageBuffer, String> {
        if let Some(post) = &mut self.metal_post {
            let start = Instant::now();
            post.prepare_lens(lens);
            match post.render(&frame_out, cam_main) {
                Ok(image) => {
                    self.tone_ms += start.elapsed().as_secs_f64() * 1e3;
                    return Ok(image);
                }
                Err(e) if require_gpu => return Err(format!("Metal video postprocess failed: {e}")),
                Err(e) => {
                    eprintln!("hb: GPU postprocess fallback: {e}");
                    self.metal_post = None;
                }
            }
        }
        let final_hdr: &[[f32; 3]] = if let Some(ref mut tf) = self.temporal {
            if self.lens.changed(lens) {
                tf.reset_history();
            }
            let ttf = Instant::now();
            let filtered = tf.filter_frame(
                &cam_main,
                &frame_out.hdr_color,
                frame_out.albedo,
                frame_out.normal,
                frame_out.depth,
            );
            self.temporal_ms += ttf.elapsed().as_secs_f64() * 1e3;
            filtered
        } else {
            &frame_out.hdr_color
        };
        let tone_start = Instant::now();
        let img = crate::tonemap::display_image(self.width, self.height, final_hdr, self.display.0, self.display.1);
        self.tone_ms += tone_start.elapsed().as_secs_f64() * 1e3;
        Ok(img)
    }

    /// Temporal filtering (optional) and the AgX display transform of an NVIDIA frame (same as `finish_gpu`).
    #[cfg(feature = "cuda")]
    fn finish_cuda(&mut self, frame_out: crate::cuda_pt::AnimFrameGpu, (cam_main, lens): PostCamera) -> ImageBuffer {
        if let Some(rgba) = frame_out.rgba {
            // Temporal filter and display transform already ran on the GPU.
            return ImageBuffer {
                width: self.width,
                height: self.height,
                rgba,
            };
        }
        let final_hdr: &[[f32; 3]] = if let Some(ref mut tf) = self.temporal {
            if self.lens.changed(lens) {
                tf.reset_history();
            }
            let ttf = Instant::now();
            let filtered = tf.filter_frame(
                &cam_main,
                &frame_out.hdr_color,
                frame_out.albedo,
                frame_out.normal,
                frame_out.depth,
            );
            self.temporal_ms += ttf.elapsed().as_secs_f64() * 1e3;
            filtered
        } else {
            &frame_out.hdr_color
        };
        let tone_start = Instant::now();
        let img = crate::tonemap::display_image(self.width, self.height, final_hdr, self.display.0, self.display.1);
        self.tone_ms += tone_start.elapsed().as_secs_f64() * 1e3;
        img
    }
}

/// Persistent incremental path-trace renderer for animation sequences:
/// builds local-space normals, materials, environment maps, and Metal refittable BVHs ONCE,
/// incrementally updates only moved objects per frame, supports camera + object shutter motion blur,
/// and applies screen-space temporal reprojection with variance clamping to eliminate denoiser flicker.
pub struct AnimSequenceRenderer {
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    pub(crate) inc: crate::bvh::IncrementalSceneTris,
    #[cfg(target_os = "macos")]
    pub(crate) gpu: Option<crate::metal_pt::GpuAnimSession>,
    #[cfg(target_os = "macos")]
    secondary: Option<(crate::bvh::IncrementalSceneTris, crate::metal_pt::GpuAnimSession)>,
    #[cfg(target_os = "macos")]
    zero_copy_post: Option<crate::metal_post::MetalPost>,
    #[cfg(target_os = "macos")]
    metal_failed: bool,
    #[cfg(target_os = "macos")]
    separate_filter: bool,
    #[cfg(target_os = "macos")]
    alternate_slots: bool,
    /// NVIDIA session (`--features cuda`), used when there is no Metal session.
    #[cfg(feature = "cuda")]
    cuda: Option<crate::cuda_pt::GpuAnimSession>,
    pub(crate) gpu_session_error: Option<String>,
    device: RenderDevice,
    temporal_enabled: bool,
    pub(crate) locked_seed: Option<u32>,
    // Evaluated left limits at interior shutter cuts. Public callers
    // providing just discrete poses retain adjacent-camera interpolation.
    pub(crate) shutter_camera_ends: Vec<EvaluatedFrame>,
    cpu_history: Option<Box<cpu_temporal::History>>,
    display: (ViewTransform, f32),
    postprocess: Option<AnimPostprocess>,
    cpu_movie: Option<Box<cpu_shutter::Prepared>>,
    width: u32,
    height: u32,
    samples: u32,
    pub(crate) glass_samples: u32,
    denoise: bool,
    pub stats: AnimRenderStats,
}

/// The GPU normalizes all film planes by total spp. An extra sample in a
/// time interval must reduce its variance without increasing its exposure.
/// Compute this once per shutter, before a backend splits each interval into
/// smaller dispatches. Zero leaves ordinary (including frozen) sums intact.
#[cfg(any(test, target_os = "macos", feature = "cuda"))]
fn shutter_path_weight(
    scene: &Scene,
    poses: &[EvaluatedFrame],
    end: Option<&EvaluatedFrame>,
    camera_ends: &[EvaluatedFrame],
    spp: u32,
) -> impl Fn(u32) -> f32 {
    let steps = poses.len().min(spp as usize);
    let moving = || {
        let first = &poses[0];
        // Right endpoints carry only camera data. Compare geometry at the
        // actual object poses and optics at both ends of every interval.
        poses[1..]
            .iter()
            .any(|p| !crate::video::same_radiance_state(scene, first, p))
            || camera_ends.iter().chain(end).any(|p| {
                p.camera_pos != first.camera_pos
                    || p.camera_target != first.camera_target
                    || p.camera_optics != first.camera_optics
                    || scene
                        .cameras
                        .first()
                        .is_some_and(|c| !c.up_keys.is_empty() && c.up_at(p.frame) != c.up_at(first.frame))
            })
    };
    let interval_spp = if steps > 1 && !spp.is_multiple_of(steps as u32) && moving() {
        f64::from(spp) / steps as f64
    } else {
        0.
    };
    move |count| (interval_spp / f64::from(count)) as f32
}

#[test]
fn uneven_gpu_shutter_weights_each_interval_equally_before_batching() {
    let scene = Scene::default();
    let start = EvaluatedFrame::default();
    let mut end = start.clone();
    end.object_world.insert("box".into(), neoblender_ir::Mat4::IDENTITY);
    let mut poses = vec![start.clone(), end.clone()];
    let weight = shutter_path_weight(&scene, &poses, None, &[], 3);
    // Two disjoint silhouettes. Equal time gives half the linear intensity
    // on each, even if the first interval is sent as two separate commands.
    assert_eq!(weight(2), 0.75);
    assert_eq!(weight(1), 1.5);
    assert_eq!([(weight(2) + weight(2)) / 3., weight(1) / 3.], [0.5; 2]);
    poses[1] = start.clone();
    assert_eq!(shutter_path_weight(&scene, &poses, Some(&end), &[], 3)(2), 0.);
    end.camera_pos[0] += 1.;
    assert_eq!(shutter_path_weight(&scene, &poses, Some(&end), &[], 3)(2), 0.75);
    assert_eq!(
        shutter_path_weight(&scene, &poses, None, &[end, start.clone()], 3)(2),
        0.75
    );
    poses[1].camera_optics.lens_mm = Some(75.);
    for steps in 2..=16u32 {
        poses.resize(steps as usize, start.clone());
        for spp in steps..=128 {
            let weight = shutter_path_weight(&scene, &poses, None, &[], spp);
            for i in 0..steps {
                let count = spp / steps + u32::from(i < spp % steps);
                if spp.is_multiple_of(steps) {
                    assert_eq!(weight(count), 0.);
                } else {
                    let exposure = count as f32 * weight(count) / spp as f32;
                    assert!((exposure - 1. / steps as f32).abs() < 1e-6);
                }
            }
        }
    }
}

/// Contiguous samples may share an update only when the whole exposure is
/// frozen. In particular a stationary camera does not imply a static caster.
#[cfg(target_os = "macos")]
fn uniform_shutter(samples: u32, frames: &[EvaluatedFrame], next: Option<&EvaluatedFrame>, width: u32) -> u32 {
    if !(2..=16).contains(&width) || samples < 3 || frames.len() != samples as usize || next.is_some() {
        return 1;
    }
    let first = &frames[0];
    if !frames[1..].iter().all(|f| {
        f.frame == first.frame
            && f.camera_pos == first.camera_pos
            && f.camera_target == first.camera_target
            && f.camera_optics == first.camera_optics
            && f.object_world == first.object_world
            && f.object_aabb == first.object_aabb
            && f.scene_aabb == first.scene_aabb
            && f.bone_world == first.bone_world
    }) {
        return 1;
    }
    width
}

#[cfg(all(target_os = "macos", test))]
mod uniform_shutter_tests {
    use super::*;
    #[test]
    fn only_identical_shutter_poses_can_be_coalesced() {
        let mut frames = vec![EvaluatedFrame::default(); 8];
        assert_eq!(uniform_shutter(8, &frames, None, 4), 4);
        assert_eq!(uniform_shutter(8, &frames, Some(&frames[0]), 4), 1);
        assert_eq!(uniform_shutter(16, &frames, None, 4), 1);
        frames[6].camera_optics.lens_mm = Some(80.);
        assert_eq!(uniform_shutter(8, &frames, None, 4), 1);
        frames[6] = frames[0].clone();
        frames[6].camera_pos[0] = 0.001;
        assert_eq!(uniform_shutter(8, &frames, None, 4), 1);
        frames[6] = frames[0].clone();
        frames[4]
            .object_world
            .insert("caster".to_string(), neoblender_ir::Mat4::IDENTITY);
        assert_eq!(uniform_shutter(8, &frames, None, 4), 1);
    }
}

// A caller-supplied exposure can consist of just one evaluated pose.
// Match cpu_shutter::render_poses when the sample budget covers one pose.
fn single_exposure_pose<'a>(
    frame: &'a EvaluatedFrame,
    poses: &'a [EvaluatedFrame],
    samples: u32,
) -> &'a EvaluatedFrame {
    if !poses.is_empty() && (poses.len() == 1 || samples <= 1) {
        &poses[poses.len() / 2]
    } else {
        frame
    }
}

#[test]
fn single_exposure_uses_the_supplied_pose_on_both_backends() {
    let frame = EvaluatedFrame::default();
    let poses = [0.25, 0.5, 0.75].map(|frame| EvaluatedFrame {
        frame,
        ..Default::default()
    });
    assert_eq!(single_exposure_pose(&frame, &poses[..1], 16).frame, 0.25);
    assert_eq!(single_exposure_pose(&frame, &poses, 1).frame, 0.5);
    assert!(std::ptr::eq(single_exposure_pose(&frame, &poses, 3), &frame));
    assert!(std::ptr::eq(single_exposure_pose(&frame, &[], 1), &frame));
}

impl AnimSequenceRenderer {
    pub fn new(
        scene: &Scene,
        first_frame: &EvaluatedFrame,
        width: u32,
        height: u32,
        samples: u32,
        denoise: bool,
        temporal_stability: bool,
    ) -> Self {
        Self::new_for_video(
            scene,
            first_frame,
            width,
            height,
            samples,
            denoise,
            temporal_stability,
            false,
            false,
            RenderDevice::Auto,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_for_video(
        scene: &Scene,
        first_frame: &EvaluatedFrame,
        width: u32,
        height: u32,
        samples: u32,
        denoise: bool,
        temporal_stability: bool,
        _allow_gpu_pipeline: bool,
        _allow_zero_copy: bool,
        device: RenderDevice,
    ) -> Self {
        #[cfg(feature = "cuda")]
        let require_gpu = device == RenderDevice::Gpu;
        let device = device.resolve();
        let w = width.max(1);
        let h = height.max(1);
        #[cfg_attr(not(any(target_os = "macos", feature = "cuda")), allow(unused_variables))]
        let (inc, total_tris) = if device == RenderDevice::Cpu || !gpu_backend_available() {
            // CPU stills build their own BVH from world-space geometry.
            // Do not also retain both the local and world GPU update arrays.
            (
                crate::bvh::IncrementalSceneTris::default(),
                crate::bvh::animation_triangle_count(scene, first_frame),
            )
        } else {
            #[cfg(target_os = "macos")]
            let inc = crate::bvh::IncrementalSceneTris::for_metal(scene, first_frame);
            #[cfg(not(target_os = "macos"))]
            let inc = crate::bvh::IncrementalSceneTris::new(scene, first_frame);
            let count = inc.tris.len();
            (inc, count)
        };
        let denoise = denoise && !denoise_disabled_by_env() && w >= 4 && h >= 4;
        #[cfg_attr(not(any(target_os = "macos", feature = "cuda")), allow(unused_mut))]
        let mut gpu_session_error = None;
        // The resident fast network is the normal animation filter. A requested
        // OIDN or wavelet pass needs linear colour and guides, even without TAA.
        #[cfg(target_os = "macos")]
        let separate_filter = denoise && explicit_video_filter(neoblender_ir::envvar::var("DENOISER").as_deref().ok());
        #[cfg(target_os = "macos")]
        let resident = device != RenderDevice::Cpu && !inc.tris.is_empty() && scene.environment.bloom.is_none();
        #[cfg(target_os = "macos")]
        let (gpu, secondary) = if resident {
            let mut textures = TextureLoader::default().with_scene(scene);
            let mats: Vec<MatInfo> = inc
                .materials
                .iter()
                .cloned()
                .map(|m| MatInfo::load(m, &mut textures))
                .collect();
            let env = cached_env_map(&scene.environment);
            let radius = scene_radius_from_tris(&inc.tris);
            let lights = build_lights(scene, &inc.tris, radius, &mats, &env);
            let _ = tables();
            let ctx = Ctx {
                tris: inc.tris.clone(),
                cpu_bvh: OnceLock::new(),
                bvh4: OnceLock::new(),
                contacts: OnceLock::new(),
                mats,
                obj_inv: inc.obj_inv.clone(),
                obj_tex: object_texspaces(scene, &inc.obj_ids),
                env,
                lights,
                transport: Transport::resolve(&Scene::default()),
                max_bounce: 12,
                delta_glass: false,
                stratify_glass: false,
                sharp_caustics: false,
                pixel_spread: 1.0 / h as f32,
                camera_background: scene.environment.camera_background,
                camera_background_map: scene
                    .environment
                    .camera_background_map
                    .as_ref()
                    .and_then(|spec| textures.load(spec)),
                camera_basis: None,
                raster_fog: scene.environment.raster_fog.clone(),
                raster_ambient: scene
                    .environment
                    .raster_lighting
                    .as_ref()
                    .map_or([0.; 3], |r| r.ambient),
                raster_emission_visible: scene
                    .environment
                    .raster_lighting
                    .as_ref()
                    .is_some_and(|r| r.emission_visible_only),
                raster_direct_rough: scene
                    .environment
                    .raster_lighting
                    .as_ref()
                    .is_some_and(|r| r.direct_rough),
                volume_bounces: if physics_reference() {
                    scene.environment.volume_bounces.min(4)
                } else {
                    scene.cycles.map_or_else(
                        || source().map_or(scene.environment.volume_bounces.min(4), |s| s.volume),
                        |c| c.volume_bounces,
                    )
                },
                fog_box: scene.environment.fog_box.clone(),
                fog_density: scene.environment.fog_density.max(0.0),
                fog_color: scene.environment.fog_color,
                fog_anisotropy: scene.environment.fog_anisotropy.clamp(-0.95, 0.95),
                _p: std::marker::PhantomData,
            };
            let gpu = match crate::metal_pt::GpuAnimSession::new(&ctx, inc.had_opaque_ties) {
                Ok(gpu) => Some(gpu),
                Err(e) => {
                    gpu_session_error = Some(format!("Metal animation session unavailable: {e}"));
                    None
                }
            };
            // Bound memory of two geometry/AS slots and the leased per-frame
            // NN activations. Large scenes and shutter substeps retain the
            // synchronous path. This can be disabled for exact A/B tests.
            let secondary = if gpu.is_some()
                && !separate_filter
                && _allow_gpu_pipeline
                && (w as usize) * (h as usize) <= 1_048_576
                && total_tris <= 250_000
                && neoblender_ir::envvar::var_os("NN_PROFILE").is_none()
            {
                crate::metal_pt::GpuAnimSession::new(&ctx, inc.had_opaque_ties)
                    .ok()
                    .map(|s| (crate::bvh::IncrementalSceneTris::for_metal(scene, first_frame), s))
            } else {
                None
            };
            (gpu, secondary)
        } else {
            (None, None)
        };

        #[cfg(target_os = "macos")]
        let metal_ok = gpu.is_some();
        #[cfg(not(target_os = "macos"))]
        let metal_ok = false;
        #[cfg(target_os = "macos")]
        let gpu_pipeline_slots = usize::from(gpu.is_some()) + usize::from(secondary.is_some());
        #[cfg(not(target_os = "macos"))]
        let gpu_pipeline_slots = 0;
        #[cfg(feature = "cuda")]
        let cuda = if !metal_ok
            && device != RenderDevice::Cpu
            && !inc.tris.is_empty()
            && scene.environment.bloom.is_none()
            && crate::cuda_pt::available()
        {
            let ctx = anim_ctx(scene, &inc, h);
            match crate::cuda_pt::GpuAnimSession::new(&ctx) {
                Ok(s) => Some(s),
                Err(e) => {
                    if require_gpu {
                        gpu_session_error = Some(format!("NVIDIA animation session unavailable: {e}"));
                    } else {
                        eprintln!("hb: NVIDIA animation session unavailable ({e}); using CPU");
                    }
                    None
                }
            }
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let used_gpu = metal_ok || cuda.is_some();
        #[cfg(not(feature = "cuda"))]
        let used_gpu = metal_ok;

        #[cfg(target_os = "macos")]
        let zero_copy_post = if used_gpu
            && !separate_filter
            && _allow_zero_copy
            && neoblender_ir::envvar::var("ANIM_GPU_POST").map_or(true, |s| s != "0")
            && neoblender_ir::envvar::var_os("NN_PROFILE").is_none()
        {
            crate::metal_post::MetalPost::new(w, h).ok()
        } else {
            None
        };
        #[cfg(target_os = "macos")]
        let post_temporal = temporal_stability && zero_copy_post.is_none();
        #[cfg(not(target_os = "macos"))]
        let post_temporal = temporal_stability;
        let postprocess = Some(AnimPostprocess::new(w, h, post_temporal, metal_ok));

        Self {
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            inc,
            #[cfg(target_os = "macos")]
            gpu,
            #[cfg(target_os = "macos")]
            secondary,
            #[cfg(target_os = "macos")]
            zero_copy_post,
            #[cfg(target_os = "macos")]
            metal_failed: false,
            #[cfg(target_os = "macos")]
            separate_filter,
            #[cfg(target_os = "macos")]
            alternate_slots: true,
            #[cfg(feature = "cuda")]
            cuda,
            gpu_session_error,
            device,
            temporal_enabled: temporal_stability,
            locked_seed: None,
            shutter_camera_ends: Vec::new(),
            cpu_history: None,
            display: (ViewTransform::AgX, 0.),
            postprocess,
            cpu_movie: None,
            width: w,
            height: h,
            samples: samples.max(1),
            glass_samples: 0,
            denoise,
            stats: AnimRenderStats {
                total_tris,
                denoiser: if denoise && metal_ok { "metal-nn" } else { "none" },
                used_gpu,
                gpu_pipeline_slots,
                ..Default::default()
            },
        }
    }

    #[cfg_attr(not(target_os = "macos"), allow(unused_mut, unused_variables))]
    pub(crate) fn with_sample_reuse(mut self, allow: bool) -> Self {
        #[cfg(target_os = "macos")]
        {
            if let Some(gpu) = &mut self.gpu {
                gpu.allow_sample_reuse = allow;
            }
            if let Some((_, gpu)) = &mut self.secondary {
                gpu.allow_sample_reuse = allow;
            }
        }
        self
    }

    /// Select the same display transform and exposure as a still. Apply before
    /// the first frame. Temporal history remains in scene-linear space.
    pub fn with_display(mut self, view: ViewTransform, exposure: f32) -> Self {
        self.display = (view, exposure);
        #[cfg(target_os = "macos")]
        if self
            .zero_copy_post
            .as_mut()
            .is_some_and(|p| !p.set_display(view, exposure))
        {
            self.zero_copy_post = None;
            self.postprocess = Some(AnimPostprocess::new(
                self.width,
                self.height,
                self.temporal_enabled,
                false,
            ));
        }
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        if let Some(post) = &mut self.postprocess {
            post.display = self.display;
            #[cfg(target_os = "macos")]
            if post.metal_post.as_mut().is_some_and(|p| !p.set_display(view, exposure)) {
                post.metal_post = None;
            }
        }
        self
    }

    /// Render one frame of the sequence. Pass `shutter_subframes` (1..N frames spanning `[t, t + shutter]`)
    /// to enable true camera + object motion blur; pass `&[]` for crisp shutter=0 rendering.
    /// For one CPU sample pose, supply the evaluated midpoint yourself.
    /// Only GPU camera interpolation uses `next_frame_for_cam_blur` as an endpoint.
    pub fn render_frame(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        next_frame_for_cam_blur: Option<&EvaluatedFrame>,
        shutter_subframes: &[EvaluatedFrame],
        frame_index: usize,
    ) -> ImageBuffer {
        let frame = single_exposure_pose(frame, shutter_subframes, self.samples);
        let pending = self.trace_frame(scene, frame, next_frame_for_cam_blur, shutter_subframes, frame_index);
        self.finish_sync(pending, false).unwrap_or_else(|error| {
            eprintln!("nb: animation frame {frame_index} failed ({error}), invalidating temporal history");
            #[cfg(target_os = "macos")]
            {
                self.metal_failed = true;
            }
            // Without `look(...)`: callers of animation frames apply it per frame (see video.rs).
            let start = Instant::now();
            let (image, _) = cpu_shutter::render(
                scene,
                frame,
                shutter_subframes,
                &PathTraceOptions {
                    width: self.width,
                    height: self.height,
                    samples: self.samples,
                    glass_samples: self.glass_samples,
                    denoise: self.denoise,
                    device: RenderDevice::Cpu,
                    view: self.display.0,
                    exposure: self.display.1,
                    ..Default::default()
                },
                None,
            );
            self.stats.render_cpu_ms += start.elapsed().as_secs_f64() * 1e3;
            self.stats.cpu_frames += 1;
            image
        })
    }

    /// An explicit GPU movie must propagate both submission and completion
    /// errors, including when NB_ANIM_PIPELINE=0 keeps the writer synchronous.
    pub(crate) fn try_gpu_frame(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        next_frame_for_cam_blur: Option<&EvaluatedFrame>,
        shutter_subframes: &[EvaluatedFrame],
        frame_index: usize,
        pipeline: bool,
    ) -> Result<PendingAnimFrame, String> {
        let pending = self.try_trace_frame(
            scene,
            frame,
            next_frame_for_cam_blur,
            shutter_subframes,
            frame_index,
            true,
        )?;
        if pipeline {
            Ok(pending)
        } else {
            self.finish_sync(pending, true).map(PendingAnimFrame::Ready)
        }
    }

    fn finish_sync(&mut self, pending: PendingAnimFrame, require_gpu: bool) -> Result<ImageBuffer, String> {
        let postprocess = self.postprocess.as_mut().expect("postprocess not detached");
        let img = postprocess.finish_for_video(pending, require_gpu);
        self.stats.temporal_ms = postprocess.temporal_ms;
        self.stats.tone_ms = postprocess.tone_ms;
        self.sync_gpu_stats();
        img
    }

    pub(crate) fn sync_gpu_stats(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(gpu) = &self.gpu {
            let mut p = gpu.profile();
            if let Some((_, other)) = &self.secondary {
                p.add(&other.profile());
            }
            self.stats.build_gpu_ms = p.build_gpu_ms;
            self.stats.refit_gpu_ms = p.refit_gpu_ms;
            self.stats.trace_gpu_ms = p.trace_gpu_ms;
            self.stats.denoise_gpu_ms = p.denoise_gpu_ms;
            self.stats.readback_cpu_ms = p.readback_cpu_ms;
            self.stats.slot_wait_ms = p.slot_wait_ms;
            self.stats.deferred_wait_ms = p.deferred_wait_ms;
            self.stats.moving_glass_adaptive_frames = p.moving_glass_adaptive_frames;
            self.stats.moving_glass_full_frames = p.moving_glass_full_frames;
            self.stats.full_spp_frames = p.full_spp_frames;
            self.stats.sample_reuse_frames = p.sample_reuse_frames;
            self.stats.builds = p.builds;
            self.stats.refits = p.refits;
            // Command-buffer timestamp windows from separate queues. Actual
            // hardware occupancy is not implied by timer-window intersection.
            // Both queues submit in order, so sort and sweep intervals.
            p.trace_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
            p.denoise_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (mut i, mut j, mut overlap) = (0, 0, 0.0);
            while i < p.trace_intervals.len() && j < p.denoise_intervals.len() {
                let a = p.trace_intervals[i];
                let b = p.denoise_intervals[j];
                overlap += (a.1.min(b.1) - a.0.max(b.0)).max(0.0);
                if a.1 < b.1 {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            self.stats.nn_overlap_window_ms = 1e3 * overlap;
        }
    }

    pub(crate) fn set_interleaving(&mut self, _enabled: bool) {
        #[cfg(target_os = "macos")]
        {
            self.alternate_slots = _enabled;
        }
    }

    pub(crate) fn take_postprocess(&mut self) -> AnimPostprocess {
        self.postprocess.take().expect("postprocess already detached")
    }

    pub(crate) fn trace_frame(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        next_frame_for_cam_blur: Option<&EvaluatedFrame>,
        shutter_subframes: &[EvaluatedFrame],
        frame_index: usize,
    ) -> PendingAnimFrame {
        self.try_trace_frame(
            scene,
            frame,
            next_frame_for_cam_blur,
            shutter_subframes,
            frame_index,
            false,
        )
        .expect("animation fallback enabled")
    }

    fn try_trace_frame(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        next_frame_for_cam_blur: Option<&EvaluatedFrame>,
        shutter_subframes: &[EvaluatedFrame],
        frame_index: usize,
        require_gpu: bool,
    ) -> Result<PendingAnimFrame, String> {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        let (w, h) = (self.width, self.height);
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        let aspect = w as f64 / h as f64;
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        let _ = next_frame_for_cam_blur;
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        let seed = self.frame_seed(frame_index);

        #[cfg(target_os = "macos")]
        let defer = self.secondary.is_some() && shutter_subframes.is_empty() && next_frame_for_cam_blur.is_none();
        #[cfg(target_os = "macos")]
        let rotate = defer
            && self.alternate_slots
            && frame_index > 0
            && !self.metal_failed
            && !self.inc.resident_rigid_pose(scene, frame);
        #[cfg(target_os = "macos")]
        if rotate {
            // Primary always denotes the most recently submitted slot. Staying
            // on it after a decision cannot rewind the camera or the sequence.
            let (inc, gpu) = self.secondary.as_mut().unwrap();
            std::mem::swap(inc, &mut self.inc);
            std::mem::swap(gpu, self.gpu.as_mut().unwrap());
            self.gpu.as_mut().unwrap().advance_history_from(gpu);
        }
        #[cfg(target_os = "macos")]
        let (inc, gpu) = (&mut self.inc, self.gpu.as_mut());
        #[cfg(target_os = "macos")]
        'incremental: {
            let Some(gpu) = gpu.filter(|_| !self.metal_failed) else {
                break 'incremental;
            };
            let (cam_main, ap_main, foc_main) = resolve_gpu_camera(scene, frame, aspect);
            let to_pt_cam = |cf: &crate::temporal::CameraFrame, ap: f32, foc: f32| crate::metal_pt::Camera {
                eye: cf.eye,
                fwd: cf.fwd,
                right: cf.right,
                up: cf.up,
                half_w: cf.half_w,
                half_h: cf.half_h,
                aperture: ap,
                focus: foc,
            };

            let need_aovs = self.temporal_enabled || self.separate_filter;
            let mut result_gpu = None;

            if shutter_subframes.len() >= 2 && self.samples >= 2 {
                // Multi-substep incremental object + continuous camera shutter motion blur!
                let width = neoblender_ir::envvar::var("ANIM_ORDERED_PACKET")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                let packet = if width > 1 && gpu.packet_program().is_some() {
                    uniform_shutter(self.samples, shutter_subframes, next_frame_for_cam_blur, width)
                } else {
                    1
                };
                gpu.begin_stable_shutter(frame_index, packet, self.samples, ap_main);
                // Scalar control retains the uniform-pose proof, but does not
                // reorder or group any of the original tracing dispatches.
                let packet =
                    if packet > 1 && neoblender_ir::envvar::var("ANIM_PACKET_PROGRAM").as_deref() == Ok("scalar") {
                        1
                    } else {
                        packet
                    };
                if width > 1 {
                    eprintln!("ordered_packet {packet} mask {}", gpu.packet_program().unwrap_or(0));
                }
                let weight = shutter_path_weight(
                    scene,
                    shutter_subframes,
                    next_frame_for_cam_blur,
                    &self.shutter_camera_ends,
                    self.samples,
                );
                let shutter = crate::metal_pt::trace_shutter(
                    self.samples,
                    shutter_subframes.len(),
                    |sub_i, s_cursor, s_cnt, is_last| {
                        // Keep the last step separate: it has no camera interpolation.
                        // trace_shutter retains the original restart boundary and ordinal.
                        if packet > 1 && !is_last && s_cursor % packet != 0 {
                            return Ok(None);
                        }
                        let s_cnt = if packet > 1 && !is_last {
                            packet.min(self.samples - 1 - s_cursor)
                        } else {
                            s_cnt
                        };
                        let sf0 = &shutter_subframes[sub_i];
                        let sf1 = self
                            .shutter_camera_ends
                            .get(sub_i)
                            .or_else(|| shutter_subframes.get(sub_i + 1))
                            .or(next_frame_for_cam_blur);

                        let tu = Instant::now();
                        let upd = inc.update_for_refit(scene, sf0)?;
                        gpu.update_dirty(scene, &inc.tris, &inc.obj_inv, &upd.dirty_ranges)?;
                        self.stats.update_ms += tu.elapsed().as_secs_f64() * 1e3;
                        self.stats.total_moved_tris += upd.moved_tris;

                        let (c0, ap0, foc0) = resolve_gpu_camera(scene, sf0, aspect);
                        let pt_c0 = to_pt_cam(&c0, ap0, foc0);
                        let pt_c1 = sf1.map(|f1| {
                            let (c1, ap1, foc1) = resolve_gpu_camera(scene, f1, aspect);
                            to_pt_cam(&c1, ap1, foc1)
                        });

                        let tt = Instant::now();
                        let result = gpu.trace_substep(
                            &pt_c0,
                            pt_c1.as_ref(),
                            Window::full(w, h),
                            s_cursor,
                            s_cnt,
                            self.samples,
                            weight(s_cnt),
                            seed,
                            self.denoise,
                            self.separate_filter,
                            None,
                            is_last,
                            need_aovs,
                            false,
                            packet > 1,
                            None,
                        );
                        self.stats.trace_ms += tt.elapsed().as_secs_f64() * 1e3;
                        result
                    },
                );
                match shutter {
                    Ok(out) => result_gpu = Some(out),
                    Err(e) if require_gpu => return Err(format!("Metal shutter failed: {e}")),
                    Err(e) => eprintln!("nb: Metal shutter failed ({e}), switching to individual frames"),
                }
            } else {
                let tu = Instant::now();
                let upload = inc.update_for_refit(scene, frame).and_then(|upd| {
                    gpu.update_dirty(scene, &inc.tris, &inc.obj_inv, &upd.dirty_ranges)?;
                    Ok(upd)
                });
                let upd = match upload {
                    Ok(upd) => upd,
                    Err(e) => {
                        // CPU transforms have already advanced. Never reuse a partially updated AS.
                        self.metal_failed = true;
                        if require_gpu {
                            return Err(format!("Metal geometry update failed: {e}"));
                        }
                        eprintln!("nb: Metal geometry update failed ({e}), switching to individual frames");
                        break 'incremental;
                    }
                };
                self.stats.update_ms += tu.elapsed().as_secs_f64() * 1e3;
                self.stats.total_moved_tris += upd.moved_tris;
                if rotate {
                    gpu.adjacent_glass(inc, &self.secondary.as_ref().unwrap().0);
                }

                let pt_c0 = to_pt_cam(&cam_main, ap_main, foc_main);
                let pt_c1 = next_frame_for_cam_blur.map(|f1| {
                    let (c1, ap1, foc1) = resolve_gpu_camera(scene, f1, aspect);
                    to_pt_cam(&c1, ap1, foc1)
                });
                let tt = Instant::now();
                // Accumulator leases are unique even with two geometry slots. Post
                // buffers ping-pong in presentation order on the same command queue.
                let zc = if pt_c1.is_none() {
                    self.zero_copy_post.as_mut().map(|p| {
                        p.prepare_lens([ap_main, foc_main]);
                        (p, cam_main, self.temporal_enabled, frame_index)
                    })
                } else {
                    None
                };
                match gpu.trace_substep(
                    &pt_c0,
                    pt_c1.as_ref(),
                    Window::full(w, h),
                    0,
                    self.samples,
                    self.samples,
                    0.,
                    seed,
                    self.denoise,
                    self.separate_filter,
                    None,
                    true,
                    need_aovs,
                    defer,
                    false,
                    zc,
                ) {
                    Ok(out) => result_gpu = out,
                    Err(error) if require_gpu => return Err(format!("Metal animation trace failed: {error}")),
                    Err(error) => eprintln!("nb: Metal animation trace failed ({error})"),
                }
                self.stats.trace_ms += tt.elapsed().as_secs_f64() * 1e3;
            }

            if self.separate_filter {
                // Only synchronous HDR readback is selected here. This also
                // handles the last substep of a multi-sample camera shutter.
                if let Some(crate::metal_pt::PendingGpuFrame::Ready(f)) = &mut result_gpu {
                    let opt = PathTraceOptions {
                        width: w,
                        height: h,
                        samples: self.samples,
                        ..Default::default()
                    };
                    let (color, stats) = finish_hdr(
                        Output::Still,
                        &opt,
                        Window::new(w, h, None),
                        self.samples,
                        std::mem::take(&mut f.hdr_color).into(),
                        f.albedo.as_slice().into(),
                        f.normal.as_slice().into(),
                        None,
                        0.,
                        "metal",
                        scene.materials.values().any(|m| m.transmission > 1e-4),
                    );
                    self.stats.denoiser = stats.denoiser;
                    self.stats.filter_host_ms += stats.denoise_ms;
                    f.hdr_color = color;
                }
            }
            if let Some(frame_out) = result_gpu {
                self.stats.frames_rendered += 1;
                return Ok(match frame_out {
                    crate::metal_pt::PendingGpuFrame::Rgba(rgba) => PendingAnimFrame::GpuRgba(rgba),
                    other => PendingAnimFrame::Gpu(other, (cam_main, [ap_main, foc_main])),
                });
            }
            // A failed submission may already have advanced the sample or display history.
            self.metal_failed = true;
        }

        #[cfg(feature = "cuda")]
        if let Some(result) =
            self.trace_frame_cuda(scene, frame, next_frame_for_cam_blur, shutter_subframes, seed, aspect)
        {
            match result {
                Ok(frame) => return Ok(frame),
                Err(e) if require_gpu => return Err(format!("NVIDIA frame failed: {e}")),
                Err(e) => eprintln!("hb: NVIDIA frame failed ({e}); using CPU"),
            }
        }

        if require_gpu {
            return Err("GPU animation session lost or did not return a frame".into());
        }
        Ok(self.trace_exposure(
            scene,
            frame,
            shutter_subframes.iter().map(std::borrow::Cow::Borrowed),
            frame_index,
        ))
    }

    pub(crate) fn frame_seed(&self, frame_index: usize) -> u32 {
        if let Some(seed) = self.locked_seed {
            return seed;
        }
        // The default four-phase cycle preserves the established movie sequence.
        if self.temporal_enabled {
            42u32.wrapping_add((frame_index as u32 & 3) * 17)
        } else {
            42u32.wrapping_add((frame_index as u32).wrapping_mul(1009))
        }
    }

    pub(crate) fn enable_cpu_reprojection(&mut self) {
        self.cpu_history = Some(Box::new(cpu_temporal::History::new(
            self.width as usize,
            self.height as usize,
        )));
    }

    pub(crate) fn resolve_cpu_observation(
        &mut self,
        frame: Option<PendingAnimFrame>,
        centered: bool,
    ) -> Option<PendingAnimFrame> {
        let Some(history) = self.cpu_history.as_deref_mut() else {
            return frame;
        };
        let start = Instant::now();
        let result = if centered {
            history.centered(frame)
        } else {
            Some(history.resolve(frame?))
        };
        self.stats.temporal_ms = history.ms;
        self.stats.temporal_history_pixels = history.changed;
        self.stats.cpu_filter_reuse_frames = history.filtered.hits;
        self.stats.temporal_min_history_pixels = history.min_changed.unwrap_or(0);
        self.stats.render_cpu_ms += start.elapsed().as_secs_f64() * 1e3;
        result
    }

    // A synchronous post failure may have counted a traced frame which was
    // never delivered. Do not re-enter the failed backend via a single still.
    pub(crate) fn switch_shutter_to_cpu(&mut self, delivered: usize) {
        self.stats.frames_rendered = delivered;
        self.device = RenderDevice::Cpu;
        self.shutter_camera_ends.clear();
    }

    pub(crate) fn trace_exposure<'f>(
        &mut self,
        scene: &Scene,
        frame: &'f EvaluatedFrame,
        poses: impl ExactSizeIterator<Item = std::borrow::Cow<'f, EvaluatedFrame>>,
        frame_index: usize,
    ) -> PendingAnimFrame {
        let seed = self.frame_seed(frame_index);
        // The single-frame renderer can still use a GPU when the incremental
        // session is unavailable (for example a scene with bloom).
        self.stats.frames_rendered += 1;
        let opts = PathTraceOptions {
            width: self.width,
            height: self.height,
            samples: self.samples,
            glass_samples: self.glass_samples,
            max_bounces: 12,
            denoise: self.denoise,
            seed: seed as u64,
            device: self.device,
            view: self.display.0,
            exposure: self.display.1,
            ..PathTraceOptions::default()
        };
        let start = Instant::now();
        // The video writer applies the look once, including per-frame grain.
        let cache = self.cpu_movie.as_deref_mut();
        let (image, profile) = if let Some(history) = self.cpu_history.as_deref_mut() {
            debug_assert_eq!(poses.len(), 0);
            try_trace(scene, frame, &opts, false, Some(FilmPass::Pair(history)), cache)
                .expect("CPU fallback always enabled")
        } else {
            cpu_shutter::render_poses(scene, frame, poses, &opts, cache)
        };
        self.stats.denoiser = profile.denoiser;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if profile.device == "cpu" {
            self.stats.cpu_frames += 1;
            self.stats.render_cpu_ms += ms;
        } else {
            self.stats.single_frame_gpu_frames += 1;
            self.stats.single_frame_gpu_ms += ms;
        }
        PendingAnimFrame::Ready(image)
    }
    /// NVIDIA path of [`Self::trace_frame`]. A missing session or frame returns
    /// `None`. Keep device errors so the caller can enforce explicit GPU requests.
    #[cfg(feature = "cuda")]
    fn trace_frame_cuda(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        next_frame_for_cam_blur: Option<&EvaluatedFrame>,
        shutter_subframes: &[EvaluatedFrame],
        seed: u32,
        aspect: f64,
    ) -> Option<Result<PendingAnimFrame, String>> {
        let w = self.width;
        let h = self.height;
        let gpu = self.cuda.as_mut()?;
        let (cam_main, ap_main, foc_main) = resolve_gpu_camera(scene, frame, aspect);
        let to_pt_cam = |cf: &crate::temporal::CameraFrame, ap: f32, foc: f32| crate::cuda_pt::Camera {
            eye: cf.eye,
            fwd: cf.fwd,
            right: cf.right,
            up: cf.up,
            half_w: cf.half_w,
            half_h: cf.half_h,
            aperture: ap,
            focus: foc,
        };
        let need_aovs = self.temporal_enabled;
        let mut result_gpu = None;
        let mut failure = None;
        if shutter_subframes.len() >= 2 && self.samples >= 2 {
            let m = shutter_subframes.len().min(self.samples as usize);
            let weight = shutter_path_weight(
                scene,
                shutter_subframes,
                next_frame_for_cam_blur,
                &self.shutter_camera_ends,
                self.samples,
            );
            let base_spp = self.samples / m as u32;
            let rem = self.samples % m as u32;
            let mut s_cursor = 0u32;
            for sub_i in 0..m {
                let s_cnt = base_spp + u32::from((sub_i as u32) < rem);
                let sf0 = &shutter_subframes[sub_i];
                let sf1 = self
                    .shutter_camera_ends
                    .get(sub_i)
                    .or_else(|| shutter_subframes.get(sub_i + 1))
                    .or(next_frame_for_cam_blur);
                let tu = Instant::now();
                let upd = match self.inc.update_for_refit(scene, sf0).and_then(|upd| {
                    gpu.update_dirty(&self.inc.tris, &self.inc.obj_inv, &upd.dirty_ranges)?;
                    Ok(upd)
                }) {
                    Ok(upd) => upd,
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                };
                self.stats.update_ms += tu.elapsed().as_secs_f64() * 1e3;
                self.stats.total_moved_tris += upd.moved_tris;
                let (c0, ap0, foc0) = resolve_gpu_camera(scene, sf0, aspect);
                let pt_c0 = to_pt_cam(&c0, ap0, foc0);
                let pt_c1 = sf1.map(|f1| {
                    let (c1, ap1, foc1) = resolve_gpu_camera(scene, f1, aspect);
                    to_pt_cam(&c1, ap1, foc1)
                });
                let tt = Instant::now();
                let is_last = sub_i + 1 == m;
                match gpu.trace_substep(
                    &pt_c0,
                    pt_c1.as_ref(),
                    w,
                    h,
                    s_cursor,
                    s_cnt,
                    self.samples,
                    weight(s_cnt),
                    seed,
                    self.denoise,
                    is_last,
                    need_aovs,
                    self.display == (ViewTransform::AgX, 0.),
                    &cam_main,
                ) {
                    Ok(Some(out)) => result_gpu = Some(out),
                    Ok(None) => {}
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
                self.stats.trace_ms += tt.elapsed().as_secs_f64() * 1e3;
                s_cursor += s_cnt;
            }
        } else {
            let tu = Instant::now();
            failure = self
                .inc
                .update_for_refit(scene, frame)
                .and_then(|upd| {
                    gpu.update_dirty(&self.inc.tris, &self.inc.obj_inv, &upd.dirty_ranges)?;
                    self.stats.total_moved_tris += upd.moved_tris;
                    Ok(())
                })
                .err();
            self.stats.update_ms += tu.elapsed().as_secs_f64() * 1e3;
            if failure.is_none() {
                let pt_c0 = to_pt_cam(&cam_main, ap_main, foc_main);
                let pt_c1 = next_frame_for_cam_blur.map(|f1| {
                    let (c1, ap1, foc1) = resolve_gpu_camera(scene, f1, aspect);
                    to_pt_cam(&c1, ap1, foc1)
                });
                let tt = Instant::now();
                match gpu.trace_substep(
                    &pt_c0,
                    pt_c1.as_ref(),
                    w,
                    h,
                    0,
                    self.samples,
                    self.samples,
                    0.,
                    seed,
                    self.denoise,
                    true,
                    need_aovs,
                    self.display == (ViewTransform::AgX, 0.),
                    &cam_main,
                ) {
                    Ok(out) => result_gpu = out,
                    Err(e) => failure = Some(e),
                }
                self.stats.trace_ms += tt.elapsed().as_secs_f64() * 1e3;
            }
        }
        self.stats.build_gpu_ms = gpu.profile.build_gpu_ms;
        self.stats.refit_gpu_ms = gpu.profile.refit_gpu_ms;
        self.stats.trace_gpu_ms = gpu.profile.trace_gpu_ms;
        self.stats.denoise_gpu_ms = gpu.profile.denoise_gpu_ms;
        self.stats.readback_cpu_ms = gpu.profile.readback_cpu_ms;
        self.stats.builds = gpu.profile.builds;
        self.stats.refits = gpu.profile.refits;
        if let Some(error) = failure {
            // Do not keep a half-updated session around; later frames go to the CPU.
            self.cuda = None;
            return Some(Err(error));
        }
        let frame_out = result_gpu?;
        self.stats.frames_rendered += 1;
        Some(Ok(PendingAnimFrame::Cuda(frame_out, (cam_main, [ap_main, foc_main]))))
    }
}

/// Path-tracer context of an animation session's first frame (materials, world, lights; the triangles are the
/// incremental set, updated per frame by the session).
#[cfg(feature = "cuda")]
fn anim_ctx<'a>(scene: &Scene, inc: &crate::bvh::IncrementalSceneTris, h: u32) -> Ctx<'a> {
    let mut textures = TextureLoader::default().with_scene(scene);
    let mats: Vec<MatInfo> = inc
        .materials
        .iter()
        .cloned()
        .map(|m| MatInfo::load(m, &mut textures))
        .collect();
    let env = cached_env_map(&scene.environment);
    let radius = scene_radius_from_tris(&inc.tris);
    let lights = build_lights(scene, &inc.tris, radius, &mats, &env);
    let _ = tables();
    Ctx {
        tris: inc.tris.clone(),
        cpu_bvh: OnceLock::new(),
        contacts: OnceLock::new(),
        bvh4: OnceLock::new(),
        mats,
        obj_inv: inc.obj_inv.clone(),
        obj_tex: object_texspaces(scene, &inc.obj_ids),
        env,
        lights,
        transport: Transport::resolve(&Scene::default()),
        max_bounce: 12,
        delta_glass: false,
        stratify_glass: false,
        sharp_caustics: false,
        pixel_spread: 1.0 / h as f32,
        camera_background: scene.environment.camera_background,
        camera_background_map: scene
            .environment
            .camera_background_map
            .as_ref()
            .and_then(|spec| textures.load(spec)),
        // The NVIDIA kernels take the camera basis per frame from the launch parameters.
        camera_basis: None,
        raster_fog: scene.environment.raster_fog.clone(),
        raster_ambient: scene
            .environment
            .raster_lighting
            .as_ref()
            .map_or([0.; 3], |r| r.ambient),
        raster_emission_visible: scene
            .environment
            .raster_lighting
            .as_ref()
            .is_some_and(|r| r.emission_visible_only),
        raster_direct_rough: scene
            .environment
            .raster_lighting
            .as_ref()
            .is_some_and(|r| r.direct_rough),
        volume_bounces: if physics_reference() {
            scene.environment.volume_bounces.min(4)
        } else {
            scene.cycles.map_or_else(
                || source().map_or(scene.environment.volume_bounces.min(4), |s| s.volume),
                |c| c.volume_bounces,
            )
        },
        fog_box: scene.environment.fog_box.clone(),
        fog_density: scene.environment.fog_density.max(0.0),
        fog_color: scene.environment.fog_color,
        fog_anisotropy: scene.environment.fog_anisotropy.clamp(-0.95, 0.95),
        _p: std::marker::PhantomData,
    }
}

#[cfg(test)]
mod analytic_light_tests {
    use super::*;

    fn setup(kind: LightKind) -> (LightSet, std::sync::Arc<EnvMap>) {
        let mut scene = Scene::new();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        scene.lights.push(neoblender_ir::Light {
            id: "source".into(),
            energy: 10.,
            color: [1.; 3],
            kind,
        });
        let env = cached_env_map(&scene.environment);
        (build_lights(&scene, &[], 2., &[], &env), env)
    }

    #[test]
    fn dark_world_texels_do_not_steal_a_fixed_fraction_of_a_bright_light() {
        let (w, h) = (256, 128);
        let mut pixels = vec![[0.; 3]; w * h];
        let hot = w * h / 2 + w / 2;
        pixels[hot] = [32_768.; 3];
        let env = EnvMap::from_registered("sky", w, h, pixels).unwrap();
        let mut scene = Scene::new();
        scene.environment.hdri_path = Some("sky".into());
        let ls = build_lights(&scene, &[], 1., &[], &env);
        // Sweep every possible high-coordinate value in an equatorial
        // dark bucket. Its probability (~1e-6) is below every refined
        // threshold. A 24-bit lookup alone always keeps the first draw
        // in that dark bucket (one in 512), instead of selecting the sun.
        let bucket = hot + 1;
        let steps = (1 << 24) / (w * h);
        assert!(env.alias[bucket].prob > 0. && env.alias[bucket].prob < 0.25 / steps as f32);
        assert_eq!(env.alias[bucket].alias as usize, hot);
        for i in 0..steps {
            let u = (bucket * steps + i) as f32 / 16_777_216.;
            for extra in [0.25, 0.75] {
                let draw = sample_light(&ls, &env, &[], &[], [0.; 3], [0.5, u, 0.5, extra]).unwrap();
                assert!(draw.pdf > 1. && draw.le[0] > 10_000., "stratum {i}: {:?}", draw.le);
            }
        }
    }

    #[test]
    fn panel_draws_find_the_exact_rounded_interval_across_blocks() {
        let mut scene = Scene::new();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        // Two blocks plus a short one. Include zero local weights and
        // non-panels in the same distribution.
        for j in 0..2 * PANEL_BLOCK + 3 {
            let position = [(j % 23) as f64 * 0.2, (j % 37) as f64 * 0.1, 3.];
            let kind = if j % 5 == 1 {
                LightKind::Point { position, radius: 0.02 }
            } else {
                LightKind::Area {
                    position,
                    target: if j % 7 == 0 { [0., 0., 9.] } else { [0.; 3] },
                    size: [0.7, 0.45],
                }
            };
            scene.lights.push(neoblender_ir::Light {
                id: format!("lamp{j}"),
                energy: (j % 13 + 1) as f32,
                color: [0.2, 1., 0.6],
                kind,
            });
        }
        let env = cached_env_map(&scene.environment);
        let ls = build_lights(&scene, &[], 3., &[], &env);
        for p in [[0.; 3], [0.1, 0.3, 2.9], [1., 10., -2.]] {
            for start in (0..ls.sel_pdf.len()).step_by(PANEL_BLOCK) {
                let end = (start + PANEL_BLOCK).min(ls.sel_pdf.len());
                let mut sums = Vec::new();
                let mut sum = 0.;
                for i in start..end {
                    let l = &ls.analytic[i];
                    let weight = if let LightShape::Rect { c, n, lu, lv, .. } = l.shape {
                        let d = sub(p, c);
                        let d2 = dot(d, d);
                        if dot(d, n) <= 0. {
                            0.
                        } else {
                            let area = lu * lv;
                            (dot(l.le, l.le) / 3.).sqrt() * area * (dot(d, n) / d2.max(1e-20).sqrt()).max(0.05)
                                / d2.max(0.25 * area)
                        }
                    } else {
                        light_local_weight(&ls, p, i)
                    };
                    sum += weight;
                    sums.push(sum);
                }
                let (base, limit) = (ls.sel_cdf[start], ls.sel_cdf[end]);
                let scale = (1. - LIGHT_MIX_FLOOR) / sum;
                let floor = LIGHT_MIX_FLOOR / (end - start) as f32;
                let mut lo = base;
                for (k, s) in sums.into_iter().enumerate() {
                    let t = s * scale + (k + 1) as f32 * floor;
                    let hi = if start + k + 1 == end {
                        limit
                    } else {
                        (base + (limit - base) * t).min(limit)
                    };
                    let expected = (start + k, hi - lo);
                    assert_eq!(panel_distribution(&ls, p, start + k, None), expected);
                    if hi > lo {
                        for u in [lo, f32::from_bits(hi.to_bits() - 1)] {
                            assert_eq!(panel_distribution(&ls, p, find_cdf(&ls.sel_cdf, u), Some(u)), expected);
                        }
                    }
                    lo = hi;
                }
                assert_eq!(lo, limit);
            }
        }
    }

    fn sample_and_hit(kind: LightKind, energy: f32) {
        let (ls, env) = setup(kind);
        let origin = [0.; 3];
        let mut e = 0.;
        let n = 64;
        for i in 0..n {
            for j in 0..n {
                let u = [0.5, (i as f32 + 0.5) / n as f32, (j as f32 + 0.5) / n as f32, 0.];
                let s = sample_light(&ls, &env, &[], &[], origin, u).unwrap();
                assert!(s.mis);
                let l = &ls.analytic[0];
                let hit = round_light_hit(l, origin, s.dir, origin, f32::INFINITY).unwrap();
                assert!((hit.pdf / s.pdf - 1.).abs() < 1e-5);
                assert_eq!(hit.le, s.le);
                assert!(round_light_hit(l, origin, s.dir, origin, 0.25).is_none());
                let through = round_light_hit(l, scale(s.dir, 0.1), s.dir, origin, f32::INFINITY).unwrap();
                assert!((through.pdf / s.pdf - 1.).abs() < 1e-5);
                e += f64::from(s.le[0] * s.dir[2] / s.pdf);
            }
        }
        let got = e as f32 / (n * n) as f32;
        assert!((got / energy - 1.).abs() < 0.001, "{got} vs {energy}");
    }

    #[test]
    fn physics_sun_hit_pdf() {
        let sun = |angle_deg| LightKind::Sun {
            direction: [0., 0., -1.],
            angle_deg,
        };
        // Validate the integral for the installed cone weight independently
        // of the strength calibration performed when the light is built.
        let (wide, _) = setup(sun(120.));
        sample_and_hit(sun(120.), wide.analytic[0].le[0] * 0.75);
        let (ls, env) = setup(sun(0.));
        let s = sample_light(&ls, &env, &[], &[], [0.; 3], [0.5; 4]).unwrap();
        assert!(!s.mis);
        assert_eq!(s.le[0] / s.pdf, 10.);
        assert!(round_light_hit(&ls.analytic[0], [0.; 3], s.dir, [0.; 3], f32::INFINITY).is_none());
    }

    #[test]
    fn physics_point_energy_and_hit_pdf() {
        let point = |radius| LightKind::Point {
            position: [0., 0., 1.],
            radius,
        };
        sample_and_hit(point(0.8), 10. / (4. * PI * (1. + 0.8 * 0.8)));
        let (ls, env) = setup(point(0.));
        let s = sample_light(&ls, &env, &[], &[], [0.; 3], [0.5; 4]).unwrap();
        assert!(!s.mis);
        assert_eq!(s.le[0] / s.pdf, 10. / (4. * PI));
        assert!(round_light_hit(&ls.analytic[0], [0.; 3], s.dir, [0.; 3], f32::INFINITY).is_none());
    }
}

#[cfg(test)]
mod core_di_tests {
    use super::*;
    #[test]
    fn core_discrete_light_support_and_integral() {
        let mut scene = Scene::new();
        for i in 0..36 {
            scene.lights.push(neoblender_ir::Light {
                id: i.to_string(),
                energy: if i == 4 { 1000. } else { 1. },
                color: [1.; 3],
                kind: LightKind::Point {
                    position: [(i % 6) as f64, (i / 6) as f64, 1.],
                    radius: 0.,
                },
            });
        }
        let env = cached_env_map(&scene.environment);
        let ls = build_lights(&scene, &[], 4., &[], &env);
        assert_eq!(crate::light_grid::mode(&ls, false), 0);
        use crate::light_grid::{build, Distribution::*};
        for kind in [Soft, Fine, FineSoft, Balanced] {
            let data = build(&ls, kind);
            assert!(data[8..]
                .chunks_exact(ls.sel_pdf.len() + 1)
                .all(|row| row[0] == 0. && row.last() == Some(&1.) && row.windows(2).all(|pair| pair[0] < pair[1])));
        }
        let grid = build(&ls, Local);
        let n = ls.sel_pdf.len();
        let mut rows = 0;
        for row in grid[8..].chunks_exact(n + 1) {
            assert_eq!((row[0], row[n]), (0., 1.));
            let mut integral = 0f64;
            for (i, q) in row.windows(2).enumerate() {
                let prob = q[1] - q[0];
                assert!(prob > 0. && prob.is_finite());
                let base = ls.sel_pdf[i];
                integral += f64::from(prob * (base / prob) / base * (i + 1) as f32);
            }
            assert!((integral - (n * (n + 1) / 2) as f64).abs() < 0.0001);
            rows += 1;
        }
        assert_eq!(rows, (grid[3] as usize).pow(3));
        let row = &grid[8..8 + n + 1];
        let mut freq = vec![0; n];
        let mut estimate = 0.;
        for k in 0..65536 {
            let mut sampler = Sampler::new(3, 9, 17, k);
            let u = sampler.next4()[0];
            let mut total = 0.;
            let mut picked = 0;
            for j in 0..4 {
                let uk = (((u * 16777216.) as u32) ^ (j << 22)) as f32 / 16777216.;
                let i = find_cdf(row, uk);
                if j == 0 {
                    freq[i] += 1;
                }
                let w = 1. / (row[i + 1] - row[i]);
                total += w;
                if j == 0 || sampler.next1() * total < w {
                    picked = i;
                }
            }
            estimate += f64::from(total) * (picked + 1) as f64 / 4.;
        }
        // A prefix cuts at most one Sobol stratum. An interior interval cuts two.
        let mut prefix = 0;
        for (i, hits) in freq.into_iter().enumerate() {
            prefix += hits;
            assert!((prefix as f32 - 65536. * row[i + 1]).abs() <= 1.);
        }
        let exact = (n * (n + 1) / 2) as f64;
        assert!(
            (estimate / (65536. * exact) - 1.).abs() < 0.015,
            "{}",
            estimate / (65536. * exact)
        );
    }
}

#[cfg(target_os = "macos")]
#[path = "video_temporal.rs"]
pub(crate) mod video_temporal;

#[cfg(test)]
#[path = "physics_reference_tests.rs"]
mod physics_reference_tests;

#[cfg(test)]
#[path = "terminal_light_tests.rs"]
mod terminal_light_tests;

#[cfg(test)]
#[path = "physics_many_tests.rs"]
mod physics_many_tests;

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1 NB_CYCLES_BSDF=1 in a fresh process"]
fn cycles_directional_bsdf() {
    assert!(cycles_bsdf() && !reciprocal_bsdf() && physics_unclamped());
    let n = [0., 0., 1.];
    let material = |transmission, roughness, metallic| MatInfo {
        m: Material {
            ior: 1.5,
            transmission,
            roughness,
            metallic,
            ..Default::default()
        },
        emission: [0.; 3],
        transparency: 0.,
        bump: None,
        has_proc: false,
        maps: None,
    };
    let make = |mi: &MatInfo, back| {
        build_closure(
            mi,
            [1.; 3],
            mi.m.roughness,
            mi.m.metallic,
            [0.; 3],
            n,
            n,
            n,
            back,
            0.,
            None,
        )
    };
    // Integrate the reflection hemisphere only. A white furnace alone hides
    // the exchange between transmission and reflection on a rough interface.
    let glass = make(&material(1., 0.94, 0.), true);
    let mut reflection = 0.;
    for i in 0..2048 {
        let mu = (i as f32 + 0.5) / 2048.;
        let wo = [(1. - mu * mu).sqrt(), 0., mu];
        reflection += eval_closure(&glass, n, wo).0[0] * TAU / 2048.;
    }
    assert!((0.060..0.072).contains(&reflection), "{reflection}");
    let smooth = make(&material(0., 0., 0.), false);
    // At normal incidence only the diffuse substrate sees the point source.
    assert!((eval_closure(&smooth, n, n).0[0] * PI - 0.96).abs() < 0.002);
    let metal = make(&material(0., 0.94, 1.), false);
    let wo = [0.8, 0., 0.6];
    let single = eval_lobe(&metal.lobes[0], n, wo, false);
    assert_eq!(eval_closure(&metal, n, wo), single);
}

#[test]
fn smooth_point_does_not_pick_up_a_continuous_specular_peak() {
    let n = [0., 0., 1.];
    for kind in [LobeKind::Metal, LobeKind::Spec, LobeKind::Coat, LobeKind::Glass] {
        let l = Lobe {
            kind,
            n,
            alpha: 0.,
            eta: 1.5,
            weight: [1.; 3],
            sw: 1.,
            ..EMPTY_LOBE
        };
        assert_eq!(eval_lobe(&l, n, n, false), ([0.; 3], 0.));
        let mut c = Closure {
            directional: false,
            reciprocal: reciprocal_bsdf(),
            caustics: 3,
            lobes: arrayvec::ArrayVec::new(),
            ng: n,
            sw_sum: 0.,
            emission: [0.; 3],
        };
        c.push(l);
        let (wo, _, mass, label) = sample_closure(&c, n, [0.; 4], None).unwrap();
        assert!(label == Label::Mirror && mass > 0.);
        assert_eq!(wo, n);
    }
}

/// Benchmark-only reciprocity probe. Remove the projected cosine from the response.
#[cfg(feature = "bench-linear")]
#[doc(hidden)]
pub fn physics_brdf(m: Material, a: f32, b: f32) -> [f32; 3] {
    let mi = MatInfo {
        m,
        emission: [0.; 3],
        transparency: 0.,
        bump: None,
        has_proc: false,
        maps: None,
    };
    let n = [0., 0., 1.];
    let wi = [a.sin(), 0., a.cos()];
    let wo = [b.sin(), 0., b.cos()];
    let c = build_closure(
        &mi,
        mi.m.base_color,
        mi.m.roughness,
        mi.m.metallic,
        [0.; 3],
        n,
        n,
        wi,
        false,
        0.,
        None,
    );
    eval_closure(&c, wi, wo).0.map(|x| x / wo[2])
}
