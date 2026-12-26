//! Bidirectional time integration of separate light paths before sensor filtering.
//! No radiance atlas, spatial crop list or previous display image is involved.
use super::{copy, Buffer, Camera, Params};
use crate::metal_pt::{self, transport::Trace};
use crate::pathtracer::{resolve_gpu_camera, AnimRenderStats, AnimSequenceRenderer, RenderDevice};
use neoblender_ir::{EvaluatedFrame, Scene};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{io::Write, ops::Range, ptr::NonNull, time::Instant};

// Longer histories are restricted to the opt-in single-site experiments.
// Only the inner +/-10 samples can access a mixed quadrant's second layer.
const MAX: usize = 33;
const MIXED_SLOTS: usize = 21;

// Shared with transport_paths in metal_pt.metal and the film kernels
// in transport.metal. No production animation option sets these bits.
const SPLIT: u32 = 1;
const NEAREST: u32 = 2;
const PIXEL_BOX: u32 = 4;
const AFTER_NN: u32 = 8;
const NATIVE_FILTER: u32 = 16;
const GUIDE_MOTION: u32 = 32;
const LOCAL_SHARP: u32 = 64;
const LOCAL_SPECULAR: u32 = 128;
const UNFOLD: u32 = 256;
const PHASES: u32 = 512;
const LAYERS: u32 = 1024;
const SEPARATE: u32 = 8192;
const DENSE: u32 = 16384;
const ANGLES: u32 = 32768;
const DIRECTIONAL: u32 = 65536;
const RELAXED: u32 = 131072;
const OPTICAL: u32 = HOLD | LAYERS | SEPARATE | ANGLES;
const ENDPOINT: u32 = 1 << 18;
const UNCONDITIONED: u32 = 1 << 19;
const TIGHT: u32 = 1 << 20;
const APPORTION: u32 = 1 << 22;
const COMPACT: u32 = 1 << 25;
const CLIP_TRIANGLE: u32 = 1 << 26;
const THIRD_LAYER: u32 = 1 << 27;
const MATERIAL_RESPONSE: u32 = 1 << 28;
const TWO_PATHS: u32 = 1 << 29;
const LOCAL_TANGENT: u32 = 1 << 30;
const ANGULAR_EXTENT: u32 = 1 << 31;
const SPARSE: u32 = JOINED | APPORTION | STAGGER | FINE | COMPACT;
const STAGGER: u32 = 1 << 24;
const FINE: u32 = 1 << 23;
const LEAN: u32 = 1 << 21;
const JOINED: u32 = OPTICAL | DIRECTIONAL | ENDPOINT;
const PRIMARY_ONLY: u32 = 2048;
const COARSE: u32 = 4096;

const POINT: u32 = SPLIT | NEAREST | PIXEL_BOX;
const SENSOR: u32 = POINT | NATIVE_FILTER;
const COUPLED: u32 = SENSOR | GUIDE_MOTION;
const HOLD: u32 = COUPLED | LOCAL_SHARP;

#[derive(Debug)]
struct Options {
    radius: usize,
    mode: u32,
    scheme: u32,
}
impl Options {
    fn parse(spec: &str, samples: u32) -> Result<Self, String> {
        if !matches!(samples, 4 | 8 | 12 | 16 | 24 | 32) {
            return Err("expected 4,8,12,16,24,32 paths per pixel".into());
        }
        let (r, mode) = spec.split_once(',').ok_or("expected radius,mode")?;
        let radius = r.parse::<usize>().map_err(|_| "invalid temporal radius")?;
        if radius > MAX / 2 {
            return Err("temporal radius exceeds the mode limit".into());
        }
        let scheme = match mode {
            "audit" => 1, // 2 is reserved for the independent reference launch
            "diagonal" => 3,
            "paired" => 4,
            "cross" => 5,
            "single" => 6,
            "fullone" => 7,
            "edge" => 8,
            "lobe" => 9,
            "bend" => 10,
            "shell" => 11,
            "quiet" => 12,
            "trim" => 13,
            "brass" => 14,
            "polish" => 15,
            "stream" => 16,
            "duet" => 17,
            "arc" => 18,
            "weave" => 19,
            "fan" => 30,
            "swing" => 31,
            "pivot" => 32,
            "stride" => 33,
            "facet" => 34,
            "mesh" => 35,
            "tile" => 36,
            "span" => 37,
            "span3" => 38,
            "steady" => 28,
            "bank" => 29,
            "cycle" => 40,
            "net" => 41,
            "quasi" => 42,
            "braid" => 43,
            "anchor" => 44,
            "native64" => 20,
            "native96" => 21,
            "native128" => 22,
            "inset96" => 23,
            "wide128" => 24,
            "wide160" => 25,
            "defer160" => 45,
            "defer192" => 46,
            "defer224" => 47,
            "linear160" => 48,
            "even160" => 49,
            "silk160" => 50,
            "silk192" => 51,
            "even192" => 52,
            "even128" => 58,
            "even112" => 59,
            "sail" => 53,
            "keel" => 54,
            "foil" => 55,
            "wake" => 56,
            "broadside" => 57,
            "pivot1" => 60,
            "pivot2" => 61,
            "pivot3" => 62,
            "pivot4" => 63,
            "pivot5" => 64,
            "pivot6" => 65,
            "rate1" => 66,
            "rate2" => 67,
            "rate3" => 68,
            "rate4" => 69,
            "rate5" => 70,
            "compact1" => 71,
            "compact2" => 72,
            "compact3" => 73,
            "compact4" => 74,
            "compact5" => 75,
            "compact6" => 76,
            "sprint1" => 77,
            "sprint2" => 78,
            "sprint3" => 79,
            "sprint4" => 80,
            "sprint5" => 81,
            "sprint6" => 82,
            "queue1" => 83,
            "queue2" => 84,
            "queue3" => 85,
            "queue4" => 86,
            "queue5" => 87,
            "queue6" => 88,
            "burst1" => 89,
            "burst2" => 90,
            "burst3" => 91,
            "burst4" => 92,
            "burst5" => 93,
            "burst6" => 94,
            "protect" => 26,
            "guard" => 27,
            _ => 0,
        };
        if radius > MIXED_SLOTS / 2 && !(60..=94).contains(&scheme) {
            return Err("extended radius requires single-site routing".into());
        }
        let mode = match mode {
            "surface" => 0,
            "split" => SPLIT,
            "point" => POINT,
            "late" => POINT | AFTER_NN,
            "sensor" => SENSOR,
            "control" => COUPLED & !SPLIT,
            "coupled" => COUPLED,
            "hold" => HOLD,
            "layers" => HOLD | LAYERS,
            "direct" => HOLD | LAYERS | PRIMARY_ONLY,
            "coarse" => HOLD | LAYERS | COARSE,
            "sheets" => HOLD | LAYERS | SEPARATE,
            "dense" => HOLD | LAYERS | SEPARATE | DENSE,
            "planes" => HOLD | LAYERS | SEPARATE | PRIMARY_ONLY,
            "slope" => OPTICAL,
            "rays" => OPTICAL | DIRECTIONAL,
            "broad" => OPTICAL | DIRECTIONAL | RELAXED,
            "rays2" => OPTICAL | DIRECTIONAL | COARSE,
            "contact" => JOINED,
            "cap2" | "diagonal" | "paired" | "cross" | "single" | "fullone" | "edge" | "lobe" | "bend" | "shell"
            | "quiet" | "trim" | "brass" | "polish" => (SPARSE & !FINE) | TWO_PATHS,
            "native64" | "native96" | "native128" | "inset96" | "wide128" | "wide160" | "defer160" | "defer192"
            | "defer224" | "protect" | "guard" => (SPARSE & !FINE) | TWO_PATHS,
            "linear160" | "silk160" | "silk192" => (SPARSE & !(FINE | NEAREST)) | TWO_PATHS,
            "even112" | "even128" | "even160" | "even192" => (SPARSE & !FINE) | TWO_PATHS,
            "stream" | "duet" | "arc" | "weave" | "fan" | "swing" | "pivot" | "stride" => (SPARSE & !FINE) | TWO_PATHS,
            "facet" | "mesh" | "tile" | "span" => (SPARSE & !FINE) | TWO_PATHS | ANGULAR_EXTENT,
            "span3" => (SPARSE & !FINE) | LEAN | ANGULAR_EXTENT,
            "steady" | "bank" => (SPARSE & !FINE) | LEAN,
            "burst1" | "burst2" | "burst3" | "burst4" | "burst5" | "burst6" | "queue1" | "queue2" | "queue3"
            | "queue4" | "queue5" | "queue6" | "sprint1" | "sprint2" | "sprint3" | "sprint4" | "sprint5"
            | "sprint6" | "compact1" | "compact2" | "compact3" | "compact4" | "compact5" | "compact6" | "rate1"
            | "rate2" | "rate3" | "rate4" | "rate5" | "pivot1" | "pivot2" | "pivot3" | "pivot4" | "pivot5"
            | "pivot6" | "sail" | "keel" | "foil" | "wake" | "broadside" | "cycle" | "net" | "quasi" | "braid"
            | "anchor" => (SPARSE & !FINE) | TWO_PATHS,
            "multi" | "audit" => SPARSE | THIRD_LAYER,
            "response" => SPARSE | THIRD_LAYER | MATERIAL_RESPONSE,
            "tangent" => SPARSE | CLIP_TRIANGLE | LOCAL_TANGENT,
            "clip" => SPARSE | CLIP_TRIANGLE,
            "sparse" => SPARSE,
            "sparse3" => SPARSE | LEAN,
            "lean" => JOINED | LEAN,
            "mass" => JOINED | APPORTION,
            "fine" => JOINED | APPORTION | FINE,
            "stagger" => JOINED | APPORTION | STAGGER,
            "stagger6" => JOINED | APPORTION | STAGGER | FINE,
            "light6" => JOINED | APPORTION | STAGGER | FINE | LEAN,
            "strict" => JOINED | TIGHT,
            "unweighted" => OPTICAL | DIRECTIONAL | UNCONDITIONED,
            "contact2" => JOINED | COARSE,
            "fresh" => HOLD | LOCAL_SPECULAR,
            "unfold" => COUPLED | UNFOLD,
            "phase" => PHASES | SPLIT | NEAREST | GUIDE_MOTION | LOCAL_SHARP,
            _ => return Err("unknown path transport mode".into()),
        };
        if mode & LAYERS != 0 && !matches!(samples, 4 | 8) {
            return Err("footprint integration requires four or eight paths".into());
        }
        Ok(Self { radius, mode, scheme })
    }
}

fn taps(index: usize, count: usize, radius: usize) -> Range<usize> {
    index.saturating_sub(radius)..(index + radius + 1).min(count)
}

/// One translating island. The first-hit material tag is already in each
/// packet. It identifies the island exactly only if no static face shares it.
struct Island {
    tags: [u32; 4],
    offsets: Vec<[f32; 4]>,
    lo: [f32; 4],
    hi: [f32; 4],
}

fn island(frames: &[EvaluatedFrame], inc: &crate::bvh::IncrementalSceneTris) -> Option<Island> {
    let start = frames.first()?;
    if frames.iter().any(|f| {
        f.bone_world != start.bone_world
            || f.object_world.keys().ne(start.object_world.keys())
            || f.object_aabb.keys().ne(start.object_aabb.keys())
    }) {
        return None;
    }
    let mut active = vec![false; inc.obj_ids.len()];
    let mut offsets = Vec::new();
    let mut lo = [f32::INFINITY; 4];
    let mut hi = [f32::NEG_INFINITY; 4];
    for (idx, id) in inc.obj_ids.iter().enumerate() {
        let first = start.object_world.get(id)?;
        let bounds = start.object_aabb.get(id)?;
        if frames
            .iter()
            .all(|f| f.object_world.get(id) == Some(first) && f.object_aabb.get(id) == Some(bounds))
        {
            continue;
        }
        active[idx] = true;
        let mut path = Vec::with_capacity(frames.len());
        let point = |p: neoblender_ir::Vec3| [p.x, p.y, p.z];
        for f in frames {
            let world = f.object_world.get(id)?;
            if first.cols[..3] != world.cols[..3] {
                return None;
            }
            let b = f.object_aabb.get(id)?;
            let mut shift = [0f32; 4];
            for (k, v) in shift.iter_mut().take(3).enumerate() {
                let d = world.cols[3][k] - first.cols[3][k];
                if !d.is_finite()
                    || (point(b.min)[k] - point(bounds.min)[k] - d).abs() > 1e-5
                    || (point(b.max)[k] - point(bounds.max)[k] - d).abs() > 1e-5
                {
                    return None;
                }
                *v = d as f32;
                lo[k] = lo[k].min(point(bounds.min)[k] as f32);
                hi[k] = hi[k].max(point(bounds.max)[k] as f32);
            }
            path.push(shift);
        }
        if !offsets.is_empty() && offsets != path {
            return None;
        }
        offsets = path;
    }
    lo[3] = 0.;
    hi[3] = 0.;
    let mut moving = [0u32; 4];
    let mut stationary = [0u32; 4];
    for tri in &inc.tris {
        let tag = tri.mat_idx as usize + 1;
        let mask = if *active.get(tri.obj_idx as usize)? {
            &mut moving
        } else {
            &mut stationary
        };
        *mask.get_mut(tag / 32)? |= 1 << (tag % 32);
    }
    if moving == [0; 4] || (0..4).any(|k| moving[k] & stationary[k] != 0) {
        return None;
    }
    Some(Island {
        tags: moving,
        offsets,
        lo,
        hi,
    })
}

// Expand the receiver-to-light segment to a conservative cone containing the
// entire emitter. Negative w denotes a distant light and encodes -(1+tan(theta)).
const MAX_EMITTERS: usize = 16;
fn emitter_cones(scene: &Scene) -> Result<([[f32; 4]; MAX_EMITTERS], usize), String> {
    use neoblender_ir::LightKind;
    let mut cones = [[0.; 4]; MAX_EMITTERS];
    let mut n = 0;
    for light in scene.lights.iter().filter(|l| l.energy > 0.) {
        let (pos, radius) = match light.kind {
            LightKind::Area { position, size, .. } => {
                (position, 0.5 * size[0].abs().max(1e-4).hypot(size[1].abs().max(1e-4)))
            }
            LightKind::Point { position, radius } => (position, radius.abs()),
            LightKind::Spot { position, .. } => (position, 0.),
            LightKind::Sun { direction, angle_deg } => {
                let len = direction[0].hypot(direction[1]).hypot(direction[2]);
                if len < 1e-10 || angle_deg >= 179. {
                    return Err("unsupported directional light for motion".into());
                }
                (
                    direction.map(|x| -x / len),
                    -1. - (0.5 * angle_deg.max(0.)).to_radians().tan(),
                )
            }
        };
        let cone = [pos[0] as f32, pos[1] as f32, pos[2] as f32, radius as f32];
        if n == MAX_EMITTERS || !cone.iter().all(|v| v.is_finite()) {
            return Err("invalid or too many motion emitters".into());
        }
        cones[n] = cone;
        n += 1;
    }
    Ok((cones, n))
}

impl Island {
    fn swept(&self, range: Range<usize>) -> [[f32; 4]; 2] {
        let mut lo = [f32::INFINITY; 4];
        let mut hi = [f32::NEG_INFINITY; 4];
        for d in &self.offsets[range] {
            for k in 0..3 {
                lo[k] = lo[k].min(self.lo[k] + d[k]);
                hi[k] = hi[k].max(self.hi[k] + d[k]);
            }
        }
        lo[3] = 0.;
        hi[3] = 0.;
        [lo, hi]
    }
}

#[repr(C, align(16))]
struct Batch {
    post: Params,
    cameras: [Camera; MAX],
    span: [u32; 4],
    moving: [u32; 4],
    offsets: [[f32; 4]; MAX],
    lower: [f32; 4],
    upper: [f32; 4],
    swept: [[f32; 4]; 2],
    emitters: [[f32; 4]; MAX_EMITTERS],
}
const _: () = assert!(std::mem::size_of::<Batch>() <= 4096);

fn encode(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    p: &Batch,
    buffers: &[&Buffer],
    size: [u32; 2],
) -> Result<(), String> {
    let enc = cmd.computeCommandEncoder().ok_or("transport encoder")?;
    enc.setComputePipelineState(pso);
    // SAFETY: the constant block is copied and every buffer stays alive until completion.
    unsafe {
        enc.setBytes_length_atIndex(NonNull::from(p).cast(), std::mem::size_of::<Batch>(), 0);
        for (i, b) in buffers.iter().enumerate() {
            enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
        }
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: size[0] as usize,
            height: size[1] as usize,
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

fn run(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    p: &Batch,
    buffers: &[&Buffer],
    size: [u32; 2],
) -> Result<(), String> {
    let cmd = queue.commandBuffer().ok_or("transport command")?;
    encode(&cmd, pso, p, buffers, size)?;
    cmd.commit();
    cmd.waitUntilCompleted();
    if cmd.status() != MTLCommandBufferStatus::Completed {
        let msg = cmd
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_default();
        return Err(format!("transport error: {msg}"));
    }
    Ok(())
}

fn write_diagnostic(raw: &std::path::Path, ext: &str, data: &[u8]) -> Result<(), String> {
    std::fs::File::create_new(raw.with_extension(ext))
        .and_then(|mut f| f.write_all(data))
        .map_err(|e| e.to_string())
}

pub fn render(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    size: [u32; 2],
    samples: u32,
    spec: &str,
    writer: &mut impl Write,
    stats: &mut AnimRenderStats,
) -> Result<(), String> {
    render_with_display(scene, frames, size, samples, spec, [1., 0., 0., 0.], writer, stats)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_with_display(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    size: [u32; 2],
    samples: u32,
    spec: &str,
    transform: [f32; 4],
    writer: &mut impl Write,
    stats: &mut AnimRenderStats,
) -> Result<(), String> {
    let clock = Instant::now();
    let options = Options::parse(spec, samples)?;
    let [w, h] = size;
    let pixels = w as usize * h as usize;
    if !(16..=4_194_304).contains(&pixels) || w < 4 || h < 4 || frames.is_empty() {
        return Err("path transport needs 4x4 to 4M pixels".into());
    }
    let audit = options.scheme == 1;
    if options.scheme > 0 && (samples != 4 || !w.is_multiple_of(8) || !h.is_multiple_of(8)) {
        return Err("diagnostic and interleaved modes need 4 strata and dimensions divisible by 8".into());
    }
    let env = &scene.environment;
    if env.fog_box.is_some()
        || env.fog_density > 0.
        || env.raster_fog.is_some()
        || env.bloom.is_some()
        || env.look.is_some()
    {
        return Err("path transport does not yet support volumes or lens effects".into());
    }
    let span = super::shot::checkpoint::span(
        frames.len(),
        neoblender_ir::envvar::var("ANIM_SHOT_SPAN").ok().as_deref(),
    )?;
    // Optional diagnostic runs can capture the exact bytes
    // passed to the encoder. A probe must never overwrite an earlier one.
    let mut raw = match neoblender_ir::envvar::var("ANIM_TRANSPORT_RGBA") {
        Ok(path) if span.len() == 1 => Some(std::fs::File::create_new(path).map_err(|e| e.to_string())?),
        Ok(_) => return Err("a raw diagnostic requires a single output frame".into()),
        Err(_) => None,
    };
    let diagnostics = if audit {
        Some(std::path::PathBuf::from(
            neoblender_ir::envvar::var("ANIM_TRANSPORT_RGBA").map_err(|_| "audit requires a single raw export")?,
        ))
    } else {
        None
    };
    let cams = frames
        .iter()
        .map(|f| {
            let (cam, aperture, _) = resolve_gpu_camera(scene, f, w as f64 / h as f64);
            if aperture != 0. {
                return Err("transport requires pinhole cameras".to_string());
            }
            Ok(cam)
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Do not move object-space radiance as though it were stationary. For
    // geometry animation, keep the new estimator at zero temporal radius.
    let motion = frames.iter().any(|f| {
        f.object_world != frames[0].object_world
            || f.bone_world != frames[0].bone_world
            || f.object_aabb != frames[0].object_aabb
    });
    let compensate = motion && neoblender_ir::envvar::var("ANIM_TRANSPORT_RIGID").as_deref() == Ok("1");
    let radius = if motion && !compensate { 0 } else { options.radius };
    let slots = radius * 2 + 1;
    let first = span.start.saturating_sub(radius);
    let mut renderer = AnimSequenceRenderer::new_for_video(
        scene,
        &frames[first],
        w,
        h,
        samples,
        true,
        false,
        false,
        false,
        RenderDevice::Gpu,
    );
    let translate = if compensate {
        Some(island(frames, &renderer.inc).ok_or("motion has no unambiguous translation tags")?)
    } else {
        None
    };
    let (emitters, n_emitters) = if compensate {
        emitter_cones(scene)?
    } else {
        ([[0.; 4]; MAX_EMITTERS], 0)
    };
    let inspect_history = compensate && options.scheme == 83 && pixels <= 256 * 256;
    let gpu = renderer.gpu.as_mut().ok_or("transport needs a native Metal scene")?;
    let (dev, queue) = metal_pt::device_queue()?;
    let hi = [w * 2, h * 2];
    // Preserve the original queue layout and classification while delaying
    // only the independent paths. No filtered future pixel can be a donor.
    let deferred = matches!(options.scheme, 45..=52 | 58 | 59);
    let post_scheme = if deferred { 25 } else { options.scheme };
    let mut trace = Trace::new(gpu, hi, slots, options.mode, options.scheme)?;
    // The digital sequence must have the same coordinates after a restart.
    // The centre of the original shot is independent of the requested span.
    let anchor = cams[cams.len() / 2];
    trace.anchor = Some(metal_pt::Camera {
        eye: anchor.eye,
        fwd: anchor.fwd,
        right: anchor.right,
        up: anchor.up,
        half_w: anchor.half_w,
        half_h: anchor.half_h,
        aperture: 0.,
        focus: 1.,
    });
    let src = concat!(
        include_str!("../metal_post.metal"),
        "\n",
        include_str!("transport.metal")
    );
    let library = dev
        .newLibraryWithSource_options_error(&NSString::from_str(src), None)
        .map_err(|e| format!("transport error: {}", e.localizedDescription()))?;
    let kernel = |name| {
        let f = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or("missing temporal path kernel")?;
        dev.newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| e.localizedDescription().to_string())
    };
    let integrate = kernel("integrate_paths")?;
    let develop = kernel("develop_film")?;
    let output = kernel("output_film")?;
    let make = |bytes| {
        dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or("transport buffer")
    };
    // Diagnostic quadrants append three estimates per selected stratum.
    let extra = if audit { pixels / 64 * 12 * 24 } else { 0 };
    let recon = make(pixels * 4 * 24 + extra)?;
    let color = make(pixels * 16)?;
    let albedo = make(pixels * 16)?;
    let normal = make(pixels * 16)?;
    let display = make(pixels * 4)?;
    let phases_enabled = options.mode & PHASES != 0;
    let filtered = if phases_enabled {
        make(pixels * 4 * 12)?
    } else {
        color.clone()
    };
    let (n, data, gamut, logs) = crate::tonemap::agx_gpu_lut().ok_or("transport requires AgX")?;
    let lut = make(std::mem::size_of_val(data))?;
    copy(&lut, data);
    let mut next = first;
    let mut times = Vec::new();
    let mut geometry = Vec::new();
    let mut distribution = Vec::new();
    let mut outputs = Vec::new();
    let mut nn_ms = 0.;
    let setup = clock.elapsed().as_secs_f64();
    // Opt-in per-dispatch telemetry survives error returns that preclude
    // emitting the usual end-of-shot JSON. Never synchronize the GPU here.
    let timed = neoblender_ir::envvar::var("ANIM_TRANSPORT_TIMINGS").as_deref() == Ok("1");
    let report = |i: usize, phase: &str, result: Result<(), String>, elapsed: f64| {
        if timed {
            eprintln!(
                "path_tick {}",
                serde_json::json!({"frame":i,"phase":phase,"ok":result.is_ok(),"seconds":elapsed})
            );
        }
        result.map(|()| elapsed)
    };
    let requested = span.clone();
    let camera = |index: usize| {
        let c = cams[index];
        metal_pt::Camera {
            eye: c.eye,
            fwd: c.fwd,
            right: c.right,
            up: c.up,
            half_w: c.half_w,
            half_h: c.half_h,
            aperture: 0.,
            focus: 1.,
        }
    };
    // Only static, non-deferred passes reconstruct a complete slot without
    // depending on mutable scene state or a prior pass of this slot.
    let retry =
        !motion && !deferred && !audit && neoblender_ir::envvar::var("ANIM_TRANSPORT_RETRY").as_deref() == Ok("1");
    let reject = neoblender_ir::envvar::var("ANIM_TRANSPORT_REJECT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    for i in span {
        let range = taps(i, frames.len(), radius);
        while next < range.end {
            let t = Instant::now();
            if motion && next > first {
                let inc = &mut renderer.inc;
                let upd = inc.update_for_refit(scene, &frames[next])?;
                gpu.update_dirty(scene, &inc.tris, &inc.obj_inv, &upd.dirty_ranges)?;
                renderer.stats.total_moved_tris += upd.moved_tris;
            }
            // sample() drains all in-flight commands even on error. A slot
            // isn't visible to the compositor until we advance next below.
            let before = (
                trace.clips.len(),
                trace.thirds.len(),
                trace.extras.len(),
                trace.refresh.len(),
            );
            let mut repeated = false;
            let mut started = t;
            loop {
                let result = trace.sample(
                    gpu,
                    &camera(next),
                    next,
                    samples / 4,
                    diagnostics.as_deref().filter(|_| next == i),
                    if deferred || !requested.contains(&next) {
                        metal_pt::transport::Pass::Prefix
                    } else {
                        metal_pt::transport::Pass::Full
                    },
                );
                let result = if result.is_ok() && reject == Some(next) && !repeated {
                    Err(String::from("test rejection after path generation"))
                } else {
                    result
                };
                let elapsed = started.elapsed().as_secs_f64();
                match report(next, "sample", result, elapsed) {
                    Ok(seconds) => {
                        times.push(seconds);
                        break;
                    }
                    Err(e)
                        if retry
                            && !repeated
                            && [
                                "kIOGPUCommandBufferCallbackErrorHang",
                                "kIOGPUCommandBufferCallbackErrorInnocentVictim",
                                "test rejection after path generation",
                            ]
                            .iter()
                            .any(|s| e.contains(s)) =>
                    {
                        trace.clips.truncate(before.0);
                        trace.thirds.truncate(before.1);
                        trace.extras.truncate(before.2);
                        trace.refresh.truncate(before.3);
                        eprintln!(
                            "slot_retry {}",
                            serde_json::json!({"frame":next,"output":i,"seconds":elapsed,"error":e})
                        );
                        repeated = true;
                        started = Instant::now();
                    }
                    Err(e) => return Err(e),
                }
            }
            geometry.push(trace.visibility_seconds);
            distribution.push(trace.bins);
            next += 1;
        }
        if deferred {
            let t = Instant::now();
            let result = trace.sample(
                gpu,
                &camera(i),
                i,
                samples / 4,
                None,
                metal_pt::transport::Pass::Complete,
            );
            let elapsed = report(i, "complete", result, t.elapsed().as_secs_f64())?;
            let j = i - first;
            if distribution[j][2] != trace.bins[2] {
                return Err("deferred queue does not match the classified mask".into());
            }
            distribution[j][3] += trace.bins[3];
            times[j] += elapsed;
            trace.refresh[j] = elapsed;
        }
        let t = Instant::now();
        let current = Camera::from(cams[i]);
        let mut p = Batch {
            post: Params {
                display: transform,
                current,
                previous: current,
                size: [w, h, n, post_scheme],
                flags: [options.mode, radius as u32, u32::from(compensate), 0],
                gamut,
                logs,
            },
            cameras: [current; MAX],
            span: [range.start as u32, range.end as u32, i as u32, slots as u32],
            moving: [0; 4],
            offsets: [[0.; 4]; MAX],
            lower: [0.; 4],
            upper: [0.; 4],
            swept: [[0.; 4]; 2],
            emitters,
        };
        if let Some(v) = &translate {
            p.moving = v.tags;
            p.lower = v.lo;
            p.upper = v.hi;
            p.swept = v.swept(range.clone());
            p.swept[0][3] = n_emitters as f32;
            p.swept[1][3] = if inspect_history { 1. } else { 0. };
            for j in range.clone() {
                p.offsets[j % slots] = v.offsets[j];
            }
        }
        for j in range {
            p.cameras[j % slots] = cams[j].into();
        }
        let mut bindings = vec![&trace.ring, &recon];
        // Bind tails by absolute time modulo 21, independently of the
        // primary ring size. The inner span has at most 21 unique residues.
        let mut planes = [&trace.ring; MIXED_SLOTS];
        for j in taps(i, frames.len(), radius.min(MIXED_SLOTS / 2)) {
            planes[j % MIXED_SLOTS] = trace.tails[j % slots].as_ref().unwrap_or(&trace.ring);
        }
        bindings.extend(planes);
        // The two ablations see exactly the same current-frame packets.
        // The normal 21-time result is evaluated last and goes to the encoder.
        for local in (0..=u32::from(audit)).rev() {
            p.span[0] = if local == 1 {
                i as u32
            } else {
                i.saturating_sub(radius) as u32
            };
            p.span[1] = if local == 1 {
                i as u32 + 1
            } else {
                ((i + radius + 1).min(frames.len())) as u32
            };
            run(queue, &integrate, &p, &bindings, hi)?;
            if let Some(path) = &diagnostics {
                // SAFETY: all commands have retired. Each sampled location writes
                // three complete PathEstimate records to the appended buffer.
                let buf = unsafe {
                    std::slice::from_raw_parts(recon.contents().as_ptr().cast::<u8>().add(pixels * 4 * 24), extra)
                };
                write_diagnostic(path, &format!("layers{local}"), buf)?;
            }
            // normal.w is unused in the four-quadrant diagnostic. Only inspect
            // the primary layer after the GPU has retired the whole dispatch.
            let diagnostic = if inspect_history {
                // SAFETY: one 3*half4 record per site. The command completed above.
                let sites =
                    unsafe { std::slice::from_raw_parts(recon.contents().as_ptr().cast::<[u16; 12]>(), pixels * 4) };
                let mut counts = [0usize; 3];
                for site in sites.iter().filter(|x| x[3] != 0xbc00) {
                    counts[match site[11] {
                        0xbc00 => 0,
                        0x3c00 => 1,
                        _ => 2,
                    }] += 1;
                }
                Some(counts)
            } else {
                None
            };
            let phases = if phases_enabled { 4 } else { 1 };
            let mut resolve = t.elapsed().as_secs_f64();
            for k in 0..phases {
                p.post.flags[2] = k;
                let prep = Instant::now();
                run(queue, &develop, &p, &[&recon, &color, &albedo, &normal], size)?;
                resolve += prep.elapsed().as_secs_f64();
                if let Some(path) = &diagnostics {
                    p.post.flags[3] = 1;
                    run(queue, &output, &p, &[&color, &lut, &display], size)?;
                    p.post.flags[3] = 0;
                    // SAFETY: output kernel completed on all pixels.
                    let buf =
                        unsafe { std::slice::from_raw_parts(display.contents().as_ptr().cast::<u8>(), pixels * 4) };
                    write_diagnostic(path, &format!("unfiltered{local}"), buf)?;
                }
                let inputs = crate::metal_nn::Inputs {
                    color: &color,
                    albedo: &albedo,
                    normal: &normal,
                    stride: 4,
                    inv: 1.,
                    scale: None,
                    smooth_glints: false,
                };
                if options.scheme >= 71 {
                    // The display kernel reads the packed float3 result before
                    // the NN plan is returned to the pool. No CPU staging.
                    let ticket =
                        crate::metal_nn::submit_animation_post(w as usize, h as usize, &inputs, None, |cb, linear| {
                            encode(cb, &output, &p, &[linear, &lut, &display], size)
                        })?;
                    nn_ms += ticket.wait_done(0.)?.0;
                    continue;
                }
                let (rgb, elapsed, _, _) =
                    crate::metal_nn::submit(w as usize, h as usize, &inputs)?.wait_profiled(0.)?;
                nn_ms += elapsed;
                if rgb.len() != pixels || rgb.iter().flatten().any(|v| !v.is_finite()) {
                    return Err("invalid path reconstruction".into());
                }
                // SAFETY: exactly one native image per phase, with no GPU
                // reads until every contiguous region has been initialized.
                unsafe {
                    let dst = filtered.contents().as_ptr().cast::<[f32; 3]>().add(k as usize * pixels);
                    std::ptr::copy_nonoverlapping(rgb.as_ptr(), dst, pixels);
                }
            }
            if options.scheme < 71 {
                run(queue, &output, &p, &[&filtered, &lut, &display], size)?;
            }
            if local == 1 {
                // SAFETY: the display buffer contains exactly w*h output pixels.
                let buf = unsafe { std::slice::from_raw_parts(display.contents().as_ptr().cast::<u8>(), pixels * 4) };
                write_diagnostic(diagnostics.as_ref().unwrap(), "local", buf)?;
                continue;
            }
            let ready = t.elapsed().as_secs_f64();
            // SAFETY: display is a complete w*h RGBA8 plane. The command has
            // retired and cannot be resubmitted until this write returns.
            let bytes = unsafe { std::slice::from_raw_parts(display.contents().as_ptr().cast::<u8>(), pixels * 4) };
            if options.scheme >= 71 && bytes.chunks_exact(4).any(|px| px[3] != 255) {
                return Err("non-finite path reconstruction".into());
            }
            if let Some(file) = raw.as_mut() {
                file.write_all(bytes).map_err(|e| e.to_string())?;
            }
            writer.write_all(bytes).map_err(|e| e.to_string())?;
            let written = t.elapsed().as_secs_f64();
            renderer.stats.write_ms += (written - ready) * 1e3;
            renderer.stats.frames_rendered += 1;
            outputs.push(
                serde_json::json!({"frame":i,"rejected_borrowed_unused":diagnostic,"resolve":resolve,"ready":ready,"write":written-ready,"total":written}),
            );
        }
    }
    renderer.sync_gpu_stats();
    renderer.stats.denoise_gpu_ms += nn_ms;
    *stats = renderer.stats;
    eprintln!(
        "transport {}",
        serde_json::json!({"start":first,"radius":radius,"setup":setup,"bins":distribution,"visibility_seconds":geometry,"path_seconds":times,"outputs":outputs,"clips":trace.clips,"thirds":trace.thirds,"extras":trace.extras,"refresh":trace.refresh,"scratch_bytes":trace.scratch_bytes(),"packet_bytes":trace.retained_bytes(),"primary_bytes":trace.ring.length(),"secondary_bytes":trace.tails.iter().map(|t| t.as_ref().map_or(0,|v| v.length())).collect::<Vec<_>>(),"motion":motion,"compensated":compensate})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn swept_volume_includes_interior_turns_only_in_range() {
        let motion = Island {
            tags: [0; 4],
            lo: [-1., 0., 1., 0.],
            hi: [1., 2., 4., 0.],
            offsets: vec![[99., 0., 0., 0.], [0.; 4], [2., -3., 4., 0.], [0.; 4], [-90.; 4]],
        };
        assert_eq!(motion.swept(1..4), [[-1., -3., 1., 0.], [3., 2., 8., 0.]]);
        assert_eq!(motion.swept(1..2), [motion.lo, motion.hi]);
    }

    #[test]
    fn reject_ambiguous_rigid_islands() {
        use neoblender_ir::{Aabb, Mat4, SceneObject, Transform, TriMesh, Vec3};
        let mut s = Scene::new();
        s.meshes.insert(
            "m".into(),
            TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]),
        );
        let mut a = EvaluatedFrame::default();
        for id in ["cart", "wall"] {
            s.objects.insert(
                id.into(),
                SceneObject {
                    id: id.into(),
                    mesh_id: "m".into(),
                    material_id: "studio_clay".into(),
                    transform: Transform::IDENTITY,
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
            a.object_world.insert(id.into(), Mat4::IDENTITY);
            a.object_aabb.insert(
                id.into(),
                Aabb {
                    min: Vec3::new(0., 0., 0.),
                    max: Vec3::new(1., 1., 0.),
                },
            );
        }
        let mut inc = crate::bvh::IncrementalSceneTris::new(&s, &a);
        let mut b = a.clone();
        let shift = Vec3::new(2., 0., 0.);
        b.object_world.insert("cart".into(), Mat4::from_translation(shift));
        b.object_aabb.insert(
            "cart".into(),
            Aabb {
                min: shift,
                max: Vec3::new(3., 1., 0.),
            },
        );
        let mut frames = [a, b];
        assert!(island(&frames, &inc).is_none(), "shared material");
        inc.tris[0].mat_idx = 34;
        let ok = island(&frames, &inc).unwrap();
        assert_eq!(ok.tags, [0, 8, 0, 0]);
        assert_eq!(ok.offsets[1], [2., 0., 0., 0.]);
        inc.tris[0].mat_idx = 127;
        assert!(island(&frames, &inc).is_none(), "tag exceeds mask");
        inc.tris[0].mat_idx = 34;
        frames[1].object_world.get_mut("cart").unwrap().cols[1][1] = -1.;
        assert!(island(&frames, &inc).is_none(), "not a translation");
        frames[1].object_world.get_mut("cart").unwrap().cols[1][1] = 1.;
        frames[1].object_aabb.get_mut("cart").unwrap().max.z = 0.25;
        assert!(island(&frames, &inc).is_none(), "deformed bounds");
    }

    #[test]
    fn rolling_window_uses_each_time_once_and_never_reads_a_replaced_slot() {
        assert!(std::mem::size_of::<Batch>() <= 4096);
        for radius in 0..=MAX / 2 {
            let mut ring = [usize::MAX; MAX];
            let mut next = 0;
            for i in 0..240 {
                let span = taps(i, 240, radius);
                while next < span.end {
                    ring[next % (radius * 2 + 1)] = next;
                    next += 1;
                }
                assert!(span.clone().all(|j| ring[j % (radius * 2 + 1)] == j));
                assert!(span.contains(&i));
                let mut bound = [false; MIXED_SLOTS];
                for j in taps(i, 240, radius.min(MIXED_SLOTS / 2)) {
                    assert!(span.contains(&j) && !bound[j % MIXED_SLOTS]);
                    bound[j % MIXED_SLOTS] = true;
                }
            }
            assert_eq!(next, 240);
        }
    }
    #[test]
    fn shader_flags_match_the_recorded_variants() {
        for (name, value) in [
            ("surface", 0),
            ("split", 1),
            ("point", 7),
            ("late", 15),
            ("sensor", 23),
            ("control", 54),
            ("coupled", 55),
            ("hold", 119),
            ("fresh", 247),
            ("unfold", 311),
            ("phase", 611),
            ("contact", 369783),
            ("lean", 2466935),
            ("mass", 4564087),
            ("fine", 12952695),
            ("stagger", 21341303),
            ("stagger6", 29729911),
            ("light6", 31827063),
            ("sparse", 63284343),
            ("sparse3", 65381495),
            ("cap2", 591766647),
            ("clip", 130393207),
            ("multi", 197502071),
            ("response", 465937527),
            ("tangent", 1204135031),
        ] {
            let options = Options::parse(&format!("8,{name}"), 8).unwrap();
            assert_eq!(options.mode, value);
            assert_eq!(options.radius, 8);
        }
    }

    #[test]
    fn experimental_rates_do_not_alias_the_fallback_or_clip_buffers() {
        for (name, scheme) in [
            ("audit", 1),
            ("stream", 16),
            ("wide160", 25),
            ("steady", 28),
            ("mesh", 35),
            ("span3", 38),
            ("cycle", 40),
            ("anchor", 44),
            ("defer160", 45),
            ("defer192", 46),
            ("even192", 52),
            ("sail", 53),
            ("pivot1", 60),
            ("pivot6", 65),
            ("rate5", 70),
            ("compact6", 76),
            ("sprint6", 82),
            ("queue6", 88),
            ("burst6", 94),
            ("even128", 58),
        ] {
            let options = Options::parse(&format!("10,{name}"), 4).unwrap();
            assert_eq!(options.scheme, scheme);
            assert_eq!(options.mode & ANGULAR_EXTENT != 0, (34..=38).contains(&scheme));
            assert_eq!(options.mode & CLIP_TRIANGLE, 0);
            assert!(options.mode & COMPACT != 0);
            assert_eq!(options.mode & FINE != 0, scheme == 1);
        }
    }

    #[test]
    fn single_site_workgroups_cover_each_quadrant_once() {
        // Mirror the Metal gather dispatch. Every 8x8 group owns a
        // stratum, and every 16x16 tile of the high-res film is complete.
        let mut seen = [false; 256];
        for lane in 0..256 {
            let route = |x: usize| 2 * (x & 7) + ((x >> 3) & 1);
            let x = route(lane % 16);
            let y = route(lane / 16);
            let dest = y * 16 + x;
            assert_eq!((x % 2, y % 2), ((lane % 16) / 8, lane / 128));
            assert!(!seen[dest]);
            seen[dest] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn all_queue_variants_keep_the_same_sensor_and_layer_bindings() {
        let expected = Options::parse("10,sail", 4).unwrap().mode;
        for (family, first) in [("compact", 71), ("sprint", 77), ("queue", 83), ("burst", 89)] {
            for index in 0..6 {
                let spec = format!("16,{family}{}", index + 1);
                let options = Options::parse(&spec, 4).unwrap();
                assert_eq!(options.scheme, first + index);
                assert_eq!(options.mode, expected);
                assert_eq!(options.radius, 16);
            }
        }
        assert!(Options::parse("16,sail", 4).is_err());
        assert!(Options::parse("17,queue1", 4).is_err());
    }

    #[test]
    fn validate_sample_strata_and_maximum_radius() {
        assert!(Options::parse("4,split", 8).is_ok());
        assert!(Options::parse("4,split", 10).is_err());
        assert!(Options::parse("11,split", 8).is_err());
        assert!(Options::parse("10,contact", 4).is_ok());
        assert!(Options::parse("16,rate2", 4).is_ok());
        assert!(Options::parse("17,rate2", 4).is_err());
        assert!(Options::parse("4,lean", 12).is_err());
        assert!(Options::parse("4,typo", 8).is_err());
    }
}
