//! Opt-in shot-space rendering for static sets with optional tracked repairs. NB_ANIM_SHOT=1 uses
//! one angular atlas. 2..16 use a sampled light field with depth checks.
//! NB_ANIM_SHOT=auto derives view counts, material tests and repairs from the shot.
//! The ordinary renderer and its history are never inputs to reconstruction.

mod auto;
pub(super) mod checkpoint;
mod repair;
use super::{copy, Buffer, Camera, Params};
use crate::metal_pt::{self, GpuAnimSession};
use crate::pathtracer::Window;
use crate::pathtracer::{resolve_gpu_camera, AnimRenderStats, AnimSequenceRenderer, RenderDevice};
use crate::temporal::CameraFrame;
use neoblender_ir::{EvaluatedFrame, Scene};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use repair::Repairs;
use std::{ffi::c_void, io::Write, ptr::NonNull, time::Instant};

const MAX_VIEWS: usize = 16;

pub(crate) struct Plan {
    film: [u32; 2],
    atlas: [u32; 2],
    frames: Vec<CameraFrame>,
    views: Vec<CameraFrame>,
    repairs: Repairs,
    automatic: bool,
}

pub(crate) fn plan(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    w: u32,
    h: u32,
    shutter: f32,
    device: RenderDevice,
) -> Result<Option<Plan>, String> {
    let Ok(v) = neoblender_ir::envvar::var("ANIM_SHOT") else {
        return Ok(None);
    };
    if v == "0" {
        return Ok(None);
    }
    let automatic = v == "auto";
    let moving = if automatic { auto::detect(frames)? } else { Vec::new() };
    let dynamic = !moving.is_empty();
    let k = if automatic {
        if dynamic {
            16
        } else {
            12
        }
    } else {
        v.parse::<usize>()
            .map_err(|_| "NB_ANIM_SHOT expects auto or 1..16 views")?
    };
    let scale = if automatic {
        if dynamic {
            1.32
        } else {
            1.30
        }
    } else {
        neoblender_ir::envvar::var("ANIM_SHOT_SCALE")
            .unwrap_or_else(|_| "1.25".into())
            .parse::<f32>()
            .map_err(|_| "invalid shot scale")?
    };
    if !(1..=MAX_VIEWS.min(frames.len())).contains(&k)
        || !(1.0..=2.0).contains(&scale)
        || w < 4
        || h < 4
        || u64::from(w) * u64::from(h) > 4_194_304
    {
        return Err("shot cache expects 1..16 views, 1..2 scale and 4x4 to 4M pixels".into());
    }
    let env = &scene.environment;
    if device.resolve() == RenderDevice::Cpu
        || shutter != 0.0
        || env.look.is_some()
        || env.bloom.is_some()
        || env.fog_box.is_some()
        || env.fog_density > 0.0
        || env.raster_fog.is_some()
        || env.camera_background_map.is_some()
    {
        return Err("shot cache requires Metal, zero shutter, no volume, screen background or lens effects".into());
    }
    let cameras = track(scene, frames, w as f64 / h as f64)?;
    let repairs = if automatic {
        auto::motion(scene, frames, &cameras, [w, h], moving)?
    } else {
        Repairs::new(scene, frames, &cameras, [w, h])?
    };
    if repairs.guide && k == 1 {
        return Err("guide requires multiple views".into());
    }
    if repairs.movers.is_empty() {
        require_static(frames)?;
    }
    if k > 1 && !repairs.layers && scene.materials.values().any(|m| m.transmission > 1e-5 || m.alpha < 1.) {
        return Err("multi-view shot cache needs opaque materials".into());
    }
    let mut p = Plan::layout(cameras, k, [w, h], scale)?;
    p.repairs = repairs;
    p.automatic = automatic;
    Ok(Some(p))
}

fn mirror_params(arg: &str) -> Result<[f32; 4], String> {
    let p: [f32; 4] = arg
        .split(',')
        .map(str::parse::<f32>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid mirror parameter")?
        .try_into()
        .map_err(|_| "expected z_min,z_max,min_normal_z,weight")?;
    if !p.iter().all(|v| v.is_finite()) || p[0] > p[1] || !(0.0..=1.).contains(&p[2]) || !(0.0..=1.).contains(&p[3]) {
        return Err("invalid mirror bounds".into());
    }
    Ok(p)
}

fn require_static(frames: &[EvaluatedFrame]) -> Result<(), String> {
    let first = frames.first().ok_or("no shot frames")?;
    for f in frames {
        if first.object_world != f.object_world
            || first.bone_world != f.bone_world
            || first.object_aabb != f.object_aabb
            || first.scene_aabb != f.scene_aabb
        {
            return Err("shot cache requires a static set".into());
        }
    }
    Ok(())
}

fn track(scene: &Scene, frames: &[EvaluatedFrame], aspect: f64) -> Result<Vec<CameraFrame>, String> {
    let mut cameras = Vec::with_capacity(frames.len());
    for f in frames {
        let (c, aperture, _) = resolve_gpu_camera(scene, f, aspect);
        if aperture != 0.0 {
            return Err("shot cache requires a pinhole camera".into());
        }
        cameras.push(c);
    }
    Ok(cameras)
}

impl Plan {
    fn layout(frames: Vec<CameraFrame>, k: usize, [w, h]: [u32; 2], scale: f32) -> Result<Self, String> {
        if frames.iter().any(|c| {
            c.eye
                .iter()
                .chain(&c.fwd)
                .chain(&c.right)
                .chain(&c.up)
                .any(|v| !v.is_finite())
                || !c.half_w.is_finite()
                || !c.half_h.is_finite()
                || c.half_h <= 0.
                || c.half_w <= 0.
        }) {
            return Err("invalid shot camera".into());
        }
        let mid = frames[frames.len() / 2];
        let mut views = Vec::with_capacity(k);
        let (mut sx, mut sy) = (1.04_f32, 1.04_f32);
        if k == 1 {
            // For positive z a homography's extrema on a rectangle occur at
            // corners. Use the entire shot, including non-monotone pans.
            for c in &frames {
                if c.eye != mid.eye {
                    return Err("a moving eye needs at least two shot views".into());
                }
                for (x, y) in [(0., 0.), (1., 0.), (0., 1.), (1., 1.)] {
                    let (u, v) = mid
                        .project_dir(c.ray_dir(x, y, 1., 1.), 2., 2.)
                        .ok_or("shot crosses projection horizon")?;
                    sx = sx.max((u - 1.).abs() + 4. / w as f32);
                    sy = sy.max((v - 1.).abs() + 4. / h as f32);
                }
            }
            views.push(mid);
        } else {
            for i in 0..k {
                views.push(frames[(i * (frames.len() - 1) + (k - 1) / 2) / (k - 1)]);
            }
        }
        let aw = ((w as f32 * scale * sx).ceil() as u32).saturating_add(7) & !7;
        let ah = ((h as f32 * scale * sy).ceil() as u32).saturating_add(7) & !7;
        if sx > 3. || sy > 3. || u64::from(aw) * u64::from(ah) > 4_194_304 {
            return Err("shot atlas too large; split the camera track".into());
        }
        for c in &mut views {
            c.half_w *= aw as f32 / (scale * w as f32);
            c.half_h *= ah as f32 / (scale * h as f32);
        }
        Ok(Self {
            film: [w, h],
            atlas: [aw, ah],
            frames,
            views,
            repairs: Repairs::default(),
            automatic: false,
        })
    }

    fn trace(
        gpu: &mut GpuAnimSession,
        c: &CameraFrame,
        win: Window,
        samples: u32,
        seed: u32,
    ) -> Result<Vec<[f32; 3]>, String> {
        let (w, h) = (win.w, win.h);
        let cam = metal_pt::Camera {
            eye: c.eye,
            fwd: c.fwd,
            up: c.up,
            right: c.right,
            half_w: c.half_w,
            half_h: c.half_h,
            aperture: 0.,
            focus: 1.,
        };
        // Split long megakernel dispatches without changing Sobol indices.
        // Only finalize/denoise once. No temporal history between views.
        let limit = neoblender_ir::envvar::var("ANIM_SHOT_BATCH_PATHS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(4_000_000)
            .min(4_000_000);
        let batch = (limit / (w * h)).max(1);
        let mut offset = 0;
        while offset < samples {
            let n = batch.min(samples - offset);
            let last = offset + n == samples;
            let result = gpu
                .trace_substep(
                    &cam, None, win, offset, n, samples, 0., seed, true, false, None, last, false, false, false, None,
                )
                .map_err(|error| {
                    format!(
                        "{error} at crop ({},{},{w},{h}) samples {offset}+{n}/{samples}",
                        win.x, win.y
                    )
                })?;
            if last {
                let frame = result.ok_or("missing shot radiance")?.finish()?;
                if frame.hdr_color.len() != (w * h) as usize {
                    return Err("invalid shot radiance length".into());
                }
                return Ok(frame.hdr_color);
            }
            offset += n;
        }
        Err("no samples".into())
    }

    pub(crate) fn render(
        &self,
        scene: &Scene,
        frames: &[EvaluatedFrame],
        samples: u32,
        display: [f32; 4],
        writer: &mut impl Write,
        stats: &mut AnimRenderStats,
    ) -> Result<(), String> {
        let [w, h] = self.film;
        let [aw, ah] = self.atlas;
        let k = self.views.len();
        let span = checkpoint::span(
            frames.len(),
            neoblender_ir::envvar::var("ANIM_SHOT_SPAN").ok().as_deref(),
        )?;
        let budget = auto::Budget::from_probe(
            neoblender_ir::envvar::var("ANIM_SHOT_PROBE").ok().as_deref(),
            span.len() == 1 && self.automatic,
        )?;
        let first = &frames[span.start];
        let repairs = &self.repairs;
        let auto = self.automatic;
        let dynamic = !repairs.movers.is_empty();
        let samples = if auto {
            if dynamic {
                12
            } else {
                56
            }
        } else {
            samples
        };
        let store = checkpoint::Store::for_job(self, samples)?;
        // A separate background AS excludes the actor entirely. Never refit it
        // while replay commands are reading it. The second AS includes *all*
        // geometry so paths in the patch can hit the actor and the set.
        let plate = (!repairs.movers.is_empty()).then(|| {
            let mut bg = scene.clone();
            for id in &repairs.movers {
                bg.objects.get_mut(id).unwrap().visible = false;
            }
            bg
        });
        let mut moving = plate.as_ref().map(|_| {
            AnimSequenceRenderer::new_for_video(
                scene,
                first,
                w,
                h,
                samples,
                true,
                false,
                false,
                false,
                RenderDevice::Gpu,
            )
        });
        let mut renderer = AnimSequenceRenderer::new_for_video(
            plate.as_ref().unwrap_or(scene),
            first,
            aw,
            ah,
            samples,
            true,
            false,
            false,
            false,
            RenderDevice::Gpu,
        );
        let gpu = renderer
            .gpu
            .as_mut()
            .ok_or("shot cache needs a supported Metal scene")?;
        let (dev, queue) = metal_pt::device_queue()?;
        let (size, data, gamut, logs) = crate::tonemap::agx_gpu_lut().ok_or("exact AgX LUT unavailable")?;
        let make = |len| {
            dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .ok_or("shot cache allocation failed")
        };
        let lut = make(std::mem::size_of_val(data))?;
        copy(&lut, data);
        // Compile only on explicit opt-in. Reuse the existing camera math, AgX
        // and clamped cubic sampler without changing the stock shader library.
        let src = concat!(
            include_str!("../metal_post.metal"),
            "\n",
            include_str!("shot.metal"),
            "\n",
            include_str!("shot/auto.metal")
        );
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let kernel = |name| {
            let f = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or("missing shot kernel")?;
            dev.newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| e.localizedDescription().to_string())
        };
        let replay = kernel(if k == 1 { "angular_replay" } else { "surface_replay" })?;
        let depth = make(if k == 1 { 4 } else { (aw * ah) as usize * k * 4 })?;
        let mut cameras = [Camera::from(self.views[0]); MAX_VIEWS];
        for (dst, src) in cameras.iter_mut().zip(&self.views) {
            *dst = (*src).into();
        }
        let env = &scene.environment;
        let sky = env.camera_background.or_else(|| {
            (env.preset == neoblender_ir::EnvPreset::Solid && env.hdri_path.is_none())
                .then(|| env.bg_color.map(|x| x * env.strength.max(0.)))
        });
        let [r, g, b] = sky.unwrap_or_default();
        let pool = neoblender_ir::envvar::var("ANIM_SHOT_POOL").is_ok_and(|v| v == "1");
        let mut mirror = [0.; 4];
        if let Ok(arg) = neoblender_ir::envvar::var("ANIM_SHOT_MIRROR") {
            mirror = mirror_params(&arg)?;
        }
        let clean = neoblender_ir::envvar::var("ANIM_SHOT_EDGE").is_ok_and(|v| v == "1");
        let filter = neoblender_ir::envvar::var("ANIM_SHOT_FILTER").is_ok_and(|v| v == "1");
        let root = neoblender_ir::envvar::var("ANIM_SHOT_SQRT").is_ok_and(|v| v == "1");
        let (pool, clean, filter, root, mirror) = if auto {
            (!dynamic, !dynamic, !dynamic, dynamic, [0.; 4])
        } else {
            (pool, clean, filter, root, mirror)
        };
        // Use a full view interval around the current frame. Use the
        // original timeline across output spans to avoid seams at joins.
        let sweep_radius = (frames.len() - 1).div_ceil(2 * (k - 1).max(1));
        let mut params = ShotParams {
            survey: [0, dynamic as u32, auto::STRIDE, 0],
            swept_lo: [0.; 4],
            swept_hi: [0.; 4],
            mirror,
            tune: [0, clean as u32, filter as u32, root as u32],
            post: Params {
                display,
                current: cameras[0],
                previous: cameras[0],
                size: [w, h, size, 0],
                flags: [aw, ah, k as u32, sky.is_some() as u32],
                gamut,
                logs,
            },
            cameras,
            time: [0., r, g, b],
            regions: [[0; 4]; repair::LIMIT],
            options: [0, repairs.aa as u32 | ((pool as u32) << 1), 0, repairs.guide as u32],
        };
        let colors = make((aw * ah) as usize * k * 12)?;
        let mut anchor_ms = 0.;
        let mut reused = 0usize;
        let verify = neoblender_ir::envvar::var("ANIM_SHOT_VERIFY").is_ok_and(|v| v == "1");
        let mut levels = Vec::new();
        let mut retraced = 0;
        let mut replaced = Vec::new();
        for (i, c) in self.views.iter().enumerate() {
            let t = Instant::now();
            let buf = if let Some(data) = store.as_ref().and_then(|s| s.read(i)) {
                reused += 1;
                data
            } else {
                let data = Self::trace(gpu, c, Window::full(aw, ah), samples, 71 + 7919 * i as u32)?;
                if let Some(s) = store.as_ref() {
                    s.write(i, &data)?;
                }
                data
            };
            if verify {
                let mean = buf
                    .iter()
                    .step_by(8)
                    .map(|x| f64::from(x[0] + x[1] + x[2]))
                    .sum::<f64>()
                    / ((buf.len().div_ceil(8) * 3) as f64);
                levels.push(mean);
            }
            put(&colors, i * (aw * ah) as usize, &buf);
            anchor_ms += t.elapsed().as_secs_f64() * 1e3;
            eprintln!("anchor {}/{} at {:.2}s", i + 1, k, anchor_ms / 1e3);
        }
        for i in 0..levels.len() {
            if !checkpoint::suspect(&levels, i) {
                continue;
            }
            let t = Instant::now();
            let pixels = (aw * ah) as usize;
            // SAFETY: the atlas has k initialized views of this exact size.
            // No encoder can read it until after verification has finished.
            let first = unsafe {
                std::slice::from_raw_parts(colors.contents().as_ptr().cast::<[f32; 3]>().add(i * pixels), pixels)
            };
            let (replacement, extra) = checkpoint::confirm(first, || {
                Self::trace(gpu, &self.views[i], Window::full(aw, ah), samples, 71 + 7919 * i as u32)
            })?;
            retraced += extra;
            if let Some(buf) = replacement {
                if let Some(s) = store.as_ref() {
                    s.write(i, &buf)?;
                }
                put(&colors, i * pixels, &buf);
                replaced.push(i);
            }
            anchor_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let missed = make(4)?;
        copy(&missed, &[0u32]);
        let mut replay_ms = 0.;
        if k > 1 {
            let depth_pso = kernel("shot_depth")?;
            let cb = queue.commandBuffer().ok_or("depth command")?;
            let enc = cb.computeCommandEncoder().ok_or("depth encoder")?;
            enc.setComputePipelineState(&depth_pso);
            params.options[0] = gpu.bind_shot_geometry(&enc, 1, repairs.layers)? as u32;
            bind(&enc, &params, &[(&depth, 2)]);
            dispatch(&enc, aw, ah, k);
            cb.commit();
            replay_ms += finish(&cb)?;
        }
        let colors = if k > 1 && clean {
            let filtered = make(colors.length())?;
            let pso = kernel("unmix_edges")?;
            let cb = queue.commandBuffer().ok_or("edge command")?;
            let enc = cb.computeCommandEncoder().ok_or("edge encoder")?;
            enc.setComputePipelineState(&pso);
            bind(&enc, &params, &[(&colors, 1), (&depth, 2), (&filtered, 3)]);
            dispatch(&enc, aw, ah, k);
            cb.commit();
            replay_ms += finish(&cb)?;
            filtered
        } else {
            colors
        };
        let layers = if auto && !dynamic {
            let plane = make((aw * ah) as usize * k * 16)?;
            let cb = queue.commandBuffer().ok_or("coverage command")?;
            let enc = cb.computeCommandEncoder().ok_or("coverage encoder")?;
            let layers_pso = kernel("anchor_layers")?;
            enc.setComputePipelineState(&layers_pso);
            gpu.bind_shot_geometry(&enc, 1, true)?;
            bind(&enc, &params, &[(&depth, 2), (&plane, 3)]);
            dispatch(&enc, aw, ah, k);
            cb.commit();
            replay_ms += finish(&cb)?;
            Some(plane)
        } else {
            None
        };
        // Bounded ring. The encoder reads only after completion, then that
        // slot may be reused. No previous output is fed back into the kernel.
        let bytes = (w * h) as usize * 4;
        let slots = [make(bytes)?, make(bytes)?, make(bytes)?];
        // Common random numbers reduce sampling flicker on fixed film
        // regions. The paths still start at the current camera each frame.
        let locked = neoblender_ir::envvar::var("ANIM_SHOT_LOCK").is_ok_and(|v| v == "1");
        let mut patch_ms = 0.;
        let mut patch_pixels = 0u64;
        let max_px = repairs
            .windows
            .iter()
            .map(|row| row.iter().map(|p| (p.win.w * p.win.h) as usize).sum::<usize>())
            .max()
            .unwrap_or(0);
        let pixels = (w * h) as usize;
        let max_px = if auto { pixels * 2 } else { max_px };
        let mut survey_ms = 0.;
        let mut retries = Vec::new();
        let rejection = neoblender_ir::envvar::var("ANIM_SHOT_TEST_REJECT").unwrap_or_default();
        let scan = if auto {
            Some((
                kernel("shot_survey")?,
                kernel("checked_replay")?,
                make(auto::len(w, h) * 16)?,
            ))
        } else {
            None
        };
        let alloc = || make(max_px.max(1) * 12);
        let regions = [alloc()?, alloc()?, alloc()?];
        let mut pending: [Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>; 3] = Default::default();
        let frames_start = Instant::now();
        // A final empty submission for each slot drains the ring in order.
        for (index, frame) in frames[span.clone()]
            .iter()
            .map(Some)
            .chain(std::iter::repeat_n(None, slots.len()))
            .enumerate()
        {
            let i = span.start + index;
            let s = index % slots.len();
            if let Some(cb) = pending[s].take() {
                replay_ms += finish(&cb)?;
                let start = Instant::now();
                // SAFETY: the completed command was the only writer of this
                // shared buffer, and it is not resubmitted until write_all returns.
                let rgba = unsafe { std::slice::from_raw_parts(slots[s].contents().as_ptr().cast::<u8>(), bytes) };
                writer.write_all(rgba).map_err(|e| format!("write shot frame: {e}"))?;
                renderer.stats.write_ms += start.elapsed().as_secs_f64() * 1e3;
                renderer.stats.frames_rendered += 1;
            }
            let Some(frame) = frame else { continue };
            params.post.current = self.frames[i].into();
            params.time[0] = (i * (k - 1)) as f32 / (self.frames.len() - 1).max(1) as f32;
            params.options[2] = 0;
            let mut windows = repairs.windows[i].clone();
            if let Some((pso, _, map)) = &scan {
                let start = Instant::now();
                if dynamic {
                    let from = i.saturating_sub(sweep_radius);
                    let through = (i + sweep_radius).min(frames.len() - 1);
                    (params.swept_lo, params.swept_hi) = auto::bounds(&frames[from..=through], &repairs.movers);
                }
                let cb = queue.commandBuffer().ok_or("survey command")?;
                let enc = cb.computeCommandEncoder().ok_or("survey encoder")?;
                enc.setComputePipelineState(pso);
                gpu.bind_shot_geometry(&enc, 4, true)?;
                params.tune[0] = gpu.bind_shot_normals(&enc);
                params.survey[0] = gpu.bind_shot_materials(&enc) as u32;
                bind(&enc, &params, &[(&colors, 1), (&depth, 5), (map, 3)]);
                dispatch(&enc, w.div_ceil(auto::STRIDE), h.div_ceil(auto::STRIDE), 1);
                cb.commit();
                finish(&cb)?;
                // SAFETY: one float4 per dispatched lattice site. Reuse only
                // after the synchronously completed survey, on the same queue.
                let samples =
                    unsafe { std::slice::from_raw_parts(map.contents().as_ptr().cast::<[f32; 4]>(), auto::len(w, h)) };
                let decision = auto::choose(samples, [w, h], &mut windows, dynamic, budget)?;
                params.survey[3] = decision.checked as u32;
                let regions: Vec<_> = windows
                    .iter()
                    .map(|p| [p.win.x, p.win.y, p.win.w, p.win.h, p.spp])
                    .collect();
                eprintln!(
                    "survey {}",
                    serde_json::json!({"frame":i,"risk":decision.risk,"gloss":decision.gloss,"coverage":decision.coverage,"checked":decision.checked,"regions":regions})
                );
                survey_ms += start.elapsed().as_secs_f64() * 1e3;
            }
            if !windows.is_empty() {
                let start = Instant::now();
                let tracer = if let Some(actor) = moving.as_mut() {
                    let inc = &mut actor.inc;
                    let upd = inc.update_for_refit(scene, frame)?;
                    let g = actor.gpu.as_mut().ok_or("shot actor needs a Metal scene")?;
                    g.update_dirty(scene, &inc.tris, &inc.obj_inv, &upd.dirty_ranges)?;
                    actor.stats.total_moved_tris += upd.moved_tris;
                    g
                } else {
                    &mut *gpu
                };
                let mut offset = 0;
                for (j, p) in windows.iter().enumerate() {
                    let win = p.win;
                    let seed = if locked { 50177 } else { 50177 + i as u32 };
                    let mut trace = || Self::trace(tracer, &self.frames[i], win, p.spp, seed);
                    let t = Instant::now();
                    let injected = auto && j == 0 && rejection.split(',').any(|v| v.parse::<usize>() == Ok(i));
                    let first = trace();
                    let hdr = if auto && (first.is_err() || injected) {
                        let reason = first.err().unwrap_or_else(|| "test rejection".to_string());
                        if !auto::recoverable(&reason) {
                            return Err(format!("frame {i}, region {j}: {reason}"));
                        }
                        let lost = t.elapsed().as_secs_f64();
                        let retry = Instant::now();
                        // A substep may have partially written the accumulation.
                        // Restart the entire window with sample_start=0.
                        let data =
                            trace().map_err(|other| format!("frame {i}, region {j}: {reason}, retry: {other}"))?;
                        let record = serde_json::json!({"frame":i,"region":j,"reason":reason,"lost":lost,"retry":retry.elapsed().as_secs_f64()});
                        eprintln!("recovered {record}");
                        retries.push(record);
                        data
                    } else {
                        first.map_err(|e| format!("frame {i}, region {j}: {e}"))?
                    };
                    params.regions[j] = [win.x, win.y, win.w, win.h];
                    put(&regions[s], offset, &hdr);
                    offset += hdr.len();
                }
                patch_pixels += offset as u64;
                patch_ms += start.elapsed().as_secs_f64() * 1e3;
                params.options[2] = windows.len() as u32;
            }
            let cb = queue.commandBuffer().ok_or("shot command")?;
            let enc = cb.computeCommandEncoder().ok_or("shot encoder")?;
            if let Some((_, checked, _)) = scan.as_ref().filter(|_| params.survey[3] != 0) {
                enc.setComputePipelineState(checked);
                let plane = layers.as_ref().ok_or("missing anchor layers")?;
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(plane), 0, 16);
                }
                gpu.bind_shot_materials(&enc);
            } else {
                enc.setComputePipelineState(&replay);
            }
            if k > 1 {
                params.tune[0] = gpu.bind_shot_normals(&enc);
            }
            bind(
                &enc,
                &params,
                &[(&colors, 1), (&lut, 2), (&slots[s], 3), (&regions[s], 8)],
            );
            if k > 1 {
                gpu.bind_shot_geometry(&enc, 4, repairs.layers)?;
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&depth), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(&missed), 0, 6);
                }
            }
            dispatch(&enc, w, h, 1);
            cb.commit();
            pending[s] = Some(cb);
        }
        let frame_work = frames_start.elapsed().as_secs_f64();
        // All writes to this shared counter have retired.
        let holes = unsafe { *missed.contents().as_ptr().cast::<u32>() };
        renderer.sync_gpu_stats();
        if let Some(actor) = moving.as_mut() {
            actor.sync_gpu_stats();
            let b = &mut renderer.stats;
            let m = &actor.stats;
            b.total_moved_tris = m.total_moved_tris;
            b.total_tris = m.total_tris;
            b.trace_gpu_ms += m.trace_gpu_ms;
            b.denoise_gpu_ms += m.denoise_gpu_ms;
            b.refit_gpu_ms += m.refit_gpu_ms;
            b.build_gpu_ms += m.build_gpu_ms;
            b.refits += m.refits;
            b.builds += m.builds;
        }
        eprintln!(
            "shot {}",
            serde_json::json!({"frame_work":frame_work,"spp_view":samples,"survey_ms":survey_ms,"recovered":retries,"anchors":k,"reused":reused,"retraced":retraced,"replaced":replaced,"atlas":[aw,ah],"replay_gpu_ms":replay_ms,"misses":holes,"anchor_ms":anchor_ms,"patch_ms":patch_ms,"patch_pixels":patch_pixels,"moved_tris":renderer.stats.total_moved_tris})
        );
        *stats = renderer.stats;
        Ok(())
    }
}

#[repr(C, align(16))]
struct ShotParams {
    post: Params,
    cameras: [Camera; MAX_VIEWS],
    time: [f32; 4],
    regions: [[u32; 4]; repair::LIMIT],
    options: [u32; 4],
    survey: [u32; 4],
    swept_lo: [f32; 4],
    swept_hi: [f32; 4],
    mirror: [f32; 4],
    tune: [u32; 4],
}

fn put(buffer: &Buffer, offset: usize, hdr: &[[f32; 3]]) {
    assert!(offset + hdr.len() <= buffer.length() / 12);
    // SAFETY: anchors are written before any submissions using them.
    // Region slots are reused only after their replay fence (see render).
    unsafe {
        std::ptr::copy_nonoverlapping(
            hdr.as_ptr(),
            buffer.contents().as_ptr().cast::<[f32; 3]>().add(offset),
            hdr.len(),
        );
    }
}

fn bind(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, p: &ShotParams, buffers: &[(&Buffer, usize)]) {
    // Metal copies the constant block; buffer storage outlives all submissions.
    unsafe {
        enc.setBytes_length_atIndex(NonNull::from(p).cast::<c_void>(), std::mem::size_of::<ShotParams>(), 0);
        for &(b, i) in buffers {
            enc.setBuffer_offset_atIndex(Some(b), 0, i);
        }
    }
}

fn dispatch(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, w: u32, h: u32, d: usize) {
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: w as usize,
            height: h as usize,
            depth: d,
        },
        MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        },
    );
    enc.endEncoding();
}

fn finish(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<f64, String> {
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        let reason = cb
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| "incomplete command buffer".into());
        return Err(format!("shot GPU submission failed: {reason}"));
    }
    Ok(1000. * (cb.GPUEndTime() - cb.GPUStartTime()).max(0.))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_reflections() {
        assert!(mirror_params("0.7,0.9,0.99,1").is_ok());
        for bad in ["0,1,1", "1,0,1,1", "0,NaN,0,1", "0,1,2,1", "0,1,1,-1"] {
            assert!(mirror_params(bad).is_err());
        }
    }
    pub(super) fn cam(yaw: f32) -> CameraFrame {
        let (s, c) = yaw.sin_cos();
        CameraFrame {
            eye: [0., 0., 0.],
            fwd: [s, c, 0.],
            right: [c, -s, 0.],
            up: [0., 0., 1.],
            half_w: 0.5,
            half_h: 0.3,
        }
    }

    #[test]
    fn shot_budget_includes_the_scaled_camera_atlas() {
        let layout = |w, h| {
            let mut frame = cam(0.);
            frame.half_h = frame.half_w * h as f32 / w as f32;
            Plan::layout(vec![frame; 3], 1, [w, h], 1.25)
        };
        assert!(layout(96, 64).is_ok());
        assert!(layout(2560, 1440).is_err());
    }

    #[test]
    fn angular_atlas_covers_interior_extrema_with_a_filter_border() {
        let views = vec![cam(0.), cam(-0.24), cam(0.), cam(0.15), cam(0.)];
        let p = Plan::layout(views, 1, [640, 384], 1.25).unwrap();
        let [w, h] = p.atlas.map(|x| x as f32);
        for c in p.frames {
            for (x, y) in [(0., 0.), (1., 0.), (0., 1.), (1., 1.)] {
                let (u, v) = p.views[0].project_dir(c.ray_dir(x, y, 1., 1.), w, h).unwrap();
                assert!(u >= 2. && v >= 2. && u <= w - 2. && v <= h - 2.);
            }
        }
    }

    #[test]
    fn one_view_rejects_translation_and_horizon_crossings() {
        let mut translated = cam(0.);
        translated.eye[0] += 0.01;
        for bad in [translated, cam(2.)] {
            assert!(Plan::layout(vec![cam(0.), bad], 1, [640, 360], 1.).is_err());
        }
    }

    #[test]
    fn views_span_translation_including_both_endpoints() {
        let mut views = vec![cam(0.); 8];
        for (i, c) in views.iter_mut().enumerate() {
            c.eye[1] = i as f32;
        }
        let p = Plan::layout(views, 4, [640, 384], 1.).unwrap();
        assert_eq!(p.views.iter().map(|c| c.eye[1]).collect::<Vec<_>>(), [0., 2., 5., 7.]);
    }

    #[test]
    fn dense_dolly_fits_a_full_hd_atlas() {
        let mut track = vec![cam(0.); 240];
        for (i, c) in track.iter_mut().enumerate() {
            c.eye[0] = i as f32 / 239.;
        }
        let p = Plan::layout(track, 12, [1920, 1080], 1.3).unwrap();
        assert_eq!(p.views.len(), 12);
        assert_eq!(p.views.last().unwrap().eye[0], 1.);
        assert!(p.atlas[0] * p.atlas[1] <= 4_194_304);
    }

    #[test]
    fn rejects_motion_and_depth_of_field() {
        let mut s = Scene::new();
        let first = EvaluatedFrame {
            camera_pos: [0., -1., 0.],
            ..Default::default()
        };
        let mut other = first.clone();
        other.camera_target[0] = 0.5;
        assert!(require_static(&[first.clone(), other.clone()]).is_ok());
        other
            .object_world
            .insert("moving".into(), neoblender_ir::Mat4::IDENTITY);
        assert!(require_static(&[first.clone(), other]).is_err());
        s.cameras = vec![neoblender_ir::Camera {
            dof_fstop: Some(2.8),
            ..Default::default()
        }];
        assert!(track(&s, &[first], 1.).is_err());
    }

    #[test]
    fn shader_parameter_block_matches_metal() {
        assert_eq!(std::mem::size_of::<Params>(), 240);
        assert_eq!(std::mem::offset_of!(ShotParams, cameras), 240);
        assert_eq!(
            std::mem::size_of::<ShotParams>(),
            240 + 16 * 64 + 16 + repair::LIMIT * 16 + 16 + 32 + 48
        );
        assert_eq!(std::mem::align_of::<ShotParams>(), 16);
    }
}
