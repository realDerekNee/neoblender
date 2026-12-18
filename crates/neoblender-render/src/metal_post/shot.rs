//! Opt-in shot-space rendering for static sets. NB_ANIM_SHOT=1 uses
//! one angular atlas; 2..8 use a sampled light field with depth checks.
//! The ordinary renderer and its history are never inputs to reconstruction.

use super::{copy, Buffer, Camera, Params};
use crate::metal_pt::{self, GpuAnimSession};
use crate::pathtracer::{resolve_gpu_camera, AnimRenderStats, AnimSequenceRenderer, RenderDevice};
use crate::temporal::CameraFrame;
use neoblender_ir::{EvaluatedFrame, Scene};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{ffi::c_void, io::Write, ptr::NonNull, time::Instant};

const MAX_VIEWS: usize = 8;

pub(crate) struct Plan {
    film: [u32; 2],
    atlas: [u32; 2],
    frames: Vec<CameraFrame>,
    views: Vec<CameraFrame>,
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
    let k = v.parse::<usize>().map_err(|_| "NB_ANIM_SHOT expects 1..8 views")?;
    let scale = neoblender_ir::envvar::var("ANIM_SHOT_SCALE")
        .unwrap_or_else(|_| "1.25".into())
        .parse::<f32>()
        .map_err(|_| "invalid shot scale")?;
    if !(1..=MAX_VIEWS.min(frames.len())).contains(&k)
        || !(1.0..=2.0).contains(&scale)
        || w < 4
        || h < 4
        || u64::from(w) * u64::from(h) > 4_194_304
    {
        return Err("shot cache expects 1..8 views, 1..2 scale and 4x4 to 4M pixels".into());
    }
    let env = &scene.environment;
    if device.resolve() == RenderDevice::Cpu
        || shutter != 0.0
        || env.look.is_some()
        || env.bloom.is_some()
        || env.fog_density > 0.0
        || env.raster_fog.is_some()
        || env.camera_background_map.is_some()
    {
        return Err("shot cache requires Metal, zero shutter, no volume, screen background or lens effects".into());
    }
    if k > 1 && scene.materials.values().any(|m| m.transmission > 1e-5 || m.alpha < 1.) {
        return Err("multi-view shot cache needs opaque materials".into());
    }
    let cameras = static_track(scene, frames, w as f64 / h as f64)?;
    Plan::layout(cameras, k, [w, h], scale).map(Some)
}

fn static_track(scene: &Scene, frames: &[EvaluatedFrame], aspect: f64) -> Result<Vec<CameraFrame>, String> {
    let first = frames.first().ok_or("no shot frames")?;
    let mut cameras = Vec::with_capacity(frames.len());
    for f in frames {
        if first.object_world != f.object_world
            || first.bone_world != f.bone_world
            || first.object_aabb != f.object_aabb
            || first.scene_aabb != f.scene_aabb
        {
            return Err("shot cache requires a static set".into());
        }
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
        })
    }

    fn trace(&self, gpu: &mut GpuAnimSession, samples: u32) -> Result<Vec<[f32; 3]>, String> {
        let [w, h] = self.atlas;
        let mut colors = Vec::with_capacity(w as usize * h as usize * self.views.len());
        for (i, c) in self.views.iter().enumerate() {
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
            let batch = (8_000_000 / (w * h)).max(1);
            let mut offset = 0;
            while offset < samples {
                let n = batch.min(samples - offset);
                let last = offset + n == samples;
                let result = gpu.trace_substep(
                    &cam,
                    None,
                    w,
                    h,
                    offset,
                    n,
                    samples,
                    71 + 7919 * i as u32,
                    true,
                    last,
                    false,
                    false,
                    None,
                )?;
                if last {
                    let frame = result.ok_or("missing shot radiance")?.finish()?;
                    if frame.hdr_color.len() != (w * h) as usize {
                        return Err("invalid shot radiance length".into());
                    }
                    colors.extend_from_slice(&frame.hdr_color);
                }
                offset += n;
            }
        }
        Ok(colors)
    }

    pub(crate) fn render(
        &self,
        scene: &Scene,
        first: &EvaluatedFrame,
        samples: u32,
        writer: &mut impl Write,
        stats: &mut AnimRenderStats,
    ) -> Result<(), String> {
        let [w, h] = self.film;
        let [aw, ah] = self.atlas;
        let k = self.views.len();
        let mut renderer = AnimSequenceRenderer::new_for_video(
            scene,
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
        let src = concat!(include_str!("../metal_post.metal"), "\n", include_str!("shot.metal"));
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
        let mut params = ShotParams {
            post: Params {
                current: cameras[0],
                previous: cameras[0],
                size: [w, h, size, 0],
                flags: [aw, ah, k as u32, sky.is_some() as u32],
                gamut,
                logs,
            },
            cameras,
            time: [0., r, g, b],
        };
        let colors = make((aw * ah) as usize * k * 12)?;
        let buf = self.trace(gpu, samples)?;
        copy(&colors, &buf);
        drop(buf);
        let missed = make(4)?;
        copy(&missed, &[0u32]);
        let mut replay_ms = 0.;
        if k > 1 {
            let depth_pso = kernel("shot_depth")?;
            let cb = queue.commandBuffer().ok_or("depth command")?;
            let enc = cb.computeCommandEncoder().ok_or("depth encoder")?;
            enc.setComputePipelineState(&depth_pso);
            gpu.bind_shot_geometry(&enc, 1)?;
            bind(&enc, &params, &[(&depth, 2)]);
            dispatch(&enc, aw, ah, k);
            cb.commit();
            replay_ms += finish(&cb)?;
        }
        // Bounded ring. The encoder reads only after completion, then that
        // slot may be reused. No previous output is fed back into the kernel.
        let bytes = (w * h) as usize * 4;
        let slots = [make(bytes)?, make(bytes)?, make(bytes)?];
        let mut pending: [Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>; 3] = Default::default();
        for i in 0..self.frames.len() + slots.len() {
            let s = i % slots.len();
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
            if i >= self.frames.len() {
                continue;
            }
            params.post.current = self.frames[i].into();
            params.time[0] = (i * (k - 1)) as f32 / (self.frames.len() - 1).max(1) as f32;
            let cb = queue.commandBuffer().ok_or("shot command")?;
            let enc = cb.computeCommandEncoder().ok_or("shot encoder")?;
            enc.setComputePipelineState(&replay);
            bind(&enc, &params, &[(&colors, 1), (&lut, 2), (&slots[s], 3)]);
            if k > 1 {
                gpu.bind_shot_geometry(&enc, 4)?;
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&depth), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(&missed), 0, 6);
                }
            }
            dispatch(&enc, w, h, 1);
            cb.commit();
            pending[s] = Some(cb);
        }
        // All writes to this shared counter have retired.
        let holes = unsafe { *missed.contents().as_ptr().cast::<u32>() };
        eprintln!(
            "shot {}",
            serde_json::json!({"anchors":k,"atlas":[aw,ah],"replay_gpu_ms":replay_ms,"misses":holes})
        );
        renderer.sync_gpu_stats();
        *stats = renderer.stats;
        Ok(())
    }
}

#[repr(C, align(16))]
struct ShotParams {
    post: Params,
    cameras: [Camera; MAX_VIEWS],
    time: [f32; 4],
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

    fn cam(yaw: f32) -> CameraFrame {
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
    fn rejects_motion_and_depth_of_field() {
        let mut s = Scene::new();
        let first = EvaluatedFrame {
            camera_pos: [0., -1., 0.],
            ..Default::default()
        };
        let mut other = first.clone();
        other.camera_target[0] = 0.5;
        assert!(static_track(&s, &[first.clone(), other.clone()], 1.).is_ok());
        other
            .object_world
            .insert("moving".into(), neoblender_ir::Mat4::IDENTITY);
        assert!(static_track(&s, &[first.clone(), other], 1.).is_err());
        s.cameras = vec![neoblender_ir::Camera {
            dof_fstop: Some(2.8),
            ..Default::default()
        }];
        assert!(static_track(&s, &[first], 1.).is_err());
    }

    #[test]
    fn shader_parameter_block_matches_metal() {
        assert_eq!(std::mem::size_of::<ShotParams>(), 224 + 8 * 64 + 16);
        assert_eq!(std::mem::align_of::<ShotParams>(), 16);
    }
}
