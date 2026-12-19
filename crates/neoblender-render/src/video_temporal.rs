//! Offline bidirectional denoising for rigid sets. Reproject two independent
//! observations directly into each output frame and resample disocclusions.
//! History never contains an interpolated image.
use super::*;
use crate::metal_pt::temporal::{Key, Neighbors, Resolve};
use crate::temporal::CameraFrame;
use std::io::Write;

type Pose = (CameraFrame, f32, f32);

fn compatible(scene: &Scene, frames: &[EvaluatedFrame], cameras: &[Pose]) -> bool {
    if scene
        .materials
        .values()
        .any(|m| m.alpha < 0.99999 || m.maps.is_some() || m.thickness.is_some())
        || scene.environment.fog_density > 0.
        || scene.environment.bloom.is_some()
        || scene.environment.camera_background_map.is_some()
        || scene.environment.raster_fog.is_some()
        || frames.iter().any(|f| !f.bone_world.is_empty())
    {
        return false;
    }
    for (name, obj) in &scene.objects {
        if !obj.visible
            || frames
                .iter()
                .all(|f| f.object_world.get(name) == frames[0].object_world.get(name))
        {
            continue;
        }
        for (f, (view, _, _)) in frames.iter().zip(cameras) {
            // A light card behind the eye may animate. It affects illumination
            // but cannot displace a visible surface in the motion field.
            let Some(mat) = scene.materials.get(&obj.material_id) else {
                return false;
            };
            if mat.emission_strength <= 0. {
                return false;
            }
            let Some(a) = f.object_aabb.get(name) else {
                return false;
            };
            let lo = a.min.to_f32_array();
            let hi = a.max.to_f32_array();
            let p = std::array::from_fn(|k| if view.fwd[k] > 0. { hi[k] } else { lo[k] });
            if dot(sub(p, view.eye), view.fwd) >= 0. {
                return false;
            }
        }
    }
    true
}

// Bound the distance between path-traced observations in screen space.
// Forward camera travel changes magnification. Rotation and lateral travel
// also move specular reflections independently of the primary surface.
// For a fast pan/orbit, cuts or a rapidly changing lens, use full frames.
fn observations(frames: &[EvaluatedFrame], poses: &[Pose], width: u32, height: u32, span: usize) -> Option<Vec<usize>> {
    if frames.len() != poses.len() || frames.len() < 2 || span == 0 {
        return None;
    }
    let mut keys = vec![0];
    let mut travel = 0.;
    let radius = (width as f32).hypot(height as f32) * 0.5;
    for (i, pair) in poses.windows(2).enumerate() {
        let (a, ap, _) = pair[0];
        let (b, bp, _) = pair[1];
        let target = frames[i].camera_target.map(|x| x as f32);
        let z = dot(sub(target, a.eye), a.fwd);
        let f = width as f32 * 0.5 / a.half_w;
        let v = sub(b.eye, a.eye);
        let axial = dot(v, a.fwd);
        let pan = (len(sub(v, scale(a.fwd, axial))) / z + len(sub(a.fwd, b.fwd))) * f;
        let zoom = radius * axial.abs() / z;
        if z <= 0.
            || !z.is_finite()
            || !pan.is_finite()
            || !zoom.is_finite()
            || pan > 0.5
            || zoom > 2.
            || ap != bp
            || a.half_w != b.half_w
            || a.half_h != b.half_h
            || dot(a.up, b.up) < 0.99999
        {
            return None;
        }
        let step = zoom + pan;
        if i > *keys.last()? && (travel + step > 20. || i - keys.last()? >= span) {
            keys.push(i);
            travel = 0.;
        }
        travel += step;
    }
    keys.push(poses.len() - 1);
    Some(keys)
}

fn update(renderer: &mut AnimSequenceRenderer, scene: &Scene, frame: &EvaluatedFrame) -> Result<(), String> {
    let gpu = renderer.gpu.as_mut().ok_or("temporal requires Metal")?;
    let t = Instant::now();
    let inc = &mut renderer.inc;
    let upd = inc.update_frame(scene, frame);
    gpu.update_dirty(&inc.tris, &inc.obj_inv, &upd.dirty_ranges)?;
    renderer.stats.update_ms += t.elapsed().as_secs_f64() * 1000.;
    renderer.stats.total_moved_tris += upd.moved_tris;
    Ok(())
}

fn key(
    renderer: &mut AnimSequenceRenderer,
    scene: &Scene,
    frame: &EvaluatedFrame,
    pose: Pose,
    opt: &PathTraceOptions,
    resolve: &Resolve,
) -> Result<(Key, Vec<[f32; 3]>), String> {
    update(renderer, scene, frame)?;
    let gpu = renderer.gpu.as_mut().ok_or("temporal requires Metal")?;
    let (cf, aperture, focus) = pose;
    let cam = crate::metal_pt::Camera {
        eye: cf.eye,
        fwd: cf.fwd,
        right: cf.right,
        up: cf.up,
        half_w: cf.half_w,
        half_h: cf.half_h,
        aperture,
        focus,
    };
    let t = Instant::now();
    let f = gpu
        .trace_substep(
            &cam,
            None,
            renderer.width,
            renderer.height,
            0,
            opt.samples,
            opt.samples,
            opt.seed as u32,
            true,
            true,
            None,
            true,
            true,
            false,
            None,
        )?
        .ok_or("no video frame")?
        .finish()?;
    renderer.stats.trace_ms += t.elapsed().as_secs_f64() * 1000.;
    let (hdr, st) = finish_hdr(
        Output::Still,
        opt,
        Window::new(opt.width, opt.height, None),
        opt.samples,
        f.hdr_color.into(),
        f.albedo.into(),
        f.normal.into(),
        None,
        0.,
        "metal",
        scene.materials.values().any(|m| m.transmission > 1e-4),
    );
    renderer.stats.denoiser = st.denoiser;
    renderer.stats.filter_host_ms += st.denoise_ms;
    Ok((resolve.key(renderer.gpu.as_mut().unwrap(), pose.0, &hdr)?, hdr))
}

pub(crate) fn render(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    opt: &PathTraceOptions,
    writer: &mut dyn Write,
    stats: &mut AnimRenderStats,
) -> Result<(), String> {
    let (w, h) = (opt.width, opt.height);
    let poses: Vec<_> = frames
        .iter()
        .map(|f| resolve_gpu_camera(scene, f, w as f64 / h as f64))
        .collect();
    if w < 4
        || h < 4
        || u64::from(w) * u64::from(h) > u32::MAX as u64
        || frames.len() < 3
        || poses.iter().any(|p| p.1 > 0.)
        || !compatible(scene, frames, &poses)
    {
        return crate::video::render_stills(scene, frames, opt, writer, stats);
    }
    let span = neoblender_ir::envvar::var("VIDEO_SPAN")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(32)
        .clamp(1, 32);
    let Some(keys) = observations(frames, &poses, w, h, span) else {
        return crate::video::render_stills(scene, frames, opt, writer, stats);
    };
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!("nb: temporal observations {keys:?}");
    }
    let mut renderer = AnimSequenceRenderer::new_for_video(
        scene,
        &frames[0],
        w,
        h,
        opt.samples,
        true,
        false,
        false,
        false,
        opt.device,
    );
    let Some(gpu) = renderer.gpu.as_ref() else {
        return crate::video::render_stills(scene, frames, opt, writer, stats);
    };
    let mut resolve = Resolve::new(gpu, w, h)?;
    let lens = scene.environment.look;
    let simple = lens.is_none_or(|l| l.halation == 0. && l.chromatic == 0. && l.grain == 0.);
    let mut post = crate::metal_post::MetalPost::new(w, h)
        .ok()
        .and_then(|mut p| p.set_display(opt.view, opt.exposure).then_some(p));
    let mut emit = |index: usize, hdr: &[[f32; 3]]| -> Result<(), String> {
        let t = Instant::now();
        let mut image = if let Some(p) = &mut post {
            p.display_only(
                hdr,
                poses[index].0,
                if simple { lens.map_or(0., |l| l.vignette) } else { 0. },
            )?
        } else {
            let mut image = ImageBuffer::new(w, h, [0, 0, 0, 255]);
            image
                .rgba
                .par_chunks_exact_mut(4)
                .zip(hdr.par_iter())
                .for_each(|(p, c)| {
                    p.copy_from_slice(&display_rgba8(*c, opt.view, opt.exposure));
                });
            image
        };
        if !simple || post.is_none() {
            if let Some(look) = &scene.environment.look {
                crate::look::apply_look(&mut image, look, opt.seed);
            }
        }
        stats.tone_ms += t.elapsed().as_secs_f64() * 1000.;
        let t = Instant::now();
        writer.write_all(&image.rgba).map_err(|e| e.to_string())?;
        stats.write_ms += t.elapsed().as_secs_f64() * 1000.;
        stats.frames_rendered += 1;
        Ok(())
    };

    let (mut left, first) = key(&mut renderer, scene, &frames[0], poses[0], opt, &resolve)?;
    emit(0, &first)?;
    drop(first);
    // The recovery queue has no spatial denoiser. Spend more paths on this
    // narrow footprint than on a filtered full-frame pixel.
    let repair_spp = opt.samples.saturating_mul(3).min(192).max(opt.samples);
    let mut earlier = None;
    let mut queued = None;
    for k in 1..keys.len() {
        let (start, end) = (keys[k - 1], keys[k]);
        let (right, last) = match queued.take() {
            Some(next) => next,
            None => key(&mut renderer, scene, &frames[end], poses[end], opt, &resolve)?,
        };
        if let Some(&next) = keys.get(k + 1) {
            queued = Some(key(&mut renderer, scene, &frames[next], poses[next], opt, &resolve)?);
        }
        let dt = (end - start) as f32;
        let prior_rate = if k > 1 { dt / (start - keys[k - 2]) as f32 } else { 0. };
        let next_rate = keys.get(k + 1).map_or(0., |&next| dt / (next - end) as f32);
        for i in start + 1..end {
            // A held exposure has the exact same solution as the independent
            // observation. A light or object change invalidates this shortcut.
            if crate::video::same_radiance_state(&frames[i], &frames[end]) {
                emit(i, &last)?;
                renderer.stats.static_reuse_frames += 1;
                continue;
            }
            update(&mut renderer, scene, &frames[i])?;
            let t = (i - start) as f32 / (end - start) as f32;
            let now = Instant::now();
            let (image, n) = resolve.filter(
                renderer.gpu.as_mut().unwrap(),
                poses[i].0,
                Neighbors {
                    left: &left,
                    right: &right,
                    before: earlier.as_ref().unwrap_or(&left),
                    after: queued.as_ref().map_or(&right, |next| &next.0),
                    weights: [t, prior_rate, next_rate, 0.],
                },
                repair_spp,
                opt.seed as u32,
            )?;
            renderer.stats.reproject_host_ms += now.elapsed().as_secs_f64() * 1000.;
            renderer.stats.temporal_repaired_pixels += n;
            emit(i, image)?;
        }
        emit(end, &last)?;
        earlier = Some(left);
        left = right;
    }
    renderer.sync_gpu_stats();
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!(
            "nb: temporal recovered {} pixels",
            renderer.stats.temporal_repaired_pixels
        );
    }
    let measured = std::mem::take(stats);
    *stats = renderer.stats;
    stats.frames_rendered = measured.frames_rendered;
    stats.temporal_keys = keys.len();
    if stats.temporal_repaired_pixels > 0 {
        stats.temporal_repair_spp = repair_spp;
    }
    stats.temporal_interiors = frames.len() - keys.len() - stats.static_reuse_frames;
    stats.tone_ms = measured.tone_ms;
    stats.write_ms = measured.write_ms;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose() -> Pose {
        (
            CameraFrame {
                eye: [0., 0., 1.],
                fwd: [0., 0., -1.],
                right: [1., 0., 0.],
                up: [0., 1., 0.],
                half_w: 0.5,
                half_h: 0.25,
            },
            0.,
            1.,
        )
    }

    #[test]
    fn endpoints_and_budget_are_respected() {
        let frames = vec![EvaluatedFrame::default(); 8];
        let cameras = vec![pose(); 8];
        assert_eq!(observations(&frames, &cameras, 1920, 1080, 3).unwrap(), [0, 3, 6, 7]);
        assert_eq!(
            observations(&frames, &cameras, 1920, 1080, 1).unwrap(),
            (0..8).collect::<Vec<_>>()
        );
        assert_eq!(observations(&frames, &cameras, 1920, 1080, 32).unwrap(), [0, 7]);
        assert!(observations(&[], &[], 1920, 1080, 3).is_none());
    }

    #[test]
    fn changes_in_scale_insert_observations_and_cuts_disable_reuse() {
        let frames = vec![EvaluatedFrame::default(); 24];
        let mut cameras = vec![pose(); 24];
        for (i, c) in cameras.iter_mut().enumerate() {
            c.0.eye[2] -= i as f32 * 0.001;
        }
        let keys = observations(&frames, &cameras, 1920, 1080, 32).unwrap();
        assert!(keys.len() > 2);
        cameras[10].0.eye[0] = 0.3;
        assert!(observations(&frames, &cameras, 1920, 1080, 32).is_none());
        cameras[10].0.eye[0] = 0.;
        cameras[10].0.half_w = 1.;
        assert!(observations(&frames, &cameras, 1920, 1080, 32).is_none());
    }
}
