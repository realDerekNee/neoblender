//! Offline temporal denoising. Static geometry uses bracketing radiance
//! observations and sparse repairs. Moving geometry uses up to five
//! times with object-space reprojection. Neither feeds filtered output back.
use super::*;
use crate::metal_pt::temporal::{Budget, Key, Neighbors, Resolve, Stratum};
use crate::temporal::CameraFrame;
use std::io::Write;

#[path = "video_edge.rs"]
mod video_edge;

type Pose = (CameraFrame, f32, f32);

// Reserve the short prefix for an opaque, unlit black absorber. It is
// still promoted at coverage changes. Keep unknown textures and reflective
// lobes on the normal path even if the material's base color happens to be black.
fn is_black_absorber(m: &neoblender_ir::scene::Material) -> bool {
    m.base_color == [0.; 3]
        && m.emission_strength == 0.
        && m.alpha == 1.
        && m.roughness >= 0.95
        && m.transmission == 0.
        && m.ior == 1.
        && m.metallic == 0.
        && m.clearcoat == 0.
        && matches!(m.procedural, neoblender_ir::scene::ProceduralTex::None)
        && m.maps.is_none()
        && m.graph.is_none()
}

fn compatible(scene: &Scene, frames: &[EvaluatedFrame]) -> bool {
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
    true
}

// Mark moving geometry independently of illumination. A moving emitter
// behind the camera changes shading but has no primary motion vectors.
fn visible_motion(scene: &Scene, frames: &[EvaluatedFrame], cameras: &[Pose], id: &str) -> bool {
    if frames
        .iter()
        .all(|f| f.object_world.get(id) == frames[0].object_world.get(id))
    {
        return false;
    }
    if !scene
        .materials
        .get(&scene.objects[id].material_id)
        .is_some_and(|m| m.emission_strength > 0.)
    {
        return true;
    }
    frames.iter().zip(cameras).any(|(f, (view, _, _))| {
        let Some(a) = f.object_aabb.get(id) else {
            return true;
        };
        let lo = a.min.to_f32_array();
        let hi = a.max.to_f32_array();
        let p = std::array::from_fn(|k| if view.fwd[k] > 0. { hi[k] } else { lo[k] });
        dot(sub(p, view.eye), view.fwd) >= 0.
    })
}

// Bound the distance between path-traced observations in screen space.
// Forward camera travel changes magnification. Rotation and lateral travel
// also move specular reflections independently of the primary surface.
// Keep fast orbits in the temporal pass. Cuts use a fresh estimate at each time.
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
            || pan > width as f32 * 0.2
            || zoom > radius * 0.2
            || ap != bp
            || a.half_w != b.half_w
            || a.half_h != b.half_h
            || dot(a.up, b.up) < 0.95
        {
            return None;
        }
        // Once the shutter moves multiple pixels per frame, change to the
        // fine-detail filter instead of increasing observation cost without
        // bound. At the limit sample at least every eighth time step.
        let step = (zoom + pan).min(2.2);
        if i > *keys.last()? && (travel + step > 18. || i - keys.last()? >= span) {
            keys.push(i);
            travel = 0.;
        }
        travel += step;
    }
    keys.push(poses.len() - 1);
    Some(keys)
}

// For a short dolly around an unchanged subject the screen-space cap can
// force redundant observations. Bound actual travel over *each* proposed
// interval, including reversals. Never extend the user-specified span or
// apply this to a cut, moving light, pan to a new subject or fast orbit.
// The caller has already checked optics and continuity in observations().
fn dolly_observations(frames: &[EvaluatedFrame], poses: &[Pose], span: usize, original: usize) -> Option<Vec<usize>> {
    let first = frames.first()?;
    let end = frames.len() - 1;
    let count = end.div_ceil(12);
    if span < 12 || frames.len() != poses.len() || count < 2 || count + 1 >= original {
        return None;
    }
    if frames.iter().any(|f| {
        f.camera_target != first.camera_target
            || f.object_world != first.object_world
            || f.object_aabb != first.object_aabb
            || f.scene_aabb != first.scene_aabb
    }) {
        return None;
    }
    let target = first.camera_target.map(|x| x as f32);
    let keys: Vec<_> = (0..=count).map(|i| (i * end + count / 2) / count).collect();
    for interval in keys.windows(2) {
        let group = &poses[interval[0]..=interval[1]];
        let mut travel = 0.;
        for pair in group.windows(2) {
            let (a, b) = (pair[0].0, pair[1].0);
            let z = dot(sub(target, a.eye), a.fwd);
            if z <= 0. || dot(group[0].0.fwd, b.fwd) < 0.995 || dot(group[0].0.up, b.up) < 0.995 {
                return None;
            }
            travel += len(sub(b.eye, a.eye)) / z;
        }
        if !travel.is_finite() || travel > 0.05 {
            return None;
        }
    }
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

// The shutter time need not be proportional to the distance travelled by
// an emitter (or by an easing camera). Project the current translations
// onto their endpoint displacement, weighting by squared travel. Geometry
// still uses the exact evaluated camera at each time.
fn lighting_phase(scene: &Scene, frames: &[EvaluatedFrame], start: usize, end: usize, index: usize) -> f32 {
    let time = (index - start) as f64 / (end - start) as f64;
    let (a, b, current) = (&frames[start], &frames[end], &frames[index]);
    let mut projection = 0.;
    let mut travel = 0.;
    for (id, object) in &scene.objects {
        if !scene
            .materials
            .get(&object.material_id)
            .is_some_and(|m| m.emission_strength > 0.)
        {
            continue;
        }
        let (Some(left), Some(right), Some(now)) = (
            a.object_world.get(id),
            b.object_world.get(id),
            current.object_world.get(id),
        ) else {
            continue;
        };
        for k in 0..3 {
            let step = right.cols[3][k] - left.cols[3][k];
            travel += step * step;
            projection += (now.cols[3][k] - left.cols[3][k]) * step;
        }
    }
    if travel <= 1e-12 {
        projection = 0.;
        travel = 0.;
        for k in 0..3 {
            let step = b.camera_pos[k] - a.camera_pos[k];
            travel += step * step;
            projection += (current.camera_pos[k] - a.camera_pos[k]) * step;
        }
    }
    // Retain a time component for view-dependent highlights that do not
    // travel at the same speed as the emitter. A held light cannot freeze
    // the view, and a turnaround must not extrapolate past an observation.
    if travel > 1e-12 {
        let position = (projection / travel).clamp(0., 1.);
        (time + 0.67 * (position - time)) as f32
    } else {
        time as f32
    }
}

fn key(
    renderer: &mut AnimSequenceRenderer,
    scene: &Scene,
    frame: &EvaluatedFrame,
    pose: Pose,
    opt: &PathTraceOptions,
    resolve: &mut Resolve,
    budget: Budget,
    index: usize,
) -> Result<Key, String> {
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
    let worlds: Vec<[[f32; 4]; 3]> = renderer
        .inc
        .obj_ids
        .iter()
        .map(|id| {
            let m = frame
                .object_world
                .get(id)
                .copied()
                .unwrap_or_else(|| scene.objects[id].transform.to_mat4());
            std::array::from_fn(|r| std::array::from_fn(|c| m.cols[c][r] as f32))
        })
        .collect();
    let transmission = scene.materials.values().any(|m| m.transmission > 1e-4);
    let pixels = opt.width as usize * opt.height as usize;
    let output = if budget.stratum == Stratum::Static {
        Output::TemporalKey
    } else {
        Output::Still
    };
    let custom = output.filter(true, opt.samples, pixels, transmission) != Denoiser::MetalNn;
    // A static observation and its interior probes need matching Sobol
    // dimensions at the same film coordinate. Moving views and fine
    // reprojection use independent full-resolution observations.
    // With matched sampling, camera-space noise is correlated deliberately.
    // These observations are combined only after visibility and colour tests.
    let seed = if budget.stratum == Stratum::Static || (budget.quality && budget.locked_camera()) {
        opt.seed as u32
    } else {
        (opt.seed as u32).wrapping_add((index as u32).wrapping_mul(0x9e3779b9))
    };
    let mut budget = budget;
    // For a locked-off camera the same low-resolution Sobol sequence
    // measures changes in lighting with much less sampling noise. The
    // standard budget also varies the full-resolution samples over time.
    let stationary = budget.locked_camera();
    let guide_seed = if stationary { opt.seed as u32 } else { seed } ^ 0x71fa3f24;
    if stationary && !budget.quality && index == 0 {
        budget.prefix = budget.prefix.max((budget.detail * 12).div_ceil(64));
    }
    // The fine guide keeps the original staggered sampling of static
    // contours. A coarser guide uses fresh curve samples on every frame.
    if !stationary && budget.stratum == Stratum::Moving && index % 3 == 0 {
        budget.stratum = Stratum::MovingAndEdges;
    }
    let (mut key, n, f) = resolve.observation(
        gpu,
        &cam,
        cf,
        &worlds,
        &renderer.inc.obj_inv,
        budget,
        seed,
        guide_seed,
        custom,
        index,
    )?;
    renderer.stats.trace_ms += t.elapsed().as_secs_f64() * 1000.;
    renderer.stats.temporal_focus_pixels += n;
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!("nb: temporal observation {index} focus {n}");
    }
    let hdr = if custom {
        let (hdr, st) = finish_hdr(
            output,
            opt,
            Window::new(opt.width, opt.height, None),
            opt.samples,
            f.hdr_color.into(),
            f.albedo.into(),
            f.normal.into(),
            None,
            0.,
            "metal",
            transmission,
        );
        renderer.stats.denoiser = st.denoiser;
        renderer.stats.filter_host_ms += st.denoise_ms;
        hdr
    } else {
        renderer.stats.denoiser = "metal-nn";
        f.hdr_color
    };
    key.upload(&hdr);
    Ok(key)
}

// Nominal path allocations at a 64 spp request. Scale the prefix and the
// high-frequency queue together, keeping at least one path on every pixel.
fn budgets(samples: u32, stratum: Stratum, pixels: u64, quality: bool) -> (Budget, u32) {
    // Small targets can afford more paths per pixel within the same ray
    // budget. The coarse guide also needs finer sampling there to resolve
    // narrow moving shadows. Never lower the requested moving-edge count
    // below the nominal samples, up to the path queue's 2048 cap.
    let density = (1920 * 1080 / pixels.max(1)).clamp(1, 64) as u32;
    let motion = matches!(stratum, Stratum::Moving | Stratum::MovingAndEdges);
    // The opt-in detail budget leaves dense orbits, moving cameras and
    // the small-target motion estimator unchanged.
    let quality = quality && (stratum == Stratum::Static || (stratum == Stratum::Moving && density < 16));
    let (base, focus, guide, divisor, repair) = match stratum {
        Stratum::Static if quality => (2, 222, 0, 1, 350),
        Stratum::Moving if quality => (1, 153, 25, 6, 0),
        Stratum::Static => (2, 168, 0, 1, 168),
        Stratum::Fine => (10, 116, 0, 1, 192),
        Stratum::Moving | Stratum::MovingAndEdges if density >= 16 => (density, 256, 30, 2, 0),
        Stratum::MovingAndEdges => (density, 64, 22, 6, 0),
        Stratum::Moving => (density, 64, 19, 6, 0),
    };
    let scale = |n: u32| samples.saturating_mul(n).div_ceil(64).min(2048);
    (
        Budget {
            prefix: scale(base).clamp(1, if motion { 48 } else { 2048 }),
            detail: scale(focus).max(1),
            stratum,
            coarse: scale(guide),
            divisor,
            quality,
        },
        scale(repair),
    )
}

fn motion_window(center: usize, end: usize) -> std::ops::RangeInclusive<usize> {
    center.saturating_sub(2)..=(center + 2).min(end)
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
        || !compatible(scene, frames)
    {
        return crate::video::render_stills(scene, frames, opt, writer, stats);
    }
    let span = neoblender_ir::envvar::var("VIDEO_SPAN")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(32)
        .clamp(1, 32);
    let plan = observations(frames, &poses, w, h, span);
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
    let Some(gpu) = renderer.gpu.as_ref().filter(|g| g.supports_temporal_queue()) else {
        return crate::video::render_stills(scene, frames, opt, writer, stats);
    };
    let mut moving: Vec<_> = renderer
        .inc
        .obj_ids
        .iter()
        .map(|id| u32::from(visible_motion(scene, frames, &poses, id)))
        .collect();
    // A stationary camera provides no travel signal for an animated
    // reflector or off-screen emitter. Measure the light at every time.
    let fixed = poses.iter().all(|p| p.0 == poses[0].0);
    let relit = fixed && frames.iter().any(|f| !crate::video::same_radiance_state(f, &frames[0]));
    let motion = moving.contains(&1) || plan.is_none() || relit;
    let mut keys: Vec<_> = if motion {
        (0..frames.len()).collect()
    } else {
        plan.unwrap()
    };
    let dense = !motion && (keys.len() - 1) * 10 > frames.len() - 1;
    let stratum = if motion {
        if fixed {
            Stratum::Moving
        } else {
            Stratum::MovingAndEdges
        }
    } else if dense {
        Stratum::Fine
    } else {
        Stratum::Static
    };
    if stratum == Stratum::Static {
        for (flags, id) in moving.iter_mut().zip(&renderer.inc.obj_ids) {
            if let Some(m) = scene.materials.get(&scene.objects[id].material_id) {
                if is_black_absorber(m) {
                    *flags |= 8;
                }
                if m.metallic < 0.5 && m.emission_strength == 0. && m.base_color.iter().sum::<f32>() > 1.6 {
                    *flags |= 2;
                }
                if m.transmission > 0.01 || m.roughness < 0.09 {
                    *flags |= 4;
                }
            }
        }
    }
    let quality = neoblender_ir::envvar::var("VIDEO_TEMPORAL_QUALITY").as_deref() == Ok("1");
    let (mut budget, mut repair_spp) = budgets(opt.samples, stratum, w as u64 * h as u64, quality);
    let mut endpoint = budget.detail * 3 / 4;
    let mut dense_blend = if dense { 0.68 } else { 0. };
    // Keep the fine-detail reprojection estimator. Lower its independent
    // edge and repair costs only when the longer baseline is supported.
    if quality && dense {
        if let Some(wider) = dolly_observations(frames, &poses, span, keys.len()) {
            keys = wider;
            let scaled = |n| opt.samples.saturating_mul(n).div_ceil(64).clamp(1, 2048);
            budget.prefix = scaled(9);
            budget.detail = scaled(101);
            endpoint = scaled(93);
            repair_spp = scaled(64);
            dense_blend = 0.50;
        }
    }
    // Select the estimator from the actual camera travel before adding
    // extra observations. A shorter interval does not turn a slow move
    // into a fast orbit or disable local lighting probes.
    if budget.quality && stratum == Stratum::Static && span > 6 {
        if let Some(shorter) = observations(frames, &poses, w, h, 6) {
            keys = shorter;
        }
    }
    let mut resolve = Resolve::new(gpu, w, h, &moving, budget.quality)?;
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!("nb: temporal observations {keys:?} motion {motion} dense {dense}");
    }
    let lens = scene.environment.look;
    let simple = lens.is_none_or(|l| l.halation == 0. && l.chromatic == 0. && l.grain == 0.);
    let mut post = crate::metal_post::MetalPost::new(w, h)
        .ok()
        .and_then(|mut p| p.set_display(opt.view, opt.exposure).then_some(p));
    let mut transition = (budget.quality && stratum == Stratum::Static && simple).then(video_edge::EdgeWindow::default);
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
        if let Some(window) = &mut transition {
            window.push(image.rgba, w as usize, writer)
        } else {
            writer.write_all(&image.rgba)
        }
        .map_err(|e| e.to_string())?;
        stats.write_ms += t.elapsed().as_secs_f64() * 1000.;
        stats.frames_rendered += 1;
        Ok(())
    };

    let observe = |renderer: &mut AnimSequenceRenderer, resolve: &mut Resolve, i: usize| {
        // Interior views serve two intervals. Protect their detail paths
        // first when rapid camera travel raises the observation rate.
        let mut budget = budget;
        if dense && keys.len() > 2 && (i == 0 || i + 1 == frames.len()) {
            budget.detail = endpoint.max(budget.prefix);
        }
        key(renderer, scene, &frames[i], poses[i], opt, resolve, budget, i)
    };
    let mut min_history = None;
    let mut mark_history = |stats: &mut AnimRenderStats, n: usize| {
        stats.temporal_history_pixels += n;
        min_history = Some(min_history.unwrap_or(n).min(n));
    };
    if motion {
        let mut ring = std::collections::VecDeque::new();
        let mut first = 0;
        for i in 0..frames.len() {
            let window = motion_window(i, frames.len() - 1);
            while first < *window.start() {
                ring.pop_front();
                first += 1;
            }
            while first + ring.len() <= *window.end() {
                ring.push_back(observe(&mut renderer, &mut resolve, first + ring.len())?);
            }
            let at = |f: usize| &ring[f.min(frames.len() - 1) - first];
            let now = Instant::now();
            let (image, reused) = resolve.motion(
                renderer.gpu.as_mut().unwrap(),
                poses[i].0,
                Neighbors {
                    left: at(i.saturating_sub(1)),
                    right: at(i + 1),
                    before: at(i.saturating_sub(2)),
                    after: at(i + 2),
                    weights: [
                        i as f32,
                        (frames.len() - 1 - i) as f32,
                        u32::from(budget.locked_camera()) as f32,
                        0.,
                    ],
                },
                at(i),
            )?;
            mark_history(&mut renderer.stats, reused);
            renderer.stats.reproject_host_ms += now.elapsed().as_secs_f64() * 1000.;
            emit(i, image)?;
        }
    } else {
        let mut left = observe(&mut renderer, &mut resolve, 0)?;
        emit(0, left.image())?;
        let mut earlier = None;
        let mut queued = None;
        for k in 1..keys.len() {
            let (start, end) = (keys[k - 1], keys[k]);
            let right = match queued.take() {
                Some(next) => next,
                None => observe(&mut renderer, &mut resolve, end)?,
            };
            if let Some(&next) = keys.get(k + 1) {
                queued = Some(observe(&mut renderer, &mut resolve, next)?);
            }
            let dt = (end - start) as f32;
            let prior_rate = if k > 1 { dt / (start - keys[k - 2]) as f32 } else { 0. };
            let next_rate = keys.get(k + 1).map_or(0., |&next| dt / (next - end) as f32);
            for i in start + 1..end {
                // A held exposure has the exact same solution as the independent
                // observation. A light or object change invalidates this shortcut.
                if crate::video::same_radiance_state(&frames[i], &frames[end]) {
                    emit(i, right.image())?;
                    renderer.stats.static_reuse_frames += 1;
                    continue;
                }
                update(&mut renderer, scene, &frames[i])?;
                let t = if dense {
                    (i - start) as f32 / (end - start) as f32
                } else {
                    lighting_phase(scene, frames, start, end, i)
                };
                let now = Instant::now();
                let (image, n) = resolve.filter(
                    renderer.gpu.as_mut().unwrap(),
                    poses[i].0,
                    Neighbors {
                        left: &left,
                        right: &right,
                        before: earlier.as_ref().unwrap_or(&left),
                        after: queued.as_ref().unwrap_or(&right),
                        weights: [t, prior_rate, next_rate, dense_blend],
                    },
                    repair_spp,
                    opt.seed as u32,
                    i,
                )?;
                renderer.stats.reproject_host_ms += now.elapsed().as_secs_f64() * 1000.;
                renderer.stats.temporal_repaired_pixels += n;
                mark_history(&mut renderer.stats, w as usize * h as usize - n);
                emit(i, image)?;
            }
            emit(end, right.image())?;
            earlier = Some(left);
            left = right;
        }
    }
    if let Some(window) = transition {
        let t = Instant::now();
        window.finish(w as usize, writer).map_err(|e| e.to_string())?;
        stats.write_ms += t.elapsed().as_secs_f64() * 1000.;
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
    stats.temporal_observation_paths = resolve.observation_paths;
    stats.temporal_guide_paths = resolve.guide_paths;
    stats.temporal_repair_paths = resolve.repair_paths;
    stats.temporal_min_history_pixels = min_history.unwrap_or_default();
    stats.temporal_base_spp = budget.prefix;
    stats.temporal_detail_spp = budget.detail;
    stats.temporal_guide_spp = budget.coarse;
    stats.temporal_guide_divisor = if budget.coarse != 0 { budget.divisor } else { 0 };
    stats.temporal_motion_frames = if motion { frames.len() } else { 0 };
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

    #[test]
    fn motion_windows_are_bounded_at_both_ends() {
        assert_eq!(motion_window(0, 24), 0..=2);
        assert_eq!(motion_window(8, 24), 6..=10);
        assert_eq!(motion_window(24, 24), 22..=24);
        assert_eq!(motion_window(1, 2), 0..=2);
    }

    #[test]
    fn a_dark_color_alone_cannot_shortcut_an_observation() {
        use neoblender_ir::scene::Material;
        let plain = Material {
            base_color: [0.; 3],
            emission_strength: 0.,
            alpha: 1.,
            roughness: 1.,
            ior: 1.,
            metallic: 0.,
            transmission: 0.,
            clearcoat: 0.,
            ..Material::default()
        };
        assert!(is_black_absorber(&plain));
        for material in [
            Material {
                ior: 1.5,
                ..plain.clone()
            },
            Material {
                alpha: 0.7,
                ..plain.clone()
            },
            Material {
                emission_strength: 1.,
                ..plain.clone()
            },
            Material {
                metallic: 1.,
                ..plain.clone()
            },
            Material {
                clearcoat: 0.5,
                ..plain.clone()
            },
            Material {
                base_color: [0.001; 3],
                ..plain
            },
        ] {
            assert!(!is_black_absorber(&material));
        }
    }

    #[test]
    fn observation_budgets_scale_without_empty_passes() {
        for stratum in [Stratum::Moving, Stratum::MovingAndEdges, Stratum::Static, Stratum::Fine] {
            let motion = matches!(stratum, Stratum::Moving | Stratum::MovingAndEdges);
            let mut previous = 0;
            for samples in [8, 16, 64, 128, 1024, u32::MAX] {
                let (b, repair) = budgets(samples, stratum, 1920 * 1080, false);
                assert!(b.prefix >= 1 && b.prefix <= b.detail && b.detail <= 2048);
                assert!(b.detail >= previous);
                previous = b.detail;
                assert_eq!(motion, b.coarse > 0);
                assert_eq!(motion, repair == 0);
            }
        }
    }

    #[test]
    fn matched_budget_is_local_and_bounded() {
        for (stratum, pixels) in [
            (Stratum::Moving, 192 * 128),
            (Stratum::MovingAndEdges, 1920 * 1080),
            (Stratum::Fine, 1920 * 1080),
        ] {
            let (standard, a) = budgets(64, stratum, pixels, false);
            let (detail, b) = budgets(64, stratum, pixels, true);
            assert!(!detail.quality);
            assert_eq!(
                (detail.prefix, detail.detail, detail.coarse, b),
                (standard.prefix, standard.detail, standard.coarse, a)
            );
        }
        for n in [8, 64, 128, 2048, u32::MAX] {
            for s in [Stratum::Moving, Stratum::Static] {
                let (b, repair) = budgets(n, s, 1920 * 1080, true);
                assert!(b.quality && b.detail >= n.min(2048) && b.detail <= 2048);
                assert!(b.prefix >= 1 && b.prefix <= b.detail);
                assert_eq!(b.locked_camera(), s == Stratum::Moving);
                assert_eq!(repair > 0, s == Stratum::Static);
                assert!(repair <= 2048);
            }
        }
    }

    #[test]
    fn current_paths_protect_motion_and_projected_edges() {
        for s in [Stratum::Moving, Stratum::MovingAndEdges] {
            let (full, _) = budgets(64, s, 1920 * 1080, false);
            let (small, _) = budgets(64, s, 192 * 128, false);
            assert!(full.detail >= 64);
            assert_eq!((small.prefix, small.detail, small.divisor), (48, 256, 2));
            for n in [8, 16, 64, 512, 2048] {
                for area in [1, 320 * 180, 640 * 480, 1920 * 1080, 3840 * 2160] {
                    let (b, _) = budgets(n, s, area, false);
                    assert!(b.detail >= n && b.detail >= b.prefix && b.prefix >= 1 && b.coarse > 0);
                }
            }
        }
    }

    #[test]
    fn offscreen_emitter_phase_follows_motion_within_each_interval() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
timeline(fps=24,frames=8)
source = box(1,0.1,1) | move(0,-8,1) | material("emissive_warm", emission_color=#ffffff, emission_strength=25)
anim(source, 3..8, move=(3,0,0), ease="ease_in_out")
cam("run",pos=(0,-5.5,1.25),target=(0,0,0.41),lens=50)
"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let frames: Vec<_> = (0..=8)
            .map(|i| neoblender_kernel::evaluate_frame(scene, i as f64))
            .collect();
        let t: Vec<_> = (0..=8).map(|i| lighting_phase(scene, &frames, 0, 8, i)).collect();
        assert_eq!((t[0], t[8]), (0., 1.));
        assert!(t.windows(2).all(|w| w[0] <= w[1]));
        assert!(t[2] > 0. && t[2] < 0.25);
        assert_eq!(lighting_phase(scene, &frames, 0, 2, 1), 0.5);
    }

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
    fn wider_dolly_windows_require_bounded_motion_and_a_static_subject() {
        let mut frames = vec![EvaluatedFrame::default(); 25];
        let mut cameras = vec![pose(); 25];
        for (i, c) in cameras.iter_mut().enumerate() {
            c.0.eye[0] = i as f32 * 0.003;
        }
        assert_eq!(dolly_observations(&frames, &cameras, 12, 4), Some(vec![0, 12, 24]));
        assert!(dolly_observations(&frames, &cameras, 11, 4).is_none());
        assert!(dolly_observations(&frames, &cameras, 12, 3).is_none());
        frames[4].camera_target[0] = 0.01;
        assert!(dolly_observations(&frames, &cameras, 12, 4).is_none());
        frames[4] = EvaluatedFrame::default();
        cameras[6].0.eye[0] = -0.02;
        assert!(dolly_observations(&frames, &cameras, 12, 4).is_none());
        cameras[6] = cameras[5];
        cameras[6].0.fwd = [0.6, 0., -0.8];
        assert!(dolly_observations(&frames, &cameras, 12, 4).is_none());
    }

    #[test]
    fn a_fast_orbit_does_not_force_still_rendering() {
        let frames = vec![EvaluatedFrame::default(); 25];
        let mut cameras = vec![pose(); 25];
        for (i, c) in cameras.iter_mut().enumerate() {
            c.0.eye[0] = i as f32 * 0.005;
        }
        let keys = observations(&frames, &cameras, 1920, 1080, 32).unwrap();
        assert!(keys.len() > 2 && keys.len() < frames.len() / 2);
        assert_eq!(keys[0], 0);
        assert_eq!(keys.last(), Some(&24));
    }

    #[test]
    fn moving_surfaces_are_routed_per_object() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
timeline(fps=24,frames=6)
orb = sphere(0.34) | move(-1,0,0.345) | mat("car_paint")
rail = box(0.2,0.2,2) | move(0,-0.5,0.5) | mat("brushed_steel")
anim(orb, 0..6, move=(2,0,0), ease="ease_in_out")
cam("run",pos=(0,-5.5,1.25),target=(0,0,0.41),lens=50)
"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let frames: Vec<_> = (0..=6)
            .map(|i| neoblender_kernel::evaluate_frame(scene, i as f64))
            .collect();
        let views: Vec<_> = frames.iter().map(|f| resolve_gpu_camera(scene, f, 16. / 9.)).collect();
        assert!(compatible(scene, &frames));
        let flags: Vec<_> = scene
            .objects
            .keys()
            .map(|id| visible_motion(scene, &frames, &views, id))
            .collect();
        assert_eq!(flags.iter().filter(|&&v| v).count(), 1);
        assert!(flags.contains(&false));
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
