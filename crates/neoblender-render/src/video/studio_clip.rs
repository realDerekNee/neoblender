//! Ordered, bounded studio video rendering. Only adjacent identical
//! exposures may share pixels. A moving camera can still share geometry.
use super::{encoder, same_radiance_state, AnimRenderStats, EvaluatedFrame, Scene, VideoMode};
use crate::bvh::{render_tris, FrameBatch, Triangles};
#[cfg(test)]
use crate::studio::render_studio;
use crate::studio::ProjectionCache;
use crate::studio::{render_prepared, StudioOptions, StudioResources, StudioView};
use crate::ImageBuffer;
use rayon::prelude::*;
use std::borrow::Borrow;
use std::io::Write;
use std::path::Path;

/// Write MP4 (or GIF) in input order from a sequence of owned or borrowed
/// poses. The iterator is advanced one batch at a time on the calling thread.
pub fn render_studio_video<F: Borrow<EvaluatedFrame> + Sync>(
    scene: &Scene,
    frames: impl IntoIterator<Item = F>,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<AnimRenderStats, String> {
    let mut frames = frames.into_iter().peekable();
    if frames.peek().is_none() {
        return Err("Cannot render video: empty studio sequence".into());
    }
    #[cfg(target_os = "macos")]
    if neoblender_ir::envvar::var("ANIM_TRANSPORT").is_ok() {
        return Err("transport requires an isolated, denoised Metal video with zero shutter".into());
    }
    let gif = encoder::destination(width, height, out_path)?;
    let (encoder, mut stdin) = encoder::Encoder::start(
        scene.timeline.fps,
        (width, height),
        VideoMode::Studio,
        0,
        gif,
        false,
        out_path,
    )?;
    let mut stats = AnimRenderStats::default();
    let result = write_frames(scene, frames, width, height, &mut stdin, &mut stats);
    encoder.finish(stdin, result, stats)
}

// Bound lookahead separately from concurrent raster jobs. A batch holds
// lightweight poses and output images. World and screen triangles are
// needed only by active jobs, and fixed chunks may serve the whole batch.
// These are estimates: even one view may exceed the nominal working set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    poses: usize,
    parallel: usize,
}

fn window(scene: &Scene, width: u32, height: u32) -> Window {
    let triangles = scene
        .objects
        .values()
        .filter(|o| o.visible)
        .filter_map(|o| scene.meshes.get(&o.mesh_id))
        .fold(0usize, |s, m| s.saturating_add(m.indices.len()));
    let bones = scene
        .rigs
        .values()
        .fold(0usize, |sum, rig| sum.saturating_add(rig.bones.len()));
    let pose = scene
        .objects
        .len()
        .saturating_mul(640)
        .saturating_add(bones.saturating_mul(448));
    let pixels = (width as usize).saturating_mul(height as usize);
    let staged = pixels.saturating_mul(4).saturating_add(pose);
    let render = pixels
        .saturating_mul(64)
        .saturating_add(pose)
        .saturating_add(triangles.saturating_mul(400));
    let parallel = ((384 << 20) / render.max(1)).clamp(1, 16);
    let poses = ((64 << 20) / staged.max(1)).clamp(parallel, 16);
    Window { poses, parallel }
}

fn same_geometry(a: &EvaluatedFrame, b: &EvaluatedFrame) -> bool {
    std::ptr::eq(a, b) || (a.object_world == b.object_world && a.bone_world == b.bone_world)
}

fn write_frames<F: Borrow<EvaluatedFrame> + Sync>(
    scene: &Scene,
    mut frames: impl Iterator<Item = F>,
    width: u32,
    height: u32,
    writer: &mut impl Write,
    stats: &mut AnimRenderStats,
) -> Result<(), String> {
    let opts = StudioOptions {
        width,
        height,
        view: if scene.cameras.is_empty() {
            StudioView::Iso
        } else {
            StudioView::Camera
        },
        wireframe: false,
        show_axes: false,
        show_labels: false,
        ssao: true,
    };
    let Window { poses: limit, parallel } = window(scene, width, height);
    let mut previous: Option<(F, ImageBuffer)> = None;
    let mut geometry = None;
    let mut contacts = std::sync::OnceLock::new();
    let mut resources = StudioResources::default();
    let mut batch = Vec::with_capacity(limit);
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(limit);
    loop {
        batch.clear();
        batch.extend(frames.by_ref().take(limit));
        if batch.is_empty() {
            return Ok(());
        }
        let render = std::time::Instant::now();
        // Coalesce repeats before dispatch, including a run that started
        // in the previous batch. Counts refer to output frames.
        runs.clear();
        let mut held = 0;
        let last = previous.as_ref().map(|(f, _)| f.borrow());
        let mut prev = last;
        for (i, f) in batch.iter().enumerate() {
            let frame = f.borrow();
            if prev.is_some_and(|p| same_radiance_state(scene, p, frame)) {
                if let Some((_, count)) = runs.last_mut() {
                    *count += 1;
                } else {
                    held += 1;
                }
            } else {
                runs.push((i, 1));
            }
            prev = Some(frame);
        }

        let first = batch[0].borrow();
        let fixed = runs.iter().all(|&(i, _)| same_geometry(first, batch[i].borrow()));
        if !fixed || last.is_none_or(|old| !same_geometry(old, first)) {
            geometry = None;
        }
        let same_supports = fixed
            && runs
                .iter()
                .all(|&(i, _)| batch[i].borrow().object_aabb == first.object_aabb);
        if !same_supports || geometry.is_none() || last.is_none_or(|f| f.object_aabb != first.object_aabb) {
            contacts = std::sync::OnceLock::new();
        }
        if fixed && !runs.is_empty() && geometry.is_none() {
            let (tris, materials, _) = render_tris(scene, first);
            geometry = Some((tris, materials));
        }
        if runs.len() >= 3 {
            resources.prepare(width, height);
        }
        let partial = if fixed {
            None
        } else {
            FrameBatch::prepare(scene, runs.iter().map(|&(i, _)| batch[i].borrow()))
        };
        let cache = partial.as_ref().and_then(|parts| {
            let first = batch[runs[0].0].borrow();
            if !runs.iter().all(|&(i, _)| {
                let view = batch[i].borrow();
                view.camera_pos == first.camera_pos
                    && view.camera_target == first.camera_target
                    && view.camera_optics.lens_mm == first.camera_optics.lens_mm
            }) {
                return None;
            }
            let bounds = crate::bvh::resolve_scene_aabb(scene, first);
            let aspect = width.max(2) as f64 / height.max(2) as f64;
            let (cam, _) = crate::studio::build_view_camera(scene, first, opts.view, &bounds, aspect, None);
            Some(ProjectionCache::prepare(
                parts,
                scene,
                &cam,
                width.max(2),
                height.max(2),
                &resources,
            ))
        });
        let render_one = |(slot, &(i, _)): (usize, &(usize, usize))| {
            let frame = batch[i].borrow();
            let separate = std::sync::OnceLock::new();
            let shadow = if same_supports { &contacts } else { &separate };
            if let Some((tris, materials)) = &geometry {
                render_prepared(
                    scene,
                    frame,
                    &opts,
                    &Triangles::borrowed(tris),
                    None,
                    materials,
                    &resources,
                    shadow,
                )
            } else if let Some(parts) = &partial {
                let (tris, materials) = parts.geometry(slot);
                render_prepared(
                    scene,
                    frame,
                    &opts,
                    &tris,
                    cache.as_ref(),
                    materials,
                    &resources,
                    shadow,
                )
            } else {
                let (tris, materials, _) = render_tris(scene, frame);
                render_prepared(
                    scene,
                    frame,
                    &opts,
                    &Triangles::borrowed(&tris),
                    None,
                    &materials,
                    &resources,
                    shadow,
                )
            }
        };
        // Keep the normal parallel iterator for small batches. When the
        // lookahead is larger, schedule adjacent runs in bounded groups.
        // Each view can still parallelize its projection and raster passes.
        let mut images: Vec<_> = if runs.len() <= parallel {
            runs.par_iter().enumerate().map(render_one).collect()
        } else {
            let mut images = Vec::with_capacity(runs.len());
            for (group, chunk) in runs.chunks(parallel).enumerate() {
                images.par_extend(
                    chunk
                        .par_iter()
                        .enumerate()
                        .map(|(i, run)| render_one((group * parallel + i, run))),
                );
            }
            images
        };
        stats.render_cpu_ms += render.elapsed().as_secs_f64() * 1e3;

        let write = std::time::Instant::now();
        let mut emit = |image: &ImageBuffer, n| -> Result<(), String> {
            for _ in 0..n {
                writer
                    .write_all(&image.rgba)
                    .map_err(|e| format!("Failed writing frame {} to ffmpeg stdin: {e}", stats.frames_rendered))?;
                stats.frames_rendered += 1;
            }
            Ok(())
        };
        if let Some((_, last)) = &previous {
            emit(last, held)?;
        }
        for (image, &(_, n)) in images.iter().zip(&runs) {
            emit(image, n)?;
        }
        stats.write_ms += write.elapsed().as_secs_f64() * 1e3;
        // cpu_frames counts all frames delivered by the studio CPU path.
        stats.cpu_frames += batch.len();
        stats.static_reuse_frames += batch.len() - runs.len();
        if let Some(img) = images.pop() {
            previous = Some((batch.pop().unwrap(), img));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_dsl::SceneSession;
    use neoblender_ir::Keyframe;
    use neoblender_kernel::evaluate_frame;

    fn load(src: &str) -> Scene {
        let mut session = SceneSession::new();
        session.eval_script(src, true).unwrap();
        session.scene
    }

    fn compare(scene: &Scene, times: &[f64]) -> (AnimRenderStats, Vec<u8>) {
        let opts = StudioOptions {
            width: 47,
            height: 31,
            view: if scene.cameras.is_empty() {
                StudioView::Iso
            } else {
                StudioView::Camera
            },
            wireframe: false,
            show_axes: false,
            show_labels: false,
            ssao: true,
        };
        let mut stats = AnimRenderStats::default();
        let mut actual = Vec::new();
        let frames = times.iter().map(|&t| evaluate_frame(scene, t));
        write_frames(scene, frames, opts.width, opts.height, &mut actual, &mut stats).unwrap();
        assert_eq!(stats.frames_rendered, times.len());
        assert_eq!(stats.cpu_frames, times.len());
        let frame_size = (opts.width * opts.height * 4) as usize;
        assert_eq!(actual.len(), times.len() * frame_size);
        for (i, &t) in times.iter().enumerate() {
            let expected = render_studio(scene, &evaluate_frame(scene, t), &opts);
            assert!(
                actual[i * frame_size..][..frame_size] == expected.rgba,
                "different pixels at {i} ({t})"
            );
        }
        (stats, actual)
    }

    #[test]
    fn holds_across_batches_rolling_camera_and_late_motion_match_independent_stills() {
        let mut scene = load("a=box(.8,.45,.25)|move(.45,0,0)\ncam(\"hero\",pos=(0,-4,0),target=(0,0,0))");
        let times: Vec<_> = (0..35).map(f64::from).collect();
        let (stats, _) = compare(&scene, &times);
        assert_eq!(stats.static_reuse_frames, 34);
        let key = |frame, value| Keyframe {
            frame,
            value,
            easing: Default::default(),
        };
        scene.cameras[0].up_keys = vec![key(15., [0., 0., 1.]), key(18., [1., 0., 0.])];
        let a = evaluate_frame(&scene, 15.);
        let b = evaluate_frame(&scene, 16.);
        assert!(!same_radiance_state(&scene, &a, &b));
        let (stats, bytes) = compare(&scene, &times);
        assert_eq!(stats.cpu_frames - stats.static_reuse_frames, 4);
        let n = 47 * 31 * 4;
        assert_ne!(&bytes[..n], &bytes[18 * n..19 * n]);
        let scene =
            load("a=box(.8,.45,.25)|move(.45,0,0)\nb=box(.2,.2,.2)\nanim(a,12..17,move=(0,0,1),ease=\"linear\")");
        let (stats, _) = compare(&scene, &times);
        assert_eq!(stats.cpu_frames - stats.static_reuse_frames, 6);
    }

    #[test]
    fn texture_layers_and_animation_match_independent_stills_after_image_replacement() {
        let mut session = SceneSession::new();
        session
            .scene
            .images
            .insert("foil", 2, 1, vec![255, 0, 0, 0, 0, 255, 0, 128])
            .unwrap();
        session
            .eval_script(
                r#"
            a=box(1.2,0.02,0.65)|mat("print",base_color_map="foil",alpha_mode="blend",project="flat")
            b=sphere(.42,64,48)|move(0,.55,0)|mat("steel")
            anim(a,0..18,move=(.5,0,.4),ease="linear")
            cam("c",pos=(0,-3,0),target=(0,0,0))
        "#,
                true,
            )
            .unwrap();
        let scene = &mut session.scene;
        let times: Vec<_> = (0..20).map(f64::from).collect();
        let (_, first) = compare(scene, &times);
        scene
            .images
            .insert("foil", 2, 1, vec![255, 255, 255, 255, 0, 0, 255, 255])
            .unwrap();
        let (_, second) = compare(scene, &times);
        assert!(first != second);
    }

    #[test]
    fn camera_only_and_deformed_frames_keep_order_with_repeats_and_reverse_seeks() {
        let times = [
            0., 2., 2., 6.1, 8., 8., 8., 8., 5., 1., 1., 0., 2., 2., 3., 4., 4., 4., 4., 4., 5., 1., 0.,
        ];
        for src in [
            "a=box(.5,.8,.3)\ncam(\"c\",pos=(0,-3,0),target=(0,0,0))\nanim_cam(\"c\",0..10,lens=(25,75),ease=\"linear\")",
            "a=box(.5,.8,.3)\ncam(\"c\",pos=(0,-3,0),target=(0,0,0))\norbit_cam(\"c\",target=(0,0,0),0..10,deg=80,elev=22,radius=3.4,start_angle=-50,ease=\"linear\")",
            "rig(\"r\") { bone(\"k\") }\na=cube(.2)|move(0,0,.8)|skin(\"r\")\npose(\"r\",\"k\",0..10,to=(0,80,0))\ncam(\"c\",pos=(0,-3,0),target=(0,0,.4))",
        ] {
            let scene=load(src);
            let (stats,_) =compare(&scene,&times);
            assert_eq!(stats.static_reuse_frames,times.windows(2).filter(|p|p[0]==p[1]).count());
        }
    }

    #[test]
    fn dense_poses_can_be_prefetched_without_overlapping_full_rasters() {
        let mut scene =
            load("a=cube(.2)\nb=sphere(.5,128,96)\nanim(a,0..12,move=(1,0,0))\ncam(\"c\",pos=(0,-4,0),target=(0,0,0))");
        let sphere = scene.objects["b"].clone();
        for i in 1..32 {
            scene.objects.insert(format!("part{i}"), sphere.clone());
        }
        let small = window(&scene, 320, 192);
        assert_eq!(small, Window { poses: 16, parallel: 1 });
        let big = window(&scene, 3840, 2160);
        assert!(big.poses <= 2);
        assert_eq!(big.parallel, 1);
        let huge = window(&scene, u32::MAX, u32::MAX);
        assert_eq!(huge, Window { poses: 1, parallel: 1 });
    }

    #[test]
    fn renderer_stops_consuming_the_iterator_on_write_error_and_sizes_batches() {
        let scene = load("a=cube(.5)");
        assert_eq!(window(&scene, 7680, 4320), Window { poses: 1, parallel: 1 });
        assert_eq!(
            window(&scene, 48, 32),
            Window {
                poses: 16,
                parallel: 16
            }
        );
        let n = std::cell::Cell::new(0);
        let fixed = evaluate_frame(&scene, 0.);
        let frames = std::iter::from_fn(|| {
            n.set(n.get() + 1);
            assert!(n.get() <= 16);
            Some(&fixed)
        });
        let mut stats = AnimRenderStats::default();
        assert!(write_frames(&scene, frames, 48, 32, &mut &mut [0; 2][..], &mut stats).is_err());
        assert_eq!(stats.frames_rendered, 0);
        assert!((1..=16).contains(&n.get()));
    }
}
