//! Pose sampling, shared camera projection and motion overlays for contact sheets.
use super::*;
use crate::bvh::{ordered_bounds, FrameBatch};
use neoblender_kernel::{sample_timeline_frames, FrameSampler};

/// Extract per-object world center at a specific evaluated frame.
fn object_center_at(scene: &Scene, frame: &EvaluatedFrame, id: &str, bounds: Option<&Aabb>) -> Option<Vec3> {
    if let Some(ab) = bounds {
        if ab.is_valid() {
            return Some(ab.center());
        }
    }
    let obj = scene.objects.get(id)?;
    let mesh = scene.meshes.get(&obj.mesh_id)?;
    let world = frame
        .object_world
        .get(id)
        .copied()
        .unwrap_or_else(|| obj.transform.to_mat4());
    let ab = mesh.aabb().transform(&world);
    if ab.is_valid() {
        Some(ab.center())
    } else {
        Some(Vec3::new(world.cols[3][0], world.cols[3][1], world.cols[3][2]))
    }
}

/// Render an animation filmstrip contact sheet (`cols x rows`) with frame badges and optional motion trails.
pub fn render_filmstrip(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    show_trails: bool,
) -> ImageBuffer {
    render_filmstrip_sampled(
        scene,
        frames,
        cols,
        rows,
        cell_w,
        cell_h,
        show_trails,
        StudioSamples::One,
    )
}

/// Render a filmstrip with the same antialiasing as [`render_studio_sampled`].
pub fn render_filmstrip_sampled(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    show_trails: bool,
    samples: StudioSamples,
) -> ImageBuffer {
    let grid = Grid::new(cols, rows, cell_w, cell_h);
    if frames.is_empty() {
        return grid.background();
    }

    // Include unselected poses in the framing and motion trails.
    let mut bounds = Aabb::EMPTY;
    for fr in frames {
        let ab = resolve_scene_aabb(scene, fr);
        if ab.is_valid() {
            bounds = bounds.merge(&ab);
        }
    }
    if !bounds.is_valid() {
        bounds = resolve_scene_aabb(scene, &frames[0]);
    }

    let n = frames.len().min((grid.cols * grid.rows) as usize);
    let views: Vec<_> = (0..n)
        .map(|i| {
            let index = if n <= 1 || n == frames.len() {
                i
            } else {
                (i * (frames.len() - 1) + (n - 1) / 2) / (n - 1)
            };
            grid.cell(scene, &frames[index], index, &bounds)
        })
        .collect();
    grid.draw(scene, frames, &views, bounds, show_trails, samples)
}

/// The CLI, MCP and Web 3×3 timeline preview. Cell sizes are per view.
/// Evaluate geometry just once when only the camera or frame badge can change.
pub fn render_timeline_filmstrip(scene: &Scene, cell_w: u32, cell_h: u32, samples: StudioSamples) -> ImageBuffer {
    let fixed = !scene.timeline.is_animated() || scene.animations.iter().all(|t| t.channel.is_camera());
    if !fixed {
        let frames = sample_timeline_frames(scene, Some(9));
        return render_filmstrip_sampled(scene, &frames, 3, 3, cell_w, cell_h, true, samples);
    }

    let grid = Grid::new(3, 3, cell_w, cell_h);
    let mut sampler = FrameSampler::new(scene);
    let start = f64::from(scene.timeline.start_frame);
    let bounds = resolve_scene_aabb(scene, sampler.sample(start));
    let views: Vec<_> = scene
        .timeline
        .sample_times(9)
        .map(|time| grid.cell(scene, sampler.sample(time), 0, &bounds))
        .collect();
    // Every view owns its camera (including roll) and badge. Only geometry
    // and shadow casters are read from this one pose during rasterization.
    grid.draw(
        scene,
        std::slice::from_ref(sampler.sample(views.last().unwrap().time)),
        &views,
        bounds,
        false,
        samples,
    )
}

/// Compose the nine actual poses of a recording, including the original
/// frame numbers. A capture can change topology between poses. The caller
/// renders one cell at a time and may reclaim its meshes before the next.
/// Consecutive repeats of the same input index use a single render.
pub fn render_snapshot_filmstrip(
    indices: [usize; 9],
    cell_w: u32,
    cell_h: u32,
    mut render: impl FnMut(usize, &StudioOptions) -> Result<ImageBuffer, String>,
) -> Result<ImageBuffer, String> {
    let grid = Grid::new(3, 3, cell_w, cell_h);
    let mut sheet = grid.background();
    let opts = StudioOptions {
        width: grid.cell_w,
        height: grid.cell_h,
        view: StudioView::Camera,
        show_axes: false,
        show_labels: false,
        ..StudioOptions::default()
    };
    let mut slot = 0;
    while slot < indices.len() {
        let index = indices[slot];
        let mut img = render(index, &opts)?;
        if (img.width, img.height) != (grid.cell_w, grid.cell_h) {
            return Err("wrong snapshot dimensions for filmstrip".into());
        }
        grid.badge(&mut img, index as f64);
        while indices.get(slot) == Some(&index) {
            grid.place(&mut sheet, slot, &img);
            slot += 1;
        }
    }
    grid.separators(&mut sheet);
    Ok(sheet)
}

struct Grid {
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
}

#[derive(Clone, Copy)]
struct Cell {
    pose: usize,
    time: f64,
    view: StudioView,
    cam: ViewCamera,
}

impl Grid {
    fn new(cols: u32, rows: u32, cell_w: u32, cell_h: u32) -> Self {
        Self {
            cols: cols.max(1),
            rows: rows.max(1),
            cell_w: cell_w.max(32),
            cell_h: cell_h.max(32),
        }
    }

    fn background(&self) -> ImageBuffer {
        ImageBuffer::new(self.cols * self.cell_w, self.rows * self.cell_h, [18, 21, 28, 255])
    }

    fn cell(&self, scene: &Scene, fr: &EvaluatedFrame, pose: usize, bounds: &Aabb) -> Cell {
        let frame_has_cam = (Vec3::from_array(fr.camera_pos) - Vec3::from_array(fr.camera_target)).length_sq() > 1e-10;
        let view = if !scene.cameras.is_empty() || frame_has_cam {
            StudioView::Camera
        } else {
            StudioView::Iso
        };
        let aspect = self.cell_w as f64 / self.cell_h as f64;
        let (cam, _) = build_view_camera(scene, fr, view, bounds, aspect, Some(*bounds));
        Cell {
            pose,
            time: fr.frame,
            view,
            cam,
        }
    }

    fn badge(&self, img: &mut ImageBuffer, time: f64) {
        // Crisp frame badge in top-left corner
        let f_num = time.round() as i64;
        let badge = format!("F{}", f_num);
        let scale = if self.cell_w >= 480 { 2 } else { 1 };
        img.draw_badge(
            6,
            6,
            &badge,
            [244, 247, 252, 255],
            [14, 18, 26, 215],
            [84, 98, 124, 230],
            scale,
        );
    }

    fn place(&self, sheet: &mut ImageBuffer, slot: usize, img: &ImageBuffer) {
        let cx = slot as u32 % self.cols;
        let cy = slot as u32 / self.cols;
        sheet.blit(img, cx * self.cell_w, cy * self.cell_h);
    }

    fn separators(&self, sheet: &mut ImageBuffer) {
        let Self {
            cols,
            rows,
            cell_w,
            cell_h,
        } = *self;
        let total_w = cols * cell_w;
        let total_h = rows * cell_h;
        // Draw crisp cell separators
        let border = [52, 60, 76, 255];
        for c in 1..cols {
            sheet.draw_rect((c * cell_w) as i32 - 1, 0, 2, total_h, border, true);
        }
        for r in 1..rows {
            sheet.draw_rect(0, (r * cell_h) as i32 - 1, total_w, 2, border, true);
        }
        sheet.draw_rect(0, 0, total_w, total_h, border, false);
    }

    fn draw(
        &self,
        scene: &Scene,
        frames: &[EvaluatedFrame],
        views: &[Cell],
        global_aabb: Aabb,
        show_trails: bool,
        samples: StudioSamples,
    ) -> ImageBuffer {
        let (cell_w, cell_h) = (self.cell_w, self.cell_h);
        let global_diag = global_aabb.diagonal().max(0.5);
        // Precompute motion trajectories for every moving visible object across all input frames
        let mut trails: Vec<(Vec<Vec3>, [u8; 3])> = Vec::new();
        if show_trails && frames.len() >= 2 {
            const PALETTE: [[u8; 3]; 8] = [
                [56, 224, 248],  // electric cyan
                [255, 184, 56],  // warm amber
                [255, 96, 136],  // coral rose
                [114, 236, 128], // mint lime
                [182, 134, 255], // vivid violet
                [255, 136, 72],  // tangerine
                [92, 176, 255],  // sky azure
                [244, 232, 92],  // lemon yellow
            ];
            // Scene objects already iterate in sorted id order.
            let mut pts = Vec::with_capacity(frames.len());
            let mut bounds: Vec<_> = frames.iter().map(ordered_bounds).collect();
            for (id, obj) in &scene.objects {
                if !obj.visible {
                    continue;
                }
                pts.clear();
                pts.extend(
                    frames
                        .iter()
                        .zip(&mut bounds)
                        .filter_map(|(fr, next)| object_center_at(scene, fr, id, next(id))),
                );
                if pts.len() == frames.len() {
                    let mut total_dist = 0.0f64;
                    for w in pts.windows(2) {
                        total_dist += (w[1] - w[0]).length();
                    }
                    if total_dist > (global_diag * 0.004).max(1e-3) {
                        trails.push((std::mem::take(&mut pts), PALETTE[trails.len() % PALETTE.len()]));
                    }
                }
            }
        }

        // One set of triangles suffices for camera-only animation. Reuse a
        // shaded image only when the camera and shadow-caster bounds also agree.
        // Both are scoped to this sheet, before trails and per-frame labels.
        let first = &frames[views[0].pose];
        let fixed_pose = views.len() > 1
            && (frames.len() == 1
                || views[1..].iter().all(|v| {
                    let fr = &frames[v.pose];
                    fr.object_world == first.object_world && fr.bone_world == first.bone_world
                }));
        let shared = fixed_pose.then(|| render_tris(scene, first));
        let partial = if fixed_pose {
            None
        } else {
            FrameBatch::prepare(scene, views.iter().map(|v| &frames[v.pose]))
        };
        let same_supports = fixed_pose
            && (frames.len() == 1
                || views[1..]
                    .iter()
                    .all(|v| frames[v.pose].object_aabb == first.object_aabb));
        let hold = same_supports
            && views[1..]
                .iter()
                .all(|v| v.view == views[0].view && v.cam == views[0].cam);
        // Charge a shared pose only for its projections. For a partial
        // batch a changed triangle count may still require a full fallback.
        let batch = if hold {
            concurrent_views(0, 0, cell_w, cell_h)
        } else if let Some((tris, _, _)) = &shared {
            concurrent_views(0, tris.len(), cell_w, cell_h)
        } else {
            let faces = scene
                .objects
                .values()
                .filter(|o| o.visible)
                .filter_map(|o| scene.meshes.get(&o.mesh_id))
                .fold(0usize, |n, m| n.saturating_add(m.indices.len()));
            concurrent_views(faces, faces, cell_w, cell_h)
        };
        let mut resources = StudioResources::with_samples(samples);
        if !hold && views.len() >= 3 {
            resources.prepare(cell_w, cell_h);
            resources.views = views.len().min(batch);
        }
        let shared_contact = OnceLock::new();
        let cache = partial
            .as_ref()
            .filter(|_| views[1..].iter().all(|v| v.cam == views[0].cam))
            .map(|parts| ProjectionCache::prepare(parts, scene, &views[0].cam, cell_w, cell_h, &resources));
        let render = |slot: usize| {
            let Cell { pose: i, view, cam, .. } = views[slot];
            let fr = &frames[i];
            let owned;
            let (tris, materials) = if let Some((t, m, _)) = &shared {
                (Triangles::borrowed(t), m.as_slice())
            } else if let Some(parts) = &partial {
                parts.geometry(slot)
            } else {
                // Parallel poses can already fill the pool. In that case
                // append each object directly to the final triangle array.
                let concurrent = batch.min(views.len() - slot / batch * batch);
                owned = crate::bvh::render_pose_tris(scene, fr, concurrent < rayon::current_num_threads());
                (Triangles::borrowed(&owned.0), owned.1.as_slice())
            };
            let opts = StudioOptions {
                width: cell_w,
                height: cell_h,
                view,
                wireframe: false,
                show_axes: false,
                show_labels: false,
                ssao: true,
            };
            let contact = OnceLock::new();
            render_single_view(
                scene,
                fr,
                &tris,
                cache.as_ref(),
                materials,
                &global_aabb,
                &cam,
                "",
                &opts,
                &resources,
                if same_supports { &shared_contact } else { &contact },
            )
        };
        let still = hold.then(|| render(0));
        let mut sheet = self.background();
        render_views(
            views.len(),
            batch,
            |cell_idx| {
                let Cell {
                    pose: frame_idx,
                    cam,
                    time,
                    ..
                } = views[cell_idx];
                let mut img = still.clone().unwrap_or_else(|| render(cell_idx));

                // Overlay motion trajectory polylines connecting centers across frames 0..=frame_idx
                if show_trails && frame_idx > 0 {
                    for (pts, rgb) in &trails {
                        let seg_count = frame_idx;
                        for s in 0..seg_count {
                            let p0 = pts[s];
                            let p1 = pts[s + 1];
                            if let (Some((x0, y0)), Some((x1, y1))) = (
                                cam.project_screen(p0, cell_w, cell_h),
                                cam.project_screen(p1, cell_w, cell_h),
                            ) {
                                let age = (s + 1) as f32 / seg_count as f32;
                                let alpha = (65.0 + 180.0 * age * age).round() as u8;
                                let radius = 0.8 + 0.9 * age;
                                img.draw_thick_line(x0, y0, x1, y1, radius, [rgb[0], rgb[1], rgb[2], alpha]);
                                if s + 1 < seg_count {
                                    img.draw_circle(x1, y1, 1.6, [rgb[0], rgb[1], rgb[2], alpha.saturating_sub(20)]);
                                }
                            }
                        }
                        // Highlight current position marker
                        if let Some((cx, cy)) = cam.project_screen(pts[frame_idx], cell_w, cell_h) {
                            img.draw_circle(cx, cy, 3.6, [12, 16, 24, 210]);
                            img.draw_circle(cx, cy, 2.4, [rgb[0], rgb[1], rgb[2], 255]);
                        }
                    }
                }

                self.badge(&mut img, time);

                img
            },
            |i, img| self.place(&mut sheet, i, img),
        );
        self.separators(&mut sheet);
        sheet
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_kernel::evaluate_frame;

    fn load(src: &str) -> Scene {
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(src, true).unwrap();
        session.scene
    }

    fn compare(scene: &Scene, samples: StudioSamples) {
        let start = scene.timeline.start_frame as f64;
        let span = scene.timeline.end_frame.saturating_sub(scene.timeline.start_frame) as f64;
        let frames: Vec<_> = (0..9)
            .map(|i| evaluate_frame(scene, start + span * (i as f64 / 8.)))
            .collect();
        for (a, b) in frames.iter().zip(sample_timeline_frames(scene, Some(9))) {
            assert_eq!(a.frame, b.frame);
            assert_eq!(a.camera_pos, b.camera_pos);
            assert_eq!(a.camera_target, b.camera_target);
            assert_eq!(a.camera_optics, b.camera_optics);
            assert_eq!(a.object_world, b.object_world);
            assert_eq!(a.bone_world, b.bone_world);
            assert_eq!(a.object_aabb, b.object_aabb);
            assert_eq!(a.scene_aabb, b.scene_aabb);
        }
        let reference = render_filmstrip_sampled(scene, &frames, 3, 3, 95, 61, true, samples);
        let fast = render_timeline_filmstrip(scene, 95, 61, samples);
        assert!(fast.rgba == reference.rgba, "different cells, trails or frame labels");
    }

    #[test]
    fn ordered_boxes_keep_ids_across_missing_and_hidden_objects() {
        let mut fr = EvaluatedFrame::default();
        for (i, key) in ["aa", "bb", "dd", "ee", "gg"].iter().enumerate() {
            let p = Vec3::new(i as f64, 0., 0.);
            fr.object_aabb.insert(key.to_string(), Aabb { min: p, max: p });
        }
        let mut next = ordered_bounds(&fr);
        for id in ["a", "bb", "c", "ee", "f", "gg", "hh"] {
            assert_eq!(next(id), fr.object_aabb.get(id));
        }
    }

    #[test]
    fn timeline_sampling_keeps_endpoints_without_expanding_the_clip() {
        let mut scene = load("a=box(.8,.2,.2)\ncam(\"c\",pos=(2,-3,1),target=(0,0,0))");
        scene.timeline.start_frame = 13;
        for end in [0, 13, 16, u32::MAX] {
            scene.timeline.end_frame = end;
            let t = scene.timeline;
            assert_eq!(t.sample_times(0).collect::<Vec<_>>(), [13.]);
            assert_eq!(t.sample_times(1).collect::<Vec<_>>(), [13.]);
            let times = t.sample_times(9).collect::<Vec<_>>();
            assert_eq!(times.len(), 9);
            assert_eq!(times[0], 13.);
            assert_eq!(times[8], end.max(13) as f64);
            if end < 100 {
                let all = sample_timeline_frames(&scene, None);
                assert_eq!(all.len(), t.frame_count() as usize);
                for (i, f) in all.iter().enumerate() {
                    assert_eq!(f.frame, (13 + i) as f64);
                }
            }
            compare(&scene, StudioSamples::One);
        }
        scene.timeline.start_frame = 0;
        assert_eq!(scene.timeline.sample_times(9).nth(4), Some(2147483647.5));
        compare(&scene, StudioSamples::Four);
    }

    #[test]
    fn timeline_roll_pan_pose_and_trails_match_independent_solutions() {
        for motion in [
            "",
            "orbit_cam(\"c\",target=(0,0,0),0..13,deg=80,elev=22,radius=3.4)",
            "anim_cam(\"c\",0..13,lens=(30,68),focus=(2,4),fstop=(1,3))",
            "anim(a,0..13,move=(1,0,.1),ease=\"linear\")",
            "anim(a,0..13,move=(1,0,.1))\nlook_at(b,a)",
            "child=sphere(.14)|move(.5,0,.3)|parent(a)\nanim(a,0..13,move=(1,0,.1))",
            "rig(\"r\") { bone(\"k\") }\ns=cube(.2)|move(0,0,.8)|skin(\"r\")\npose(\"r\",\"k\",0..13,to=(0,80,0))",
        ] {
            let mut scene = load(&format!("timeline(fps=24,frames=13)\na=box(.5,.8,.3)\nb=cube(.3)|move(-.5,0,.2)\ncam(\"c\",pos=(0,-3,0),target=(0,0,0))\n{motion}"));
            scene.timeline.start_frame = 2;
            scene.cameras[0].up_keys = [(2., [0., 0., 1.]), (13., [1., 0., 0.])]
                .map(|(frame, value)| neoblender_ir::Keyframe {
                    frame,
                    value,
                    easing: Default::default(),
                })
                .to_vec();
            compare(&scene, StudioSamples::Four);
            scene.timeline.end_frame = 1;
            compare(&scene, StudioSamples::One);
        }
    }
}
