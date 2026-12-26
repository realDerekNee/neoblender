//! Frame-specific, deterministic ID / depth buffers for composition advice.
//! Keep this independent of shading, ray backends and devices.
use neoblender_ir::{
    AnimChannel, CameraSuggestion, CompositionReport, EvaluatedFrame, ExposedEdge, Mat4, MeshPose, Occluder, Scene,
    SubjectVisibility, Vec3,
};
use std::collections::BTreeMap;

const MAX_LABELS: usize = 24;
const MASK: usize = 384;
const EMPTY: usize = usize::MAX;

struct Part<'a> {
    id: &'a str,
    points: Vec<Vec3>,
    faces: &'a [[u32; 3]],
    groups: Vec<usize>,
    opaque: bool,
    cover: bool,
}

struct Stage<'a> {
    parts: Vec<Part<'a>>,
    labels: Vec<String>,
    aspect: f64,
    near: f64,
    focal: f64,
    target: Vec3,
}

/// Estimate occlusion and exposed scenery for the active camera at a still
/// frame without running the contact graph or temporal scan.
pub fn review_composition(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> Option<CompositionReport> {
    let mut cam = scene.active_camera();
    let mut result = CompositionReport {
        frame: frame.frame,
        camera_id: cam.id.clone(),
        ..CompositionReport::default()
    };
    frame.camera_optics.apply(&mut cam);
    let eye = Vec3::from_array(frame.camera_pos);
    let target = Vec3::from_array(frame.camera_target);
    let distance = (eye - target).length();
    let aspect = if aspect.is_finite() && aspect > 0. {
        aspect
    } else {
        16. / 9.
    };
    // Match the path tracer at extreme aspect ratios and focal lengths.
    let fov = cam.fov_y_rad(aspect).clamp(0.01, 3.);
    let mut stage = Stage {
        parts: Vec::new(),
        labels: Vec::new(),
        aspect,
        near: super::meters(scene.units, 0.00001),
        focal: 0.5 / ((0.5 * fov).tan() * aspect),
        target,
    };
    let mut truncated = false;
    let mut complexity = 0usize;
    let mut vertices = 0usize;
    for (id, obj) in &scene.objects {
        let has = |name: &str| obj.tags.iter().any(|s| s == name);
        let owner = obj.tags.iter().find_map(|s| s.strip_prefix("part_of:")).unwrap_or(id);
        let mut groups = Vec::new();
        for tag in &obj.tags {
            let label = if tag == "must_see" {
                owner
            } else if let Some(label) = tag.strip_prefix("must_see:") {
                label.trim()
            } else {
                continue;
            };
            let label = if label.is_empty() { owner } else { label };
            let group = stage
                .labels
                .iter()
                .position(|s| s == label)
                .unwrap_or(stage.labels.len());
            if group >= MAX_LABELS {
                truncated = true;
                continue;
            }
            if group == stage.labels.len() {
                stage.labels.push(label.to_owned());
            }
            if !groups.contains(&group) {
                groups.push(group);
            }
        }
        if !obj.visible || !scene.visibility(id).camera {
            continue;
        }
        let Some(mesh) = scene.meshes.get(&obj.mesh_id).filter(|m| !m.indices.is_empty()) else {
            continue;
        };
        let mat = scene.materials.get(&obj.material_id);
        if mat.is_none() {
            result.missing_material.push(id.clone());
        } else if obj.material_id == "studio_clay" && !has("clay_ok") {
            result.default_clay.push(id.clone());
        }
        if mat.is_some_and(|m| m.alpha <= 0.) {
            continue;
        }
        // Authors also use backdrop to omit props and foliage from auto
        // framing. Only assume a set boundary for a substantial sheet.
        // cover explicitly opts in even for a curved or uneven surface.
        let sheet = frame.object_aabb.get(id).is_some_and(|b| {
            let d = b.max - b.min;
            let span = d.x.min(d.y);
            let ground = span > distance * 0.65 && d.z < 0.12 * span && b.max.z < eye.z;
            let mut axes = d.to_array();
            axes.sort_by(f64::total_cmp);
            ground || (has("backdrop") && axes[1] > distance * 0.20 && axes[0] < axes[1] * 0.20)
        });
        let cover = !has("edge_ok")
            && (has("cover")
                || (!["tree", "shrub", "grove", "ridge", "path", "road", "curb"]
                    .iter()
                    .any(|s| has(s))
                    && (has("floor")
                        || obj.collection == "shot"
                        || sheet
                        || id
                            .split(['_', '-'])
                            .any(|word| matches!(word, "background" | "backdrop" | "floor" | "ground")))));
        vertices = vertices.saturating_add(mesh.positions.len());
        complexity = complexity
            .saturating_add(mesh.positions.len())
            .saturating_add(mesh.indices.len());
        stage.parts.push(Part {
            id,
            points: vec![],
            faces: &mesh.indices,
            groups,
            cover,
            opaque: mat.is_none_or(|m| m.alpha >= 0.5 && m.transmission < 0.5),
        });
    }
    if stage.labels.is_empty() && !stage.parts.iter().any(|p| p.cover) {
        return (!result.default_clay.is_empty() || !result.missing_material.is_empty()).then_some(result);
    }
    if truncated {
        result
            .notes
            .push(format!("Only the first {MAX_LABELS} must_see labels were sampled."));
    }
    // A posed vertex needs a new world-space position. Face indices
    // stay borrowed. Preserve the old allocation ceiling independently
    // of the one-view traversal budget for densely triangulated scenes.
    if vertices > 3_000_000
        || complexity > 6_000_000
        || distance <= stage.near
        || !stage.focal.is_finite()
        || stage.focal <= 0.
    {
        result
            .notes
            .push("Composition masks skipped (large mesh or invalid camera).".into());
        return Some(result);
    }
    for part in &mut stage.parts {
        let obj = &scene.objects[part.id];
        let mesh = &scene.meshes[&obj.mesh_id];
        part.points = MeshPose::at_frame(scene, frame, obj, mesh).vertices().collect();
    }
    let Some(sample) = stage.sample(eye, Vec3::from_array(cam.up_at(frame.frame)), MASK) else {
        result
            .notes
            .push("Composition masks skipped (excessive overdraw).".into());
        return Some(result);
    };
    result.sample_size = sample.size;
    if !stage.labels.is_empty() {
        if stage.parts.iter().any(|p| !p.opaque) {
            result
                .notes
                .push("Geometric estimate only. High transmission or low alpha does not block the mask.".into());
        }
        if sample
            .subjects
            .iter()
            .any(|s| s.clipped || s.visible_fraction < 0.85 || s.visible_pixels < 24)
            || !sample.edges.is_empty()
        {
            // Legacy main position tracks apply even to a newly inserted
            // active camera. An appended still would be silently overridden.
            if scene.animations.iter().any(|track| {
                track.target_id == "main" && matches!(track.channel, AnimChannel::CameraPos | AnimChannel::CameraTarget)
            }) {
                result
                    .notes
                    .push("The main camera track overrides a still. Adjust its path and recheck key frames.".into());
            } else if complexity <= 1_200_000 {
                result.camera = stage.suggest(scene, eye, &sample);
                if result.camera.is_none() {
                    result.notes.push(
                        "No verified better nearby view. Move occluders or separate the subjects, then check again."
                            .into(),
                    );
                }
            } else {
                result.notes.push("Large scene. Nearby camera search skipped.".into());
            }
        }
    }
    result.edges = sample.edges;
    result.subjects = sample.subjects;
    (!result.subjects.is_empty()
        || !result.edges.is_empty()
        || !result.missing_material.is_empty()
        || !result.default_clay.is_empty()
        || !result.notes.is_empty())
    .then_some(result)
}

struct Sample {
    size: [usize; 2],
    subjects: Vec<SubjectVisibility>,
    edges: Vec<ExposedEdge>,
}

impl Sample {
    fn score(&self) -> f64 {
        // Reward the worst label first. A few uncovered pixels cannot earn
        // the same score as a legible, uncut silhouette.
        let mut worst = 1f64;
        let mut sum = 0.;
        for s in &self.subjects {
            let area = s.visible_pixels as f64 / (self.size[0] * self.size[1]) as f64;
            let value = s.visible_fraction * (area / 0.0004).sqrt().min(1.) - if s.clipped { 0.6 } else { 0. };
            worst = worst.min(value);
            sum += value;
        }
        worst + sum / self.subjects.len() as f64 - 0.15 * self.edges.len().min(2) as f64
    }

    fn improves(&self, original: &Self) -> bool {
        // A pullback can improve the percentage by shrinking the very
        // detail we want to show. Accept that trade only to rescue a crop.
        let rescuing_crop = original.subjects.iter().any(|s| s.clipped);
        self.score() > original.score() + 0.025
            && self.edges.len() <= original.edges.len()
            && self.subjects.iter().zip(&original.subjects).all(|(s, prev)| {
                (!s.clipped || prev.clipped)
                    && s.visible_fraction + 0.07 >= prev.visible_fraction
                    && s.visible_pixels >= (prev.visible_pixels / 2).min(if rescuing_crop { 48 } else { usize::MAX })
            })
    }
}

impl Stage<'_> {
    fn suggest(&self, scene: &Scene, eye: Vec3, original: &Sample) -> Option<CameraSuggestion> {
        let offset = eye - self.target;
        let right = if offset.x.hypot(offset.y) < 1e-8 {
            Vec3::X
        } else {
            Vec3::Z.cross(offset).normalized()
        };
        let lift = offset.normalized().cross(right);
        let mut choices = vec![];
        // A small local orbit plus two pullbacks. Re-sample finalists at
        // the original mask size before offering a runnable still camera.
        for (side, rise, scale) in [
            (0., 0., 1.18),
            (0., 0., 1.32),
            (0., 0., 1.5),
            (-0.22, 0., 1.),
            (0.22, 0., 1.),
            (0., 0.25, 1.),
            (0., -0.16, 1.),
            (0.48, 0.1, 1.),
            (-0.48, 0.1, 1.),
            (0.85, 0.22, 1.1),
            (-0.85, 0.22, 1.1),
            (0., 0.6, 1.15),
            (0.4, 0.4, 1.32),
            (-0.4, 0.4, 1.32),
        ] {
            let pos = self.target
                + (offset.normalized() + right * side + lift * rise).normalized() * (offset.length() * scale);
            if offset.z >= 0. && pos.z < self.target.z {
                continue;
            }
            if let Some(probe) = self.sample(pos, Vec3::Z, MASK / 2) {
                let drift = (pos - eye).length() / offset.length();
                choices.push((probe.score() - drift * 0.09, pos));
            }
        }
        choices.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, pos) in choices.into_iter().take(3) {
            let Some(probe) = self.sample(pos, Vec3::Z, MASK) else {
                continue;
            };
            if !probe.improves(original) {
                continue;
            }
            let mut n = 1;
            while scene.cameras.iter().any(|c| c.id == format!("sightline{n}"))
                || scene.animations.iter().any(|t| t.target_id == format!("sightline{n}"))
            {
                n += 1;
            }
            let tuple = |v: Vec3| format!("({},{},{})", v.x, v.y, v.z);
            return Some(CameraSuggestion {
                command: format!(
                    "cam(\"sightline{n}\", pos={}, target={}, lens={})",
                    tuple(pos),
                    tuple(self.target),
                    self.focal * 36.
                ),
                predicted: probe.subjects,
            });
        }
        None
    }
}

struct Masks {
    w: usize,
    h: usize,
    depth: Vec<f32>,
    ids: Vec<usize>,
    layers: Vec<Vec<f32>>,
    budget: usize,
}

impl Stage<'_> {
    fn sample(&self, eye: Vec3, up: Vec3, long: usize) -> Option<Sample> {
        let w = (long as f64 * self.aspect.min(1.)).round().max(1.) as usize;
        let h = (long as f64 / self.aspect.max(1.)).round().max(1.) as usize;
        let forward = (self.target - eye).normalized();
        let up = if up.length_sq() > 1e-8 {
            up.normalized()
        } else {
            Vec3::Z
        };
        let up = if forward.dot(up).abs() > 0.999 && forward.y.abs() >= 0.9 {
            Vec3::X
        } else {
            up
        };
        let view = Mat4::look_at(eye, self.target, up);
        let mut masks = Masks {
            w,
            h,
            depth: vec![0.; w * h],
            ids: vec![EMPTY; w * h],
            layers: vec![vec![0.; w * h]; self.labels.len()],
            budget: long * long * 320,
        };
        let mut subjects: Vec<_> = self
            .labels
            .iter()
            .map(|label| SubjectVisibility {
                label: label.clone(),
                ..Default::default()
            })
            .collect();
        let project = |p: Vec3| {
            let z = -1. / p.z;
            Vec3::new(
                w as f64 * (0.5 + self.focal * p.x * z),
                h as f64 * (0.5 - self.focal * self.aspect * p.y * z),
                z,
            )
        };
        let mut pts = Vec::new();
        for (i, part) in self.parts.iter().enumerate() {
            if !part.opaque && part.groups.is_empty() {
                continue;
            }
            pts.clear();
            pts.extend(part.points.iter().map(|p| view.transform_point(*p)));
            for &[a, b, c] in part.faces {
                let (Some(&a), Some(&b), Some(&c)) = (pts.get(a as usize), pts.get(b as usize), pts.get(c as usize))
                else {
                    continue;
                };
                let mut poly = [Vec3::ZERO; 4];
                let mut n = 0;
                // Clip to positive depth before projecting. Dropping triangles
                // that straddle the eye would punch holes in nearby walls.
                let mut previous = c;
                for p in [a, b, c] {
                    if (p.z <= -self.near) != (previous.z <= -self.near) {
                        let mut q = previous.lerp(p, (-self.near - previous.z) / (p.z - previous.z));
                        q.z = -self.near;
                        poly[n] = project(q);
                        n += 1;
                    }
                    previous = p;
                    if p.z > -self.near {
                        for &g in &part.groups {
                            subjects[g].clipped = true;
                            subjects[g].behind_camera = true;
                        }
                        continue;
                    }
                    let v = project(p);
                    if v.x < 0. || v.x > w as f64 || v.y < 0. || v.y > h as f64 {
                        for &g in &part.groups {
                            subjects[g].clipped = true;
                        }
                    }
                    poly[n] = v;
                    n += 1;
                }
                for j in 2..n {
                    masks.triangle(i, part, [poly[0], poly[j - 1], poly[j]])?;
                }
            }
        }
        for (s, layer) in subjects.iter_mut().zip(&masks.layers) {
            let mut blocked = BTreeMap::new();
            for (pixel, &z) in layer.iter().enumerate() {
                if z <= 0. {
                    continue;
                }
                s.projected_pixels += 1;
                if masks.depth[pixel] <= z {
                    s.visible_pixels += 1;
                } else {
                    *blocked.entry(self.parts[masks.ids[pixel]].id).or_insert(0usize) += 1;
                }
            }
            let area = s.projected_pixels.max(1) as f64;
            s.visible_fraction = s.visible_pixels as f64 / area;
            s.blockers = blocked
                .into_iter()
                .map(|(id, pixels)| Occluder {
                    id: id.into(),
                    pixels,
                    fraction: pixels as f64 / area,
                })
                .collect();
            s.blockers.sort_by_key(|b| std::cmp::Reverse(b.pixels));
            s.blockers.truncate(5);
        }
        let edges = masks.edges(&self.parts);
        Some(Sample {
            size: [w, h],
            subjects,
            edges,
        })
    }
}

impl Masks {
    fn triangle(&mut self, id: usize, part: &Part<'_>, [a, b, c]: [Vec3; 3]) -> Option<()> {
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let x0 = lo.x.floor() as usize;
        let x1 = (hi.x.ceil() as usize).min(self.w);
        let y0 = lo.y.floor() as usize;
        let y1 = (hi.y.ceil() as usize).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return Some(());
        }
        let ab = b - a;
        let ac = c - a;
        let det = ab.x * ac.y - ab.y * ac.x;
        if det.abs() < 1e-12 || !det.is_finite() {
            return Some(());
        }
        // Near-eye triangles can cover the entire viewport with their
        // bounding boxes even when they are diagonal slivers outside it.
        // Charge the row traversal and the spans actually tested. Keep
        // barycentrics as the inclusion test (including shared edges).
        self.budget = self.budget.checked_sub(y1 - y0)?;
        for y in y0..y1 {
            let py = y as f64 + 0.5;
            let dy = py - a.y;
            let (mut begin, mut end) = (x0, x1);
            if x1 - x0 > 12 {
                let mut left = f64::INFINITY;
                let mut right = f64::NEG_INFINITY;
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    if p.y == q.y || py < p.y.min(q.y) || py > p.y.max(q.y) {
                        continue;
                    }
                    let x = p.x + (q.x - p.x) * ((py - p.y) / (q.y - p.y));
                    left = left.min(x);
                    right = right.max(x);
                }
                if left > right {
                    continue;
                }
                begin = begin.max((left - 1.).floor() as usize);
                end = end.min((right + 1.).ceil() as usize);
                if begin >= end {
                    continue;
                }
            }
            self.budget = self.budget.checked_sub(end - begin)?;
            for x in begin..end {
                let dx = x as f64 + 0.5 - a.x;
                let u = (dx * ac.y - dy * ac.x) / det;
                let v = (dy * ab.x - dx * ab.y) / det;
                if u < -1e-9 || v < -1e-9 || u + v > 1.000000001 {
                    continue;
                }
                let z = (a.z + ab.z * u + ac.z * v) as f32;
                let pixel = y * self.w + x;
                if part.opaque && z > self.depth[pixel] {
                    self.depth[pixel] = z;
                    self.ids[pixel] = id;
                }
                for &g in &part.groups {
                    self.layers[g][pixel] = self.layers[g][pixel].max(z);
                }
            }
        }
        Some(())
    }

    fn edges(&self, parts: &[Part<'_>]) -> Vec<ExposedEdge> {
        let mut borders: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
        for y in 1..self.h.saturating_sub(1) {
            for x in 1..self.w.saturating_sub(1) {
                let p = y * self.w + x;
                let id = self.ids[p];
                if id != EMPTY
                    && parts[id].cover
                    && [p - 1, p + 1, p - self.w, p + self.w]
                        .iter()
                        .any(|&q| self.ids[q] == EMPTY)
                {
                    borders.entry(id).or_insert((x, y, 0)).2 += 1;
                }
            }
        }
        borders
            .into_iter()
            .filter(|(_, (_, _, n))| *n >= self.w.max(self.h) / 32)
            .map(|(i, (x, y, pixels))| ExposedEdge {
                id: parts[i].id.to_owned(),
                at: [(x as f64 + 0.5) / self.w as f64, (y as f64 + 0.5) / self.h as f64],
                pixels,
            })
            .collect()
    }
}
