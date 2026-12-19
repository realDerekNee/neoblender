use crate::bvh::MeshBvh;
use crate::kinematics::evaluate_frame;
use neoblender_ir::{
    Aabb, CameraFramingReport, ContactPair, ContactRelation, EvaluatedFrame, LintReport, Mat4, PartLint, Scene,
    TemporalIssue, TriMesh, Units, Vec3,
};

/// Lint's tolerances are physical lengths; this converts meters into the scene's `units()`.
fn meters(units: Units, m: f64) -> f64 {
    m / units.to_meters_scale()
}

/// Run deterministic topology, assembly contact graph, camera framing, and temporal animation lint.
///
/// Every tolerance is a physical length (contact within 2.5 mm, near gaps up to 25 mm, ...) converted into the
/// scene's units, and reported lengths (`gap_m`, `depth_m`, `floating_gap_m`) are in meters. Framing is judged
/// for a picture of `aspect` (width / height) — the size the caller renders, e.g. 1280 x 720 -> 16 / 9.
pub fn analyze_scene_lint(scene: &Scene, check_temporal: bool, aspect: f64) -> LintReport {
    let f0 = evaluate_frame(scene, scene.timeline.start_frame as f64);
    let u = scene.units;
    let to_m = u.to_meters_scale();
    let mut report = LintReport {
        units: u,
        ..LintReport::default()
    };

    // 1. Per-part topology & ground checks
    let mut visible_ids: Vec<String> = Vec::new();
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
            continue;
        };
        let stats = mesh.topology_stats();
        let bb = f0.object_aabb.get(id).copied().unwrap_or_else(|| mesh.aabb());
        visible_ids.push(id.clone());
        report.parts.push(PartLint {
            id: id.clone(),
            stats,
            aabb_min: bb.min.to_array(),
            aabb_max: bb.max.to_array(),
            floating_gap_m: floating_gap(&bb, u).map(|g| g * to_m),
        });
    }

    // 2. Pairwise Assembly Contact Graph (skip pairs linked by parent-child or floor tags when exact contact)
    for i in 0..visible_ids.len() {
        for j in (i + 1)..visible_ids.len() {
            let ida = &visible_ids[i];
            let idb = &visible_ids[j];
            let (Some(bba), Some(bbb)) = (f0.object_aabb.get(ida), f0.object_aabb.get(idb)) else {
                continue;
            };
            let sd = bba.signed_distance(bbb);
            if sd > meters(u, 0.025) {
                continue; // Clearly disjoint; omit from compact contact graph
            }

            let relation = if sd < -meters(u, 0.002) {
                // Verify real mesh-level intersection using BVH overlap before flagging INTERSECTING!
                if meshes_actually_intersect(scene, &f0, ida, idb, meters(u, 0.002)) {
                    ContactRelation::Intersecting { depth_m: -sd * to_m }
                } else {
                    ContactRelation::Contact
                }
            } else if sd.abs() <= meters(u, 0.0025) {
                ContactRelation::Contact
            } else {
                ContactRelation::NearGap { gap_m: sd * to_m }
            };

            if !matches!(relation, ContactRelation::Disjoint) {
                report.contacts.push(ContactPair {
                    a: ida.clone(),
                    b: idb.clone(),
                    relation,
                });
            }
        }
    }

    // 2b. Ordinary-scene checks (after Rattle's `ordinary` scene checker, design only; see THIRD_PARTY_NOTICES.md):
    // flush, same-facing faces of two objects with different materials (the picture flickers between them), and a
    // camera inside a closed solid.
    for c in &report.contacts {
        if matches!(c.relation, ContactRelation::NearGap { .. }) {
            continue;
        }
        if let Some(area) = z_fight_area(scene, &f0, &c.a, &c.b, meters(u, 0.0001)) {
            let a2 = area * to_m * to_m;
            // Below 1 mm² it is a sliver along a seam, not a face that flickers.
            if a2 < 1e-6 {
                continue;
            }
            report.warnings.push(format!(
                "Z_FIGHT[{} ~ {}]: {:.1} mm2 of flush, same-facing faces with different materials (renders as speckle); offset one by ~0.2 mm or give both one material",
                c.a,
                c.b,
                a2 * 1e6
            ));
        }
    }
    if let Some(w) = camera_inside(scene, &f0) {
        report.warnings.push(w);
    }

    // 3. Camera Framing Analysis
    if !visible_ids.is_empty() {
        report.framing = Some(analyze_camera_framing(scene, &f0, aspect));
    }

    // 4. Temporal Animation Lint (scan sampled frames for mid-motion clipping, ground penetration, or leaving frame)
    if check_temporal && scene.timeline.is_animated() {
        let start = scene.timeline.start_frame as f64;
        let end = scene.timeline.end_frame as f64;
        let steps = 12usize;
        let initial_grounded: Vec<String> = visible_ids
            .iter()
            .filter(|id| {
                f0.object_aabb
                    .get(*id)
                    .map(|bb| bb.min.z >= -meters(u, 0.002) && bb.min.z <= meters(u, 0.02))
                    .unwrap_or(false)
            })
            .cloned()
            .collect();

        for s in 1..=steps {
            let fr = start + (end - start) * (s as f64 / steps as f64);
            let ev = evaluate_frame(scene, fr);

            for id in &initial_grounded {
                if let Some(bb) = ev.object_aabb.get(id) {
                    if bb.min.z < -meters(u, 0.015) {
                        report.temporal_issues.push(TemporalIssue {
                            frame: fr,
                            kind: "GROUND_PENETRATION".into(),
                            detail: format!(
                                "'{}' dips {:.3}{} below ground plane",
                                id,
                                -bb.min.z,
                                neoblender_ir::unit_suffix(u)
                            ),
                        });
                    }
                }
            }

            let framing = analyze_camera_framing(scene, &ev, aspect);
            if !framing.behind_camera.is_empty() {
                report.temporal_issues.push(TemporalIssue {
                    frame: fr,
                    kind: "OFF_CAMERA".into(),
                    detail: format!("objects behind camera: {:?}", framing.behind_camera),
                });
            }
        }
    }

    report
}

/// Bottom of a box slightly above the ground plane (2 mm to 5 cm, in the scene's `units`): a part that probably
/// should rest on it. The gap is returned in scene units.
pub fn floating_gap(bb: &Aabb, units: Units) -> Option<f64> {
    (bb.min.z > meters(units, 0.002) && bb.min.z < meters(units, 0.05)).then_some(bb.min.z)
}

/// `eps` (scene units): how deep a vertex must be inside the other mesh, or an edge across its face, to count.
/// Area (scene units squared) where `ida` and `idb` have flush, same-facing coplanar faces, when their materials
/// differ; `None` when there is none (or the materials are the same, which renders the same either way).
fn z_fight_area(scene: &Scene, frame: &EvaluatedFrame, ida: &str, idb: &str, tol: f64) -> Option<f64> {
    let (oa, ob) = (scene.objects.get(ida)?, scene.objects.get(idb)?);
    if oa.material_id == ob.material_id {
        return None;
    }
    let (ma, mb) = (scene.meshes.get(&oa.mesh_id)?, scene.meshes.get(&ob.mesh_id)?);
    let (wa, wb) = (frame.object_world.get(ida)?, frame.object_world.get(idb)?);
    let tma = ma.transformed(wa);
    let tmb = mb.transformed(wb);
    let bvh_a = MeshBvh::build(&tma);
    let bvh_b = MeshBvh::build(&tmb);
    let tri = |m: &TriMesh, t: usize| m.indices[t].map(|i| Vec3::from_array(m.positions[i as usize]));
    let mut area = 0.0;
    for (ta, tb) in bvh_a.overlapping_pairs(&bvh_b) {
        let (pa, pb) = (tri(&tma, ta), tri(&tmb, tb));
        let na = (pa[1] - pa[0]).cross(pa[2] - pa[0]);
        let nb = (pb[1] - pb[0]).cross(pb[2] - pb[0]);
        let (la, lb) = (na.length(), nb.length());
        if la < 1e-18 || lb < 1e-18 {
            continue;
        }
        let (na, nb) = (na / la, nb / lb);
        // Same facing (opposite = a box resting on a floor, harmless), same plane.
        if na.dot(nb) < 0.9999 || pb.iter().any(|q| na.dot(*q - pa[0]).abs() > tol) {
            continue;
        }
        area += coplanar_overlap(&pa, &pb, na);
    }
    (area > 0.0).then_some(area)
}

/// Overlap area of two coplanar triangles with unit normal `n` (Sutherland-Hodgman in the plane).
fn coplanar_overlap(a: &[Vec3; 3], b: &[Vec3; 3], n: Vec3) -> f64 {
    let ref_axis = if n.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let u = n.cross(ref_axis).normalized();
    let v = n.cross(u);
    let to2 = |p: Vec3| ((p - a[0]).dot(u), (p - a[0]).dot(v));
    let mut poly: Vec<(f64, f64)> = b.iter().map(|&p| to2(p)).collect();
    let mut clip: Vec<(f64, f64)> = a.iter().map(|&p| to2(p)).collect();
    let signed = |p: &[(f64, f64)]| {
        let mut s = 0.0;
        for i in 0..p.len() {
            let (x0, y0) = p[i];
            let (x1, y1) = p[(i + 1) % p.len()];
            s += x0 * y1 - x1 * y0;
        }
        0.5 * s
    };
    if signed(&clip) < 0.0 {
        clip.reverse();
    }
    if signed(&poly) < 0.0 {
        poly.reverse();
    }
    for i in 0..3 {
        let (e0, e1) = (clip[i], clip[(i + 1) % 3]);
        let inside = |p: (f64, f64)| (e1.0 - e0.0) * (p.1 - e0.1) - (e1.1 - e0.1) * (p.0 - e0.0) >= -1e-15;
        let mut out = Vec::with_capacity(poly.len() + 2);
        for k in 0..poly.len() {
            let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
            let (ip, iq) = (inside(p), inside(q));
            if ip {
                out.push(p);
            }
            if ip != iq {
                let dp = (e1.0 - e0.0) * (p.1 - e0.1) - (e1.1 - e0.1) * (p.0 - e0.0);
                let dq = (e1.0 - e0.0) * (q.1 - e0.1) - (e1.1 - e0.1) * (q.0 - e0.0);
                let t = dp / (dp - dq);
                out.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
            }
        }
        poly = out;
        if poly.len() < 3 {
            return 0.0;
        }
    }
    signed(&poly).abs()
}

/// A warning when the active camera's eye is inside a closed, outward-facing object (its winding number there is
/// about 1; an inward-facing room shell gives about -1 and passes).
fn camera_inside(scene: &Scene, frame: &EvaluatedFrame) -> Option<String> {
    let eye = Vec3::from_array(frame.camera_pos);
    for (id, bb) in &frame.object_aabb {
        if !(eye.x >= bb.min.x
            && eye.x <= bb.max.x
            && eye.y >= bb.min.y
            && eye.y <= bb.max.y
            && eye.z >= bb.min.z
            && eye.z <= bb.max.z)
        {
            continue;
        }
        let obj = scene.objects.get(id)?;
        if !obj.visible {
            continue;
        }
        let (Some(m), Some(w)) = (scene.meshes.get(&obj.mesh_id), frame.object_world.get(id)) else {
            continue;
        };
        if !m.topology_stats().watertight {
            continue;
        }
        if MeshBvh::winding_number(&m.transformed(w), eye) > 0.5 {
            return Some(format!(
                "CAMERA_INSIDE[{id}]: camera '{}' is inside '{id}' (the picture shows its inside or black); move the camera out or frame with cam(frame=...)",
                scene.active_camera().id
            ));
        }
    }
    None
}

fn meshes_actually_intersect(scene: &Scene, frame: &EvaluatedFrame, ida: &str, idb: &str, eps: f64) -> bool {
    let (Some(oa), Some(ob)) = (scene.objects.get(ida), scene.objects.get(idb)) else {
        return false;
    };
    let (Some(ma), Some(mb)) = (scene.meshes.get(&oa.mesh_id), scene.meshes.get(&ob.mesh_id)) else {
        return false;
    };
    let (Some(wa), Some(wb)) = (frame.object_world.get(ida), frame.object_world.get(idb)) else {
        return false;
    };
    let tma = ma.transformed(wa);
    let tmb = mb.transformed(wb);
    let bvh_a = MeshBvh::build(&tma);
    let bvh_b = MeshBvh::build(&tmb);
    let pairs = bvh_a.overlapping_pairs(&bvh_b);
    if pairs.is_empty() {
        return false;
    }
    let tri = |m: &TriMesh, t: usize| m.indices[t].map(|i| Vec3::from_array(m.positions[i as usize]));
    // Check if any vertex of overlapping triangles lies strictly inside the other mesh (by > eps, 2 mm)
    for &(ta, tb) in pairs.iter().take(64) {
        let [i0, i1, i2] = tma.indices[ta];
        let c = (Vec3::from_array(tma.positions[i0 as usize])
            + Vec3::from_array(tma.positions[i1 as usize])
            + Vec3::from_array(tma.positions[i2 as usize]))
            / 3.0;
        if bvh_b.closest_distance(&tmb, c) > eps && MeshBvh::winding_number(&tmb, c) > 0.65 {
            return true;
        }
        let [j0, j1, j2] = tmb.indices[tb];
        let cb = (Vec3::from_array(tmb.positions[j0 as usize])
            + Vec3::from_array(tmb.positions[j1 as usize])
            + Vec3::from_array(tmb.positions[j2 as usize]))
            / 3.0;
        if bvh_a.closest_distance(&tma, cb) > eps && MeshBvh::winding_number(&tma, cb) > 0.65 {
            return true;
        }
    }
    // A thin part piercing a slab (a table leg through the top) has no triangle centroid inside the other
    // mesh: look for an edge that passes through the interior of an overlapping triangle instead.
    pairs.iter().take(4096).any(|&(ta, tb)| {
        edge_pierces(tri(&tma, ta), tri(&tmb, tb), eps) || edge_pierces(tri(&tmb, tb), tri(&tma, ta), eps)
    })
}

/// Does an edge of triangle `t` cross the plane of triangle `u` by more than `eps` on both sides, at a point
/// inside `u` and more than `eps` from its edges? (Touching faces and edge contacts do not count.)
pub(crate) fn edge_pierces(t: [Vec3; 3], u: [Vec3; 3], eps: f64) -> bool {
    let n = (u[1] - u[0]).cross(u[2] - u[0]);
    let len = n.length();
    if len < 1e-12 {
        return false;
    }
    let n = n / len;
    [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].into_iter().any(|(p, q)| {
        let (dp, dq) = (n.dot(p - u[0]), n.dot(q - u[0]));
        if !((dp > eps && dq < -eps) || (dp < -eps && dq > eps)) {
            return false;
        }
        let x = p + (q - p) * (dp / (dp - dq));
        (0..3).all(|k| {
            let (a, b) = (u[k], u[(k + 1) % 3]);
            (b - a).cross(x - a).dot(n) > eps * (b - a).length()
        })
    })
}

/// Projected extent of a set of points: whether any is behind the camera, whether any is outside the frame (by
/// more than 2%), and the in-front points' NDC box clamped to the frame.
struct Projected {
    behind: bool,
    clip: bool,
    lo: [f64; 2],
    hi: [f64; 2],
}

fn project_points(vp: &Mat4, near: f64, points: impl Iterator<Item = Vec3>) -> Projected {
    let mut out = Projected {
        behind: false,
        clip: false,
        lo: [f64::INFINITY; 2],
        hi: [f64::NEG_INFINITY; 2],
    };
    for p in points {
        if let Some((ndc, w)) = vp.project_point(p) {
            if w <= near {
                out.behind = true;
            } else {
                if ndc.x.abs() > 1.02 || ndc.y.abs() > 1.02 {
                    out.clip = true;
                }
                for (k, c) in [ndc.x, ndc.y].into_iter().enumerate() {
                    out.lo[k] = out.lo[k].min(c.clamp(-1.0, 1.0));
                    out.hi[k] = out.hi[k].max(c.clamp(-1.0, 1.0));
                }
            }
        }
    }
    out
}

/// The object's vertices in world space at `frame`, for meshes that move rigidly (not skinned to a rig).
fn rigid_world_vertices<'a>(
    scene: &'a Scene,
    frame: &EvaluatedFrame,
    id: &str,
) -> Option<impl Iterator<Item = Vec3> + 'a> {
    let obj = scene.objects.get(id)?;
    let mesh = scene.meshes.get(&obj.mesh_id)?;
    let skinned = obj
        .rig_attach
        .as_ref()
        .is_some_and(|a| a.bone_name.is_none() && mesh.skin_joints.len() == mesh.positions.len());
    if skinned || mesh.positions.is_empty() {
        return None;
    }
    let world = *frame.object_world.get(id)?;
    Some(
        mesh.positions
            .iter()
            .map(move |p| world.transform_point(Vec3::from_array(*p))),
    )
}

/// Which objects the active camera clips or has behind it at `frame`, for a picture of `aspect` (width / height;
/// anything not positive and finite counts as 16 / 9).
pub fn analyze_camera_framing(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> CameraFramingReport {
    let cam = scene.active_camera();
    let eye = Vec3::from_array(frame.camera_pos);
    let target = Vec3::from_array(frame.camera_target);
    let up = Vec3::from_array(cam.up);
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        16.0 / 9.0
    };
    let near = meters(scene.units, 0.05);
    let view = Mat4::look_at(eye, target, up);
    let proj = Mat4::perspective(cam.fov_y_rad(aspect), aspect, near, meters(scene.units, 500.0));
    let vp = proj.mul(&view);

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut clipped = Vec::new();
    let mut behind = Vec::new();

    for (id, bb) in &frame.object_aabb {
        // Skip large studio backdrop/floor slabs from framing clip checks
        if let Some(obj) = scene.objects.get(id) {
            if obj.tags.iter().any(|t| t == "floor" || t == "backdrop")
                || id.contains("floor")
                || id.contains("ground")
                || id.contains("backdrop")
            {
                continue;
            }
        }
        // The box's corners reach past the object (a cylinder's box corners stick out ~40% beyond its rim, and a
        // rotated part's box is looser still): when they leave the frame, decide on the vertices themselves.
        let mut seen = project_points(&vp, near, aabb_corners(bb).into_iter());
        if seen.behind || seen.clip {
            if let Some(points) = rigid_world_vertices(scene, frame, id) {
                seen = project_points(&vp, near, points);
            }
        }
        min_x = min_x.min(seen.lo[0]);
        max_x = max_x.max(seen.hi[0]);
        min_y = min_y.min(seen.lo[1]);
        max_y = max_y.max(seen.hi[1]);
        if seen.behind {
            behind.push(id.clone());
        } else if seen.clip {
            clipped.push(id.clone());
        }
    }

    let cov_x = if max_x >= min_x {
        ((max_x - min_x) * 0.5).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cov_y = if max_y >= min_y {
        ((max_y - min_y) * 0.5).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let hint = if !behind.is_empty() || !clipped.is_empty() {
        Some("Use cam(..., frame=all, fill=0.72) to auto-fit all hero objects cleanly.".to_string())
    } else if cov_x < 0.15 && cov_y < 0.15 && !frame.object_aabb.is_empty() {
        Some("Subject covers <15% of frame; move camera closer or set frame=all.".to_string())
    } else {
        None
    };

    CameraFramingReport {
        camera_id: cam.id,
        aspect,
        coverage_x: cov_x,
        coverage_y: cov_y,
        clipped_objects: clipped,
        behind_camera: behind,
        hint,
    }
}

fn aabb_corners(bb: &Aabb) -> [Vec3; 8] {
    [
        Vec3::new(bb.min.x, bb.min.y, bb.min.z),
        Vec3::new(bb.max.x, bb.min.y, bb.min.z),
        Vec3::new(bb.min.x, bb.max.y, bb.min.z),
        Vec3::new(bb.max.x, bb.max.y, bb.min.z),
        Vec3::new(bb.min.x, bb.min.y, bb.max.z),
        Vec3::new(bb.max.x, bb.min.y, bb.max.z),
        Vec3::new(bb.min.x, bb.max.y, bb.max.z),
        Vec3::new(bb.max.x, bb.max.y, bb.max.z),
    ]
}

#[cfg(test)]
mod ordinary_scene_tests {
    use super::*;

    fn tri(p: [[f64; 3]; 3]) -> [Vec3; 3] {
        p.map(Vec3::from_array)
    }

    #[test]
    fn coplanar_overlap_of_identical_and_half_overlapping_triangles() {
        let a = tri([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let n = Vec3::new(0.0, 0.0, 1.0);
        assert!((coplanar_overlap(&a, &a, n) - 0.5).abs() < 1e-12);
        let b = tri([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 1.0, 0.0]]);
        // Overlap is the triangle (0.5,0)-(1,0)-(0.5,0.5): area 0.125.
        assert!((coplanar_overlap(&a, &b, n) - 0.125).abs() < 1e-12);
        let far = tri([[5.0, 5.0, 0.0], [6.0, 5.0, 0.0], [5.0, 6.0, 0.0]]);
        assert_eq!(coplanar_overlap(&a, &far, n), 0.0);
    }
}
