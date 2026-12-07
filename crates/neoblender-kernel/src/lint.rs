use crate::bvh::MeshBvh;
use crate::kinematics::evaluate_frame;
use neoblender_ir::{
    Aabb, CameraFramingReport, ContactPair, ContactRelation, EvaluatedFrame, LintReport, Mat4, PartLint, Scene,
    TemporalIssue, TriMesh, Vec3,
};

/// Run deterministic topology, assembly contact graph, camera framing, and temporal animation lint.
pub fn analyze_scene_lint(scene: &Scene, check_temporal: bool) -> LintReport {
    let f0 = evaluate_frame(scene, scene.timeline.start_frame as f64);
    let mut report = LintReport::default();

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
            floating_gap_m: floating_gap(&bb),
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
            if sd > 0.025 {
                continue; // Clearly disjoint; omit from compact contact graph
            }

            let relation = if sd < -0.002 {
                // Verify real mesh-level intersection using BVH overlap before flagging INTERSECTING!
                if meshes_actually_intersect(scene, &f0, ida, idb) {
                    ContactRelation::Intersecting { depth_m: -sd }
                } else {
                    ContactRelation::Contact
                }
            } else if sd.abs() <= 0.0025 {
                ContactRelation::Contact
            } else {
                ContactRelation::NearGap { gap_m: sd }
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

    // 3. Camera Framing Analysis
    if !visible_ids.is_empty() {
        report.framing = Some(analyze_camera_framing(scene, &f0));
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
                    .map(|bb| bb.min.z >= -0.002 && bb.min.z <= 0.02)
                    .unwrap_or(false)
            })
            .cloned()
            .collect();

        for s in 1..=steps {
            let fr = start + (end - start) * (s as f64 / steps as f64);
            let ev = evaluate_frame(scene, fr);

            for id in &initial_grounded {
                if let Some(bb) = ev.object_aabb.get(id) {
                    if bb.min.z < -0.015 {
                        report.temporal_issues.push(TemporalIssue {
                            frame: fr,
                            kind: "GROUND_PENETRATION".into(),
                            detail: format!("'{}' dips {:.3}m below ground plane", id, -bb.min.z),
                        });
                    }
                }
            }

            let framing = analyze_camera_framing(scene, &ev);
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

/// Bottom of a box slightly above the ground plane (0.002..0.05): a part that probably should rest on it.
pub fn floating_gap(bb: &Aabb) -> Option<f64> {
    (bb.min.z > 0.002 && bb.min.z < 0.05).then_some(bb.min.z)
}

fn meshes_actually_intersect(scene: &Scene, frame: &EvaluatedFrame, ida: &str, idb: &str) -> bool {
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
    // Check if any vertex of overlapping triangles lies strictly inside the other mesh (by > 2mm)
    for &(ta, tb) in pairs.iter().take(64) {
        let [i0, i1, i2] = tma.indices[ta];
        let c = (Vec3::from_array(tma.positions[i0 as usize])
            + Vec3::from_array(tma.positions[i1 as usize])
            + Vec3::from_array(tma.positions[i2 as usize]))
            / 3.0;
        if bvh_b.closest_distance(&tmb, c) > 0.002 && MeshBvh::winding_number(&tmb, c) > 0.65 {
            return true;
        }
        let [j0, j1, j2] = tmb.indices[tb];
        let cb = (Vec3::from_array(tmb.positions[j0 as usize])
            + Vec3::from_array(tmb.positions[j1 as usize])
            + Vec3::from_array(tmb.positions[j2 as usize]))
            / 3.0;
        if bvh_a.closest_distance(&tma, cb) > 0.002 && MeshBvh::winding_number(&tma, cb) > 0.65 {
            return true;
        }
    }
    // A thin part piercing a slab (a table leg through the top) has no triangle centroid inside the other
    // mesh: look for an edge that passes through the interior of an overlapping triangle instead.
    pairs.iter().take(4096).any(|&(ta, tb)| {
        edge_pierces(tri(&tma, ta), tri(&tmb, tb), 0.002) || edge_pierces(tri(&tmb, tb), tri(&tma, ta), 0.002)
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

pub fn analyze_camera_framing(scene: &Scene, frame: &EvaluatedFrame) -> CameraFramingReport {
    let cam = scene.active_camera();
    let eye = Vec3::from_array(frame.camera_pos);
    let target = Vec3::from_array(frame.camera_target);
    let up = Vec3::from_array(cam.up);
    let aspect = 16.0 / 9.0;
    let view = Mat4::look_at(eye, target, up);
    let proj = Mat4::perspective(cam.fov_y_rad(aspect), aspect, 0.05, 500.0);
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
        let mut any_behind = false;
        let mut any_clip = false;
        for corner in aabb_corners(bb) {
            if let Some((ndc, w)) = vp.project_point(corner) {
                if w <= 0.05 {
                    any_behind = true;
                } else {
                    if ndc.x.abs() > 1.02 || ndc.y.abs() > 1.02 {
                        any_clip = true;
                    }
                    min_x = min_x.min(ndc.x.clamp(-1.0, 1.0));
                    max_x = max_x.max(ndc.x.clamp(-1.0, 1.0));
                    min_y = min_y.min(ndc.y.clamp(-1.0, 1.0));
                    max_y = max_y.max(ndc.y.clamp(-1.0, 1.0));
                }
            }
        }
        if any_behind {
            behind.push(id.clone());
        } else if any_clip {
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
