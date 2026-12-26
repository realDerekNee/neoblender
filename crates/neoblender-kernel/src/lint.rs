mod visibility;
pub use visibility::review_composition;

use crate::bvh::MeshBvh;
use crate::kinematics::{evaluate_frame, evaluate_frame_measured};
use crate::measure::{triangle_closest_points, TriBounds};
use neoblender_ir::MeshPose;
use neoblender_ir::{
    Aabb, CameraFramingReport, ContactPair, ContactRelation, EvaluatedFrame, LintReport, Mat4, PartLint, Scene,
    TemporalIssue, TriMesh, Units, Vec3,
};
use std::cell::OnceCell;
use std::{collections::HashMap, rc::Rc};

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
    analyze_frame_lint(scene, &f0, check_temporal, aspect)
}

/// Check a specific pose for spatial issues. Temporal checks still span
/// the original timeline, independent of the requested still frame.
pub fn analyze_frame_lint(scene: &Scene, f0: &EvaluatedFrame, check_temporal: bool, aspect: f64) -> LintReport {
    analyze_frame_lint_measured(scene, f0, check_temporal, aspect, None)
}

/// Lint a frame using optional measurements of the same mesh versions.
/// Recompute deformed topology, contact tests, framing and animation checks every time.
pub fn analyze_frame_lint_measured(
    scene: &Scene,
    f0: &EvaluatedFrame,
    check_temporal: bool,
    aspect: f64,
    measured: Option<&neoblender_ir::SceneObservation>,
) -> LintReport {
    let u = scene.units;
    let to_m = u.to_meters_scale();
    let mut report = LintReport {
        units: u,
        ..LintReport::default()
    };

    // 1. Per-part topology & ground checks
    // Rigid instances share local topology. Deformation can collapse faces.
    let mut topology = HashMap::new();
    let mut bounds = Vec::new();
    let mut bounded = Vec::new();
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
            continue;
        };
        let pose = MeshPose::at_frame(scene, f0, obj, mesh);
        if let Some(a) = &obj.rig_attach {
            let rig = &a.rig_id;
            match &a.bone_name {
                Some(bone) if !f0.bone_world.contains_key(&(rig.clone(), bone.clone())) => {
                    report.warnings.push(format!(
                        "RIG[{id}]: missing bone '{rig}.{bone}', rigid attachment has no effect"
                    ));
                }
                None if !pose.skinned() => {
                    report
                        .warnings
                        .push(format!("RIG[{id}]: skin '{rig}' has no usable bones or vertex weights"));
                }
                _ => {}
            }
        }
        let (stats, oriented) = if pose.skinned() {
            pose.surface().topology_with_orientation()
        } else {
            topology
                .entry(obj.mesh_id.as_str())
                .or_insert_with(|| {
                    measured
                        .and_then(|m| m.rigid_topology(&obj.mesh_id, mesh))
                        .unwrap_or_else(|| mesh.topology_with_orientation())
                })
                .clone()
        };
        let bb = if let Some(&b) = f0.object_aabb.get(id) {
            bounds.push(b);
            bounded.push(Part {
                id,
                material: &obj.material_id,
                closed: stats.watertight,
                oriented,
                cuboid: oriented && !pose.skinned() && is_world_box(mesh, pose.object_world(), b),
                pose,
            });
            b
        } else {
            mesh.aabb()
        };
        report.parts.push(PartLint {
            id: id.clone(),
            stats,
            aabb_min: bb.min.to_array(),
            aabb_max: bb.max.to_array(),
            floating_gap_m: floating_gap(&bb, u).map(|g| g * to_m),
        });
    }

    for track in &scene.animations {
        let rig = &track.target_id;
        let bone = match &track.channel {
            neoblender_ir::AnimChannel::BoneRotDeg { bone } => bone,
            neoblender_ir::AnimChannel::IkTarget { tip_bone, .. } => tip_bone,
            _ => continue,
        };
        if !f0.bone_world.contains_key(&(rig.clone(), bone.clone())) {
            report
                .warnings
                .push(format!("RIG[{rig}.{bone}]: animation targets a missing bone"));
        }
    }

    // 2. AABB proximity proposes candidates. Mesh surfaces decide the gap.
    // As in Rattle's ordinary scene checker (design only, see THIRD_PARTY_NOTICES.md),
    // report same-facing flush surfaces of different materials.
    let deep = meters(u, 0.002);
    let touching = meters(u, 0.0025);
    let tol = meters(u, 0.0001);
    let mut budget = 32 << 20;
    let mut prepared = vec![None; bounded.len()];
    let reach = meters(u, 0.025);
    MeshBvh::nearby_boxes(&bounds, reach, |i, j, sd| {
        let (left, right) = (&bounded[i], &bounded[j]);
        let (ida, idb) = (left.id, right.id);
        let penetration = sd < -deep;
        let check_area = sd <= tol && left.material != right.material;
        let boxes = left.cuboid && right.cuboid;
        let mut gap = sd;
        let mut intersects = false;
        // A vertex attaining the lower bound against a box proves the
        // clearance. This is common for many parts resting on a slab.
        let exact = boxes
            || (sd >= 0.0
                && ((left.cuboid && right.reaches(bounds[i], sd, touching))
                    || (right.cuboid && left.reaches(bounds[j], sd, touching))));
        if penetration || check_area || !exact {
            let a = ContactMesh::prepare(left, &mut prepared[i], &mut budget);
            let b = ContactMesh::prepare(right, &mut prepared[j], &mut budget);
            let (crossing, area) = if penetration || check_area {
                check_pair(&a, &b, penetration, check_area, deep, tol)
            } else {
                (false, 0.0)
            };
            // A complete enclosure is distinct from a crossing. Report it
            // only when the surfaces are separated beyond contact tolerance.
            let inside = if penetration && area == 0.0 {
                if left.closed && a.may_enclose(&b) {
                    Some((idb, ida))
                } else if right.closed && b.may_enclose(&a) {
                    Some((ida, idb))
                } else {
                    None
                }
            } else {
                None
            };
            intersects = crossing;
            if inside.is_some() || (!crossing && !exact && area == 0.0) {
                let limit = if inside.is_some() { f64::INFINITY } else { reach };
                gap = a.clearance(&b, touching, limit, sd);
                if let Some((inner, outer)) = inside.filter(|_| gap > touching && gap.is_finite()) {
                    intersects = false;
                    report.warnings.push(format!(
                        "INSIDE[{inner} -> {outer}] sampled faces lie inside the solid with {:.4}{} surface clearance. Check that nesting is intentional.",
                        gap, neoblender_ir::unit_suffix(u)
                    ));
                }
                if gap > reach {
                    return;
                }
            }
            let a2 = area * to_m * to_m;
            // Below 1 mm² the contact is a sliver along a seam.
            if a2 >= 1e-6 {
                report.warnings.push(format!(
                    "Z_FIGHT[{} ~ {}]: {:.1} mm2 of flush, same-facing faces with different materials (renders as speckle); offset one by ~0.2 mm or give both one material",
                    ida,idb,a2 * 1e6
                ));
            }
        }
        let relation = if intersects {
            ContactRelation::Intersecting { depth_m: -sd * to_m }
        } else if gap <= touching {
            ContactRelation::Contact
        } else {
            ContactRelation::NearGap { gap_m: gap * to_m }
        };
        report.contacts.push(ContactPair {
            a: ida.to_owned(),
            b: idb.to_owned(),
            relation,
        });
    });
    if let Some(w) = camera_inside(scene, f0, &bounded, &bounds, &prepared) {
        report.warnings.push(w);
    }

    drop(prepared);

    // 3. Camera Framing Analysis
    if !report.parts.is_empty() {
        report.framing = Some(analyze_camera_framing(scene, f0, aspect));
    }

    report.composition = review_composition(scene, f0, aspect);

    // 4. Temporal Animation Lint (scan sampled frames for mid-motion clipping, ground penetration, or leaving frame)
    if check_temporal && scene.timeline.is_animated() {
        let start = scene.timeline.start_frame as f64;
        let end = scene.timeline.end_frame as f64;
        let steps = 12usize;
        // A still taken mid-motion does not redefine the initial ground
        // contact. Keep the same temporal scan for every selected frame.
        let initial = (f0.frame != start).then(|| evaluate_frame_measured(scene, start, measured));
        let start_pose = initial.as_ref().unwrap_or(f0);
        let initial_grounded: Vec<_> = start_pose
            .object_aabb
            .iter()
            .filter(|(_, bb)| bb.min.z >= -meters(u, 0.002) && bb.min.z <= meters(u, 0.02))
            .map(|(id, _)| id)
            .collect();

        let mut sampler = crate::FrameSampler::with_measurements(scene, measured);
        for s in 1..=steps {
            let fr = start + (end - start) * (s as f64 / steps as f64);
            let ev = if fr == f0.frame { f0 } else { sampler.sample(fr) };

            for &id in &initial_grounded {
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

            let behind = FramingProjection::new(scene, ev, aspect).behind(scene, ev);
            if !behind.is_empty() {
                report.temporal_issues.push(TemporalIssue {
                    frame: fr,
                    kind: "OFF_CAMERA".into(),
                    detail: format!("objects behind camera: {behind:?}"),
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

struct Part<'a> {
    id: &'a str,
    material: &'a str,
    pose: MeshPose<'a>,
    closed: bool,
    oriented: bool,
    cuboid: bool,
}

impl Part<'_> {
    fn reaches(&self, target: Aabb, lower: f64, touching: f64) -> bool {
        // Only referenced vertices prove anything. Limit the work here:
        // missing this fast path just delegates to the two-tree query.
        self.pose.source().indices.iter().take(8).flatten().any(|&i| {
            let p = self.pose.position(i as usize);
            crate::bvh::aabb_dist_sq(&target, p).sqrt() <= lower.max(touching)
        })
    }
}

/// For an oriented box with triangles on the six supporting planes
/// the AABB gap is exact whenever the two boxes are separated.
fn is_world_box(mesh: &TriMesh, world: &Mat4, bounds: Aabb) -> bool {
    if mesh.positions.len() != 8 || mesh.indices.len() != 12 {
        return false;
    }
    let p: [Vec3; 8] = std::array::from_fn(|i| world.transform_point(Vec3::from_array(mesh.positions[i])));
    let mut planes = [0; 6];
    for tri in &mesh.indices {
        let [a, b, c] = tri.map(|i| p[i as usize]);
        let n = (b - a).cross(c - a);
        let Some(face) = (0..3).find_map(|k| {
            let x = a.axis(k);
            if x != b.axis(k) || x != c.axis(k) {
                return None;
            }
            if x == bounds.min.axis(k) && n.axis(k) < 0. {
                Some(k * 2)
            } else if x == bounds.max.axis(k) && n.axis(k) > 0. {
                Some(k * 2 + 1)
            } else {
                None
            }
        }) else {
            return false;
        };
        planes[face] += 1;
    }
    planes == [2; 6]
}

/// Only the position and winding participate in these tests. UVs, vertex
/// normals and skin weights can be much larger than an assembly's triangles.
struct ContactMesh {
    mesh: TriMesh,
    tree: MeshBvh,
    faces: OnceCell<Vec<TriBounds>>,
    oriented: bool,
}

impl ContactMesh {
    #[cfg(test)]
    fn new(m: &TriMesh, world: &Mat4, oriented: bool) -> Self {
        Self::from_pose(&MeshPose::rigid(m, *world), oriented)
    }
    fn from_pose(pose: &MeshPose<'_>, oriented: bool) -> Self {
        let mesh = pose.surface();
        let tree = MeshBvh::build(&mesh);
        let oriented = oriented && mesh.indices.len() >= 64 && stable_transform(pose.object_world());
        Self {
            mesh,
            tree,
            oriented,
            faces: OnceCell::new(),
        }
    }

    fn triangle(&self, t: usize) -> [Vec3; 3] {
        self.mesh.indices[t].map(|i| Vec3::from_array(self.mesh.positions[i as usize]))
    }

    fn contains_center(&self, tri: [Vec3; 3], eps: f64) -> bool {
        let center = (tri[0] + tri[1] + tri[2]) / 3.0;
        let bb = self.tree.bounds();
        if self.oriented
            && !(center.x > bb.min.x
                && center.x < bb.max.x
                && center.y > bb.min.y
                && center.y < bb.max.y
                && center.z > bb.min.z
                && center.z < bb.max.z)
        {
            return false;
        }
        if self.tree.closest_distance(&self.mesh, center) <= eps {
            return false;
        }
        self.positive_winding(center)
    }

    fn positive_winding(&self, center: Vec3) -> bool {
        let winding = if self.oriented {
            self.tree.oriented_winding(&self.mesh, center)
        } else {
            MeshBvh::winding_number(&self.mesh, center)
        };
        winding > 0.65
    }

    /// Probe triangle centers because the bounds can be hollow. The
    /// caller checks clearance before reporting this tentative result.
    fn may_enclose(&self, inner: &Self) -> bool {
        let a = self.tree.bounds();
        let b = inner.tree.bounds();
        if (0..3).any(|k| b.min.axis(k) < a.min.axis(k) || b.max.axis(k) > a.max.axis(k)) {
            return false;
        }
        let n = inner.mesh.indices.len();
        n > 0
            && (0..n).step_by(n.div_ceil(8).max(1)).all(|i| {
                let [p, q, r] = inner.triangle(i);
                self.positive_winding((p + q + r) / 3.0)
            })
    }

    // Avoid allocating a second full triangle array for very large meshes.
    const CACHE_FACES: usize = 65_536;
    fn face_bounds(&self, index: usize, tri: [Vec3; 3]) -> TriBounds {
        if self.mesh.indices.len() > Self::CACHE_FACES {
            TriBounds::from_triangle(tri)
        } else {
            self.faces.get_or_init(|| TriBounds::of(&self.mesh))[index]
        }
    }

    fn clearance(&self, other: &Self, touching: f64, reach: f64, lower: f64) -> f64 {
        // Distances within the contact tolerance are equivalent. A pair
        // attaining the box gap proves a minimum. Keep the search cap
        // strictly beyond the inclusive outer threshold.
        let mut best = reach * (1.0 + 1e-9);
        let bb = self.tree.bounds().merge(&other.tree.bounds());
        let slack = 1e-12
            * (0..3).fold(bb.diagonal(), |m, k| {
                m.max(bb.min.axis(k).abs()).max(bb.max.axis(k).abs())
            });
        let mut checked = 0;

        self.tree.nearest_below(&other.tree, best * best, |i, j| {
            let (a, b) = (self.triangle(i), other.triangle(j));
            checked += 1;
            // Only build extra bounds for a long search, e.g. nested
            // curved components with many nearly equidistant triangles.
            if checked > 64 {
                let fa = self.face_bounds(i, a);
                let fb = other.face_bounds(j, b);
                if fa.lower(&a, &fb, &b, best + slack) >= best + slack {
                    return best * best;
                }
            }
            let d = triangle_closest_points(a, b).0;
            best = best.min(d);
            if best <= touching || best <= lower {
                0.
            } else {
                best * best
            }
        });
        best
    }

    /// Reuse a transformed mesh only for this frame. Charge its actual
    /// allocated storage, including the BVH's reserved traversal nodes.
    fn prepare(part: &Part<'_>, cached: &mut Option<Rc<Self>>, budget: &mut usize) -> Rc<Self> {
        if let Some(ready) = cached {
            return ready.clone();
        }
        let prepared = Rc::new(Self::from_pose(&part.pose, part.oriented));
        let bytes = std::mem::size_of::<Self>()
            + prepared.mesh.positions.capacity() * std::mem::size_of::<[f64; 3]>()
            + prepared.mesh.indices.capacity() * std::mem::size_of::<[u32; 3]>()
            + prepared.tree.buffer_bytes()
            + if prepared.mesh.indices.len() <= Self::CACHE_FACES {
                prepared.mesh.indices.len() * std::mem::size_of::<TriBounds>()
            } else {
                0
            };
        if bytes <= *budget {
            *budget -= bytes;
            *cached = Some(prepared.clone());
        }
        prepared
    }
}

/// A singular or near-collapsed world transform can turn an otherwise
/// valid solid into a flat shell. Use the general test in those cases.
fn stable_transform(world: &Mat4) -> bool {
    let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| world.transform_vector(axis));
    let scale = x.length().max(y.length()).max(z.length());
    let volume = x.dot(y.cross(z)).abs();
    volume.is_finite()
        && volume > 1e-10 * scale * scale * scale
        && world.cols.iter().map(|col| col[3]).eq([0., 0., 0., 1.])
}

/// Check penetration and same-facing flush surfaces in one traversal.
/// The centroid and edge tests retain the previous traversal order and
/// budgets. Z-fighting area needs every pair, even after a penetration.
fn check_pair(
    a: &ContactMesh,
    b: &ContactMesh,
    penetration: bool,
    check_area: bool,
    eps: f64,
    tol: f64,
) -> (bool, f64) {
    let mut intersects = false;
    let mut area = 0.0;
    let mut seen = 0usize;
    // One face often overlaps dozens of neighbors. The centroid test
    // depends only on that face and the other mesh, not the other face.
    let mut tested_a = [usize::MAX; 64];
    let mut tested_b = [usize::MAX; 64];
    let should_test = |ids: &mut [usize; 64], id: usize| {
        let slot = &mut ids[id % 64];
        std::mem::replace(slot, id) != id
    };
    a.tree.visit_overlaps(&b.tree, |ta, tb| {
        let pa = a.triangle(ta);
        let pb = b.triangle(tb);
        seen += 1;
        if penetration && !intersects && seen <= 4096 {
            // A thin leg piercing a slab may have no centroid inside it.
            intersects = (seen <= 64
                && ((should_test(&mut tested_a, ta) && b.contains_center(pa, eps))
                    || (should_test(&mut tested_b, tb) && a.contains_center(pb, eps))))
                || edge_pierces(pa, pb, eps)
                || edge_pierces(pb, pa, eps);
        }
        if check_area {
            let na = (pa[1] - pa[0]).cross(pa[2] - pa[0]);
            let nb = (pb[1] - pb[0]).cross(pb[2] - pb[0]);
            let (la, lb) = (na.length(), nb.length());
            if la >= 1e-18 && lb >= 1e-18 {
                let (na, nb) = (na / la, nb / lb);
                // Opposite-facing polygons (a box resting on the floor) are harmless.
                if na.dot(nb) >= 0.9999 && pb.iter().all(|q| na.dot(*q - pa[0]).abs() <= tol) {
                    area += coplanar_overlap(&pa, &pb, na);
                }
            }
        }
        check_area || (!intersects && seen < 4096)
    });
    (intersects, area)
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
fn camera_inside(
    scene: &Scene,
    frame: &EvaluatedFrame,
    parts: &[Part<'_>],
    bounds: &[Aabb],
    prepared: &[Option<Rc<ContactMesh>>],
) -> Option<String> {
    let eye = Vec3::from_array(frame.camera_pos);
    for ((part, bb), cached) in parts.iter().zip(bounds).zip(prepared) {
        if !(eye.x >= bb.min.x
            && eye.x <= bb.max.x
            && eye.y >= bb.min.y
            && eye.y <= bb.max.y
            && eye.z >= bb.min.z
            && eye.z <= bb.max.z)
        {
            continue;
        }
        if !part.closed {
            continue;
        }
        let id = part.id;
        let surface;
        let mesh = if let Some(cached) = cached {
            &cached.mesh
        } else {
            surface = part.pose.surface();
            &surface
        };
        if MeshBvh::winding_number(mesh, eye) > 0.5 {
            return Some(format!(
                "CAMERA_INSIDE[{id}]: camera '{}' is inside '{id}' (the picture shows its inside or black); move the camera out or frame with cam(frame=...)",
                scene.active_camera().id
            ));
        }
    }
    None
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

fn clips(ndc: Vec3) -> bool {
    ndc.x.abs() > 1.02 || ndc.y.abs() > 1.02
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
                if clips(ndc) {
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

struct FramingProjection {
    camera_id: String,
    aspect: f64,
    near: f64,
    vp: Mat4,
}

impl FramingProjection {
    fn new(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> Self {
        let mut cam = scene.active_camera();
        frame.camera_optics.apply(&mut cam);
        let eye = Vec3::from_array(frame.camera_pos);
        let target = Vec3::from_array(frame.camera_target);
        let up = Vec3::from_array(cam.up_at(frame.frame));
        let aspect = if aspect.is_finite() && aspect > 0.0 {
            aspect
        } else {
            16.0 / 9.0
        };
        let near = meters(scene.units, 0.05);
        let view = Mat4::look_at(eye, target, up);
        let proj = Mat4::perspective(cam.fov_y_rad(aspect), aspect, near, meters(scene.units, 500.0));
        let vp = proj.mul(&view);

        Self {
            camera_id: cam.id,
            aspect,
            near,
            vp,
        }
    }

    // Homogeneous w is affine in world space. Its minimum over the box
    // occurs at the corner selected by the signs of its three coefficients.
    // Keep the ordinary projection path for ambiguous or invalid depths.
    fn clear_of_near_plane(&self, bounds: &Aabb) -> bool {
        let m = &self.vp.cols;
        let (lo, hi) = (bounds.min, bounds.max);
        let closest = Vec3::new(
            if m[0][3] < 0. { hi.x } else { lo.x },
            if m[1][3] < 0. { hi.y } else { lo.y },
            if m[2][3] < 0. { hi.z } else { lo.z },
        );
        self.vp
            .project_point(closest)
            .is_some_and(|(_, w)| w.is_finite() && w > self.near)
    }

    // Temporal samples report OFF_CAMERA only. Side clipping and screen
    // extents are still checked in full at the requested display frame.
    fn behind(&self, scene: &Scene, frame: &EvaluatedFrame) -> Vec<String> {
        if self.clear_of_near_plane(&frame.scene_aabb) {
            return Vec::new();
        }
        let mut behind = Vec::new();
        for (id, bb) in &frame.object_aabb {
            if !self.clear_of_near_plane(bb)
                && self
                    .project(scene, frame, id, bb, false)
                    .is_some_and(|seen| seen.behind)
            {
                behind.push(id.clone());
            }
        }
        behind
    }

    fn project(
        &self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        id: &str,
        bb: &Aabb,
        frame_covered: bool,
    ) -> Option<Projected> {
        // Skip large studio backdrop/floor slabs from framing clip checks
        if let Some(obj) = scene.objects.get(id) {
            if obj.tags.iter().any(|t| t == "floor" || t == "backdrop")
                || id.contains("floor")
                || id.contains("ground")
                || id.contains("backdrop")
            {
                return None;
            }
        }
        // The box's corners reach past the object (a cylinder's box corners stick out ~40% beyond its rim, and a
        // rotated part's box is looser still): when they leave the frame, decide on the vertices themselves.
        let mut seen = project_points(&self.vp, self.near, aabb_corners(bb).into_iter());
        if seen.behind || seen.clip {
            if let Ok(pose) = crate::measure::mesh_pose(scene, frame, id) {
                if !pose.source().positions.is_empty() {
                    // Once earlier objects span both axes, no vertex can expand
                    // the clamped extent. Still prove side clipping on the mesh,
                    // and never short-circuit a possible near-plane crossing.
                    if frame_covered && self.clear_of_near_plane(bb) {
                        seen.clip = pose
                            .vertices()
                            .any(|p| self.vp.project_point(p).is_some_and(|(ndc, _)| clips(ndc)));
                    } else {
                        seen = project_points(&self.vp, self.near, pose.vertices());
                    }
                }
            }
        }
        Some(seen)
    }
}

/// Which objects the active camera clips or has behind it at `frame`, for a picture of `aspect` (width / height;
/// anything not positive and finite counts as 16 / 9).
pub fn analyze_camera_framing(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> CameraFramingReport {
    let projection = FramingProjection::new(scene, frame, aspect);

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut clipped = Vec::new();
    let mut behind = Vec::new();

    for (id, bb) in &frame.object_aabb {
        let covered = min_x == -1. && max_x == 1. && min_y == -1. && max_y == 1.;
        let Some(seen) = projection.project(scene, frame, id, bb, covered) else {
            continue;
        };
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
        Some(
            "Try cam(\"hero\", frame=\"all\", fill=0.72). Tag intentional scenery with | tag(\"backdrop\")."
                .to_string(),
        )
    } else if cov_x < 0.15 && cov_y < 0.15 && !frame.object_aabb.is_empty() {
        Some(
            "Subject covers <15% of frame. Move the camera closer or use shot(\"hero_light\", subject=\"all\")."
                .to_string(),
        )
    } else {
        None
    };

    CameraFramingReport {
        camera_id: projection.camera_id,
        aspect: projection.aspect,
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
    fn temporal_depth_matches_complete_framing_at_every_camera_angle() {
        use crate::check::tests::{moved, scene_of};
        let mut scene = scene_of(vec![
            ("subject", crate::make_sphere(0.35, 21, 11), moved(0., 0., 0.)),
            ("edge", crate::make_box(0.45, 0.05, 0.3), moved(1.4, -0.4, 0.)),
            ("floor", crate::make_box(60., 60., 0.1), moved(0., 0., -1.)),
        ]);
        scene.objects.get_mut("edge").unwrap().transform.rotation_deg = [0., 0., -25.];
        scene.cameras = vec![neoblender_ir::Camera::default()];
        let mut comparisons = 0;
        let mut behind = 0;
        let mut clipped = 0;
        for i in 0..32 {
            let (x, y) = (std::f64::consts::TAU * i as f64 / 32.).sin_cos();
            for dist in [-1., 0., 0.049, 0.05, 0.051, 0.39, 0.41, 0.5, 1.5, 15., 80.] {
                let camera = &mut scene.cameras[0];
                camera.position = [x * dist, y * dist, 0.];
                camera.target = [x * (dist - 1.), y * (dist - 1.), 0.];
                camera.lens_mm = if i % 2 == 0 { 400. } else { 22. };
                let frame = evaluate_frame(&scene, 0.);
                for aspect in [0., 0.7, 2.] {
                    let full = analyze_camera_framing(&scene, &frame, aspect);
                    let sampled = FramingProjection::new(&scene, &frame, aspect).behind(&scene, &frame);
                    assert_eq!(sampled, full.behind_camera, "{i} {dist} {aspect}");
                    let projection = FramingProjection::new(&scene, &frame, aspect);
                    for (id, bb) in &frame.object_aabb {
                        let status = |covered| {
                            projection
                                .project(&scene, &frame, id, bb, covered)
                                .map(|p| (p.behind, p.clip))
                        };
                        assert_eq!(status(true), status(false), "{id} {i} {dist} {aspect}");
                    }
                    assert!(!sampled.iter().any(|id| id == "floor"));
                    behind += usize::from(!sampled.is_empty());
                    clipped += usize::from(!full.clipped_objects.is_empty());
                    comparisons += 1;
                }
            }
        }
        assert!(behind > 0 && behind < comparisons && clipped > 0);
    }

    #[test]
    fn bounded_gaps_match_exhaustive_surface_distances() {
        let ring = crate::primitives::make_torus(0.4, 0.09, 20, 8);
        let block = crate::primitives::make_box(0.08, 0.09, 0.11);
        let a = ContactMesh::new(&ring, &Mat4::IDENTITY, true);
        for offset in 0..27 {
            let translation = Vec3::new(0.23 + offset as f64 * 0.002, 0.05, 0.03);
            let b = ContactMesh::new(&block, &Mat4::from_translation(translation), true);
            let mut actual = f64::INFINITY;
            for i in 0..ring.indices.len() {
                for j in 0..block.indices.len() {
                    actual = actual.min(triangle_closest_points(a.triangle(i), b.triangle(j)).0);
                }
            }
            let lower = a.tree.bounds().signed_distance(&b.tree.bounds());
            let gap = a.clearance(&b, 0.0025, 0.025, lower);
            if actual > 0.025 {
                assert!(gap > 0.025);
            } else if actual <= 0.0025 {
                assert!(gap <= 0.0025);
            } else {
                assert!((gap - actual).abs() < 1e-12, "{gap} {actual}");
            }
        }
    }

    #[test]
    fn contact_probes_respect_orientation_collapse_and_distance() {
        let mut m = crate::primitives::make_sphere(1., 24, 12);
        let prepare = |mesh: &TriMesh, scale: Vec3| {
            ContactMesh::new(mesh, &Mat4::from_scale(scale), mesh.topology_with_orientation().1)
        };
        let unit = Vec3::new(1., 1., 1.);
        let a = prepare(&m, unit);
        assert!(a.oriented);
        assert!(a.contains_center([Vec3::ZERO; 3], 0.01));
        assert!(!a.contains_center([Vec3::Z * 0.9999; 3], 0.01));
        assert!(!a.contains_center([Vec3::Z * 1.2; 3], 0.01));
        assert!(prepare(&m, Vec3::new(-1., 2., 1.)).contains_center([Vec3::ZERO; 3], 0.01));
        assert!(!prepare(&m, Vec3::new(1., 1., 1e-15)).oriented);
        for tri in &mut m.indices {
            tri.swap(0, 1);
        }
        assert!(!prepare(&m, unit).contains_center([Vec3::ZERO; 3], 0.01));
        m.indices[0].swap(0, 1);
        assert!(!prepare(&m, unit).oriented);
        m.indices.pop();
        assert!(!prepare(&m, unit).oriented);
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
