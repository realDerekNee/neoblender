//! Spatial measurements on an evaluated scene: `neoblender measure` and MCP `nb_observe` mode `measure`.
//!
//! The set of questions (distance between two objects, overlap, ray cast, world bounds) follows the `measure`
//! tool of rust-blender-mcp (Apache-2.0, Copyright EL4CTEO); this is a reimplementation on NeoBlender's types
//! with two differences: the distance is exact (closest points between the two triangle sets by BVH branch and
//! bound, including edge-edge cases, instead of sampled vertices), and one object inside another without touching
//! is reported as containment (ray parity) instead of as a plain distance.

use crate::bvh::{point_triangle_dist_sq, MeshBvh};
use crate::lint::{edge_pierces, floating_gap};
use neoblender_ir::{
    BoundsMeasure, EvaluatedFrame, PairMeasure, PairRelation, Ray, RayHitMeasure, RayMeasure, Scene, TriMesh, Vec3,
};
use rayon::prelude::*;

/// Vertices sampled per object for the penetration depth of intersecting objects.
const DEPTH_SAMPLES: usize = 20_000;

fn unknown_object(scene: &Scene, id: &str) -> String {
    let mut names: Vec<&str> = scene.objects.keys().map(|s| s.as_str()).take(12).collect();
    if scene.objects.len() > names.len() {
        names.push("…");
    }
    format!("measure: no object '{id}' (objects: {})", names.join(", "))
}

/// The same world positions and winding as a full transformed mesh.
/// Spatial queries have no use for textures, skin weights or normals.
pub(crate) fn world_surface(mesh: &TriMesh, world: &neoblender_ir::Mat4) -> TriMesh {
    let mut surface = TriMesh {
        positions: mesh.positions.clone(),
        indices: mesh.indices.clone(),
        ..TriMesh::default()
    };
    surface.transform(world);
    surface
}

pub(crate) fn mesh_and_world<'s>(
    scene: &'s Scene,
    ev: &EvaluatedFrame,
    id: &str,
) -> Result<(&'s TriMesh, neoblender_ir::Mat4), String> {
    let obj = scene.objects.get(id).ok_or_else(|| unknown_object(scene, id))?;
    let mesh = scene
        .meshes
        .get(&obj.mesh_id)
        .ok_or_else(|| format!("measure: object '{id}' has no mesh"))?;
    let world = ev
        .object_world
        .get(id)
        .copied()
        .unwrap_or_else(|| obj.transform.to_mat4());
    Ok((mesh, world))
}

/// The object's mesh in world space at the evaluated frame.
pub fn world_mesh(scene: &Scene, ev: &EvaluatedFrame, id: &str) -> Result<TriMesh, String> {
    let (mesh, world) = mesh_and_world(scene, ev, id)?;
    Ok(mesh.transformed(&world))
}

fn tri(m: &TriMesh, t: usize) -> [Vec3; 3] {
    m.indices[t].map(|i| Vec3::from_array(m.positions[i as usize]))
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = va + vb + vc;
    if denom.abs() < 1e-300 {
        return a; // degenerate triangle
    }
    a + ab * (vb / denom) + ac * (vc / denom)
}

/// Closest points of segments `p1q1` and `p2q2` (Ericson 5.1.9).
pub fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let eps = 1e-300;
    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= eps {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom > 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// Where segment `pq` meets triangle `abc` (inclusive of edges), if it does.
fn segment_hits_triangle(p: Vec3, q: Vec3, [a, b, c]: [Vec3; 3]) -> Option<Vec3> {
    let d = q - p;
    let (e1, e2) = (b - a, c - a);
    let h = d.cross(e2);
    let det = e1.dot(h);
    let scale = e1.length() * e2.length() * d.length();
    if det.abs() <= 1e-14 * scale || scale == 0.0 {
        return None; // parallel (coplanar contact shows up in the point/edge distances instead)
    }
    let s = p - a;
    let u = s.dot(h) / det;
    let qv = s.cross(e1);
    let v = d.dot(qv) / det;
    let t = e2.dot(qv) / det;
    let tol = 1e-12;
    (u >= -tol && v >= -tol && u + v <= 1.0 + tol && (-tol..=1.0 + tol).contains(&t)).then(|| p + d * t)
}

/// Exact closest points between two triangles: `(distance, point on t, point on u)`. Distance 0 with a point on
/// both when they intersect.
pub fn triangle_closest_points(t: [Vec3; 3], u: [Vec3; 3]) -> (f64, Vec3, Vec3) {
    for k in 0..3 {
        if let Some(x) = segment_hits_triangle(t[k], t[(k + 1) % 3], u) {
            return (0.0, x, x);
        }
        if let Some(x) = segment_hits_triangle(u[k], u[(k + 1) % 3], t) {
            return (0.0, x, x);
        }
    }
    let mut best = (f64::INFINITY, t[0], u[0]);
    let mut consider = |pa: Vec3, pb: Vec3| {
        let d = (pa - pb).length_sq();
        if d < best.0 {
            best = (d, pa, pb);
        }
    };
    for k in 0..3 {
        consider(t[k], closest_point_on_triangle(t[k], u[0], u[1], u[2]));
        consider(closest_point_on_triangle(u[k], t[0], t[1], t[2]), u[k]);
        for l in 0..3 {
            let (pa, pb) = closest_points_segments(t[k], t[(k + 1) % 3], u[l], u[(l + 1) % 3]);
            consider(pa, pb);
        }
    }
    (best.0.sqrt(), best.1, best.2)
}

/// Per-triangle data for cheap lower bounds on the distance between two triangles.
#[derive(Clone, Copy)]
pub(crate) struct TriBounds {
    /// Centroid and the farthest vertex's distance from it.
    center: Vec3,
    radius: f64,
    /// Unit normal and plane offset (`normal = 0` for a degenerate triangle: no plane bound).
    normal: Vec3,
    offset: f64,
}

impl TriBounds {
    pub(crate) fn of(m: &TriMesh) -> Vec<Self> {
        (0..m.indices.len()).map(|i| Self::from_triangle(tri(m, i))).collect()
    }

    pub(crate) fn from_triangle([a, b, c]: [Vec3; 3]) -> Self {
        let center = (a + b + c) / 3.0;
        let radius = [a, b, c].iter().map(|&p| (p - center).length()).fold(0.0, f64::max);
        let n = (b - a).cross(c - a);
        let len = n.length();
        let normal = if len > 0.0 && len.is_finite() {
            n / len
        } else {
            Vec3::ZERO
        };
        TriBounds {
            center,
            radius,
            normal,
            offset: normal.dot(a),
        }
    }

    /// Lower bound on the distance between this triangle (vertices `t`) and `other` (vertices `u`), cheapest
    /// first: the gap between their bounding spheres; the distance of `u` from this triangle's plane when all of
    /// it lies on one side (and of `t` from the other's plane); the distance from the smaller triangle's centroid
    /// to the other triangle, less its radius. Stops as soon as the bound reaches `enough`.
    #[inline]
    pub(crate) fn lower(&self, t: &[Vec3; 3], other: &TriBounds, u: &[Vec3; 3], enough: f64) -> f64 {
        let mut lower = (self.center - other.center).length() - self.radius - other.radius;
        if lower >= enough {
            return lower;
        }
        lower = lower.max(self.plane_gap(u)).max(other.plane_gap(t));
        if lower >= enough {
            return lower;
        }
        let (small, far) = if self.radius <= other.radius {
            (self, u)
        } else {
            (other, t)
        };
        lower.max(point_triangle_dist_sq(small.center, far[0], far[1], far[2]).sqrt() - small.radius)
    }

    /// Distance of the nearest of `u`'s vertices from this triangle's plane when all three are on one side, else 0.
    #[inline]
    fn plane_gap(&self, u: &[Vec3; 3]) -> f64 {
        let s = u.map(|p| self.normal.dot(p) - self.offset);
        if s.iter().all(|&x| x > 0.0) {
            s[0].min(s[1]).min(s[2])
        } else if s.iter().all(|&x| x < 0.0) {
            -s[0].max(s[1]).max(s[2])
        } else {
            0.0
        }
    }
}

/// Is `p` inside the closed mesh? Ray parity (with the generalized winding number on grazing hits).
fn inside(bvh: &MeshBvh, mesh: &TriMesh, p: Vec3) -> bool {
    bvh.classify_inside_fast(mesh, p) > 0.5
}

/// Deepest sampled vertex of `a` inside closed `b`: its distance to `b`'s surface.
fn deepest_vertex(a: &TriMesh, b: &TriMesh, bvh_b: &MeshBvh) -> f64 {
    let bb = bvh_b.bounds();
    let step = a.positions.len().div_ceil(DEPTH_SAMPLES).max(1);
    let picks: Vec<Vec3> = a
        .positions
        .iter()
        .step_by(step)
        .map(|p| Vec3::from_array(*p))
        .filter(|p| (0..3).all(|k| p.axis(k) >= bb.min.axis(k) && p.axis(k) <= bb.max.axis(k)))
        .collect();
    picks
        .par_iter()
        .with_min_len(128)
        .filter(|&&p| inside(bvh_b, b, p))
        .map(|&p| bvh_b.closest_distance(b, p))
        .reduce(|| 0.0, f64::max)
}

/// Up to eight vertices of `a`, all inside closed `b`?
fn all_inside(a: &TriMesh, b: &TriMesh, bvh_b: &MeshBvh) -> bool {
    let n = a.positions.len();
    let step = n.div_ceil(8).max(1);
    n > 0
        && (0..n)
            .step_by(step)
            .all(|i| inside(bvh_b, b, Vec3::from_array(a.positions[i])))
}

/// World geometry and the search data for a single object at a single
/// evaluated frame. Closedness is tested after the transform, since
/// quantizing a scaled seam in object space can change the answer.
pub(crate) struct MeasuredSurface {
    mesh: TriMesh,
    tree: MeshBvh,
    faces: Vec<TriBounds>,
    closed: bool,
}

impl MeasuredSurface {
    pub(crate) fn new(scene: &Scene, ev: &EvaluatedFrame, id: &str) -> Result<Self, String> {
        let (source, world) = mesh_and_world(scene, ev, id)?;
        let mesh = world_surface(source, &world);
        let tree = MeshBvh::build(&mesh);
        let faces = TriBounds::of(&mesh);
        let closed = mesh.is_watertight();
        Ok(Self {
            mesh,
            tree,
            faces,
            closed,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.mesh.positions.capacity() * std::mem::size_of::<[f64; 3]>()
            + self.mesh.indices.capacity() * std::mem::size_of::<[u32; 3]>()
            + self.faces.capacity() * std::mem::size_of::<TriBounds>()
            + self.tree.buffer_bytes()
    }
}

fn crossing_count(a: &MeasuredSurface, b: &MeasuredSurface, eps: f64) -> usize {
    // Keep small contacts serial. For dense meshes bound scratch storage
    // even if every triangle box intersects every box in the other mesh.
    const BATCH: usize = 16384;
    let crosses = |(ta, tb)| {
        let (t, u) = (tri(&a.mesh, ta), tri(&b.mesh, tb));
        edge_pierces(t, u, eps) || edge_pierces(u, t, eps)
    };
    let mut count = 0;
    if a.mesh.indices.len().min(b.mesh.indices.len()) <= 64 {
        a.tree.visit_overlaps(&b.tree, |i, j| {
            count += usize::from(crosses((i, j)));
            true
        });
        return count;
    }
    let mut batch = Vec::new();
    a.tree.visit_overlaps(&b.tree, |i, j| {
        batch.push((i, j));
        if batch.len() == BATCH {
            count += batch
                .par_iter()
                .with_min_len(256)
                .filter(|&&pair| crosses(pair))
                .count();
            batch.clear();
        }
        true
    });
    count
        + batch
            .par_iter()
            .with_min_len(256)
            .filter(|&&pair| crosses(pair))
            .count()
}

/// Closest points between two objects' surfaces, whether they cross, and containment for closed meshes.
pub fn measure_between(scene: &Scene, ev: &EvaluatedFrame, a: &str, b: &str) -> Result<PairMeasure, String> {
    if a == b {
        return Err(format!(
            "measure: --between needs two different objects (got '{a}' twice)"
        ));
    }
    let left = MeasuredSurface::new(scene, ev, a)?;
    let right = MeasuredSurface::new(scene, ev, b)?;
    measure_surfaces(a, b, &left, &right)
}

pub(crate) fn measure_surfaces(
    a: &str,
    b: &str,
    left: &MeasuredSurface,
    right: &MeasuredSurface,
) -> Result<PairMeasure, String> {
    let (ma, mb) = (&left.mesh, &right.mesh);
    if ma.indices.is_empty() || mb.indices.is_empty() {
        return Err(format!(
            "measure: '{}' has no triangles",
            if ma.indices.is_empty() { a } else { b }
        ));
    }
    let (ba, bb) = (&left.tree, &right.tree);
    let (fa, fb) = (&left.faces, &right.faces);
    // Rounding slack for the bounds: a pair is skipped only when it cannot beat the best pair so far.
    let reach = ba.bounds().merge(&bb.bounds());
    let slack = 1e-12
        * (0..3).fold(reach.diagonal(), |m, k| {
            m.max(reach.min.axis(k).abs()).max(reach.max.axis(k).abs())
        });
    let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    ba.nearest_pair_search(bb, |ta, tb| {
        let (t, u) = (tri(ma, ta), tri(mb, tb));
        // Cheap lower bounds reject most pairs before the exact test: around a part nested in a hollow one (or on
        // a ring's axis) thousands of pairs sit at nearly the same distance, and their boxes cannot tell them apart.
        let lower = fa[ta].lower(&t, &fb[tb], &u, best.0 + slack) - slack;
        if lower >= best.0 {
            return lower * lower;
        }
        let (d, pa, pb) = triangle_closest_points(t, u);
        if d < best.0 {
            best = (d, pa, pb);
        }
        d * d
    });
    let (a_closed, b_closed) = (left.closed, right.closed);
    let scale = ba.bounds().merge(&bb.bounds()).diagonal();
    let eps = scale * 1e-7;
    let mut out = PairMeasure {
        a: a.to_string(),
        b: b.to_string(),
        relation: PairRelation::Disjoint,
        distance: best.0,
        point_a: best.1.to_array(),
        point_b: best.2.to_array(),
        crossing_tri_pairs: 0,
        depth: None,
        a_closed,
        b_closed,
    };
    if best.0 <= eps {
        out.distance = 0.0;
        out.crossing_tri_pairs = crossing_count(left, right, eps);
        out.relation = if out.crossing_tri_pairs > 0 {
            PairRelation::Intersecting
        } else {
            PairRelation::Touching
        };
        if out.relation == PairRelation::Intersecting {
            let mut depth: f64 = 0.0;
            if b_closed {
                depth = depth.max(deepest_vertex(ma, mb, bb));
            }
            if a_closed {
                depth = depth.max(deepest_vertex(mb, ma, ba));
            }
            out.depth = (depth > eps).then_some(depth);
        }
    } else if b_closed && all_inside(ma, mb, bb) {
        out.relation = PairRelation::AInsideB;
    } else if a_closed && all_inside(mb, ma, ba) {
        out.relation = PairRelation::BInsideA;
    }
    Ok(out)
}

/// First visible surface along a ray (world space).
pub fn measure_ray(scene: &Scene, ev: &EvaluatedFrame, origin: [f64; 3], dir: [f64; 3]) -> Result<RayMeasure, String> {
    let d = Vec3::from_array(dir);
    if !(d.length() > 1e-12) || origin.iter().chain(&dir).any(|x| !x.is_finite()) {
        return Err("measure: invalid value: ray needs a finite origin and a non-zero direction".to_string());
    }
    let ray = Ray::new(Vec3::from_array(origin), d);
    let mut candidates: Vec<(f64, &str)> = scene
        .objects
        .values()
        .filter(|o| o.visible && scene.meshes.contains_key(&o.mesh_id))
        .filter_map(|o| {
            let bb = ev.object_aabb.get(&o.id)?;
            bb.intersect_ray(&ray, 0.0, f64::INFINITY).map(|t| (t, o.id.as_str()))
        })
        .collect();
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(y.1)));
    let mut best: Option<RayHitMeasure> = None;
    let mut t_max = f64::INFINITY;
    for (t_enter, id) in candidates {
        if t_enter > t_max {
            break;
        }
        let (source, world) = mesh_and_world(scene, ev, id)?;
        let m = world_surface(source, &world);
        if let Some(h) = MeshBvh::build(&m).raycast(&m, &ray, 0.0, t_max) {
            t_max = h.t;
            best = Some(RayHitMeasure {
                object: id.to_string(),
                distance: h.t,
                point: h.point.to_array(),
                normal: h.normal.to_array(),
                backface: h.normal.dot(ray.dir) > 0.0,
            });
        }
    }
    Ok(RayMeasure {
        origin,
        dir: ray.dir.to_array(),
        hit: best,
    })
}

/// World bounding box of one object at the evaluated frame.
pub fn measure_bounds(scene: &Scene, ev: &EvaluatedFrame, id: &str) -> Result<BoundsMeasure, String> {
    let bb = match ev.object_aabb.get(id) {
        Some(bb) => *bb,
        None => world_mesh(scene, ev, id)?.aabb(),
    };
    if !bb.is_valid() {
        return Err(format!("measure: object '{id}' is empty"));
    }
    Ok(BoundsMeasure {
        id: id.to_string(),
        min: bb.min.to_array(),
        max: bb.max.to_array(),
        size: bb.size().to_array(),
        center: bb.center().to_array(),
        floating_gap: floating_gap(&bb, scene.units),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::tests::{moved, scene_of};
    use crate::kinematics::evaluate_frame;
    use crate::primitives::make_box;
    use neoblender_ir::{Measurement, Quat, Transform, Units, Vec3};

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        (Vec3::from_array(a) - Vec3::from_array(b)).length() < 1e-9
    }

    fn between(scene: &Scene, a: &str, b: &str) -> PairMeasure {
        measure_between(scene, &evaluate_frame(scene, 0.0), a, b).unwrap()
    }

    #[test]
    fn two_boxes_at_a_known_distance() {
        let s = scene_of(vec![
            ("a", make_box(1.0, 1.0, 1.0), Transform::IDENTITY),
            ("b", make_box(1.0, 1.0, 1.0), moved(3.0, 0.0, 0.0)),
        ]);
        let m = between(&s, "a", "b");
        assert_eq!(m.relation, PairRelation::Disjoint);
        assert!((m.distance - 2.0).abs() < 1e-12);
        assert!((m.point_a[0] - 0.5).abs() < 1e-12 && (m.point_b[0] - 2.5).abs() < 1e-12);
    }

    #[test]
    fn edge_to_edge_distance_is_exact() {
        // Two cubes standing on an edge, crossed at 90 degrees: the closest points are mid-edge, where no vertex is.
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let on_edge = |axis: Vec3| {
            make_box(1.0, 1.0, 1.0).transformed(&Quat::from_axis_angle(axis, 0.25 * std::f64::consts::PI).to_mat4())
        };
        let s = scene_of(vec![
            ("a", on_edge(Vec3::X), Transform::IDENTITY),
            ("b", on_edge(Vec3::Y), moved(0.0, 0.0, 3.0)),
        ]);
        let m = between(&s, "a", "b");
        assert!((m.distance - (3.0 - 2.0 * r)).abs() < 1e-9, "{}", m.distance);
        assert!(
            close(m.point_a, [0.0, 0.0, r]) && close(m.point_b, [0.0, 0.0, 3.0 - r]),
            "{m:?}"
        );
    }

    #[test]
    fn containment_touching_and_intersecting() {
        let s = scene_of(vec![
            ("big", make_box(4.0, 4.0, 4.0), Transform::IDENTITY),
            ("small", make_box(1.0, 1.0, 1.0), moved(0.5, 0.0, 0.0)),
            ("lid", make_box(4.0, 4.0, 1.0), moved(0.0, 0.0, 2.5)),
            ("rod", make_box(0.5, 0.5, 6.0), moved(1.0, 1.0, 0.0)),
        ]);
        let m = between(&s, "small", "big");
        assert_eq!(m.relation, PairRelation::AInsideB);
        assert!(
            (m.distance - 1.0).abs() < 1e-12,
            "clearance to the +x wall: {}",
            m.distance
        );
        assert_eq!(between(&s, "big", "small").relation, PairRelation::BInsideA);
        let m = between(&s, "big", "lid");
        assert_eq!((m.relation, m.distance), (PairRelation::Touching, 0.0));
        let m = between(&s, "rod", "big");
        assert_eq!(m.relation, PairRelation::Intersecting);
        assert!(m.crossing_tri_pairs > 0);
        let text = Measurement::Between(m).to_compact_text(Units::Meters);
        assert!(text.starts_with("DIST[rod <-> big]: INTERSECTING"), "{text}");
        assert!(measure_between(&s, &evaluate_frame(&s, 0.0), "rod", "nope")
            .unwrap_err()
            .starts_with("measure: no object 'nope'"));
    }

    #[test]
    fn ray_hits_the_nearest_object() {
        let s = scene_of(vec![
            ("low", make_box(1.0, 1.0, 1.0), Transform::IDENTITY),
            ("high", make_box(1.0, 1.0, 1.0), moved(0.0, 0.0, 2.0)),
        ]);
        let ev = evaluate_frame(&s, 0.0);
        let r = measure_ray(&s, &ev, [0.1, 0.2, 10.0], [0.0, 0.0, -2.0]).unwrap();
        let h = r.hit.unwrap();
        assert_eq!(h.object, "high");
        assert!(
            (h.distance - 7.5).abs() < 1e-12 && close(h.point, [0.1, 0.2, 2.5]) && close(h.normal, [0.0, 0.0, 1.0])
        );
        assert!(!h.backface);
        let inside = measure_ray(&s, &ev, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
            .unwrap()
            .hit
            .unwrap();
        assert!(inside.object == "low" && inside.backface && (inside.distance - 0.5).abs() < 1e-12);
        assert!(measure_ray(&s, &ev, [5.0, 5.0, 5.0], [0.0, 0.0, 1.0])
            .unwrap()
            .hit
            .is_none());
        assert!(measure_ray(&s, &ev, [0.0; 3], [0.0; 3]).is_err());
    }

    #[test]
    fn bounds_with_floating_gap() {
        let s = scene_of(vec![("cup", make_box(1.0, 2.0, 1.0), moved(0.0, 0.0, 0.51))]);
        let b = measure_bounds(&s, &evaluate_frame(&s, 0.0), "cup").unwrap();
        assert!(close(b.size, [1.0, 2.0, 1.0]) && close(b.center, [0.0, 0.0, 0.51]));
        assert!((b.floating_gap.unwrap() - 0.01).abs() < 1e-9);
    }

    #[test]
    fn cheap_lower_bound_never_exceeds_the_exact_distance() {
        // Deterministic pseudo-random triangle pairs at all scales, including touching and crossing ones.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for i in 0..20_000 {
            let scale = [1e-3, 1.0, 1e3][i % 3];
            let spread = [0.05, 0.5, 3.0][i / 3 % 3];
            let mut pick = |c: f64| [0; 3].map(|_| Vec3::new(rnd() + c, rnd(), rnd()) * scale * spread);
            let m = TriMesh {
                positions: [pick(0.0), pick(1.0)].concat().iter().map(|p| p.to_array()).collect(),
                indices: vec![[0, 1, 2], [3, 4, 5]],
                ..TriMesh::default()
            };
            let b = TriBounds::of(&m);
            let (t, u) = (tri(&m, 0), tri(&m, 1));
            let exact = triangle_closest_points(t, u).0;
            let lower = b[0].lower(&t, &b[1], &u, f64::INFINITY);
            assert!(lower <= exact + 1e-13 * scale, "{i}: lower {lower} > exact {exact}");
        }
    }

    #[test]
    fn part_nested_in_a_hollow_part_matches_brute_force() {
        // A ball in the cavity of a closed hollow box (outer walls out, inner walls in): every wall is about the
        // same distance away, which is where box pruning alone stops working.
        let mut hollow = make_box(1.0, 1.0, 1.0);
        let mut inner = make_box(0.8, 0.8, 0.8);
        for t in &mut inner.indices {
            t.swap(1, 2);
        }
        let n = hollow.positions.len() as u32;
        hollow.positions.extend(inner.positions);
        hollow.indices.extend(inner.indices.iter().map(|t| t.map(|i| i + n)));
        let s = scene_of(vec![
            ("box", hollow, Transform::IDENTITY),
            (
                "ball",
                crate::primitives::make_sphere(0.3, 48, 32),
                moved(0.01, -0.02, 0.03),
            ),
        ]);
        let m = between(&s, "ball", "box");
        let ev = evaluate_frame(&s, 0.0);
        let (ma, mb) = (
            world_mesh(&s, &ev, "ball").unwrap(),
            world_mesh(&s, &ev, "box").unwrap(),
        );
        let brute = (0..ma.indices.len())
            .flat_map(|ta| (0..mb.indices.len()).map(move |tb| (ta, tb)))
            .map(|(ta, tb)| triangle_closest_points(tri(&ma, ta), tri(&mb, tb)).0)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(
            m.relation,
            PairRelation::Disjoint,
            "a cavity is outside the material: {m:?}"
        );
        assert!((m.distance - brute).abs() < 1e-12, "{} vs {brute}", m.distance);
        assert!((m.distance - (0.4 - 0.03 - 0.3)).abs() < 1e-3, "{}", m.distance);
    }

    #[test]
    fn triangle_pairs() {
        let t = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        // Parallel, offset in z: face-to-face.
        let up = t.map(|p| p + Vec3::new(0.2, 0.2, 0.5));
        assert!((triangle_closest_points(t, up).0 - 0.5).abs() < 1e-12);
        // Piercing: distance 0 at the crossing point.
        let pierce = [
            Vec3::new(0.2, 0.2, -1.0),
            Vec3::new(0.2, 0.2, 1.0),
            Vec3::new(0.3, 0.25, 1.0),
        ];
        let (d, p, q) = triangle_closest_points(t, pierce);
        assert!(d == 0.0 && (p - q).length() == 0.0 && p.z.abs() < 1e-12);
    }
}
