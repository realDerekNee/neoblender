//! A through-hole in a straight extrusion needs only two copies of its rim. Splitting each
//! triangle by every cutter plane would introduce vertices on the cap and wall diagonals.
//! Recognize this case from geometry alone, so both DSL and bpy benefit. All refusals, including
//! a failed check of the new tessellation, fall through to the unrestricted 3D boolean.
use super::sorted_edges;
use crate::modifiers::triangulate_3d_polygon_with_holes;
use neoblender_ir::{Aabb, TriMesh, Vec3};

// Axis-aligned rotations can introduce roundoff well below the BSP snap grid.
const EPS: f64 = 1e-12;
// Match TriMesh's threshold for degenerate triangles (length of the cross product).
const MIN_AREA2: f64 = 1e-12;

fn closed_oriented(tris: &[[u32; 3]]) -> bool {
    let edges = sorted_edges(tris, |ti, i| u32::from(tris[ti][i] > tris[ti][(i + 1) % 3]));
    let mut pairs = edges.chunks_exact(2);
    pairs.remainder().is_empty() && pairs.all(|p| p[0].0 == p[1].0 && p[0].1 == 0 && p[1].1 == 1)
}

fn area2(ring: &[Vec3]) -> f64 {
    ring.windows(2).map(|w| (w[0] - ring[0]).cross(w[1] - ring[0]).z).sum()
}

/// In the (cyclically permuted) XY plane, collect the directed lower edges of wall quads.
/// Cap-only vertices such as cylinder fan centres are not part of the boundary.
fn profile(mesh: &TriMesh, bounds: Aabb, axis: usize) -> Option<Vec<Vec<Vec3>>> {
    let (low, high) = (bounds.min.to_array()[axis], bounds.max.to_array()[axis]);
    if high - low <= 1e-6
        || mesh
            .positions
            .iter()
            .any(|p| !p.iter().all(|v| v.is_finite()) || (p[axis] - high).abs().min((p[axis] - low).abs()) > EPS)
    {
        return None;
    }
    let mut next = vec![None; mesh.positions.len()];
    let mut xy = Vec::with_capacity(mesh.positions.len());
    let mut top = Vec::with_capacity(mesh.positions.len());
    for p in &mesh.positions {
        xy.push(Vec3::new(p[(axis + 1) % 3], p[(axis + 2) % 3], 0.));
        top.push((p[axis] - high).abs() <= EPS);
    }

    for tri in &mesh.indices {
        let t = tri.map(|v| v as usize);
        let i = (0..3).find(|&i| top[t[i]] == top[t[(i + 1) % 3]])?;
        let (a, b, c) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
        if top[c] == top[a] {
            let nz = (xy[b] - xy[a]).cross(xy[c] - xy[a]).z;
            if nz.abs() <= MIN_AREA2 || (nz > 0.) != top[a] {
                return None;
            }
        } else {
            // One edge of each wall triangle must be parallel to the extrusion axis.
            if (xy[b] - xy[a]).length() * (high - low) <= MIN_AREA2
                || (xy[c] - xy[a]).length_sq().min((xy[c] - xy[b]).length_sq()) > EPS * EPS
            {
                return None;
            }
            if !top[a] && next[a].replace(b).is_some() {
                return None;
            }
        }
    }
    if !closed_oriented(&mesh.indices) {
        return None;
    }

    let mut rings = Vec::new();
    let mut outer = None;
    for start in 0..next.len() {
        if next[start].is_none() {
            continue;
        }
        let mut ring = Vec::new();
        let mut i = start;
        loop {
            ring.push(xy[i]);
            i = next[i].take()?;
            if i == start {
                break;
            }
        }
        let area = area2(&ring);
        if area.abs() <= MIN_AREA2 || (area > 0. && outer.replace(rings.len()).is_some()) {
            return None;
        }
        rings.push(ring);
    }
    rings.swap(0, outer?);
    Some(rings)
}

pub(super) fn through_cut(a: &TriMesh, b: &TriMesh, body: Aabb, tool: Aabb) -> Option<TriMesh> {
    let (lo, hi) = (body.min.to_array(), body.max.to_array());
    let (start, end) = (tool.min.to_array(), tool.max.to_array());
    let axis = (0..3).find(|&k| start[k] < lo[k] - EPS && end[k] > hi[k] + EPS)?;
    if (0..3).any(|k| k != axis && (start[k] <= lo[k] + EPS || end[k] >= hi[k] - EPS)) {
        return None;
    }
    // Only ordinary procedural meshes. Imported, deformed or attributed operands
    // must keep the same processing as the general path.
    if [a, b].iter().any(|m| {
        m.source_normals
            || !m.extra_uvs.is_empty()
            || !m.skin_weights.is_empty()
            || !m.skin_joints.is_empty()
            || m.positions.len() > 8192
            || m.indices.len() > 16384
    }) {
        return None;
    }
    let mut rings = profile(a, body, axis)?;
    let mut cutter = profile(b, tool, axis)?;
    if cutter.len() != 1 {
        return None;
    }
    let mut hole = cutter.pop()?;
    hole.reverse();
    rings.push(hole);
    // Bound ear-clipping work on dense profiles. For n contour vertices and h holes, each
    // cap must have n + 2h - 2 triangles, including two occurrences of every bridge.
    let n: usize = rings.iter().map(Vec::len).sum();
    if n > 1024 {
        return None;
    }
    let pts: Vec<_> = rings.iter().flatten().copied().collect();
    // Distinct contour vertices must also be distinct at the topology check's precision.
    // A pinched vertex alone would not necessarily leave any unmatched edges.
    let mut corners: Vec<_> = pts
        .iter()
        .map(|p| [(p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64])
        .collect();
    corners.sort_unstable();
    if corners.windows(2).any(|p| p[0] == p[1]) {
        return None;
    }

    // Ear tests have fixed tolerances. Use a unit-size projection for those tests only,
    // keeping the exact original coordinates in both emitted rings.
    let size = body.size().to_array();
    let span = size[(axis + 1) % 3].max(size[(axis + 2) % 3]);
    for v in rings.iter_mut().flatten() {
        *v = (*v - pts[0]) / span;
    }
    // Hole bridges are selected by a horizontal ray. If the triangulator has to
    // resort to a relaxed ear or fan, try another ray direction before going to BSP.
    // Require strictly positive ears in the original coordinates. With paired directed
    // edges the cover has the winding number of the contours everywhere: crossing an
    // existing hole or leaving the outer loop would otherwise need negative cover.
    let cap = (0..4).find_map(|attempt| {
        if attempt > 0 {
            for v in rings.iter_mut().flatten() {
                *v = Vec3::new(-v.y, v.x, 0.);
            }
        }
        let (_, cap) = triangulate_3d_polygon_with_holes(&rings[0], &rings[1..], Vec3::Z);
        (cap.len() == n + 2 * rings.len() - 4
            && cap
                .iter()
                .all(|&[i, j, k]| (pts[j] - pts[i]).cross(pts[k] - pts[i]).z > MIN_AREA2))
        .then_some(cap)
    })?;
    let mut positions = Vec::with_capacity(2 * n);
    let mut indices = Vec::with_capacity(2 * (cap.len() + n));
    for z in [lo[axis], hi[axis]] {
        for p in &pts {
            let mut xyz = [p.x, p.y, z];
            xyz.rotate_right((axis + 1) % 3);
            positions.push(xyz);
        }
    }
    let n = n as u32;
    for [i, j, k] in cap {
        let [u, v, w] = [i, j, k].map(|x| x as u32);
        indices.push([u, w, v]);
        indices.push([u + n, v + n, w + n]);
    }
    let mut base = 0;
    for ring in &rings {
        let len = ring.len() as u32;
        for i in 0..len {
            let (u, v) = (base + i, base + (i + 1) % len);
            if (pts[u as usize] - pts[v as usize]).length() * (hi[axis] - lo[axis]) <= MIN_AREA2 {
                return None;
            }
            indices.push([u, v, v + n]);
            indices.push([u, v + n, u + n]);
        }
        base += len;
    }
    if !closed_oriented(&indices) {
        return None;
    }
    let mesh = TriMesh::new(positions, indices);
    mesh.is_watertight().then_some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{csg_boolean, make_box, make_cylinder, CsgOp};
    use neoblender_ir::Mat4;

    #[test]
    fn through_holes_have_only_true_corners() {
        let mut plate = make_box(0.16, 0.09, 0.008);
        let cutter = make_cylinder(0.004, 0.02, 32);
        for (i, [x, y]) in [[-0.065, -0.03], [-0.065, 0.03], [0.065, -0.03], [0.065, 0.03]]
            .into_iter()
            .enumerate()
        {
            let tool = cutter.transformed(&Mat4::from_translation(Vec3::new(x, y, 0.)));
            plate = csg_boolean(&plate, &tool, CsgOp::Difference);
            let stats = plate.topology_stats();
            let holes = i + 1;
            assert_eq!(stats.vertices, 8 + 64 * holes, "{stats:?}");
            assert_eq!(stats.triangles, 12 + 132 * holes);
            assert_eq!(stats.genus, holes as i64);
            assert_eq!(stats.vertices, plate.normals.len());
            assert_eq!(stats.vertices, plate.uvs.len());
            assert!(closed_oriented(&plate.indices));
            assert!(stats.watertight && stats.degenerate_tris == 0 && stats.non_manifold_edges == 0);
            let expected =
                (0.16 * 0.09 - holes as f64 * 16. * 0.004f64.powi(2) * (std::f64::consts::PI / 16.).sin()) * 0.008;
            assert!((stats.volume - expected).abs() < 1e-15);
        }
    }

    #[test]
    fn cuts_are_deterministic_in_all_axes_and_at_multiple_scales() {
        for axis in 0..3 {
            for scale in [0.001_f64, 1., 1000.] {
                let dims = |x, y, z| {
                    let mut v = [x * scale, y * scale, z * scale];
                    v.rotate_right((axis + 1) % 3);
                    v
                };
                let [x, y, z] = dims(4., 2., 0.25);
                let mut a = make_box(x, y, z);
                // Do not require any particular triangle order.
                a.indices.reverse();
                let [x, y, z] = dims(0.5, 0.75, 0.45);
                let b = make_box(x, y, z).transformed(&Mat4::from_translation(Vec3::from_array(dims(0.5, 0.1, 0.02))));
                let run = || through_cut(&a, &b, a.aabb(), b.aabb()).unwrap();
                let cut = run();
                assert_eq!(cut.indices, run().indices);
                assert_eq!(cut.positions, run().positions);
                assert_eq!(cut.aabb(), a.aabb());
                assert!((cut.signed_volume() / scale.powi(3) - (8. - 0.5 * 0.75) * 0.25).abs() < 1e-12);
                assert_eq!(cut.topology_stats().genus, 1);
            }
        }
    }

    #[test]
    fn only_accept_isolated_through_cuts() {
        let plate = make_box(2., 1., 0.25);
        let tool = make_cylinder(0.1, 0.5, 32);
        let fast = |a: &TriMesh, b: &TriMesh| through_cut(a, b, a.aabb(), b.aabb());
        let first = fast(&plate, &tool).unwrap();
        let shift = |x, z| tool.transformed(&Mat4::from_translation(Vec3::new(x, 0., z)));
        for x in [0., 0.1, 0.2] {
            assert!(fast(&first, &shift(x, 0.)).is_none());
        }
        assert!(fast(&first, &shift(0.4, 0.)).is_some());
        assert!(fast(&plate, &shift(0., 0.15)).is_none());
        assert!(fast(&plate, &shift(0.95, 0.)).is_none());
        assert!(fast(&plate, &crate::make_cone(0.1, 0.08, 0.5, 32)).is_none());
        let mut open = plate.clone();
        open.indices.pop();
        assert!(fast(&open, &tool).is_none());
        let mut attributed = plate;
        attributed.source_normals = true;
        assert!(fast(&attributed, &tool).is_none());
    }

    #[test]
    fn concave_notches_are_not_filled_by_outside_cuts() {
        let outline = [[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]];
        let body = crate::extrude_polygon(&outline, 0.2);
        let cut = |x, y| {
            let b = make_cylinder(0.2, 0.5, 24).transformed(&Mat4::from_translation(Vec3::new(x, y, 0.)));
            through_cut(&body, &b, body.aabb(), b.aabb())
        };
        assert!(cut(2., 2.).is_none());
        assert!(cut(0.95, 2.).is_none());
        let result = cut(0.5, 2.).unwrap();
        assert!(result.is_watertight());
        assert_eq!(result.topology_stats().genus, 1);
    }

    // A horizontal bridge between the first and third holes can produce a bad
    // fan triangulation. Falling back to BSP here would weld fine rim details.
    #[test]
    fn small_mixed_rims_remain_watertight() {
        let mut plate = make_box(0.0015, 0.001, 0.0001);
        let mut expected = plate.signed_volume();
        for (segments, x, y) in [(19, 439., -322.), (31, -432., 315.), (21, 27., -280.)] {
            let tool = make_cylinder(0.00009, 0.00025, segments).transformed(&Mat4::from_translation(Vec3::new(
                x * 1e-6,
                y * 1e-6,
                0.,
            )));
            expected -= 0.4 * tool.signed_volume();
            plate = through_cut(&plate, &tool, plate.aabb(), tool.aabb()).unwrap();
        }
        let stats = plate.topology_stats();
        assert_eq!(stats.genus, 3);
        assert!(stats.watertight && stats.degenerate_tris == 0);
        assert!((stats.volume / expected - 1.).abs() < 1e-10);
    }
}
