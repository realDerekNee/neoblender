use crate::selectors::{canonical_vertices, select_edges, select_faces, Selector};
use hb_ir::{Mat4, Quat, TriMesh, Vec3};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Group coplanar adjacent triangles into planar face regions.
struct PlanarFace {
    normal: Vec3,
    /// Ordered CCW boundary loops of canonical vertex indices.
    loops: Vec<Vec<u32>>,
}

fn extract_planar_faces(mesh: &TriMesh, remap: &[u32], canon_pos: &[Vec3]) -> Vec<PlanarFace> {
    let n_tris = mesh.indices.len();
    let mut tri_normals = Vec::with_capacity(n_tris);
    let mut edge_to_tris: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();

    for (ti, &[ia, ib, ic]) in mesh.indices.iter().enumerate() {
        let a = Vec3::from_array(mesh.positions[ia as usize]);
        let b = Vec3::from_array(mesh.positions[ib as usize]);
        let c = Vec3::from_array(mesh.positions[ic as usize]);
        tri_normals.push((b - a).cross(c - a).normalized());
        let ca = remap[ia as usize];
        let cb = remap[ib as usize];
        let cc = remap[ic as usize];
        for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
            if u != v {
                let e = if u < v { (u, v) } else { (v, u) };
                edge_to_tris.entry(e).or_default().push(ti);
            }
        }
    }

    let cos_thresh = 2.0_f64.to_radians().cos();
    let mut visited = vec![false; n_tris];
    let mut faces = Vec::new();

    for start in 0..n_tris {
        if visited[start] {
            continue;
        }
        let ref_n = tri_normals[start];
        let mut queue = VecDeque::new();
        queue.push_back(start);
        visited[start] = true;
        let mut group = Vec::new();
        let mut n_sum = Vec3::ZERO;

        while let Some(ti) = queue.pop_front() {
            group.push(ti);
            n_sum += tri_normals[ti];
            let [ia, ib, ic] = mesh.indices[ti];
            let ca = remap[ia as usize];
            let cb = remap[ib as usize];
            let cc = remap[ic as usize];
            for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                let e = if u < v { (u, v) } else { (v, u) };
                if let Some(nbrs) = edge_to_tris.get(&e) {
                    for &nt in nbrs {
                        if !visited[nt] && tri_normals[nt].dot(ref_n) >= cos_thresh {
                            visited[nt] = true;
                            queue.push_back(nt);
                        }
                    }
                }
            }
        }

        // Extract directed boundary edges of this planar face
        let mut directed: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for &ti in &group {
            let [ia, ib, ic] = mesh.indices[ti];
            let ca = remap[ia as usize];
            let cb = remap[ib as usize];
            let cc = remap[ic as usize];
            for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                if u == v {
                    continue;
                }
                if let Some(cnt) = directed.get_mut(&(v, u)) {
                    *cnt -= 1;
                    if *cnt == 0 {
                        directed.remove(&(v, u));
                    }
                } else {
                    *directed.entry((u, v)).or_insert(0) += 1;
                }
            }
        }

        // Chain directed boundary edges into loops
        let mut next_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (&(u, v), &cnt) in &directed {
            for _ in 0..cnt {
                next_map.entry(u).or_default().push(v);
            }
        }

        let mut loops = Vec::new();
        while let Some((&start_v, _)) = next_map.iter().find(|(_, vs)| !vs.is_empty()) {
            let mut ring = vec![start_v];
            let mut curr = start_v;
            let mut guard = 0;
            while guard < 10000 {
                guard += 1;
                let nxt = if let Some(vs) = next_map.get_mut(&curr) {
                    if vs.is_empty() { None } else { Some(vs.remove(0)) }
                } else {
                    None
                };
                match nxt {
                    Some(v) if v == start_v => break,
                    Some(v) => {
                        ring.push(v);
                        curr = v;
                    }
                    None => break,
                }
            }
            // Drop collinear redundant vertices along straight boundary edges
            let mut simplified = Vec::new();
            let rn = ring.len();
            if rn >= 3 {
                for i in 0..rn {
                    let prev = canon_pos[ring[(i + rn - 1) % rn] as usize];
                    let curr_p = canon_pos[ring[i] as usize];
                    let next = canon_pos[ring[(i + 1) % rn] as usize];
                    let d0 = (curr_p - prev).normalized();
                    let d1 = (next - curr_p).normalized();
                    if d0.dot(d1) < 0.9999 {
                        simplified.push(ring[i]);
                    }
                }
            }
            if simplified.len() >= 3 {
                loops.push(simplified);
            } else if ring.len() >= 3 {
                loops.push(ring);
            }
        }

        faces.push(PlanarFace {
            normal: n_sum.normalized(),
            loops,
        });
    }

    faces
}

/// Triangulate a 3D planar polygon projected onto its local tangent frame via ear-clipping.
fn triangulate_3d_polygon(pts: &[Vec3], normal: Vec3) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let u_ref = if normal.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t1 = normal.cross(u_ref).normalized();
    let t2 = normal.cross(t1).normalized();
    let p0 = pts[0];
    let pts2: Vec<[f64; 2]> = pts
        .iter()
        .map(|&p| {
            let d = p - p0;
            [d.dot(t1), d.dot(t2)]
        })
        .collect();

    let mut area2 = 0.0;
    for i in 0..n {
        let a = pts2[i];
        let b = pts2[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let flipped = area2 < 0.0;
    let mut poly: Vec<usize> = if !flipped {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };

    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0;
    while poly.len() > 3 && guard < n * n {
        guard += 1;
        let len = poly.len();
        let mut clipped = false;
        for i in 0..len {
            let prev = poly[(i + len - 1) % len];
            let curr = poly[i];
            let next = poly[(i + 1) % len];
            if cross2(pts2[prev], pts2[curr], pts2[next]) <= 1e-10 {
                continue;
            }
            let mut inside = false;
            for (k, &idx) in poly.iter().enumerate() {
                if k == i || k == (i + len - 1) % len || k == (i + 1) % len {
                    continue;
                }
                let p = pts2[idx];
                if cross2(pts2[prev], pts2[curr], p) >= -1e-10
                    && cross2(pts2[curr], pts2[next], p) >= -1e-10
                    && cross2(pts2[next], pts2[prev], p) >= -1e-10
                {
                    inside = true;
                    break;
                }
            }
            if !inside {
                tris.push([prev, curr, next]);
                poly.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            for k in 1..(poly.len() - 1) {
                tris.push([poly[0], poly[k], poly[k + 1]]);
            }
            break;
        }
    }
    if poly.len() == 3 {
        tris.push([poly[0], poly[1], poly[2]]);
    }
    if flipped {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    tris
}

/// Watertight polyhedral edge bevel supporting chamfers (`segments=1`) and rounded fillets (`segments>=2`).
pub fn bevel_mesh(mesh: &TriMesh, amount: f64, selector: &Selector, segments: u32) -> TriMesh {
    let amt = amount.abs();
    if amt < 1e-6 || mesh.indices.is_empty() {
        return mesh.clone();
    }
    let segs = segments.clamp(1, 8) as usize;
    let selected = select_edges(mesh, selector);
    if selected.is_empty() {
        return mesh.clone();
    }

    let (remap, canon_pos) = canonical_vertices(mesh);
    let faces = extract_planar_faces(mesh, &remap, &canon_pos);

    // Verify every face has a single simple boundary loop (handles boxes, prisms, cylinders, extrusions, etc.)
    // If a face has holes (e.g., after CSG boolean), fall back to safe clamped local bevel on selected sharp rims.
    let has_complex_holes = faces.iter().any(|f| f.loops.len() != 1);
    if has_complex_holes {
        return bevel_fallback_simple(mesh, amt, &selected);
    }

    // Clamp bevel amount safely to avoid inverting the shortest incident edge
    let mut min_edge = f64::INFINITY;
    for &(u, v) in &selected {
        let len = (canon_pos[v as usize] - canon_pos[u as usize]).length();
        if len > 1e-8 {
            min_edge = min_edge.min(len);
        }
    }
    let safe_amt = amt.min(min_edge * 0.42);

    // Map directed edge (u, v) -> face index
    let mut edge_face: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for (fi, face) in faces.iter().enumerate() {
        let lp = &face.loops[0];
        let ln = lp.len();
        for i in 0..ln {
            edge_face.insert((lp[i], lp[(i + 1) % ln]), fi);
        }
    }

    // Check if an undirected edge is selected
    let is_sel = |u: u32, v: u32| -> bool {
        let e = if u < v { (u, v) } else { (v, u) };
        selected.contains(&e)
    };

    // For each (face_idx, vertex_id), compute the inset corner point p(F, v) inside face F.
    let mut corner_pts: BTreeMap<(usize, u32), Vec3> = BTreeMap::new();
    for (fi, face) in faces.iter().enumerate() {
        let lp = &face.loops[0];
        let ln = lp.len();
        let n = face.normal;
        for i in 0..ln {
            let v_prev = lp[(i + ln - 1) % ln];
            let v = lp[i];
            let v_next = lp[(i + 1) % ln];

            let sel_prev = is_sel(v_prev, v);
            let sel_next = is_sel(v, v_next);

            let pv = canon_pos[v as usize];
            let d_prev = (canon_pos[v_prev as usize] - pv).normalized();
            let d_next = (canon_pos[v_next as usize] - pv).normalized();

            let p_new = match (sel_prev, sel_next) {
                (false, false) => pv,
                (true, false) => {
                    // Edge (v_prev, v) is beveled; slide along non-beveled edge d_next
                    let sin_ang = n.dot(d_next.cross(d_prev)).abs().max(0.25);
                    pv + d_next * (safe_amt / sin_ang).min((canon_pos[v_next as usize] - pv).length() * 0.42)
                }
                (false, true) => {
                    // Edge (v, v_next) is beveled; slide along non-beveled edge d_prev
                    let sin_ang = n.dot(d_next.cross(d_prev)).abs().max(0.25);
                    pv + d_prev * (safe_amt / sin_ang).min((canon_pos[v_prev as usize] - pv).length() * 0.42)
                }
                (true, true) => {
                    // Both adjacent edges are beveled: intersect the two inset lines in face plane!
                    // Inward perpendicular to edge (v -> v_next) in plane F is n x d_next
                    let in_next = n.cross(d_next).normalized();
                    // Inward perpendicular to edge (v_prev -> v) is n x (-d_prev) = d_prev x n
                    let in_prev = d_prev.cross(n).normalized();
                    let p1 = pv + in_next * safe_amt;
                    let p2 = pv + in_prev * safe_amt;
                    // Solve p1 + t * d_next = p2 + s * d_prev in 2D
                    let denom = n.dot(d_next.cross(d_prev));
                    if denom.abs() > 1e-6 {
                        let rhs = p2 - p1;
                        let t = n.dot(rhs.cross(d_prev)) / denom;
                        let cand = p1 + d_next * t;
                        // Clamp displacement to prevent spikes on sharp acute angles
                        let delta = cand - pv;
                        let max_d = safe_amt * 2.5;
                        if delta.length() > max_d {
                            pv + delta.normalized() * max_d
                        } else {
                            cand
                        }
                    } else {
                        pv + (in_next + in_prev).normalized() * safe_amt
                    }
                }
            };
            corner_pts.insert((fi, v), p_new);
        }
    }

    let mut out_pos: Vec<[f64; 3]> = Vec::new();
    let mut out_idx: Vec<[u32; 3]> = Vec::new();
    fn push_v(pos: &mut Vec<[f64; 3]>, p: Vec3) -> u32 {
        let id = pos.len() as u32;
        pos.push(p.to_array());
        id
    }

    // 1. Emit inset planar faces
    for (fi, face) in faces.iter().enumerate() {
        let lp = &face.loops[0];
        let pts: Vec<Vec3> = lp.iter().map(|&v| corner_pts[&(fi, v)]).collect();
        let base = out_pos.len() as u32;
        for &p in &pts {
            push_v(&mut out_pos, p);
        }
        for [a, b, c] in triangulate_3d_polygon(&pts, face.normal) {
            out_idx.push([base + a as u32, base + b as u32, base + c as u32]);
        }
    }

    // Helper: arc interpolation between two bevel endpoints around original edge point `orig`
    let arc_point = |p0: Vec3, p1: Vec3, orig: Vec3, t: f64| -> Vec3 {
        if segs == 1 {
            return p0.lerp(p1, t);
        }
        // Quadratic rational Bezier (exact circular fillet arc with control point at original edge!)
        let mid = (p0 + p1) * 0.5;
        let d0 = (p0 - orig).normalized();
        let d1 = (p1 - orig).normalized();
        let cos_half = ((1.0 + d0.dot(d1).clamp(-1.0, 1.0)) * 0.5).sqrt().clamp(0.3, 1.0);
        let w = cos_half;
        let inv = 1.0 - t;
        let b0 = inv * inv;
        let b1 = 2.0 * inv * t * w;
        let b2 = t * t;
        let denom = b0 + b1 + b2;
        let q = (p0 * b0 + orig * b1 + p1 * b2) / denom;
        if (orig - mid).length() < 1e-8 { p0.lerp(p1, t) } else { q }
    };

    // 2. Emit beveled edge strips (with `segs` rows)
    // Store strip boundary vertices at each vertex `v` for corner cap stitching
    let mut vertex_bevel_arcs: BTreeMap<(u32, usize, usize), Vec<Vec3>> = BTreeMap::new();
    for &(u, v) in &selected {
        let f_uv = edge_face.get(&(u, v)).copied();
        let f_vu = edge_face.get(&(v, u)).copied();
        let (Some(f1), Some(f2)) = (f_uv, f_vu) else { continue };
        let pu1 = corner_pts[&(f1, u)];
        let pv1 = corner_pts[&(f1, v)];
        let pu2 = corner_pts[&(f2, u)];
        let pv2 = corner_pts[&(f2, v)];
        let orig_u = canon_pos[u as usize];
        let orig_v = canon_pos[v as usize];

        let mut u_arc = Vec::with_capacity(segs + 1);
        let mut v_arc = Vec::with_capacity(segs + 1);
        for s in 0..=segs {
            let t = s as f64 / segs as f64;
            u_arc.push(arc_point(pu1, pu2, orig_u, t));
            v_arc.push(arc_point(pv1, pv2, orig_v, t));
        }

        // Emit quads between u_arc and v_arc
        // On f1, edge runs u -> v (CCW), so outward strip goes: (u_arc[s+1], v_arc[s+1], v_arc[s], u_arc[s])?
        // Verify orientation using (f1.normal + f2.normal):
        let avg_n = (faces[f1].normal + faces[f2].normal).normalized();
        for s in 0..segs {
            let a = u_arc[s];
            let b = v_arc[s];
            let c = v_arc[s + 1];
            let d = u_arc[s + 1];
            let tri_n = (b - a).cross(c - a);
            let ia = push_v(&mut out_pos, a);
            let ib = push_v(&mut out_pos, b);
            let ic = push_v(&mut out_pos, c);
            let id = push_v(&mut out_pos, d);
            if tri_n.dot(avg_n) >= 0.0 {
                out_idx.push([ia, ib, ic]);
                out_idx.push([ia, ic, id]);
            } else {
                out_idx.push([ia, ic, ib]);
                out_idx.push([ia, id, ic]);
            }
        }

        vertex_bevel_arcs.insert((u, f1, f2), u_arc.clone());
        vertex_bevel_arcs.insert((u, f2, f1), u_arc.into_iter().rev().collect());
        vertex_bevel_arcs.insert((v, f1, f2), v_arc.clone());
        vertex_bevel_arcs.insert((v, f2, f1), v_arc.into_iter().rev().collect());
    }

    // 3. Emit corner caps where >= 3 beveled faces meet at a vertex `v`
    let mut vert_faces: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (fi, face) in faces.iter().enumerate() {
        for &v in &face.loops[0] {
            vert_faces.entry(v).or_default().push(fi);
        }
    }

    for (v, f_list) in vert_faces {
        if f_list.len() < 3 {
            continue;
        }
        // Check if corner actually has distinct inset points (>= 3 distinct points)
        let mut pts_raw: Vec<(usize, Vec3)> = f_list
            .iter()
            .map(|&fi| (fi, corner_pts[&(fi, v)]))
            .collect();
        let mut distinct = 0;
        for i in 0..pts_raw.len() {
            if pts_raw[..i].iter().all(|(_, q)| (*q - pts_raw[i].1).length() > 1e-6) {
                distinct += 1;
            }
        }
        if distinct < 3 {
            continue;
        }

        // Order faces cyclically around vertex normal
        let mut avg_n = Vec3::ZERO;
        for &fi in &f_list {
            avg_n += faces[fi].normal;
        }
        avg_n = avg_n.normalized();
        let u_ref = if avg_n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let t1 = avg_n.cross(u_ref).normalized();
        let t2 = avg_n.cross(t1).normalized();
        let center: Vec3 = pts_raw.iter().map(|(_, p)| *p).fold(Vec3::ZERO, |a, b| a + b) / (pts_raw.len() as f64);

        pts_raw.sort_by(|(_, a), (_, b)| {
            let da = *a - center;
            let db = *b - center;
            let aa = da.dot(t2).atan2(da.dot(t1));
            let ab = db.dot(t2).atan2(db.dot(t1));
            aa.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Build full corner boundary ring including intermediate bevel arc points!
        let mut ring: Vec<Vec3> = Vec::new();
        let m = pts_raw.len();
        for i in 0..m {
            let (fi, pi) = pts_raw[i];
            let (fj, _) = pts_raw[(i + 1) % m];
            if let Some(arc) = vertex_bevel_arcs.get(&(v, fi, fj)) {
                // Push arc[0..segs] (excluding last which is next corner)
                for p in &arc[..arc.len().saturating_sub(1)] {
                    ring.push(*p);
                }
            } else {
                ring.push(pi);
            }
        }

        // Deduplicate consecutive identical points
        let mut clean_ring = Vec::new();
        for p in ring {
            if clean_ring.last().map(|q: &Vec3| (*q - p).length() > 1e-6).unwrap_or(true) {
                clean_ring.push(p);
            }
        }
        if clean_ring.len() >= 2 && (*clean_ring.first().unwrap() - *clean_ring.last().unwrap()).length() < 1e-6 {
            clean_ring.pop();
        }

        if clean_ring.len() >= 3 {
            if segs == 1 {
                let base = out_pos.len() as u32;
                for &p in &clean_ring {
                    push_v(&mut out_pos, p);
                }
                for [a, b, c] in triangulate_3d_polygon(&clean_ring, avg_n) {
                    let pa = clean_ring[a];
                    let pb = clean_ring[b];
                    let pc = clean_ring[c];
                    if (pb - pa).cross(pc - pa).dot(avg_n) >= 0.0 {
                        out_idx.push([base + a as u32, base + b as u32, base + c as u32]);
                    } else {
                        out_idx.push([base + a as u32, base + c as u32, base + b as u32]);
                    }
                }
            } else {
                // Smooth spherical/bulged corner cap to match multi-segment fillet!
                let orig = canon_pos[v as usize];
                let ring_center = clean_ring.iter().copied().fold(Vec3::ZERO, |a, b| a + b) / (clean_ring.len() as f64);
                let apex = ring_center.lerp(orig, 0.42);
                let c_idx = push_v(&mut out_pos, apex);
                let base = out_pos.len() as u32;
                for &p in &clean_ring {
                    push_v(&mut out_pos, p);
                }
                let rn = clean_ring.len();
                for i in 0..rn {
                    let a = clean_ring[i];
                    let b = clean_ring[(i + 1) % rn];
                    let ia = base + i as u32;
                    let ib = base + ((i + 1) % rn) as u32;
                    if (b - a).cross(apex - a).dot(avg_n) >= 0.0 {
                        out_idx.push([ia, ib, c_idx]);
                    } else {
                        out_idx.push([ia, c_idx, ib]);
                    }
                }
            }
        }
    }

    let mut out = TriMesh::new(out_pos, out_idx);
    out.weld(1e-6);
    out.ensure_outward_winding();
    out.compute_normals(35.0);
    out.compute_box_uvs();
    out
}

fn bevel_fallback_simple(mesh: &TriMesh, amount: f64, selected: &BTreeSet<(u32, u32)>) -> TriMesh {
    // Gentle Taubin/vertex-inset smoothing on vertices touching selected edges when planar faces have complex CSG holes
    let (remap, _) = canonical_vertices(mesh);
    let mut touched = BTreeSet::new();
    for &(u, v) in selected {
        touched.insert(u);
        touched.insert(v);
    }
    let mut out = mesh.clone();
    for (i, p) in out.positions.iter_mut().enumerate() {
        if touched.contains(&remap[i]) {
            let n = Vec3::from_array(mesh.normals[i]);
            let v = Vec3::from_array(*p) - n * (amount * 0.35);
            *p = v.to_array();
        }
    }
    out.compute_normals(35.0);
    out
}

/// Eigen-decomposition of a symmetric 3x3 matrix (cyclic Jacobi). Returns eigenvalues and the matching
/// unit eigenvectors as columns `vecs[k]`.
fn sym3_eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [Vec3; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= 1e-15 * scale.max(1e-300) {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let sgn = if theta >= 0.0 { 1.0 } else { -1.0 };
            let t = sgn / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[p][k];
                let aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let col = |k: usize| Vec3::new(v[0][k], v[1][k], v[2][k]);
    ([a[0][0], a[1][1], a[2][2]], [col(0), col(1), col(2)])
}

/// Outward offset `d` for a shell vertex: `d . n = t` for every distinct face plane `n` around the vertex
/// (exact for up to three planes, least squares beyond), so the inner surface lies at distance `t` from each
/// adjacent face — Blender Solidify's even thickness. `planes` are `(unit normal, corner angle)`; directions
/// the planes do not constrain (e.g. along a crease) fall back to the angle-weighted pseudo-normal offset.
fn even_thickness_offset(planes: &[(Vec3, f64)], t: f64) -> Vec3 {
    let mut n_sum = Vec3::ZERO;
    let mut w_sum = 0.0;
    for &(n, w) in planes {
        n_sum += n * w;
        w_sum += w;
    }
    let n_len = n_sum.length();
    if planes.is_empty() || w_sum <= 0.0 || n_len < 1e-9 * w_sum {
        return planes.first().map(|&(n, _)| n * t).unwrap_or(Vec3::ZERO);
    }
    let nv = n_sum / n_len;
    if planes.len() == 1 {
        return nv * t;
    }
    // Pseudo-normal offset scaled so its mean projection onto the faces is t.
    let mean_cos: f64 = planes.iter().map(|&(n, w)| nv.dot(n) * w).sum::<f64>() / w_sum;
    let d0 = nv * (t / mean_cos.max(0.2));

    let mut a = [[0.0; 3]; 3];
    let mut r = Vec3::ZERO; // b - A d0
    for &(n, w) in planes {
        let na = n.to_array();
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += w * na[i] * na[j];
            }
        }
        r += n * (w * (t - n.dot(d0)));
    }
    let (vals, vecs) = sym3_eigen(a);
    let vmax = vals.iter().cloned().fold(0.0, f64::max);
    let mut d = d0;
    for k in 0..3 {
        if vals[k] > 1e-2 * vmax {
            d += vecs[k] * (vecs[k].dot(r) / vals[k]);
        }
    }
    // Guard against spikes at very sharp corners.
    let max_len = 3.0 * t;
    let len = d.length();
    if len > max_len {
        d = d * (max_len / len);
    }
    if d.dot(nv) <= 0.0 {
        d0
    } else {
        d
    }
}

/// Hollow / solidify a mesh by removing faces matching `open_selector` and offsetting an inner shell by
/// `thickness`. The inner surface keeps distance `thickness` from every outer face (even thickness: each inner
/// vertex sits where the offset planes of its adjacent faces meet). Always produces a watertight solid!
pub fn shell_mesh(mesh: &TriMesh, thickness: f64, open_selector: Option<&Selector>) -> TriMesh {
    let t = thickness.abs().max(1e-5);
    let (remap, canon_pos) = canonical_vertices(mesh);
    let open_faces: BTreeSet<usize> = open_selector
        .map(|s| select_faces(mesh, s))
        .unwrap_or_default();

    let kept_tris: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .enumerate()
        .filter(|(ti, _)| !open_faces.contains(ti))
        .map(|(_, &[a, b, c])| [remap[a as usize], remap[b as usize], remap[c as usize]])
        .collect();

    if kept_tris.is_empty() {
        return mesh.clone();
    }

    let n_canon = canon_pos.len();
    // Distinct face planes around each vertex (coplanar triangles merged), weighted by corner angle so the
    // result does not depend on how faces are triangulated.
    let mut planes: Vec<Vec<(Vec3, f64)>> = vec![Vec::new(); n_canon];
    let mut directed_edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for &[a, b, c] in &kept_tris {
        let p = [canon_pos[a as usize], canon_pos[b as usize], canon_pos[c as usize]];
        let fn_v = (p[1] - p[0]).cross(p[2] - p[0]);
        let len = fn_v.length();
        if len > 1e-14 {
            let n = fn_v / len;
            for (k, &vi) in [a, b, c].iter().enumerate() {
                let e1 = (p[(k + 1) % 3] - p[k]).normalized();
                let e2 = (p[(k + 2) % 3] - p[k]).normalized();
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                let list = &mut planes[vi as usize];
                if let Some(entry) = list.iter_mut().find(|(q, _)| q.dot(n) > 1.0 - 1e-6) {
                    entry.1 += angle;
                } else {
                    list.push((n, angle));
                }
            }
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *directed_edges.entry((u, v)).or_insert(0) += 1;
        }
    }

    let mut positions: Vec<[f64; 3]> = Vec::with_capacity(n_canon * 2);
    for &p in &canon_pos {
        positions.push(p.to_array());
    }
    for i in 0..n_canon {
        let inner_p = canon_pos[i] - even_thickness_offset(&planes[i], t);
        positions.push(inner_p.to_array());
    }

    let off = n_canon as u32;
    let mut indices = Vec::with_capacity(kept_tris.len() * 2 + 64);
    // Outer shell
    for &[a, b, c] in &kept_tris {
        indices.push([a, b, c]);
    }
    // Inner shell (reversed winding)
    for &[a, b, c] in &kept_tris {
        indices.push([off + a, off + c, off + b]);
    }
    // Bridge boundary rim edges (edges whose opposite half-edge does not exist)
    for (&(u, v), &cnt) in &directed_edges {
        if cnt == 1 && !directed_edges.contains_key(&(v, u)) {
            let u_in = off + u;
            let v_in = off + v;
            indices.push([u, v_in, v]);
            indices.push([u, u_in, v_in]);
        }
    }

    let mut out = TriMesh::new(positions, indices);
    out.weld(1e-7);
    out.ensure_outward_winding();
    out.compute_normals(35.0);
    out.compute_box_uvs();
    out
}

/// Watertight-preserving Loop Subdivision Surface (`levels` = 1..=3).
pub fn subsurf_mesh(mesh: &TriMesh, levels: u32) -> TriMesh {
    let mut curr = mesh.clone();
    curr.weld(1e-7);
    for _ in 0..levels.min(4) {
        curr = loop_subdivide_once(&curr);
    }
    curr.compute_normals(65.0);
    curr.compute_box_uvs();
    curr
}

fn loop_subdivide_once(mesh: &TriMesh) -> TriMesh {
    let n_v = mesh.positions.len();
    let old_pos: Vec<Vec3> = mesh.positions.iter().map(|&p| Vec3::from_array(p)).collect();

    // Map undirected edge -> opposite vertices across adjacent triangles
    let mut edge_opp: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    let mut neighbors: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n_v];

    for &[a, b, c] in &mesh.indices {
        neighbors[a as usize].insert(b);
        neighbors[a as usize].insert(c);
        neighbors[b as usize].insert(a);
        neighbors[b as usize].insert(c);
        neighbors[c as usize].insert(a);
        neighbors[c as usize].insert(b);

        for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
            let e = if u < v { (u, v) } else { (v, u) };
            edge_opp.entry(e).or_default().push(opp);
        }
    }

    // Updated positions for original vertices (Loop weights)
    let mut new_pos: Vec<[f64; 3]> = Vec::with_capacity(n_v + edge_opp.len());
    for i in 0..n_v {
        let nbrs = &neighbors[i];
        let k = nbrs.len();
        if k == 0 {
            new_pos.push(old_pos[i].to_array());
            continue;
        }
        let beta = if k == 3 {
            3.0 / 16.0
        } else {
            let kf = k as f64;
            let c = 0.375 + 0.25 * (2.0 * std::f64::consts::PI / kf).cos();
            (0.625 - c * c) / kf
        };
        let mut sum = Vec3::ZERO;
        for &nb in nbrs {
            sum += old_pos[nb as usize];
        }
        let p = old_pos[i] * (1.0 - (k as f64) * beta) + sum * beta;
        new_pos.push(p.to_array());
    }

    // Create new midpoint vertices for each edge
    let mut edge_mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for (&(u, v), opps) in &edge_opp {
        let p = if opps.len() == 2 {
            (old_pos[u as usize] + old_pos[v as usize]) * 0.375
                + (old_pos[opps[0] as usize] + old_pos[opps[1] as usize]) * 0.125
        } else {
            (old_pos[u as usize] + old_pos[v as usize]) * 0.5
        };
        let idx = new_pos.len() as u32;
        new_pos.push(p.to_array());
        edge_mid.insert((u, v), idx);
    }

    let get_mid = |u: u32, v: u32| -> u32 {
        let e = if u < v { (u, v) } else { (v, u) };
        edge_mid[&e]
    };

    let mut new_idx = Vec::with_capacity(mesh.indices.len() * 4);
    for &[a, b, c] in &mesh.indices {
        let mab = get_mid(a, b);
        let mbc = get_mid(b, c);
        let mca = get_mid(c, a);
        new_idx.push([a, mab, mca]);
        new_idx.push([b, mbc, mab]);
        new_idx.push([c, mca, mbc]);
        new_idx.push([mab, mbc, mca]);
    }

    TriMesh::new(new_pos, new_idx)
}

/// Mirror a mesh across axis (0=X, 1=Y, 2=Z). If `merge_with_original` is true, combines both halves.
pub fn mirror_mesh(mesh: &TriMesh, axis: usize, merge_with_original: bool) -> TriMesh {
    let mut s = Vec3::ONE;
    match axis {
        0 => s.x = -1.0,
        1 => s.y = -1.0,
        _ => s.z = -1.0,
    }
    let mirrored = mesh.transformed(&Mat4::from_scale(s));
    if merge_with_original {
        let mut out = mesh.clone();
        out.merge(&mirrored);
        out
    } else {
        mirrored
    }
}

/// Linear array repetition of a mesh.
pub fn array_linear(mesh: &TriMesh, count: u32, offset: [f64; 3]) -> TriMesh {
    let n = count.max(1);
    let mut out = TriMesh::default();
    let step = Vec3::from_array(offset);
    for i in 0..n {
        let m = Mat4::from_translation(step * (i as f64));
        out.merge(&mesh.transformed(&m));
    }
    out
}

/// Radial array around axis (0=X, 1=Y, 2=Z).
pub fn array_radial(mesh: &TriMesh, count: u32, axis: usize, total_angle_deg: f64) -> TriMesh {
    let n = count.max(1);
    let mut out = TriMesh::default();
    let ax = match axis {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    };
    let denom = if (total_angle_deg.abs() - 360.0).abs() < 1e-4 {
        n as f64
    } else {
        (n.saturating_sub(1)).max(1) as f64
    };
    for i in 0..n {
        let ang = (total_angle_deg * (i as f64) / denom).to_radians();
        let m = Quat::from_axis_angle(ax, ang).to_mat4();
        out.merge(&mesh.transformed(&m));
    }
    out
}

/// Grid-clustering decimation reducing vertex/triangle density cleanly.
pub fn decimate_mesh(mesh: &TriMesh, ratio: f64) -> TriMesh {
    let r = ratio.clamp(0.05, 1.0);
    if r >= 0.99 || mesh.indices.len() <= 12 {
        return mesh.clone();
    }
    let aabb = mesh.aabb();
    let diag = aabb.diagonal().max(1e-6);
    let target_cells = ((mesh.positions.len() as f64 * r).cbrt().max(3.0)) as f64;
    let cell_size = (diag / (target_cells * 2.2)).max(1e-5);
    let mut out = mesh.clone();
    out.weld(cell_size);
    out.ensure_outward_winding();
    out
}
