mod prism;

use crate::bvh::{point_triangle_dist_sq, MeshBvh};
use neoblender_ir::{Aabb, TriMesh, Vec3};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsgOp {
    Union,
    Difference,
    Intersect,
}

#[derive(Debug, Clone, Copy)]
struct Plane {
    normal: Vec3,
    w: f64, // normal.dot(p) == w
}

impl Plane {
    fn from_points(a: Vec3, b: Vec3, c: Vec3) -> Option<Self> {
        let cr = (b - a).cross(c - a);
        let len = cr.length();
        if len < 1e-13 {
            None
        } else {
            let n = cr / len;
            Some(Self { normal: n, w: n.dot(a) })
        }
    }

    #[inline]
    fn signed_dist(&self, p: Vec3) -> f64 {
        self.normal.dot(p) - self.w
    }

    /// True if two planes represent the same geometric plane (same or opposite orientation).
    #[inline]
    fn is_same_plane(&self, other: &Self) -> bool {
        let d = self.normal.dot(other.normal);
        if d > 1.0 - 1e-7 {
            (self.w - other.w).abs() < 1e-5
        } else if d < -1.0 + 1e-7 {
            (self.w + other.w).abs() < 1e-5
        } else {
            false
        }
    }
}

#[derive(Debug, Clone)]
struct Poly {
    verts: Vec<Vec3>,
    plane: Plane,
    bb: Aabb,
}

impl Poly {
    fn from_verts(verts: Vec<Vec3>, plane: Plane) -> Self {
        let mut bb = Aabb::EMPTY;
        for &v in &verts {
            bb.expand_point(v);
        }
        Self { verts, plane, bb }
    }

    fn from_tri(a: Vec3, b: Vec3, c: Vec3) -> Option<Self> {
        let plane = Plane::from_points(a, b, c)?;
        Some(Self::from_verts(vec![a, b, c], plane))
    }

    fn centroid(&self) -> Vec3 {
        let sum = self.verts.iter().copied().fold(Vec3::ZERO, |acc, v| acc + v);
        sum / (self.verts.len().max(1) as f64)
    }

    fn area(&self) -> f64 {
        if self.verts.len() < 3 {
            return 0.0;
        }
        let mut a = 0.0;
        let v0 = self.verts[0];
        for k in 1..(self.verts.len() - 1) {
            a += 0.5 * (self.verts[k] - v0).cross(self.verts[k + 1] - v0).length();
        }
        a
    }

    fn flip(&mut self) {
        self.verts.reverse();
        self.plane.normal = -self.plane.normal;
        self.plane.w = -self.plane.w;
    }

    #[inline]
    fn aabb(&self) -> Aabb {
        self.bb
    }
}

const PLANE_EPS: f64 = 1e-6;
const MAX_BSP_DEPTH: usize = 2048;

#[inline]
fn snap(p: Vec3) -> Vec3 {
    const G: f64 = 1e7;
    Vec3::new((p.x * G).round() / G, (p.y * G).round() / G, (p.z * G).round() / G)
}

/// Split `poly` by `plane` into `(coplanar_front, coplanar_back, front, back)`.
fn split_poly(
    poly: Poly,
    plane: &Plane,
    coplanar_front: &mut Vec<Poly>,
    coplanar_back: &mut Vec<Poly>,
    front: &mut Vec<Poly>,
    back: &mut Vec<Poly>,
) {
    const COPLANAR: u8 = 0;
    const FRONT: u8 = 1;
    const BACK: u8 = 2;
    const SPANNING: u8 = 3;

    if plane.is_same_plane(&poly.plane) {
        if plane.normal.dot(poly.plane.normal) > 0.0 {
            coplanar_front.push(poly);
        } else {
            coplanar_back.push(poly);
        }
        return;
    }

    let n = poly.verts.len();
    let mut poly_type = 0u8;
    let mut stack_types = [0u8; 32];
    let mut heap_types: Vec<u8> = Vec::new();
    let types: &mut [u8] = if n <= 32 {
        &mut stack_types[..n]
    } else {
        heap_types.resize(n, 0);
        &mut heap_types[..]
    };
    for (i, &v) in poly.verts.iter().enumerate() {
        let t = plane.signed_dist(v);
        let vt = if t < -PLANE_EPS {
            BACK
        } else if t > PLANE_EPS {
            FRONT
        } else {
            COPLANAR
        };
        poly_type |= vt;
        types[i] = vt;
    }

    match poly_type {
        COPLANAR => {
            if plane.normal.dot(poly.plane.normal) > 0.0 {
                coplanar_front.push(poly);
            } else {
                coplanar_back.push(poly);
            }
        }
        FRONT => front.push(poly),
        BACK => back.push(poly),
        SPANNING => {
            let mut f = Vec::with_capacity(poly.verts.len() + 1);
            let mut b = Vec::with_capacity(poly.verts.len() + 1);
            let n = poly.verts.len();
            for i in 0..n {
                let j = (i + 1) % n;
                let ti = types[i];
                let tj = types[j];
                let vi = poly.verts[i];
                let vj = poly.verts[j];
                if ti != BACK {
                    f.push(vi);
                }
                if ti != FRONT {
                    b.push(vi);
                }
                if (ti | tj) == SPANNING {
                    let denom = plane.normal.dot(vj - vi);
                    if denom.abs() > 1e-14 {
                        let t = ((plane.w - plane.normal.dot(vi)) / denom).clamp(0.0, 1.0);
                        let v = snap(vi.lerp(vj, t));
                        f.push(v);
                        b.push(v);
                    }
                }
            }
            let dedup = |pts: Vec<Vec3>| -> Vec<Vec3> {
                let mut out: Vec<Vec3> = Vec::with_capacity(pts.len());
                for p in pts {
                    if out.last().map(|q| (*q - p).length() > 1e-7).unwrap_or(true) {
                        out.push(p);
                    }
                }
                if out.len() >= 2 && (*out.first().unwrap() - *out.last().unwrap()).length() <= 1e-7 {
                    out.pop();
                }
                out
            };
            let f = dedup(f);
            let b = dedup(b);
            if f.len() >= 3 {
                let pf = Poly::from_verts(f, poly.plane);
                if pf.area() > 1e-11 {
                    front.push(pf);
                }
            }
            if b.len() >= 3 {
                let pb = Poly::from_verts(b, poly.plane);
                if pb.area() > 1e-11 {
                    back.push(pb);
                }
            }
        }
        _ => {}
    }
}

struct BspNode {
    plane: Plane,
    bounds: Aabb,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
}

impl BspNode {
    fn build(polys: Vec<Poly>, depth: usize) -> Option<Box<Self>> {
        if polys.is_empty() {
            return None;
        }
        let mut bounds = Aabb::EMPTY;
        for p in &polys {
            bounds = bounds.merge(&p.aabb());
        }

        // Deduplicate candidate splitting planes so coplanar faces never split redundantly
        let mut unique_planes: Vec<Plane> = Vec::new();
        for p in &polys {
            if unique_planes.iter().all(|q| !q.is_same_plane(&p.plane)) {
                unique_planes.push(p.plane);
                if unique_planes.len() >= 16 {
                    break;
                }
            }
        }

        let mut best_plane = unique_planes[0];
        if unique_planes.len() > 1 && polys.len() > 4 && depth < 32 {
            let mut best_score = usize::MAX;
            for &cand in &unique_planes {
                let mut nf = 0usize;
                let mut nb = 0usize;
                let mut ns = 0usize;
                for p in &polys {
                    if cand.is_same_plane(&p.plane) {
                        continue;
                    }
                    let mut has_f = false;
                    let mut has_b = false;
                    for &v in &p.verts {
                        let d = cand.signed_dist(v);
                        if d > PLANE_EPS {
                            has_f = true;
                        } else if d < -PLANE_EPS {
                            has_b = true;
                        }
                    }
                    if has_f && has_b {
                        ns += 1;
                    } else if has_f {
                        nf += 1;
                    } else if has_b {
                        nb += 1;
                    }
                }
                let score = nf.abs_diff(nb) + ns * 3;
                if score < best_score {
                    best_score = score;
                    best_plane = cand;
                }
            }
        }

        // Depth cap is only a stack guard: a convex solid with N faces needs ~N levels (a 64-segment
        // cylinder ~66), and stopping early leaves the remaining planes unsplit, so faces straddling them
        // are classified wholesale (this used to drop cap triangles around holes cut with >= 56 segments).
        if depth >= MAX_BSP_DEPTH {
            return Some(Box::new(Self {
                plane: best_plane,
                bounds,
                front: None,
                back: None,
            }));
        }

        let mut cf = Vec::new();
        let mut cb = Vec::new();
        let mut f = Vec::new();
        let mut b = Vec::new();
        for p in polys {
            split_poly(p, &best_plane, &mut cf, &mut cb, &mut f, &mut b);
        }

        let front = Self::build(f, depth + 1);
        let back = Self::build(b, depth + 1);
        Some(Box::new(Self {
            plane: best_plane,
            bounds,
            front,
            back,
        }))
    }

    fn split_all(&self, polys: Vec<Poly>) -> Vec<Poly> {
        if polys.is_empty() {
            return polys;
        }
        let mut out = Vec::new();
        let mut to_front = Vec::new();
        let mut to_back = Vec::new();
        let mut coplanar = Vec::new();

        for p in polys {
            if !p.aabb().intersects(&self.bounds) {
                out.push(p);
                continue;
            }
            let mut cf = Vec::new();
            let mut cb = Vec::new();
            split_poly(p, &self.plane, &mut cf, &mut cb, &mut to_front, &mut to_back);
            coplanar.extend(cf);
            coplanar.extend(cb);
        }

        if let Some(ref f_node) = self.front {
            out.extend(f_node.split_all(to_front));
            coplanar = f_node.split_all(coplanar);
        } else {
            out.extend(to_front);
        }
        if let Some(ref b_node) = self.back {
            out.extend(b_node.split_all(to_back));
            coplanar = b_node.split_all(coplanar);
        } else {
            out.extend(to_back);
        }
        out.extend(coplanar);
        out
    }
}

/// True spatial radius vertex welding using 3x3x3 cell neighborhood search (zero grid-boundary misses!).
/// FxHash-style hasher for integer grid keys: fast, and deterministic (no random seed). Maps hashed with it
/// are only used for keyed lookups, never iterated, so results don't depend on the hash.
#[derive(Default, Clone, Copy)]
struct GridHasher(u64);

impl std::hash::Hasher for GridHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type GridMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<GridHasher>>;

/// Every triangle edge as (undirected edge key, tag), sorted by key and then tag. `tag(ti, slot)` picks
/// what is stored per edge (slot 0, 1, 2 = edges a-b, b-c, c-a). Runs of equal keys are the triangles
/// sharing an edge, in triangle order: the same grouping and order as a BTreeMap<edge, Vec<_>>.
fn sorted_edges(indices: &[[u32; 3]], tag: impl Fn(usize, usize) -> u32) -> Vec<(u64, u32)> {
    let mut edges = Vec::with_capacity(indices.len() * 3);
    for (ti, &[a, b, c]) in indices.iter().enumerate() {
        for (slot, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            edges.push((((lo as u64) << 32) | hi as u64, tag(ti, slot)));
        }
    }
    edges.sort_unstable();
    edges
}

/// Calls `f(run)` for each run of equal keys in a sorted (key, value) list.
fn for_each_run<K: PartialEq + Copy, V>(sorted: &[(K, V)], mut f: impl FnMut(&[(K, V)])) {
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && sorted[j].0 == sorted[i].0 {
            j += 1;
        }
        f(&sorted[i..j]);
        i = j;
    }
}

fn weld_spatial(mesh: &mut TriMesh, eps: f64) {
    let eps2 = eps * eps;
    let inv = 1.0 / eps.max(1e-9);
    let mut cells: GridMap<(i64, i64, i64), Vec<u32>> = GridMap::default();
    cells.reserve(mesh.positions.len());
    let mut new_pos: Vec<[f64; 3]> = Vec::with_capacity(mesh.positions.len());
    let mut remap: Vec<u32> = vec![0; mesh.positions.len()];

    for (i, &p) in mesh.positions.iter().enumerate() {
        let cx = (p[0] * inv).floor() as i64;
        let cy = (p[1] * inv).floor() as i64;
        let cz = (p[2] * inv).floor() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &vid in list {
                            let q = new_pos[vid as usize];
                            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                            if d2 <= eps2 {
                                found = Some(vid);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let id = if let Some(vid) = found {
            vid
        } else {
            let vid = new_pos.len() as u32;
            new_pos.push(p);
            cells.entry((cx, cy, cz)).or_default().push(vid);
            vid
        };
        remap[i] = id;
    }

    let mut new_idx = Vec::with_capacity(mesh.indices.len());
    for &[a, b, c] in &mesh.indices {
        let ra = remap[a as usize];
        let rb = remap[b as usize];
        let rc = remap[c as usize];
        if ra != rb && rb != rc && rc != ra {
            let pa = Vec3::from_array(new_pos[ra as usize]);
            let pb = Vec3::from_array(new_pos[rb as usize]);
            let pc = Vec3::from_array(new_pos[rc as usize]);
            if (pb - pa).cross(pc - pa).length() > 1e-12 {
                new_idx.push([ra, rb, rc]);
            }
        }
    }
    mesh.positions = new_pos;
    mesh.indices = new_idx;
}

/// Remove duplicate triangles and cancel back-to-back opposite-winding sliver pairs.
fn clean_manifold_triangles(mesh: &mut TriMesh) {
    // Triangles grouped by their sorted vertex triple, groups in key order and triangles within a group in
    // mesh order (what a BTreeMap<key, Vec<tri>> gives, without the per-key allocations).
    let mut keyed: Vec<([u32; 3], u32)> = Vec::with_capacity(mesh.indices.len());
    for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
        if a == b || b == c || c == a {
            continue;
        }
        let mut key = [a, b, c];
        key.sort_unstable();
        keyed.push((key, ti as u32));
    }
    keyed.sort_unstable();
    let mut clean = Vec::with_capacity(mesh.indices.len());
    let tris = &mesh.indices;
    for_each_run(&keyed, |run| {
        let list = run.iter().map(|&(_, ti)| tris[ti as usize]);
        if run.len() == 1 {
            clean.push(tris[run[0].1 as usize]);
        } else {
            let ref_tri = tris[run[0].1 as usize];
            let is_same = |t: [u32; 3]| -> bool {
                t == ref_tri || t == [ref_tri[1], ref_tri[2], ref_tri[0]] || t == [ref_tri[2], ref_tri[0], ref_tri[1]]
            };
            let mut pos = 0i32;
            let mut neg = 0i32;
            let mut neg_sample = None;
            for t in list {
                if is_same(t) {
                    pos += 1;
                } else {
                    neg += 1;
                    neg_sample = Some(t);
                }
            }
            if pos > neg {
                clean.push(ref_tri);
            } else if neg > pos {
                if let Some(t) = neg_sample {
                    clean.push(t);
                }
            }
        }
    });
    mesh.indices = clean;
}

/// Prune isolated stray fin triangles (triangles with 2 free boundary edges and 1 non-manifold edge)
/// that can occasionally arise from grazing seam slivers, restoring strict 2-manifold watertightness.
fn prune_non_manifold_fins(mesh: &mut TriMesh) {
    for _ in 0..8 {
        // Number of triangles on each triangle's edges, indexed by ti * 3 + slot.
        let mut edge_cnt = vec![0usize; mesh.indices.len() * 3];
        for_each_run(&sorted_edges(&mesh.indices, |ti, slot| (ti * 3 + slot) as u32), |run| {
            for &(_, k) in run {
                edge_cnt[k as usize] = run.len();
            }
        });
        let mut removed = false;
        let mut kept = Vec::with_capacity(mesh.indices.len());
        for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
            let mut n_bnd = 0usize;
            let mut n_nm = 0usize;
            for &cnt in &edge_cnt[ti * 3..ti * 3 + 3] {
                if cnt == 1 {
                    n_bnd += 1;
                } else if cnt > 2 {
                    n_nm += 1;
                }
            }
            if n_bnd >= 2 && n_nm >= 1 {
                removed = true;
            } else {
                kept.push([a, b, c]);
            }
        }
        mesh.indices = kept;
        if !removed {
            // Only open seams need the additional paired-vertex pass. Closed
            // CSG results retain precisely their existing fast path.
            if edge_cnt.contains(&1) {
                repair_paired_boundary_vertices(mesh);
            }
            break;
        }
    }
}

/// Two independently welded seam vertices can be up to twice the weld radius
/// apart, even when all their unmatched incident edges describe the *same*
/// junction. Join only an unambiguous two-vertex pair whose complete directed
/// boundary-neighbour lists are opposites. This is not a global wider weld:
/// nearby unrelated edges, real holes, and narrow geometric details are left
/// alone. Accept the remap only if it closes the expected edges without a new
/// non-manifold edge, inverted face or degenerate triangle.
fn repair_paired_boundary_vertices(mesh: &mut TriMesh) {
    let mut adjacent: std::collections::BTreeMap<u32, Vec<(u32, bool)>> = Default::default();
    let mut boundary = 0usize;
    let mut non_manifold = 0usize;
    let edges = sorted_edges(&mesh.indices, |ti, slot| (ti * 3 + slot) as u32);
    for_each_run(&edges, |run| {
        if let [(_, tag)] = *run {
            let tri = mesh.indices[(tag / 3) as usize];
            let slot = (tag % 3) as usize;
            let (a, b) = (tri[slot], tri[(slot + 1) % 3]);
            adjacent.entry(a).or_default().push((b, true));
            adjacent.entry(b).or_default().push((a, false));
            boundary += 1;
        } else if run.len() > 2 {
            non_manifold += 1;
        }
    });
    let mut groups: std::collections::BTreeMap<Vec<u32>, Vec<u32>> = Default::default();
    for (&v, edges) in &mut adjacent {
        edges.sort_unstable();
        if edges.len() >= 2 {
            groups
                .entry(edges.iter().map(|&(n, _)| n).collect())
                .or_default()
                .push(v);
        }
    }
    let mut remap: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    let mut expected_closed = 0;
    for (neighbours, pair) in groups {
        let [a, b] = pair.as_slice() else { continue };
        let (a, b) = (*a, *b);
        if (Vec3::from_array(mesh.positions[a as usize]) - Vec3::from_array(mesh.positions[b as usize])).length()
            > 2.0 * T_JUNCTION_TOL
        {
            continue;
        }
        if !adjacent[&a]
            .iter()
            .zip(&adjacent[&b])
            .all(|(x, y)| x.0 == y.0 && x.1 != y.1)
        {
            continue;
        }
        remap[b as usize] = a;
        expected_closed += 2 * neighbours.len();
    }
    if expected_closed == 0 || expected_closed > boundary {
        return;
    }
    let mut indices = mesh.indices.clone();
    for tri in &mut indices {
        let old = *tri;
        *tri = old.map(|v| remap[v as usize]);
        if old == *tri {
            continue;
        }
        let normal = |t: [u32; 3]| {
            let [a, b, c] = t.map(|v| Vec3::from_array(mesh.positions[v as usize]));
            (b - a).cross(c - a)
        };
        let n = normal(*tri);
        if n.length() < 1e-12 || n.dot(normal(old)) <= 0.0 {
            return;
        }
    }
    let (mut new_boundary, mut new_non_manifold) = (0, 0);
    for_each_run(&sorted_edges(&indices, |_, _| 0), |run| {
        new_boundary += usize::from(run.len() == 1);
        new_non_manifold += usize::from(run.len() > 2);
    });
    if new_boundary != boundary - expected_closed || new_non_manifold > non_manifold {
        return;
    }
    // Edge-manifold alone can still hide a pinched vertex. Require the link
    // of each merged vertex to be one closed cycle (not disconnected fans).
    let merged: std::collections::BTreeSet<u32> = remap
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (i as u32 != v).then_some(v))
        .collect();
    for v in merged {
        let mut link: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
        for tri in &indices {
            if let Some(i) = tri.iter().position(|&x| x == v) {
                let a = tri[(i + 1) % 3];
                let b = tri[(i + 2) % 3];
                link.entry(a).or_default().push(b);
                link.entry(b).or_default().push(a);
            }
        }
        if link.len() < 3 || link.values().any(|ns| ns.len() != 2 || ns[0] == ns[1]) {
            return;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut stack = vec![*link.keys().next().unwrap()];
        while let Some(u) = stack.pop() {
            if seen.insert(u) {
                stack.extend(&link[&u]);
            }
        }
        if seen.len() != link.len() {
            return;
        }
    }
    // Compact vertices no longer referenced after the proven seam merge.
    // CSG computes fresh normals/UVs after this step.
    let mut compact = vec![u32::MAX; mesh.positions.len()];
    let mut positions = Vec::with_capacity(mesh.positions.len());
    for tri in &mut indices {
        for v in tri {
            let id = &mut compact[*v as usize];
            if *id == u32::MAX {
                *id = positions.len() as u32;
                positions.push(mesh.positions[*v as usize]);
            }
            *v = *id;
        }
    }
    mesh.positions = positions;
    mesh.indices = indices;
}

/// Largest distance at which a boundary vertex can count as lying on a boundary edge (a T-junction). It
/// matches the weld radius: welding moves vertices by up to that much, so true T-vertices can sit that far
/// off. v0.1.0 used 2e-4, which is larger than the features of a fine cut: the corners and diagonal
/// crossings of a 128-segment, r = 0.2 hole lie ~2e-4 from the extended lines of the neighbouring facets,
/// so they were spliced into the wrong edges and left `nm`/`bnd` seams (also hs06's `nm=2 bnd=4`).
const T_JUNCTION_TOL: f64 = 1e-5;
/// Within this distance (2x `PLANE_EPS`) a boundary vertex is on the edge without further checks.
const T_JUNCTION_EXACT: f64 = 2e-6;

/// Multi-vertex T-junction repair: splits each boundary edge at the boundary vertices lying along its
/// interior so CSG seams close watertight. A vertex between `T_JUNCTION_EXACT` and `T_JUNCTION_TOL` from
/// the edge only counts if the open boundary it sits on runs along the edge (it has a boundary neighbour on
/// the edge's line on each side of it); a vertex that merely lies near the line, such as the corner of an
/// adjacent facet of a finely segmented cylinder, is left alone.
fn repair_t_junctions(mesh: &mut TriMesh) {
    for _pass in 0..16 {
        // Boundary edges (one triangle) in edge-key order; neighbour lists are only queried.
        let mut boundary_edges = Vec::new();
        let mut boundary_nbrs: GridMap<u32, Vec<u32>> = GridMap::default();
        for_each_run(&sorted_edges(&mesh.indices, |ti, _| ti as u32), |run| {
            if let [(key, ti)] = *run {
                let (u, v) = ((key >> 32) as u32, key as u32);
                boundary_edges.push((u, v, ti as usize));
                boundary_nbrs.entry(u).or_default().push(v);
                boundary_nbrs.entry(v).or_default().push(u);
            }
        });
        if boundary_edges.is_empty() {
            break;
        }

        // Boundary vertices sorted by x, so each edge only scans the vertices inside its x-range (+- tol).
        let mut by_x: Vec<(f64, u32)> = boundary_nbrs
            .keys()
            .map(|&w| (mesh.positions[w as usize][0], w))
            .collect();
        by_x.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));

        let mut tri_splits: GridMap<usize, (usize, Vec<u32>)> = GridMap::default();

        for (u, v, ti) in boundary_edges {
            if tri_splits.contains_key(&ti) {
                continue;
            }
            let [a, b, c] = mesh.indices[ti];
            let (slot, eu, ev) = if (a == u && b == v) || (a == v && b == u) {
                (0usize, a, b)
            } else if (b == u && c == v) || (b == v && c == u) {
                (1usize, b, c)
            } else if (c == u && a == v) || (c == v && a == u) {
                (2usize, c, a)
            } else {
                continue;
            };

            let pu = Vec3::from_array(mesh.positions[eu as usize]);
            let pv = Vec3::from_array(mesh.positions[ev as usize]);
            let uv = pv - pu;
            let len2 = uv.length_sq();
            if len2 < 1e-12 {
                continue;
            }
            // Parameter along u->v and distance from the (infinite) line through u, v.
            let along = |x: u32| -> (f64, f64) {
                let px = Vec3::from_array(mesh.positions[x as usize]);
                let t = (px - pu).dot(uv) / len2;
                (t, (px - (pu + uv * t)).length())
            };

            let x_lo = pu.x.min(pv.x) - T_JUNCTION_TOL;
            let x_hi = pu.x.max(pv.x) + T_JUNCTION_TOL;
            let start = by_x.partition_point(|&(x, _)| x < x_lo);
            let mut hits: Vec<(f64, u32)> = Vec::new();
            for &(x, w) in &by_x[start..] {
                if x > x_hi {
                    break;
                }
                if w == eu || w == ev {
                    continue;
                }
                let (t, d) = along(w);
                if !(t > 1e-5 && t < 1.0 - 1e-5 && d < T_JUNCTION_TOL) {
                    continue;
                }
                if d < T_JUNCTION_EXACT {
                    hits.push((t, w));
                    continue;
                }
                let (mut before, mut after) = (false, false);
                for &x in &boundary_nbrs[&w] {
                    let (tx, dx) = along(x);
                    if dx < T_JUNCTION_TOL {
                        if tx < t {
                            before = true;
                        } else if tx > t {
                            after = true;
                        }
                    }
                }
                if before && after {
                    hits.push((t, w));
                }
            }
            if !hits.is_empty() {
                hits.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                tri_splits.insert(ti, (slot, hits.into_iter().map(|(_, w)| w).collect()));
            }
        }

        if tri_splits.is_empty() {
            break;
        }

        let mut new_indices = Vec::with_capacity(mesh.indices.len() + tri_splits.len() * 2);
        for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
            if let Some((slot, mids)) = tri_splits.get(&ti) {
                let (e0, e1, opp) = match *slot {
                    0 => (a, b, c),
                    1 => (b, c, a),
                    _ => (c, a, b),
                };
                let mut prev = e0;
                for &m in mids {
                    new_indices.push([prev, m, opp]);
                    prev = m;
                }
                new_indices.push([prev, e1, opp]);
            } else {
                new_indices.push([a, b, c]);
            }
        }
        mesh.indices = new_indices;
    }
}

/// Check if point `c` on polygon with normal `n` actually lies on a coplanar triangle of `other`.
/// Returns `Some(0)` if coplanar same-normal, `Some(2)` if coplanar opposite-normal, `None` otherwise.
fn detect_true_coplanar(c: Vec3, n: Vec3, other: &TriMesh, other_bvh: &MeshBvh) -> Option<i8> {
    let qbox = Aabb {
        min: c - Vec3::splat(1e-4),
        max: c + Vec3::splat(1e-4),
    };
    for ti in other_bvh.query_aabb(&qbox) {
        let [i0, i1, i2] = other.indices[ti];
        let a = Vec3::from_array(other.positions[i0 as usize]);
        let b = Vec3::from_array(other.positions[i1 as usize]);
        let cc = Vec3::from_array(other.positions[i2 as usize]);
        let on = (b - a).cross(cc - a).normalized();
        let dot = n.dot(on);
        if dot.abs() > 0.999 && point_triangle_dist_sq(c, a, b, cc) < 1e-10 {
            return Some(if dot > 0.0 { 0 } else { 2 });
        }
    }
    None
}

/// Recovery for a failed union with a disconnected, non-overlapping tool.
/// The regular CSG result remains the fast path. Separating closed components
/// avoids triangulating many independent coplanar intersection seams in a
/// single pass. Refuse intersecting components or any non-watertight step.
pub fn union_disjoint_components(a: &TriMesh, b: &TriMesh) -> Option<TriMesh> {
    use std::collections::BTreeMap;
    let mut parent: Vec<usize> = (0..b.positions.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for tri in &b.indices {
        let r = root(&mut parent, tri[0] as usize);
        for &v in &tri[1..] {
            let q = root(&mut parent, v as usize);
            parent[q] = r;
        }
    }
    let mut groups: BTreeMap<usize, Vec<[u32; 3]>> = BTreeMap::new();
    for tri in &b.indices {
        groups.entry(root(&mut parent, tri[0] as usize)).or_default().push(*tri);
    }
    if groups.len() < 2 || groups.len() > 128 {
        return None;
    }
    let mut components: Vec<TriMesh> = Vec::new();
    for tris in groups.into_values() {
        let mut vertices = Vec::new();
        let mut map = BTreeMap::new();
        let faces = tris
            .iter()
            .map(|f| {
                f.map(|v| {
                    *map.entry(v).or_insert_with(|| {
                        let i = vertices.len() as u32;
                        vertices.push(b.positions[v as usize]);
                        i
                    })
                })
            })
            .collect();
        let part = TriMesh::new(vertices, faces);
        if !part.is_watertight() || components.iter().any(|p| p.aabb().intersects(&part.aabb())) {
            return None;
        }
        components.push(part);
    }
    let mut result = a.clone();
    for part in components {
        result = csg_boolean(&result, &part, CsgOp::Union);
        if !result.is_watertight() {
            return None;
        }
    }
    Some(result)
}

/// BVH-localized Hybrid BSP + Generalized Winding Number Watertight CSG Boolean.
pub fn csg_boolean(a: &TriMesh, b: &TriMesh, op: CsgOp) -> TriMesh {
    if a.indices.is_empty() {
        return match op {
            CsgOp::Union => b.clone(),
            CsgOp::Difference | CsgOp::Intersect => TriMesh::default(),
        };
    }
    if b.indices.is_empty() {
        return match op {
            CsgOp::Union | CsgOp::Difference => a.clone(),
            CsgOp::Intersect => TriMesh::default(),
        };
    }

    let aabb_a = a.aabb();
    let aabb_b = b.aabb();
    if !aabb_a.intersects(&aabb_b) {
        return match op {
            CsgOp::Union => {
                let mut m = a.clone();
                m.merge(b);
                m
            }
            CsgOp::Difference => a.clone(),
            CsgOp::Intersect => TriMesh::default(),
        };
    }

    // Through cuts of straight extrusions have an exact 2D solution. Keeping the original
    // corners also avoids feeding BSP seam fragments into each subsequent cut.
    if op == CsgOp::Difference {
        if let Some(result) = prism::through_cut(a, b, aabb_a, aabb_b) {
            return result;
        }
    }

    let (bvh_a, bvh_b) = rayon::join(|| MeshBvh::build(a), || MeshBvh::build(b));
    let (ov_a_mask, ov_b_mask) = bvh_a.overlapping_tri_masks(&bvh_b, 1e-4);

    let to_poly = |mesh: &TriMesh, ti: usize| -> Option<Poly> {
        let [i0, i1, i2] = mesh.indices[ti];
        Poly::from_tri(
            Vec3::from_array(mesh.positions[i0 as usize]),
            Vec3::from_array(mesh.positions[i1 as usize]),
            Vec3::from_array(mesh.positions[i2 as usize]),
        )
    };

    let mut overlap_a = Vec::new();
    let mut untouched_a = Vec::new();
    for ti in 0..a.indices.len() {
        if let Some(p) = to_poly(a, ti) {
            if ov_a_mask[ti] {
                overlap_a.push(p);
            } else {
                untouched_a.push(p);
            }
        }
    }

    let mut overlap_b = Vec::new();
    let mut untouched_b = Vec::new();
    for ti in 0..b.indices.len() {
        if let Some(p) = to_poly(b, ti) {
            if ov_b_mask[ti] {
                overlap_b.push(p);
            } else {
                untouched_b.push(p);
            }
        }
    }

    let (bsp_b, bsp_a) = rayon::join(
        || BspNode::build(overlap_b.clone(), 0),
        || BspNode::build(overlap_a.clone(), 0),
    );

    let (mut split_a, mut split_b) = rayon::join(
        || {
            if let Some(ref tree_b) = bsp_b {
                if overlap_a.len() >= 64 {
                    overlap_a
                        .into_par_iter()
                        .chunks(32)
                        .flat_map(|chunk| tree_b.split_all(chunk))
                        .collect()
                } else {
                    tree_b.split_all(overlap_a)
                }
            } else {
                overlap_a
            }
        },
        || {
            if let Some(ref tree_a) = bsp_a {
                if overlap_b.len() >= 64 {
                    overlap_b
                        .into_par_iter()
                        .chunks(32)
                        .flat_map(|chunk| tree_a.split_all(chunk))
                        .collect()
                } else {
                    tree_a.split_all(overlap_b)
                }
            } else {
                overlap_b
            }
        },
    );
    split_a.extend(untouched_a);
    split_b.extend(untouched_b);

    // Globally exact classification via True Coplanar Detection + Generalized Winding Number
    let classify = |poly: &Poly, other: &TriMesh, other_bvh: &MeshBvh, other_aabb: &Aabb| -> i8 {
        let c = poly.centroid();
        if c.x < other_aabb.min.x - 1e-5
            || c.x > other_aabb.max.x + 1e-5
            || c.y < other_aabb.min.y - 1e-5
            || c.y > other_aabb.max.y + 1e-5
            || c.z < other_aabb.min.z - 1e-5
            || c.z > other_aabb.max.z + 1e-5
        {
            return -1; // strictly outside
        }
        if let Some(coplanar_cls) = detect_true_coplanar(c, poly.plane.normal, other, other_bvh) {
            return coplanar_cls;
        }
        let mut wn = other_bvh.classify_inside_fast(other, c);
        if (wn - 0.5).abs() < 0.08 && poly.verts.len() >= 3 {
            // Multi-point interior sample for grazing seam slivers
            let mut votes = 0i32;
            for &v in &poly.verts {
                let p = c.lerp(v, 0.25);
                if other_bvh.classify_inside_fast(other, p) > 0.5 {
                    votes += 1;
                } else {
                    votes -= 1;
                }
            }
            wn = if votes >= 0 { 1.0 } else { 0.0 };
        }
        if wn > 0.5 {
            1
        } else {
            -1
        }
    };

    let kept_a: Vec<Poly> = split_a
        .into_par_iter()
        .filter(|p| {
            let cls = classify(p, b, &bvh_b, &aabb_b);
            match op {
                CsgOp::Union => cls == -1 || cls == 0,
                CsgOp::Difference => cls == -1 || cls == 2,
                CsgOp::Intersect => cls == 1 || cls == 0,
            }
        })
        .collect();

    let kept_b: Vec<Poly> = split_b
        .into_par_iter()
        .filter_map(|mut p| {
            let cls = classify(&p, a, &bvh_a, &aabb_a);
            match op {
                CsgOp::Union => {
                    if cls == -1 {
                        Some(p)
                    } else {
                        None
                    }
                }
                CsgOp::Difference => {
                    if cls == 1 {
                        p.flip();
                        Some(p)
                    } else {
                        None
                    }
                }
                CsgOp::Intersect => {
                    if cls == 1 {
                        Some(p)
                    } else {
                        None
                    }
                }
            }
        })
        .collect();

    let mut positions = Vec::with_capacity((kept_a.len() + kept_b.len()) * 3);
    let mut indices = Vec::with_capacity((kept_a.len() + kept_b.len()) * 2);

    for poly in kept_a.into_iter().chain(kept_b.into_iter()) {
        if poly.verts.len() < 3 {
            continue;
        }
        let base = positions.len() as u32;
        for &v in &poly.verts {
            positions.push(snap(v).to_array());
        }
        for k in 1..(poly.verts.len() - 1) {
            let va = poly.verts[0];
            let vb = poly.verts[k];
            let vc = poly.verts[k + 1];
            if (vb - va).cross(vc - va).length() > 1e-12 {
                indices.push([base, base + k as u32, base + k as u32 + 1]);
            }
        }
    }

    let mut out = TriMesh::new(positions, indices);
    weld_spatial(&mut out, 1e-5);
    clean_manifold_triangles(&mut out);
    repair_t_junctions(&mut out);
    weld_spatial(&mut out, 1e-5);
    clean_manifold_triangles(&mut out);
    prune_non_manifold_fins(&mut out);
    out.ensure_outward_winding();
    out.compute_normals(35.0);
    out.compute_box_uvs();
    out
}

#[cfg(test)]
mod paired_seam_tests {
    use super::*;

    #[test]
    fn paired_seam_repairs_only_opposing_neighbour_fans() {
        // A tetrahedron whose origin is split into two representations in
        // different incident fans; only two unmatched edge pairs prove the seam.
        let base = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1.4e-5, 0., 0.]];
        let faces = vec![[4, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let mut seam = TriMesh::new(base.clone(), faces.clone());
        assert_eq!(seam.topology_stats().boundary_edges, 4);
        repair_paired_boundary_vertices(&mut seam);
        assert!(seam.topology_stats().watertight);
        assert_eq!(seam.positions.len(), 4);
        let mut gap = base.clone();
        gap[4] = [1e-4, 0., 0.];
        let mut gap = TriMesh::new(gap, faces.clone());
        repair_paired_boundary_vertices(&mut gap);
        assert_eq!(gap.indices, faces);
        assert_eq!(gap.positions.len(), 5);
        // Equally close vertices without a complete opposed boundary-neighbor
        // match must not get welded (two separate, open triangles).
        let mut open = TriMesh::new(base, vec![[0, 1, 2], [4, 2, 3]]);
        let old = open.indices.clone();
        repair_paired_boundary_vertices(&mut open);
        assert_eq!(open.indices, old);
    }
}
