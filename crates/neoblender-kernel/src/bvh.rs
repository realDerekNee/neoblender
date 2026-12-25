use neoblender_ir::{Aabb, Ray, TriMesh, Vec3};

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: Aabb,
    left: u32,
    right: u32,
    first_prim: u32,
    prim_count: u32,
}

#[derive(Debug, Clone)]
pub struct RayHit {
    pub t: f64,
    pub tri_idx: usize,
    pub u: f64,
    pub v: f64,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Debug, Clone)]
pub struct MeshBvh {
    nodes: Vec<BvhNode>,
    prim_indices: Vec<usize>,
    tri_aabbs: Vec<Aabb>,
}

impl MeshBvh {
    pub fn build(mesh: &TriMesh) -> Self {
        let n = mesh.indices.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                prim_indices: Vec::new(),
                tri_aabbs: Vec::new(),
            };
        }
        let mut tri_aabbs = Vec::with_capacity(n);
        let mut centroids = Vec::with_capacity(n);
        for &[ia, ib, ic] in &mesh.indices {
            let a = Vec3::from_array(mesh.positions[ia as usize]);
            let b = Vec3::from_array(mesh.positions[ib as usize]);
            let c = Vec3::from_array(mesh.positions[ic as usize]);
            let mut bb = Aabb::EMPTY;
            bb.expand_point(a);
            bb.expand_point(b);
            bb.expand_point(c);
            tri_aabbs.push(bb);
            centroids.push((a + b + c) / 3.0);
        }

        let mut prim_indices: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity(n * 2);
        Self::build_node(&mut nodes, &mut prim_indices, &tri_aabbs, &centroids, 0, n);
        Self {
            nodes,
            prim_indices,
            tri_aabbs,
        }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        prim_indices: &mut [usize],
        tri_aabbs: &[Aabb],
        centroids: &[Vec3],
        start: usize,
        end: usize,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        let mut bounds = Aabb::EMPTY;
        let mut c_bounds = Aabb::EMPTY;
        for &pi in &prim_indices[start..end] {
            bounds = bounds.merge(&tri_aabbs[pi]);
            c_bounds.expand_point(centroids[pi]);
        }
        let count = end - start;
        nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            first_prim: start as u32,
            prim_count: count as u32,
        });

        if count <= 4 {
            return node_idx;
        }

        let extent = c_bounds.size();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        if extent.axis(axis) < 1e-10 {
            return node_idx;
        }

        let split = c_bounds.min.axis(axis) + extent.axis(axis) * 0.5;
        let slice = &mut prim_indices[start..end];
        let mut mid = 0usize;
        for i in 0..slice.len() {
            if centroids[slice[i]].axis(axis) < split {
                slice.swap(i, mid);
                mid += 1;
            }
        }
        if mid == 0 || mid == slice.len() {
            mid = slice.len() / 2;
        }

        let left = Self::build_node(nodes, prim_indices, tri_aabbs, centroids, start, start + mid);
        let right = Self::build_node(nodes, prim_indices, tri_aabbs, centroids, start + mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].prim_count = 0;
        node_idx
    }

    /// Visit boxes at most `gap` apart in original index order. The BVH
    /// only prunes groups using the same signed distance as the final test.
    /// No rounding of expanded bounds at exact physical thresholds.
    pub(crate) fn nearby_boxes(boxes: &[Aabb], gap: f64, mut visit: impl FnMut(usize, usize, f64)) {
        let n = boxes.len();
        let mut check = |i: usize, j: usize| {
            let d = boxes[i].signed_distance(&boxes[j]);
            if d <= gap {
                visit(i, j, d);
            }
        };
        if n <= 32 {
            for i in 0..n {
                for j in i + 1..n {
                    check(i, j);
                }
            }
            return;
        }
        let centers: Vec<_> = boxes.iter().map(Aabb::center).collect();
        let mut ids: Vec<_> = (0..n).collect();
        let mut nodes = Vec::with_capacity(n);
        Self::build_node(&mut nodes, &mut ids, boxes, &centers, 0, n);
        let mut stack = Vec::new();
        let mut candidates = Vec::new();
        for (i, b) in boxes.iter().enumerate() {
            candidates.clear();
            stack.push(0u32);
            while let Some(idx) = stack.pop() {
                let node = &nodes[idx as usize];
                if node.bounds.signed_distance(b) > gap {
                    continue;
                }
                if node.prim_count == 0 {
                    stack.push(node.left);
                    stack.push(node.right);
                } else {
                    let at = node.first_prim as usize;
                    candidates.extend(
                        ids[at..at + node.prim_count as usize]
                            .iter()
                            .copied()
                            .filter(|&j| j > i),
                    );
                }
            }
            candidates.sort_unstable();
            for &j in &candidates {
                check(i, j);
            }
        }
    }

    pub fn bounds(&self) -> Aabb {
        self.nodes.first().map(|n| n.bounds).unwrap_or(Aabb::EMPTY)
    }

    pub fn raycast(&self, mesh: &TriMesh, ray: &Ray, t_min: f64, mut t_max: f64) -> Option<RayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<RayHit> = None;
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.bounds.intersect_ray(ray, t_min, t_max).is_none() {
                continue;
            }
            if node.prim_count > 0 {
                let start = node.first_prim as usize;
                let end = start + node.prim_count as usize;
                for &ti in &self.prim_indices[start..end] {
                    let [ia, ib, ic] = mesh.indices[ti];
                    let v0 = Vec3::from_array(mesh.positions[ia as usize]);
                    let v1 = Vec3::from_array(mesh.positions[ib as usize]);
                    let v2 = Vec3::from_array(mesh.positions[ic as usize]);
                    if let Some((t, u, v)) = ray.intersect_triangle(v0, v1, v2, t_min, t_max) {
                        t_max = t;
                        best = Some(RayHit {
                            t,
                            tri_idx: ti,
                            u,
                            v,
                            point: ray.at(t),
                            normal: (v1 - v0).cross(v2 - v0).normalized(),
                        });
                    }
                }
            } else {
                if sp + 2 <= stack.len() {
                    stack[sp] = node.left;
                    stack[sp + 1] = node.right;
                    sp += 2;
                }
            }
        }
        best
    }

    /// Collect all triangle indices in `self` whose AABB overlaps `query_box`.
    pub fn query_aabb(&self, query_box: &Aabb) -> Vec<usize> {
        let mut out = Vec::new();
        if self.nodes.is_empty() || !query_box.is_valid() {
            return out;
        }
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if !node.bounds.intersects(query_box) {
                continue;
            }
            if node.prim_count > 0 {
                let s = node.first_prim as usize;
                let e = s + node.prim_count as usize;
                for &ti in &self.prim_indices[s..e] {
                    if self.tri_aabbs[ti].intersects(query_box) {
                        out.push(ti);
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        out
    }

    /// Mark all triangles in `self` and `other` whose AABBs (inflated by `eps`) overlap at least one
    /// triangle in the opposite mesh. Triangles not marked cannot intersect the opposite surface.
    pub fn overlapping_tri_masks(&self, other: &MeshBvh, eps: f64) -> (Vec<bool>, Vec<bool>) {
        let mut mask_a = vec![false; self.tri_aabbs.len()];
        let mut mask_b = vec![false; other.tri_aabbs.len()];
        if self.nodes.is_empty() || other.nodes.is_empty() {
            return (mask_a, mask_b);
        }
        let touches = |a: &Aabb, b: &Aabb| -> bool {
            a.min.x <= b.max.x + eps
                && a.max.x + eps >= b.min.x
                && a.min.y <= b.max.y + eps
                && a.max.y + eps >= b.min.y
                && a.min.z <= b.max.z + eps
                && a.max.z + eps >= b.min.z
        };
        let mut stack = vec![(0u32, 0u32)];
        while let Some((ia, ib)) = stack.pop() {
            let na = &self.nodes[ia as usize];
            let nb = &other.nodes[ib as usize];
            if !touches(&na.bounds, &nb.bounds) {
                continue;
            }
            let a_leaf = na.prim_count > 0;
            let b_leaf = nb.prim_count > 0;
            match (a_leaf, b_leaf) {
                (true, true) => {
                    let sa = na.first_prim as usize;
                    let sb = nb.first_prim as usize;
                    for &ta in &self.prim_indices[sa..sa + na.prim_count as usize] {
                        let ba = &self.tri_aabbs[ta];
                        for &tb in &other.prim_indices[sb..sb + nb.prim_count as usize] {
                            if touches(ba, &other.tri_aabbs[tb]) {
                                mask_a[ta] = true;
                                mask_b[tb] = true;
                            }
                        }
                    }
                }
                (true, false) => {
                    stack.push((ia, nb.left));
                    stack.push((ia, nb.right));
                }
                (false, true) => {
                    stack.push((na.left, ib));
                    stack.push((na.right, ib));
                }
                (false, false) => {
                    if na.bounds.surface_area() > nb.bounds.surface_area() {
                        stack.push((na.left, ib));
                        stack.push((na.right, ib));
                    } else {
                        stack.push((ia, nb.left));
                        stack.push((ia, nb.right));
                    }
                }
            }
        }
        (mask_a, mask_b)
    }

    /// Find all pairs `(tri_a, tri_b)` whose AABBs overlap between two BVHs.
    pub fn overlapping_pairs(&self, other: &MeshBvh) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        self.visit_overlaps(other, |a, b| {
            pairs.push((a, b));
            true
        });
        pairs
    }

    pub(crate) fn buffer_bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<BvhNode>()
            + self.prim_indices.capacity() * std::mem::size_of::<usize>()
            + self.tri_aabbs.capacity() * std::mem::size_of::<Aabb>()
    }

    /// Visit overlapping triangles in traversal order until the visitor returns false.
    pub(crate) fn visit_overlaps(&self, other: &MeshBvh, mut visit: impl FnMut(usize, usize) -> bool) {
        if self.nodes.is_empty() || other.nodes.is_empty() {
            return;
        }
        let mut stack = vec![(0u32, 0u32)];
        while let Some((ia, ib)) = stack.pop() {
            let na = &self.nodes[ia as usize];
            let nb = &other.nodes[ib as usize];
            if !na.bounds.intersects(&nb.bounds) {
                continue;
            }
            let a_leaf = na.prim_count > 0;
            let b_leaf = nb.prim_count > 0;
            match (a_leaf, b_leaf) {
                (true, true) => {
                    let sa = na.first_prim as usize;
                    let sb = nb.first_prim as usize;
                    for &ta in &self.prim_indices[sa..sa + na.prim_count as usize] {
                        for &tb in &other.prim_indices[sb..sb + nb.prim_count as usize] {
                            if self.tri_aabbs[ta].intersects(&other.tri_aabbs[tb]) && !visit(ta, tb) {
                                return;
                            }
                        }
                    }
                }
                (true, false) => {
                    stack.push((ia, nb.left));
                    stack.push((ia, nb.right));
                }
                (false, true) => {
                    stack.push((na.left, ib));
                    stack.push((na.right, ib));
                }
                (false, false) => {
                    if na.bounds.surface_area() > nb.bounds.surface_area() {
                        stack.push((na.left, ib));
                        stack.push((na.right, ib));
                    } else {
                        stack.push((ia, nb.left));
                        stack.push((ia, nb.right));
                    }
                }
            }
        }
    }

    /// Fast O(log N) inside/outside classification via BVH ray-parity, automatically falling back
    /// to exact Generalized Winding Number whenever the ray grazes a triangle, edge, or vertex.
    pub fn classify_inside_fast(&self, mesh: &TriMesh, p: Vec3) -> f64 {
        self.crossings::<false>(mesh, p)
    }

    /// Signed crossings preserve nesting and inward shells. Only for
    /// closed oriented surfaces certified by topology_with_orientation,
    /// with the point away from the surface. Otherwise integrate directly.
    pub(crate) fn oriented_winding(&self, mesh: &TriMesh, p: Vec3) -> f64 {
        self.crossings::<true>(mesh, p)
    }

    fn crossings<const SIGNED: bool>(&self, mesh: &TriMesh, p: Vec3) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        // Irrational ray direction avoids axis-aligned mesh seams.
        let dir = Vec3::new(
            0.577_350_269_189_625_8,
            0.707_106_781_186_547_5,
            0.408_248_290_463_863_1,
        );
        let ray = Ray::new(p, dir);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        let mut hits = 0i64;
        let mut hit_ts: [f64; 32] = [0.0; 32];
        let mut n_ts = 0usize;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.bounds.intersect_ray(&ray, 0.0, f64::INFINITY).is_none() {
                continue;
            }
            if node.prim_count > 0 {
                let s = node.first_prim as usize;
                let e = s + node.prim_count as usize;
                for &ti in &self.prim_indices[s..e] {
                    let [ia, ib, ic] = mesh.indices[ti];
                    let v0 = Vec3::from_array(mesh.positions[ia as usize]);
                    let v1 = Vec3::from_array(mesh.positions[ib as usize]);
                    let v2 = Vec3::from_array(mesh.positions[ic as usize]);
                    let e1 = v1 - v0;
                    let e2 = v2 - v0;
                    let h = ray.dir.cross(e2);
                    let a = e1.dot(h);
                    if SIGNED && (!a.is_finite() || a.abs() < 1e-12) {
                        return Self::winding_number(mesh, p);
                    }
                    if a.abs() < 1e-12 {
                        continue;
                    }
                    let f = 1.0 / a;
                    let sv = ray.origin - v0;
                    let u = f * sv.dot(h);
                    if !(-1e-4..=1.0 + 1e-4).contains(&u) {
                        continue;
                    }
                    let q = sv.cross(e1);
                    let v = f * ray.dir.dot(q);
                    if v < -1e-4 || u + v > 1.0 + 1e-4 {
                        continue;
                    }
                    let t = f * e2.dot(q);
                    if t < -1e-6 {
                        continue;
                    }
                    // Ambiguous: point is near surface, ray hits near triangle edge/vertex, or grazing angle.
                    let n = e1.cross(e2);
                    let nlen = n.length();
                    let grazing = nlen < 1e-12 || (n.dot(ray.dir).abs() / nlen) < 1e-3;
                    let near_edge = u < 1e-4 || v < 1e-4 || (u + v) > 1.0 - 1e-4;
                    if t < 1e-4 || grazing || near_edge {
                        return Self::winding_number(mesh, p);
                    }
                    // Check duplicate hit distance (shared seam)
                    for &prev_t in &hit_ts[..n_ts] {
                        if (t - prev_t).abs() < 1e-6 {
                            return Self::winding_number(mesh, p);
                        }
                    }
                    if n_ts < hit_ts.len() {
                        hit_ts[n_ts] = t;
                        n_ts += 1;
                    }
                    // a is -normal.dot(dir): an outward crossing adds one.
                    hits += if SIGNED && a > 0.0 { -1 } else { 1 };
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left;
                stack[sp + 1] = node.right;
                sp += 2;
            } else {
                return Self::winding_number(mesh, p);
            }
        }
        if SIGNED {
            hits as f64
        } else if hits & 1 == 1 {
            1.0
        } else {
            0.0
        }
    }

    /// Exact Generalized Winding Number via Van Oosterom-Strackee solid angle formula.
    /// Returns ~1.0 inside a watertight outward-oriented mesh, ~0.0 outside, ~0.5 on boundary.
    pub fn winding_number(mesh: &TriMesh, p: Vec3) -> f64 {
        let mut total_omega = 0.0;
        for &[ia, ib, ic] in &mesh.indices {
            let a = Vec3::from_array(mesh.positions[ia as usize]) - p;
            let b = Vec3::from_array(mesh.positions[ib as usize]) - p;
            let c = Vec3::from_array(mesh.positions[ic as usize]) - p;
            let la = a.length();
            let lb = b.length();
            let lc = c.length();
            if la < 1e-12 || lb < 1e-12 || lc < 1e-12 {
                return 0.5;
            }
            let num = a.dot(b.cross(c));
            let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
            total_omega += 2.0 * num.atan2(den);
        }
        total_omega / (4.0 * std::f64::consts::PI)
    }

    /// Minimum Euclidean distance from a point to the closest point on any triangle.
    pub fn closest_distance(&self, mesh: &TriMesh, p: Vec3) -> f64 {
        if self.nodes.is_empty() {
            return f64::INFINITY;
        }
        let mut best_sq = f64::INFINITY;
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if aabb_dist_sq(&node.bounds, p) >= best_sq {
                continue;
            }
            if node.prim_count > 0 {
                let s = node.first_prim as usize;
                for &ti in &self.prim_indices[s..s + node.prim_count as usize] {
                    let [ia, ib, ic] = mesh.indices[ti];
                    let a = Vec3::from_array(mesh.positions[ia as usize]);
                    let b = Vec3::from_array(mesh.positions[ib as usize]);
                    let c = Vec3::from_array(mesh.positions[ic as usize]);
                    let d2 = point_triangle_dist_sq(p, a, b, c);
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
            } else {
                let dl = aabb_dist_sq(&self.nodes[node.left as usize].bounds, p);
                let dr = aabb_dist_sq(&self.nodes[node.right as usize].bounds, p);
                if dl < dr {
                    if dr < best_sq {
                        stack.push(node.right);
                    }
                    if dl < best_sq {
                        stack.push(node.left);
                    }
                } else {
                    if dl < best_sq {
                        stack.push(node.left);
                    }
                    if dr < best_sq {
                        stack.push(node.right);
                    }
                }
            }
        }
        best_sq.sqrt()
    }

    /// Call `hit(tri, t)` for every triangle the ray crosses with `t >= t_min` (in no particular order).
    pub fn ray_hits_all(&self, mesh: &TriMesh, ray: &Ray, t_min: f64, mut hit: impl FnMut(usize, f64)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if node.bounds.intersect_ray(ray, t_min, f64::INFINITY).is_none() {
                continue;
            }
            if node.prim_count > 0 {
                let s = node.first_prim as usize;
                for &ti in &self.prim_indices[s..s + node.prim_count as usize] {
                    let [a, b, c] = mesh.indices[ti].map(|i| Vec3::from_array(mesh.positions[i as usize]));
                    if let Some((t, _, _)) = ray.intersect_triangle(a, b, c, t_min, f64::INFINITY) {
                        hit(ti, t);
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }

    /// Branch-and-bound search for the closest triangle pair between `self` and `other`. `tri_pair(ta, tb)` returns
    /// the squared distance of one pair (and records whatever the caller needs); node pairs whose boxes are
    /// already farther apart than the best pair are skipped, nearest boxes first. Returns the best squared
    /// distance (infinity when either tree is empty). Exact as long as `tri_pair` is.
    pub fn nearest_pair_search(&self, other: &MeshBvh, tri_pair: impl FnMut(usize, usize) -> f64) -> f64 {
        self.nearest_below(other, f64::INFINITY, tri_pair)
    }

    /// As above, capped at a supplied squared distance. Used for physical
    /// clearances where a larger gap cannot appear in the contact graph.
    pub(crate) fn nearest_below(
        &self,
        other: &MeshBvh,
        mut best: f64,
        mut tri_pair: impl FnMut(usize, usize) -> f64,
    ) -> f64 {
        if self.nodes.is_empty() || other.nodes.is_empty() {
            return best;
        }
        let mut stack = vec![(
            0u32,
            0u32,
            aabb_aabb_dist_sq(&self.nodes[0].bounds, &other.nodes[0].bounds),
        )];
        while let Some((ia, ib, lower)) = stack.pop() {
            if lower >= best {
                continue;
            }
            let (na, nb) = (&self.nodes[ia as usize], &other.nodes[ib as usize]);
            let (a_leaf, b_leaf) = (na.prim_count > 0, nb.prim_count > 0);
            if a_leaf && b_leaf {
                let (sa, sb) = (na.first_prim as usize, nb.first_prim as usize);
                for &ta in &self.prim_indices[sa..sa + na.prim_count as usize] {
                    for &tb in &other.prim_indices[sb..sb + nb.prim_count as usize] {
                        if aabb_aabb_dist_sq(&self.tri_aabbs[ta], &other.tri_aabbs[tb]) >= best {
                            continue;
                        }
                        best = best.min(tri_pair(ta, tb));
                        if best == 0.0 {
                            return 0.0;
                        }
                    }
                }
                continue;
            }
            // Split the larger (or the only inner) node; push the farther child first so the nearer pops first.
            let split_a = !a_leaf && (b_leaf || na.bounds.surface_area() >= nb.bounds.surface_area());
            let pairs = if split_a {
                [(na.left, ib), (na.right, ib)]
            } else {
                [(ia, nb.left), (ia, nb.right)]
            };
            let mut kids = pairs.map(|(x, y)| {
                let d = aabb_aabb_dist_sq(&self.nodes[x as usize].bounds, &other.nodes[y as usize].bounds);
                (x, y, d)
            });
            if kids[0].2 < kids[1].2 {
                kids.swap(0, 1);
            }
            for k in kids {
                if k.2 < best {
                    stack.push(k);
                }
            }
        }
        best
    }
}

#[inline]
fn aabb_aabb_dist_sq(a: &Aabb, b: &Aabb) -> f64 {
    let gap = |lo_a: f64, hi_a: f64, lo_b: f64, hi_b: f64| (lo_b - hi_a).max(lo_a - hi_b).max(0.0);
    let dx = gap(a.min.x, a.max.x, b.min.x, b.max.x);
    let dy = gap(a.min.y, a.max.y, b.min.y, b.max.y);
    let dz = gap(a.min.z, a.max.z, b.min.z, b.max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline]
pub(crate) fn aabb_dist_sq(bb: &Aabb, p: Vec3) -> f64 {
    let dx = (bb.min.x - p.x).max(0.0).max(p.x - bb.max.x);
    let dy = (bb.min.y - p.y).max(0.0).max(p.y - bb.max.y);
    let dz = (bb.min.z - p.z).max(0.0).max(p.z - bb.max.z);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle ABC to point P (Real-Time Collision Detection, Ericson).
pub fn point_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (p - a).length_sq();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (p - b).length_sq();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return (p - q).length_sq();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (p - c).length_sq();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return (p - q).length_sq();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return (p - q).length_sq();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = a + ab * v + ac * w;
    (p - q).length_sq()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_sphere;

    #[test]
    fn nearby_boxes_match_full_scans_and_keep_order_at_physical_thresholds() {
        let mut seed = 31_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / (u32::MAX as f64)
        };
        for scale in [0.001, 1.0, 25.4, 1000.0] {
            let gap = 0.025 * scale;
            let mut boxes = vec![
                Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::ZERO
                };
                33
            ];
            boxes.push(Aabb {
                min: Vec3::X * gap,
                max: Vec3::X * gap,
            });
            boxes.push(Aabb {
                min: Vec3::X * f64::from_bits(gap.to_bits() + 1),
                max: Vec3::X * 2.0 * gap,
            });
            boxes.push(Aabb {
                min: Vec3::new(-2., -2., -0.1) * scale,
                max: Vec3::new(2., 2., 0.) * scale,
            });
            for _ in 0..384 {
                let p = Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5) * scale;
                let span = Vec3::new(random(), random(), random()) * (0.2 * scale);
                boxes.push(Aabb {
                    min: p - span,
                    max: p + span,
                });
            }
            for n in [0, 1, 12, 32, 33, boxes.len()] {
                let mut reference = Vec::new();
                for i in 0..n {
                    for j in i + 1..n {
                        let d = boxes[i].signed_distance(&boxes[j]);
                        if d <= gap {
                            reference.push((i, j, d.to_bits()));
                        }
                    }
                }
                let mut actual = Vec::new();
                MeshBvh::nearby_boxes(&boxes[..n], gap, |i, j, d| actual.push((i, j, d.to_bits())));
                assert_eq!(actual, reference);
            }
        }
    }

    #[test]
    fn overlap_visitor_stops_without_materializing_the_other_pairs() {
        let mut mesh = make_sphere(1., 12, 8);
        mesh.indices = vec![mesh.indices[0]; 1024];
        let bvh = MeshBvh::build(&mesh);
        let mut seen = Vec::new();
        bvh.visit_overlaps(&bvh, |i, j| {
            seen.push((i, j));
            seen.len() < 9
        });
        assert_eq!(seen, (0..9).map(|j| (0, j)).collect::<Vec<_>>());
        assert_eq!(MeshBvh::build(&TriMesh::default()).overlapping_pairs(&bvh), vec![]);
    }

    #[test]
    fn signed_crossings_match_solid_angles_for_nested_inverted_and_mirrored_shells() {
        use neoblender_ir::Mat4;
        let outer = make_sphere(1., 24, 12);
        let inner = make_sphere(0.45, 14, 8);
        let mut seed = 95u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as f64 / u32::MAX as f64 * 2.4 - 1.2
        };
        for (reverse_outer, reverse_inner, reflected, expected) in [
            (false, false, false, 2.),
            (false, true, false, 0.),
            (true, true, false, -2.),
            (false, false, true, 2.),
        ] {
            let shell = |m: &TriMesh, reverse: bool| {
                let mut s = m.clone();
                if reverse {
                    for face in &mut s.indices {
                        face.swap(0, 1);
                    }
                }
                s
            };
            let mut m = shell(&outer, reverse_outer);
            m.merge(&shell(&inner, reverse_inner));
            if reflected {
                m.transform(&Mat4::from_scale(Vec3::new(-0.7, 1.5, 1.1)));
            }
            assert!(m.topology_with_orientation().1);
            let tree = MeshBvh::build(&m);
            assert!((tree.oriented_winding(&m, Vec3::ZERO) - expected).abs() < 1e-9);
            for _ in 0..512 {
                let p = Vec3::new(random(), random(), random());
                let expected = MeshBvh::winding_number(&m, p);
                let actual = tree.oriented_winding(&m, p);
                assert!((expected - actual).abs() < 1e-9, "{p:?} {actual} {expected}");
            }
        }
    }

    #[test]
    fn axis_aligned_rays_hit_spheres_through_the_bvh() {
        // A camera on an axis aimed at a sphere's centre passes vertices a hair off its line (cos(90°) = 6e-17):
        // with a finite stand-in for 1/0 in the ray, 44% of these rays skipped the BVH nodes they pass through
        // (`light_rig` retried them with a tilted ray).
        let mut rays = 0;
        for segs in [8u32, 16, 24, 48, 64] {
            for rings in [6u32, 10, 16, 32] {
                for (r, c) in [(1.0, Vec3::ZERO), (0.18, Vec3::new(0.0, 0.0, 0.62))] {
                    let m = make_sphere(r, segs, rings).transformed(&neoblender_ir::Mat4::from_translation(c));
                    let bvh = MeshBvh::build(&m);
                    for d in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
                        for dist in [2.0, 3.0, 5.0, 10.0, 20.0] {
                            let ray = Ray::new(c - d * dist, d);
                            let hit = bvh.raycast(&m, &ray, 0.0, f64::INFINITY);
                            let t = hit.map(|h| h.t).unwrap_or(f64::NAN);
                            // The polygon sits inside the sphere: the hit is at most r and (6 rings) at least 0.7 r
                            // from the centre.
                            assert!(
                                t >= dist - r - 1e-9 && t <= dist - 0.7 * r,
                                "sphere({r}, {segs}, {rings}) from {:?}: {t}",
                                ray.origin
                            );
                            rays += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(rays, 1200);
    }
}
