use hb_ir::{Aabb, Ray, TriMesh, Vec3};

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
        Self::build_node(
            &mut nodes,
            &mut prim_indices,
            &tri_aabbs,
            &centroids,
            0,
            n,
        );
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

    /// Find all pairs `(tri_a, tri_b)` whose AABBs overlap between two BVHs.
    pub fn overlapping_pairs(&self, other: &MeshBvh) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        if self.nodes.is_empty() || other.nodes.is_empty() {
            return pairs;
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
                            if self.tri_aabbs[ta].intersects(&other.tri_aabbs[tb]) {
                                pairs.push((ta, tb));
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
        pairs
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
                    if dr < best_sq { stack.push(node.right); }
                    if dl < best_sq { stack.push(node.left); }
                } else {
                    if dl < best_sq { stack.push(node.left); }
                    if dr < best_sq { stack.push(node.right); }
                }
            }
        }
        best_sq.sqrt()
    }
}

#[inline]
fn aabb_dist_sq(bb: &Aabb, p: Vec3) -> f64 {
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
