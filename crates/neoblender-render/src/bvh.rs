use neoblender_ir::{Aabb, Camera, EvaluatedFrame, Mat4, Material, Scene, Vec3};
use std::collections::HashMap;

mod still;

#[derive(Debug, Clone, Copy)]
#[cfg_attr(test, derive(PartialEq))]
pub struct PackedTri {
    pub v0: [f32; 3],
    pub e1: [f32; 3],
    pub e2: [f32; 3],
    pub n0: [f32; 3],
    pub n1: [f32; 3],
    pub n2: [f32; 3],
    pub geo_n: [f32; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    pub extra_uv: [[f32; 2]; 3],
    pub mat_idx: u32,
    pub obj_idx: u32,
}

impl PackedTri {
    #[inline]
    pub fn aabb(&self) -> ([f32; 3], [f32; 3]) {
        let v1 = [
            self.v0[0] + self.e1[0],
            self.v0[1] + self.e1[1],
            self.v0[2] + self.e1[2],
        ];
        let v2 = [
            self.v0[0] + self.e2[0],
            self.v0[1] + self.e2[1],
            self.v0[2] + self.e2[2],
        ];
        let bmin = [
            self.v0[0].min(v1[0]).min(v2[0]),
            self.v0[1].min(v1[1]).min(v2[1]),
            self.v0[2].min(v1[2]).min(v2[2]),
        ];
        let bmax = [
            self.v0[0].max(v1[0]).max(v2[0]),
            self.v0[1].max(v1[1]).max(v2[1]),
            self.v0[2].max(v1[2]).max(v2[2]),
        ];
        (bmin, bmax)
    }

    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        [
            self.v0[0] + (self.e1[0] + self.e2[0]) * (1.0 / 3.0),
            self.v0[1] + (self.e1[1] + self.e2[1]) * (1.0 / 3.0),
            self.v0[2] + (self.e1[2] + self.e2[2]) * (1.0 / 3.0),
        ]
    }

    #[inline]
    pub fn interpolate_normal(&self, u: f32, v: f32) -> [f32; 3] {
        let w = 1.0 - u - v;
        let nx = w * self.n0[0] + u * self.n1[0] + v * self.n2[0];
        let ny = w * self.n0[1] + u * self.n1[1] + v * self.n2[1];
        let nz = w * self.n0[2] + u * self.n1[2] + v * self.n2[2];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-7 {
            [nx / len, ny / len, nz / len]
        } else {
            self.geo_n
        }
    }

    #[inline]
    pub fn interpolate_uv(&self, u: f32, v: f32) -> [f64; 2] {
        let w = 1.0 - u - v;
        [
            (w * self.uv0[0] + u * self.uv1[0] + v * self.uv2[0]) as f64,
            (w * self.uv0[1] + u * self.uv1[1] + v * self.uv2[1]) as f64,
        ]
    }
}

/// Cache-friendly 32-byte BVH node.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BvhNode {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct RayHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_idx: u32,
}

/// Flat-array Binned SAH Bounding Volume Hierarchy.
#[derive(Debug, Clone)]
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub tris: Vec<PackedTri>,
}

#[derive(Clone, Copy)]
struct BuildPrim {
    tri_idx: u32,
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
}

#[derive(Clone, Copy)]
struct Bin {
    bmin: [f32; 3],
    bmax: [f32; 3],
    count: u32,
}

impl Bin {
    const EMPTY: Self = Self {
        bmin: [f32::INFINITY; 3],
        bmax: [f32::NEG_INFINITY; 3],
        count: 0,
    };

    #[inline]
    fn grow(&mut self, bmin: [f32; 3], bmax: [f32; 3]) {
        self.bmin = min3(self.bmin, bmin);
        self.bmax = max3(self.bmax, bmax);
        self.count += 1;
    }

    #[inline]
    fn grow_bin(&mut self, other: &Bin) {
        if other.count > 0 {
            self.bmin = min3(self.bmin, other.bmin);
            self.bmax = max3(self.bmax, other.bmax);
            self.count += other.count;
        }
    }
}

#[inline]
fn min3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline]
fn max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[inline]
fn half_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let dx = (bmax[0] - bmin[0]).max(0.0);
    let dy = (bmax[1] - bmin[1]).max(0.0);
    let dz = (bmax[2] - bmin[2]).max(0.0);
    dx * dy + dy * dz + dz * dx
}

const SAH_BINS: usize = 12;

// A 1e12 sentinel for parallel directions can truncate a long ray inside
// a narrow slab. Saturate only reciprocals that would be infinite. This
// preserves the sign of -0 and avoids zero times infinity at slab endpoints.
#[inline]
pub(crate) fn ray_inverse(d: [f32; 3]) -> [f32; 3] {
    d.map(|x| x.recip().clamp(-f32::MAX, f32::MAX))
}

impl Bvh {
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            tris: Vec::new(),
        }
    }

    pub fn build(raw_tris: Vec<PackedTri>) -> Self {
        if crate::renderer_core_enabled() {
            Self::build_core(raw_tris)
        } else {
            Self::build_impl::<false>(raw_tris, None)
        }
    }

    /// Parallel triangle SAH and conservative bounds for the optional renderer.
    pub fn build_core(raw_tris: Vec<PackedTri>) -> Self {
        Self::build_impl::<true>(raw_tris, None)
    }

    fn build_impl<const CORE: bool>(raw_tris: Vec<PackedTri>, order: Option<&mut Vec<u32>>) -> Self {
        if raw_tris.is_empty() {
            return Self::empty();
        }
        let n = raw_tris.len();
        let mut prims: Vec<BuildPrim> = raw_tris
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let (bmin, bmax) = t.aabb();
                BuildPrim {
                    tri_idx: i as u32,
                    bmin,
                    bmax,
                    centroid: t.centroid(),
                }
            })
            .collect();

        let mut nodes = Vec::with_capacity(n * 2);
        nodes.push(BvhNode {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: n as u32,
        });

        // Modified from Rattle fast/src/plan.rt (Anthropic PBC, 2026, Apache-2.0).
        // See THIRD_PARTY_NOTICES.md. A split owns disjoint slices, with one
        // temporary node arena for the right child only when both jobs are large.
        Self::subdivide::<CORE>(0, 0, &mut prims, &mut nodes, 0, n / 256 + 1000);

        if let Some(order) = order {
            order.extend(prims.iter().map(|p| p.tri_idx));
        }
        // Reorder triangles into contiguous leaf order for cache locality
        let mut ordered = Vec::with_capacity(n);
        for p in &prims {
            ordered.push(raw_tris[p.tri_idx as usize]);
        }

        Self { nodes, tris: ordered }
    }

    fn subdivide<const CORE: bool>(
        node_idx: usize,
        start: usize,
        prims: &mut [BuildPrim],
        nodes: &mut Vec<BvhNode>,
        depth: usize,
        threshold: usize,
    ) {
        let count = prims.len();
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let mut cmin = [f32::INFINITY; 3];
        let mut cmax = [f32::NEG_INFINITY; 3];

        for p in prims.iter() {
            bmin = min3(bmin, p.bmin);
            bmax = max3(bmax, p.bmax);
            cmin = min3(cmin, p.centroid);
            cmax = max3(cmax, p.centroid);
        }

        nodes[node_idx].aabb_min = bmin;
        nodes[node_idx].aabb_max = bmax;
        if CORE {
            // A signed-zero component on a slab face would otherwise give
            // t_far = 0 for rays entering the other axes at positive t.
            // Pad the traversal bounds only, keeping SAH and leaf order stable.
            for a in 0..3 {
                let e = 4. * f32::EPSILON * bmin[a].abs().max(bmax[a].abs()).max(0.001);
                nodes[node_idx].aabb_min[a] -= e;
                nodes[node_idx].aabb_max[a] += e;
            }
        }

        if count <= 2 {
            nodes[node_idx].left_or_first = start as u32;
            nodes[node_idx].tri_count = count as u32;
            return;
        }

        let parent_area = half_area(bmin, bmax).max(1e-12);
        let leaf_cost = count as f32;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;

        // Fuse the three binning passes on large nodes. Small nodes often
        // have a degenerate axis, so keep the cheap scalar path for them.
        let fused = CORE && count >= 128;
        let mut all = [[Bin::EMPTY; SAH_BINS]; 3];
        if fused {
            let scales: [f32; 3] = std::array::from_fn(|a| SAH_BINS as f32 / (cmax[a] - cmin[a]).max(1e-6));
            for p in prims.iter() {
                for a in 0..3 {
                    let b = (((p.centroid[a] - cmin[a]) * scales[a]) as usize).min(SAH_BINS - 1);
                    all[a][b].grow(p.bmin, p.bmax);
                }
            }
        }
        for axis in 0..3 {
            let extent = cmax[axis] - cmin[axis];
            if extent < 1e-6 {
                continue;
            }
            let bins = &mut all[axis];
            if !fused {
                let scale = (SAH_BINS as f32) / extent;
                for p in prims.iter() {
                    let b = (((p.centroid[axis] - cmin[axis]) * scale) as usize).min(SAH_BINS - 1);
                    bins[b].grow(p.bmin, p.bmax);
                }
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_cnt = [0u32; SAH_BINS - 1];
            let mut acc_l = Bin::EMPTY;
            for i in 0..(SAH_BINS - 1) {
                acc_l.grow_bin(&bins[i]);
                left_cnt[i] = acc_l.count;
                left_area[i] = if acc_l.count > 0 {
                    half_area(acc_l.bmin, acc_l.bmax)
                } else {
                    0.0
                };
            }

            let mut acc_r = Bin::EMPTY;
            for i in (0..(SAH_BINS - 1)).rev() {
                acc_r.grow_bin(&bins[i + 1]);
                let rc = acc_r.count;
                let lc = left_cnt[i];
                if lc > 0 && rc > 0 {
                    let ra = half_area(acc_r.bmin, acc_r.bmax);
                    let cost = 0.5 + (left_area[i] * lc as f32 + ra * rc as f32) / parent_area;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split_pos = cmin[axis] + extent * ((i + 1) as f32 / SAH_BINS as f32);
                    }
                }
            }
        }

        if best_cost >= leaf_cost && count <= 4 {
            nodes[node_idx].left_or_first = start as u32;
            nodes[node_idx].tri_count = count as u32;
            return;
        }

        // After 28 arbitrary cuts force balanced halves. u32 triangle counts
        // need at most 32 more levels, below the binary stack's 64 slots.
        let mid = if best_cost.is_finite() && (!CORE || depth < 28) {
            let slice = &mut *prims;
            let mut i = 0usize;
            let mut j = count;
            while i < j {
                if slice[i].centroid[best_axis] < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    slice.swap(i, j);
                }
            }
            if i == 0 || i == count {
                start + count / 2
            } else {
                start + i
            }
        } else {
            // Degenerate coincident centroids: split in half
            start + count / 2
        };

        let left_count = mid - start;
        let right_count = count - left_count;

        let left_idx = nodes.len();
        let dummy = BvhNode {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: 0,
        };
        nodes.push(dummy);
        nodes.push(dummy);

        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].tri_count = 0;

        let (left, right) = prims.split_at_mut(left_count);
        if CORE && left_count.min(right_count) > threshold {
            let mut more = Vec::with_capacity(right_count * 2);
            more.push(dummy);
            rayon::join(
                || Self::subdivide::<CORE>(left_idx, start, left, nodes, depth + 1, threshold),
                || Self::subdivide::<CORE>(0, mid, right, &mut more, depth + 1, threshold),
            );
            // The right root's sibling slot is already reserved. Only interior
            // pointers refer to the local arena. Leaf offsets are global.
            let shift = (nodes.len() - 1) as u32;
            for node in &mut more {
                if node.tri_count == 0 {
                    node.left_or_first += shift;
                }
            }
            nodes[left_idx + 1] = more[0];
            nodes.extend_from_slice(&more[1..]);
        } else {
            Self::subdivide::<CORE>(left_idx, start, left, nodes, depth + 1, threshold);
            Self::subdivide::<CORE>(left_idx + 1, mid, right, nodes, depth + 1, threshold);
        }
    }

    /// Build BVH, material palette, and object ID table from a `Scene` and `EvaluatedFrame`.
    pub fn from_scene(scene: &Scene, frame: &EvaluatedFrame) -> (Self, Vec<Material>, Vec<String>) {
        let (tris, materials, obj_ids) = flatten_scene_tris(scene, frame);
        (Self::build(tris), materials, obj_ids)
    }

    /// Closest-hit ray intersection using front-to-back ordered stack traversal.
    #[inline]
    pub fn intersect(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, mut t_max: f32) -> Option<RayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = ray_inverse(dir);

        if intersect_aabb_dist(&self.nodes[0], origin, inv_dir, t_min, t_max).is_none() {
            return None;
        }

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut curr = 0u32;
        let mut best: Option<RayHit> = None;

        loop {
            let node = &self.nodes[curr as usize];
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for idx in first..end {
                    let tri = &self.tris[idx];
                    if let Some((t, u, v)) = intersect_tri(tri, origin, dir, t_min, t_max) {
                        t_max = t;
                        best = Some(RayHit {
                            t,
                            u,
                            v,
                            tri_idx: idx as u32,
                        });
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                curr = stack[sp];
            } else {
                let left = node.left_or_first;
                let right = left + 1;
                let dl = intersect_aabb_dist(&self.nodes[left as usize], origin, inv_dir, t_min, t_max);
                let dr = intersect_aabb_dist(&self.nodes[right as usize], origin, inv_dir, t_min, t_max);

                match (dl, dr) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            if sp < stack.len() {
                                stack[sp] = right;
                                sp += 1;
                            }
                            curr = left;
                        } else {
                            if sp < stack.len() {
                                stack[sp] = left;
                                sp += 1;
                            }
                            curr = right;
                        }
                    }
                    (Some(_), None) => curr = left,
                    (None, Some(_)) => curr = right,
                    (None, None) => {
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        curr = stack[sp];
                    }
                }
            }
        }

        best
    }

    /// Fast any-hit occlusion query.
    #[inline]
    pub fn occluded(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = ray_inverse(dir);

        if intersect_aabb_dist(&self.nodes[0], origin, inv_dir, t_min, t_max).is_none() {
            return false;
        }

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut curr = 0u32;

        loop {
            let node = &self.nodes[curr as usize];
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for idx in first..end {
                    if intersect_tri(&self.tris[idx], origin, dir, t_min, t_max).is_some() {
                        return true;
                    }
                }
                if sp == 0 {
                    return false;
                }
                sp -= 1;
                curr = stack[sp];
            } else {
                let left = node.left_or_first;
                let right = left + 1;
                let hl = intersect_aabb_dist(&self.nodes[left as usize], origin, inv_dir, t_min, t_max).is_some();
                let hr = intersect_aabb_dist(&self.nodes[right as usize], origin, inv_dir, t_min, t_max).is_some();
                match (hl, hr) {
                    (true, true) => {
                        if sp < stack.len() {
                            stack[sp] = right;
                            sp += 1;
                        }
                        curr = left;
                    }
                    (true, false) => curr = left,
                    (false, true) => curr = right,
                    (false, false) => {
                        if sp == 0 {
                            return false;
                        }
                        sp -= 1;
                        curr = stack[sp];
                    }
                }
            }
        }
    }

    /// Shadow transmittance query: immediately returns `[0,0,0]` on any opaque hit,
    /// and transmits tinted light through glass / low-alpha materials for soft colored shadows.
    #[inline]
    pub fn transmittance(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
        materials: &[Material],
    ) -> [f32; 3] {
        if self.nodes.is_empty() {
            return [1.0, 1.0, 1.0];
        }
        let inv_dir = ray_inverse(dir);

        if intersect_aabb_dist(&self.nodes[0], origin, inv_dir, t_min, t_max).is_none() {
            return [1.0, 1.0, 1.0];
        }

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut curr = 0u32;
        let mut trans = [1.0f32; 3];

        loop {
            let node = &self.nodes[curr as usize];
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for idx in first..end {
                    let tri = &self.tris[idx];
                    if intersect_tri(tri, origin, dir, t_min, t_max).is_some() {
                        let mat = &materials[tri.mat_idx as usize];
                        let pass = mat.transmission.max(1.0 - mat.alpha).clamp(0.0, 1.0);
                        if pass < 0.02 {
                            return [0.0, 0.0, 0.0];
                        }
                        // Each surface crossing (enter + exit) applies sqrt tint
                        let tint = [
                            mat.base_color[0].clamp(0.05, 1.0).sqrt() * pass.sqrt(),
                            mat.base_color[1].clamp(0.05, 1.0).sqrt() * pass.sqrt(),
                            mat.base_color[2].clamp(0.05, 1.0).sqrt() * pass.sqrt(),
                        ];
                        trans[0] *= tint[0];
                        trans[1] *= tint[1];
                        trans[2] *= tint[2];
                        if trans[0].max(trans[1]).max(trans[2]) < 0.01 {
                            return [0.0, 0.0, 0.0];
                        }
                    }
                }
                if sp == 0 {
                    return trans;
                }
                sp -= 1;
                curr = stack[sp];
            } else {
                let left = node.left_or_first;
                let right = left + 1;
                let hl = intersect_aabb_dist(&self.nodes[left as usize], origin, inv_dir, t_min, t_max).is_some();
                let hr = intersect_aabb_dist(&self.nodes[right as usize], origin, inv_dir, t_min, t_max).is_some();
                match (hl, hr) {
                    (true, true) => {
                        if sp < stack.len() {
                            stack[sp] = right;
                            sp += 1;
                        }
                        curr = left;
                    }
                    (true, false) => curr = left,
                    (false, true) => curr = right,
                    (false, false) => {
                        if sp == 0 {
                            return trans;
                        }
                        sp -= 1;
                        curr = stack[sp];
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn intersect_aabb_dist(
    node: &BvhNode,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let tx1 = (node.aabb_min[0] - origin[0]) * inv_dir[0];
    let tx2 = (node.aabb_max[0] - origin[0]) * inv_dir[0];
    let mut t0 = tx1.min(tx2).max(t_min);
    let mut t1 = tx1.max(tx2).min(t_max);

    let ty1 = (node.aabb_min[1] - origin[1]) * inv_dir[1];
    let ty2 = (node.aabb_max[1] - origin[1]) * inv_dir[1];
    t0 = t0.max(ty1.min(ty2));
    t1 = t1.min(ty1.max(ty2));

    let tz1 = (node.aabb_min[2] - origin[2]) * inv_dir[2];
    let tz2 = (node.aabb_max[2] - origin[2]) * inv_dir[2];
    t0 = t0.max(tz1.min(tz2));
    t1 = t1.min(tz1.max(tz2));

    if t1 >= t0 {
        Some(t0)
    } else {
        None
    }
}

#[inline]
pub(crate) fn intersect_tri(
    tri: &PackedTri,
    origin: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let pvec = [
        dir[1] * tri.e2[2] - dir[2] * tri.e2[1],
        dir[2] * tri.e2[0] - dir[0] * tri.e2[2],
        dir[0] * tri.e2[1] - dir[1] * tri.e2[0],
    ];
    let det = tri.e1[0] * pvec[0] + tri.e1[1] * pvec[1] + tri.e1[2] * pvec[2];
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [origin[0] - tri.v0[0], origin[1] - tri.v0[1], origin[2] - tri.v0[2]];
    let u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = [
        tvec[1] * tri.e1[2] - tvec[2] * tri.e1[1],
        tvec[2] * tri.e1[0] - tvec[0] * tri.e1[2],
        tvec[0] * tri.e1[1] - tvec[1] * tri.e1[0],
    ];
    let v = (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = (tri.e2[0] * qvec[0] + tri.e2[1] * qvec[1] + tri.e2[2] * qvec[2]) * inv_det;
    if t >= t_min && t <= t_max {
        Some((t, u, v))
    } else {
        None
    }
}

/// Flatten all visible meshes in `scene` transformed by `frame.object_world` (plus optional LBS skinning).
pub fn flatten_scene_tris(scene: &Scene, frame: &EvaluatedFrame) -> (Vec<PackedTri>, Vec<Material>, Vec<String>) {
    flatten_still(scene, frame, crate::renderer_core_enabled())
}

fn flatten_still(scene: &Scene, frame: &EvaluatedFrame, core: bool) -> (Vec<PackedTri>, Vec<Material>, Vec<String>) {
    let mut materials = Vec::with_capacity(scene.materials.len() + 1);
    let mut mat_map: HashMap<&str, u32> = HashMap::with_capacity(scene.materials.len() + 1);
    materials.push(Material::default());
    for (name, mat) in &scene.materials {
        let idx = materials.len() as u32;
        materials.push(mat.clone());
        mat_map.insert(name.as_str(), idx);
    }
    // Objects with restricted ray visibility get their own copy of the material carrying the hidden ray types
    // (`Material::ray_hidden`), so the renderers can tell, per triangle, which rays pass through it.
    let mut hidden_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut material_of = |id: &str, material_id: &str, materials: &mut Vec<Material>| -> u32 {
        let base = mat_map.get(material_id).copied().unwrap_or(0);
        let hidden = !scene.visibility(id).bits() & neoblender_ir::RayVisibility::ALL;
        if hidden == 0 {
            return base;
        }
        *hidden_map.entry((base, hidden)).or_insert_with(|| {
            let mut m = materials[base as usize].clone();
            m.ray_hidden = hidden;
            materials.push(m);
            materials.len() as u32 - 1
        })
    };

    let mut total_tris = 0usize;
    let mut max_tris = 0usize;
    for obj in scene.objects.values() {
        if obj.visible {
            if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
                total_tris += mesh.indices.len();
                max_tris = max_tris.max(mesh.indices.len());
            }
        }
    }

    let mut tris = Vec::with_capacity(total_tris);
    let mut obj_ids = Vec::with_capacity(scene.objects.len());

    // Use the incremental renderer's object-local extractor on independent
    // meshes. Preserve the BTreeMap order even when a worker removes degenerate
    // faces: mesh-light and texture lookup tables depend on primitive indices.
    // Bound temporary triangle vectors to ~18 MiB in addition to the final film
    // geometry. Avoid a copy for scenes dominated by a single large mesh.
    const BATCH: usize = 131_072;
    if core && total_tris >= 8192 && max_tris <= BATCH && max_tris <= total_tris / 2 {
        use rayon::prelude::*;
        let mut batch = Vec::new();
        let emit = |batch: &[(usize, &str, u32)], tris: &mut Vec<PackedTri>| {
            let groups: Vec<_> = batch
                .par_iter()
                .map(|&(i, id, mat)| flatten_single_object(scene, frame, id, mat, i as u32, None))
                .collect();
            for part in groups {
                tris.extend_from_slice(&part);
            }
        };
        let mut count = 0;
        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
                continue;
            };
            if count + mesh.indices.len() > BATCH || batch.len() >= 4096 {
                emit(&batch, &mut tris);
                batch.clear();
                count = 0;
            }
            count += mesh.indices.len();
            let mat = material_of(id, &obj.material_id, &mut materials);
            batch.push((obj_ids.len(), id.as_str(), mat));
            obj_ids.push(id.clone());
        }
        emit(&batch, &mut tris);
        return (tris, materials, obj_ids);
    }

    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
            continue;
        };
        let obj_idx = obj_ids.len() as u32;
        obj_ids.push(id.clone());

        let mat_idx = material_of(id, &obj.material_id, &mut materials);
        let world = frame
            .object_world
            .get(id)
            .copied()
            .unwrap_or_else(|| obj.transform.to_mat4());
        let normal_mat = world.inverse().map(|inv| inv.transpose()).unwrap_or(world);

        let det3 = {
            let c0 = Vec3::new(world.cols[0][0], world.cols[0][1], world.cols[0][2]);
            let c1 = Vec3::new(world.cols[1][0], world.cols[1][1], world.cols[1][2]);
            let c2 = Vec3::new(world.cols[2][0], world.cols[2][1], world.cols[2][2]);
            c0.dot(c1.cross(c2))
        };
        let flip_winding = det3 < 0.0;

        // Pre-resolve bone delta matrices if this object uses smooth skinning
        let skin_deltas: Option<Vec<(Mat4, Mat4)>> = obj.rig_attach.as_ref().and_then(|att| {
            if att.bone_name.is_some()
                || mesh.skin_joints.len() != mesh.positions.len()
                || mesh.skin_weights.len() != mesh.positions.len()
                || frame.bone_world.is_empty()
            {
                return None;
            }
            let rig = scene.rigs.get(&att.rig_id)?;
            let mats = rig
                .bones
                .iter()
                .map(|b| {
                    let dm = frame
                        .bone_world
                        .get(&(att.rig_id.clone(), b.name.clone()))
                        .map(|(m, _, _)| *m)
                        .unwrap_or(Mat4::IDENTITY);
                    let nm = dm.inverse().map(|inv| inv.transpose()).unwrap_or(dm);
                    (dm, nm)
                })
                .collect();
            Some(mats)
        });

        let n_verts = mesh.positions.len();
        let has_normals = mesh.normals.len() == n_verts;
        let has_uvs = mesh.uvs.len() == n_verts;

        let mut world_pos = Vec::with_capacity(n_verts);
        let mut world_nrm = Vec::with_capacity(n_verts);

        for i in 0..n_verts {
            let mut wp = world.transform_point(Vec3::from_array(mesh.positions[i]));
            let mut wn = if has_normals {
                normal_mat
                    .transform_vector(Vec3::from_array(mesh.normals[i]))
                    .normalized()
            } else {
                Vec3::ZERO
            };

            if let Some(ref deltas) = skin_deltas {
                let joints = mesh.skin_joints[i];
                let weights = mesh.skin_weights[i];
                let mut sp = Vec3::ZERO;
                let mut sn = Vec3::ZERO;
                let mut w_sum = 0.0f64;
                for k in 0..4 {
                    let w = weights[k] as f64;
                    if w > 1e-6 {
                        if let Some((dm, nm)) = deltas.get(joints[k] as usize) {
                            sp += dm.transform_point(wp) * w;
                            if has_normals {
                                sn += nm.transform_vector(wn) * w;
                            }
                            w_sum += w;
                        }
                    }
                }
                if w_sum > 1e-6 {
                    wp = sp / w_sum;
                    if has_normals {
                        wn = sn.normalized();
                    }
                }
            }

            world_pos.push([wp.x as f32, wp.y as f32, wp.z as f32]);
            world_nrm.push([wn.x as f32, wn.y as f32, wn.z as f32]);
        }

        // Corner normals exactly like the Blender export (`compiler._build_mesh`): faces are smooth, edges
        // whose dihedral angle exceeds `smooth_angle_deg` are marked sharp (<= 0: flat, >= 179.9: all
        // smooth), and each corner takes the corner-angle-weighted average of the face normals in its
        // smooth fan (Blender's split-normal algorithm). Non-manifold edges are treated as sharp.
        let smooth_angle = mesh.smooth_angle_deg;
        let cos_sharp = (smooth_angle.clamp(0.0, 180.0).to_radians().cos()) as f32;
        let all_flat = smooth_angle <= 0.0;
        let all_smooth = smooth_angle >= 179.9;

        let n_tris = mesh.indices.len();
        let mut tri_geo: Vec<[f32; 3]> = Vec::with_capacity(n_tris);
        let mut tri_vs: Vec<[usize; 3]> = Vec::with_capacity(n_tris);
        let mut vert_tris: Vec<Vec<u32>> = vec![Vec::new(); n_verts];

        for (ti, &[ia, ib_raw, ic_raw]) in mesh.indices.iter().enumerate() {
            let (ib, ic) = if flip_winding {
                (ic_raw, ib_raw)
            } else {
                (ib_raw, ic_raw)
            };
            let (a, b, c) = (ia as usize, ib as usize, ic as usize);
            if a >= n_verts || b >= n_verts || c >= n_verts {
                tri_geo.push([0.0, 0.0, 0.0]);
                tri_vs.push([0, 0, 0]);
                continue;
            }
            tri_vs.push([a, b, c]);
            let p0 = world_pos[a];
            let p1 = world_pos[b];
            let p2 = world_pos[c];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let clen = (cx * cx + cy * cy + cz * cz).sqrt();
            if clen < 1e-12 {
                tri_geo.push([0.0, 0.0, 0.0]);
                continue;
            }
            tri_geo.push([cx / clen, cy / clen, cz / clen]);
            vert_tris[a].push(ti as u32);
            vert_tris[b].push(ti as u32);
            vert_tris[c].push(ti as u32);
        }

        // corner_n[ti][k] = normal of corner k of triangle ti
        let source = source_corner_normals(mesh, &normal_mat, &tri_vs, &tri_geo, skin_deltas.is_some());
        let mut corner_n: Vec<[[f32; 3]; 3]> = tri_geo.iter().map(|g| [*g, *g, *g]).collect();
        if !all_flat && source.is_none() {
            let corner_angle = |ti: usize, v: usize| -> f32 {
                let [a, b, c] = tri_vs[ti];
                let (o1, o2) = if v == a {
                    (b, c)
                } else if v == b {
                    (c, a)
                } else {
                    (a, b)
                };
                let pv = world_pos[v];
                let d1 = [
                    world_pos[o1][0] - pv[0],
                    world_pos[o1][1] - pv[1],
                    world_pos[o1][2] - pv[2],
                ];
                let d2 = [
                    world_pos[o2][0] - pv[0],
                    world_pos[o2][1] - pv[1],
                    world_pos[o2][2] - pv[2],
                ];
                let l1 = (d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]).sqrt();
                let l2 = (d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]).sqrt();
                if l1 <= 0.0 || l2 <= 0.0 {
                    return 0.0;
                }
                ((d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (l1 * l2))
                    .clamp(-1.0, 1.0)
                    .acos()
            };
            let mut parent: Vec<usize> = Vec::new();
            for v in 0..n_verts {
                let ts = &vert_tris[v];
                let k = ts.len();
                if k == 0 {
                    continue;
                }
                parent.clear();
                parent.extend(0..k);
                fn find(p: &mut [usize], mut i: usize) -> usize {
                    while p[i] != i {
                        p[i] = p[p[i]];
                        i = p[i];
                    }
                    i
                }
                if k > 1 {
                    // other vertices of each incident triangle
                    let others: Vec<[usize; 2]> = ts
                        .iter()
                        .map(|&t| {
                            let [a, b, c] = tri_vs[t as usize];
                            if v == a {
                                [b, c]
                            } else if v == b {
                                [c, a]
                            } else {
                                [a, b]
                            }
                        })
                        .collect();
                    for i in 0..k {
                        for &x in &others[i] {
                            // all incident triangles sharing edge (v, x)
                            let mut sharing = 0usize;
                            let mut j_other = usize::MAX;
                            for j in 0..k {
                                if others[j][0] == x || others[j][1] == x {
                                    sharing += 1;
                                    if j != i {
                                        j_other = j;
                                    }
                                }
                            }
                            if sharing != 2 || j_other == usize::MAX || j_other < i {
                                continue;
                            }
                            let g1 = tri_geo[ts[i] as usize];
                            let g2 = tri_geo[ts[j_other] as usize];
                            let d = g1[0] * g2[0] + g1[1] * g2[1] + g1[2] * g2[2];
                            if all_smooth || d >= cos_sharp {
                                let ri = find(&mut parent, i);
                                let rj = find(&mut parent, j_other);
                                if ri != rj {
                                    parent[ri] = rj;
                                }
                            }
                        }
                    }
                }
                // accumulate per fan
                let mut acc: Vec<[f32; 3]> = vec![[0.0; 3]; k];
                for i in 0..k {
                    let t = ts[i] as usize;
                    let w = corner_angle(t, v);
                    let g = tri_geo[t];
                    let r = find(&mut parent, i);
                    acc[r][0] += g[0] * w;
                    acc[r][1] += g[1] * w;
                    acc[r][2] += g[2] * w;
                }
                for i in 0..k {
                    let t = ts[i] as usize;
                    let r = find(&mut parent, i);
                    let s = acc[r];
                    let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                    let nrm = if l > 1e-12 {
                        [s[0] / l, s[1] / l, s[2] / l]
                    } else {
                        tri_geo[t]
                    };
                    let [a, b, _c] = tri_vs[t];
                    let kk = if v == a {
                        0
                    } else if v == b {
                        1
                    } else {
                        2
                    };
                    corner_n[t][kk] = nrm;
                }
            }
        }

        if let Some(source) = source {
            corner_n = source;
        }
        let _ = &world_nrm; // crease-aware (or authored, above) normals supersede unsplit vertex normals

        for (ti, &[ia, ib_raw, ic_raw]) in mesh.indices.iter().enumerate() {
            let (ib, ic) = if flip_winding {
                (ic_raw, ib_raw)
            } else {
                (ib_raw, ic_raw)
            };
            let (a, b, c) = (ia as usize, ib as usize, ic as usize);
            if a >= n_verts || b >= n_verts || c >= n_verts {
                continue;
            }
            let geo_n = tri_geo[ti];
            if geo_n[0] == 0.0 && geo_n[1] == 0.0 && geo_n[2] == 0.0 {
                continue;
            }
            let p0 = world_pos[a];
            let p1 = world_pos[b];
            let p2 = world_pos[c];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

            let uv0 = if has_uvs {
                [mesh.uvs[a][0] as f32, mesh.uvs[a][1] as f32]
            } else {
                [0.0, 0.0]
            };
            let uv1 = if has_uvs {
                [mesh.uvs[b][0] as f32, mesh.uvs[b][1] as f32]
            } else {
                [0.0, 0.0]
            };
            let uv2 = if has_uvs {
                [mesh.uvs[c][0] as f32, mesh.uvs[c][1] as f32]
            } else {
                [0.0, 0.0]
            };

            tris.push(PackedTri {
                v0: p0,
                e1,
                e2,
                n0: corner_n[ti][0],
                n1: corner_n[ti][1],
                n2: corner_n[ti][2],
                geo_n,
                uv0,
                uv1,
                uv2,
                extra_uv: [a, b, c].map(|i| mesh.extra_uvs.get(i).map_or([0.; 2], |u| u.map(|x| x as f32))),
                mat_idx,
                obj_idx,
            });
        }
    }

    (tris, materials, obj_ids)
}

/// Corner normals from authored per-vertex normals (`TriMesh::source_normals`, e.g. an imported glTF `NORMAL`),
/// transformed to world space; `None` when the mesh has none (or is skinned) and the smoothing rule applies.
/// Degenerate or non-finite normals fall back to the triangle's geometric normal.
fn source_corner_normals(
    mesh: &neoblender_ir::TriMesh,
    normal_mat: &Mat4,
    tri_vs: &[[usize; 3]],
    tri_geo: &[[f32; 3]],
    skinned: bool,
) -> Option<Vec<[[f32; 3]; 3]>> {
    if !mesh.source_normals || skinned || mesh.normals.len() != mesh.positions.len() {
        return None;
    }
    let world: Vec<[f32; 3]> = mesh
        .normals
        .iter()
        .map(|&n| {
            let w = normal_mat.transform_vector(Vec3::from_array(n));
            let l = w.length();
            if l.is_finite() && l > 1e-12 {
                [(w.x / l) as f32, (w.y / l) as f32, (w.z / l) as f32]
            } else {
                [0.0; 3]
            }
        })
        .collect();
    Some(
        tri_vs
            .iter()
            .zip(tri_geo)
            .map(|(vs, g)| vs.map(|v| if world[v] == [0.0; 3] { *g } else { world[v] }))
            .collect(),
    )
}

/// Summary of work performed during an incremental per-frame scene update.
#[derive(Debug, Clone, Default)]
pub struct IncrementalUpdate {
    pub dirty_ranges: Vec<std::ops::Range<usize>>,
    pub moved_objects: usize,
    pub moved_tris: usize,
    pub total_tris: usize,
}

struct ObjSlot {
    id: String,
    mat_idx: u32,
    obj_idx: u32,
    tri_range: std::ops::Range<usize>,
    last_world: Mat4,
    is_skinned: bool,
    /// Precomputed local-space triangles with crease-aware normals (empty for skinned objects).
    local_tris: Vec<PackedTri>,
}

/// Persistent scene triangle store for multi-frame animation rendering: precomputes static/local
/// mesh geometry and crease-aware normals once, and incrementally updates only objects whose
/// world transform (or skin pose) actually changed between frames.
pub struct IncrementalSceneTris {
    pub tris: Vec<PackedTri>,
    pub materials: Vec<Material>,
    pub obj_ids: Vec<String>,
    pub obj_inv: Vec<[[f32; 4]; 3]>,
    slots: Vec<ObjSlot>,
    #[cfg(any(target_os = "macos", test))]
    pub(crate) had_opaque_ties: bool,
}

#[inline]
fn mat4_inv_3x4(world: &Mat4) -> [[f32; 4]; 3] {
    let inv = world.inverse().unwrap_or(Mat4::IDENTITY);
    let mut m = [[0.0f32; 4]; 3];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = inv.cols[c][r] as f32;
        }
    }
    m
}

#[inline]
fn xform_pt_f32(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    let v = m.transform_point(Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
    [v.x as f32, v.y as f32, v.z as f32]
}

#[inline]
fn xform_nrm_f32(nm: &Mat4, n: [f32; 3]) -> [f32; 3] {
    let v = nm
        .transform_vector(Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64))
        .normalized();
    [v.x as f32, v.y as f32, v.z as f32]
}

fn transform_local_tris_into(local: &[PackedTri], world: &Mat4, dst: &mut [PackedTri]) {
    let normal_mat = world.inverse().map(|inv| inv.transpose()).unwrap_or(*world);
    let c0 = Vec3::new(world.cols[0][0], world.cols[0][1], world.cols[0][2]);
    let c1 = Vec3::new(world.cols[1][0], world.cols[1][1], world.cols[1][2]);
    let c2 = Vec3::new(world.cols[2][0], world.cols[2][1], world.cols[2][2]);
    let flip = c0.dot(c1.cross(c2)) < 0.0;
    for (src, out) in local.iter().zip(dst.iter_mut()) {
        let p0 = xform_pt_f32(world, src.v0);
        let p1 = xform_pt_f32(
            world,
            [src.v0[0] + src.e1[0], src.v0[1] + src.e1[1], src.v0[2] + src.e1[2]],
        );
        let p2 = xform_pt_f32(
            world,
            [src.v0[0] + src.e2[0], src.v0[1] + src.e2[1], src.v0[2] + src.e2[2]],
        );
        let (e1, e2, n0, n1, n2, uv1, uv2) = if flip {
            (
                [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                xform_nrm_f32(&normal_mat, [-src.n0[0], -src.n0[1], -src.n0[2]]),
                xform_nrm_f32(&normal_mat, [-src.n2[0], -src.n2[1], -src.n2[2]]),
                xform_nrm_f32(&normal_mat, [-src.n1[0], -src.n1[1], -src.n1[2]]),
                src.uv2,
                src.uv1,
            )
        } else {
            (
                [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                xform_nrm_f32(&normal_mat, src.n0),
                xform_nrm_f32(&normal_mat, src.n1),
                xform_nrm_f32(&normal_mat, src.n2),
                src.uv1,
                src.uv2,
            )
        };
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let cl = (cx * cx + cy * cy + cz * cz).sqrt();
        let geo_n = if cl > 1e-12 {
            [cx / cl, cy / cl, cz / cl]
        } else {
            [0.0, 0.0, 1.0]
        };
        *out = PackedTri {
            v0: p0,
            e1,
            e2,
            n0,
            n1,
            n2,
            geo_n,
            uv0: src.uv0,
            uv1,
            uv2,
            extra_uv: if flip {
                [src.extra_uv[0], src.extra_uv[2], src.extra_uv[1]]
            } else {
                src.extra_uv
            },
            mat_idx: src.mat_idx,
            obj_idx: src.obj_idx,
        };
    }
}

// Cap work submitted to the global pool while the denoiser and video
// encoder are active. Small dirty sets never need to enter Rayon.
const RIGID_TRIS_PER_JOB: usize = 8192;

fn transform_dirty_rigid(slots: &[&ObjSlot], tris: &mut [PackedTri], dirty_len: usize) {
    use rayon::prelude::*;

    let jobs = (dirty_len / RIGID_TRIS_PER_JOB).min(8);
    if jobs < 2 || rayon::current_num_threads() == 1 {
        for slot in slots {
            transform_local_tris_into(&slot.local_tris, &slot.last_world, &mut tris[slot.tri_range.clone()]);
        }
        return;
    }

    // The slots retain scene order. Split the destination, not the slot
    // count, so even a single large mesh can span several independent jobs.
    // Static objects and skinned ranges between dirty slots stay untouched.
    let first = slots[0].tri_range.start;
    let last = slots[slots.len() - 1].tri_range.end;
    let stride = (last - first).div_ceil(jobs);
    tris[first..last]
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(i, dst)| {
            let begin = first + i * stride;
            let end = begin + dst.len();
            let index = slots.partition_point(|s| s.tri_range.end <= begin);
            for slot in &slots[index..] {
                let range = &slot.tri_range;
                if range.start >= end {
                    break;
                }
                let lo = range.start.max(begin);
                let hi = range.end.min(end);
                transform_local_tris_into(
                    &slot.local_tris[lo - range.start..hi - range.start],
                    &slot.last_world,
                    &mut dst[lo - begin..hi - begin],
                );
            }
        });
}

fn flatten_single_object(
    scene: &Scene,
    frame: &EvaluatedFrame,
    id: &str,
    mat_idx: u32,
    obj_idx: u32,
    override_world: Option<Mat4>,
) -> Vec<PackedTri> {
    let Some(obj) = scene.objects.get(id) else {
        return Vec::new();
    };
    let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
        return Vec::new();
    };
    let world = override_world.unwrap_or_else(|| {
        frame
            .object_world
            .get(id)
            .copied()
            .unwrap_or_else(|| obj.transform.to_mat4())
    });
    let normal_mat = world.inverse().map(|inv| inv.transpose()).unwrap_or(world);
    let c0 = Vec3::new(world.cols[0][0], world.cols[0][1], world.cols[0][2]);
    let c1 = Vec3::new(world.cols[1][0], world.cols[1][1], world.cols[1][2]);
    let c2 = Vec3::new(world.cols[2][0], world.cols[2][1], world.cols[2][2]);
    let flip_winding = c0.dot(c1.cross(c2)) < 0.0;

    let skin_deltas: Option<Vec<(Mat4, Mat4)>> = if override_world.is_some() {
        None
    } else {
        obj.rig_attach.as_ref().and_then(|att| {
            if att.bone_name.is_some()
                || mesh.skin_joints.len() != mesh.positions.len()
                || mesh.skin_weights.len() != mesh.positions.len()
                || frame.bone_world.is_empty()
            {
                return None;
            }
            let rig = scene.rigs.get(&att.rig_id)?;
            Some(
                rig.bones
                    .iter()
                    .map(|b| {
                        let dm = frame
                            .bone_world
                            .get(&(att.rig_id.clone(), b.name.clone()))
                            .map(|(m, _, _)| *m)
                            .unwrap_or(Mat4::IDENTITY);
                        let nm = dm.inverse().map(|inv| inv.transpose()).unwrap_or(dm);
                        (dm, nm)
                    })
                    .collect(),
            )
        })
    };

    let n_verts = mesh.positions.len();
    let has_uvs = mesh.uvs.len() == n_verts;
    let mut world_pos = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        let mut wp = world.transform_point(Vec3::from_array(mesh.positions[i]));
        if let Some(ref deltas) = skin_deltas {
            let joints = mesh.skin_joints[i];
            let weights = mesh.skin_weights[i];
            let mut sp = Vec3::ZERO;
            let mut w_sum = 0.0f64;
            for k in 0..4 {
                let w = weights[k] as f64;
                if w > 1e-6 {
                    if let Some((dm, _)) = deltas.get(joints[k] as usize) {
                        sp += dm.transform_point(wp) * w;
                        w_sum += w;
                    }
                }
            }
            if w_sum > 1e-6 {
                wp = sp / w_sum;
            }
        }
        world_pos.push([wp.x as f32, wp.y as f32, wp.z as f32]);
    }

    let smooth_angle = mesh.smooth_angle_deg;
    let cos_sharp = (smooth_angle.clamp(0.0, 180.0).to_radians().cos()) as f32;
    let all_flat = smooth_angle <= 0.0;
    let all_smooth = smooth_angle >= 179.9;
    let n_tris = mesh.indices.len();
    let mut tri_geo: Vec<[f32; 3]> = Vec::with_capacity(n_tris);
    let mut tri_vs: Vec<[usize; 3]> = Vec::with_capacity(n_tris);
    let mut vert_tris: Vec<Vec<u32>> = vec![Vec::new(); n_verts];

    for (ti, &[ia, ib_raw, ic_raw]) in mesh.indices.iter().enumerate() {
        let (ib, ic) = if flip_winding {
            (ic_raw, ib_raw)
        } else {
            (ib_raw, ic_raw)
        };
        let (a, b, c) = (ia as usize, ib as usize, ic as usize);
        if a >= n_verts || b >= n_verts || c >= n_verts {
            tri_geo.push([0.0; 3]);
            tri_vs.push([0, 0, 0]);
            continue;
        }
        tri_vs.push([a, b, c]);
        let (p0, p1, p2) = (world_pos[a], world_pos[b], world_pos[c]);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let clen = (cx * cx + cy * cy + cz * cz).sqrt();
        if clen < 1e-12 {
            tri_geo.push([0.0; 3]);
            continue;
        }
        tri_geo.push([cx / clen, cy / clen, cz / clen]);
        vert_tris[a].push(ti as u32);
        vert_tris[b].push(ti as u32);
        vert_tris[c].push(ti as u32);
    }

    let source = source_corner_normals(mesh, &normal_mat, &tri_vs, &tri_geo, skin_deltas.is_some());
    let mut corner_n: Vec<[[f32; 3]; 3]> = tri_geo.iter().map(|g| [*g, *g, *g]).collect();
    if !all_flat && source.is_none() {
        let corner_angle = |ti: usize, v: usize| -> f32 {
            let [a, b, c] = tri_vs[ti];
            let (o1, o2) = if v == a {
                (b, c)
            } else if v == b {
                (c, a)
            } else {
                (a, b)
            };
            let pv = world_pos[v];
            let d1 = [
                world_pos[o1][0] - pv[0],
                world_pos[o1][1] - pv[1],
                world_pos[o1][2] - pv[2],
            ];
            let d2 = [
                world_pos[o2][0] - pv[0],
                world_pos[o2][1] - pv[1],
                world_pos[o2][2] - pv[2],
            ];
            let l1 = (d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]).sqrt();
            let l2 = (d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]).sqrt();
            if l1 <= 0.0 || l2 <= 0.0 {
                return 0.0;
            }
            ((d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (l1 * l2))
                .clamp(-1.0, 1.0)
                .acos()
        };
        let mut parent: Vec<usize> = Vec::new();
        for v in 0..n_verts {
            let ts = &vert_tris[v];
            let k = ts.len();
            if k == 0 {
                continue;
            }
            parent.clear();
            parent.extend(0..k);
            fn find(p: &mut [usize], mut i: usize) -> usize {
                while p[i] != i {
                    p[i] = p[p[i]];
                    i = p[i];
                }
                i
            }
            if k > 1 {
                let others: Vec<[usize; 2]> = ts
                    .iter()
                    .map(|&t| {
                        let [a, b, c] = tri_vs[t as usize];
                        if v == a {
                            [b, c]
                        } else if v == b {
                            [c, a]
                        } else {
                            [a, b]
                        }
                    })
                    .collect();
                for i in 0..k {
                    for &x in &others[i] {
                        let mut sharing = 0usize;
                        let mut j_other = usize::MAX;
                        for j in 0..k {
                            if others[j][0] == x || others[j][1] == x {
                                sharing += 1;
                                if j != i {
                                    j_other = j;
                                }
                            }
                        }
                        if sharing != 2 || j_other == usize::MAX || j_other < i {
                            continue;
                        }
                        let g1 = tri_geo[ts[i] as usize];
                        let g2 = tri_geo[ts[j_other] as usize];
                        if all_smooth || g1[0] * g2[0] + g1[1] * g2[1] + g1[2] * g2[2] >= cos_sharp {
                            let ri = find(&mut parent, i);
                            let rj = find(&mut parent, j_other);
                            if ri != rj {
                                parent[ri] = rj;
                            }
                        }
                    }
                }
            }
            let mut acc: Vec<[f32; 3]> = vec![[0.0; 3]; k];
            for i in 0..k {
                let t = ts[i] as usize;
                let w = corner_angle(t, v);
                let g = tri_geo[t];
                let r = find(&mut parent, i);
                acc[r][0] += g[0] * w;
                acc[r][1] += g[1] * w;
                acc[r][2] += g[2] * w;
            }
            for i in 0..k {
                let t = ts[i] as usize;
                let r = find(&mut parent, i);
                let s = acc[r];
                let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                let nrm = if l > 1e-12 {
                    [s[0] / l, s[1] / l, s[2] / l]
                } else {
                    tri_geo[t]
                };
                let [a, b, _c] = tri_vs[t];
                let kk = if v == a {
                    0
                } else if v == b {
                    1
                } else {
                    2
                };
                corner_n[t][kk] = nrm;
            }
        }
    }
    if let Some(source) = source {
        corner_n = source;
    }

    let mut out = Vec::with_capacity(n_tris);
    for (ti, &[ia, ib_raw, ic_raw]) in mesh.indices.iter().enumerate() {
        let (ib, ic) = if flip_winding {
            (ic_raw, ib_raw)
        } else {
            (ib_raw, ic_raw)
        };
        let (a, b, c) = (ia as usize, ib as usize, ic as usize);
        if a >= n_verts || b >= n_verts || c >= n_verts {
            continue;
        }
        let geo_n = tri_geo[ti];
        if geo_n[0] == 0.0 && geo_n[1] == 0.0 && geo_n[2] == 0.0 {
            continue;
        }
        let (p0, p1, p2) = (world_pos[a], world_pos[b], world_pos[c]);
        out.push(PackedTri {
            v0: p0,
            e1: [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
            e2: [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
            n0: corner_n[ti][0],
            n1: corner_n[ti][1],
            n2: corner_n[ti][2],
            geo_n,
            uv0: if has_uvs {
                [mesh.uvs[a][0] as f32, mesh.uvs[a][1] as f32]
            } else {
                [0.0; 2]
            },
            uv1: if has_uvs {
                [mesh.uvs[b][0] as f32, mesh.uvs[b][1] as f32]
            } else {
                [0.0; 2]
            },
            uv2: if has_uvs {
                [mesh.uvs[c][0] as f32, mesh.uvs[c][1] as f32]
            } else {
                [0.0; 2]
            },
            extra_uv: [a, b, c].map(|i| mesh.extra_uvs.get(i).map_or([0.; 2], |u| u.map(|x| x as f32))),
            mat_idx,
            obj_idx,
        });
    }
    out
}

// An opaque ray may hit either of two exactly coincident triangles, even
// with identical ray seeds and geometry buffers. Metal can choose a different
// primitive after rebuilding its acceleration structure. Preserve the first
// authored face (including its normals and UVs) in stable mesh order.
//
// Called per rigid, single-material object, before any world transform. Never
// merge across objects, skinning, alpha, transmission or light sampling.
fn unique_opaque_faces(mut faces: Vec<PackedTri>, mat: &Material) -> Vec<PackedTri> {
    if faces.len() < 2
        || mat.alpha < 1.
        || mat.transmission > 0.
        || mat.graph.is_some()
        || (mat.emission_strength > 0. && mat.emission.iter().any(|c| *c > 0.))
        || mat
            .maps
            .as_ref()
            .is_some_and(|m| m.transparent || m.alpha_test > 0. || m.alpha.is_some() || m.emissive.is_some() || m.unlit)
    {
        return faces;
    }
    let mut seen = std::collections::HashSet::with_capacity(faces.len());
    faces.retain(|t| {
        let point = |edge: [f32; 3]| -> [u32; 3] {
            std::array::from_fn(|i| {
                let v = t.v0[i] + edge[i];
                if v == 0. {
                    0
                } else {
                    v.to_bits()
                }
            })
        };
        let mut corners = [point([0.; 3]), point(t.e1), point(t.e2)];
        corners.sort_unstable();
        seen.insert(corners)
    });
    faces
}

impl IncrementalSceneTris {
    pub fn new(scene: &Scene, frame: &EvaluatedFrame) -> Self {
        Self::build(scene, frame, false)
    }

    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn for_metal(scene: &Scene, frame: &EvaluatedFrame) -> Self {
        Self::build(scene, frame, true)
    }

    fn build(scene: &Scene, frame: &EvaluatedFrame, resolve_ties: bool) -> Self {
        let mut materials: Vec<Material> = Vec::new();
        let mut mat_map: HashMap<&str, u32> = HashMap::new();
        if scene.materials.is_empty() {
            materials.push(Material::default());
            mat_map.insert("studio_clay", 0);
        } else {
            for (name, mat) in &scene.materials {
                let idx = materials.len() as u32;
                materials.push(mat.clone());
                mat_map.insert(name.as_str(), idx);
            }
        }

        let mut tris = Vec::new();
        let mut obj_ids = Vec::new();
        let mut obj_inv = Vec::new();
        #[cfg(any(target_os = "macos", test))]
        let mut had_opaque_ties = false;
        let mut slots = Vec::new();

        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
                continue;
            };
            let obj_idx = obj_ids.len() as u32;
            obj_ids.push(id.clone());
            let mat_idx = mat_map.get(obj.material_id.as_str()).copied().unwrap_or(0);
            let world = frame
                .object_world
                .get(id)
                .copied()
                .unwrap_or_else(|| obj.transform.to_mat4());
            obj_inv.push(mat4_inv_3x4(&world));

            let is_skinned = obj.rig_attach.as_ref().map_or(false, |att| {
                att.bone_name.is_none()
                    && mesh.skin_joints.len() == mesh.positions.len()
                    && mesh.skin_weights.len() == mesh.positions.len()
                    && !scene.rigs.is_empty()
            });

            let start = tris.len();
            let local_tris = if is_skinned {
                let skinned = flatten_single_object(scene, frame, id, mat_idx, obj_idx, None);
                tris.extend_from_slice(&skinned);
                Vec::new()
            } else {
                // Compute crease-aware normals once in local space, then transform to frame 0 world space.
                let local = flatten_single_object(scene, frame, id, mat_idx, obj_idx, Some(Mat4::IDENTITY));
                let local = if resolve_ties {
                    #[cfg(any(target_os = "macos", test))]
                    let before = local.len();
                    let unique = unique_opaque_faces(local, &materials[mat_idx as usize]);
                    #[cfg(any(target_os = "macos", test))]
                    {
                        had_opaque_ties |= unique.len() < before;
                    }
                    unique
                } else {
                    local
                };
                let mut world_t = local.clone();
                transform_local_tris_into(&local, &world, &mut world_t);
                tris.extend_from_slice(&world_t);
                local
            };
            let end = tris.len();
            slots.push(ObjSlot {
                id: id.clone(),
                mat_idx,
                obj_idx,
                tri_range: start..end,
                last_world: world,
                is_skinned,
                local_tris,
            });
        }

        Self {
            tris,
            materials,
            obj_ids,
            obj_inv,
            slots,
            #[cfg(any(target_os = "macos", test))]
            had_opaque_ties,
        }
    }

    /// Keep the resident snapshot on rigid holds. Refitting a different
    /// slot to an identical pose can change which nearly tied triangle
    /// is visited, even when the adjacent frame has no optical motion.
    /// The camera, samples, temporal history and post still advance.
    #[cfg(target_os = "macos")]
    pub(crate) fn resident_rigid_pose(&self, scene: &Scene, frame: &EvaluatedFrame) -> bool {
        self.slots.iter().all(|slot| {
            !slot.is_skinned
                && scene.objects.get(&slot.id).is_some_and(|obj| {
                    frame
                        .object_world
                        .get(&slot.id)
                        .copied()
                        .unwrap_or_else(|| obj.transform.to_mat4())
                        == slot.last_world
                })
        })
    }

    /// Adjacent output frames can live in different geometry slots. They
    /// share canonical topology, even when a dormant slot skipped a long run.
    #[cfg(target_os = "macos")]
    pub(crate) fn changed_glass_ranges<'a>(
        &'a self,
        prior: &'a Self,
    ) -> impl Iterator<Item = std::ops::Range<usize>> + 'a {
        debug_assert_eq!(self.slots.len(), prior.slots.len());
        self.slots.iter().zip(&prior.slots).filter_map(|(slot, old)| {
            debug_assert_eq!(slot.tri_range, old.tri_range);
            ((slot.is_skinned || slot.last_world != old.last_world)
                && self.materials[slot.mat_idx as usize].transmission > 1e-5)
                .then(|| slot.tri_range.clone())
        })
    }

    /// Incrementally update only objects whose world matrix changed (or are skinned) for `frame`.
    pub fn update_frame(&mut self, scene: &Scene, frame: &EvaluatedFrame) -> IncrementalUpdate {
        let mut dirty_ranges = Vec::new();
        let mut moved_objects = 0usize;
        let mut moved_tris = 0usize;
        let total_tris = self.tris.len();
        let mut rigid_slots = Vec::new();
        let mut rigid_len = 0;

        for slot in &mut self.slots {
            let Some(obj) = scene.objects.get(&slot.id) else {
                continue;
            };
            let new_world = frame
                .object_world
                .get(&slot.id)
                .copied()
                .unwrap_or_else(|| obj.transform.to_mat4());

            if !slot.is_skinned && new_world == slot.last_world {
                continue;
            }

            let defer_rigid = !slot.is_skinned && total_tris >= 2 * RIGID_TRIS_PER_JOB && !slot.tri_range.is_empty();
            if slot.is_skinned {
                let updated = flatten_single_object(scene, frame, &slot.id, slot.mat_idx, slot.obj_idx, None);
                if updated.len() == slot.tri_range.len() {
                    self.tris[slot.tri_range.clone()].copy_from_slice(&updated);
                }
            } else if !defer_rigid {
                transform_local_tris_into(&slot.local_tris, &new_world, &mut self.tris[slot.tri_range.clone()]);
            }
            self.obj_inv[slot.obj_idx as usize] = mat4_inv_3x4(&new_world);
            slot.last_world = new_world;
            moved_objects += 1;
            moved_tris += slot.tri_range.len();
            dirty_ranges.push(slot.tri_range.clone());
            if defer_rigid {
                rigid_len += slot.tri_range.len();
                rigid_slots.push(&*slot);
            }
        }
        transform_dirty_rigid(&rigid_slots, &mut self.tris, rigid_len);

        IncrementalUpdate {
            dirty_ranges,
            moved_objects,
            moved_tris,
            total_tris,
        }
    }
}

/// Resolve hero scene AABB (preferring non-floor/backdrop objects so studio views zoom cleanly onto hero geometry).
pub(crate) fn resolve_scene_aabb(scene: &Scene, frame: &EvaluatedFrame) -> Aabb {
    let mut hero = Aabb::EMPTY;
    let mut all = Aabb::EMPTY;
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let bb = if let Some(aabb) = frame.object_aabb.get(id) {
            *aabb
        } else if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
            let m = frame
                .object_world
                .get(id)
                .copied()
                .unwrap_or_else(|| obj.transform.to_mat4());
            mesh.aabb().transform(&m)
        } else {
            Aabb::EMPTY
        };
        if !bb.is_valid() {
            continue;
        }
        all = all.merge(&bb);
        let is_floor =
            obj.tags.iter().any(|t| t == "floor" || t == "backdrop") || id.contains("floor") || id.contains("ground");
        if !is_floor {
            hero = hero.merge(&bb);
        }
    }
    if hero.is_valid() {
        hero
    } else if all.is_valid() {
        all
    } else if frame.scene_aabb.is_valid() {
        frame.scene_aabb
    } else {
        Aabb {
            min: Vec3::new(-1.0, -1.0, 0.0),
            max: Vec3::new(1.0, 1.0, 1.0),
        }
    }
}

/// Resolve active camera eye, target, up, and Camera struct for a given scene and evaluated frame.
pub(crate) fn resolve_camera(
    scene: &Scene,
    frame: &EvaluatedFrame,
    aspect: f64,
    override_aabb: Option<Aabb>,
) -> (Vec3, Vec3, Vec3, Camera) {
    let cam = scene.active_camera();
    let up = {
        let u = Vec3::from_array(cam.up_at(frame.frame));
        if u.length_sq() > 1e-8 {
            u.normalized()
        } else {
            Vec3::Z
        }
    };

    let f_pos = Vec3::from_array(frame.camera_pos);
    let f_tgt = Vec3::from_array(frame.camera_target);
    if (f_pos - f_tgt).length_sq() > 1e-10 {
        return (f_pos, f_tgt, up, cam);
    }

    if let Some(spec) = &cam.auto_frame {
        let mut target_box = Aabb::EMPTY;
        if let Some(ab) = override_aabb {
            target_box = ab;
        } else if spec.target_ids.is_empty() {
            target_box = resolve_scene_aabb(scene, frame);
        } else {
            for tid in &spec.target_ids {
                if let Some(ab) = frame.object_aabb.get(tid) {
                    if ab.is_valid() {
                        target_box = target_box.merge(ab);
                    }
                } else if let Some(obj) = scene.objects.get(tid) {
                    if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
                        let m = frame
                            .object_world
                            .get(tid)
                            .copied()
                            .unwrap_or_else(|| obj.transform.to_mat4());
                        target_box = target_box.merge(&mesh.aabb().transform(&m));
                    }
                }
            }
            if !target_box.is_valid() {
                target_box = resolve_scene_aabb(scene, frame);
            }
        }
        let center = target_box.center();
        let radius = (target_box.diagonal() * 0.5).max(0.25);
        let fov_y = cam.fov_y_rad(aspect).clamp(0.15, 2.5);
        let fov_x = 2.0 * ((fov_y * 0.5).tan() * aspect).atan();
        let min_half = (fov_y.min(fov_x) * 0.5).max(0.08);
        let fill = spec.fill.clamp(0.25, 0.92);
        let dist = radius / (min_half.sin() * fill);

        let az = spec.azimuth_deg.to_radians();
        let el = spec.elevation_deg.to_radians();
        // Azimuth 0 = front (-Y), +90 = right (+X)
        let dir = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalized();
        return (center + dir * dist, center, up, cam);
    }

    let c_pos = Vec3::from_array(cam.position);
    let c_tgt = Vec3::from_array(cam.target);
    if (c_pos - c_tgt).length_sq() > 1e-10 {
        return (c_pos, c_tgt, up, cam);
    }

    // Ultimate fallback: auto-fit iso
    let aabb = override_aabb.unwrap_or_else(|| resolve_scene_aabb(scene, frame));
    let center = aabb.center();
    let radius = (aabb.diagonal() * 0.5).max(0.5);
    let dir = Vec3::new(1.0, -1.15, 0.72).normalized();
    (center + dir * (radius * 2.8), center, Vec3::Z, cam)
}

#[cfg(test)]
mod source_normal_tests {
    use super::*;
    use neoblender_ir::{EvaluatedFrame, SceneObject, Transform, TriMesh};

    fn scene_with(mesh: TriMesh, rot_z: f64) -> Scene {
        let mut s = Scene::new();
        s.meshes.insert("m".into(), mesh);
        s.objects.insert(
            "o".into(),
            SceneObject {
                id: "o".into(),
                mesh_id: "m".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    rotation_deg: [0.0, 0.0, rot_z],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        s
    }

    #[test]
    fn metal_resolves_exact_opaque_ties_before_rigid_updates() {
        let mesh = TriMesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 1., 0.00001]],
            vec![[0, 1, 2], [1, 0, 2], [2, 0, 1], [0, 1, 3]],
        );
        let mut scene = scene_with(mesh, 0.);
        let mut other = scene.objects["o"].clone();
        other.id = "p".into();
        scene.objects.insert(other.id.clone(), other);
        let mut frame = EvaluatedFrame::default();
        let input = IncrementalSceneTris::new(&scene, &frame);
        let mut gpu = IncrementalSceneTris::for_metal(&scene, &frame);
        assert_eq!(input.tris.len(), 8);
        assert_eq!(gpu.tris.len(), 4);
        assert!(gpu.had_opaque_ties);
        assert!(!input.had_opaque_ties);
        assert_eq!(gpu.tris[0].geo_n, input.tris[0].geo_n);
        assert_eq!(gpu.tris[1].e2, input.tris[3].e2);
        frame
            .object_world
            .insert("p".into(), Mat4::from_translation(Vec3::new(1., 2., 3.)));
        assert_eq!(gpu.update_frame(&scene, &frame).dirty_ranges, vec![2..4]);
        assert_eq!(gpu.tris[2].v0, [1., 2., 3.]);
        for mat in [
            Material {
                alpha: 0.5,
                ..Default::default()
            },
            Material {
                transmission: 1.,
                ..Default::default()
            },
            Material {
                emission: [1.; 3],
                emission_strength: 1.,
                ..Default::default()
            },
        ] {
            scene.materials.insert("studio_clay".into(), mat);
            let preserved = IncrementalSceneTris::for_metal(&scene, &frame);
            assert_eq!(preserved.tris.len(), 8);
            assert!(!preserved.had_opaque_ties);
        }
    }

    #[test]
    fn dirty_rigid_chunks_match_rebuilt_meshes_across_static_gaps() {
        // Two jobs, with the boundary inside the mirrored object "c".
        let n = RIGID_TRIS_PER_JOB / 2 + 1;
        let mut mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]; n]);
        mesh.smooth_angle_deg = 0.;
        mesh.uvs = vec![[0., 0.], [1., 0.], [0., 1.]];
        let mut scene = scene_with(mesh, 0.);
        for id in ["a", "b", "c", "d", "e"] {
            let mut obj = scene.objects["o"].clone();
            obj.id = id.into();
            scene.objects.insert(id.into(), obj);
        }
        let mut frame = EvaluatedFrame::default();
        let mut inc = IncrementalSceneTris::new(&scene, &frame);
        for (i, id) in ["a", "c", "d", "e"].iter().enumerate() {
            let mut world = Mat4::from_translation(Vec3::new(0.1, i as f64, 1.));
            if *id == "c" {
                world.cols[0][0] = -2.;
            }
            frame.object_world.insert((*id).into(), world);
        }
        let update = inc.update_frame(&scene, &frame);
        assert_eq!(update.dirty_ranges, [0..n, 2 * n..3 * n, 3 * n..4 * n, 4 * n..5 * n]);
        assert_eq!(update.moved_tris, 4 * n);
        let rebuilt = IncrementalSceneTris::new(&scene, &frame);
        assert_eq!(inc.obj_inv, rebuilt.obj_inv);
        for (a, b) in inc.tris.iter().zip(&rebuilt.tris) {
            assert_eq!((a.v0, a.e1, a.e2), (b.v0, b.e1, b.e2));
            assert_eq!((a.n0, a.n1, a.n2, a.geo_n), (b.n0, b.n1, b.n2, b.geo_n));
            assert_eq!((a.uv0, a.uv1, a.uv2, a.extra_uv), (b.uv0, b.uv1, b.uv2, b.extra_uv));
            assert_eq!((a.mat_idx, a.obj_idx), (b.mat_idx, b.obj_idx));
        }
        assert!(inc.update_frame(&scene, &frame).dirty_ranges.is_empty());
    }

    #[test]
    fn authored_normals_are_used_as_corner_normals() {
        // A flat triangle in z = 0 whose authored normals lean towards +x.
        let lean = Vec3::new(0.6, 0.0, 0.8);
        let mut mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
        mesh.normals = vec![lean.to_array(); 3];
        mesh.smooth_angle_deg = 180.0;
        let frame = EvaluatedFrame::default();
        let (tris, _, _) = flatten_scene_tris(&scene_with(mesh.clone(), 0.0), &frame);
        assert!(
            (tris[0].n0[2] - 1.0).abs() < 1e-6,
            "without the flag: re-derived geometric normal"
        );
        mesh.source_normals = true;
        let (tris, _, _) = flatten_scene_tris(&scene_with(mesh.clone(), 90.0), &frame);
        // Rotated with the object: +x -> +y.
        for n in [tris[0].n0, tris[0].n1, tris[0].n2] {
            assert!(
                (n[0]).abs() < 1e-5 && (n[1] - 0.6).abs() < 1e-5 && (n[2] - 0.8).abs() < 1e-5,
                "{n:?}"
            );
        }
        // A zero authored normal falls back to the geometric normal.
        mesh.normals[1] = [0.0; 3];
        let (tris, _, _) = flatten_scene_tris(&scene_with(mesh, 0.0), &frame);
        assert!((tris[0].n1[2] - 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod core_flatten_tests {
    use super::*;

    #[test]
    fn core_flatten_order_normals_and_degenerate_faces() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script("a = sphere(0.4,segs=32,rings=24) | mat(\"gold\")", true)
            .unwrap();
        let scene = &mut session.scene;
        let a = scene.objects["a"].clone();
        let mesh = scene.meshes.get_mut(&a.mesh_id).unwrap();
        mesh.indices.push([0; 3]);
        mesh.indices.push([u32::MAX; 3]);
        for i in 0..110 {
            let mut copy = a.clone();
            copy.id = format!("replica_{i}");
            if i % 3 == 0 {
                copy.transform.scale[0] = -1.;
            }
            if i % 11 == 0 {
                copy.visible = false;
            }
            if i % 15 == 0 {
                copy.mesh_id = "missing".into();
            }
            copy.transform.translation[0] = i as f64 * 0.25;
            scene.objects.insert(copy.id.clone(), copy);
        }
        for authored in [false, true] {
            scene.meshes.get_mut(&a.mesh_id).unwrap().source_normals = authored;
            let frame = neoblender_kernel::evaluate_frame(scene, 0.);
            let (t, m, ids) = flatten_still(scene, &frame, false);
            let (p, materials, objects) = flatten_still(scene, &frame, true);
            assert!(t.len() > 131072);
            assert_eq!(ids, objects);
            assert_eq!(m.len(), materials.len());
            assert_eq!(t.len(), p.len());
            for (i, (x, y)) in t.iter().zip(&p).enumerate() {
                assert_eq!(x, y, "triangle {i}");
            }
        }
    }
}
