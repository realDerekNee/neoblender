use neoblender_ir::{Aabb, Camera, EvaluatedFrame, Mat4, Material, MeshPose, Scene, Vec3};
use std::collections::HashMap;

mod frame_batch;
pub(crate) mod motion;
pub(crate) use frame_batch::{FrameBatch, Triangles};
mod still;
pub use still::with_single_output;
pub(crate) use still::CpuBvh;

#[derive(Debug, Clone, Copy, Default)]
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

impl BvhNode {
    const PLACEHOLDER: Self = Self {
        aabb_min: [0.; 3],
        left_or_first: 0,
        aabb_max: [0.; 3],
        tri_count: 0,
    };

    // The optional builder rounds each box outwards exactly once. Neither
    // SAH nor the bounds of a parent include a child's rounding margin.
    #[inline]
    fn pad_core(&mut self) {
        for a in 0..3 {
            let e = 4. * f32::EPSILON * self.aabb_min[a].abs().max(self.aabb_max[a].abs()).max(0.001);
            self.aabb_min[a] -= e;
            self.aabb_max[a] += e;
        }
    }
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

impl BuildPrim {
    #[inline]
    fn new((i, t): (usize, &PackedTri)) -> Self {
        let (bmin, bmax) = t.aabb();
        Self {
            tri_idx: i as u32,
            bmin,
            bmax,
            centroid: t.centroid(),
        }
    }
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

// Empty bins between two groups repeat the same split cost. The original
// scan runs from right to left and accepts only strict improvements, so
// the boundary just before the next occupied bin wins every such tie.
#[inline]
fn axis_split(bins: &[Bin; SAH_BINS], mut occupied: u32, parent_area: f32, mut best: f32) -> Option<(f32, usize)> {
    let mut candidates = arrayvec::ArrayVec::<(u32, u32, f32), { SAH_BINS - 1 }>::new();
    let mut left = Bin::EMPTY;
    while occupied != 0 {
        let i = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        let bin = &bins[i];
        if left.count != 0 {
            candidates.push((i as u32, left.count, half_area(left.bmin, left.bmax)));
        }
        left.grow_bin(bin);
    }
    let mut split = None;
    let mut right = Bin::EMPTY;
    for &(i, lc, la) in candidates.iter().rev() {
        right.grow_bin(&bins[i as usize]);
        let ra = half_area(right.bmin, right.bmax);
        let cost = 0.5 + (la * lc as f32 + ra * right.count as f32) / parent_area;
        if cost < best {
            best = cost;
            split = Some((cost, i as usize));
        }
    }
    split
}

// Keep signed infinity for exactly parallel directions. After ordering the
// faces, an origin on the matching plane produces 0 * infinity. The
// minNum/maxNum updates ignore that NaN and leave that endpoint open.
// Applying min/max to the products *before* clipping would lose the
// opposite endpoint. Keep finite, nonzero directions finite on overflow.
#[inline]
pub(crate) fn ray_inverse(d: [f32; 3]) -> [f32; 3] {
    d.map(|x| {
        let inv = x.recip();
        if x == 0. {
            inv
        } else {
            inv.clamp(-f32::MAX, f32::MAX)
        }
    })
}

#[inline(always)]
pub(crate) fn ray_faces<T>(lo: T, hi: T, inv: f32) -> (T, T) {
    if inv.is_sign_negative() {
        (hi, lo)
    } else {
        (lo, hi)
    }
}

// The partition only swaps primitives, so the source IDs form a permutation.
// Replace visited entries with their own index. Save the one value that
// would otherwise be overwritten as each cycle closes.
fn reorder_in_place(data: &mut [PackedTri], source: &mut [u32]) {
    for i in 0..data.len() {
        if source[i] as usize == i {
            continue;
        }
        let saved = data[i];
        let mut dest = i;
        loop {
            let from = std::mem::replace(&mut source[dest], dest as u32) as usize;
            if from == i {
                data[dest] = saved;
                break;
            }
            data[dest] = data[from];
            dest = from;
        }
    }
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
        let n = raw_tris.len();
        let threshold = if CORE {
            n / 256 + 1000
        } else if cfg!(target_arch = "wasm32") || n < 8192 || rayon::current_num_threads() == 1 {
            usize::MAX
        } else {
            n / 64 + 1024
        };
        Self::build_at_threshold::<CORE>(raw_tris, order, threshold)
    }

    fn build_at_threshold<const CORE: bool>(
        raw_tris: Vec<PackedTri>,
        order: Option<&mut Vec<u32>>,
        threshold: usize,
    ) -> Self {
        if raw_tris.is_empty() {
            return Self::empty();
        }
        let n = raw_tris.len();
        let init = BuildPrim::new;
        let mut prims: Vec<BuildPrim> = if n >= 32768 && threshold < n {
            use rayon::prelude::*;
            raw_tris.par_iter().enumerate().with_min_len(4096).map(init).collect()
        } else {
            raw_tris.iter().enumerate().map(init).collect()
        };

        let mut nodes = Vec::new();
        Self::partition::<CORE>(&mut prims, &mut nodes, threshold, None);
        let len = nodes.len();
        // Discard empty arena space before gathering the packed triangle array.
        if !cfg!(target_arch = "wasm32") && nodes.capacity() - len >= 4096 {
            nodes.shrink_to_fit();
        }

        // Follow permutation cycles for large default builds. The opt-in
        // speed kernel trades temporary storage for a parallel gather.
        let ordered = if !CORE && n >= 16384 {
            let mut indices: Vec<_> = prims.iter().map(|p| p.tri_idx).collect();
            drop(prims);
            if let Some(saved) = order {
                saved.extend_from_slice(&indices);
            }
            let mut data = raw_tris;
            reorder_in_place(&mut data, &mut indices);
            data
        } else {
            if let Some(saved) = order {
                saved.extend(prims.iter().map(|p| p.tri_idx));
            }
            let gather = |p: &BuildPrim| raw_tris[p.tri_idx as usize];
            if CORE && n >= 32768 {
                use rayon::prelude::*;
                prims.par_iter().with_min_len(4096).map(gather).collect()
            } else {
                prims.iter().map(gather).collect()
            }
        };

        Self { nodes, tris: ordered }
    }

    fn partition<const CORE: bool>(
        prims: &mut [BuildPrim],
        nodes: &mut Vec<BvhNode>,
        threshold: usize,
        plan: Option<&mut motion::Branch>,
    ) {
        let n = prims.len();
        // Modified from Rattle fast/src/plan.rt (Anthropic PBC, 2026, Apache-2.0).
        // See THIRD_PARTY_NOTICES.md. A binary tree with n primitives has at
        // most 2n - 1 nodes. Share one arena across every parallel subtree.
        nodes.resize(n * 2 - 1, BvhNode::PLACEHOLDER);
        let (root, rest) = nodes.split_first_mut().unwrap();
        let len = 1 + Self::subdivide::<CORE>(root, 0, prims, rest, 1, 0, threshold, plan);
        nodes.truncate(len);
    }

    fn subdivide<const CORE: bool>(
        node: &mut BvhNode,
        start: usize,
        prims: &mut [BuildPrim],
        nodes: &mut [BvhNode],
        base: usize,
        depth: usize,
        threshold: usize,
        plan: Option<&mut motion::Branch>,
    ) -> usize {
        let count = prims.len();
        let (lp, rp) = if let Some(plan) = plan {
            if motion::Branch::fits(count) {
                return plan.block::<CORE>(node, start, prims, nodes, base, depth, threshold);
            }
            let (a, b) = plan.split();
            (Some(a), Some(b))
        } else {
            (None, None)
        };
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

        node.aabb_min = bmin;
        node.aabb_max = bmax;
        if CORE {
            node.pad_core();
        }

        if count <= 2 {
            node.left_or_first = start as u32;
            node.tri_count = count as u32;
            return 0;
        }

        let parent_area = half_area(bmin, bmax).max(1e-12);
        let leaf_cost = count as f32;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;

        // Fuse the three binning passes on large nodes. Small nodes often
        // have a degenerate axis, so keep the cheap scalar path for them.
        let fused = count >= 128;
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
            let mut occupied = 0u32;
            if !fused {
                let scale = (SAH_BINS as f32) / extent;
                for p in prims.iter() {
                    let b = (((p.centroid[axis] - cmin[axis]) * scale) as usize).min(SAH_BINS - 1);
                    bins[b].grow(p.bmin, p.bmax);
                    occupied |= 1 << b;
                }
            } else {
                // Large nodes are usually dense, so compute the mask after
                // binning to keep extra work out of the primitive loop.
                for (i, b) in bins.iter().enumerate() {
                    occupied |= ((b.count > 0) as u32) << i;
                }
            }

            if let Some((cost, split)) = axis_split(bins, occupied, parent_area, best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = cmin[axis] + extent * (split as f32 / SAH_BINS as f32);
            }
        }

        if best_cost >= leaf_cost && count <= 4 {
            node.left_or_first = start as u32;
            node.tri_count = count as u32;
            return 0;
        }

        // Both traversals have fixed stacks. Preserve the optional builder's
        // cutoff. In the default builder, after 32 arbitrary cuts, halving a
        // u32 count down to two needs at most 31 further levels.
        let limit = if CORE { 28 } else { 32 };
        let mid = if best_cost.is_finite() && depth < limit {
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

        node.left_or_first = base as u32;
        node.tri_count = 0;
        let ([l, r], tail) = nodes.split_first_chunk_mut::<2>().unwrap();
        let (left, right) = prims.split_at_mut(left_count);
        let first = base + 2;
        // Descendants are always packed in serial depth-first order. Give
        // each job its worst-case capacity, then close the gap once both
        // have finished. Leaf offsets already index the global primitive array.
        let (a, b) = if left_count.min(right_count) > threshold {
            let reserve = 2 * (left_count - 1);
            let (lo, hi) = tail.split_at_mut(reserve);
            let (a, b) = rayon::join(
                || Self::subdivide::<CORE>(l, start, left, lo, first, depth + 1, threshold, lp),
                || Self::subdivide::<CORE>(r, mid, right, hi, first + reserve, depth + 1, threshold, rp),
            );
            if reserve > a {
                let delta = (reserve - a) as u32;
                for n in std::iter::once(r).chain(&mut hi[..b]) {
                    if n.tri_count == 0 {
                        n.left_or_first -= delta;
                    }
                }
                tail.copy_within(reserve..reserve + b, a);
            }
            (a, b)
        } else {
            let a = Self::subdivide::<CORE>(l, start, left, tail, first, depth + 1, threshold, lp);
            let b = Self::subdivide::<CORE>(r, mid, right, &mut tail[a..], first + a, depth + 1, threshold, rp);
            (a, b)
        };
        2 + a + b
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
    let mut t0 = t_min;
    let mut t1 = t_max;
    for a in 0..3 {
        let (near, far) = ray_faces(node.aabb_min[a], node.aabb_max[a], inv_dir[a]);
        t0 = t0.max((near - origin[a]) * inv_dir[a]);
        t1 = t1.min((far - origin[a]) * inv_dir[a]);
    }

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
    flatten_still(scene, frame, true)
}

fn flatten_still(
    scene: &Scene,
    frame: &EvaluatedFrame,
    parallel_objects: bool,
) -> (Vec<PackedTri>, Vec<Material>, Vec<String>) {
    flatten_with_maps(scene, frame, parallel_objects, None)
}

/// Keep every material index stable, including visibility-specific copies.
/// Only the renderer discards unreferenced image bindings. The public
/// geometry API returns the full editable palette.
pub(crate) fn render_tris(scene: &Scene, frame: &EvaluatedFrame) -> (Vec<PackedTri>, Vec<Material>, Vec<String>) {
    render_pose_tris(scene, frame, true)
}

pub(crate) fn render_pose_tris(
    scene: &Scene,
    frame: &EvaluatedFrame,
    parallel_objects: bool,
) -> (Vec<PackedTri>, Vec<Material>, Vec<String>) {
    let active = scene
        .materials
        .values()
        .any(|m| m.maps.is_some())
        .then(|| scene.surface_material_ids());
    flatten_with_maps(scene, frame, parallel_objects, active.as_ref())
}

// Static and resident geometry must agree on the mask carried by each
// triangle. Preserve the base palette and share copies by material and mask.
fn material_for_visibility(
    scene: &Scene,
    id: &str,
    base: u32,
    materials: &mut Vec<Material>,
    hidden_map: &mut HashMap<(u32, u32), u32>,
) -> u32 {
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
}

fn flatten_with_maps(
    scene: &Scene,
    frame: &EvaluatedFrame,
    parallel_objects: bool,
    active: Option<&std::collections::HashSet<&str>>,
) -> (Vec<PackedTri>, Vec<Material>, Vec<String>) {
    let mut materials = Vec::with_capacity(scene.materials.len() + 1);
    let mut mat_map: HashMap<&str, u32> = HashMap::with_capacity(scene.materials.len() + 1);
    materials.push(Material::default());
    for (name, mat) in &scene.materials {
        let idx = materials.len() as u32;
        let mut material = mat.clone();
        if material.maps.is_some() && active.is_some_and(|ids| !ids.contains(name.as_str())) {
            material.maps = None;
        }
        materials.push(material);
        mat_map.insert(name.as_str(), idx);
    }
    let mut hidden_map = HashMap::new();
    let mut material_of = |id: &str, material_id: &str, materials: &mut Vec<Material>| -> u32 {
        let base = mat_map.get(material_id).copied().unwrap_or(0);
        material_for_visibility(scene, id, base, materials, &mut hidden_map)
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

    // Extract independent objects in scene order. Keep temporary storage
    // below ~18 MiB in addition to the final geometry. A single large
    // mesh already parallelizes internally and needs no extra copy.
    const BATCH: usize = 131_072;
    if parallel_objects
        && total_tris >= 8192
        && max_tris <= BATCH
        && max_tris <= total_tris / 2
        && !cfg!(target_arch = "wasm32")
        && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        struct Job<'a> {
            id: &'a str,
            object: &'a neoblender_ir::SceneObject,
            mesh: &'a neoblender_ir::TriMesh,
            mat: u32,
            index: u32,
        }
        // Group small primitives to amortize allocation and scheduling.
        // Larger objects retain an individual output buffer so a busy
        // worker can't delay a long chain of meshes behind a single one.
        let grain = (512 / max_tris).clamp(1, 64);
        let emit = |batch: &[Job<'_>], tris: &mut Vec<PackedTri>| {
            let groups: Vec<_> = batch
                .par_chunks(grain)
                .map(|jobs| {
                    let mut out = Vec::with_capacity(jobs.iter().map(|j| j.mesh.indices.len()).sum());
                    for j in jobs {
                        append_mesh(scene, frame, j.id, j.object, j.mesh, j.mat, j.index, None, &mut out);
                    }
                    out
                })
                .collect();
            for group in groups {
                tris.extend_from_slice(&group);
            }
        };
        let mut batch = Vec::new();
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
            batch.push(Job {
                id,
                object: obj,
                mesh,
                mat,
                index: obj_ids.len() as u32,
            });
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
        append_mesh(scene, frame, id, obj, mesh, mat_idx, obj_idx, None, &mut tris);
    }

    (tris, materials, obj_ids)
}

/// Transform authored normals only once per vertex. Zero is a sentinel
/// for using the individual face normal, including invalid input normals.
fn source_vertex_normals(
    mesh: &neoblender_ir::TriMesh,
    world: &Mat4,
    skinned: bool,
    parallel: bool,
) -> Option<Vec<[f32; 3]>> {
    if !mesh.source_normals || skinned || mesh.normals.len() != mesh.positions.len() {
        return None;
    }
    let normal_mat = world.inverse().map(|inv| inv.transpose()).unwrap_or(*world);
    let transform = |&n: &[f64; 3]| {
        let w = normal_mat.transform_vector(Vec3::from_array(n));
        let l = w.length();
        if l.is_finite() && l > 1e-12 {
            [(w.x / l) as f32, (w.y / l) as f32, (w.z / l) as f32]
        } else {
            [0.0; 3]
        }
    };
    Some(if parallel {
        use rayon::prelude::*;
        mesh.normals.par_iter().with_min_len(2048).map(transform).collect()
    } else {
        mesh.normals.iter().map(transform).collect()
    })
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
#[derive(Default)]
pub struct IncrementalSceneTris {
    pub tris: Vec<PackedTri>,
    pub materials: Vec<Material>,
    pub obj_ids: Vec<String>,
    pub obj_inv: Vec<[[f32; 4]; 3]>,
    slots: Vec<ObjSlot>,
    resolve_ties: bool,
    #[cfg(any(target_os = "macos", test))]
    pub(crate) had_opaque_ties: bool,
}

#[inline]
pub(crate) fn texture_inverse(world: &Mat4, texture_space: Option<&Mat4>) -> [[f32; 4]; 3] {
    let mut inv = world.inverse().unwrap_or(Mat4::IDENTITY);
    if let Some(space) = texture_space {
        inv = space.mul(&inv);
    }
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
    let mut out = Vec::with_capacity(mesh.indices.len());
    append_mesh(scene, frame, id, obj, mesh, mat_idx, obj_idx, override_world, &mut out);
    out
}

// Counting animation geometry must use exactly the same degeneracy test
// as packing. A CPU movie needs only this count from the GPU update store.
#[inline]
fn face_geometry(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> Option<[[f32; 3]; 3]> {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cx = e1[1] * e2[2] - e1[2] * e2[1];
    let cy = e1[2] * e2[0] - e1[0] * e2[2];
    let cz = e1[0] * e2[1] - e1[1] * e2[0];
    let clen = (cx * cx + cy * cy + cz * cz).sqrt();
    if clen < 1e-12 {
        return None;
    }
    let geo_n = [cx / clen, cy / clen, cz / clen];
    if geo_n == [0.; 3] {
        return None;
    }
    Some([e1, e2, geo_n])
}

fn animated_skin(scene: &Scene, obj: &neoblender_ir::SceneObject, mesh: &neoblender_ir::TriMesh) -> bool {
    obj.rig_attach.as_ref().is_some_and(|att| {
        att.bone_name.is_none()
            && mesh.skin_joints.len() == mesh.positions.len()
            && mesh.skin_weights.len() == mesh.positions.len()
            && !scene.rigs.is_empty()
    })
}

pub(crate) fn animation_triangle_count(scene: &Scene, frame: &EvaluatedFrame) -> usize {
    let mut counts = HashMap::new();
    let mut total = 0;
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
            continue;
        };
        if animated_skin(scene, obj, mesh) {
            // Skinning can collapse a triangle in the initial pose.
            total += flatten_single_object(scene, frame, id, 0, 0, None).len();
            continue;
        }
        // Rigid slots are packed in local space before the world transform.
        // Count once per shared mesh without allocating triangle or normal buffers.
        total += *counts.entry(&obj.mesh_id).or_insert_with(|| {
            let position = |i: u32| mesh.positions.get(i as usize).map(|v| v.map(|x| x as f32));
            mesh.indices
                .iter()
                .filter_map(|&[a, b, c]| face_geometry(position(a)?, position(b)?, position(c)?))
                .count()
        });
    }
    total
}

// A shared extractor for ordinary stills, parallel object batches and
// incremental rendering. Preserve scene order and write into the caller's
// allocation when possible.
#[allow(clippy::too_many_arguments)]
fn append_mesh(
    scene: &Scene,
    frame: &EvaluatedFrame,
    id: &str,
    obj: &neoblender_ir::SceneObject,
    mesh: &neoblender_ir::TriMesh,
    mat_idx: u32,
    obj_idx: u32,
    override_world: Option<Mat4>,
    out: &mut Vec<PackedTri>,
) {
    let world = override_world.unwrap_or_else(|| {
        frame
            .object_world
            .get(id)
            .copied()
            .unwrap_or_else(|| obj.transform.to_mat4())
    });
    let pose = if override_world.is_some() {
        MeshPose::rigid(mesh, world)
    } else {
        MeshPose::with_bones(scene, obj, mesh, world, &frame.bone_world)
    };
    let flip_winding = world.reverses_winding();

    let n_verts = mesh.positions.len();
    let has_uvs = mesh.uvs.len() == n_verts;
    // Authored normals are already in vertex order. Their cheap serial
    // conversion wins until there is a large amount of data to transform.
    let authored = mesh.source_normals && !pose.skinned() && mesh.normals.len() == n_verts;
    let threshold = if authored { 131072 } else { 16384 };
    let parallel = !cfg!(target_arch = "wasm32") && mesh.indices.len() >= threshold && rayon::current_num_threads() > 1;
    let transform = |i: usize| pose.position(i).to_f32_array();
    let world_pos: Vec<_> = if parallel {
        use rayon::prelude::*;
        (0..n_verts).into_par_iter().with_min_len(2048).map(transform).collect()
    } else {
        (0..n_verts).map(transform).collect()
    };

    let source = source_vertex_normals(mesh, &world, pose.skinned(), parallel);
    let all_flat = mesh.smooth_angle_deg <= 0.;
    let smooth = !all_flat && source.is_none();
    let first = out.len();
    let mut tri_vs = Vec::with_capacity(if smooth { mesh.indices.len() } else { 0 });
    let winding = |[a, b, c]: [u32; 3]| if flip_winding { [a, c, b] } else { [a, b, c] };
    let pack = |[ia, ib, ic]: [u32; 3]| {
        let (a, b, c) = (ia as usize, ib as usize, ic as usize);
        if a >= n_verts || b >= n_verts || c >= n_verts {
            return None;
        }
        let (p0, p1, p2) = (world_pos[a], world_pos[b], world_pos[c]);
        let [e1, e2, geo_n] = face_geometry(p0, p1, p2)?;
        let ids = [a, b, c];
        let corner = |v: usize| match &source {
            Some(n) if n[v] != [0.; 3] => n[v],
            _ => geo_n,
        };
        let uv = |v: usize| {
            if has_uvs {
                mesh.uvs[v].map(|x| x as f32)
            } else {
                [0.; 2]
            }
        };
        Some(PackedTri {
            v0: p0,
            e1,
            e2,
            n0: corner(a),
            n1: corner(b),
            n2: corner(c),
            geo_n,
            uv0: uv(a),
            uv1: uv(b),
            uv2: uv(c),
            extra_uv: ids.map(|i| mesh.extra_uvs.get(i).map_or([0.; 2], |u| u.map(|x| x as f32))),
            mat_idx,
            obj_idx,
        })
    };
    if parallel {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicBool, Ordering};
        // Keep an indexed iterator so Rayon can write directly to the
        // reserved tail in input order. A valid face always has a nonzero
        // geometric normal. Compact rejected slots only when necessary.
        let rejected = AtomicBool::new(false);
        out.par_extend(mesh.indices.par_iter().with_min_len(1024).map(|&indices| {
            pack(winding(indices)).unwrap_or_else(|| {
                rejected.store(true, Ordering::Relaxed);
                PackedTri::default()
            })
        }));
        if rejected.into_inner() {
            let mut end = first;
            for (i, &indices) in mesh.indices.iter().enumerate() {
                let j = first + i;
                if out[j].geo_n == [0.; 3] {
                    continue;
                }
                if end != j {
                    out[end] = out[j];
                }
                if smooth {
                    tri_vs.push(winding(indices));
                }
                end += 1;
            }
            out.truncate(end);
        } else if smooth {
            tri_vs.extend(mesh.indices.iter().copied().map(winding));
        }
    } else {
        for &indices in &mesh.indices {
            let ids = winding(indices);
            if let Some(tri) = pack(ids) {
                if smooth {
                    tri_vs.push(ids);
                }
                out.push(tri);
            }
        }
    }
    if smooth && first != out.len() {
        smooth_corners(&world_pos, &tri_vs, &mut out[first..], mesh.smooth_angle_deg);
    }
}

// Like the Blender export, weight corners by angle in each smooth fan,
// treating non-manifold edges as sharp. The gather order is significant.
fn smooth_corners(world_pos: &[[f32; 3]], tri_vs: &[[u32; 3]], tris: &mut [PackedTri], smooth_angle: f64) {
    let cos_sharp = (smooth_angle.clamp(0.0, 180.0).to_radians().cos()) as f32;
    let all_smooth = smooth_angle >= 179.9;
    use neoblender_ir::smoothing::{corner, incident_faces, SmoothFans};
    let (offsets, faces) = incident_faces(world_pos.len(), tri_vs, |_| true);

    let corner_angle = |ti: usize, v: usize| -> f32 {
        let (_, [o1, o2]) = corner(tri_vs[ti], v);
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
    // Per-worker union-find and edge slots. Within a fan, incident
    // corners always accumulate in the original order.
    struct Scratch {
        fans: SmoothFans,
        acc: Vec<[f32; 3]>,
    }
    let scratch = |base: usize, end: usize| Scratch {
        fans: SmoothFans::new(base, end),
        acc: Vec::new(),
    };
    let fan = |v: usize, ts: &[u32], tris: &[PackedTri], work: &mut Scratch, normals: &mut Vec<[f32; 3]>| {
        let Scratch { fans, acc } = work;
        let k = ts.len();
        let roots = fans.groups(v, ts, tri_vs, |a, b| {
            let g1 = tris[a].geo_n;
            let g2 = tris[b].geo_n;
            all_smooth || g1[0] * g2[0] + g1[1] * g2[1] + g1[2] * g2[2] >= cos_sharp
        });
        acc.clear();
        acc.resize(k, [0.0f32; 3]);
        for i in 0..k {
            let t = ts[i] as usize;
            let w = corner_angle(t, v);
            let g = tris[t].geo_n;
            let r = roots[i];
            acc[r][0] += g[0] * w;
            acc[r][1] += g[1] * w;
            acc[r][2] += g[2] * w;
        }
        for i in 0..k {
            let t = ts[i] as usize;
            let r = roots[i];
            let s = acc[r];
            let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            let nrm = if l > 1e-12 {
                [s[0] / l, s[1] / l, s[2] / l]
            } else {
                tris[t].geo_n
            };
            normals.push(nrm);
        }
    };
    let apply = |tris: &mut [PackedTri], v: usize, ts: &[u32], normals: &[[f32; 3]]| {
        for (&ti, &nrm) in ts.iter().zip(normals) {
            let t = ti as usize;
            let [a, b, _] = tri_vs[t].map(|i| i as usize);
            if v == a {
                tris[t].n0 = nrm;
            } else if v == b {
                tris[t].n1 = nrm;
            } else {
                tris[t].n2 = nrm;
            }
        }
    };
    // Distinct vertices can share a triangle, so workers write to disjoint
    // corner arrays and scatter once. Bound the combined edge scratch.
    let n = world_pos.len();
    let chunks = if !cfg!(target_arch = "wasm32") && tris.len() >= 16384 && rayon::current_num_threads() > 1 {
        n.div_ceil(2048)
            .min(rayon::current_num_threads() * 2)
            .min((16 << 20) / (n.max(1) * size_of::<(u32, u32)>()))
    } else {
        1
    };
    if chunks < 2 {
        let mut work = scratch(0, n);
        let mut normals = Vec::new();
        for (v, pair) in offsets.windows(2).enumerate() {
            let ts = &faces[pair[0]..pair[1]];
            if ts.is_empty() {
                continue;
            }
            normals.clear();
            fan(v, ts, tris, &mut work, &mut normals);
            apply(tris, v, ts, &normals);
        }
        return;
    }
    use rayon::prelude::*;
    let step = n.div_ceil(chunks);
    let parts: Vec<_> = (0..n)
        .into_par_iter()
        .step_by(step)
        .map(|start| {
            let end = (start + step).min(n);
            // Local meshes usually touch only a small range of neighbors.
            // Size the dense slots for that span, even in high-valence fans.
            let mut low = n;
            let mut high = 0usize;
            for &t in &faces[offsets[start]..offsets[end]] {
                for i in tri_vs[t as usize] {
                    low = low.min(i as usize);
                    high = high.max(i as usize + 1);
                }
            }
            let mut work = scratch(low, high);
            let mut normals = Vec::with_capacity(offsets[end] - offsets[start]);
            for v in start..end {
                let ts = &faces[offsets[v]..offsets[v + 1]];
                if !ts.is_empty() {
                    fan(v, ts, tris, &mut work, &mut normals);
                }
            }
            (start, end, normals)
        })
        .collect();
    for (start, end, normals) in parts {
        for v in start..end {
            let ts = &faces[offsets[v]..offsets[v + 1]];
            apply(tris, v, ts, &normals[offsets[v] - offsets[start]..]);
        }
    }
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
        || mat.ray_hidden != 0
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
        let mut hidden_map = HashMap::new();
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
            let base = mat_map.get(obj.material_id.as_str()).copied().unwrap_or(0);
            let mat_idx = material_for_visibility(scene, id, base, &mut materials, &mut hidden_map);
            let world = frame
                .object_world
                .get(id)
                .copied()
                .unwrap_or_else(|| obj.transform.to_mat4());
            obj_inv.push(texture_inverse(&world, mesh.texture_space()));

            let is_skinned = animated_skin(scene, obj, mesh);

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
            resolve_ties,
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
        self.update_for_refit(scene, frame).unwrap_or_else(|_| {
            // Degenerate skinned faces can appear and disappear. Rebuild all
            // object offsets, including the ones after the resized object.
            *self = Self::build(scene, frame, self.resolve_ties);
            IncrementalUpdate {
                dirty_ranges: self.slots.iter().map(|slot| slot.tri_range.clone()).collect(),
                moved_objects: self.slots.len(),
                moved_tris: self.tris.len(),
                total_tris: self.tris.len(),
            }
        })
    }

    /// Fixed-size GPU buffers cannot accept a resized object even if the
    /// scene's total face count is unchanged. Discard the session on error
    /// before uploading any ranges or refitting the acceleration structure.
    pub(crate) fn update_for_refit(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
    ) -> Result<IncrementalUpdate, String> {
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
                if updated.len() != slot.tri_range.len() {
                    return Err(format!(
                        "skinned object '{}' changed triangle count from {} to {} at frame {}, GPU animation requires fixed topology",
                        slot.id, slot.tri_range.len(), updated.len(), frame.frame
                    ));
                }
                self.tris[slot.tri_range.clone()].copy_from_slice(&updated);
            } else if !defer_rigid {
                transform_local_tris_into(&slot.local_tris, &new_world, &mut self.tris[slot.tri_range.clone()]);
            }
            let space = scene.meshes.get(&obj.mesh_id).and_then(|m| m.texture_space());
            self.obj_inv[slot.obj_idx as usize] = texture_inverse(&new_world, space);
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

        Ok(IncrementalUpdate {
            dirty_ranges,
            moved_objects,
            moved_tris,
            total_tris,
        })
    }
}

/// Walk a pose's bounds alongside a traversal of scene.objects. Both maps
/// use the same sorted IDs. Missing, hidden and extra objects must not
/// shift the next match, even for hand-constructed frames.
pub(crate) fn ordered_bounds<'a>(frame: &'a EvaluatedFrame) -> impl FnMut(&str) -> Option<&'a Aabb> {
    let mut iter = frame.object_aabb.iter().peekable();
    move |id| {
        while iter.next_if(|(key, _)| key.as_str() < id).is_some() {}
        iter.next_if(|(key, _)| key.as_str() == id).map(|(_, bb)| bb)
    }
}

/// Resolve hero scene AABB (preferring non-floor/backdrop objects so studio views zoom cleanly onto hero geometry).
pub(crate) fn resolve_scene_aabb(scene: &Scene, frame: &EvaluatedFrame) -> Aabb {
    let mut hero = Aabb::EMPTY;
    let mut all = Aabb::EMPTY;
    let mut bounds = ordered_bounds(frame);
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let bb = if let Some(aabb) = bounds(id) {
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
    let mut cam = scene.active_camera();
    frame.camera_optics.apply(&mut cam);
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

#[test]
fn occupied_sah_splits_match_all_twelve_bin_layouts() {
    for mask in 0..(1u32 << SAH_BINS) {
        let mut bins = [Bin::EMPTY; SAH_BINS];
        for (i, bin) in bins.iter_mut().enumerate() {
            if mask & (1 << i) != 0 {
                let x = i as f32 / 13.;
                bin.grow([x, -0., -x], [x + 0.1, 1., x]);
                bin.count = 1 + (i as u32 % 4);
            }
        }
        // Independent reference: recompute both sides at every boundary,
        // including all duplicates, in the builder's original gather order.
        let mut expected = None;
        let mut best = f32::INFINITY;
        for split in (1..SAH_BINS).rev() {
            let (mut left, mut right) = (Bin::EMPTY, Bin::EMPTY);
            for bin in &bins[..split] {
                left.grow_bin(bin);
            }
            for bin in bins[split..].iter().rev() {
                right.grow_bin(bin);
            }
            if left.count != 0 && right.count != 0 {
                let la = half_area(left.bmin, left.bmax);
                let ra = half_area(right.bmin, right.bmax);
                let cost = 0.5 + (la * left.count as f32 + ra * right.count as f32) / 7.;
                if cost < best {
                    best = cost;
                    expected = Some((cost, split));
                }
            }
        }
        assert_eq!(axis_split(&bins, mask, 7., f32::INFINITY), expected, "mask={mask}");
        assert_eq!(axis_split(&bins, mask, 7., best), None, "axis tie mask={mask}");
    }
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
    fn skinned_emitter_topology_changes_require_rebuild() {
        use neoblender_ir::{Bone, Rig, RigAttachment};
        let mut mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
        mesh.skin_joints = vec![[0; 4]; 3];
        mesh.skin_weights = vec![[1., 0., 0., 0.]; 3];
        let mut scene = scene_with(mesh, 0.);
        let lamp = Material {
            emission: [1.; 3],
            emission_strength: 10.,
            ..Material::default()
        };
        scene.materials.insert("studio_clay".into(), lamp);
        scene.objects.get_mut("o").unwrap().rig_attach = Some(RigAttachment {
            rig_id: "arm".into(),
            bone_name: None,
        });
        let bone = Bone {
            name: "joint".into(),
            parent: None,
            head: [0.; 3],
            tail: [0., 0., 1.],
            roll_deg: 0.,
        };
        scene.rigs.insert(
            "arm".into(),
            Rig {
                id: "arm".into(),
                origin: Transform::IDENTITY,
                bones: vec![bone],
            },
        );
        let mut a = EvaluatedFrame::default();
        a.bone_world
            .insert(("arm".into(), "joint".into()), (Mat4::IDENTITY, [0.; 3], [0., 0., 1.]));
        a.object_world.insert("o".into(), Mat4::IDENTITY);
        let mut b = a.clone();
        b.frame = 1.;
        b.object_world
            .insert("o".into(), Mat4::from_scale(Vec3::new(0., 1., 1.)));
        let area = |v: &IncrementalSceneTris| {
            v.tris
                .iter()
                .map(|p| 0.5 * (p.e1[0] * p.e2[1] - p.e1[1] * p.e2[0]).abs())
                .sum::<f32>()
        };
        let mut from_a = IncrementalSceneTris::for_metal(&scene, &a);
        let mut from_b = IncrementalSceneTris::for_metal(&scene, &b);
        let fresh = [area(&from_b), area(&from_a)];
        assert_eq!(fresh, [0., 0.5]);
        for (origin, target, counts) in [(&a, &b, "1 to 0"), (&b, &a, "0 to 1")] {
            let mut resident = IncrementalSceneTris::for_metal(&scene, origin);
            assert!(resident.update_for_refit(&scene, origin).is_ok());
            let err = resident.update_for_refit(&scene, target).unwrap_err();
            assert!(err.contains(counts) && err.contains("fixed topology"));
        }
        from_a.update_frame(&scene, &b);
        from_b.update_frame(&scene, &a);
        let inc = [area(&from_a), area(&from_b)];
        assert_eq!(
            inc, fresh,
            "incremental geometry passed to light refresh must follow the animated mesh"
        );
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
                ray_hidden: neoblender_ir::RayVisibility::CAMERA,
                ..Default::default()
            },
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
    fn texture_frames_follow_incremental_motion_and_anisotropic_bounds() {
        let mut mesh = TriMesh::new(vec![[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
        mesh.texture_spaces
            .push(Some(Mat4::from_translation(Vec3::new(-1., 5., 0.))));
        let mut scene = scene_with(mesh, 0.);
        for mat in scene.materials.values_mut() {
            mat.anisotropic = 0.7;
        }
        let mut frame = EvaluatedFrame::default();
        let mut inc = IncrementalSceneTris::new(&scene, &frame);
        assert_eq!(inc.obj_inv[0][0][3], -1.);
        assert_eq!(
            crate::pathtracer::object_texspaces(&scene, &inc.obj_ids)[0],
            [0., 5.5, 0., 0.5, 1., 0.5]
        );
        frame
            .object_world
            .insert("o".into(), Mat4::from_translation(Vec3::new(3., 0., 1.)));
        inc.update_frame(&scene, &frame);
        assert_eq!(inc.obj_inv[0][0][3], -4.);
        assert_eq!(inc.obj_inv, IncrementalSceneTris::new(&scene, &frame).obj_inv);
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parallel_extraction_preserves_corner_order_and_rejected_slots() {
        let serial = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let mut mesh = neoblender_kernel::make_sphere(1., 145, 76);
        mesh.positions.extend(vec![[0.; 3]; 4200]); // includes a whole chunk of unused vertices
        let n = mesh.positions.len();
        mesh.uvs = (0..n).map(|i| [i as f64 / 137., 0.625]).collect();
        mesh.extra_uvs = (0..n).map(|i| [0.875, i as f64 / 49.]).collect();
        let valid = mesh.indices.len();
        mesh.indices.insert(0, [0; 3]);
        mesh.indices.insert(4097, [0, u32::MAX, 1]);
        mesh.indices.push([1; 3]);
        let mut scene = scene_with(mesh, 31.);
        scene.objects.get_mut("o").unwrap().transform.scale = [-1., 1.25, 0.75];
        // Later objects must leave exactly the same primitive prefix in place.
        let mut other = scene.objects["o"].clone();
        other.id = "second".into();
        other.transform.translation[2] = 3.;
        scene.objects.insert(other.id.clone(), other);
        for angle in [0., 16., 180.] {
            scene.meshes.get_mut("m").unwrap().smooth_angle_deg = angle;
            let flatten = || flatten_still(&scene, &EvaluatedFrame::default(), false).0;
            let a = serial.install(flatten);
            let b = workers.install(flatten);
            assert_eq!(a.len(), valid * 2);
            assert_eq!(a.len(), b.len());
            for (i, (left, right)) in a.iter().zip(&b).enumerate() {
                assert_eq!(left, right, "primitive {i}");
            }
        }
    }

    #[test]
    fn smoothing_respects_creases_and_non_manifold_edges() {
        // The faces share the x axis and meet at a right angle. An
        // unreferenced vertex exercises the empty span in the face list.
        let mut mesh = TriMesh::new(
            vec![
                [0.; 3],
                [1., 0., 0.],
                [0.; 3],
                [0., 1., 0.],
                [0., 0., 1.],
                [0., -1., 0.],
            ],
            vec![[0, 1, 3], [1, 0, 4]],
        );
        let flatten = |mesh: &TriMesh| flatten_scene_tris(&scene_with(mesh.clone(), 0.), &EvaluatedFrame::default()).0;
        mesh.smooth_angle_deg = 89.;
        let sharp = flatten(&mesh);
        assert_eq!(sharp[0].n0, [0., 0., 1.]);
        assert_eq!(sharp[1].n1, [0., 1., 0.]);
        mesh.smooth_angle_deg = 180.;
        let smooth = flatten(&mesh);
        for n in [smooth[0].n0, smooth[0].n1, smooth[1].n0, smooth[1].n1] {
            assert!((n[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6 && n[1] == n[2]);
        }
        assert_eq!(smooth[0].n2, [0., 0., 1.]);
        mesh.indices.push([1, 0, 5]);
        let split = flatten(&mesh);
        assert_eq!(split.len(), 3);
        for t in split {
            assert_eq!([t.n0, t.n1, t.n2], [t.geo_n; 3]);
        }
    }

    #[test]
    fn high_valence_caps_do_not_smooth_into_the_side_wall() {
        let mesh = neoblender_kernel::make_cylinder(1., 1.2, 1024);
        let (tris, _, _) = flatten_scene_tris(&scene_with(mesh, 0.), &EvaluatedFrame::default());
        assert_eq!(tris.len(), 4096);
        for t in &tris {
            for n in [t.n0, t.n1, t.n2] {
                if t.geo_n[2].abs() > 0.9 {
                    assert!((n[2] - t.geo_n[2]).abs() < 1e-6);
                } else {
                    assert_eq!(n[2], 0.);
                }
            }
        }
    }

    #[test]
    fn cpu_movie_count_matches_the_packed_store_with_instances_and_invalid_faces() {
        let mut mesh = TriMesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1e-14]],
            vec![[0, 1, 2]],
        );
        mesh.indices.extend([[3, 0, 1], [0, 0, 0], [1, 2, u32::MAX]]);
        let mut scene = scene_with(mesh, 30.);
        for (name, visible) in [("instance", true), ("hidden", false)] {
            let mut object = scene.objects["o"].clone();
            object.id = name.into();
            object.visible = visible;
            scene.objects.insert(object.id.clone(), object);
        }
        let frame = EvaluatedFrame::default();
        let count = animation_triangle_count(&scene, &frame);
        assert_eq!(count, 2);
        assert_eq!(count, IncrementalSceneTris::new(&scene, &frame).tris.len());
    }

    #[test]
    fn invalid_faces_do_not_shift_authored_attributes() {
        let mut mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
        mesh.indices = vec![[1, 0, u32::MAX], [0, 0, 1], [2, 0, 1], [3, 2, 1]];
        mesh.source_normals = true;
        mesh.normals = vec![[0., 0., 1.], [0., 1., 0.], [1., 0., 0.]];
        mesh.uvs = vec![[1., 0.], [0., 1.], [0.5, 0.5]];
        mesh.extra_uvs = vec![[0.25, 0.75]];
        let (tris, _, _) = flatten_scene_tris(&scene_with(mesh, 0.), &EvaluatedFrame::default());
        assert_eq!(tris.len(), 1);
        let t = &tris[0];
        assert_eq!([t.n0, t.n1, t.n2], [[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]]);
        assert_eq!([t.uv0, t.uv1, t.uv2], [[0.5, 0.5], [1., 0.], [0., 1.]]);
        assert_eq!(t.extra_uv, [[0.; 2], [0.25, 0.75], [0.; 2]]);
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
    fn incremental_visibility_matches_stills_for_shared_materials_and_refits() {
        use neoblender_ir::RayVisibility as Rays;
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script("cover=box(1,1,1)\nother=box(1,1,1) | move(2,0,0)", true)
            .unwrap();
        let scene = &mut session.scene;
        assert_eq!(scene.objects["cover"].material_id, scene.objects["other"].material_id);
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        let mut moved = frame.clone();
        moved
            .object_world
            .insert("cover".into(), Mat4::from_translation(Vec3::new(0., 2., 0.)));
        for (cover, other, copies) in [
            (0, 0, 0),
            (Rays::CAMERA, 0, 1),
            (Rays::SHADOW, 0, 1),
            (Rays::CAMERA, Rays::CAMERA, 1),
            (Rays::CAMERA, Rays::GLOSSY | Rays::TRANSMISSION, 2),
        ] {
            for (id, mask) in [("cover", cover), ("other", other)] {
                scene
                    .ray_visibility
                    .insert(id.into(), Rays::from_bits(Rays::ALL & !mask));
            }
            let (still, palette, ids) = flatten_scene_tris(scene, &frame);
            assert_eq!(still.len(), 24);
            let verify = |inc: &IncrementalSceneTris| {
                assert_eq!(inc.materials.len(), scene.materials.len().max(1) + copies);
                assert_eq!(inc.obj_ids, ids);
                assert_eq!(inc.tris.len(), still.len());
                for (a, b) in still.iter().zip(&inc.tris) {
                    assert_eq!(a.obj_idx, b.obj_idx);
                    let material = &inc.materials[b.mat_idx as usize];
                    assert_eq!(material, &palette[a.mat_idx as usize]);
                    let expected = if ids[a.obj_idx as usize] == "cover" {
                        cover
                    } else {
                        other
                    };
                    assert_eq!(material.ray_hidden, expected);
                }
            };
            for mut inc in [
                IncrementalSceneTris::new(scene, &frame),
                IncrementalSceneTris::for_metal(scene, &frame),
            ] {
                verify(&inc);
                assert_eq!(inc.update_for_refit(scene, &moved).unwrap().moved_tris, 12);
                verify(&inc);
            }
        }
        assert!(scene.materials.values().all(|m| m.ray_hidden == 0));
    }

    #[test]
    fn small_mesh_batches_keep_all_hidden_materials_and_corner_order() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script("a = box(1,2,3) | mat(\"gold\")", true).unwrap();
        let scene = &mut s.scene;
        let proto = scene.objects["a"].clone();
        let mesh = scene.meshes.get_mut(&proto.mesh_id).unwrap();
        mesh.indices.push([0; 3]);
        for i in 0..820 {
            let mut copy = proto.clone();
            copy.id = format!("b{i:04}");
            copy.transform.translation[0] = 3.0 * i as f64;
            if i % 5 == 0 {
                copy.transform.scale[2] = -1.;
            }
            scene.ray_visibility.insert(
                copy.id.clone(),
                neoblender_ir::RayVisibility {
                    shadow: i % 3 > 0,
                    camera: i % 7 > 0,
                    ..Default::default()
                },
            );
            scene.objects.insert(copy.id.clone(), copy);
        }
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        let baseline = flatten_still(scene, &frame, false);
        assert!(baseline.0.len() >= 8192 && baseline.1.len() >= 5);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let result = pool.install(|| flatten_scene_tris(scene, &frame));
        assert_eq!(baseline.1, result.1);
        assert_eq!(baseline.2, result.2);
        assert_eq!(baseline.0.len(), result.0.len());
        for (i, (x, y)) in baseline.0.iter().zip(&result.0).enumerate() {
            assert_eq!(x, y, "face {i}");
        }
    }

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
            assert_eq!(m, materials);
            assert_eq!(t.len(), p.len());
            for (i, (x, y)) in t.iter().zip(&p).enumerate() {
                assert_eq!(x, y, "triangle {i}");
            }
        }
    }
}
