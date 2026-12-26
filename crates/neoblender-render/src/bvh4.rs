//! 4-wide BVH for the path tracer, collapsed from the binary SAH [`Bvh`].
//!
//! One slab test covers four child boxes, using NEON on Arm64 and an ordered scalar test elsewhere.
//! Triangle hit tests read a compact 36-byte vertex/edge array instead of the
//! ~116-byte shading record; triangle indices stay identical to `Bvh::tris`, so hits index the same data.
//! Hit results are bit-identical to the binary traversal: same box and triangle arithmetic, and the
//! closest hit does not depend on traversal order.

#[cfg(feature = "bench-traversal")]
pub(crate) mod walk;

use crate::bvh::{ray_faces, Bvh, PackedTri};
use std::mem::MaybeUninit;
use std::sync::Arc;

const EMPTY: u32 = u32::MAX;
// At most three pending siblings per level. Both builders cap depth below 64.
const STACK: usize = 192;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Node4 {
    bmin: [[f32; 4]; 3],
    bmax: [[f32; 4]; 3],
    /// Inner child: node index (count == 0). Leaf: first triangle (count > 0). Empty slot: `EMPTY`.
    child: [u32; 4],
    /// Low byte is a unique visit bit (0..3 for leaves, 4..7 for
    /// interiors). High bits hold the triangle count, zero for interiors.
    /// An unoccupied lane never contributes a bit, even on a slab face.
    lane: [u32; 4],
}

impl Node4 {
    const fn empty() -> Self {
        Self {
            bmin: [[f32::INFINITY; 4]; 3],
            bmax: [[f32::NEG_INFINITY; 4]; 3],
            child: [EMPTY; 4],
            lane: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TriV {
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
}

impl TriV {
    pub(crate) fn collect(tris: &[PackedTri]) -> Arc<Vec<Self>> {
        let vertex = |t: &PackedTri| Self {
            v0: t.v0,
            e1: t.e1,
            e2: t.e2,
        };
        if !cfg!(target_arch = "wasm32") && tris.len() >= 32768 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            Arc::new(tris.par_iter().with_min_len(4096).map(vertex).collect())
        } else {
            Arc::new(tris.iter().map(vertex).collect())
        }
    }

    #[inline]
    pub(crate) fn matches(&self, t: &PackedTri) -> bool {
        [self.v0, self.e1, self.e2].map(|v| v.map(f32::to_bits)) == [t.v0, t.e1, t.e2].map(|v| v.map(f32::to_bits))
    }
}

pub(crate) struct Bvh4 {
    nodes: Vec<Node4>,
    tv: Arc<Vec<TriV>>,
    // Tests compare the portable reference and optimized walk on the same tree.
    #[cfg(test)]
    fast: bool,
}

#[inline(always)]
fn half_area(b: &crate::bvh::BvhNode) -> f32 {
    let d = [
        b.aabb_max[0] - b.aabb_min[0],
        b.aabb_max[1] - b.aabb_min[1],
        b.aabb_max[2] - b.aabb_min[2],
    ];
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

impl Bvh4 {
    // The vertex array is owned and budgeted by the binary layout.
    pub(crate) fn index_bytes(&self) -> usize {
        size_of::<Self>() + self.nodes.capacity() * size_of::<Node4>()
    }

    pub(crate) fn trim_nodes(&mut self) {
        self.nodes.shrink_to_fit();
    }

    pub(crate) fn from_bvh(b: &Bvh) -> Self {
        Self::with_vertices(b, TriV::collect(&b.tris))
    }

    pub(crate) fn with_vertices(b: &Bvh, tv: Arc<Vec<TriV>>) -> Self {
        debug_assert_eq!(tv.len(), b.tris.len());
        let mut nodes = Vec::with_capacity(b.nodes.len() / 2 + 1);
        if !b.nodes.is_empty() {
            if b.nodes[0].tri_count > 0 {
                // whole scene is one leaf
                let mut n = Node4::empty();
                Self::set_slot(&mut n, 0, &b.nodes[0], b.nodes[0].left_or_first, b.nodes[0].tri_count);
                nodes.push(n);
            } else {
                Self::collapse(b, 0, &mut nodes);
            }
        }
        Self {
            nodes,
            tv,
            #[cfg(test)]
            fast: true,
        }
    }

    fn set_slot(n: &mut Node4, slot: usize, bn: &crate::bvh::BvhNode, child: u32, count: u32) {
        for a in 0..3 {
            n.bmin[a][slot] = bn.aabb_min[a];
            n.bmax[a][slot] = bn.aabb_max[a];
        }
        n.child[slot] = child;
        // Both binary builders split any group larger than four, even
        // after reaching the depth limit (median fallback).
        debug_assert!(count <= 4);
        n.lane[slot] = count << 8 | 1 << (slot + 4 * (count == 0) as usize);
    }

    /// Collapse the binary subtree rooted at inner node `bi` into one 4-wide node (plus descendants).
    fn collapse(b: &Bvh, bi: usize, nodes: &mut Vec<Node4>) -> u32 {
        let me = nodes.len();
        nodes.push(Node4::empty());
        let l = b.nodes[bi].left_or_first as usize;
        let mut kids = [l, l + 1, 0, 0];
        let mut used = 2;
        // open the largest inner child until there are four slots
        while used < 4 {
            let pick = kids[..used]
                .iter()
                .enumerate()
                .filter(|(_, &k)| b.nodes[k].tri_count == 0)
                .max_by(|a, c| half_area(&b.nodes[*a.1]).total_cmp(&half_area(&b.nodes[*c.1])))
                .map(|(i, _)| i);
            let Some(i) = pick else { break };
            let k = kids[i];
            let kl = b.nodes[k].left_or_first as usize;
            kids.copy_within(i + 1..used, i + 2);
            kids[i] = kl;
            kids[i + 1] = kl + 1;
            used += 1;
        }
        for (slot, &k) in kids[..used].iter().enumerate() {
            let bn = b.nodes[k];
            if bn.tri_count > 0 {
                Self::set_slot(&mut nodes[me], slot, &bn, bn.left_or_first, bn.tri_count);
            } else {
                let c = Self::collapse(b, k, nodes);
                Self::set_slot(&mut nodes[me], slot, &bn, c, 0);
            }
        }
        me as u32
    }

    // NEON minNum/maxNum match Rust's f32::{min,max} NaN handling. Pack
    // the four comparisons into a bit mask with one horizontal reduction.
    // Keep lane order identical so coplanar hits use the same tie breaking.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    fn neon_slab(n: &Node4, o: [f32; 3], idir: [f32; 3], t_max: f32) -> ([f32; 4], u32) {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled by cfg. Each load and store touches exactly
        // one four-element array of the corresponding type, all initialized.
        unsafe {
            let faces = |a: usize| {
                let org = vdupq_n_f32(o[a]);
                let inv = vdupq_n_f32(idir[a]);
                let (near, far) = ray_faces(&n.bmin[a], &n.bmax[a], idir[a]);
                (
                    vmulq_f32(vsubq_f32(vld1q_f32(near.as_ptr()), org), inv),
                    vmulq_f32(vsubq_f32(vld1q_f32(far.as_ptr()), org), inv),
                )
            };
            let (a, b) = faces(0);
            let (c, d) = faces(1);
            let (e, f) = faces(2);
            // Balanced reductions keep two independent chains in flight.
            let entry = vmaxnmq_f32(vmaxnmq_f32(vdupq_n_f32(0.), a), vmaxnmq_f32(c, e));
            let exit = vminnmq_f32(vminnmq_f32(vdupq_n_f32(t_max), b), vminnmq_f32(d, f));
            // At most one of each tag can contribute. A single reduction
            // gives both masks without a separate empty/leaf comparison.
            let bits = vandq_u32(vcgeq_f32(exit, entry), vld1q_u32(n.lane.as_ptr()));
            let mut dist = [0.; 4];
            vst1q_f32(dist.as_mut_ptr(), entry);
            (dist, vaddvq_u32(bits) & 255)
        }
    }

    /// Entry distances, leaf lanes (bits 0..3) and inner lanes (bits 4..7).
    #[inline(always)]
    fn test4(n: &Node4, o: [f32; 3], idir: [f32; 3], t_max: f32) -> ([f32; 4], u32) {
        let (nx, fx) = ray_faces(&n.bmin[0], &n.bmax[0], idir[0]);
        let (ny, fy) = ray_faces(&n.bmin[1], &n.bmax[1], idir[1]);
        let (nz, fz) = ray_faces(&n.bmin[2], &n.bmax[2], idir[2]);
        let mut mask = 0u32;
        let mut lane = |i: usize| {
            let near = 0.0f32
                .max((nx[i] - o[0]) * idir[0])
                .max((ny[i] - o[1]) * idir[1])
                .max((nz[i] - o[2]) * idir[2]);
            let far = t_max
                .min((fx[i] - o[0]) * idir[0])
                .min((fy[i] - o[1]) * idir[1])
                .min((fz[i] - o[2]) * idir[2]);
            mask |= 0u32.wrapping_sub((far >= near) as u32) & n.lane[i];
            near
        };
        let dist = [lane(0), lane(1), lane(2), lane(3)];
        (dist, mask & 255)
    }

    #[inline(always)]
    fn slab<const FAST: bool>(n: &Node4, o: [f32; 3], idir: [f32; 3], t_max: f32) -> ([f32; 4], u32) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if FAST {
            return Self::neon_slab(n, o, idir, t_max);
        }
        Self::test4(n, o, idir, t_max)
    }

    /// Möller–Trumbore, same arithmetic as `bvh::intersect_tri`.
    #[inline(always)]
    fn tri(t: &TriV, o: [f32; 3], d: [f32; 3], t_min: f32, t_max: f32) -> Option<(f32, f32, f32)> {
        let pvec = [
            d[1] * t.e2[2] - d[2] * t.e2[1],
            d[2] * t.e2[0] - d[0] * t.e2[2],
            d[0] * t.e2[1] - d[1] * t.e2[0],
        ];
        let det = t.e1[0] * pvec[0] + t.e1[1] * pvec[1] + t.e1[2] * pvec[2];
        if det.abs() < 1e-10 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = [o[0] - t.v0[0], o[1] - t.v0[1], o[2] - t.v0[2]];
        let u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let qvec = [
            tvec[1] * t.e1[2] - tvec[2] * t.e1[1],
            tvec[2] * t.e1[0] - tvec[0] * t.e1[2],
            tvec[0] * t.e1[1] - tvec[1] * t.e1[0],
        ];
        let v = (d[0] * qvec[0] + d[1] * qvec[1] + d[2] * qvec[2]) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let tt = (t.e2[0] * qvec[0] + t.e2[1] * qvec[1] + t.e2[2] * qvec[2]) * inv_det;
        if tt >= t_min && tt <= t_max {
            Some((tt, u, v))
        } else {
            None
        }
    }

    /// Closest hit `(t, u, v, tri)`, skipping triangle `skip` (self-intersection).
    #[inline]
    pub(crate) fn intersect(
        &self,
        o: [f32; 3],
        d: [f32; 3],
        idir: [f32; 3],
        t_max: f32,
        skip: u32,
    ) -> Option<(f32, f32, f32, u32)> {
        #[cfg(test)]
        if !self.fast {
            return self.intersect_impl::<false>(o, d, idir, t_max, skip);
        }
        self.intersect_impl::<true>(o, d, idir, t_max, skip)
    }

    #[inline]
    fn intersect_impl<const FAST: bool>(
        &self,
        o: [f32; 3],
        d: [f32; 3],
        idir: [f32; 3],
        mut t_max: f32,
        skip: u32,
    ) -> Option<(f32, f32, f32, u32)> {
        #[cfg(feature = "bench-traversal")]
        let mut walk = walk::Ray::new(false);
        if self.nodes.is_empty() {
            return None;
        }
        let mut stack: [MaybeUninit<(u32, f32)>; STACK] = [MaybeUninit::uninit(); STACK];
        let mut sp = 0usize;
        let mut cur = 0u32;
        let mut best: Option<(f32, f32, f32, u32)> = None;
        loop {
            let n = &self.nodes[cur as usize];
            let (tn, mask) = Self::slab::<FAST>(n, o, idir, t_max);
            #[cfg(feature = "bench-traversal")]
            walk.node(mask);

            let mut lanes = mask >> 4;
            if mask >= 16 && mask.is_power_of_two() {
                // One interior slot, no leaves could have tightened the interval.
                cur = n.child[lanes.trailing_zeros() as usize];
                continue;
            }
            let mut leaves = mask & 15;
            while leaves != 0 {
                let i = leaves.trailing_zeros() as usize;
                leaves &= leaves - 1;
                let c = n.lane[i] >> 8;
                #[cfg(feature = "bench-traversal")]
                walk.leaf();
                let first = n.child[i];
                for idx in first..first + c {
                    if idx == skip {
                        continue;
                    }
                    #[cfg(feature = "bench-traversal")]
                    walk.test(tn[i] > t_max);
                    if let Some((t, u, v)) = Self::tri(&self.tv[idx as usize], o, d, 1e-7, t_max) {
                        #[cfg(feature = "bench-traversal")]
                        walk.hit();

                        t_max = t;
                        best = Some((t, u, v, idx));
                    }
                }
            }
            // Preserve ascending leaf order and stable near-first order
            // for ties. A single interior lane needs no scratch storage.
            if lanes != 0 {
                let first = lanes.trailing_zeros() as usize;
                lanes &= lanes - 1;
                if lanes == 0 {
                    if tn[first] <= t_max {
                        cur = n.child[first];
                        continue;
                    }
                } else if lanes.is_power_of_two() {
                    let second = lanes.trailing_zeros() as usize;
                    let (a, b) = if tn[second] < tn[first] {
                        (second, first)
                    } else {
                        (first, second)
                    };
                    if tn[b] <= t_max {
                        stack[sp] = MaybeUninit::new((n.child[b], tn[b]));
                        sp += 1;
                    }
                    if tn[a] <= t_max {
                        cur = n.child[a];
                        continue;
                    }
                } else {
                    let mut inner = [(first, tn[first]); 4];
                    let mut ni = 1;
                    while lanes != 0 {
                        let slot = lanes.trailing_zeros() as usize;
                        lanes &= lanes - 1;
                        let mut p = ni;
                        while p > 0 && inner[p - 1].1 > tn[slot] {
                            inner[p] = inner[p - 1];
                            p -= 1;
                        }
                        inner[p] = (slot, tn[slot]);
                        ni += 1;
                    }
                    for &(slot, dist) in inner[1..ni].iter().rev() {
                        if dist <= t_max {
                            stack[sp] = MaybeUninit::new((n.child[slot], dist));
                            sp += 1;
                        }
                    }
                    if inner[0].1 <= t_max {
                        cur = n.child[inner[0].0];
                        continue;
                    }
                }
            }
            // pop the next node still in front of the closest hit
            loop {
                if sp == 0 {
                    return best;
                }
                sp -= 1;
                // SAFETY: entries below `sp` were written before being counted.
                let (node, dist) = unsafe { stack[sp].assume_init() };
                if dist <= t_max {
                    cur = node;
                    break;
                }
                #[cfg(feature = "bench-traversal")]
                walk.skip();
            }
        }
    }

    /// Shadow-ray transmittance: product of `pass(tri)` over every triangle crossed before `t_max`
    /// (0 as soon as an opaque one is hit), skipping `skip`/`skip2`.
    /// A material returning `None` is invisible to shadow rays and
    /// consumes no transparency budget. Even `Some(1.)` is a crossing.
    #[inline]
    pub(crate) fn transmittance(
        &self,
        o: [f32; 3],
        d: [f32; 3],
        idir: [f32; 3],
        t_max: f32,
        skip: u32,
        skip2: u32,
        max_crossings: u32,
        pass: impl Fn(u32, Option<[f32; 2]>) -> Option<f32>,
    ) -> f32 {
        #[cfg(test)]
        if !self.fast {
            return self.transmittance_impl::<false>(o, d, idir, t_max, skip, skip2, max_crossings, pass);
        }
        self.transmittance_impl::<true>(o, d, idir, t_max, skip, skip2, max_crossings, pass)
    }

    #[inline]
    fn transmittance_impl<const FAST: bool>(
        &self,
        o: [f32; 3],
        d: [f32; 3],
        idir: [f32; 3],
        t_max: f32,
        skip: u32,
        skip2: u32,
        max_crossings: u32,
        pass: impl Fn(u32, Option<[f32; 2]>) -> Option<f32>,
    ) -> f32 {
        #[cfg(feature = "bench-traversal")]
        let mut walk = walk::Ray::new(true);
        if self.nodes.is_empty() {
            return 1.0;
        }
        let mut stack: [MaybeUninit<u32>; STACK] = [MaybeUninit::uninit(); STACK];
        let mut sp = 0usize;
        let mut cur = 0u32;
        let mut trans = 1.0f32;
        let mut crossings = 0u32;
        loop {
            let n = &self.nodes[cur as usize];
            let (_, mask) = Self::slab::<FAST>(n, o, idir, t_max);
            #[cfg(feature = "bench-traversal")]
            walk.node(mask);

            let mut lanes = mask >> 4;
            let mut leaves = mask & 15;
            while leaves != 0 {
                let i = leaves.trailing_zeros() as usize;
                leaves &= leaves - 1;
                let c = n.lane[i] >> 8;
                #[cfg(feature = "bench-traversal")]
                walk.leaf();
                let first = n.child[i];
                for idx in first..first + c {
                    if idx == skip || idx == skip2 {
                        continue;
                    }
                    // On the optimized path only near-origin hits need a
                    // material lookup to distinguish a transparent
                    // crossing from opaque self-shadowing.
                    let may_pass = FAST || pass(idx, None).unwrap_or(1.) > 0.;
                    // Allow coplanar transparent surfaces (e.g. glass resting directly on a plinth)
                    // to attenuate shadow rays at t ~= 0, while rejecting opaque self-hits.
                    let tmin = if may_pass { -1e-6 } else { 1e-5 };
                    #[cfg(feature = "bench-traversal")]
                    walk.test(false);
                    if let Some((t, u, v)) = Self::tri(&self.tv[idx as usize], o, d, tmin, t_max) {
                        #[cfg(feature = "bench-traversal")]
                        walk.hit();

                        if FAST && t < 1e-5 && pass(idx, None).unwrap_or(1.) <= 0. {
                            continue;
                        }
                        let Some(p) = pass(idx, Some([u, v])) else { continue };
                        if p <= 0.0 {
                            return 0.0;
                        }
                        trans *= p;
                        crossings += 1;
                        if crossings > max_crossings || trans < 1e-4 {
                            return 0.0;
                        }
                    }
                }
            }
            if lanes != 0 {
                // visit the first child, then the others in LIFO order
                cur = n.child[lanes.trailing_zeros() as usize];
                lanes &= lanes - 1;
                while lanes != 0 {
                    let i = lanes.trailing_zeros() as usize;
                    lanes &= lanes - 1;
                    stack[sp] = MaybeUninit::new(n.child[i]);
                    sp += 1;
                }
                continue;
            }
            if sp == 0 {
                return trans;
            }
            sp -= 1;
            // SAFETY: entries below `sp` were written before being counted.
            cur = unsafe { stack[sp].assume_init() };
        }
    }
}

#[allow(dead_code)]
fn _assert_same_order(_: &[PackedTri]) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::{intersect_aabb_dist, intersect_tri};

    #[test]
    fn tagged_lanes_preserve_coplanar_hit_and_shadow_order() {
        // Construct every combination of empty, missed, leaf and interior
        // slots. Force all distances equal: changing the tie break changes
        // which material is visible, even when a depth test still passes.
        use crate::bvh::{ray_inverse, BvhNode};
        use std::cell::RefCell;

        let o = [0.25, 0.25, 1.];
        let d = [-0., 0., -1.];
        let inv = ray_inverse(d);
        let hit = BvhNode {
            aabb_min: [0.; 3],
            aabb_max: [1., 1., 0.],
            left_or_first: 0,
            tri_count: 1,
        };
        let miss = BvhNode {
            aabb_min: [2.; 3],
            aabb_max: [3.; 3],
            ..hit
        };
        let tri = TriV {
            v0: [0.; 3],
            e1: [1., 0., 0.],
            e2: [0., 1., 0.],
        };
        for pattern in 0u32..256 {
            let mut nodes = vec![Node4::empty(); 5];
            let mut expected = 0;
            let mut leaves = Vec::new();
            let mut inner = Vec::new();
            for lane in 0..4 {
                let k = lane as u32;
                match (pattern >> (2 * k)) & 3 {
                    0 => continue,
                    1 => Bvh4::set_slot(&mut nodes[0], lane, &miss, k, 1),
                    2 => {
                        Bvh4::set_slot(&mut nodes[0], lane, &hit, k, 1);
                        expected |= 1 << k;
                        leaves.push(k);
                    }
                    _ => {
                        Bvh4::set_slot(&mut nodes[0], lane, &hit, k + 1, 0);
                        Bvh4::set_slot(&mut nodes[lane + 1], 0, &hit, k, 1);
                        expected |= 16 << k;
                        inner.push(k);
                    }
                }
            }
            let nearest = inner.last().or(leaves.last()).copied();
            // Shadow traversal visits the first interior and then pops
            // the remaining siblings in reverse order.
            if inner.len() > 1 {
                inner[1..].reverse();
            }
            leaves.extend(inner);
            let mut b = Bvh4 {
                nodes,
                tv: Arc::new(vec![tri; 4]),
                fast: true,
            };
            for fast in [true, false] {
                b.fast = fast;
                let mask = if fast {
                    Bvh4::slab::<true>(&b.nodes[0], o, inv, 1.).1
                } else {
                    Bvh4::test4(&b.nodes[0], o, inv, 1.).1
                };
                assert_eq!(mask, expected);
                assert_eq!(b.intersect(o, d, inv, 1., EMPTY).map(|h| h.3), nearest, "{pattern}");
                let observed = RefCell::new(Vec::new());
                b.transmittance(o, d, inv, 1., EMPTY, EMPTY, 8, |i, uv| {
                    if uv.is_some() {
                        observed.borrow_mut().push(i);
                    }
                    Some(0.75)
                });
                assert_eq!(&*observed.borrow(), &leaves, "{pattern}");
            }
        }
    }

    fn ref_closest(b: &Bvh, o: [f32; 3], d: [f32; 3], idir: [f32; 3], skip: u32) -> Option<(f32, f32, f32, u32)> {
        // brute force over all triangles with the binary-BVH triangle routine
        let _ = intersect_aabb_dist;
        let _ = idir;
        let mut best: Option<(f32, f32, f32, u32)> = None;
        let mut t_max = f32::INFINITY;
        for (i, t) in b.tris.iter().enumerate() {
            if i as u32 == skip {
                continue;
            }
            if let Some((tt, u, v)) = intersect_tri(t, o, d, 1e-7, t_max) {
                t_max = tt;
                best = Some((tt, u, v, i as u32));
            }
        }
        best
    }

    fn soup(n: usize, seed: u32) -> Vec<PackedTri> {
        let mut s = seed;
        let mut r = || {
            s = crate::sampler::hash_u32(s.wrapping_add(0x9e37_79b9));
            s as f32 / u32::MAX as f32
        };
        (0..n)
            .map(|_| {
                let c = [r() * 10.0 - 5.0, r() * 10.0 - 5.0, r() * 10.0 - 5.0];
                let e1 = [r() - 0.5, r() - 0.5, r() - 0.5];
                let e2 = [r() - 0.5, r() - 0.5, r() - 0.5];
                let nn = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                PackedTri {
                    v0: c,
                    e1,
                    e2,
                    n0: nn,
                    n1: nn,
                    n2: nn,
                    geo_n: nn,
                    uv0: [0.0; 2],
                    uv1: [0.0; 2],
                    uv2: [0.0; 2],
                    extra_uv: [[0.; 2]; 3],
                    mat_idx: 0,
                    obj_idx: 0,
                }
            })
            .collect()
    }

    #[test]
    fn matches_brute_force() {
        let b = Bvh::build(soup(3000, 7));
        let b4 = Bvh4::from_bvh(&b);
        let mut s = 99u32;
        let mut r = || {
            s = crate::sampler::hash_u32(s.wrapping_add(1));
            s as f32 / u32::MAX as f32
        };
        let mut hits = 0;
        for k in 0..4000 {
            let o = [r() * 14.0 - 7.0, r() * 14.0 - 7.0, r() * 14.0 - 7.0];
            let mut d = [r() - 0.5, r() - 0.5, r() - 0.5];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            d = [d[0] / l, d[1] / l, d[2] / l];
            let f = |x: f32| if x.abs() > 1e-12 { 1.0 / x } else { 1e12f32.copysign(x) };
            let idir = [f(d[0]), f(d[1]), f(d[2])];
            let skip = if k % 3 == 0 { (k as u32 * 7) % 3000 } else { u32::MAX };
            let a = b4.intersect(o, d, idir, f32::INFINITY, skip);
            let e = ref_closest(&b, o, d, idir, skip);
            match (a, e) {
                (Some(a), Some(e)) => {
                    hits += 1;
                    assert_eq!(a.3, e.3);
                    assert_eq!(a.0.to_bits(), e.0.to_bits());
                }
                (None, None) => {}
                _ => panic!("mismatch at ray {k}: {a:?} vs {e:?}"),
            }
            // transmittance with everything opaque == visibility of the closest hit
            let vis = b4.transmittance(o, d, idir, f32::INFINITY, skip, u32::MAX, 8, |_, _| Some(0.0));
            assert_eq!(vis == 0.0, e.is_some());
            // all half-transparent: 0.5^crossings
            let tr = b4.transmittance(o, d, idir, f32::INFINITY, skip, u32::MAX, 64, |_, _| Some(0.5));
            let cnt = b
                .tris
                .iter()
                .enumerate()
                .filter(|(i, t)| *i as u32 != skip && intersect_tri(t, o, d, 1e-7, f32::INFINITY).is_some())
                .count();
            let want = if cnt == 0 {
                1.0
            } else if 0.5f32.powi(cnt as i32) < 1e-4 {
                0.0
            } else {
                0.5f32.powi(cnt as i32)
            };
            assert!((tr - want).abs() < 1e-6, "{tr} vs {want} ({cnt})");
        }
        assert!(hits > 500, "too few hits {hits}");
    }

    #[test]
    fn core_parallel_partition_and_visibility() {
        // The oracle is a full scan, independent of both BVH traversals.
        for (count, seed) in [(0, 3), (1, 7), (121, 17), (16_384, 31)] {
            let mut src = soup(count, seed);
            for (i, t) in src.iter_mut().enumerate() {
                t.obj_idx = i as u32;
            }
            let tree = Bvh::build_core(src);
            let mut ids = tree.tris.iter().map(|t| t.obj_idx).collect::<Vec<_>>();
            ids.sort_unstable();
            assert!(ids.into_iter().eq(0..count as u32));
            fn walk(b: &Bvh, i: usize, first: usize, depth: usize) -> usize {
                assert!(depth < 64);
                let n = &b.nodes[i];
                if n.tri_count > 0 {
                    assert_eq!(first, n.left_or_first as usize);
                    let end = first + n.tri_count as usize;
                    for t in &b.tris[first..end] {
                        let (lo, hi) = t.aabb();
                        for a in 0..3 {
                            assert!(lo[a] >= n.aabb_min[a] && hi[a] <= n.aabb_max[a]);
                        }
                    }
                    return end;
                }
                let l = n.left_or_first as usize;
                assert!(l > i);
                for child in &b.nodes[l..=l + 1] {
                    for a in 0..3 {
                        assert!(child.aabb_min[a] >= n.aabb_min[a] && child.aabb_max[a] <= n.aabb_max[a]);
                    }
                }
                let mid = walk(b, l, first, depth + 1);
                walk(b, l + 1, mid, depth + 1)
            }
            if count > 0 {
                assert_eq!(walk(&tree, 0, 0, 0), count);
            }
            let wide = Bvh4::from_bvh(&tree);
            for k in 0..512 {
                let [x, y, z, r] = crate::sampler::Sampler::new(k, 9, seed, k).next4();
                let o = [x * 12. - 6., y * 12. - 6., 6.];
                let d = if k % 2 == 0 {
                    [0., -0., -1.]
                } else {
                    [z - 0.5, r - 0.5, -1.]
                };
                let inv = crate::bvh::ray_inverse(d);
                let limit = 1. + 11. * r;
                let expected = tree
                    .tris
                    .iter()
                    .filter_map(|t| intersect_tri(t, o, d, 1e-5, limit))
                    .map(|p| p.0)
                    .min_by(f32::total_cmp);
                assert_eq!(tree.intersect(o, d, 1e-5, limit).map(|p| p.t), expected);
                assert_eq!(tree.occluded(o, d, 1e-5, limit), expected.is_some());
                assert_eq!(wide.intersect(o, d, inv, limit, u32::MAX).map(|p| p.0), expected);
                let shadow = wide.transmittance(o, d, inv, limit, u32::MAX, u32::MAX, 8, |_, _| Some(0.));
                assert_eq!(shadow == 0., expected.is_some());
            }
        }
    }

    #[test]
    fn accelerated_and_portable_traversal_agree_on_textured_visibility() {
        let b = Bvh::build(soup(4096, 203));
        let wide = Bvh4::from_bvh(&b);
        let mut hits = 0;
        let mut attenuated = 0;
        for k in 0..8192u32 {
            let [x, y, z, r] = crate::sampler::Sampler::new(k, 7, 2026, k).next4();
            let o = [x * 10. - 5., y * 10. - 5., 6.];
            let d = if k % 2 == 0 {
                [0., -0., -1.]
            } else {
                [z - 0.5, r - 0.5, -1.]
            };
            let inv = crate::bvh::ray_inverse(d);
            let limit = 1. + 11. * r;
            let skip = (k * 13) % 4096;
            let near = wide.intersect_impl::<false>(o, d, inv, limit, skip);
            hits += usize::from(near.is_some());
            assert_eq!(near, wide.intersect_impl::<true>(o, d, inv, limit, skip));
            let skip2 = near.map_or(u32::MAX, |p| p.3);
            let pass = |i: u32, uv: Option<[f32; 2]>| {
                if i % 11 == 0 {
                    None
                } else if i % 5 == 0 {
                    Some(0.)
                } else {
                    Some(uv.map_or(1., |[u, v]| 0.15 + 0.7 * (u + v)))
                }
            };
            let a = wide.transmittance_impl::<false>(o, d, inv, limit, skip, skip2, k % 9, pass);
            let b = wide.transmittance_impl::<true>(o, d, inv, limit, skip, skip2, k % 9, pass);
            assert_eq!(a.to_bits(), b.to_bits());
            attenuated += usize::from(a > 0. && a < 1.);
        }
        assert!(hits > 100 && attenuated > 10, "hits={hits} attenuated={attenuated}");
    }

    #[test]
    fn core_origin_contacts_preserve_alpha_and_skip() {
        let mut t = soup(1, 19)[0];
        t.v0 = [0., 0., 0.];
        t.e1 = [1., 0., 0.];
        t.e2 = [0., 1., 0.];
        let mut wide = Bvh4::from_bvh(&Bvh::build_core(vec![t]));
        let d = [0., -0., -1.];
        for fast in [false, true] {
            wide.fast = fast;
            for height in [0., 1e-6, 0.999e-5, 1e-5, 1.] {
                for (coarse, sampled) in [(0., 0.), (1., 0.), (1., 0.375), (1., 1.)] {
                    let run = |skip, skip2, limit| {
                        wide.transmittance(
                            [0.25, 0.25, height],
                            d,
                            crate::bvh::ray_inverse(d),
                            2.,
                            skip,
                            skip2,
                            limit,
                            |_, uv| {
                                if let Some(coords) = uv {
                                    assert_eq!(coords, [0.25, 0.25]);
                                    Some(sampled)
                                } else {
                                    Some(coarse)
                                }
                            },
                        )
                    };
                    let ignored = height < 1e-5 && coarse == 0.;
                    assert_eq!(run(u32::MAX, u32::MAX, 4), if ignored { 1. } else { sampled });
                    assert_eq!(run(u32::MAX, u32::MAX, 0), if ignored { 1. } else { 0. });
                    assert_eq!(run(0, u32::MAX, 4), 1.);
                    assert_eq!(run(u32::MAX, 0, 4), 1.);
                }
            }
        }
    }

    #[test]
    fn skewed_centroids_keep_a_bounded_stack() {
        // Each 16x jump separates the last point into its own bin.
        let tris: Vec<_> = (-119..122)
            .step_by(4)
            .map(|e| PackedTri {
                v0: [2f32.powi(e), 0., 0.],
                e1: [0., 1., 0.],
                e2: [0., 0., 1.],
                ..Default::default()
            })
            .collect();
        let count = tris.len();
        let tree = Bvh::build(tris);
        fn depth(tree: &Bvh, i: usize) -> usize {
            let n = tree.nodes[i];
            if n.tri_count > 0 {
                return 0;
            }
            let left = n.left_or_first as usize;
            1 + depth(tree, left).max(depth(tree, left + 1))
        }
        assert!(depth(&tree, 0) <= 32 + count.ilog2() as usize);
        assert_eq!(tree.tris.len(), count);
    }

    #[test]
    fn parallel_rays_on_unpadded_faces_keep_both_signed_zeros() {
        let mat = [neoblender_ir::Material::default()];
        for axis in 0..3 {
            let orient = |mut v: [f32; 3]| {
                v.rotate_right(axis);
                v
            };
            let tri = PackedTri {
                e1: orient([1., 0., 0.]),
                e2: orient([0., 1., 0.]),
                ..Default::default()
            };
            // Build an exact box even under NB_RENDER_CORE=1. The reference
            // triangle test includes points on the edges and vertices.
            let (lo, hi) = tri.aabb();
            let tree = Bvh {
                nodes: vec![crate::bvh::BvhNode {
                    aabb_min: lo,
                    aabb_max: hi,
                    left_or_first: 0,
                    tri_count: 1,
                }],
                tris: vec![tri],
            };
            let wide = Bvh4::from_bvh(&tree);
            for [x, y] in [[0., 0.], [0.5, 0.], [0., 1.], [1., 0.], [-0.125, 0.], [1.125, 0.]] {
                let o = orient([x, y, 1.]);
                for sx in [-0., 0.] {
                    for sy in [-0., 0.] {
                        let d = orient([sx, sy, -1.]);
                        let inv = crate::bvh::ray_inverse(d);
                        for end in [0.5, 1., f32::INFINITY] {
                            let hit = intersect_tri(&tri, o, d, 1e-7, end);
                            let expected = hit.map(|(t, u, v)| (t, u, v, 0));
                            let blocked = hit.is_some();
                            assert_eq!(
                                tree.intersect(o, d, 1e-7, end).map(|h| (h.t, h.u, h.v, h.tri_idx)),
                                expected
                            );
                            assert_eq!(tree.occluded(o, d, 1e-7, end), blocked);
                            assert_eq!(
                                tree.transmittance(o, d, 1e-7, end, &mat),
                                if blocked { [0.; 3] } else { [1.; 3] }
                            );
                            assert_eq!(wide.intersect(o, d, inv, end, u32::MAX), expected);
                            assert_eq!(wide.intersect_impl::<false>(o, d, inv, end, u32::MAX), expected);
                            let shadow = wide.transmittance(o, d, inv, end, u32::MAX, u32::MAX, 8, |_, _| Some(0.5));
                            assert_eq!(shadow, if blocked { 0.5 } else { 1. });
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn shadow_material_is_queried_only_for_hits() {
        let t = PackedTri {
            e1: [1., 0., 0.],
            e2: [0., 1., 0.],
            ..Default::default()
        };
        let tree = Bvh4::from_bvh(&Bvh::build(vec![t]));
        let d = [0., 0., -1.];
        let inv = crate::bvh::ray_inverse(d);
        // Inside the leaf's bounding box, outside its triangle.
        assert_eq!(
            tree.transmittance(
                [0.75, 0.75, 1.],
                d,
                inv,
                2.,
                u32::MAX,
                u32::MAX,
                1,
                |_, _| unreachable!()
            ),
            1.
        );
        let pass = tree.transmittance([0.25, 0.25, 1.], d, inv, 2., u32::MAX, u32::MAX, 1, |_, uv| {
            assert_eq!(uv, Some([0.25, 0.25]));
            Some(0.25)
        });
        assert_eq!(pass, 0.25);
    }

    #[test]
    fn core_parallel_rays_on_slab_faces() {
        let mut t = soup(1, 4)[0];
        for scale in [0.001, 1., 1000.] {
            t.v0 = [0., 0., 0.];
            t.e1 = [scale, 0., 0.];
            t.e2 = [0., scale, 0.];
            let b = Bvh::build_core(vec![t; 4097]); // coincident centroids
            let wide = Bvh4::from_bvh(&b);
            for x in [0., scale] {
                for zero in [0f32, -0.] {
                    let d = [zero, 0., -1.];
                    let o = [x, 0., scale];
                    let inv = crate::bvh::ray_inverse(d);
                    // At this range even the previous padded 1e12 slab runs out.
                    let distant = [0., 0., 10_000_000.];
                    assert!(b.occluded(distant, d, 1e-5, 2e7));
                    assert!(wide.intersect(distant, d, inv, 2e7, u32::MAX).is_some());
                    assert!(b.occluded(o, d, 1e-5, 2. * scale));
                    assert!(wide.intersect(o, d, inv, 2. * scale, u32::MAX).is_some());
                    assert_eq!(
                        wide.transmittance(o, d, inv, 2. * scale, u32::MAX, u32::MAX, 8, |_, _| Some(0.)),
                        0.
                    );
                    assert!(!b.occluded(o, d, 1e-5, 0.5 * scale));
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn core_neon_slabs_match_portable() {
        let tree = Bvh::build_core(soup(1024, 991));
        let wide = Bvh4::from_bvh(&tree);
        for (i, n) in wide.nodes.iter().enumerate() {
            for k in 0..128 {
                let [x, y, z, t] = crate::sampler::Sampler::new(82, i as u32, 21, k).next4();
                let o = [x * 11. - 5.5, y * 11. - 5.5, 5.75];
                let d = if k % 2 == 0 {
                    [0., -0., -1.]
                } else {
                    [x - 0.5, y - 0.5, -z]
                };
                let inv = crate::bvh::ray_inverse(d);
                let (got, mask) = Bvh4::neon_slab(n, o, inv, t * 25.);
                let (want, reference) = Bvh4::test4(n, o, inv, t * 25.);
                assert_eq!(mask, reference);
                for lane in 0..4 {
                    if n.child[lane] != EMPTY {
                        assert_eq!(got[lane], want[lane]);
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    #[ignore = "timed locally under the shared render lock"]
    fn core_simd_paired() {
        for count in [4096usize, 65536] {
            let tree = Bvh::build_core(soup(count, 422));
            let mut wide = Bvh4::from_bvh(&tree);
            for coherent in [true, false] {
                let rays: Vec<_> = (0..32768)
                    .map(|k| {
                        let [x, y, z, w] = crate::sampler::Sampler::new(52, 7, 91, k).next4();
                        let o = [x * 10. - 5., y * 10. - 5., 6.];
                        let d = if coherent {
                            [0., 0., -1.]
                        } else {
                            [z - 0.5, w - 0.5, -1.]
                        };
                        (o, d, crate::bvh::ray_inverse(d))
                    })
                    .collect();
                let mut expected = None;
                for step in 0..6 {
                    for fast in [step % 2 == 0, step % 2 != 0] {
                        wide.fast = fast;
                        let start = std::time::Instant::now();
                        let nearest: Vec<_> = rays
                            .iter()
                            .map(|&(o, d, inv)| wide.intersect(o, d, inv, 15., u32::MAX))
                            .collect();
                        let near = start.elapsed().as_secs_f64() * 1e3;
                        let start = std::time::Instant::now();
                        let shadows: Vec<_> = rays
                            .iter()
                            .map(|&(o, d, inv)| {
                                wide.transmittance(o, d, inv, 15., u32::MAX, u32::MAX, 8, |_, _| Some(0.))
                            })
                            .collect();
                        let shadow = start.elapsed().as_secs_f64() * 1e3;
                        let result = (nearest, shadows);
                        assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
                        if step > 0 {
                            println!(
                                "SIMD {}",
                                serde_json::json!({"n":count,"rays":rays.len(),"coherent":coherent,"neon":fast,"step":step,"near_ms":near,"shadow_ms":shadow})
                            );
                        }
                    }
                }
            }
        }
    }
}
