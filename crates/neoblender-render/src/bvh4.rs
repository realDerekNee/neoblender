//! 4-wide BVH for the path tracer, collapsed from the binary SAH [`Bvh`].
//!
//! Each node stores its four child boxes as SoA lanes so one slab test covers all four (LLVM lowers the
//! 4-lane loops to NEON / SSE). Triangle hit tests read a compact 36-byte vertex/edge array instead of the
//! ~116-byte shading record; triangle indices stay identical to `Bvh::tris`, so hits index the same data.
//! Hit results are bit-identical to the binary traversal: same box and triangle arithmetic, and the
//! closest hit does not depend on traversal order.

use crate::bvh::{Bvh, PackedTri};
use std::mem::MaybeUninit;

const EMPTY: u32 = u32::MAX;
// At most three pending siblings per level. Core builds cap binary depth at 60.
const STACK: usize = 192;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Node4 {
    bmin: [[f32; 4]; 3],
    bmax: [[f32; 4]; 3],
    /// Inner child: node index (count == 0). Leaf: first triangle (count > 0). Empty slot: `EMPTY`.
    child: [u32; 4],
    count: [u32; 4],
}

impl Node4 {
    const fn empty() -> Self {
        Self {
            bmin: [[f32::INFINITY; 4]; 3],
            bmax: [[f32::NEG_INFINITY; 4]; 3],
            child: [EMPTY; 4],
            count: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TriV {
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
}

pub(crate) struct Bvh4 {
    nodes: Vec<Node4>,
    tv: Vec<TriV>,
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
    pub(crate) fn from_bvh(b: &Bvh) -> Self {
        let tv = b
            .tris
            .iter()
            .map(|t| TriV {
                v0: t.v0,
                e1: t.e1,
                e2: t.e2,
            })
            .collect();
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
        Self { nodes, tv }
    }

    fn set_slot(n: &mut Node4, slot: usize, bn: &crate::bvh::BvhNode, child: u32, count: u32) {
        for a in 0..3 {
            n.bmin[a][slot] = bn.aabb_min[a];
            n.bmax[a][slot] = bn.aabb_max[a];
        }
        n.child[slot] = child;
        n.count[slot] = count;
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

    /// Slab test of the four child boxes: entry distances and a hit mask.
    #[inline(always)]
    fn test4(n: &Node4, o: [f32; 3], idir: [f32; 3], t_max: f32) -> ([f32; 4], u32) {
        let mut t0 = [0.0f32; 4];
        let mut t1 = [t_max; 4];
        for a in 0..3 {
            for i in 0..4 {
                let ta = (n.bmin[a][i] - o[a]) * idir[a];
                let tb = (n.bmax[a][i] - o[a]) * idir[a];
                t0[i] = t0[i].max(ta.min(tb));
                t1[i] = t1[i].min(ta.max(tb));
            }
        }
        let mut mask = 0u32;
        for i in 0..4 {
            // empty slots hold inverted infinite boxes, which slab-test as hits: mask them out
            mask |= ((t1[i] >= t0[i]) as u32 & (n.child[i] != EMPTY) as u32) << i;
        }
        (t0, mask)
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
        mut t_max: f32,
        skip: u32,
    ) -> Option<(f32, f32, f32, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut stack: [MaybeUninit<(u32, f32)>; STACK] = [MaybeUninit::uninit(); STACK];
        let mut sp = 0usize;
        let mut cur = 0u32;
        let mut best: Option<(f32, f32, f32, u32)> = None;
        loop {
            let n = &self.nodes[cur as usize];
            let (tn, mut mask) = Self::test4(n, o, idir, t_max);
            // leaves first (they shrink t_max), inner children collected for ordered descent
            let mut inner: [(u32, f32); 4] = [(0, 0.0); 4];
            let mut ni = 0usize;
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = n.count[i];
                if c > 0 {
                    let first = n.child[i];
                    for idx in first..first + c {
                        if idx == skip {
                            continue;
                        }
                        if let Some((t, u, v)) = Self::tri(&self.tv[idx as usize], o, d, 1e-7, t_max) {
                            t_max = t;
                            best = Some((t, u, v, idx));
                        }
                    }
                } else {
                    inner[ni] = (n.child[i], tn[i]);
                    ni += 1;
                }
            }
            // descend into the nearest inner child, push the rest far-to-near
            if ni > 0 {
                let s = &mut inner[..ni];
                // tiny insertion sort, ascending distance
                for a in 1..ni {
                    let mut j = a;
                    while j > 0 && s[j - 1].1 > s[j].1 {
                        s.swap(j - 1, j);
                        j -= 1;
                    }
                }
                for k in (1..ni).rev() {
                    if s[k].1 <= t_max && sp < STACK {
                        stack[sp] = MaybeUninit::new(s[k]);
                        sp += 1;
                    }
                }
                if s[0].1 <= t_max {
                    cur = s[0].0;
                    continue;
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
            }
        }
    }

    /// Shadow-ray transmittance: product of `pass(tri)` over every triangle crossed before `t_max`
    /// (0 as soon as an opaque one is hit), skipping `skip`/`skip2`.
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
        pass: impl Fn(u32, Option<[f32; 2]>) -> f32,
    ) -> f32 {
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
            let (_, mut mask) = Self::test4(n, o, idir, t_max);
            let mut next = EMPTY;
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = n.count[i];
                if c > 0 {
                    let first = n.child[i];
                    for idx in first..first + c {
                        if idx == skip || idx == skip2 {
                            continue;
                        }
                        let p = pass(idx, None);
                        // Allow coplanar transparent surfaces (e.g. glass resting directly on a plinth)
                        // to attenuate shadow rays at t ~= 0, while rejecting opaque self-hits.
                        let tmin = if p > 0.0 { -1e-6 } else { 1e-5 };
                        if let Some((_, u, v)) = Self::tri(&self.tv[idx as usize], o, d, tmin, t_max) {
                            let p = pass(idx, Some([u, v]));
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
                } else if next == EMPTY {
                    next = n.child[i];
                } else if sp < STACK {
                    stack[sp] = MaybeUninit::new(n.child[i]);
                    sp += 1;
                }
            }
            if next != EMPTY {
                cur = next;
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
            let vis = b4.transmittance(o, d, idir, f32::INFINITY, skip, u32::MAX, 8, |_, _| 0.0);
            assert_eq!(vis == 0.0, e.is_some());
            // all half-transparent: 0.5^crossings
            let tr = b4.transmittance(o, d, idir, f32::INFINITY, skip, u32::MAX, 64, |_, _| 0.5);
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
                let shadow = wide.transmittance(o, d, inv, limit, u32::MAX, u32::MAX, 8, |_, _| 0.);
                assert_eq!(shadow == 0., expected.is_some());
            }
        }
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
                        wide.transmittance(o, d, inv, 2. * scale, u32::MAX, u32::MAX, 8, |_, _| 0.),
                        0.
                    );
                    assert!(!b.occluded(o, d, 1e-5, 0.5 * scale));
                }
            }
        }
    }
}
