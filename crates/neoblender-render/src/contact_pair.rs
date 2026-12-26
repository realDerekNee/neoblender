//! Resolve opposing dielectric/opaque contacts in the positive-gap limit.
//! Broad-phase flags do not modify model geometry. Exact partners are
//! candidates; the actual hit position must lie in both triangles.
use crate::bvh::{Bvh, BvhNode, PackedTri};
use std::cmp::Ordering;

pub(crate) struct ContactPairs {
    /// 0: separated; 1: possible nearby interface; 2: coincident candidate.
    pub(crate) flags: Vec<f32>,
    pub(crate) partners: Vec<Vec<u32>>,
    /// Metal only. CPU and CUDA consume the near flag without a list of neighbors.
    pub(crate) near_partners: Vec<Vec<u32>>,
}

fn vertices(t: &PackedTri) -> [[f32; 3]; 3] {
    [
        t.v0,
        std::array::from_fn(|k| t.v0[k] + t.e1[k]),
        std::array::from_fn(|k| t.v0[k] + t.e2[k]),
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

fn separated(v: &[[f32; 3]; 3], w: &[[f32; 3]; 3], n: [f32; 3], margin: f32) -> bool {
    let norm = dot(n, n).sqrt();
    if norm <= 1e-10 {
        return false;
    }
    let limits = |a: &[[f32; 3]; 3]| {
        let q = a.map(|p| dot(std::array::from_fn(|k| p[k] - v[0][k]), n));
        (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]))
    };
    let (al, ah) = limits(v);
    let (bl, bh) = limits(w);
    al - bh > margin * norm || bl - ah > margin * norm
}

impl ContactPairs {
    pub(crate) fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            + self.flags.capacity() * size_of::<f32>()
            + (self.partners.capacity() + self.near_partners.capacity()) * size_of::<Vec<u32>>()
            + self
                .partners
                .iter()
                .chain(&self.near_partners)
                .map(|p| p.capacity() * size_of::<u32>())
                .sum::<usize>()
    }

    /// No contacts: every triangle separated (flag 0), no partners.
    pub(crate) fn none(tris: usize) -> Self {
        Self {
            flags: vec![0.0; tris],
            partners: Vec::new(),
            near_partners: Vec::new(),
        }
    }
}

pub(crate) fn build(tris: &[PackedTri], transmissive: impl Fn(u32) -> bool) -> ContactPairs {
    build_impl::<false>(tris, transmissive, false, SWEEP_BLOCK)
}

/// Sweep block: the sorted order is cut into blocks of this many triangles, each with its largest max-x.
const SWEEP_BLOCK: usize = 64;

/// Metal preserves its ordinary glass source-exclusion policy in scenes
/// with no exact contacts. Don't run the expensive near-interface SAT just
/// to overwrite its flags in those scenes (notably moving glass).
#[cfg(target_os = "macos")]
pub(crate) fn build_metal(tris: &[PackedTri], transmissive: impl Fn(u32) -> bool) -> ContactPairs {
    build_impl::<true>(tris, transmissive, true, SWEEP_BLOCK)
}

/// Prove that Metal's no-contact policy applies without sorting every opaque
/// triangle. Bound both memory and narrow-phase work; ambiguous or dense
/// scenes fall back to the full sweep, including all partner metadata.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn isolated_dielectrics(tris: &[PackedTri], transmissive: impl Fn(u32) -> bool) -> bool {
    // Contiguous patches keep the common lathe/UV-sphere case cheap.
    // Spatial coherence is optional: an incoherent block can only admit
    // more candidates. The work cap falls back to the exact sweep.
    const PATCH: usize = 16;
    const MAX_OBJECTS: usize = 32;
    struct Patch {
        min: [f32; 3],
        max: [f32; 3],
    }
    struct Cluster {
        object: u32,
        min: [f32; 3],
        max: [f32; 3],
        faces: Vec<usize>,
        patches: Vec<Patch>,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    let mut scale = 1.0_f32;
    for (i, t) in tris.iter().enumerate() {
        let (a, b) = t.aabb();
        for k in 0..3 {
            scale = scale.max(a[k].abs()).max(b[k].abs());
        }
        if !transmissive(t.mat_idx) {
            continue;
        }
        let c = match clusters.iter().position(|c| c.object == t.obj_idx) {
            Some(index) => &mut clusters[index],
            None if clusters.len() == MAX_OBJECTS => return false,
            None => {
                clusters.push(Cluster {
                    object: t.obj_idx,
                    min: a,
                    max: b,
                    faces: Vec::new(),
                    patches: Vec::new(),
                });
                clusters.last_mut().unwrap()
            }
        };
        if c.faces.len() % PATCH == 0 {
            c.patches.push(Patch { min: a, max: b });
        }
        let patch = c.patches.last_mut().unwrap();
        c.faces.push(i);
        for k in 0..3 {
            patch.min[k] = patch.min[k].min(a[k]);
            patch.max[k] = patch.max[k].max(b[k]);
            c.min[k] = c.min[k].min(a[k]);
            c.max[k] = c.max[k].max(b[k]);
        }
    }
    if !scale.is_finite() {
        return false;
    }
    if clusters.is_empty() {
        return true;
    }
    // Same expansion as build_impl. Reject only on a separating axis or
    // a necessary condition of its exact-contact test, never on proximity.
    let margin = contact_margin(scale);
    // Bound the cheap patch and normal tests separately from the more
    // expensive face bounds and coplanarity tests. A curved shell can
    // reject nearly all candidates on the normal test alone.
    let mut broad_budget = 12_000_000usize;
    let mut budget = 2_000_000usize;
    for u in tris {
        if transmissive(u.mat_idx) {
            continue;
        }
        let (a, b) = u.aabb();
        let disjoint = |lo: [f32; 3], hi: [f32; 3]| (0..3).any(|k| b[k] < lo[k] - margin || a[k] > hi[k] + margin);
        for c in &clusters {
            if c.object == u.obj_idx || disjoint(c.min, c.max) {
                continue;
            }
            let Some(left) = broad_budget.checked_sub(c.patches.len()) else {
                return false;
            };
            broad_budget = left;
            for (patch, faces) in c.patches.iter().zip(c.faces.chunks(PATCH)) {
                if disjoint(patch.min, patch.max) {
                    continue;
                }
                let Some(left) = broad_budget.checked_sub(faces.len()) else {
                    return false;
                };
                broad_budget = left;
                for &i in faces {
                    let t = &tris[i];
                    if dot(t.geo_n, u.geo_n) >= -0.9999 {
                        continue;
                    }
                    let Some(left) = budget.checked_sub(1) else {
                        return false;
                    };
                    budget = left;
                    let (lo, hi) = t.aabb();
                    if !disjoint(lo, hi) && coplanar(t, u, (lo, hi), (a, b)) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Shared by the small moving-object check and the global sweep. A single
/// coincident vertex does not imply two triangles share a plane.
fn coplanar(t: &PackedTri, u: &PackedTri, (lo, hi): ([f32; 3], [f32; 3]), (a, b): ([f32; 3], [f32; 3])) -> bool {
    let scale = lo
        .iter()
        .chain(hi.iter())
        .chain(a.iter())
        .chain(b.iter())
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);
    let eps = 4. * f32::EPSILON * scale;
    dot(std::array::from_fn(|k| t.v0[k] - u.v0[k]), t.geo_n).abs() <= eps
        && vertices(u)
            .iter()
            .all(|p| dot(std::array::from_fn(|k| p[k] - t.v0[k]), t.geo_n).abs() <= eps)
        && vertices(t)
            .iter()
            .all(|p| dot(std::array::from_fn(|k| p[k] - u.v0[k]), u.geo_n).abs() <= eps)
}

fn contact_margin(scale: f32) -> f32 {
    scale * (512. * f32::EPSILON) + 1. / 65536.
}

// Large interiors contain many almost parallel surfaces. A one-axis sweep
// visits most of a wall for each glass triangle. Prune in all three axes,
// then restore the sweep's exact order, including ties in the original sort.
type Bounds = ([f32; 3], [f32; 3]);
struct ContactIndex {
    nodes: Vec<(Bounds, usize, usize, usize)>,
    faces: Vec<usize>,
    ranks: Vec<u32>,
}

impl ContactIndex {
    fn new(bounds: &[Bounds], order: &[usize]) -> Self {
        use rayon::prelude::*;
        // Mesh export already groups spatially related faces. Partition
        // contiguous pages in parallel instead of repeatedly chasing random
        // references across the entire scene. Each root's skip points to the
        // next page, so queries are exhaustive even for interleaved objects.
        const PAGE: usize = 32768;
        let trees: Vec<Self> = bounds
            .par_chunks(PAGE)
            .map(|chunk| {
                let mut page = Self {
                    nodes: Vec::new(),
                    faces: (0..chunk.len()).collect(),
                    ranks: Vec::new(),
                };
                page.partition(chunk, 0, chunk.len());
                page
            })
            .collect();
        let mut index = Self {
            nodes: Vec::with_capacity(trees.iter().map(|t| t.nodes.len()).sum()),
            faces: Vec::with_capacity(order.len()),
            ranks: vec![0; order.len()],
        };
        for tree in trees {
            let off = index.faces.len();
            let root = index.nodes.len();
            index.faces.extend(tree.faces.into_iter().map(|f| f + off));
            index.nodes.extend(
                tree.nodes
                    .into_iter()
                    .map(|(b, l, r, skip)| (b, off + l, off + r, if skip == 0 { 0 } else { root + skip })),
            );
        }
        for (r, &i) in order.iter().enumerate() {
            index.ranks[i] = r as u32;
        }
        index
    }

    fn partition(&mut self, bounds: &[Bounds], start: usize, end: usize) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &i in &self.faces[start..end] {
            for k in 0..3 {
                lo[k] = lo[k].min(bounds[i].0[k]);
                hi[k] = hi[k].max(bounds[i].1[k]);
            }
        }
        let root = self.nodes.len();
        self.nodes.push(((lo, hi), start, end, 0));
        if end - start > 16 {
            let axis = (0..3)
                .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
                .unwrap();
            let mid = (end + start) / 2;
            let key = |i: usize| bounds[i].0[axis] + bounds[i].1[axis];
            self.faces[start..end].select_nth_unstable_by(mid - start, |&a, &b| key(a).total_cmp(&key(b)));
            self.partition(bounds, start, mid);
            self.partition(bounds, mid, end);
            // Stackless pre-order traversal: on miss skip the entire subtree.
            self.nodes[root].3 = self.nodes.len();
        }
    }

    fn candidates(&self, bounds: &[Bounds], query: Bounds, margin: f32, hits: &mut Vec<usize>) {
        hits.clear();
        let overlaps = |(a, b): Bounds| (0..3).all(|k| b[k] >= query.0[k] - margin && a[k] <= query.1[k] + margin);
        let mut i = 0;
        while i < self.nodes.len() {
            let (b, start, end, skip) = self.nodes[i];
            i += 1;
            if skip != 0 {
                if !overlaps(b) {
                    i = skip;
                }
            } else if overlaps(b) {
                hits.extend(self.faces[start..end].iter().copied().filter(|&j| overlaps(bounds[j])));
            }
        }
    }

    fn query(&self, bounds: &[Bounds], query: Bounds, margin: f32, hits: &mut Vec<usize>) {
        self.candidates(bounds, query, margin, hits);
        hits.sort_unstable_by_key(|&j| self.ranks[j]);
    }
}

#[cfg(any(test, target_os = "macos"))]
// A normal offset can jump through the bottom or side of a second
// solid when two objects cover the same patch, facing the same way.
// Reject shared edges and vertices (zero common area) on both sets of
// separating axes. Do not modify the opposing dielectric pair metadata.
pub(crate) fn mark_overlays(tris: &[PackedTri], flags: &mut [(f32, [f32; 3])], opaque: impl Fn(u32) -> bool) -> bool {
    let mut objects = tris.iter().filter(|t| opaque(t.mat_idx)).map(|t| t.obj_idx);
    let Some(first) = objects.next() else { return false };
    if objects.all(|id| id == first) {
        return false;
    }
    let bounds: Vec<_> = tris.iter().map(PackedTri::aabb).collect();
    let index = ContactIndex::new(&bounds, &(0..tris.len()).collect::<Vec<_>>());
    let mut hits = Vec::new();
    let mut any = false;
    for (i, t) in tris.iter().enumerate() {
        if flags[i].0 != 0. || !opaque(t.mat_idx) {
            continue;
        }
        let (lo, hi) = bounds[i];
        let scale = lo.into_iter().chain(hi).map(f32::abs).fold(0., f32::max);
        let eps = 4. * f32::EPSILON * scale;
        // Only test zero-distance contacts. Even a one-ULP gap
        // between disjoint bounds must survive the coplanarity tolerance.
        index.candidates(&bounds, bounds[i], 0., &mut hits);
        let v = vertices(t);
        // A single partner is sufficient. Ray traversal decides whether a
        // departure actually hits a second face, including on partial overlaps.
        if hits.iter().any(|&j| {
            let u = &tris[j];
            if t.obj_idx == u.obj_idx
                || flags[j].0 > 0.
                || !opaque(u.mat_idx)
                || dot(t.geo_n, u.geo_n) < 1. - 1e-5
                || !coplanar(t, u, bounds[i], bounds[j])
            {
                return false;
            }
            let w = vertices(u);
            [v, w].iter().all(|a| {
                (0..3).all(|k| {
                    let edge: [f32; 3] = std::array::from_fn(|d| a[(k + 1) % 3][d] - a[k][d]);
                    let axis = std::array::from_fn(|d| {
                        let b = (d + 1) % 3;
                        let c = (d + 2) % 3;
                        edge[b] * t.geo_n[c] - edge[c] * t.geo_n[b]
                    });
                    !separated(&v, &w, axis, -eps)
                })
            })
        }) {
            flags[i].0 = -1.;
            any = true;
        }
    }
    any
}

// Test the same near-interface geometry for both the ordered list and flag-only paths.
fn nearby(t: &PackedTri, u: &PackedTri, v: [[f32; 3]; 3], (lo, hi): Bounds, (a, b): Bounds, margin: f32) -> bool {
    let ndot = dot(t.geo_n, u.geo_n);
    let scale = lo
        .iter()
        .chain(hi.iter())
        .chain(a.iter())
        .chain(b.iter())
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);
    let w = vertices(u);
    // Connected same-mesh faces are the ordinary surface, not a
    // separate dielectric interface. Keep opposing double sheets.
    if t.obj_idx == u.obj_idx
        && ndot > -0.9999
        && w.iter().any(|p| {
            v.iter()
                .any(|q| (0..3).all(|k| (p[k] - q[k]).abs() <= 4. * f32::EPSILON * scale))
        })
    {
        return false;
    }
    if separated(&v, &w, t.geo_n, margin) || separated(&v, &w, u.geo_n, margin) {
        return false;
    }
    for x in [t.e1, t.e2, std::array::from_fn(|k| t.e2[k] - t.e1[k])] {
        for y in [u.e1, u.e2, std::array::from_fn(|k| u.e2[k] - u.e1[k])] {
            let n = [
                x[1] * y[2] - x[2] * y[1],
                x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - x[1] * y[0],
            ];
            if separated(&v, &w, n, margin) {
                return false;
            }
        }
    }
    true
}

/// CPU already has the final, reordered triangle BVH. Its leaf boxes are
/// conservative for contact culling (also with core traversal padding).
pub(crate) fn build_cpu(tree: &Bvh, transmissive: impl Fn(u32) -> bool) -> ContactPairs {
    if tree.nodes.is_empty() {
        return build(&tree.tris, transmissive);
    }
    discover::<false>(&tree.tris, transmissive, false, SWEEP_BLOCK, Some(&tree.nodes))
}

fn visit_leaves(
    nodes: &[BvhNode],
    (lo, hi): Bounds,
    margin: f32,
    stack: &mut Vec<usize>,
    mut visit: impl FnMut(usize),
) {
    let lo = lo.map(|v| v - margin);
    let hi = hi.map(|v| v + margin);
    stack.push(0);
    while let Some(i) = stack.pop() {
        let node = &nodes[i];
        if (0..3).any(|k| node.aabb_max[k] < lo[k] || node.aabb_min[k] > hi[k]) {
            continue;
        }
        let first = node.left_or_first as usize;
        if node.tri_count == 0 {
            stack.push(first + 1);
            stack.push(first);
        } else {
            for j in first..first + node.tri_count as usize {
                visit(j);
            }
        }
    }
}

fn sweep_order(bounds: &[Bounds]) -> Vec<usize> {
    // Sort by extent start. The interval query avoids work on triangles
    // to the right of the query, then tests the other two axes.
    let mut order: Vec<usize> = (0..bounds.len()).collect();
    if bounds.len() >= 65536 {
        // Preserve the exact comparator and tie order with a smaller working set.
        let starts: Vec<f32> = bounds.iter().map(|b| b.0[0]).collect();
        order.sort_unstable_by(|&a, &b| starts[a].total_cmp(&starts[b]));
    } else {
        order.sort_unstable_by(|&a, &b| bounds[a].0[0].total_cmp(&bounds[b].0[0]));
    }
    order
}

fn build_impl<const KEEP_NEAR: bool>(
    tris: &[PackedTri],
    transmissive: impl Fn(u32) -> bool,
    legacy_if_no_pair: bool,
    block: usize,
) -> ContactPairs {
    discover::<KEEP_NEAR>(tris, transmissive, legacy_if_no_pair, block, None)
}

fn discover<const KEEP_NEAR: bool>(
    tris: &[PackedTri],
    transmissive: impl Fn(u32) -> bool,
    legacy_if_no_pair: bool,
    block: usize,
    nodes: Option<&[BvhNode]>,
) -> ContactPairs {
    let mut ret = ContactPairs {
        flags: vec![0.; tris.len()],
        // Device packers zip one list per face. The CPU can skip the
        // entire array when there are no coincident interfaces.
        partners: if nodes.is_some() {
            Vec::new()
        } else {
            vec![Vec::new(); tris.len()]
        },
        near_partners: if KEEP_NEAR {
            vec![Vec::new(); tris.len()]
        } else {
            Vec::new()
        },
    };
    let glass: Vec<_> = tris.iter().map(|t| transmissive(t.mat_idx)).collect();
    if !glass.iter().any(|&x| x) {
        return ret;
    }
    let bounds: Vec<_> = tris.iter().map(|t| t.aabb()).collect();
    let nodes = nodes.filter(|_| bounds.iter().all(|(a, b)| a.iter().chain(b).all(|x| x.is_finite())));
    let order = if nodes.is_none() {
        sweep_order(&bounds)
    } else {
        Vec::new()
    };
    // The triangles of `order` whose extent can reach [lo_x, hi_x] on x, in `order` sequence. A block whose largest
    // max-x is left of lo_x holds only triangles the tests below reject, so it is skipped whole (the scan used to
    // visit every triangle left of the query: 40 ms for a 6k-triangle glass scene). NaN extents keep their block.
    let block_max: Vec<f32> = order
        .chunks(block)
        .map(|c| {
            c.iter().map(|&j| bounds[j].1[0]).fold(
                f32::NEG_INFINITY,
                |m, x| if x.is_nan() { f32::INFINITY } else { m.max(x) },
            )
        })
        .collect();
    let (order_ref, bounds_ref) = (&order, &bounds);
    let sweep = |lo_x: f32, hi_x: f32| {
        order_ref
            .chunks(block)
            .zip(&block_max)
            .filter(move |&(_, m)| m.partial_cmp(&lo_x) != Some(Ordering::Less))
            .flat_map(|(c, _)| c.iter().copied())
            .take_while(move |&j| bounds_ref[j].0[0].partial_cmp(&hi_x) != Some(Ordering::Greater))
    };
    let max_coord = bounds
        .iter()
        .flat_map(|(a, b)| a.iter().chain(b))
        .map(|x| x.abs())
        .fold(1.0f32, f32::max);
    // This bounds the existing robust *ray origin displacement*, not a
    // physical gap or an acceptance tolerance.
    let margin = contact_margin(max_coord);
    // CPU and CUDA also need near flags without exact partners. Metal
    // can skip near detection in that case and retains the larger crossover.
    let sources: Vec<usize> = glass.iter().enumerate().filter_map(|(i, &g)| g.then_some(i)).collect();
    // On smaller scenes a few isolated glass faces are cheaper to sweep
    // than to index every opaque triangle. Keep the old large-scene rule.
    let dense = !legacy_if_no_pair && sources.len() >= tris.len().div_ceil(8);
    let index = (nodes.is_none()
        && block == SWEEP_BLOCK
        && (tris.len() >= 65536 || dense)
        && sources.len() >= 512
        && bounds.iter().all(|(a, b)| a.iter().chain(b).all(|x| x.is_finite())))
    .then(|| ContactIndex::new(&bounds, &order));
    use rayon::prelude::*;
    // Candidates for each dielectric are independent. Restore source and
    // target order before appending reciprocal links to opaque faces.
    let parallel = index.is_some()
        || if legacy_if_no_pair {
            tris.len() >= 4096
        } else {
            tris.len() >= 1024 && sources.len() >= 256
        };
    let exact = |hits: &mut Vec<usize>, &i: &usize| {
        let t = &tris[i];
        let mut matches = Vec::new();
        let mut near = false;
        let (lo, hi) = bounds[i];
        let v = vertices(t);
        if let Some(index) = &index {
            // Only the surviving exact links need a defined traversal order.
            index.candidates(&bounds, (lo, hi), margin, hits);
        }
        let consider = |j: usize| {
            let (a, b) = bounds[j];
            if i == j || (0..3).any(|k| b[k] < lo[k] - margin || a[k] > hi[k] + margin) {
                return;
            }
            let u = &tris[j];
            if !(glass[j] || t.obj_idx == u.obj_idx || dot(t.geo_n, u.geo_n) >= -0.9999)
                && coplanar(t, u, (lo, hi), (a, b))
            {
                matches.push(j as u32);
            } else if !KEEP_NEAR && !near && matches.is_empty() {
                // CPU and CUDA need just the flag. Still collect *all* exact
                // partners, which take precedence over any near candidate.
                near = nearby(t, u, v, (lo, hi), (a, b), margin);
            }
        };
        if let Some(nodes) = nodes {
            visit_leaves(nodes, (lo, hi), margin, hits, consider);
        } else if let Some(index) = &index {
            hits.iter().copied().for_each(consider);
            matches.sort_unstable_by_key(|&j| index.ranks[j as usize]);
        } else {
            sweep(lo[0] - margin, hi[0] + margin).for_each(consider);
        }
        (matches, near)
    };
    let links: Vec<_> = if parallel {
        sources.par_iter().map_init(Vec::new, exact).collect()
    } else {
        let mut hits = Vec::new();
        sources.iter().map(|i| exact(&mut hits, i)).collect()
    };
    // A dielectric with multiple coincident faces must still choose them
    // in the sweep's tie order. Near-only scenes need no sort at all.
    let ranks = (nodes.is_some() && links.iter().any(|(list, _)| list.len() > 1)).then(|| {
        let mut ranks = vec![0u32; tris.len()];
        for (r, i) in sweep_order(&bounds).into_iter().enumerate() {
            ranks[i] = r as u32;
        }
        ranks
    });
    for (&i, (mut list, near)) in sources.iter().zip(links) {
        if list.is_empty() {
            if near {
                ret.flags[i] = 1.;
            }
            continue;
        }
        if ret.partners.is_empty() {
            ret.partners.resize_with(tris.len(), Vec::new);
        }
        if let Some(ranks) = ranks.as_ref() {
            list.sort_unstable_by_key(|&j| ranks[j as usize]);
        }
        ret.flags[i] = 2.;
        for &j in &list {
            ret.flags[j as usize] = 2.;
            ret.partners[j as usize].push(i as u32);
        }
        ret.partners[i] = list;
    }
    if !KEEP_NEAR {
        return ret;
    }
    if legacy_if_no_pair && !ret.flags.contains(&2.) {
        for (f, g) in ret.flags.iter_mut().zip(glass) {
            *f = if g { 1. } else { 0. };
        }
        return ret;
    }
    // Near contacts are directional. Write only to the source list,
    // avoiding shared mutation while preserving the sequential scan order.
    let near = |hits: &mut Vec<usize>, &i: &usize| {
        let mut adjacent = Vec::new();
        if ret.flags[i] != 0. {
            return adjacent;
        }
        let t = &tris[i];
        let (lo, hi) = bounds[i];
        let v = vertices(t);
        if let Some(index) = &index {
            index.query(&bounds, (lo, hi), margin, hits);
        }
        let scan = index.is_none().then(|| sweep(lo[0] - margin, hi[0] + margin));
        for j in hits.iter().copied().chain(scan.into_iter().flatten()) {
            let (a, b) = bounds[j];
            if i == j || (0..3).any(|k| b[k] < lo[k] - margin || a[k] > hi[k] + margin) {
                continue;
            }
            if nearby(t, &tris[j], v, (lo, hi), (a, b), margin) {
                adjacent.push(j as u32);
            }
        }
        adjacent
    };
    let neighbors: Vec<_> = if parallel {
        sources.par_iter().map_init(Vec::new, near).collect()
    } else {
        let mut hits = Vec::new();
        sources.iter().map(|i| near(&mut hits, i)).collect()
    };
    for (i, list) in sources.into_iter().zip(neighbors) {
        if !list.is_empty() {
            ret.flags[i] = 1.;
            ret.near_partners[i] = list;
        }
    }
    ret
}

/// Conservative union of partner projections in source barycentric space.
/// Two 12-bit endpoints per axis, stored as an exactly representable integer
/// in a float component. Fall back to the full source for a degenerate basis.
#[cfg(target_os = "macos")]
pub(crate) fn partner_bounds(tris: &[PackedTri], source: usize, partners: &[u32]) -> [f32; 3] {
    let t = &tris[source];
    let a = t.e1.map(f64::from);
    let b = t.e2.map(f64::from);
    let dot = |x: [f64; 3], y: [f64; 3]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let aa = dot(a, a);
    let ab = dot(a, b);
    let bb = dot(b, b);
    let det = aa * bb - ab * ab;
    let pack = |lo: f64, hi: f64| -> f32 {
        let l = ((lo - 0.0005).clamp(0., 1.) * 4095.).floor() as u32;
        let h = ((hi + 0.0005).clamp(0., 1.) * 4095.).ceil() as u32;
        ((h << 12) | l) as f32
    };
    if det <= aa * bb * 1e-5 || partners.is_empty() {
        return [pack(0., 1.), pack(0., 1.), 0.];
    }
    let (mut ul, mut uh, mut vl, mut vh) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &i in partners {
        for p in vertices(&tris[i as usize]) {
            let q = std::array::from_fn(|k| f64::from(p[k]) - f64::from(t.v0[k]));
            let aq = dot(a, q);
            let bq = dot(b, q);
            let u = (bb * aq - ab * bq) / det;
            let v = (aa * bq - ab * aq) / det;
            ul = ul.min(u);
            uh = uh.max(u);
            vl = vl.min(v);
            vh = vh.max(v);
        }
    }
    [pack(ul, uh), pack(vl, vh), 0.]
}

/// Point projection on the actual coincident partner. Use f64 to avoid a
/// traversal tie or f32 zero-distance intersection defining event order.
pub(crate) fn partner_at(
    tris: &[PackedTri],
    pairs: &ContactPairs,
    source: u32,
    p: [f32; 3],
) -> Option<(u32, f32, f32)> {
    for &idx in pairs.partners.get(source as usize)? {
        let t = &tris[idx as usize];
        let a = t.e1.map(f64::from);
        let b = t.e2.map(f64::from);
        let q = std::array::from_fn::<_, 3, _>(|k| f64::from(p[k]) - f64::from(t.v0[k]));
        let dot64 = |x: [f64; 3], y: [f64; 3]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let aa = dot64(a, a);
        let ab = dot64(a, b);
        let bb = dot64(b, b);
        let aq = dot64(a, q);
        let bq = dot64(b, q);
        let det = aa * bb - ab * ab;
        if det <= 1e-30 {
            continue;
        }
        let u = (bb * aq - ab * bq) / det;
        let v = (aa * bq - ab * aq) / det;
        if u >= -1e-7 && v >= -1e-7 && u + v <= 1. + 1e-7 {
            return Some((idx, u.max(0.) as f32, v.max(0.) as f32));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tri(z: f32, flipped: bool, material: u32, object: u32) -> PackedTri {
        let (e1, e2, normal) = if flipped {
            ([0., 1., 0.], [1., 0., 0.], [0., 0., -1.])
        } else {
            ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.])
        };
        PackedTri {
            v0: [0., 0., z],
            e1,
            e2,
            n0: normal,
            n1: normal,
            n2: normal,
            geo_n: normal,
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx: material,
            obj_idx: object,
        }
    }
    #[test]
    fn overlay_marks_each_partial_overlap_but_keeps_gaps_and_dielectrics() {
        let source = tri(0., false, 0, 1);
        let mut left = tri(0., false, 1, 2);
        left.v0 = [0.125, 0.125, 0.];
        left.e1 = [0.25, 0., 0.];
        left.e2 = [0., 0.25, 0.];
        let mut right = left;
        right.v0[0] = 0.5;
        let mut above = left;
        above.v0[2] = f32::EPSILON;
        let tris = [source, left, above, right, source];
        let mut flags = [(0., [0.; 3]); 5];
        flags[4].0 = 3.;
        flags[4].1 = [2., 3., 4.];
        let dielectric = flags[4];
        assert!(mark_overlays(&tris, &mut flags, |_| true));
        assert_eq!(flags.map(|v| v.0), [-1., -1., 0., -1., 3.]);
        assert_eq!(flags[4], dielectric);
    }

    #[test]
    fn overlays_require_shared_area_across_different_opaque_objects() {
        let a = tri(0., false, 0, 1);
        let b = tri(0., false, 1, 2);
        let mut side = b;
        side.v0 = [1., 1., 0.];
        side.e1 = [-1., 0., 0.];
        side.e2 = [0., -1., 0.];
        let zero = (0., [0.; 3]);
        for candidate in [a, side, tri(0., true, 1, 2), tri(1e-5, false, 1, 2)] {
            let mut flags = [zero; 2];
            assert!(!mark_overlays(&[a, candidate], &mut flags, |_| true));
            assert_eq!(flags, [zero; 2]);
        }
        let mut flags = [zero, (2., [1.; 3])];
        assert!(!mark_overlays(&[a, b], &mut flags, |_| true));
        assert_eq!(flags[1], (2., [1.; 3]));
        let mut inner = b;
        inner.v0 = [0.1, 0.2, 0.];
        inner.e1 = [0.25, 0., 0.];
        inner.e2 = [0., 0.25, 0.];
        let mut flags = [zero; 3];
        assert!(!mark_overlays(&[a, inner, side], &mut flags, |id| id == 0));
        assert!(mark_overlays(&[a, inner, side], &mut flags, |_| true));
        assert_eq!(flags.map(|v| v.0), [-1., -1., 0.]);
        assert!(!mark_overlays(&[], &mut [], |_| true));
    }

    #[test]
    fn isolated_glass_proof_never_skips_an_opposing_contact() {
        let glass = |m| m == 1;
        let mut scene = vec![tri(0.2, true, 1, 1), tri(0.2, false, 0, 1), tri(0.3, false, 0, 2)];
        assert!(isolated_dielectrics(&scene, glass));
        scene.push(tri(0.2, false, 0, 0));
        assert!(!isolated_dielectrics(&scene, glass));
        scene[3].e1[2] = 0.0005;
        scene[3].geo_n = [-0.0005, 0., 0.9999999];
        assert!(isolated_dielectrics(&scene, glass));
        assert!(!build_impl::<true>(&scene, glass, true, SWEEP_BLOCK).flags.contains(&2.));
        scene[3] = tri(0.2, false, 0, 0);
        scene[3].v0[2] += 1e-5;
        assert!(isolated_dielectrics(&scene, glass));
        scene[3].v0[2] = 0.2;
        scene[3].v0[0] = 1.5;
        assert!(isolated_dielectrics(&scene, glass));
        for i in 2..=32 {
            scene.push(tri(i as f32, true, 1, i));
        }
        assert!(isolated_dielectrics(&scene, glass));
        scene.push(tri(33., true, 1, 33));
        assert!(!isolated_dielectrics(&scene, glass));
    }

    #[test]
    fn small_patch_proof_agrees_with_global_sweep_at_boundaries() {
        let glass = |m| m == 1;
        let mut scene = Vec::new();
        // Interleave the triangles of different objects, including a partial
        // last patch. One opaque face touches only the chosen patch.
        for j in 0..35 {
            for obj in 0..12 {
                let mut t = tri(j as f32 * 0.25, true, 1, obj);
                t.v0[0] = obj as f32 * 2.;
                scene.push(t);
            }
        }
        for face in [0, 15, 16, 31, 32, 34] {
            for offset in [0., 0.002] {
                let mut t = tri(face as f32 * 0.25 + offset, false, 0, 42);
                t.v0[0] = 22.;
                scene.push(t);
                let paired = build_impl::<true>(&scene, glass, true, SWEEP_BLOCK).flags.contains(&2.);
                assert_eq!(paired, offset == 0.);
                assert_eq!(isolated_dielectrics(&scene, glass), !paired);
                scene.pop();
            }
        }
    }

    #[test]
    fn exact_partner_not_a_real_gap() {
        let a = tri(0.2, true, 1, 1);
        let b = tri(0.2, false, 0, 0);
        let tris = [a, b];
        let p = build(&tris, |m| m == 1);
        assert_eq!(p.flags, [2., 2.]);
        assert_eq!(partner_at(&tris, &p, 0, [0.2, 0.3, 0.2]), Some((1, 0.2, 0.3)));
        assert!(partner_at(&tris, &p, 0, [0.8, 0.8, 0.2]).is_none());
        let tris = [tri(0.200001, true, 1, 1), b];
        let p = build(&tris, |m| m == 1);
        assert_eq!(p.flags, [1., 0.]);
        assert!(p.partners.iter().all(Vec::is_empty));
    }
    #[test]
    fn tilted_interface_is_not_coincident() {
        let a = tri(0.2, true, 1, 1);
        let mut b = tri(0.2, false, 0, 0);
        b.e1[2] = 0.00001;
        // The loose normal-dot test alone would accept this pair.
        b.geo_n = [-0.00001, 0., 1.];
        let p = build(&[a, b], |m| m == 1);
        assert!(p.flags.iter().all(|&v| v < 1.5));
        assert!(p.partners.iter().all(Vec::is_empty));
    }
    fn check_cpu(tris: &[PackedTri]) {
        for tree in [Bvh::build(tris.to_vec()), Bvh::build_core(tris.to_vec())] {
            // Compare in the actual post-partition triangle order. A single
            // sweep block bypasses both spatial indices.
            let glass = |m| m == 1;
            let expected = build_impl::<true>(&tree.tris, glass, false, tree.tris.len());
            let actual = build_cpu(&tree, glass);
            assert_eq!(actual.flags, expected.flags);
            if expected.flags.contains(&2.) {
                assert_eq!(actual.partners, expected.partners);
            } else {
                assert!(actual.partners.is_empty());
            }
            assert!(actual.near_partners.is_empty());
        }
    }

    #[test]
    fn cpu_contacts_handle_padded_nodes_gaps_and_shared_edges() {
        check_cpu(&[]);
        for gap in [0., 1e-5, contact_margin(1.), 0.002] {
            for scale in [1.0, 1e4] {
                let mut tris = Vec::new();
                for i in 0..96 {
                    for (z, g, obj) in [(0., true, 0), (gap, false, 1), (-gap, false, 2), (gap, true, 0)] {
                        let mut t = tri(z, g, u32::from(g), obj);
                        t.v0[0] = (i % 12) as f32 * scale;
                        t.v0[1] = (i / 12) as f32;
                        tris.push(t);
                    }
                }
                check_cpu(&tris);
            }
        }
    }

    /// The block sweep visits exactly the candidates of the plain scan (one block): same flags, same partner lists
    /// in the same order, on a scene mixing small glass tiles, coincident and near opaque tiles and large floors.
    #[test]
    fn block_and_dense_index_match_full_scan() {
        for count in [900, 1024, 2301] {
            compare_full_scan(count);
        }
    }

    fn compare_full_scan(count: usize) {
        let mut seed = 0x9e3779b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut tris = Vec::new();
        for k in 0..count {
            let (x, y, s) = (rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0, 0.02 + rnd() * 0.3);
            let z = [0.2, 0.2, 0.2000004, 0.35][k % 4];
            let mut t = tri(z, k % 2 == 0, (k % 2) as u32, (k % 7) as u32);
            t.v0 = [x, y, z];
            t.e1 = t.e1.map(|c| c * s);
            t.e2 = t.e2.map(|c| c * s);
            tris.push(t);
        }
        for (k, s) in [8.0f32, 12.0, 3.0].into_iter().enumerate() {
            let mut t = tri(0.2, false, 0, 100 + k as u32);
            t.v0 = [-s / 2.0, -s / 2.0, 0.2];
            t.e1 = [s, 0., 0.];
            t.e2 = [0., s, 0.];
            tris.push(t);
        }
        let glass = |m: u32| m == 1;
        check_cpu(&tris);
        let compact = build(&tris, glass);
        let a = build_impl::<true>(&tris, glass, false, SWEEP_BLOCK);
        // One block disables both the block shortcut and the index.
        let b = build_impl::<true>(&tris, glass, false, tris.len());
        assert!(compact.near_partners.is_empty());
        assert_eq!(compact.flags, b.flags);
        assert_eq!(compact.partners, b.partners);
        assert_eq!(a.flags, b.flags);
        assert_eq!(a.partners, b.partners);
        assert_eq!(a.near_partners, b.near_partners);
        assert!(a.flags.contains(&2.) && a.flags.contains(&1.));
    }
    #[test]
    fn spatial_index_preserves_contact_metadata_and_order() {
        let mut tris = Vec::new();
        for i in 0..65536 {
            let mut t = tri(
                if i % 8 == 3 { 0.000001 } else { 0. },
                i % 4 == 1,
                u32::from(i % 128 == 0),
                i,
            );
            t.v0[0] = ((i / 4) % 64) as f32 * 2.;
            t.v0[1] = (i / 256) as f32 * 2.;
            if i % 256 == 0 {
                t.v0[2] = 0.0001;
            }
            tris.push(t);
        }
        let glass = |m| m == 1;
        let a = build_impl::<true>(&tris, glass, true, SWEEP_BLOCK);
        let b = build_impl::<true>(&tris, glass, true, SWEEP_BLOCK + 1);
        assert!(a.flags.contains(&2.));
        assert_eq!(a.flags, b.flags);
        assert_eq!(a.partners, b.partners);
        assert_eq!(a.near_partners, b.near_partners);
    }

    #[test]
    fn parallel_contact_sweep_preserves_both_partner_orders() {
        let mut tris = Vec::new();
        for i in 0..1024 {
            // Several exact contacts per group, including a reversed cross
            // link and a near pair. Exercise both lists across chunk boundaries.
            for (normal, mat, obj, z) in [
                (false, 0, 0, 0.),
                (true, 1, 1, 0.),
                (true, 1, 2, 0.),
                (false, 0, 3, 0.),
                (true, 1, 4, 1e-5),
            ] {
                let mut t = tri(z, normal, mat, obj);
                t.v0[0] = (i % 32) as f32 * 1.5;
                t.v0[1] = (i / 32) as f32 * 1.5;
                tris.push(t);
            }
        }
        let glass = |m| m == 1;
        let a = build_impl::<true>(&tris, glass, true, SWEEP_BLOCK);
        let b = build_impl::<true>(&tris, glass, false, SWEEP_BLOCK);
        check_cpu(&tris);
        assert!(a.flags.contains(&2.) && a.flags.contains(&1.));
        assert_eq!(a.flags, b.flags);
        assert_eq!(a.partners, b.partners);
        assert_eq!(a.near_partners, b.near_partners);
    }
    #[test]
    fn index_crosses_pages_and_handles_partial_last_page() {
        let n = 65539;
        let mut bounds: Vec<Bounds> = (0..n)
            .map(|i| {
                let v = (i % 32768) as f32;
                ([v, 0., 0.], [v + 0.25, 1., 1.])
            })
            .collect();
        bounds[n - 1] = ([1., 1., 0.], [10., 2., 2.]);
        let order: Vec<_> = (0..n).rev().collect();
        let index = ContactIndex::new(&bounds, &order);
        let mut hits = Vec::new();
        index.query(&bounds, ([0.25, 0., 0.], [0.9999, 1., 1.]), 0.0002, &mut hits);
        assert_eq!(hits, vec![65538, 65537, 65536, 32769, 32768, 1, 0]);
        index.query(&bounds, ([32767., 0., 0.], [32767., 0., 0.]), 0., &mut hits);
        assert_eq!(hits, vec![65535, 32767]);
    }

    #[test]
    fn distant_surface_uses_regular_origin() {
        let tris = [tri(0.3, true, 1, 1), tri(0.2, false, 0, 0)];
        assert_eq!(build(&tris, |m| m == 1).flags, [0., 0.]);
    }
}
