//! A still camera or lighting edit need not repartition the same triangles.
//! Retain only the last tree layout. The freshly flattened triangles always
//! provide normals, UVs, material indices and object indices for this render.

use super::{max3, min3, Bvh, BvhNode, PackedTri};
use crate::bvh4::{Bvh4, TriV};
use crate::contact_pair::{self, ContactPairs};
use neoblender_ir::{EvaluatedFrame, Material, Scene};
use std::sync::{Arc, Mutex};

mod instances;
mod predicted;
use instances::{Assembly, Instanced, Source};
use predicted::Predicted;

// With at most four triangles per leaf a layout needs at least N/2 - 1
// nodes. Only rule out impossible sizes here. Check the actual split
// count before copying vertices or nodes into the persistent snapshot.
const MIN_BYTES_PER_TRI: usize = size_of::<TriV>() + size_of::<u32>() + size_of::<PackedNode>() / 2;
// Include the strong and weak counters of up to five retained Arc allocations.
const CAP: usize = (32 << 20) - 10 * size_of::<usize>();
const OVERHEAD: usize = size_of::<Layout>() + size_of::<Vec<TriV>>();
// Keep the existing input limit. Even with singleton leaves every child
// index in the resulting 2N - 1 nodes fits the wider packed node field.
const MAX_PREDICTED: usize = 1 << 21;
const _: () = assert!(2 * MAX_PREDICTED - 1 <= PackedNode::INDEX_MASK as usize + 1);

const fn max_direct(cap: usize) -> usize {
    (cap + size_of::<PackedNode>()).saturating_sub(OVERHEAD) / MIN_BYTES_PER_TRI
}

fn geometry_bytes(positions: usize, order: usize) -> usize {
    OVERHEAD + positions * size_of::<TriV>() + order * size_of::<u32>()
}

struct Layout {
    core: bool,
    // In final BVH order, so traversal and exact validation can share
    // the same nine floats per triangle.
    positions: Arc<Vec<TriV>>,
    order: Vec<u32>,
    nodes: Nodes,
    budget: usize,
    derived: Mutex<Derived>,
}

// Prefer a plain copy. Only when it would exceed the budget, keep the
// original partition and derive boxes from the verified triangles on a hit.
enum Nodes {
    Full(Box<[BvhNode]>),
    Topology(Box<[PackedNode]>),
}

impl Nodes {
    fn capture(tree: &Bvh, budget: usize) -> Option<Self> {
        if size_of_val(tree.nodes.as_slice()) <= budget {
            return Some(Self::Full(tree.nodes.as_slice().into()));
        }
        if tree.nodes.len() * size_of::<PackedNode>() > budget
            || tree
                .tris
                .iter()
                .any(|t| t.v0.iter().chain(&t.e1).chain(&t.e2).any(|v| !v.is_finite()))
        {
            return None;
        }
        Some(Self::Topology(PackedNode::collect(&tree.nodes)?))
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Full(nodes) => size_of_val(nodes.as_ref()),
            Self::Topology(codes) => size_of_val(codes.as_ref()),
        }
    }

    fn restore(&self, tris: &[PackedTri], core: bool) -> Vec<BvhNode> {
        match self {
            Self::Full(nodes) => nodes.to_vec(),
            Self::Topology(codes) => PackedNode::expand(codes, tris, core),
        }
    }
}

// 22 bits for a triangle or node index, then three bits for
// the leaf size (zero is an inner node). The builder scans primitives
// before splitting them. Merging in tree order can change which signed
// zero survives an equal min/max, so retain those six signs explicitly.
#[derive(Clone, Copy)]
struct PackedNode(u32);

impl PackedNode {
    const INDEX_BITS: usize = 22;
    const INDEX_MASK: u32 = (1 << Self::INDEX_BITS) - 1;
    const SIGN_SHIFT: usize = Self::INDEX_BITS + 3;
    const HAS_ZERO: u32 = 1 << (Self::SIGN_SHIFT + 6);

    fn collect(nodes: &[BvhNode]) -> Option<Box<[Self]>> {
        let mut codes = Vec::with_capacity(nodes.len());
        for node in nodes {
            codes.push(Self::encode(node)?);
        }
        Some(codes.into_boxed_slice())
    }

    fn encode(node: &BvhNode) -> Option<Self> {
        if node.left_or_first > Self::INDEX_MASK || node.tri_count > 4 {
            return None;
        }
        let mut bits = node.left_or_first | (node.tri_count << Self::INDEX_BITS);
        for (i, &v) in node.aabb_min.iter().chain(&node.aabb_max).enumerate() {
            if !v.is_finite() {
                return None;
            }
            if v == 0. {
                bits |= Self::HAS_ZERO | ((v.to_bits() >> 31) << (Self::SIGN_SHIFT + i));
            }
        }
        Some(Self(bits))
    }

    #[inline]
    fn restore_zeros(self, node: &mut BvhNode) {
        if self.0 & Self::HAS_ZERO != 0 {
            for (i, v) in node.aabb_min.iter_mut().chain(&mut node.aabb_max).enumerate() {
                if *v == 0. {
                    *v = if self.0 & (1 << (Self::SIGN_SHIFT + i)) == 0 {
                        0.
                    } else {
                        -0.
                    };
                }
            }
        }
    }

    fn expand(codes: &[Self], tris: &[PackedTri], core: bool) -> Vec<BvhNode> {
        let mut nodes = vec![BvhNode::PLACEHOLDER; codes.len()];
        // Both children always follow their parent in the flat arena.
        for (i, &code) in codes.iter().enumerate().rev() {
            let left_or_first = code.0 & Self::INDEX_MASK;
            let tri_count = (code.0 >> Self::INDEX_BITS) & 7;
            let j = left_or_first as usize;
            let (aabb_min, aabb_max) = if tri_count == 0 {
                let (l, r) = (&nodes[j], &nodes[j + 1]);
                (min3(l.aabb_min, r.aabb_min), max3(l.aabb_max, r.aabb_max))
            } else {
                let (mut lo, mut hi) = tris[j].aabb();
                for tri in &tris[j + 1..j + tri_count as usize] {
                    let (min, max) = tri.aabb();
                    lo = min3(lo, min);
                    hi = max3(hi, max);
                }
                (lo, hi)
            };
            nodes[i] = BvhNode {
                aabb_min,
                aabb_max,
                left_or_first,
                tri_count,
            };
            if !core {
                code.restore_zeros(&mut nodes[i]);
            }
        }
        if core {
            // Padding before the merge would compound the margin at every level.
            for (node, code) in nodes.iter_mut().zip(codes) {
                node.pad_core();
                code.restore_zeros(node);
            }
        }
        nodes
    }
}

// These fields accompany the verified binary layout. They share its budget.
// Only the wide tree uses positions alone. Contact flags additionally depend
// on geometric normals, object membership, and *which faces* transmit.
#[derive(Default)]
struct Derived {
    wide: Option<Arc<Bvh4>>,
    contacts: Option<Arc<ContactSnapshot>>,
}

#[derive(PartialEq)]
struct ContactKey {
    normal: [u32; 3],
    object: u32,
    solid: bool,
}

struct ContactSnapshot {
    keys: Vec<ContactKey>,
    pairs: Arc<ContactPairs>,
    bytes: usize,
}

/// Fresh shading data plus a handle to this geometry's private cache.
/// A different render evicting the global entry cannot mix our two trees.
pub(crate) struct CpuBvh {
    tree: Bvh,
    layout: Option<Arc<Layout>>,
}

impl From<Bvh> for CpuBvh {
    fn from(tree: Bvh) -> Self {
        Self { tree, layout: None }
    }
}

impl CpuBvh {
    pub(super) fn into_tree(self) -> Bvh {
        self.tree
    }

    pub(crate) fn tree(&self) -> &Bvh {
        &self.tree
    }

    pub(crate) fn wide(&self) -> Arc<Bvh4> {
        let Some(layout) = &self.layout else {
            return Arc::new(Bvh4::from_bvh(&self.tree));
        };
        let (cached, used) = layout
            .derived
            .lock()
            .map(|d| (d.wide.clone(), d.contacts.as_ref().map_or(0, |c| c.bytes)))
            .unwrap_or_default();
        if let Some(wide) = cached {
            if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                eprintln!("nb: reused CPU BVH4 for {} triangles", self.tree.tris.len());
            }
            return wide;
        }
        let mut wide = Bvh4::with_vertices(&self.tree, layout.positions.clone());
        if wide.index_bytes() > layout.budget - used {
            wide.trim_nodes();
        }
        let wide = Arc::new(wide);
        if let Ok(mut d) = layout.derived.lock() {
            let used = d.contacts.as_ref().map_or(0, |c| c.bytes);
            if wide.index_bytes() <= layout.budget - used {
                d.wide = Some(wide.clone());
            }
        }
        wide
    }

    pub(crate) fn contacts(&self, solid: impl Fn(u32) -> bool + Sync) -> Arc<ContactPairs> {
        let tris = &self.tree.tris;
        let Some(layout) = &self.layout else {
            return Arc::new(contact_pair::build_cpu(&self.tree, solid));
        };
        let key = |t: &PackedTri| ContactKey {
            normal: t.geo_n.map(f32::to_bits),
            object: t.obj_idx,
            solid: solid(t.mat_idx),
        };
        use rayon::prelude::*;
        let parallel = tris.len() >= 32768 && rayon::current_num_threads() > 1;
        let previous = layout.derived.lock().ok().and_then(|d| d.contacts.clone());
        if let Some(c) = previous {
            let same = |(k, t): (&ContactKey, &PackedTri)| *k == key(t);
            let matches = if parallel {
                c.keys.par_iter().zip(tris).with_min_len(4096).all(same)
            } else {
                c.keys.iter().zip(tris).all(same)
            };
            if matches {
                if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                    eprintln!("nb: reused CPU contacts for {} triangles", tris.len());
                }
                return c.pairs.clone();
            }
        }
        let pairs = Arc::new(contact_pair::build_cpu(&self.tree, &solid));
        let bytes = size_of::<ContactSnapshot>() + pairs.retained_bytes();
        if bytes + tris.len() * size_of::<ContactKey>() <= layout.budget {
            let keys: Vec<_> = if parallel {
                tris.par_iter().with_min_len(4096).map(|t| key(t)).collect()
            } else {
                tris.iter().map(key).collect()
            };
            let bytes = bytes + keys.capacity() * size_of::<ContactKey>();
            if bytes <= layout.budget {
                let snapshot = Arc::new(ContactSnapshot {
                    keys,
                    pairs: pairs.clone(),
                    bytes,
                });
                if let Ok(mut d) = layout.derived.lock() {
                    // A contact sweep costs more than collapsing the binary
                    // tree. Keep it first when only one fits.
                    if d.wide.as_ref().is_some_and(|w| w.index_bytes() > layout.budget - bytes) {
                        d.wide = None;
                    }
                    d.contacts = Some(snapshot);
                }
            }
        }
        pairs
    }
}

impl Layout {
    fn apply(&self, raw: &[PackedTri], core: bool) -> Option<Bvh> {
        if core != self.core || raw.len() != self.order.len() {
            return None;
        }
        // The builder reads exactly these nine floats. Compare every bit,
        // including signed zero, before using the cached permutation.
        // Fuse the gather and the exact comparison to read each input
        // triangle once. Only mismatches need an atomic operation.
        let tris = if raw.len() >= 32768 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            use std::sync::atomic::{AtomicBool, Ordering};
            let changed = AtomicBool::new(false);
            let tris = self
                .positions
                .par_iter()
                .zip(&self.order)
                .with_min_len(4096)
                .map(|(p, &i)| {
                    let t = &raw[i as usize];
                    if !p.matches(t) && !changed.load(Ordering::Relaxed) {
                        changed.store(true, Ordering::Relaxed);
                    }
                    *t
                })
                .collect();
            if changed.into_inner() {
                return None;
            }
            tris
        } else {
            let mut tris = Vec::with_capacity(raw.len());
            for (p, &i) in self.positions.iter().zip(&self.order) {
                let t = &raw[i as usize];
                if !p.matches(t) {
                    return None;
                }
                tris.push(*t);
            }
            tris
        };
        Some(Bvh {
            nodes: self.nodes.restore(&tris, core),
            tris,
        })
    }
}

// Only one layout is retained. Neither compact input format is a traversal
// array, so neither accompanies the live tree or retains derived tables.
#[derive(Clone)]
enum Snapshot {
    Direct(Arc<Layout>),
    Predicted(Arc<Predicted>),
    Instanced(Arc<Instanced>),
}

struct Cache {
    last: Mutex<Option<Snapshot>>,
    cap: usize,
}

impl Cache {
    const fn new(cap: usize) -> Self {
        Self {
            last: Mutex::new(None),
            cap,
        }
    }

    // Drop a mismatched compact layout before building the next large tree,
    // without evicting a newer snapshot published by a concurrent render.
    fn clear_if(&self, stale: impl FnOnce(&Snapshot) -> bool) {
        if let Ok(mut entry) = self.last.lock() {
            if entry.as_ref().is_some_and(stale) {
                *entry = None;
            }
        }
    }

    #[cfg(test)]
    fn build(&self, raw: Vec<PackedTri>, core: bool) -> (CpuBvh, bool) {
        self.build_from(raw, core, None)
    }

    fn build_from(&self, raw: Vec<PackedTri>, core: bool, source: Option<Source<'_>>) -> (CpuBvh, bool) {
        let assembly = source.and_then(|src| Assembly::read(src, raw.len(), self.cap));
        // A snapshot keeps the slow comparison and build outside the lock.
        let previous = self.last.lock().ok().and_then(|entry| entry.clone());
        match previous {
            Some(Snapshot::Direct(layout)) => {
                if let Some(tree) = layout.apply(&raw, core) {
                    return (
                        CpuBvh {
                            tree,
                            layout: Some(layout),
                        },
                        true,
                    );
                }
            }
            Some(Snapshot::Predicted(plan)) => {
                if plan.matches(&raw, core) {
                    return (plan.restore(raw).into(), true);
                }
                self.clear_if(|s| matches!(s, Snapshot::Predicted(p) if Arc::ptr_eq(p, &plan)));
            }
            Some(Snapshot::Instanced(plan)) => {
                if assembly.as_ref().is_some_and(|a| plan.matches(a, raw.len(), core)) {
                    return (plan.restore(raw).into(), true);
                }
                self.clear_if(|s| matches!(s, Snapshot::Instanced(p) if Arc::ptr_eq(p, &plan)));
            }
            None => {}
        }
        let estimate = if raw.len() <= max_direct(self.cap) {
            Some(0)
        } else {
            Predicted::estimate(&raw, self.cap)
        };
        let mut order = (estimate.is_some() || assembly.is_some()).then(|| Vec::with_capacity(raw.len()));
        let tree = if core {
            Bvh::build_impl::<true>(raw, order.as_mut())
        } else {
            Bvh::build_impl::<false>(raw, order.as_mut())
        };
        let Some(mut order) = order else {
            return (tree.into(), false);
        };
        // Actual splits may cross the direct limit even below max_direct.
        // Always prefer traversal-ready positions when they fit.
        let minimum = geometry_bytes(tree.tris.len(), order.capacity()) + tree.nodes.len() * size_of::<PackedNode>();
        if minimum > self.cap {
            let snapshot = assembly
                .and_then(|a| a.capture(&tree, &mut order, core, self.cap))
                .map(|p| Snapshot::Instanced(Arc::new(p)))
                .or_else(|| {
                    Predicted::try_capture(&tree, order, core, self.cap, estimate?)
                        .map(|p| Snapshot::Predicted(Arc::new(p)))
                });
            if let Some(snapshot) = snapshot {
                if let Ok(mut entry) = self.last.lock() {
                    *entry = Some(snapshot);
                }
            }
            return (tree.into(), false);
        }
        let positions = TriV::collect(&tree.tris);
        let available = self
            .cap
            .saturating_sub(geometry_bytes(positions.capacity(), order.capacity()));
        let Some(nodes) = Nodes::capture(&tree, available) else {
            return (tree.into(), false);
        };
        let budget = available - nodes.bytes();
        let plan = Arc::new(Layout {
            core,
            positions,
            order,
            nodes,
            budget,
            derived: Mutex::default(),
        });
        if let Ok(mut entry) = self.last.lock() {
            *entry = Some(Snapshot::Direct(plan.clone()));
        }
        (
            CpuBvh {
                tree,
                layout: Some(plan),
            },
            false,
        )
    }
}

// Direct commands typically build one still or a single prepared movie
// context. A movie can also build multiple contexts (changing material
// assignments, environment, or external assets). In that case allow
// retention once the input appears to repeat. This hint never allows a
// hit. The complete geometry is always checked by Cache::build.
#[derive(Clone, Copy, Default, PartialEq)]
struct BuildHint {
    count: usize,
    origins: [[f32; 3]; 3],
}

thread_local! {
    static SINGLE_OUTPUT: std::cell::Cell<Option<BuildHint>> = const { std::cell::Cell::new(None) };
}

/// Defer the additional still cache until repeated builds on this thread.
/// Persistent hosts normally omit this. An explicit CPU BVH cache setting
/// takes precedence.
pub fn with_single_output<R>(run: impl FnOnce() -> R) -> R {
    struct Reset(Option<BuildHint>);
    impl Drop for Reset {
        fn drop(&mut self) {
            SINGLE_OUTPUT.set(self.0);
        }
    }
    let _restore = Reset(SINGLE_OUTPUT.replace(Some(BuildHint::default())));
    run()
}

fn repeated_build(raw: &[PackedTri]) -> bool {
    let Some(previous) = SINGLE_OUTPUT.get() else {
        return true;
    };
    let n = raw.len();
    let current = BuildHint {
        count: n,
        origins: [raw[0].v0, raw[n / 2].v0, raw[n - 1].v0],
    };
    SINGLE_OUTPUT.set(Some(current));
    current == previous
}

fn keep_layout(raw: &[PackedTri]) -> bool {
    if cfg!(target_arch = "wasm32") || !(256..=MAX_PREDICTED).contains(&raw.len()) {
        return false;
    }
    match neoblender_ir::envvar::var("CPU_BVH_CACHE") {
        Ok(value) => value != "0",
        Err(_) => repeated_build(raw),
    }
}

impl Bvh {
    /// Bind the proof to the exact call that produced these triangles. A
    /// caller with an arbitrary packed array can only use the raw checks.
    pub(crate) fn build_scene_still(scene: &Scene, frame: &EvaluatedFrame) -> (CpuBvh, Vec<Material>, Vec<String>) {
        let (raw, materials, ids) = super::render_tris(scene, frame);
        let cpu = Self::build_still_from(raw, Some((scene, frame, &ids)));
        (cpu, materials, ids)
    }

    pub(crate) fn build_still(raw: Vec<PackedTri>) -> CpuBvh {
        Self::build_still_from(raw, None)
    }

    fn build_still_from(raw: Vec<PackedTri>, source: Option<Source<'_>>) -> CpuBvh {
        static CACHE: Cache = Cache::new(CAP);
        if !keep_layout(&raw) {
            return Self::build(raw).into();
        }
        let (built, reused) = CACHE.build_from(raw, crate::renderer_core_enabled(), source);
        if reused && neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("nb: reused CPU BVH layout for {} triangles", built.tree.tris.len());
        }
        built
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_output_does_not_change_nested_or_other_render_hosts() {
        let mut raw = mesh();
        assert!(repeated_build(&raw));
        with_single_output(|| {
            assert!(!repeated_build(&raw));
            with_single_output(|| assert!(!repeated_build(&raw[..512])));
            assert!(repeated_build(&raw));
            raw[512].v0[0] += 1.;
            assert!(!repeated_build(&raw));
            raw[512].mat_idx += 1;
            assert!(repeated_build(&raw));
            assert!(!repeated_build(&raw[..512]));
            std::thread::spawn(|| assert!(repeated_build(&mesh()))).join().unwrap();
        });
        assert!(repeated_build(&raw));
    }

    fn mesh() -> Vec<PackedTri> {
        (0..1024u32)
            .map(|i| PackedTri {
                v0: [(i * 23 % 32) as f32, (i / 32) as f32, 0.],
                e1: [1., 0., 0.],
                e2: [0., 1., 0.],
                n0: [0., 0., 1.],
                n1: [0., 0., 1.],
                n2: [0., 0., 1.],
                geo_n: [0., 0., 1.],
                uv0: [0.; 2],
                uv1: [1., 0.],
                uv2: [0., 1.],
                extra_uv: [[0.; 2]; 3],
                mat_idx: 3,
                obj_idx: i,
            })
            .collect()
    }

    // Exercise the low-memory path with small fixtures: enough for any
    // packed split pattern, too little for even a full four-face leaf tree.
    fn compact_cache(n: usize) -> Cache {
        Cache::new(geometry_bytes(n, n) + (2 * n - 1) * size_of::<PackedNode>())
    }

    fn predicted_bytes(cache: &Cache) -> usize {
        match cache.last.lock().unwrap().as_ref() {
            Some(Snapshot::Predicted(plan)) => plan.bytes(),
            _ => panic!("expected a compressed input record"),
        }
    }

    fn verify(cache: &Cache, raw: &[PackedTri], core: bool, hit: Option<bool>) -> CpuBvh {
        let (built, actual) = cache.build(raw.to_vec(), core);
        let tree = &built.tree;
        if let Some(hit) = hit {
            assert_eq!(actual, hit);
        }
        let expected = if core {
            Bvh::build_impl::<true>(raw.to_vec(), None)
        } else {
            Bvh::build_impl::<false>(raw.to_vec(), None)
        };
        assert_same_tree(tree, &expected);
        built
    }

    pub(super) fn assert_same_tree(tree: &Bvh, expected: &Bvh) {
        assert!(tree.tris == expected.tris);
        let bits = |t: &PackedTri| [t.v0, t.e1, t.e2].map(|v| v.map(f32::to_bits));
        for (a, b) in tree.tris.iter().zip(&expected.tris) {
            assert_eq!(bits(a), bits(b));
        }
        assert_eq!(tree.nodes.len(), expected.nodes.len());
        for (a, b) in tree.nodes.iter().zip(&expected.nodes) {
            assert_eq!(a.left_or_first, b.left_or_first);
            assert_eq!(a.tri_count, b.tri_count);
            assert_eq!(a.aabb_min.map(f32::to_bits), b.aabb_min.map(f32::to_bits));
            assert_eq!(a.aabb_max.map(f32::to_bits), b.aabb_max.map(f32::to_bits));
        }
    }

    #[test]
    fn refresh_attributes_and_invalidate_geometry_or_build_mode() {
        for cache in [Cache::new(CAP), compact_cache(1024), Cache::new(32 << 10)] {
            check_refresh(cache);
        }
    }

    fn check_refresh(cache: Cache) {
        let mut raw = mesh();
        for core in [false, true] {
            verify(&cache, &raw, core, Some(false));
            raw[210].mat_idx += 1;
            raw[300].obj_idx += 1;
            raw[500].n2[0] += 0.2;
            raw[511].uv0[0] += 0.1;
            raw[767].extra_uv[2][1] += 0.5;
            verify(&cache, &raw, core, Some(true));
            raw[1023].v0[2] = -raw[1023].v0[2];
            verify(&cache, &raw, core, Some(false));
            raw[81].e1[2] += 0.125;
            verify(&cache, &raw, core, Some(false));
            raw[42].e2[0] -= 0.125;
            verify(&cache, &raw, core, Some(false));
            raw.swap(20, 21);
            verify(&cache, &raw, core, Some(false));
            verify(&cache, &raw, core, Some(true));
            verify(&cache, &raw[1..], core, Some(false));
            verify(&cache, &raw, core, Some(false));
        }
    }

    #[test]
    fn predicted_records_verify_every_component_and_exact_budget() {
        let mut raw = mesh();
        // Scale the 32 MiB budget down to 1,024 faces.
        let cache = Cache::new(32 << 10);
        let cold = verify(&cache, &raw, false, Some(false));
        let bytes = predicted_bytes(&cache);
        let warm = verify(&cache, &raw, false, Some(true));
        assert!(warm.layout.is_none());
        assert!(!Arc::ptr_eq(&cold.wide(), &warm.wide()));
        for cap in [bytes, bytes - 1] {
            let limited = Cache::new(cap);
            verify(&limited, &raw, false, Some(false));
            verify(&limited, &raw, false, Some(cap >= bytes));
        }

        // An unchanged prefix must not authorize a different tail. Exercise
        // both tag-only differences and individual bit changes in literals.
        for i in 0..9 {
            let last = raw.last_mut().unwrap();
            let v = &mut [&mut last.v0, &mut last.e1, &mut last.e2][i / 3][i % 3];
            *v = f32::from_bits(v.to_bits() ^ if *v == 0. { 1 << 31 } else { 1 });
            verify(&cache, &raw, false, Some(false));
            verify(&cache, &raw, false, Some(true));
        }
        let cache = Cache::new(8 << 10);
        let mut zeros = vec![PackedTri::default(); 256];
        zeros[0].v0[0] = 1.;
        verify(&cache, &zeros, true, Some(false));
        zeros[1].v0[0] = 1.; // copy tag instead of zero, same literal stream
        verify(&cache, &zeros, true, Some(false));
        verify(&cache, &zeros, true, Some(true));
        zeros[10].e2[0] = f32::NAN;
        assert!(!cache.build(zeros, true).1);
        assert!(cache.last.lock().unwrap().is_none());
    }

    #[test]
    fn indexed_literals_preserve_every_bit_and_respect_both_limits() {
        // Enough triangles to overflow a dictionary of distinct f32 values.
        let mut raw = vec![PackedTri::default(); (1 << 16) + 1];
        for (i, tri) in raw.iter_mut().enumerate() {
            tri.v0[0] = (1 + i % 11) as f32;
            tri.e1[1] = 1.;
            tri.e2[2] = 1.;
        }
        let mut order = Vec::new();
        let tree = Bvh::build_impl::<false>(raw.clone(), Some(&mut order));
        let estimate = raw.len() * 9;
        let plan = |cap| Predicted::capture(&tree, order.clone(), false, cap, estimate);
        let indexed = plan(2 << 20).unwrap();
        assert!(plan(indexed.bytes() - 1).is_none());
        assert!(plan(indexed.bytes()).unwrap().matches(&raw, false));
        assert!(!indexed.matches(&raw, true));
        assert_same_tree(&indexed.restore(raw.clone()), &tree);
        let last = raw.last_mut().unwrap();
        last.v0[0] = f32::from_bits(last.v0[0].to_bits() + 1);
        assert!(!indexed.matches(&raw, false));

        // A full dictionary must not wrap the next index to zero.
        for (i, tri) in raw.iter_mut().enumerate() {
            tri.v0[0] = (1 + i) as f32;
        }
        let mut order = Vec::new();
        let tree = Bvh::build_impl::<false>(raw.clone(), Some(&mut order));
        assert!(Predicted::try_capture(&tree, order.clone(), false, 1 << 20, estimate).is_none());
        let widened = Predicted::capture(&tree, order, false, 2 << 20, estimate).unwrap();
        assert!(widened.bytes() <= 2 << 20);
        assert!(widened.matches(&raw, false));
        assert_same_tree(&widened.restore(raw), &tree);
    }

    #[test]
    fn predicted_records_skip_incompressible_faces_and_share_one_slot() {
        let cache = Cache::new(32 << 10);
        let mut raw = mesh();
        for n in [1024, 512, 1024] {
            let cold = verify(&cache, &raw[..n], false, Some(false));
            assert_eq!(cold.layout.is_some(), n == 512);
            verify(&cache, &raw[..n], false, Some(true));
        }
        let mut i = 1u32;
        for t in &mut raw {
            for v in t.v0.iter_mut().chain(&mut t.e1).chain(&mut t.e2) {
                *v = i as f32;
                i += 1;
            }
        }
        assert!(Predicted::estimate(&raw, CAP).is_none());
        verify(&cache, &raw, false, Some(false));
        verify(&cache, &raw, false, Some(false));
        assert!(cache.last.lock().unwrap().is_none());
    }

    #[test]
    fn predicted_replays_keep_per_render_attributes_during_eviction() {
        let cache = Cache::new(32 << 10);
        let render = |id: u32| {
            let mut raw = mesh();
            for pass in 0..4 {
                raw[14].obj_idx = id;
                raw[12].mat_idx = pass;
                raw[77].e1[1] = if pass == 2 { id as f32 } else { 0. };
                verify(&cache, &raw, false, None);
            }
        };
        std::thread::scope(|s| {
            s.spawn(|| render(7));
            render(11);
        });
    }

    #[test]
    #[ignore = "compares million-face trees under the production budget"]
    fn predicted_snapshots_fit_spheres_and_height_grid() {
        fn face([a, b, c]: [[f32; 3]; 3]) -> PackedTri {
            let [e1, e2, geo_n] = crate::bvh::face_geometry(a, b, c).unwrap();
            PackedTri {
                v0: a,
                e1,
                e2,
                geo_n,
                ..Default::default()
            }
        }
        fn compare(mut raw: Vec<PackedTri>, core: bool) {
            assert!(raw.len() > max_direct(CAP) && raw.len() <= MAX_PREDICTED);
            let cache = Cache::new(CAP);
            let (mut cold, hit) = cache.build(raw.clone(), core);
            assert!(!hit);
            let bytes = predicted_bytes(&cache);
            assert!(bytes <= CAP);
            eprintln!(
                "core={core}, {} faces, {} nodes, {bytes} retained bytes",
                raw.len(),
                cold.tree.nodes.len()
            );
            for t in raw.iter_mut().chain(&mut cold.tree.tris) {
                t.mat_idx = 42;
            }
            let (warm, hit) = cache.build(raw, core);
            assert!(hit);
            assert_same_tree(&cold.tree, &warm.tree);
        }
        for core in [false, true] {
            let sphere = neoblender_kernel::make_sphere(0.45, 48, 24);
            let mut spheres = Vec::with_capacity(1_854_720);
            for i in 0..840 {
                for tri in &sphere.indices {
                    spheres.push(face(tri.map(|index| {
                        let [x, y, z] = sphere.positions[index as usize];
                        [x + (i % 24) as f64, y + (i / 24) as f64, z].map(|v| v as f32)
                    })));
                }
            }
            assert_eq!(spheres.len(), 1_854_720);
            compare(spheres, core);

            let p = |x: u32, y: u32| {
                let (x, y) = (x as f32 * 0.01, y as f32 * 0.01);
                [x, y, (x * y).sin() * 0.05]
            };
            let mut grid = Vec::with_capacity(1_036_800);
            for y in 0..720 {
                for x in 0..720 {
                    let (a, b, c, d) = (p(x, y), p(x, y + 1), p(x + 1, y + 1), p(x + 1, y));
                    grid.push(face([a, b, d]));
                    grid.push(face([b, c, d]));
                }
            }
            assert_eq!(grid.len(), 1_036_800);
            compare(grid, core);
        }
    }

    #[test]
    #[ignore = "retains two large trees to compare a full-size snapshot"]
    fn packed_snapshot_with_740k_faces_fits_the_production_budget() {
        let cache = Cache::new(CAP);
        let tri = mesh()[0];
        let raw: Vec<_> = (0..740_000)
            .map(|i| PackedTri {
                v0: [((i * 23) % 1000) as f32, (i / 1000) as f32, 0.],
                obj_idx: i,
                ..tri
            })
            .collect();
        assert!((256..=max_direct(CAP)).contains(&raw.len()));
        for core in [false, true] {
            let (cold, hit) = cache.build(raw.clone(), core);
            assert!(!hit);
            let (warm, hit) = cache.build(raw.clone(), core);
            assert!(hit);
            let layout = warm.layout.as_ref().unwrap();
            assert!(matches!(layout.nodes, Nodes::Topology(_)));
            eprintln!(
                "core={core}, {} nodes, {} bytes spare",
                warm.tree.nodes.len(),
                layout.budget
            );
            assert_same_tree(&cold.tree, &warm.tree);
        }
    }

    #[test]
    fn packed_budget_accounts_for_actual_splits_and_keeps_full_copies_first() {
        assert_eq!(size_of::<PackedNode>(), 4);
        const _: () = assert!(MAX_PREDICTED - 1 <= PackedNode::INDEX_MASK as usize);
        let raw = mesh();
        let nodes = Bvh::build_impl::<false>(raw.clone(), None).nodes.len();
        let fixed = geometry_bytes(raw.len(), raw.len());
        let full = fixed + nodes * size_of::<BvhNode>();
        let compact = fixed + nodes * size_of::<PackedNode>();
        for cap in [full, full - 1, compact, compact - 1] {
            let cache = Cache::new(cap);
            let cold = verify(&cache, &raw, false, Some(false));
            let warm = verify(&cache, &raw, false, Some(true));
            let Some(layout) = &warm.layout else {
                assert!(cap < compact);
                assert!(predicted_bytes(&cache) <= cap);
                continue;
            };
            assert!(Arc::ptr_eq(cold.layout.as_ref().unwrap(), layout));
            assert_eq!(matches!(layout.nodes, Nodes::Full(_)), cap >= full);
            assert_eq!(fixed + layout.nodes.bytes() + layout.budget, cap);
            if layout.budget == 0 {
                assert!(!Arc::ptr_eq(&cold.wide(), &warm.wide()));
            }
            // A retained handle can finish restoring after a different render evicts it.
            verify(&cache, &raw, true, Some(false));
            assert_same_tree(&layout.apply(&raw, false).unwrap(), &cold.tree);
        }
    }

    #[test]
    fn packed_boxes_match_cold_partitions_with_flat_sparse_and_degenerate_faces() {
        let mut raw = mesh();
        let cache = compact_cache(raw.len());
        let compare = |tris: &[PackedTri]| {
            for core in [false, true] {
                let cold = verify(&cache, tris, core, Some(false));
                assert!(matches!(cold.layout.as_ref().unwrap().nodes, Nodes::Topology(_)));
                verify(&cache, tris, core, Some(true));
            }
        };
        for (i, t) in raw.iter_mut().enumerate() {
            let z = if i % 3 == 0 { 0. } else { -0. };
            t.v0[2] = z;
            t.e1[2] = z;
            t.e2[2] = z;
        }
        compare(&raw);
        let mut seed = 42u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / i32::MAX as f32
        };
        for (i, t) in raw.iter_mut().enumerate() {
            let scale = [0.000001, 1., 1e6][i % 3];
            t.v0 = std::array::from_fn(|_| rand() * scale);
            t.e1 = std::array::from_fn(|_| rand() * scale);
            t.e2 = std::array::from_fn(|_| rand() * scale);
        }
        compare(&raw);
        for t in &mut raw {
            t.v0 = [4. * f32::EPSILON * 0.001, 0., -0.];
            t.e1 = [0.; 3];
            t.e2 = [-0.; 3];
        }
        raw.last_mut().unwrap().v0[0] = 0.;
        compare(&raw);
        // Changing just the zero sign of any one edge/vertex component
        // must invalidate the layout even if its final boxes are unchanged.
        for i in 0..9 {
            let t = raw.last_mut().unwrap();
            let v = &mut [&mut t.v0, &mut t.e1, &mut t.e2][i / 3][i % 3];
            *v = -*v;
            verify(&cache, &raw, true, Some(false));
        }
    }

    #[test]
    fn packed_zero_signs_round_trip_independently() {
        for signs in 0..64 {
            let mut leaf = BvhNode {
                left_or_first: PackedNode::INDEX_MASK,
                tri_count: 4,
                ..BvhNode::PLACEHOLDER
            };
            for (i, v) in leaf.aabb_min.iter_mut().chain(&mut leaf.aabb_max).enumerate() {
                if signs & (1 << i) != 0 {
                    *v = -0.;
                }
            }
            let code = PackedNode::encode(&leaf).unwrap();
            assert_eq!(code.0 & PackedNode::INDEX_MASK, leaf.left_or_first);
            assert_eq!((code.0 >> PackedNode::INDEX_BITS) & 7, leaf.tri_count);
            leaf.left_or_first = 0;
            leaf.tri_count = 1;
            let code = PackedNode::encode(&leaf).unwrap();
            let got = PackedNode::expand(&[code], &[PackedTri::default()], false)[0];
            assert_eq!(leaf.aabb_min.map(f32::to_bits), got.aabb_min.map(f32::to_bits));
            assert_eq!(leaf.aabb_max.map(f32::to_bits), got.aabb_max.map(f32::to_bits));
        }
    }

    #[test]
    fn packed_storage_declines_nonfinite_or_unrepresentable_geometry() {
        let mut node = BvhNode::PLACEHOLDER;
        node.left_or_first = PackedNode::INDEX_MASK + 1;
        assert!(PackedNode::encode(&node).is_none());
        node.left_or_first = 0;
        node.tri_count = 5;
        assert!(PackedNode::encode(&node).is_none());
        node.tri_count = 1;
        node.aabb_max[1] = f32::INFINITY;
        assert!(PackedNode::encode(&node).is_none());

        let raw = mesh();
        let cache = compact_cache(raw.len());
        verify(&cache, &raw, false, Some(false));
        for v in [f32::INFINITY, f32::NAN, f32::MAX] {
            let mut bad = raw.clone();
            bad[0].v0[0] = v;
            bad[0].e1[0] = v;
            assert!(cache.build(bad, false).0.layout.is_none());
        }
        verify(&cache, &raw, false, Some(true));
    }

    #[test]
    fn parallel_sah_and_cached_reorder_match_the_serial_tree() {
        // Include tied centroids, a large straddling face and a partial last chunk.
        let mut raw: Vec<_> = (0..35)
            .flat_map(|layer| {
                let mut m = mesh();
                for t in &mut m {
                    t.v0[2] = (layer / 2) as f32 * 0.4;
                    t.obj_idx += layer * 1024;
                }
                m
            })
            .collect();
        raw.truncate(raw.len() - 17);
        raw[11].e1[0] = 120.;
        let mut original_order = Vec::new();
        let before = Bvh::build_at_threshold::<false>(raw.clone(), Some(&mut original_order), usize::MAX);
        let mut parallel_order = Vec::new();
        let after = Bvh::build_at_threshold::<false>(raw.clone(), Some(&mut parallel_order), 1024);
        assert_eq!(original_order, parallel_order);
        assert_same_tree(&before, &after);
        assert_eq!(after.tris.len(), raw.len());
        assert!(after
            .tris
            .iter()
            .zip(&parallel_order)
            .all(|(t, &i)| *t == raw[i as usize]));
        for cache in [Cache::new(CAP), compact_cache(raw.len()), Cache::new(32 * raw.len())] {
            verify(&cache, &raw, false, Some(false));
            raw.last_mut().unwrap().mat_idx += 1;
            verify(&cache, &raw, false, Some(true));
            raw.last_mut().unwrap().e2[2] += 0.25;
            verify(&cache, &raw, false, Some(false));
        }
    }

    fn pair() -> Vec<PackedTri> {
        let mut raw = mesh();
        // Isolate the two faces from coplanar neighbors that touch at an edge.
        raw[0].v0[0] = -10.;
        raw[1] = raw[0];
        raw[1].geo_n = [0., 0., -1.];
        raw[1].mat_idx = 1;
        raw[1].obj_idx = 10001;
        raw
    }

    #[test]
    fn derived_cache_tracks_geometry_and_only_contact_inputs() {
        let cache = Cache::new(CAP);
        let mut raw = pair();
        let solid = |m: u32| m < 3;
        let load = |r: &[PackedTri], mode| cache.build(r.to_vec(), mode).0;
        let initial = load(&raw, false);
        let wide = initial.wide();
        let pairs = initial.contacts(solid);
        assert!(pairs.flags.contains(&2.));

        // Shading normals, UVs and a new glass tint must reach the shader.
        // None change ray traversal or whether this is a solid dielectric.
        raw[1].mat_idx = 2;
        raw[1].n0[2] = -0.9;
        raw[1].uv0[0] = 0.25;
        let edited = load(&raw, false);
        assert!(edited.tree.tris.contains(&raw[1]));
        assert!(Arc::ptr_eq(&wide, &edited.wide()));
        assert!(Arc::ptr_eq(&pairs, &edited.contacts(solid)));

        let opaque = edited.contacts(|_| false);
        assert!(!Arc::ptr_eq(&pairs, &opaque));
        assert!(!opaque.flags.contains(&2.));
        assert!(edited.contacts(solid).flags.contains(&2.));
        raw[1].obj_idx = raw[0].obj_idx;
        let same = load(&raw, false);
        assert!(Arc::ptr_eq(&wide, &same.wide()));
        assert!(!same.contacts(solid).flags.contains(&2.));
        raw[1].obj_idx = 10001;
        assert!(load(&raw, false).contacts(solid).flags.contains(&2.));
        raw[1].geo_n[2] = 1.;
        assert!(!load(&raw, false).contacts(solid).flags.contains(&2.));

        raw[1].geo_n[2] = -1.;
        raw[1].v0[2] = 1.;
        let moved = load(&raw, false);
        assert!(!Arc::ptr_eq(&wide, &moved.wide()));
        assert!(!moved.contacts(solid).flags.contains(&2.));
        assert!(!Arc::ptr_eq(&moved.wide(), &load(&raw, true).wide()));
        // The initial render can finish after eviction.
        assert!(initial.contacts(solid).flags.contains(&2.));
    }

    #[test]
    fn shared_vertices_are_charged_once_and_capacity_limits_are_conservative() {
        let cache = Cache::new(CAP);
        let built = cache.build(pair(), false).0;
        let layout = built.layout.as_ref().unwrap();
        let vertices = &layout.positions;
        assert_eq!(Arc::strong_count(vertices), 1);
        let wide = built.wide();
        assert_eq!(Arc::strong_count(vertices), 2);
        let bytes = geometry_bytes(vertices.capacity(), layout.order.capacity()) + layout.nodes.bytes();
        assert_eq!(bytes + layout.budget, CAP);
        assert!(bytes + wide.index_bytes() <= CAP);
        let n = max_direct(CAP) + 1;
        assert!(geometry_bytes(n, n) + (n.div_ceil(4) * 2 - 1) * size_of::<PackedNode>() > CAP);
    }

    #[test]
    fn derived_cache_respects_the_remaining_layout_budget() {
        let cache = Cache::new(CAP);
        let mut built = cache.build(pair(), false).0;
        // Detach the plan so this test alone can change its budget.
        *cache.last.lock().unwrap() = None;
        let budget = |b: &mut CpuBvh, bytes| Arc::get_mut(b.layout.as_mut().unwrap()).unwrap().budget = bytes;
        let solid = |m| m == 1;
        budget(&mut built, 0);
        assert!(!Arc::ptr_eq(&built.wide(), &built.wide()));
        assert!(!Arc::ptr_eq(&built.contacts(solid), &built.contacts(solid)));

        // The shared vertices are charged to the layout. Either
        // derived table alone may now be the larger one.
        let wide_size = built.wide().index_bytes();
        let contacts_size = size_of::<ContactSnapshot>()
            + built.contacts(solid).retained_bytes()
            + built.tree.tris.len() * size_of::<ContactKey>();
        budget(&mut built, wide_size.max(contacts_size));
        assert!(Arc::ptr_eq(&built.wide(), &built.wide()));
        assert!(Arc::ptr_eq(&built.contacts(solid), &built.contacts(solid)));
        assert!(!Arc::ptr_eq(&built.wide(), &built.wide()));
    }

    #[test]
    fn competing_material_edits_do_not_mix_contact_tables() {
        let cache = Cache::new(CAP);
        let original = cache.build(pair(), true).0;
        std::thread::scope(|scope| {
            for i in 0..4 {
                let b = &original;
                scope.spawn(move || {
                    for j in 0..12 {
                        let glass = (i + j) % 2 == 0;
                        let got = b.contacts(|m| glass && m == 1);
                        assert_eq!(got.flags.contains(&2.), glass);
                    }
                });
            }
        });
    }

    #[test]
    fn competing_stills_never_share_attribute_or_geometry_edits() {
        for cache in [Cache::new(CAP), compact_cache(1024)] {
            competing_stills(cache);
        }
    }

    fn competing_stills(cache: Cache) {
        std::thread::scope(|scope| {
            for object in 0..4 {
                let cache = &cache;
                scope.spawn(move || {
                    let mut raw = mesh();
                    raw[277].v0[0] += (object % 2) as f32;
                    for pass in 1..=5 {
                        raw[10].mat_idx = object * 5 + pass;
                        verify(cache, &raw, false, None);
                    }
                });
            }
        });
    }
}
