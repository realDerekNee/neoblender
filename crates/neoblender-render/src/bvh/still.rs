//! A still camera or lighting edit need not repartition the same triangles.
//! Retain only the last tree layout. The freshly flattened triangles always
//! provide normals, UVs, material indices and object indices for this render.

use super::{Bvh, BvhNode, PackedTri};
use crate::bvh4::{Bvh4, TriV};
use crate::contact_pair::{self, ContactPairs};
use std::sync::{Arc, Mutex};

// With at most four triangles per leaf a layout needs at least N/2 - 1
// nodes. Only rule out impossible sizes here. Check the actual split
// count before copying vertices or nodes into the persistent snapshot.
const MIN_BYTES_PER_TRI: usize = size_of::<TriV>() + size_of::<u32>() + size_of::<BvhNode>() / 2;
// Include the strong and weak counters of up to five retained Arc allocations.
const CAP: usize = (32 << 20) - 10 * size_of::<usize>();
const MAX_TRIANGLES: usize = (CAP + size_of::<BvhNode>() - size_of::<Layout>()) / MIN_BYTES_PER_TRI;

fn layout_bytes(positions: usize, order: usize, nodes: usize) -> usize {
    size_of::<Layout>()
        + size_of::<Vec<TriV>>()
        + positions * size_of::<TriV>()
        + order * size_of::<u32>()
        + nodes * size_of::<BvhNode>()
}

struct Layout {
    core: bool,
    // In final BVH order, so traversal and exact validation can share
    // the same nine floats per triangle.
    positions: Arc<Vec<TriV>>,
    order: Vec<u32>,
    nodes: Vec<BvhNode>,
    budget: usize,
    derived: Mutex<Derived>,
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
            nodes: self.nodes.clone(),
            tris,
        })
    }
}

struct Cache(Mutex<Option<Arc<Layout>>>);

impl Cache {
    fn build(&self, raw: Vec<PackedTri>, core: bool) -> (CpuBvh, bool) {
        // A snapshot keeps the slow comparison and build outside the lock.
        let previous = self.0.lock().ok().and_then(|entry| entry.clone());
        if let Some(bvh) = previous.as_ref().and_then(|p| p.apply(&raw, core)) {
            return (
                CpuBvh {
                    tree: bvh,
                    layout: previous,
                },
                true,
            );
        }
        drop(previous);
        let mut order = Vec::with_capacity(raw.len());
        let tree = if core {
            Bvh::build_impl::<true>(raw, Some(&mut order))
        } else {
            Bvh::build_impl::<false>(raw, Some(&mut order))
        };
        let minimum = layout_bytes(tree.tris.len(), order.capacity(), tree.nodes.len());
        if minimum > CAP {
            return (tree.into(), false);
        }
        let positions = TriV::collect(&tree.tris);
        let nodes = tree.nodes.clone();
        let bytes = layout_bytes(positions.capacity(), order.capacity(), nodes.capacity());
        if bytes > CAP {
            return (tree.into(), false);
        }
        let plan = Arc::new(Layout {
            core,
            positions,
            order,
            nodes,
            budget: CAP - bytes,
            derived: Mutex::default(),
        });
        if let Ok(mut entry) = self.0.lock() {
            *entry = Some(plan.clone());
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

impl Bvh {
    pub(crate) fn build_still(raw: Vec<PackedTri>) -> CpuBvh {
        static CACHE: Cache = Cache(Mutex::new(None));
        if cfg!(target_arch = "wasm32")
            || !(256..=MAX_TRIANGLES).contains(&raw.len())
            || neoblender_ir::envvar::var("CPU_BVH_CACHE").as_deref() == Ok("0")
        {
            return Self::build(raw).into();
        }
        let (built, reused) = CACHE.build(raw, crate::renderer_core_enabled());
        if reused && neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("nb: reused CPU BVH layout for {} triangles", built.tree.tris.len());
        }
        built
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn verify(cache: &Cache, raw: &[PackedTri], core: bool, hit: Option<bool>) {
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
        assert!(tree.tris == expected.tris);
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
        let cache = Cache(Mutex::new(None));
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
        assert!(before.tris == after.tris);
        assert_eq!(after.tris.len(), raw.len());
        assert!(after
            .tris
            .iter()
            .zip(&parallel_order)
            .all(|(t, &i)| *t == raw[i as usize]));
        assert_eq!(before.nodes.len(), after.nodes.len());
        for (a, b) in before.nodes.iter().zip(&after.nodes) {
            assert_eq!(a.left_or_first, b.left_or_first);
            assert_eq!(a.tri_count, b.tri_count);
            assert_eq!(a.aabb_min.map(f32::to_bits), b.aabb_min.map(f32::to_bits));
            assert_eq!(a.aabb_max.map(f32::to_bits), b.aabb_max.map(f32::to_bits));
        }
        let cache = Cache(Mutex::new(None));
        verify(&cache, &raw, false, Some(false));
        raw.last_mut().unwrap().mat_idx = 4;
        verify(&cache, &raw, false, Some(true));
        raw.last_mut().unwrap().e2[2] = 0.25;
        verify(&cache, &raw, false, Some(false));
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
        let cache = Cache(Mutex::new(None));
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
        let cache = Cache(Mutex::new(None));
        let built = cache.build(pair(), false).0;
        let layout = built.layout.as_ref().unwrap();
        let vertices = &layout.positions;
        assert_eq!(Arc::strong_count(vertices), 1);
        let wide = built.wide();
        assert_eq!(Arc::strong_count(vertices), 2);
        let bytes = layout_bytes(vertices.capacity(), layout.order.capacity(), layout.nodes.capacity());
        assert_eq!(bytes + layout.budget, CAP);
        assert!(bytes + wide.index_bytes() <= CAP);
        let n = MAX_TRIANGLES + 1;
        assert!(layout_bytes(n, n, n.div_ceil(4) * 2 - 1) > CAP);
    }

    #[test]
    fn derived_cache_respects_the_remaining_layout_budget() {
        let cache = Cache(Mutex::new(None));
        let mut built = cache.build(pair(), false).0;
        // Detach the plan so this test alone can change its budget.
        *cache.0.lock().unwrap() = None;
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
        let cache = Cache(Mutex::new(None));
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
        let cache = Cache(Mutex::new(None));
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
