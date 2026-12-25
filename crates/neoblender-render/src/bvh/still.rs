//! A still camera or lighting edit need not repartition the same triangles.
//! Retain only the last tree layout. The freshly flattened triangles always
//! provide normals, UVs, material indices and object indices for this render.

use super::{Bvh, BvhNode, PackedTri};
use std::sync::{Arc, Mutex};

type Position = [[u32; 3]; 3];

fn position(t: &PackedTri) -> Position {
    [t.v0, t.e1, t.e2].map(|v| v.map(f32::to_bits))
}

// Bound retained data even on a long-lived server. A binary tree with
// nonempty leaves has fewer than twice as many nodes as primitives.
const BYTES_PER_TRI: usize = size_of::<Position>() + size_of::<u32>() + 2 * size_of::<BvhNode>();
const MAX_TRIANGLES: usize = (32 << 20) / BYTES_PER_TRI;

struct Layout {
    core: bool,
    positions: Vec<Position>,
    order: Vec<u32>,
    nodes: Vec<BvhNode>,
}

impl Layout {
    fn apply(&self, raw: &[PackedTri], core: bool) -> Option<Bvh> {
        if core != self.core || raw.len() != self.order.len() {
            return None;
        }
        // The builder reads exactly these nine floats. Compare every bit,
        // including signed zero, before using the cached permutation.
        if !self.positions.iter().zip(raw).all(|(p, t)| *p == position(t)) {
            return None;
        }
        Some(Bvh {
            nodes: self.nodes.clone(),
            tris: self.order.iter().map(|&i| raw[i as usize]).collect(),
        })
    }
}

struct Cache(Mutex<Option<Arc<Layout>>>);

impl Cache {
    fn build(&self, raw: Vec<PackedTri>, core: bool) -> (Bvh, bool) {
        // A snapshot keeps the slow comparison and build outside the lock.
        let previous = self.0.lock().ok().and_then(|entry| entry.clone());
        if let Some(bvh) = previous.as_ref().and_then(|p| p.apply(&raw, core)) {
            return (bvh, true);
        }
        drop(previous);
        let positions = raw.iter().map(position).collect();
        let mut order = Vec::with_capacity(raw.len());
        let tree = if core {
            Bvh::build_impl::<true>(raw, Some(&mut order))
        } else {
            Bvh::build_impl::<false>(raw, Some(&mut order))
        };
        let plan = Arc::new(Layout {
            core,
            positions,
            order,
            nodes: tree.nodes.clone(),
        });
        if let Ok(mut entry) = self.0.lock() {
            *entry = Some(plan);
        }
        (tree, false)
    }
}

impl Bvh {
    pub(crate) fn build_still(raw: Vec<PackedTri>) -> Self {
        static CACHE: Cache = Cache(Mutex::new(None));
        if cfg!(target_arch = "wasm32")
            || !(256..=MAX_TRIANGLES).contains(&raw.len())
            || neoblender_ir::envvar::var("CPU_BVH_CACHE").as_deref() == Ok("0")
        {
            return Self::build(raw);
        }
        let (tree, reused) = CACHE.build(raw, crate::renderer_core_enabled());
        if reused && neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("nb: reused CPU BVH layout for {} triangles", tree.tris.len());
        }
        tree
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
        let (tree, actual) = cache.build(raw.to_vec(), core);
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
