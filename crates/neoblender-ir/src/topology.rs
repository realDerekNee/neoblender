//! Undirected edge incidence for seam-welded topology. Keep the same
//! microunit rounding, triangle order and area thresholds.
use crate::{mesh::ContentHash, Aabb, TopologyStats, TriMesh, Vec3};
use std::collections::HashMap;

// Mix high bits down as scene coordinates often share powers of two.
fn bucket([x, y, z]: [i64; 3]) -> usize {
    let v = (x as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add((z as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    (v >> 32) as usize
}

struct Vertices {
    ids: Vec<u32>,
    count: usize,
}

impl Vertices {
    fn new(mesh: &TriMesh) -> Self {
        Self::collect(mesh, |_, _| {})
    }

    fn collect(mesh: &TriMesh, mut point: impl FnMut([f64; 3], [i64; 3])) -> Self {
        let n = mesh.positions.len();
        // Keep only indices in the probe table. Compare the entire key
        // after hashing. Bound probe runs even on deliberately clustered
        // data by spilling just the overflow into a standard map.
        let mut slots = vec![0u32; (n * 2).next_power_of_two()];
        let mask = slots.len() - 1;
        let mut overflow = HashMap::new();
        let mut ids = Vec::with_capacity(n);
        let mut keys = Vec::with_capacity(n);
        for p in &mesh.positions {
            let key = p.map(|x| (x * 1e6).round() as i64);
            point(*p, key);
            let mut index = bucket(key);
            let mut probes = 0;
            let id = loop {
                let slot = &mut slots[index & mask];
                if *slot == 0 {
                    let id = keys.len() as u32;
                    keys.push(key);
                    *slot = id + 1;
                    break id;
                }
                let id = *slot - 1;
                if keys[id as usize] == key {
                    break id;
                }
                probes += 1;
                if probes == 32 {
                    break *overflow.entry(key).or_insert_with(|| {
                        let next = keys.len() as u32;
                        keys.push(key);
                        next
                    });
                }
                index = index.wrapping_add(1);
            };
            ids.push(id);
        }
        Self { ids, count: keys.len() }
    }

    /// Store each edge only at its smaller endpoint. Count neighbors in
    /// one row with just a byte per vertex, with no sorting or edge map.
    fn incidence<const REPORT: bool>(&self, mesh: &TriMesh) -> Incidence {
        let mut offsets = vec![0usize; self.count + 1];
        let mut result = Incidence {
            oriented: self.count == self.ids.len(),
            ..Default::default()
        };
        let vertex = |v: u32| self.ids[v as usize] as usize;
        for tri in &mesh.indices {
            let [a, b, c] = tri.map(vertex);
            offsets[a.min(b)] += 1;
            offsets[b.min(c)] += 1;
            offsets[c.min(a)] += 1;
        }
        // Each paired edge contributes twice to the same row. An odd
        // count already disproves closure, before we allocate or fill
        // the three 64-bit neighbor entries per face. Full reports still
        // need the individual edges and their directions.
        if !REPORT && offsets.iter().any(|n| n % 2 != 0) {
            result.boundary = 1;
            return result;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut neighbors = vec![0u64; offsets[self.count]];
        for tri in &mesh.indices {
            let [a, b, c] = tri.map(vertex);
            for (x, y) in [(a, b), (b, c), (c, a)] {
                let next = &mut offsets[x.min(y)];
                *next -= 1;
                neighbors[*next] = ((x.max(y) as u64) << 1) | (x > y) as u64;
            }
        }
        let mut state = vec![0u8; self.count];
        for range in offsets.windows(2) {
            let row = &neighbors[range[0]..range[1]];
            // 0 unseen, 1/2 first direction, 3 paired, 4 non-manifold.
            for &e in row {
                let slot = &mut state[(e >> 1) as usize];
                let direction = 1 + (e & 1) as u8;
                match *slot {
                    0 => {
                        result.unique += 1;
                        result.boundary += 1;
                        *slot = direction;
                    }
                    1 | 2 => {
                        result.oriented &= *slot != direction;
                        result.boundary -= 1;
                        *slot = 3;
                    }
                    3 => {
                        result.non_manifold += 1;
                        *slot = 4;
                    }
                    _ => {}
                }
            }
            if !REPORT && !result.closed() {
                return result;
            }
            for &e in row {
                state[(e >> 1) as usize] = 0;
            }
        }
        result
    }
}

#[derive(Default)]
struct Incidence {
    unique: usize,
    boundary: usize,
    non_manifold: usize,
    oriented: bool,
}

impl Incidence {
    fn closed(&self) -> bool {
        self.boundary == 0 && self.non_manifold == 0
    }
}

impl TriMesh {
    /// Fast watertightness predicate with the same quantized seams as
    /// `topology_stats`. A boundary or non-manifold edge ends the scan.
    pub fn is_watertight(&self) -> bool {
        !self.indices.is_empty() && self.indices.len() % 2 == 0 && Vertices::new(self).incidence::<false>(self).closed()
    }

    /// Form all three summary fields with one vertex pass. Preserve
    /// the standalone predicates' early exit on impossible edge counts.
    pub(crate) fn summary_geometry(&self) -> (Aabb, bool, u64) {
        if self.indices.is_empty() || self.indices.len() % 2 != 0 {
            return (self.aabb(), false, self.content_hash());
        }
        let mut bounds = Aabb::EMPTY;
        let mut hash = ContentHash::new(self);
        let vertices = Vertices::collect(self, |p, key| {
            bounds.expand_point(Vec3::from_array(p));
            hash.point(key);
        });
        let h = hash.finish(&self.indices);
        (bounds, vertices.incidence::<false>(self).closed(), h)
    }

    pub fn topology_stats(&self) -> TopologyStats {
        self.topology_with_orientation().0
    }

    /// The flag additionally certifies that indexed edges cancel in opposite
    /// directions without any welding and that all faces have positive area.
    /// This stronger condition permits signed ray crossings for inside tests.
    pub fn topology_with_orientation(&self) -> (TopologyStats, bool) {
        let vertices = Vertices::new(self);
        let edges = vertices.incidence::<true>(self);
        let mut area = 0.0;
        let mut degen = 0;
        for &[ia, ib, ic] in &self.indices {
            let a = Vec3::from_array(self.positions[ia as usize]);
            let b = Vec3::from_array(self.positions[ib as usize]);
            let c = Vec3::from_array(self.positions[ic as usize]);
            let cross_len = (b - a).cross(c - a).length();
            if cross_len < 1e-12 {
                degen += 1;
            }
            area += 0.5 * cross_len;
        }
        let euler = vertices.count as i64 - edges.unique as i64 + self.indices.len() as i64;
        let watertight = !self.indices.is_empty() && edges.closed();
        let stats = TopologyStats {
            vertices: self.positions.len(),
            triangles: self.indices.len(),
            watertight,
            non_manifold_edges: edges.non_manifold,
            boundary_edges: edges.boundary,
            degenerate_tris: degen,
            euler_characteristic: euler,
            genus: if watertight { (2 - euler) / 2 } else { 0 },
            volume: self.signed_volume().abs(),
            surface_area: area,
        };
        (stats, watertight && edges.oriented && degen == 0 && area.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Simple, independent undirected edge map. Include collapsed edges
    // and unused positions, as both contribute to reported statistics.
    fn compare(mesh: &TriMesh) {
        let mut points = HashMap::new();
        let ids: Vec<_> = mesh
            .positions
            .iter()
            .map(|p| {
                let next = points.len();
                *points.entry(p.map(|x| (x * 1e6).round() as i64)).or_insert(next)
            })
            .collect();
        let mut edges = HashMap::new();
        for t in &mesh.indices {
            let [a, b, c] = t.map(|i| ids[i as usize]);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *edges.entry((u.min(v), u.max(v))).or_insert(0usize) += 1;
            }
        }
        let closed = !edges.is_empty() && edges.values().all(|n| *n == 2);
        let stats = mesh.topology_stats();
        assert_eq!(stats.boundary_edges, edges.values().filter(|n| **n == 1).count());
        assert_eq!(stats.non_manifold_edges, edges.values().filter(|n| **n > 2).count());
        assert_eq!(
            stats.euler_characteristic,
            points.len() as i64 - edges.len() as i64 + mesh.indices.len() as i64
        );
        assert_eq!(stats.watertight, closed);
        assert_eq!(mesh.is_watertight(), closed);
        assert_eq!(mesh.summary_geometry(), (mesh.aabb(), closed, mesh.content_hash()));
    }

    #[test]
    fn edge_counts_match_reference_for_seams_degenerate_and_random_soups() {
        compare(&TriMesh::default());
        let mut state = 17u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state >> 8
        };
        for n in 1..=128 {
            let mut positions: Vec<_> = (0..n)
                .map(|_| [0.; 3].map(|_| ((next() % 7) as f64 - 3.) * 1e-6))
                .collect();
            positions.push([f64::MAX, f64::MIN, -0.0]);
            let indices = (0..(next() % 256)).map(|_| [0; 3].map(|_| next() % (n + 1))).collect();
            compare(&TriMesh {
                positions,
                indices,
                ..Default::default()
            });
        }
        compare(&TriMesh {
            positions: vec![[0.; 3]],
            indices: vec![[0; 3]; 1024],
            ..Default::default()
        });
    }

    #[test]
    fn probe_overflow_preserves_repeated_keys() {
        let mut positions: Vec<_> = (0i64..)
            .filter(|i| bucket([*i, 0, 0]) & 255 == 0)
            .take(64)
            .map(|i| [i as f64 * 1e-6, 0., 0.])
            .collect();
        positions.extend_from_within(..);
        let mesh = TriMesh {
            positions,
            ..Default::default()
        };
        let vertices = Vertices::new(&mesh);
        assert_eq!(vertices.count, 64);
        assert_eq!(&vertices.ids[..64], &vertices.ids[64..]);
    }

    #[test]
    fn winding_requires_stronger_guarantees_than_watertightness() {
        let mut tetra = TriMesh {
            positions: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            indices: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            ..Default::default()
        };
        compare(&tetra);
        assert!(tetra.topology_with_orientation().1);
        tetra.indices[0].swap(1, 2);
        assert!(tetra.is_watertight());
        assert!(!tetra.topology_with_orientation().1);
        tetra.indices[0].swap(1, 2);
        tetra.positions.push([4.99e-7, 0., 0.]);
        tetra.indices[0][0] = 4;
        compare(&tetra);
        assert!(tetra.is_watertight());
        assert!(!tetra.topology_with_orientation().1);
        tetra.positions[4][0] = 5.01e-7;
        compare(&tetra);
        assert!(!tetra.is_watertight());
    }
}
