use crate::math::{Aabb, Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TopologyStats {
    pub vertices: usize,
    pub triangles: usize,
    pub watertight: bool,
    pub non_manifold_edges: usize,
    pub boundary_edges: usize,
    pub degenerate_tris: usize,
    pub euler_characteristic: i64,
    pub genus: i64,
    pub volume: f64,
    pub surface_area: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TriMesh {
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_uvs: Vec<[f64; 2]>,
    pub indices: Vec<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skin_joints: Vec<[u16; 4]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skin_weights: Vec<[f32; 4]>,
    #[serde(default)]
    pub smooth_angle_deg: f64,
}

impl TriMesh {
    pub fn new(positions: Vec<[f64; 3]>, indices: Vec<[u32; 3]>) -> Self {
        let mut m = Self {
            positions,
            normals: Vec::new(),
            uvs: Vec::new(),
            extra_uvs: Vec::new(),
            indices,
            skin_joints: Vec::new(),
            skin_weights: Vec::new(),
            smooth_angle_deg: 35.0,
        };
        m.compute_normals(35.0);
        m.compute_box_uvs();
        m
    }

    pub fn aabb(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for &p in &self.positions {
            b.expand_point(Vec3::from_array(p));
        }
        b
    }

    pub fn transform(&mut self, m: &Mat4) {
        let det3 = {
            let c0 = Vec3::new(m.cols[0][0], m.cols[0][1], m.cols[0][2]);
            let c1 = Vec3::new(m.cols[1][0], m.cols[1][1], m.cols[1][2]);
            let c2 = Vec3::new(m.cols[2][0], m.cols[2][1], m.cols[2][2]);
            c0.dot(c1.cross(c2))
        };
        for p in &mut self.positions {
            *p = m.transform_point(Vec3::from_array(*p)).to_array();
        }
        if det3 < 0.0 {
            for tri in &mut self.indices {
                tri.swap(1, 2);
            }
        }
        if !self.normals.is_empty() {
            for n in &mut self.normals {
                *n = m.transform_normal(Vec3::from_array(*n)).to_array();
            }
        }
    }

    pub fn transformed(&self, m: &Mat4) -> Self {
        let mut c = self.clone();
        c.transform(m);
        c
    }

    pub fn merge(&mut self, other: &Self) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        if self.normals.len() == base as usize && other.normals.len() == other.positions.len() {
            self.normals.extend_from_slice(&other.normals);
        } else {
            self.normals.clear();
        }
        if self.uvs.len() == base as usize && other.uvs.len() == other.positions.len() {
            self.uvs.extend_from_slice(&other.uvs);
        } else {
            self.uvs.clear();
        }
        if self.extra_uvs.len() == base as usize && other.extra_uvs.len() == other.positions.len() {
            self.extra_uvs.extend_from_slice(&other.extra_uvs);
        } else {
            self.extra_uvs.clear();
        }
        for &[a, b, c] in &other.indices {
            self.indices.push([a + base, b + base, c + base]);
        }
        if self.normals.is_empty() {
            self.compute_normals(self.smooth_angle_deg.max(30.0));
        }
        if self.uvs.is_empty() {
            self.compute_box_uvs();
        }
    }

    /// Weld duplicate vertices within epsilon and recompute clean normals & UVs.
    pub fn weld(&mut self, eps: f64) {
        let inv = 1.0 / eps.max(1e-9);
        let mut map: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(self.positions.len());
        let mut new_pos: Vec<[f64; 3]> = Vec::with_capacity(self.positions.len());
        let mut remap: Vec<u32> = vec![0; self.positions.len()];

        for (i, &p) in self.positions.iter().enumerate() {
            let key = (
                (p[0] * inv).round() as i64,
                (p[1] * inv).round() as i64,
                (p[2] * inv).round() as i64,
            );
            let idx = *map.entry(key).or_insert_with(|| {
                let id = new_pos.len() as u32;
                new_pos.push(p);
                id
            });
            remap[i] = idx;
        }

        let mut new_idx = Vec::with_capacity(self.indices.len());
        for &[a, b, c] in &self.indices {
            let ra = remap[a as usize];
            let rb = remap[b as usize];
            let rc = remap[c as usize];
            if ra != rb && rb != rc && rc != ra {
                new_idx.push([ra, rb, rc]);
            }
        }
        self.positions = new_pos;
        self.indices = new_idx;
        self.compute_normals(self.smooth_angle_deg);
        self.compute_box_uvs();
    }

    pub fn compute_normals(&mut self, smooth_angle_deg: f64) {
        self.smooth_angle_deg = smooth_angle_deg;
        let n_verts = self.positions.len();
        let mut accum = vec![Vec3::ZERO; n_verts];
        for &[ia, ib, ic] in &self.indices {
            let a = Vec3::from_array(self.positions[ia as usize]);
            let b = Vec3::from_array(self.positions[ib as usize]);
            let c = Vec3::from_array(self.positions[ic as usize]);
            let fn_area = (b - a).cross(c - a);
            accum[ia as usize] += fn_area;
            accum[ib as usize] += fn_area;
            accum[ic as usize] += fn_area;
        }
        self.normals = accum
            .into_iter()
            .map(|n| {
                let len = n.length();
                if len > 1e-12 {
                    (n / len).to_array()
                } else {
                    [0.0, 0.0, 1.0]
                }
            })
            .collect();
    }

    /// Triplanar / box projection UVs (scale-consistent for procedural/PBR textures).
    pub fn compute_box_uvs(&mut self) {
        let mut uvs = vec![[0.0f64; 2]; self.positions.len()];
        for (i, &p) in self.positions.iter().enumerate() {
            let n = if i < self.normals.len() {
                self.normals[i]
            } else {
                [0.0, 0.0, 1.0]
            };
            let ax = n[0].abs();
            let ay = n[1].abs();
            let az = n[2].abs();
            uvs[i] = if az >= ax && az >= ay {
                [p[0], p[1]]
            } else if ax >= ay {
                [p[1], p[2]]
            } else {
                [p[0], p[2]]
            };
        }
        self.uvs = uvs;
    }

    pub fn face_normal(&self, tri_idx: usize) -> Vec3 {
        let [a, b, c] = self.indices[tri_idx];
        let pa = Vec3::from_array(self.positions[a as usize]);
        let pb = Vec3::from_array(self.positions[b as usize]);
        let pc = Vec3::from_array(self.positions[c as usize]);
        (pb - pa).cross(pc - pa).normalized()
    }

    pub fn signed_volume(&self) -> f64 {
        let mut vol = 0.0;
        for &[ia, ib, ic] in &self.indices {
            let a = Vec3::from_array(self.positions[ia as usize]);
            let b = Vec3::from_array(self.positions[ib as usize]);
            let c = Vec3::from_array(self.positions[ic as usize]);
            vol += a.dot(b.cross(c)) / 6.0;
        }
        vol
    }

    pub fn ensure_outward_winding(&mut self) {
        if self.signed_volume() < -1e-12 {
            for tri in &mut self.indices {
                tri.swap(1, 2);
            }
            self.compute_normals(self.smooth_angle_deg);
        }
    }

    /// Fast watertightness predicate for scene observations. Same quantized seam connectivity as topology_stats,
    /// without calculating areas, volume, genus, or hash-table counts for every edge.
    pub fn is_watertight(&self) -> bool {
        if self.indices.is_empty() {
            return false;
        }
        let mut positions = HashMap::with_capacity(self.positions.len());
        let mut canonical = Vec::with_capacity(self.positions.len());
        for p in &self.positions {
            let key = p.map(|x| (x * 1e6).round() as i64);
            let next = positions.len() as u32;
            canonical.push(*positions.entry(key).or_insert(next));
        }
        let mut edges = Vec::with_capacity(self.indices.len() * 3);
        for &[a, b, c] in &self.indices {
            let [a, b, c] = [a, b, c].map(|i| canonical[i as usize]);
            for (a, b) in [(a, b), (b, c), (c, a)] {
                let (a, b) = (a.min(b), a.max(b));
                edges.push(((a as u64) << 32) | (b as u64));
            }
        }
        edges.sort_unstable();
        let mut chunks = edges.chunks_exact(2);
        if !chunks.remainder().is_empty() {
            return false;
        }
        let mut previous = None;
        chunks.all(|pair| {
            let ok = pair[0] == pair[1] && previous != Some(pair[0]);
            previous = Some(pair[0]);
            ok
        })
    }

    pub fn topology_stats(&self) -> TopologyStats {
        let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::with_capacity(self.indices.len() * 2);
        let mut area = 0.0;
        let mut degen = 0usize;
        let mut unique_edges = 0usize;

        // Quantize positions for topological connectivity even across split-normal seams
        let inv = 1e6;
        let mut pos_map: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(self.positions.len());
        let mut v_canon: Vec<u32> = Vec::with_capacity(self.positions.len());
        let mut canon_count = 0u32;
        for &p in &self.positions {
            let k = (
                (p[0] * inv).round() as i64,
                (p[1] * inv).round() as i64,
                (p[2] * inv).round() as i64,
            );
            let id = *pos_map.entry(k).or_insert_with(|| {
                let c = canon_count;
                canon_count += 1;
                c
            });
            v_canon.push(id);
        }

        for &[ia, ib, ic] in &self.indices {
            let a = Vec3::from_array(self.positions[ia as usize]);
            let b = Vec3::from_array(self.positions[ib as usize]);
            let c = Vec3::from_array(self.positions[ic as usize]);
            let cross_len = (b - a).cross(c - a).length();
            if cross_len < 1e-12 {
                degen += 1;
            }
            area += 0.5 * cross_len;

            let ca = v_canon[ia as usize];
            let cb = v_canon[ib as usize];
            let cc = v_canon[ic as usize];
            for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                let e = if u < v { (u, v) } else { (v, u) };
                let cnt = edge_counts.entry(e).or_insert(0);
                if *cnt == 0 {
                    unique_edges += 1;
                }
                *cnt += 1;
            }
        }

        let mut boundary = 0usize;
        let mut non_manifold = 0usize;
        for &c in edge_counts.values() {
            if c == 1 {
                boundary += 1;
            } else if c > 2 {
                non_manifold += 1;
            }
        }

        let v = canon_count as i64;
        let e = unique_edges as i64;
        let f = self.indices.len() as i64;
        let euler = v - e + f;
        let watertight = !self.indices.is_empty() && boundary == 0 && non_manifold == 0;
        let genus = if watertight { (2 - euler) / 2 } else { 0 };

        TopologyStats {
            vertices: self.positions.len(),
            triangles: self.indices.len(),
            watertight,
            non_manifold_edges: non_manifold,
            boundary_edges: boundary,
            degenerate_tris: degen,
            euler_characteristic: euler,
            genus,
            volume: self.signed_volume().abs(),
            surface_area: area,
        }
    }

    pub fn content_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.positions.len() as u64);
        mix(&mut h, self.indices.len() as u64);
        for p in &self.positions {
            for &x in p {
                mix(&mut h, (x * 1e6).round() as i64 as u64);
            }
        }
        for t in &self.indices {
            mix(&mut h, ((t[0] as u64) << 42) ^ ((t[1] as u64) << 21) ^ (t[2] as u64));
        }
        h
    }
}
