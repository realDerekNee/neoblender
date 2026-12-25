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
    /// `normals` are authored per-vertex shading normals (e.g. a glTF `NORMAL` attribute) that renderers and
    /// exporters use as they are, instead of re-deriving them with the `smooth_angle_deg` rule. Recomputing
    /// the normals (`compute_normals`, `weld`) clears it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub source_normals: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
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
            source_normals: false,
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

    /// Tight bounds of the actual vertices, even when rotation or shear would
    /// make the transformed corners of the local box overestimate the extent.
    pub fn transformed_aabb(&self, world: &Mat4) -> Aabb {
        self.transformed_bounds(world, None)
    }

    pub(crate) fn transformed_bounds(&self, world: &Mat4, local: Option<Aabb>) -> Aabb {
        let m = &world.cols;
        if m[0][1] == 0.0
            && m[0][2] == 0.0
            && m[1][0] == 0.0
            && m[1][2] == 0.0
            && m[2][0] == 0.0
            && m[2][1] == 0.0
            && m[0][3] == 0.0
            && m[1][3] == 0.0
            && m[2][3] == 0.0
        {
            let b = local.unwrap_or_else(|| self.aabb());
            if !b.is_valid() {
                return Aabb::EMPTY;
            }
            let a = world.transform_point(b.min);
            let z = world.transform_point(b.max);
            return Aabb {
                min: a.min(z),
                max: a.max(z),
            };
        }
        let mut bounds = Aabb::EMPTY;
        for &v in &self.positions {
            bounds.expand_point(world.transform_point(Vec3::from_array(v)));
        }
        bounds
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

    /// Split into compact meshes in part order. The triangles within
    /// each part retain their original order, with vertices in first-use
    /// order. Missing IDs select part zero, out-of-range IDs are skipped.
    pub fn split_by_part(&self, tri_part: &[u32], count: usize) -> Vec<Self> {
        let nv = self.positions.len();
        let mut out: Vec<Self> = (0..count)
            .map(|_| Self {
                smooth_angle_deg: self.smooth_angle_deg,
                source_normals: self.source_normals,
                ..Self::default()
            })
            .collect();
        // Gather the triangles first. Their destination buffers are also
        // the work lists, so no sorting or second triangle array is needed.
        for (t, &tri) in self.indices.iter().enumerate() {
            let part = tri_part.get(t).copied().unwrap_or(0) as usize;
            if let Some(dst) = out.get_mut(part) {
                dst.indices.push(tri);
            }
        }
        // Dense source IDs let all parts reuse a single table, including
        // when the same vertex occurs in different materials. Tag entries
        // by part to avoid clearing the whole table between small draws.
        let mut remap = vec![(usize::MAX, 0u32); nv];
        for (id, m) in out.iter_mut().enumerate() {
            for v in m.indices.iter_mut().flatten() {
                let vi = *v as usize;
                let slot = &mut remap[vi];
                if slot.0 != id {
                    *slot = (id, m.positions.len() as u32);
                    m.positions.push(self.positions[vi]);
                    if self.normals.len() == nv {
                        m.normals.push(self.normals[vi]);
                    }
                    if self.uvs.len() == nv {
                        m.uvs.push(self.uvs[vi]);
                    }
                    if self.extra_uvs.len() == nv {
                        m.extra_uvs.push(self.extra_uvs[vi]);
                    }
                    if self.skin_joints.len() == nv && self.skin_weights.len() == nv {
                        m.skin_joints.push(self.skin_joints[vi]);
                        m.skin_weights.push(self.skin_weights[vi]);
                    }
                }
                *v = slot.1;
            }
        }
        out
    }

    pub fn merge(&mut self, other: &Self) {
        let base = self.positions.len() as u32;
        self.source_normals = (self.source_normals || base == 0) && other.source_normals;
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
        self.source_normals = false;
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

    /// Per-corner shading normals with Blender's split-normal rule, the same one the
    /// path tracer shades with: faces are smooth, edges whose dihedral angle exceeds
    /// `smooth_angle_deg` are sharp (<= 0: flat, >= 179.9: all manifold edges smooth),
    /// non-manifold edges are sharp, and each corner takes the corner-angle-weighted
    /// average of the face normals in its smooth fan. Degenerate triangles keep a zero normal.
    pub fn corner_normals(&self) -> Vec<[[f64; 3]; 3]> {
        let n_verts = self.positions.len();
        let pos = |i: usize| Vec3::from_array(self.positions[i]);
        let mut tri_geo = Vec::with_capacity(self.indices.len());
        for t in &self.indices {
            let [a, b, c] = t.map(|i| i as usize);
            if a >= n_verts || b >= n_verts || c >= n_verts {
                tri_geo.push(Vec3::ZERO);
                continue;
            }
            let n = (pos(b) - pos(a)).cross(pos(c) - pos(a));
            let l = n.length();
            if l < 1e-24 {
                tri_geo.push(Vec3::ZERO);
                continue;
            }
            tri_geo.push(n / l);
        }
        let mut corners: Vec<[[f64; 3]; 3]> = tri_geo.iter().map(|g| [g.to_array(); 3]).collect();
        let angle = self.smooth_angle_deg;
        if angle <= 0.0 {
            return corners;
        }
        let all_smooth = angle >= 179.9;
        let cos_sharp = angle.clamp(0.0, 180.0).to_radians().cos();
        use crate::smoothing::{corner, incident_faces, SmoothFans};
        let (offsets, faces) = incident_faces(n_verts, &self.indices, |t| tri_geo[t] != Vec3::ZERO);
        let mut work = SmoothFans::new(0, n_verts);
        let mut acc = Vec::new();
        for (v, span) in offsets.windows(2).enumerate() {
            let ts = &faces[span[0]..span[1]];
            if ts.is_empty() {
                continue;
            }
            let roots = work.groups(v, ts, &self.indices, |a, b| {
                all_smooth || tri_geo[a].dot(tri_geo[b]) >= cos_sharp
            });
            acc.clear();
            acc.resize(ts.len(), Vec3::ZERO);
            for (&t, &root) in ts.iter().zip(roots) {
                let t = t as usize;
                let (_, [o1, o2]) = corner(self.indices[t], v);
                let (d1, d2) = (pos(o1) - pos(v), pos(o2) - pos(v));
                let (l1, l2) = (d1.length(), d2.length());
                let w = if l1 > 0.0 && l2 > 0.0 {
                    (d1.dot(d2) / (l1 * l2)).clamp(-1.0, 1.0).acos()
                } else {
                    0.0
                };
                acc[root] += tri_geo[t] * w;
            }
            for (&t, &root) in ts.iter().zip(roots) {
                let t = t as usize;
                let s = acc[root];
                let l = s.length();
                corners[t][corner(self.indices[t], v).0] = if l > 1e-12 {
                    (s / l).to_array()
                } else {
                    tri_geo[t].to_array()
                };
            }
        }
        corners
    }

    /// A copy whose vertices are split wherever corner normals differ, with those
    /// normals stored per vertex (what a glTF consumer needs to shade like the
    /// path tracer / Blender). Returns the copy and, per new vertex, its source vertex.
    pub fn with_split_corner_normals(&self) -> (TriMesh, Vec<u32>) {
        if self.source_normals && self.normals.len() == self.positions.len() {
            return (self.clone(), (0..self.positions.len() as u32).collect());
        }
        let corners = self.corner_normals();
        // The common case is a single normal, or just a few at a
        // crease. Bound the local search at high-valence vertices.
        let mut head = vec![u32::MAX; self.positions.len()];
        let mut links: Vec<([i32; 3], u32)> = Vec::with_capacity(self.positions.len());
        let mut overflow = HashMap::new();
        let mut src = Vec::with_capacity(self.positions.len());
        let mut normals = Vec::with_capacity(self.positions.len());
        let mut indices = Vec::with_capacity(self.indices.len());
        for (t, tri) in self.indices.iter().enumerate() {
            let mut out = [0u32; 3];
            for k in 0..3 {
                let n = corners[t][k];
                let key = n.map(|x| (x * 1e6).round() as i32);
                let first = &mut head[tri[k] as usize];
                let mut slot = *first;
                let mut depth = 0;
                while slot != u32::MAX && depth < 8 {
                    let (normal, next) = links[slot as usize];
                    if key == normal {
                        break;
                    }
                    slot = next;
                    depth += 1;
                }
                if depth == 8 {
                    let extra = overflow.entry((tri[k], key)).or_insert(u32::MAX);
                    slot = *extra;
                    if slot == u32::MAX {
                        *extra = src.len() as u32;
                    }
                }
                if slot == u32::MAX {
                    slot = src.len() as u32;
                    src.push(tri[k]);
                    normals.push(n);
                    links.push((key, *first));
                    if depth < 8 {
                        *first = slot;
                    }
                }
                out[k] = slot;
            }
            indices.push(out);
        }
        let pick2 = |v: &Vec<[f64; 2]>| {
            if v.len() == self.positions.len() {
                src.iter().map(|&i| v[i as usize]).collect()
            } else {
                Vec::new()
            }
        };
        let mesh = TriMesh {
            positions: src.iter().map(|&i| self.positions[i as usize]).collect(),
            normals,
            uvs: pick2(&self.uvs),
            extra_uvs: pick2(&self.extra_uvs),
            indices,
            skin_joints: if self.skin_joints.len() == self.positions.len() {
                src.iter().map(|&i| self.skin_joints[i as usize]).collect()
            } else {
                Vec::new()
            },
            skin_weights: if self.skin_weights.len() == self.positions.len() {
                src.iter().map(|&i| self.skin_weights[i as usize]).collect()
            } else {
                Vec::new()
            },
            smooth_angle_deg: self.smooth_angle_deg,
            source_normals: false,
        };
        (mesh, src)
    }
}

#[cfg(test)]
mod corner_normal_tests {
    use super::*;

    fn cube() -> TriMesh {
        let p = [
            [-1., -1., -1.],
            [1., -1., -1.],
            [1., 1., -1.],
            [-1., 1., -1.],
            [-1., -1., 1.],
            [1., -1., 1.],
            [1., 1., 1.],
            [-1., 1., 1.],
        ];
        let q = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ];
        let idx = q
            .iter()
            .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])
            .collect();
        TriMesh::new(p.to_vec(), idx)
    }

    #[test]
    fn material_parts_keep_corner_attributes_and_first_use_order() {
        let mut m = cube();
        m.uvs = (0..8).map(|i| [i as f64, 0.25]).collect();
        m.extra_uvs = (0..8).map(|i| [1., 0.5 * i as f64]).collect();
        m.skin_joints = (0..8).map(|i| [i, 1, 2, 3]).collect();
        m.skin_weights = (0..8)
            .map(|i| [i as f32 * 0.05, 0.2, 0.3, 0.5 - i as f32 * 0.05])
            .collect();
        m.source_normals = true;
        let assignment = [2, 0, 2, 1, 1, 0, 2, 1, 0, 99];
        let parts = m.split_by_part(&assignment, 4);
        assert!(parts[3].positions.is_empty());
        let mut indices = [0; 4];
        for (i, tri) in m.indices.iter().enumerate() {
            let id = assignment.get(i).copied().unwrap_or(0) as usize;
            let Some(p) = parts.get(id) else { continue };
            assert!(p.source_normals);
            assert_eq!(p.smooth_angle_deg, m.smooth_angle_deg);
            let local = p.indices[indices[id]];
            indices[id] += 1;
            for (&v, k) in tri.iter().zip(local) {
                let (v, k) = (v as usize, k as usize);
                assert_eq!(p.positions[k], m.positions[v]);
                assert_eq!(p.normals[k], m.normals[v]);
                assert_eq!(p.uvs[k], m.uvs[v]);
                assert_eq!(p.extra_uvs[k], m.extra_uvs[v]);
                assert_eq!(p.skin_joints[k], m.skin_joints[v]);
                assert_eq!(p.skin_weights[k], m.skin_weights[v]);
            }
        }
        assert_eq!(parts[2].indices[0], [0, 1, 2]);
        assert_eq!(parts.iter().map(|p| p.indices.len()).collect::<Vec<_>>(), indices);
    }

    #[test]
    fn smooth_fans_use_corner_angles_skip_bad_faces_and_leave_boundaries_sharp() {
        let mesh = TriMesh {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 100., 0.],
                [0., 0., 1.],
                [-1., 0., 0.],
                [0., -1., 0.],
            ],
            indices: vec![[0, 1, 2], [1, 0, 3], [0, 4, 5], [0, 0, 1], [1, 0, 99]],
            smooth_angle_deg: 180.,
            ..Default::default()
        };
        let n = mesh.corner_normals();
        let expected = Vec3::new(0., 1., 1.).normalized();
        // The two corners have equal angles despite a 100:1 area ratio.
        assert!((Vec3::from_array(n[0][0]) - expected).length() < 1e-12);
        assert_eq!(n[0][0], n[1][1]);
        assert_eq!(n[2][0], [0., 0., 1.]);
        assert_eq!(n[3], [[0.; 3]; 3]);
        assert_eq!(n[4], [[0.; 3]; 3]);
    }

    #[test]
    fn split_reuses_late_normal_variants_in_first_use_order() {
        let mut mesh = TriMesh::default();
        mesh.positions.extend([[0., 0., 0.], [1., 0., 0.]]);
        for k in 0..24u32 {
            mesh.positions.push([0., 1., (k as f64 - 12.) / 12.]);
            mesh.indices.push([0, 1, k + 2]);
        }
        mesh.indices.extend_from_within(..);
        let (out, src) = mesh.with_split_corner_normals();
        assert_eq!(out.positions.len(), 72);
        assert_eq!(&out.indices[..24], &out.indices[24..]);
        assert_eq!(src, mesh.indices[..24].iter().flatten().copied().collect::<Vec<_>>());
        for (tri, n) in out.indices.iter().zip(mesh.corner_normals()) {
            for (&v, expected) in tri.iter().zip(n) {
                assert_eq!(out.normals[v as usize], expected);
            }
        }
    }

    #[test]
    fn flat_and_angle_split_cube_like_blender() {
        let mut m = cube();
        for angle in [0.0, 30.0, 89.0] {
            m.smooth_angle_deg = angle;
            let (s, src) = m.with_split_corner_normals();
            assert_eq!(s.positions.len(), 24, "angle {angle}");
            assert_eq!(src.len(), 24);
            for (t, tri) in s.indices.iter().enumerate() {
                let a = Vec3::from_array(s.positions[tri[0] as usize]);
                let g = (Vec3::from_array(s.positions[tri[1] as usize]) - a)
                    .cross(Vec3::from_array(s.positions[tri[2] as usize]) - a)
                    .normalized();
                for &v in tri {
                    assert!(
                        (Vec3::from_array(s.normals[v as usize]).dot(g) - 1.0).abs() < 1e-9,
                        "tri {t}"
                    );
                }
            }
        }
        // Above the 90 degree dihedral every edge is smooth: one normal per vertex.
        m.smooth_angle_deg = 180.0;
        let (s, _) = m.with_split_corner_normals();
        assert_eq!(s.positions.len(), 8);
        let n = Vec3::from_array(s.normals[6]);
        assert!((n - Vec3::new(1., 1., 1.).normalized()).length() < 1e-9);
    }
}
