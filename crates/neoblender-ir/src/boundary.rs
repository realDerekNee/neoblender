//! Closed, oriented transport boundaries. The triangles are serialized, the
//! acceleration structure is always rebuilt locally from validated geometry.
use crate::TriMesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

type V = [f32; 3];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Geometry")]
pub struct Boundary {
    pub positions: Vec<V>,
    pub indices: Vec<[u32; 3]>,
    #[serde(skip)]
    rows: Vec<[f32; 4]>,
}
#[derive(Deserialize)]
struct Geometry {
    positions: Vec<V>,
    indices: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Pair")]
pub struct Interfaces {
    pub shell: Boundary,
    pub liquid: Boundary,
}

#[derive(Deserialize)]
struct Pair {
    shell: Boundary,
    liquid: Boundary,
}
impl TryFrom<Pair> for Interfaces {
    type Error = String;
    fn try_from(v: Pair) -> Result<Self, String> {
        Self::new(v.shell, v.liquid)
    }
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn project(v: [f32; 4]) -> V {
    [v[0], v[1], v[2]]
}
fn axis(d: V) -> usize {
    let a = d.map(f32::abs);
    let k = if a[0] > a[1] { 0 } else { 1 };
    if a[k] > a[2] {
        k
    } else {
        2
    }
}
fn emit(rows: &mut Vec<[f32; 4]>, pts: &[V], tri: &mut [[u32; 3]]) {
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for &p in tri.iter().flatten() {
        for i in 0..3 {
            low[i] = low[i].min(pts[p as usize][i]);
            high[i] = high[i].max(pts[p as usize][i]);
        }
    }
    let head = rows.len();
    rows.push([low[0], low[1], low[2], 0.]);
    rows.push([high[0], high[1], high[2], 0.]);
    if tri.len() <= 4 {
        rows[head + 1][3] = tri.len() as f32;
        for &p in tri.iter().flatten() {
            let [x, y, z] = pts[p as usize];
            rows.push([x, y, z, 0.]);
        }
    } else {
        let k = axis(sub(high, low));
        let center = |ids: &[u32; 3]| ids.iter().map(|&id| pts[id as usize][k]).sum::<f32>();
        let middle = tri.len() / 2;
        tri.select_nth_unstable_by(middle, |a, b| center(a).total_cmp(&center(b)));
        let (a, b) = tri.split_at_mut(middle);
        emit(rows, pts, a);
        emit(rows, pts, b);
    }
    // Relative escape offsets keep both CPU and Metal traversals stackless.
    rows[head][3] = (rows.len() - head) as f32;
}
impl TryFrom<Geometry> for Boundary {
    type Error = String;
    fn try_from(mut g: Geometry) -> Result<Self, String> {
        if g.indices.is_empty()
            || g.positions.iter().flatten().any(|x| !x.is_finite())
            || g.indices.iter().flatten().any(|&i| i as usize >= g.positions.len())
        {
            return Err("invalid volume mesh data".into());
        }
        let mut edges = HashMap::new();
        let mut adjacency = vec![Vec::new(); g.indices.len()];
        let mut volumes = Vec::new();
        for (i, &ids) in g.indices.iter().enumerate() {
            let [a, b, c] = ids.map(|j| crate::Vec3::from_array(g.positions[j as usize].map(f64::from)));
            let cross = (b - a).cross(c - a);
            if cross.dot(cross) == 0. {
                return Err("degenerate volume boundary".into());
            }
            volumes.push(a.dot(cross));
            for j in 0..3 {
                let (s, e) = (ids[j], ids[(j + 1) % 3]);
                let record = edges.entry((s.min(e), s.max(e))).or_insert((i, s < e, 0u8));
                if record.2 > 1 || (record.2 == 1 && record.1 == (s < e)) {
                    return Err("volume boundary must be consistently oriented and manifold".into());
                }
                if record.2 == 1 {
                    adjacency[i].push(record.0);
                    adjacency[record.0].push(i);
                }
                record.2 += 1;
            }
        }
        if edges.values().any(|v| v.2 != 2) {
            return Err("volume boundary must be watertight".into());
        }
        // Normalize disconnected shells independently. Reflections can flip winding.
        let mut seen = vec![false; g.indices.len()];
        for start in 0..seen.len() {
            if seen[start] {
                continue;
            }
            let mut block = vec![start];
            seen[start] = true;
            let mut k = 0;
            let mut sum = 0.;
            while k < block.len() {
                let i = block[k];
                sum += volumes[i];
                k += 1;
                for &j in &adjacency[i] {
                    if !seen[j] {
                        seen[j] = true;
                        block.push(j);
                    }
                }
            }
            if !sum.is_finite() || sum == 0. {
                return Err("volume boundary has zero signed volume".into());
            }
            if sum < 0. {
                for j in block {
                    g.indices[j].swap(1, 2);
                }
            }
        }
        let mut rows = Vec::new();
        emit(&mut rows, &g.positions, &mut g.indices.clone());
        if rows.len() > 1 << 24 {
            return Err("volume BVH exceeds exact Metal offset range".into());
        }
        Ok(Self {
            positions: g.positions,
            indices: g.indices,
            rows,
        })
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Crossings {
    pub distance: f32,
    pub next: f32,
    pub inside: bool,
}
impl Boundary {
    pub fn new(mut mesh: TriMesh) -> Result<Self, String> {
        if mesh
            .indices
            .iter()
            .flatten()
            .any(|&i| i as usize >= mesh.positions.len())
            || mesh.positions.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid volume mesh data".into());
        }
        mesh.weld(1.0e-7);
        Geometry {
            positions: mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect(),
            indices: mesh.indices,
        }
        .try_into()
    }
    /// Separate a null interface from a coincident visible surface. Both
    /// backends receive the same displaced vertices. Area weighting biases
    /// toward large caps, so accumulate unit normals with corner angles.
    pub fn offset(&self, relative: f64) -> Result<Self, String> {
        use crate::Vec3;
        let mut normals = vec![Vec3::from_array([0.; 3]); self.positions.len()];
        let vertices: Vec<_> = self
            .positions
            .iter()
            .map(|p| Vec3::from_array(p.map(f64::from)))
            .collect();
        for &t in &self.indices {
            let v = t.map(|i| vertices[i as usize]);
            for i in 0..3 {
                let a = v[(i + 1) % 3] - v[i];
                let b = v[(i + 2) % 3] - v[i];
                let cross = a.cross(b);
                let k = t[i] as usize;
                normals[k] = normals[k] + cross.normalized() * cross.length().atan2(a.dot(b));
            }
        }
        let dist = relative * f64::from(self.bounds().1.into_iter().fold(0f32, f32::max));
        let positions = vertices
            .into_iter()
            .zip(normals)
            .map(|(v, n)| (v + n.normalized() * dist).to_array().map(|x| x as f32))
            .collect();
        Geometry {
            positions,
            indices: self.indices.clone(),
        }
        .try_into()
    }
    pub fn rows(&self) -> &[[f32; 4]] {
        &self.rows
    }
    pub fn bounds(&self) -> (V, V) {
        let (a, b) = (self.rows[0], self.rows[1]);
        (
            std::array::from_fn(|i| (a[i] + b[i]) * 0.5),
            std::array::from_fn(|i| b[i] - a[i]),
        )
    }
    pub fn contains(&self, p: V) -> bool {
        if (0..3).any(|i| p[i] < self.rows[0][i] || p[i] > self.rows[1][i]) {
            return false;
        }
        self.crossings(p, [1., 0.321_17, 0.163_49], 0., f32::INFINITY).inside
    }
    /// Integral over \[after,end\]. An outward crossing adds its clipped
    /// distance, an inward crossing subtracts it. Hits beyond end determine
    /// the initial winding, including rays which start and end inside.
    pub fn crossings(&self, o: V, d: V, after: f32, end: f32) -> Crossings {
        let k = axis(d);
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        let flatten = |p: [f32; 4]| {
            let v = sub(project(p), o);
            let z = v[k] / d[k];
            [v[i] - d[i] * z, v[j] - d[j] * z, z]
        };
        let mut ptr = 0;
        let mut sum = 0.;
        let mut winding = 0;
        let mut next = f32::INFINITY;
        while ptr < self.rows.len() {
            let lo = self.rows[ptr];
            let hi = self.rows[ptr + 1];
            let mut a = after;
            let mut b = f32::INFINITY;
            for m in 0..3 {
                if d[m] == 0. {
                    if o[m] < lo[m] || o[m] > hi[m] {
                        b = -1.;
                    }
                } else {
                    let x = (lo[m] - o[m]) / d[m];
                    let y = (hi[m] - o[m]) / d[m];
                    a = a.max(x.min(y));
                    b = b.min(x.max(y));
                }
            }
            if b < a {
                ptr += lo[3] as usize;
                continue;
            }
            ptr += 2;
            for _ in 0..hi[3] as usize {
                let [x, y, z] = [0, 1, 2].map(|m| flatten(self.rows[ptr + m]));
                ptr += 3;
                // Half-open projected edges: a ray on a shared diagonal counts once.
                let edge = |a: V, b: V| a[0] * b[1] - a[1] * b[0];
                let u = edge(y, z);
                let v = edge(z, x);
                let w = edge(x, y);
                let det = u + v + w;
                if det == 0. {
                    continue;
                }
                let positive = det > 0.;
                let accept = |a: V, b: V, f: f32| {
                    if f == 0. {
                        (a[1] < b[1] || (a[1] == b[1] && a[0] > b[0])) == positive
                    } else {
                        (f > 0.) == positive
                    }
                };
                if !accept(y, z, u) || !accept(z, x, v) || !accept(x, y, w) {
                    continue;
                }
                let t = (u * x[2] + v * y[2] + w * z[2]) / det;
                if t > after {
                    let s = if positive == (d[k] > 0.) { 1 } else { -1 };
                    winding += s;
                    sum += s as f32 * (t.min(end) - after);
                    next = next.min(t);
                }
            }
        }
        Crossings {
            distance: sum.max(0.).min(end - after),
            next,
            inside: winding > 0,
        }
    }
}
impl Interfaces {
    pub fn new(shell: Boundary, liquid: Boundary) -> Result<Self, String> {
        if shell != liquid {
            // Also check shell edges against liquid faces. Checking liquid
            // vertices alone misses a concave spike through a broad face.
            for (a, b, contained) in [(&liquid, &shell, true), (&shell, &liquid, false)] {
                for tri in &a.indices {
                    for i in 0..3 {
                        let (u, v) = (tri[i], tri[(i + 1) % 3]);
                        if u > v {
                            continue;
                        }
                        let start = a.positions[u as usize];
                        let end = a.positions[v as usize];
                        let hit = b.crossings(start, sub(end, start), 0., 1.);
                        if hit.inside != contained || hit.next <= 1. {
                            return Err("liquid mesh crosses the containing shell".into());
                        }
                    }
                }
            }
        }
        Ok(Self { shell, liquid })
    }
}
