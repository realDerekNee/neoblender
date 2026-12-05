use neoblender_ir::{TriMesh, Vec3};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq)]
pub enum Selector {
    All,
    Top,
    Bottom,
    Sides,
    Vertical,
    Horizontal,
    TopRim,
    BottomRim,
    OuterRim,
    Sharp(f64),
    Near { center: [f64; 3], radius: f64 },
    FaceNormal { dir: [f64; 3], tol_deg: f64 },
}

impl Selector {
    pub fn from_name(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "all" => Self::All,
            "top" => Self::Top,
            "bottom" | "bot" => Self::Bottom,
            "sides" | "side" => Self::Sides,
            "vertical" | "vert" => Self::Vertical,
            "horizontal" | "horiz" => Self::Horizontal,
            "top_rim" => Self::TopRim,
            "bottom_rim" | "bot_rim" => Self::BottomRim,
            "outer_rim" | "rim" => Self::OuterRim,
            "sharp" => Self::Sharp(30.0),
            _ => Self::All,
        }
    }
}

/// Build canonical vertex mapping so vertices at the same 3D coordinate share topological identity.
pub fn canonical_vertices(mesh: &TriMesh) -> (Vec<u32>, Vec<Vec3>) {
    let inv = 1e6;
    let mut map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut canon_pos: Vec<Vec3> = Vec::new();
    let mut remap = Vec::with_capacity(mesh.positions.len());
    for &p in &mesh.positions {
        let key = (
            (p[0] * inv).round() as i64,
            (p[1] * inv).round() as i64,
            (p[2] * inv).round() as i64,
        );
        let id = *map.entry(key).or_insert_with(|| {
            let idx = canon_pos.len() as u32;
            canon_pos.push(Vec3::from_array(p));
            idx
        });
        remap.push(id);
    }
    (remap, canon_pos)
}

/// Select triangle indices matching the semantic selector.
pub fn select_faces(mesh: &TriMesh, sel: &Selector) -> BTreeSet<usize> {
    let aabb = mesh.aabb();
    let z_tol = aabb.size().z.max(1e-3) * 0.02;
    let mut out = BTreeSet::new();

    for (ti, &[ia, ib, ic]) in mesh.indices.iter().enumerate() {
        let a = Vec3::from_array(mesh.positions[ia as usize]);
        let b = Vec3::from_array(mesh.positions[ib as usize]);
        let c = Vec3::from_array(mesh.positions[ic as usize]);
        let n = (b - a).cross(c - a).normalized();
        let center = (a + b + c) / 3.0;

        let matched = match sel {
            Selector::All | Selector::Sharp(_) => true,
            Selector::Top => {
                n.z > 0.7 && (center.z - aabb.max.z).abs() <= z_tol.max(1e-4)
                    || n.z > 0.85 && center.z > aabb.center().z
            }
            Selector::Bottom => {
                n.z < -0.7 && (center.z - aabb.min.z).abs() <= z_tol.max(1e-4)
                    || n.z < -0.85 && center.z < aabb.center().z
            }
            Selector::Sides => n.z.abs() < 0.5,
            Selector::Vertical => n.z.abs() < 0.3,
            Selector::Horizontal => n.z.abs() > 0.7,
            Selector::TopRim => (center.z - aabb.max.z).abs() <= z_tol * 2.0,
            Selector::BottomRim => (center.z - aabb.min.z).abs() <= z_tol * 2.0,
            Selector::OuterRim => {
                let dxy = (center.x - aabb.center().x).hypot(center.y - aabb.center().y);
                let max_r = (aabb.size().x * 0.5).hypot(aabb.size().y * 0.5);
                dxy > max_r * 0.65
            }
            Selector::Near { center: sc, radius } => (center - Vec3::from_array(*sc)).length() <= *radius,
            Selector::FaceNormal { dir, tol_deg } => {
                let d = Vec3::from_array(*dir).normalized();
                n.dot(d) >= tol_deg.to_radians().cos()
            }
        };
        if matched {
            out.insert(ti);
        }
    }
    out
}

/// Select canonical undirected edges `(min_v, max_v)` matching the semantic selector.
pub fn select_edges(mesh: &TriMesh, sel: &Selector) -> BTreeSet<(u32, u32)> {
    let (remap, canon_pos) = canonical_vertices(mesh);
    let aabb = mesh.aabb();
    let z_tol = aabb.size().z.max(1e-3) * 0.03;

    // Map each undirected canonical edge to adjacent triangle normals
    let mut edge_tris: BTreeMap<(u32, u32), Vec<Vec3>> = BTreeMap::new();
    for &[ia, ib, ic] in &mesh.indices {
        let a = Vec3::from_array(mesh.positions[ia as usize]);
        let b = Vec3::from_array(mesh.positions[ib as usize]);
        let c = Vec3::from_array(mesh.positions[ic as usize]);
        let n = (b - a).cross(c - a).normalized();
        let ca = remap[ia as usize];
        let cb = remap[ib as usize];
        let cc = remap[ic as usize];
        for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
            if u == v {
                continue;
            }
            let e = if u < v { (u, v) } else { (v, u) };
            edge_tris.entry(e).or_default().push(n);
        }
    }

    let mut out = BTreeSet::new();
    for (&(u, v), normals) in &edge_tris {
        if normals.len() < 2 {
            continue;
        }
        // Dihedral angle between adjacent faces (skip flat interior diagonal edges!)
        let mut max_angle_deg: f64 = 0.0;
        for i in 0..normals.len() {
            for j in (i + 1)..normals.len() {
                let ang = normals[i].dot(normals[j]).clamp(-1.0, 1.0).acos().to_degrees();
                max_angle_deg = max_angle_deg.max(ang);
            }
        }
        if max_angle_deg < 10.0 {
            continue; // Coplanar triangle diagonal, never a geometric feature edge
        }

        let pu = canon_pos[u as usize];
        let pv = canon_pos[v as usize];
        let dir = (pv - pu).normalized();
        let mid = (pu + pv) * 0.5;

        let matched = match sel {
            Selector::All => max_angle_deg >= 20.0,
            Selector::Sharp(thresh) => max_angle_deg >= *thresh,
            Selector::Vertical => dir.z.abs() > 0.85,
            Selector::Horizontal => dir.z.abs() < 0.2,
            Selector::Top | Selector::TopRim => {
                (pu.z - aabb.max.z).abs() <= z_tol && (pv.z - aabb.max.z).abs() <= z_tol
            }
            Selector::Bottom | Selector::BottomRim => {
                (pu.z - aabb.min.z).abs() <= z_tol && (pv.z - aabb.min.z).abs() <= z_tol
            }
            Selector::Sides => dir.z.abs() > 0.5,
            Selector::OuterRim => {
                let r = (mid.x - aabb.center().x).hypot(mid.y - aabb.center().y);
                let max_r = (aabb.size().x * 0.5).max(aabb.size().y * 0.5);
                r >= max_r * 0.75
            }
            Selector::Near { center, radius } => (mid - Vec3::from_array(*center)).length() <= *radius,
            Selector::FaceNormal { dir: fdir, tol_deg } => {
                let d = Vec3::from_array(*fdir).normalized();
                let c = tol_deg.to_radians().cos();
                normals.iter().any(|n| n.dot(d) >= c)
            }
        };
        if matched {
            out.insert((u, v));
        }
    }
    out
}
