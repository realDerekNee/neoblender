//! Export checks for a whole scene: `neoblender check` and MCP `nb_observe` mode `check`.
//!
//! The three profiles (general / game / print) and the list of checks follow the `check` tool of
//! rust-blender-mcp (Apache-2.0, Copyright EL4CTEO). This is a reimplementation on NeoBlender's own `TriMesh`
//! and `MeshBvh`; no code was copied. Differences: flipped triangles are counted per edge-connected shell (not
//! per edge), inside-out is decided per closed shell so the cavity of a hollow part is not an error, and the
//! print profile estimates wall thickness. Meshes are triangle meshes, so there is no n-gon check.
//!
//! Positions are welded at 1e-6 (as in `TriMesh::topology_stats`) before the edge analysis, so boundary and
//! non-manifold counts agree with lint, except that triangles collapsed by the weld are left out here (lint
//! counts their edges, which can show up as non-manifold).

use crate::bvh::MeshBvh;
use crate::kinematics::evaluate_frame;
use neoblender_ir::{
    Aabb, CheckProfile, CheckReport, Mat4, MeshAnalysis, ObjectCheck, Ray, Scene, TriMesh, UvStats, Vec3, WallThickness,
};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};

/// Default per-object triangle budget of the game profile.
pub const GAME_TRI_BUDGET: usize = 100_000;
/// The print profile warns about walls thinner than this (two 0.4 mm FDM perimeters).
pub const MIN_WALL_MM: f64 = 0.8;
/// Rays cast per object for the wall-thickness estimate.
const WALL_SAMPLES: usize = 20_000;
/// Position quantisation (1 / weld distance), as in `TriMesh::topology_stats`.
const WELD_INV: f64 = 1e6;
const NO_NEIGHBOUR: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, Default)]
pub struct CheckOptions {
    pub profile: CheckProfile,
    /// Per-object triangle budget; `None` = the profile's default (game: [`GAME_TRI_BUDGET`], others: none).
    pub tri_budget: Option<usize>,
    /// Frame to evaluate transforms at (default: timeline start).
    pub frame: Option<f64>,
}

/// One edge-connected (through manifold edges) shell found by the orientation pass.
struct OrientShell {
    count: [usize; 2],
    /// Signed volume with every triangle turned to the winding of parity 0.
    volume0: f64,
    closed: bool,
    conflict: bool,
}

/// Topology, orientation, duplicates and UV statistics of one mesh in its own space.
pub fn analyze_mesh(mesh: &TriMesh) -> MeshAnalysis {
    let n_v = mesh.positions.len();
    let n_t = mesh.indices.len();
    let mut a = MeshAnalysis {
        triangles: n_t,
        vertices: n_v,
        ..Default::default()
    };
    let pos = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
    let valid: Vec<bool> = mesh
        .indices
        .iter()
        .map(|t| t.iter().all(|&i| (i as usize) < n_v))
        .collect();

    // Weld: canonical id per vertex = rank of its quantised position.
    let keys: Vec<[i64; 3]> = mesh
        .positions
        .par_iter()
        .map(|p| p.map(|x| (x * WELD_INV).round() as i64))
        .collect();
    let mut order: Vec<u32> = (0..n_v as u32).collect();
    order.par_sort_unstable_by_key(|&i| keys[i as usize]);
    let mut canon = vec![0u32; n_v];
    let mut n_canon = 0u32;
    for (k, &i) in order.iter().enumerate() {
        if k == 0 || keys[i as usize] != keys[order[k - 1] as usize] {
            n_canon += 1;
        }
        canon[i as usize] = n_canon - 1;
    }
    let tri_c: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .zip(&valid)
        .map(|(t, &ok)| if ok { t.map(|i| canon[i as usize]) } else { [0, 0, 0] })
        .collect();

    // Per triangle: doubled area, signed tetrahedron volume, collapsed by the weld.
    let per_tri: Vec<(f64, f64, bool)> = (0..n_t)
        .into_par_iter()
        .map(|t| {
            if !valid[t] {
                return (0.0, 0.0, true);
            }
            let [p0, p1, p2] = mesh.indices[t].map(pos);
            let c = tri_c[t];
            (
                (p1 - p0).cross(p2 - p0).length(),
                p0.dot(p1.cross(p2)) / 6.0,
                c[0] == c[1] || c[1] == c[2] || c[2] == c[0],
            )
        })
        .collect();
    let collapsed = |t: usize| per_tri[t].2;
    a.area = per_tri.iter().map(|x| 0.5 * x.0).sum();
    a.signed_volume = per_tri.iter().map(|x| x.1).sum();
    a.degenerate_tris = per_tri.iter().filter(|x| x.0 < 1e-12 || x.2).count();

    // Zero-length edges (shorter than the weld distance), counted once per vertex pair.
    let mut short: Vec<(u32, u32)> = Vec::new();
    for (t, tri) in mesh.indices.iter().enumerate() {
        if !valid[t] {
            continue;
        }
        for k in 0..3 {
            let (i, j) = (tri[k], tri[(k + 1) % 3]);
            if tri_c[t][k] == tri_c[t][(k + 1) % 3] || (pos(i) - pos(j)).length_sq() < 1e-12 {
                short.push((i.min(j), i.max(j)));
            }
        }
    }
    short.sort_unstable();
    short.dedup();
    a.zero_length_edges = short.len();

    // Vertices: loose (unused) and duplicates among the used ones.
    let mut used = vec![false; n_v];
    for (t, tri) in mesh.indices.iter().enumerate() {
        if valid[t] {
            for &i in tri {
                used[i as usize] = true;
            }
        }
    }
    a.loose_verts = used.iter().filter(|u| !**u).count();
    if a.loose_verts > 0 {
        let mut surface = Aabb::EMPTY;
        for (p, _) in mesh.positions.iter().zip(&used).filter(|(_, u)| **u) {
            surface.expand_point(Vec3::from_array(*p));
        }
        let tol = if surface.is_valid() {
            surface.diagonal() * 1e-9
        } else {
            0.0
        };
        a.loose_verts_outside = mesh
            .positions
            .iter()
            .zip(&used)
            .filter(|(p, u)| {
                !**u && (!surface.is_valid()
                    || (0..3).any(|k| p[k] < surface.min.axis(k) - tol || p[k] > surface.max.axis(k) + tol))
            })
            .count();
    }
    let mut canon_used = vec![false; n_canon as usize];
    let mut used_count = 0usize;
    for v in 0..n_v {
        if used[v] {
            used_count += 1;
            canon_used[canon[v] as usize] = true;
        }
    }
    a.duplicate_verts = used_count - canon_used.iter().filter(|u| **u).count();

    // Edges: sort (canonical edge, triangle * 4 + slot) and walk runs of equal edges.
    let mut edges: Vec<(u64, u32)> = Vec::with_capacity(n_t * 3);
    for (t, c) in tri_c.iter().enumerate() {
        if collapsed(t) {
            continue;
        }
        for k in 0..3 {
            let (u, v) = (c[k], c[(k + 1) % 3]);
            edges.push((
                ((u.min(v) as u64) << 32) | u.max(v) as u64,
                ((t as u32) << 2) | k as u32,
            ));
        }
    }
    edges.par_sort_unstable();
    let forward = |code: u32| {
        let (t, k) = ((code >> 2) as usize, (code & 3) as usize);
        tri_c[t][k] < tri_c[t][(k + 1) % 3]
    };
    // Neighbour across each slot: (triangle << 1) | (both run the same way along the edge).
    let mut adj = vec![[NO_NEIGHBOUR; 3]; n_t];
    let mut open = vec![false; n_t];
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == edges[i].0 {
            j += 1;
        }
        match j - i {
            1 => {
                a.boundary_edges += 1;
                open[(edges[i].1 >> 2) as usize] = true;
            }
            2 => {
                let (c1, c2) = (edges[i].1, edges[i + 1].1);
                let same = forward(c1) == forward(c2);
                a.inconsistent_edges += usize::from(same);
                let (t1, t2) = (c1 >> 2, c2 >> 2);
                adj[t1 as usize][(c1 & 3) as usize] = (t2 << 1) | u32::from(same);
                adj[t2 as usize][(c2 & 3) as usize] = (t1 << 1) | u32::from(same);
            }
            _ => {
                a.non_manifold_edges += 1;
                for e in &edges[i..j] {
                    open[(e.1 >> 2) as usize] = true;
                }
            }
        }
        i = j;
    }
    drop(edges);

    // Orientation: give every triangle a parity so that neighbours agree (flip parity across an inconsistent edge).
    let mut parity = vec![u8::MAX; n_t];
    let mut shell_of = vec![u32::MAX; n_t];
    let mut shells: Vec<OrientShell> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for seed in 0..n_t {
        if collapsed(seed) || parity[seed] != u8::MAX {
            continue;
        }
        let id = shells.len() as u32;
        let mut s = OrientShell {
            count: [0, 0],
            volume0: 0.0,
            closed: true,
            conflict: false,
        };
        parity[seed] = 0;
        shell_of[seed] = id;
        stack.push(seed as u32);
        while let Some(t) = stack.pop() {
            let t = t as usize;
            let p = parity[t];
            s.count[p as usize] += 1;
            s.volume0 += if p == 0 { per_tri[t].1 } else { -per_tri[t].1 };
            s.closed &= !open[t];
            for &nb in &adj[t] {
                if nb == NO_NEIGHBOUR {
                    continue;
                }
                let (u, want) = ((nb >> 1) as usize, p ^ (nb & 1) as u8);
                if parity[u] == u8::MAX {
                    parity[u] = want;
                    shell_of[u] = id;
                    stack.push(u as u32);
                } else if parity[u] != want {
                    s.conflict = true;
                }
            }
        }
        shells.push(s);
    }

    // Per shell: the smaller winding side counts as flipped; closed shells whose majority winding encloses
    // negative volume point inward.
    let bb = mesh.aabb();
    let vol_eps = if bb.is_valid() {
        bb.diagonal().powi(3) * 1e-12
    } else {
        0.0
    };
    let mut negative: Vec<u32> = Vec::new();
    let mut closed_ids: Vec<u32> = Vec::new();
    for (id, s) in shells.iter().enumerate() {
        a.flipped_tris += s.count[0].min(s.count[1]);
        if s.conflict {
            a.non_orientable_shells += 1;
            continue;
        }
        if !s.closed {
            continue;
        }
        let volume = if s.count[1] > s.count[0] { -s.volume0 } else { s.volume0 };
        if volume.abs() <= vol_eps {
            continue; // flat closed sheet (double-sided face): no inside
        }
        a.closed_shells += 1;
        closed_ids.push(id as u32);
        if volume < 0.0 {
            negative.push(id as u32);
        }
    }
    a.inverted_shells = negative.len();
    if !negative.is_empty() && closed_ids.len() > 1 {
        a.inverted_shells -= count_cavities(mesh, &negative, &closed_ids, &shell_of);
    }

    // Vertex-connected pieces.
    let mut parent: Vec<u32> = (0..n_canon).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for (t, c) in tri_c.iter().enumerate() {
        if !valid[t] {
            continue;
        }
        for k in 0..2 {
            let (r0, r1) = (find(&mut parent, c[k]), find(&mut parent, c[k + 1]));
            if r0 != r1 {
                parent[r0 as usize] = r1;
            }
        }
    }
    a.shells = (0..n_canon)
        .filter(|&v| canon_used[v as usize] && find(&mut parent, v) == v)
        .count();

    if mesh.uvs.len() == n_v && n_v > 0 {
        a.uv = Some(uv_stats(mesh, &used, &per_tri));
    }
    a
}

/// How many of the `negative` closed shells are cavities: inside an odd number of the other closed shells whose
/// box contains theirs (the inner wall of a hollow part winds inward by design). Decided by ray parity from a
/// triangle centroid, majority of three directions.
fn count_cavities(mesh: &TriMesh, negative: &[u32], closed_ids: &[u32], shell_of: &[u32]) -> usize {
    let mut boxes: HashMap<u32, Aabb> = closed_ids.iter().map(|&id| (id, Aabb::EMPTY)).collect();
    let mut first_tri: HashMap<u32, usize> = HashMap::new();
    for (t, tri) in mesh.indices.iter().enumerate() {
        if let Some(bb) = boxes.get_mut(&shell_of[t]) {
            for &i in tri {
                bb.expand_point(Vec3::from_array(mesh.positions[i as usize]));
            }
            first_tri.entry(shell_of[t]).or_insert(t);
        }
    }
    let tol = mesh.aabb().diagonal() * 1e-9;
    let inside_box = |inner: &Aabb, outer: &Aabb| {
        (0..3).all(|k| inner.min.axis(k) >= outer.min.axis(k) - tol && inner.max.axis(k) <= outer.max.axis(k) + tol)
    };
    let mut bvh: Option<MeshBvh> = None;
    let dirs = [
        Vec3::new(
            0.577_350_269_189_625_8,
            0.707_106_781_186_547_5,
            0.408_248_290_463_863_1,
        ),
        Vec3::new(
            -0.267_261_241_912_424_4,
            0.534_522_483_824_848_8,
            -0.801_783_725_737_273_2,
        ),
        Vec3::new(
            0.801_783_725_737_273_2,
            -0.534_522_483_824_848_8,
            0.267_261_241_912_424_4,
        ),
    ];
    let mut cavities = 0;
    for &id in negative {
        let bb = boxes[&id];
        let containers: BTreeSet<u32> = closed_ids
            .iter()
            .copied()
            .filter(|&o| o != id && inside_box(&bb, &boxes[&o]))
            .collect();
        if containers.is_empty() {
            continue;
        }
        let bvh = bvh.get_or_insert_with(|| MeshBvh::build(mesh));
        let t0 = first_tri[&id];
        let c = mesh.indices[t0]
            .map(|i| Vec3::from_array(mesh.positions[i as usize]))
            .into_iter()
            .fold(Vec3::ZERO, |s, p| s + p / 3.0);
        let odd_votes = dirs
            .iter()
            .filter(|&&d| {
                let mut hits: Vec<(u32, f64)> = Vec::new();
                bvh.ray_hits_all(mesh, &Ray::new(c, d), 0.0, |t, at| {
                    if containers.contains(&shell_of[t]) {
                        hits.push((shell_of[t], at));
                    }
                });
                // A ray through an edge shared by two triangles hits both at the same distance: count it once.
                hits.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)));
                hits.dedup_by(|x, y| x.0 == y.0 && (x.1 - y.1).abs() <= tol.max(1e-12));
                hits.len() % 2 == 1
            })
            .count();
        if odd_votes >= 2 {
            cavities += 1;
        }
    }
    cavities
}

fn uv_stats(mesh: &TriMesh, used: &[bool], per_tri: &[(f64, f64, bool)]) -> UvStats {
    let mut s = UvStats {
        min: [f64::INFINITY; 2],
        max: [f64::NEG_INFINITY; 2],
        ..Default::default()
    };
    for (uv, _) in mesh.uvs.iter().zip(used).filter(|(_, u)| **u) {
        for k in 0..2 {
            s.min[k] = s.min[k].min(uv[k]);
            s.max[k] = s.max[k].max(uv[k]);
        }
        if uv.iter().any(|&x| !(-1e-4..=1.0 + 1e-4).contains(&x)) {
            s.outside_unit += 1;
        }
    }
    s.zero_area_tris = mesh
        .indices
        .par_iter()
        .enumerate()
        .filter(|&(t, tri)| {
            if per_tri[t].0 < 1e-12 || per_tri[t].2 {
                return false; // already degenerate in 3D
            }
            let [a, b, c] = tri.map(|i| mesh.uvs[i as usize]);
            let (e1, e2) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]);
            let e3 = [c[0] - b[0], c[1] - b[1]];
            let longest = [e1, e2, e3]
                .iter()
                .map(|e| e[0] * e[0] + e[1] * e[1])
                .fold(0.0, f64::max);
            (e1[0] * e2[1] - e1[1] * e2[0]).abs() <= 1e-6 * longest
        })
        .count();
    if !s.min[0].is_finite() {
        s.min = [0.0; 2];
        s.max = [0.0; 2];
    }
    s
}

/// Wall thickness of a closed, outward-wound mesh: from triangle centroids, cast a ray along `-normal` and take the
/// distance to the surface it leaves the material through. `min` over the samples and the area-weighted 5th
/// percentile. Samples whose first hit faces the ray (overlapping shells, internal faces) are skipped. Walls that
/// are not parallel read thicker than they are at their thinnest point; it is an estimate, not a sphere fit.
pub fn wall_thickness(mesh: &TriMesh) -> Option<(f64, f64, usize)> {
    let bb = mesh.aabb();
    let diag = bb.diagonal();
    if !(diag > 0.0) || mesh.indices.is_empty() {
        return None;
    }
    let bvh = MeshBvh::build(mesh);
    let min_cross = (diag * 1e-6).powi(2);
    let step = mesh.indices.len().div_ceil(WALL_SAMPLES);
    let picks: Vec<usize> = (0..mesh.indices.len()).step_by(step).collect();
    let mut samples: Vec<(f64, f64)> = picks
        .par_iter()
        .filter_map(|&t| {
            let [a, b, c] = mesh.indices[t].map(|i| Vec3::from_array(mesh.positions[i as usize]));
            let n = (b - a).cross(c - a);
            let len = n.length();
            if len <= min_cross {
                return None;
            }
            let ray = Ray::new((a + b + c) / 3.0, -(n / len));
            let hit = bvh.raycast(mesh, &ray, diag * 1e-7, f64::INFINITY)?;
            (hit.normal.dot(ray.dir) > 0.0).then_some((hit.t, 0.5 * len))
        })
        .collect();
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|x, y| x.0.total_cmp(&y.0));
    let total: f64 = samples.iter().map(|s| s.1).sum();
    let mut acc = 0.0;
    let p5 = samples
        .iter()
        .find(|s| {
            acc += s.1;
            acc >= 0.05 * total
        })
        .map_or(samples[samples.len() - 1].0, |s| s.0);
    Some((samples[0].0, p5, samples.len()))
}

fn linear_part(m: &Mat4) -> Mat4 {
    let mut l = *m;
    l.cols[3] = [0.0, 0.0, 0.0, 1.0];
    l
}

/// Check every visible mesh object of the scene for the given profile.
pub fn check_scene(scene: &Scene, opts: &CheckOptions) -> CheckReport {
    let frame = opts.frame.unwrap_or(scene.timeline.start_frame as f64);
    let ev = evaluate_frame(scene, frame);
    let profile = opts.profile;
    let (game, print) = (profile == CheckProfile::Game, profile == CheckProfile::Print);
    let budget = opts.tri_budget.or(game.then_some(GAME_TRI_BUDGET));
    let to_mm = scene.units.to_meters_scale() * 1000.0;

    let objects: Vec<_> = scene
        .objects
        .values()
        .filter(|o| o.visible && scene.meshes.contains_key(&o.mesh_id))
        .collect();
    // Instances share a mesh: analyse each mesh once.
    let mesh_ids: BTreeSet<&str> = objects.iter().map(|o| o.mesh_id.as_str()).collect();
    let analyses: HashMap<&str, MeshAnalysis> = mesh_ids
        .par_iter()
        .map(|&id| (id, analyze_mesh(&scene.meshes[id])))
        .collect();

    // Wall thickness depends on the mesh and the metric of the object's linear transform only.
    let mut wall_cache: HashMap<(String, [i64; 6]), Option<(f64, f64, usize)>> = HashMap::new();

    let mut report = CheckReport {
        profile,
        units: scene.units,
        tri_budget: budget,
        frame,
        objects: Vec::new(),
        total_tris: 0,
        errors: 0,
        warnings: 0,
    };
    for obj in objects {
        let mesh = &scene.meshes[&obj.mesh_id];
        let an = analyses[obj.mesh_id.as_str()].clone();
        let world = ev
            .object_world
            .get(&obj.id)
            .copied()
            .unwrap_or_else(|| obj.transform.to_mat4());
        let cols = [0, 1, 2].map(|k| Vec3::new(world.cols[k][0], world.cols[k][1], world.cols[k][2]));
        let det = cols[0].dot(cols[1].cross(cols[2]));
        let mut scale = cols.map(|c| c.length());
        if det < 0.0 {
            scale[0] = -scale[0];
        }
        let bb = ev
            .object_aabb
            .get(&obj.id)
            .copied()
            .unwrap_or_else(|| mesh.aabb().transform(&world));
        let size = if bb.is_valid() { bb.size().to_array() } else { [0.0; 3] };
        let volume = an.signed_volume.abs() * det.abs();

        let (mut err, mut warn, mut info) = (Vec::new(), Vec::new(), Vec::new());
        // NeoBlender (TriMesh::transform), glTF and the 3MF exporter reverse the winding under a mirroring
        // transform, so a negative determinant keeps an outward mesh outward: the mesh's own sign decides.
        if an.inside_out() {
            err.push("inside-out: normals point inward (flip the mesh)".to_string());
        } else if an.inverted_shells > 0 {
            err.push(format!(
                "{} of {} closed shells inside-out",
                an.inverted_shells, an.closed_shells
            ));
        }
        if an.flipped_tris > 0 {
            err.push(format!(
                "{} flipped tris (winding disagrees across {} edges)",
                an.flipped_tris, an.inconsistent_edges
            ));
        }
        let mut topo = Vec::new();
        if an.boundary_edges > 0 && !game {
            topo.push(format!("open: {} boundary edges", an.boundary_edges));
        }
        if an.non_manifold_edges > 0 {
            topo.push(format!("{} non-manifold edges", an.non_manifold_edges));
        }
        if an.non_orientable_shells > 0 {
            topo.push(format!("{} non-orientable shells", an.non_orientable_shells));
        }
        if print {
            err.extend(topo);
        } else {
            warn.extend(topo);
        }
        if an.degenerate_tris > 0 {
            warn.push(format!(
                "{} degenerate tris ({} zero-length edges)",
                an.degenerate_tris, an.zero_length_edges
            ));
        } else if an.zero_length_edges > 0 {
            warn.push(format!("{} zero-length edges", an.zero_length_edges));
        }
        if an.duplicate_verts > 0 {
            warn.push(format!(
                "{} duplicate vertices (same position, not welded: smooth shading breaks there)",
                an.duplicate_verts
            ));
        }
        if an.loose_verts_outside > 0 {
            warn.push(format!(
                "{} loose vertices (no triangle) outside the surface: they move the bounds",
                an.loose_verts_outside
            ));
        }
        if let Some(b) = budget.filter(|&b| an.triangles > b) {
            warn.push(format!("{} tris > budget {b}", an.triangles));
        }
        if game {
            // UVs only matter under an image texture (procedural textures are not exported).
            let textured = scene
                .materials
                .get(&obj.material_id)
                .and_then(|m| m.maps.as_ref())
                .is_some_and(|m| {
                    [
                        &m.base_color,
                        &m.roughness,
                        &m.metallic,
                        &m.emissive,
                        &m.alpha,
                        &m.normal,
                        &m.ao,
                    ]
                    .iter()
                    .any(|x| x.is_some())
                });
            match &an.uv {
                None => warn.push("no UVs".to_string()),
                Some(uv) if textured && uv.zero_area_tris > 0 => warn.push(format!(
                    "{} tris with zero UV area under its image texture (it smears there)",
                    uv.zero_area_tris
                )),
                _ => {}
            }
            let (lo, hi) = scale.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), s| {
                (lo.min(s.abs()), hi.max(s.abs()))
            });
            let s3 = format!("({:.3}, {:.3}, {:.3})", scale[0], scale[1], scale[2]);
            if det < 0.0 {
                warn.push(format!("mirrored object scale {s3}: apply it to the mesh"));
            } else if hi > lo * (1.0 + 1e-4) {
                warn.push(format!("non-uniform object scale {s3}: apply it to the mesh"));
            }
        }

        let (mut size_mm, mut volume_cm3, mut wall) = (None, None, None);
        if print {
            let mm = size.map(|s| s * to_mm);
            size_mm = Some(mm);
            info.push(format!("{:.1} x {:.1} x {:.1} mm", mm[0], mm[1], mm[2]));
            if an.watertight() && an.inverted_shells == 0 {
                let cm3 = volume * (to_mm / 10.0).powi(3);
                volume_cm3 = Some(cm3);
                info.push(format!("{cm3:.2} cm3"));
                let g = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
                    .map(|(i, j)| (cols[i].dot(cols[j]) * 1e9).round() as i64);
                let w = wall_cache
                    .entry((obj.mesh_id.clone(), g))
                    .or_insert_with(|| wall_thickness(&mesh.transformed(&linear_part(&world))));
                if let Some((min, p5, samples)) = *w {
                    let t = WallThickness {
                        min_mm: min * to_mm,
                        p5_mm: p5 * to_mm,
                        samples,
                    };
                    info.push(format!("wall min {:.2} mm, p5 {:.2} mm", t.min_mm, t.p5_mm));
                    if t.min_mm < MIN_WALL_MM {
                        warn.push(format!("thin wall: {:.2} mm < {MIN_WALL_MM} mm", t.min_mm));
                    }
                    wall = Some(t);
                }
            }
            if an.shells > 1 {
                info.push(format!("{} shells", an.shells));
            }
        }

        report.total_tris += an.triangles;
        report.errors += err.len();
        report.warnings += warn.len();
        report.objects.push(ObjectCheck {
            id: obj.id.clone(),
            mesh: an,
            size,
            scale,
            volume,
            size_mm,
            volume_cm3,
            wall,
            errors: err,
            warnings: warn,
            info,
        });
    }
    report
}
