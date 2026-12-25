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
    Aabb, CheckProfile, CheckReport, Mat4, MeshAnalysis, MeshPose, ObjectCheck, Ray, Scene, SceneObject, TriMesh,
    UvStats, Vec3, WallThickness,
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
    // A shell inside an odd number of others is a cavity wall (winds inward by design) or a part inside another
    // part (winds outward): either way its winding is not an error. The others must enclose positive volume.
    let nested = if closed_ids.len() > 1 {
        nested_shells(mesh, &closed_ids, &shell_of)
    } else {
        BTreeSet::new()
    };
    a.nested_shells = nested.len();
    a.inverted_shells = negative.iter().filter(|id| !nested.contains(id)).count();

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

/// Closed shells inside an odd number of the other closed shells: candidates are shells whose box lies inside
/// another closed shell's box; decided by ray parity from a triangle centroid against those containers only,
/// majority of three directions.
fn nested_shells(mesh: &TriMesh, closed_ids: &[u32], shell_of: &[u32]) -> BTreeSet<u32> {
    // slot[shell] = index into closed_ids
    let n_shells = closed_ids.iter().max().map_or(0, |&m| m as usize + 1);
    let mut slot = vec![usize::MAX; n_shells];
    for (k, &id) in closed_ids.iter().enumerate() {
        slot[id as usize] = k;
    }
    let slot_of = |t: usize| slot.get(shell_of[t] as usize).copied().unwrap_or(usize::MAX);
    let mut boxes = vec![Aabb::EMPTY; closed_ids.len()];
    let mut first_tri = vec![usize::MAX; closed_ids.len()];
    for (t, tri) in mesh.indices.iter().enumerate() {
        let k = slot_of(t);
        if k == usize::MAX {
            continue;
        }
        for &i in tri {
            boxes[k].expand_point(Vec3::from_array(mesh.positions[i as usize]));
        }
        if first_tri[k] == usize::MAX {
            first_tri[k] = t;
        }
    }
    let tol = mesh.aabb().diagonal() * 1e-9;
    let inside_box = |inner: &Aabb, outer: &Aabb| {
        (0..3).all(|k| inner.min.axis(k) >= outer.min.axis(k) - tol && inner.max.axis(k) <= outer.max.axis(k) + tol)
    };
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
    let mut bvh: Option<MeshBvh> = None;
    let mut nested = BTreeSet::new();
    for (k, &id) in closed_ids.iter().enumerate() {
        let containers: BTreeSet<u32> = (0..closed_ids.len())
            .filter(|&o| o != k && inside_box(&boxes[k], &boxes[o]))
            .map(|o| closed_ids[o])
            .collect();
        if containers.is_empty() {
            continue;
        }
        let bvh = bvh.get_or_insert_with(|| MeshBvh::build(mesh));
        let c = mesh.indices[first_tri[k]]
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
            nested.insert(id);
        }
    }
    nested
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
    check_objects(scene, opts, |_| true)
}

/// [`check_scene`] restricted to the visible mesh objects `keep` accepts (`expect("check", a)`).
pub fn check_objects(scene: &Scene, opts: &CheckOptions, keep: impl Fn(&SceneObject) -> bool) -> CheckReport {
    let frame = opts.frame.unwrap_or(scene.timeline.start_frame as f64);
    let ev = evaluate_frame(scene, frame);
    check_frame_objects(scene, &ev, opts, keep)
}

pub(crate) fn check_frame_objects(
    scene: &Scene,
    ev: &neoblender_ir::EvaluatedFrame,
    opts: &CheckOptions,
    keep: impl Fn(&SceneObject) -> bool,
) -> CheckReport {
    let frame = ev.frame;
    let profile = opts.profile;
    let (game, print) = (profile == CheckProfile::Game, profile == CheckProfile::Print);
    let budget = opts.tri_budget.or(game.then_some(GAME_TRI_BUDGET));
    let to_mm = scene.units.to_meters_scale() * 1000.0;

    let objects: Vec<_> = scene
        .objects
        .values()
        .filter(|o| o.visible && scene.meshes.contains_key(&o.mesh_id) && keep(o))
        .map(|o| (o, MeshPose::at_frame(scene, ev, o, &scene.meshes[&o.mesh_id])))
        .collect();
    // Rigid instances share topology. Skinning can collapse faces,
    // change volume and alter thickness even for the same rest mesh.
    let mesh_ids: BTreeSet<&str> = objects
        .iter()
        .filter(|(_, p)| !p.skinned())
        .map(|(o, _)| o.mesh_id.as_str())
        .collect();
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
    for (obj, pose) in objects {
        let mesh = pose.source();
        let world = *pose.object_world();
        let deformed = pose.skinned().then(|| {
            let mut surface = pose.surface();
            surface.uvs = mesh.uvs.clone();
            surface
        });
        let an = match &deformed {
            Some(surface) => analyze_mesh(surface),
            None => analyses[obj.mesh_id.as_str()].clone(),
        };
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
        let volume = an.signed_volume.abs() * if deformed.is_some() { 1. } else { det.abs() };

        let (mut err, mut warn, mut info) = (Vec::new(), Vec::new(), Vec::new());
        // NeoBlender (TriMesh::transform), glTF and the 3MF exporter reverse the winding under a mirroring
        // transform, so a negative determinant keeps an outward mesh outward: the mesh's own sign decides.
        if an.inside_out() {
            err.push("inside-out: its outer surface faces inward (reverse the winding)".to_string());
        } else if an.inverted_shells > 0 {
            err.push(format!(
                "{} of {} outer shells inside-out",
                an.inverted_shells,
                an.closed_shells - an.nested_shells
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
                let w = if let Some(surface) = &deformed {
                    wall_thickness(surface)
                } else {
                    let g = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
                        .map(|(i, j)| (cols[i].dot(cols[j]) * 1e9).round() as i64);
                    *wall_cache
                        .entry((obj.mesh_id.clone(), g))
                        .or_insert_with(|| wall_thickness(&MeshPose::rigid(mesh, linear_part(&world)).surface()))
                };
                if let Some((min, p5, samples)) = w {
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::primitives::make_box;
    use neoblender_ir::{ImageMap, Material, MaterialMaps, SceneObject, Transform, Units};

    /// A scene with the given (id, mesh, transform) objects.
    pub(crate) fn scene_of(objects: Vec<(&str, TriMesh, Transform)>) -> Scene {
        let mut s = Scene::new();
        for (id, mesh, transform) in objects {
            s.meshes.insert(id.to_string(), mesh);
            s.objects.insert(
                id.to_string(),
                SceneObject {
                    id: id.to_string(),
                    mesh_id: id.to_string(),
                    material_id: "studio_clay".into(),
                    transform,
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: Vec::new(),
                },
            );
        }
        s
    }

    pub(crate) fn moved(x: f64, y: f64, z: f64) -> Transform {
        Transform {
            translation: [x, y, z],
            ..Transform::IDENTITY
        }
    }

    fn flipped(mut m: TriMesh) -> TriMesh {
        for t in &mut m.indices {
            t.swap(1, 2);
        }
        m
    }

    fn check(scene: &Scene, profile: CheckProfile) -> CheckReport {
        check_scene(
            scene,
            &CheckOptions {
                profile,
                ..Default::default()
            },
        )
    }

    #[test]
    fn clean_cube_is_clean_in_every_profile() {
        let a = analyze_mesh(&make_box(1.0, 1.0, 1.0));
        assert!(a.watertight() && !a.inside_out());
        assert_eq!(
            (
                a.flipped_tris,
                a.shells,
                a.closed_shells,
                a.duplicate_verts,
                a.degenerate_tris
            ),
            (0, 1, 1, 0, 0)
        );
        assert!((a.signed_volume - 1.0).abs() < 1e-12);
        let s = scene_of(vec![("cube", make_box(1.0, 1.0, 1.0), Transform::IDENTITY)]);
        for p in [CheckProfile::General, CheckProfile::Game] {
            let r = check(&s, p);
            assert!(r.is_clean(), "{}", r.to_compact_text());
            assert_eq!(r.to_compact_text().lines().count(), 1, "one totals line when clean");
        }
        assert!(check(&s, CheckProfile::Print).is_clean());
    }

    #[test]
    fn one_flipped_triangle() {
        let mut m = make_box(1.0, 1.0, 1.0);
        m.indices[3].swap(1, 2);
        let a = analyze_mesh(&m);
        assert_eq!((a.flipped_tris, a.inconsistent_edges, a.boundary_edges), (1, 3, 0));
        assert!(!a.inside_out() && !a.watertight());
        let r = check(&scene_of(vec![("c", m, Transform::IDENTITY)]), CheckProfile::General);
        assert!(
            r.to_compact_text().contains("ERROR[c]: 1 flipped tris"),
            "{}",
            r.to_compact_text()
        );
    }

    #[test]
    fn inside_out_cube_but_not_a_mirrored_one() {
        let m = flipped(make_box(1.0, 1.0, 1.0));
        let a = analyze_mesh(&m);
        assert!(a.inside_out());
        assert_eq!((a.flipped_tris, a.inverted_shells), (0, 1));
        let r = check(&scene_of(vec![("c", m, Transform::IDENTITY)]), CheckProfile::Print);
        assert!(
            r.to_compact_text().contains("ERROR[c]: inside-out"),
            "{}",
            r.to_compact_text()
        );
        assert!(r.objects[0].volume_cm3.is_none(), "no volume for an inverted mesh");

        // NeoBlender reverses the winding under a mirroring transform, so an outward mesh stays outward.
        let mirror = Transform {
            scale: [-1.0, 1.0, 1.0],
            ..Transform::IDENTITY
        };
        let s = scene_of(vec![("m", make_box(1.0, 1.0, 1.0), mirror)]);
        assert!(check(&s, CheckProfile::General).is_clean());
        let game = check(&s, CheckProfile::Game).to_compact_text();
        assert!(game.contains("WARN[m]: mirrored object scale (-1.000"), "{game}");
        let stretched = Transform {
            scale: [1.0, 2.0, 1.0],
            ..Transform::IDENTITY
        };
        let game = check(
            &scene_of(vec![("s", make_box(1.0, 1.0, 1.0), stretched)]),
            CheckProfile::Game,
        );
        assert!(game.to_compact_text().contains("non-uniform object scale"));
    }

    #[test]
    fn two_shells_and_one_inverted_part() {
        let mut m = make_box(1.0, 1.0, 1.0);
        m.merge(&make_box(1.0, 1.0, 1.0).transformed(&Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0))));
        let a = analyze_mesh(&m);
        assert_eq!((a.shells, a.closed_shells, a.inverted_shells), (2, 2, 0));

        let mut m = make_box(1.0, 1.0, 1.0);
        m.merge(&flipped(make_box(1.0, 1.0, 1.0)).transformed(&Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0))));
        let a = analyze_mesh(&m);
        assert_eq!((a.shells, a.inverted_shells), (2, 1));
        assert!(!a.inside_out());
        let r = check(&scene_of(vec![("pair", m, Transform::IDENTITY)]), CheckProfile::General);
        assert!(r.to_compact_text().contains("1 of 2 outer shells inside-out"));
    }

    #[test]
    fn hollow_part_cavity_is_not_inside_out() {
        // Outer cube outward, inner cube wound inward: a hollow box with 0.1 walls.
        let mut m = make_box(1.0, 1.0, 1.0);
        m.merge(&flipped(make_box(0.8, 0.8, 0.8)));
        let a = analyze_mesh(&m);
        assert_eq!(
            (a.closed_shells, a.nested_shells, a.inverted_shells, a.shells),
            (2, 1, 0, 2)
        );
        assert!((a.signed_volume - (1.0 - 0.512)).abs() < 1e-9);
        // The same pair with everything flipped is inside out.
        assert!(analyze_mesh(&flipped(m.clone())).inside_out());
        // A part inside another part (both outward, like eyes in a head) is fine too.
        let mut eyes = make_box(1.0, 1.0, 1.0);
        eyes.merge(&make_box(0.2, 0.2, 0.2));
        let e = analyze_mesh(&eyes);
        assert_eq!((e.closed_shells, e.nested_shells, e.inverted_shells), (2, 1, 0));

        let mut s = scene_of(vec![("hollow", m, Transform::IDENTITY)]);
        s.units = Units::Centimeters;
        let r = check(&s, CheckProfile::Print);
        assert!(r.errors == 0, "{}", r.to_compact_text());
        let o = &r.objects[0];
        assert!((o.size_mm.unwrap()[0] - 10.0).abs() < 1e-9);
        assert!((o.volume_cm3.unwrap() - 0.488).abs() < 1e-9);
        let wall = o.wall.as_ref().unwrap();
        assert!((wall.min_mm - 1.0).abs() < 1e-6, "{wall:?}");
        assert!(r.to_compact_text().contains("thin wall") == (wall.min_mm < MIN_WALL_MM));
    }

    #[test]
    fn thin_wall_in_print() {
        let mut s = scene_of(vec![("plate", make_box(20.0, 20.0, 0.4), Transform::IDENTITY)]);
        s.units = Units::Millimeters;
        let r = check(&s, CheckProfile::Print);
        let w = r.objects[0].wall.as_ref().unwrap();
        assert!((w.min_mm - 0.4).abs() < 1e-9 && (w.p5_mm - 0.4).abs() < 1e-9, "{w:?}");
        assert!(
            r.to_compact_text().contains("WARN[plate]: thin wall: 0.40 mm"),
            "{}",
            r.to_compact_text()
        );
        // Non-uniform scale is part of the wall: the same plate scaled 5x in z is 2 mm thick.
        let thick = Transform {
            scale: [1.0, 1.0, 5.0],
            ..Transform::IDENTITY
        };
        let mut s = scene_of(vec![("plate", make_box(20.0, 20.0, 0.4), thick)]);
        s.units = Units::Millimeters;
        let r = check(&s, CheckProfile::Print);
        assert!((r.objects[0].wall.as_ref().unwrap().min_mm - 2.0).abs() < 1e-9);
        assert!(r.is_clean());
    }

    #[test]
    fn duplicated_vertices() {
        // Split one corner of the cube: two vertices at the same position, each used by some triangles.
        let mut m = make_box(1.0, 1.0, 1.0);
        let p = m.positions[0];
        m.positions.push(p);
        let dup = (m.positions.len() - 1) as u32;
        for t in m.indices.iter_mut().take(2) {
            for i in t.iter_mut() {
                if *i == 0 {
                    *i = dup;
                }
            }
        }
        let a = analyze_mesh(&m);
        assert_eq!(a.duplicate_verts, 1);
        assert!(a.watertight(), "welded for topology");
        let r = check(&scene_of(vec![("d", m, Transform::IDENTITY)]), CheckProfile::General);
        assert!(r.to_compact_text().contains("WARN[d]: 1 duplicate vertices"));
    }

    #[test]
    fn open_box_by_profile() {
        let mut m = make_box(1.0, 1.0, 1.0);
        m.indices.drain(2..4); // drop the top
        let a = analyze_mesh(&m);
        assert_eq!((a.boundary_edges, a.flipped_tris, a.closed_shells), (4, 0, 0));
        let s = scene_of(vec![("open", m, Transform::IDENTITY)]);
        let general = check(&s, CheckProfile::General).to_compact_text();
        assert!(general.contains("WARN[open]: open: 4 boundary edges"), "{general}");
        assert!(
            check(&s, CheckProfile::Game).is_clean(),
            "open meshes are fine in a game"
        );
        let print = check(&s, CheckProfile::Print);
        assert!(print.to_compact_text().contains("ERROR[open]: open: 4 boundary edges"));
        assert!(print.objects[0].volume_cm3.is_none() && print.objects[0].wall.is_none());
    }

    #[test]
    fn non_manifold_degenerate_and_loose() {
        // Three triangles on one edge, a collapsed triangle, and a stray vertex far away.
        let mut m = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.5, -1.0, 0.0],
                [0.5, 0.0, 1.0],
                [9.0, 9.0, 9.0],
            ],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [2, 2, 4]],
        );
        m.positions.push([0.25, 0.25, 0.0]); // loose but inside the bounds: harmless
        let a = analyze_mesh(&m);
        assert_eq!(a.non_manifold_edges, 1);
        assert_eq!((a.degenerate_tris, a.zero_length_edges), (1, 1));
        assert_eq!((a.loose_verts, a.loose_verts_outside), (2, 1));
        let r = check(&scene_of(vec![("nm", m, Transform::IDENTITY)]), CheckProfile::General).to_compact_text();
        assert!(r.contains("1 non-manifold edges"), "{r}");
        assert!(r.contains("1 degenerate tris (1 zero-length edges)"), "{r}");
        assert!(r.contains("1 loose vertices (no triangle) outside the surface"), "{r}");
    }

    #[test]
    fn game_budget_and_uvs_under_textures() {
        let mut s = scene_of(vec![("cube", make_box(1.0, 1.0, 1.0), Transform::IDENTITY)]);
        let r = check_scene(
            &s,
            &CheckOptions {
                profile: CheckProfile::Game,
                tri_budget: Some(10),
                frame: None,
            },
        );
        assert!(r.to_compact_text().contains("WARN[cube]: 12 tris > budget 10"));
        // Box-projected UVs collapse on some faces of a shared-vertex cube: only a warning under an image.
        let uv = analyze_mesh(&s.meshes["cube"]).uv.unwrap();
        assert!(uv.zero_area_tris > 0);
        assert!(check(&s, CheckProfile::Game).is_clean());
        let mut mat = Material::preset("studio_clay");
        mat.maps = Some(MaterialMaps {
            base_color: Some(ImageMap {
                path: "albedo.png".into(),
                transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                wrap_s: 10497,
                wrap_t: 10497,
                flip_y: false,
                srgb: true,
                channel: 0,
                uv_set: 0,
                nearest: false,
            }),
            ..Default::default()
        });
        s.materials.insert("textured".into(), mat);
        s.objects.get_mut("cube").unwrap().material_id = "textured".into();
        let r = check(&s, CheckProfile::Game).to_compact_text();
        assert!(r.contains("tris with zero UV area under its image texture"), "{r}");
        s.meshes.get_mut("cube").unwrap().uvs.clear();
        assert!(check(&s, CheckProfile::Game)
            .to_compact_text()
            .contains("WARN[cube]: no UVs"));
    }

    #[test]
    fn non_orientable_strip() {
        // A Möbius strip: 2 x 6 grid, ends glued with a half twist.
        let n = 6;
        let mut pos = Vec::new();
        for i in 0..n {
            let u = i as f64 / n as f64 * std::f64::consts::TAU;
            for w in [-0.2, 0.2] {
                let (c, s) = ((u / 2.0).cos(), (u / 2.0).sin());
                pos.push([(1.0 + w * c) * u.cos(), (1.0 + w * c) * u.sin(), w * s]);
            }
        }
        let mut idx = Vec::new();
        for i in 0..n {
            let (a, b) = (2 * i as u32, 2 * i as u32 + 1);
            let (c, d) = if i + 1 < n {
                (2 * (i + 1) as u32, 2 * (i + 1) as u32 + 1)
            } else {
                (1, 0) // half twist
            };
            idx.push([a, c, b]);
            idx.push([b, c, d]);
        }
        let a = analyze_mesh(&TriMesh::new(pos, idx));
        assert_eq!(a.non_orientable_shells, 1);
        assert!(!a.watertight());
    }
}
