//! Resolve opposing dielectric/opaque contacts in the positive-gap limit.
//! Broad-phase flags do not modify model geometry. Exact partners are
//! candidates; the actual hit position must lie in both triangles.
use crate::bvh::PackedTri;
use std::cmp::Ordering;

pub(crate) struct ContactPairs {
    /// 0: separated; 1: possible nearby interface; 2: coincident candidate.
    pub(crate) flags: Vec<f32>,
    pub(crate) partners: Vec<Vec<u32>>,
    /// Nearby distinct-object/opposing triangles for flag == 1 triangles (for barycentric culling).
    pub(crate) near_partners: Vec<Vec<u32>>,
}

fn vertices(t: &PackedTri) -> [[f32; 3]; 3] {
    [
        t.v0,
        std::array::from_fn(|k| t.v0[k] + t.e1[k]),
        std::array::from_fn(|k| t.v0[k] + t.e2[k]),
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

fn separated(v: &[[f32; 3]; 3], w: &[[f32; 3]; 3], n: [f32; 3], margin: f32) -> bool {
    let norm = dot(n, n).sqrt();
    if norm <= 1e-10 {
        return false;
    }
    let limits = |a: &[[f32; 3]; 3]| {
        let q = a.map(|p| dot(std::array::from_fn(|k| p[k] - v[0][k]), n));
        (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]))
    };
    let (al, ah) = limits(v);
    let (bl, bh) = limits(w);
    al - bh > margin * norm || bl - ah > margin * norm
}

impl ContactPairs {
    /// No contacts: every triangle separated (flag 0), no partners.
    pub(crate) fn none(tris: usize) -> Self {
        Self {
            flags: vec![0.0; tris],
            partners: Vec::new(),
            near_partners: Vec::new(),
        }
    }
}

pub(crate) fn build(tris: &[PackedTri], transmissive: impl Fn(u32) -> bool) -> ContactPairs {
    build_impl(tris, transmissive, false, SWEEP_BLOCK)
}

/// Sweep block: the sorted order is cut into blocks of this many triangles, each with its largest max-x.
const SWEEP_BLOCK: usize = 64;

/// Metal preserves its ordinary glass source-exclusion policy in scenes
/// with no exact contacts. Don't run the expensive near-interface SAT just
/// to overwrite its flags in those scenes (notably moving glass).
#[cfg(target_os = "macos")]
pub(crate) fn build_metal(tris: &[PackedTri], transmissive: impl Fn(u32) -> bool) -> ContactPairs {
    build_impl(tris, transmissive, true, SWEEP_BLOCK)
}

/// Prove that Metal's no-contact policy applies without sorting every opaque
/// triangle. Bound both memory and narrow-phase work; ambiguous or dense
/// scenes fall back to the full sweep, including all partner metadata.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn isolated_dielectrics(tris: &[PackedTri], transmissive: impl Fn(u32) -> bool) -> bool {
    // Contiguous patches keep the common lathe/UV-sphere case cheap.
    // Spatial coherence is optional: an incoherent block can only admit
    // more candidates. The work cap falls back to the exact sweep.
    const PATCH: usize = 16;
    const MAX_OBJECTS: usize = 32;
    struct Patch {
        min: [f32; 3],
        max: [f32; 3],
    }
    struct Cluster {
        object: u32,
        min: [f32; 3],
        max: [f32; 3],
        faces: Vec<usize>,
        patches: Vec<Patch>,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    let mut scale = 1.0_f32;
    for (i, t) in tris.iter().enumerate() {
        let (a, b) = t.aabb();
        for k in 0..3 {
            scale = scale.max(a[k].abs()).max(b[k].abs());
        }
        if !transmissive(t.mat_idx) {
            continue;
        }
        let c = match clusters.iter().position(|c| c.object == t.obj_idx) {
            Some(index) => &mut clusters[index],
            None if clusters.len() == MAX_OBJECTS => return false,
            None => {
                clusters.push(Cluster {
                    object: t.obj_idx,
                    min: a,
                    max: b,
                    faces: Vec::new(),
                    patches: Vec::new(),
                });
                clusters.last_mut().unwrap()
            }
        };
        if c.faces.len() % PATCH == 0 {
            c.patches.push(Patch { min: a, max: b });
        }
        let patch = c.patches.last_mut().unwrap();
        c.faces.push(i);
        for k in 0..3 {
            patch.min[k] = patch.min[k].min(a[k]);
            patch.max[k] = patch.max[k].max(b[k]);
            c.min[k] = c.min[k].min(a[k]);
            c.max[k] = c.max[k].max(b[k]);
        }
    }
    if !scale.is_finite() {
        return false;
    }
    if clusters.is_empty() {
        return true;
    }
    // Same expansion as build_impl. Reject only on a separating axis or
    // a necessary condition of its exact-contact test, never on proximity.
    let margin = contact_margin(scale);
    // Bound the cheap patch and normal tests separately from the more
    // expensive face bounds and coplanarity tests. A curved shell can
    // reject nearly all candidates on the normal test alone.
    let mut broad_budget = 12_000_000usize;
    let mut budget = 2_000_000usize;
    for u in tris {
        if transmissive(u.mat_idx) {
            continue;
        }
        let (a, b) = u.aabb();
        let disjoint = |lo: [f32; 3], hi: [f32; 3]| (0..3).any(|k| b[k] < lo[k] - margin || a[k] > hi[k] + margin);
        for c in &clusters {
            if c.object == u.obj_idx || disjoint(c.min, c.max) {
                continue;
            }
            let Some(left) = broad_budget.checked_sub(c.patches.len()) else {
                return false;
            };
            broad_budget = left;
            for (patch, faces) in c.patches.iter().zip(c.faces.chunks(PATCH)) {
                if disjoint(patch.min, patch.max) {
                    continue;
                }
                let Some(left) = broad_budget.checked_sub(faces.len()) else {
                    return false;
                };
                broad_budget = left;
                for &i in faces {
                    let t = &tris[i];
                    if dot(t.geo_n, u.geo_n) >= -0.9999 {
                        continue;
                    }
                    let Some(left) = budget.checked_sub(1) else {
                        return false;
                    };
                    budget = left;
                    let (lo, hi) = t.aabb();
                    if !disjoint(lo, hi) && coplanar(t, u, (lo, hi), (a, b)) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Shared by the small moving-object check and the global sweep. A single
/// coincident vertex does not imply two triangles share a plane.
fn coplanar(t: &PackedTri, u: &PackedTri, (lo, hi): ([f32; 3], [f32; 3]), (a, b): ([f32; 3], [f32; 3])) -> bool {
    let scale = lo
        .iter()
        .chain(hi.iter())
        .chain(a.iter())
        .chain(b.iter())
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);
    let eps = 4. * f32::EPSILON * scale;
    dot(std::array::from_fn(|k| t.v0[k] - u.v0[k]), t.geo_n).abs() <= eps
        && vertices(u)
            .iter()
            .all(|p| dot(std::array::from_fn(|k| p[k] - t.v0[k]), t.geo_n).abs() <= eps)
        && vertices(t)
            .iter()
            .all(|p| dot(std::array::from_fn(|k| p[k] - u.v0[k]), u.geo_n).abs() <= eps)
}

fn contact_margin(scale: f32) -> f32 {
    scale * (512. * f32::EPSILON) + 1. / 65536.
}

fn build_impl(
    tris: &[PackedTri],
    transmissive: impl Fn(u32) -> bool,
    legacy_if_no_pair: bool,
    block: usize,
) -> ContactPairs {
    let mut ret = ContactPairs {
        flags: vec![0.; tris.len()],
        partners: vec![Vec::new(); tris.len()],
        near_partners: vec![Vec::new(); tris.len()],
    };
    let glass: Vec<_> = tris.iter().map(|t| transmissive(t.mat_idx)).collect();
    if !glass.iter().any(|&x| x) {
        return ret;
    }
    let bounds: Vec<_> = tris.iter().map(|t| t.aabb()).collect();
    // Sort by extent start. The interval query avoids work on triangles
    // to the right of the query, then tests the other two axes.
    let mut order: Vec<usize> = (0..tris.len()).collect();
    order.sort_unstable_by(|&a, &b| bounds[a].0[0].total_cmp(&bounds[b].0[0]));
    // The triangles of `order` whose extent can reach [lo_x, hi_x] on x, in `order` sequence. A block whose largest
    // max-x is left of lo_x holds only triangles the tests below reject, so it is skipped whole (the scan used to
    // visit every triangle left of the query: 40 ms for a 6k-triangle glass scene). NaN extents keep their block.
    let block_max: Vec<f32> = order
        .chunks(block)
        .map(|c| {
            c.iter().map(|&j| bounds[j].1[0]).fold(
                f32::NEG_INFINITY,
                |m, x| if x.is_nan() { f32::INFINITY } else { m.max(x) },
            )
        })
        .collect();
    let (order_ref, bounds_ref) = (&order, &bounds);
    let sweep = |lo_x: f32, hi_x: f32| {
        order_ref
            .chunks(block)
            .zip(&block_max)
            .filter(move |&(_, m)| m.partial_cmp(&lo_x) != Some(Ordering::Less))
            .flat_map(|(c, _)| c.iter().copied())
            .take_while(move |&j| bounds_ref[j].0[0].partial_cmp(&hi_x) != Some(Ordering::Greater))
    };
    let max_coord = bounds
        .iter()
        .flat_map(|(a, b)| a.iter().chain(b))
        .map(|x| x.abs())
        .fold(1.0f32, f32::max);
    // This bounds the existing robust *ray origin displacement*, not a
    // physical gap or an acceptance tolerance.
    let margin = contact_margin(max_coord);
    // The expensive fallback on dense glass used to serialize the entire
    // shot setup. Workers own individual forward lists. Reverse edges are
    // appended in original source order, so contact tie breaks don't change.
    use rayon::prelude::*;
    let parallel = legacy_if_no_pair && tris.len() >= 4096;
    // Stage one: exact-pair candidates only. Reject transmissive and
    // same-object targets before loading vertices or checking planes.
    let exact = |(i, forward): (usize, &mut Vec<u32>)| {
        if !glass[i] {
            return;
        }
        let t = &tris[i];
        let (lo, hi) = bounds[i];
        for j in sweep(lo[0] - margin, hi[0] + margin) {
            let (a, b) = bounds[j];
            let u = &tris[j];
            if glass[j]
                || t.obj_idx == u.obj_idx
                || dot(t.geo_n, u.geo_n) >= -0.9999
                || (0..3).any(|k| b[k] < lo[k] - margin || a[k] > hi[k] + margin)
            {
                continue;
            }
            if coplanar(t, u, (lo, hi), (a, b)) {
                forward.push(j as u32);
            }
        }
    };
    if parallel {
        ret.partners.par_iter_mut().enumerate().for_each(exact);
    } else {
        ret.partners.iter_mut().enumerate().for_each(exact);
    }
    for (i, &is_glass) in glass.iter().enumerate() {
        if is_glass && !ret.partners[i].is_empty() {
            ret.flags[i] = 2.;
            for k in 0..ret.partners[i].len() {
                let j = ret.partners[i][k] as usize;
                ret.flags[j] = 2.;
                ret.partners[j].push(i as u32);
            }
        }
    }
    if legacy_if_no_pair && !ret.flags.contains(&2.) {
        for (f, g) in ret.flags.iter_mut().zip(glass) {
            *f = if g { 1. } else { 0. };
        }
        return ret;
    }
    // Keep all near partners for the conservative projected bounds.
    let nearby = |(i, (flag, near)): (usize, (&mut f32, &mut Vec<u32>))| {
        if !glass[i] || *flag != 0. {
            return;
        }
        let t = &tris[i];
        let (lo, hi) = bounds[i];
        let v = vertices(t);
        for j in sweep(lo[0] - margin, hi[0] + margin) {
            let (a, b) = bounds[j];
            if i == j || (0..3).any(|k| b[k] < lo[k] - margin || a[k] > hi[k] + margin) {
                continue;
            }
            let u = &tris[j];
            let ndot = dot(t.geo_n, u.geo_n);
            let scale = lo
                .iter()
                .chain(hi.iter())
                .chain(a.iter())
                .chain(b.iter())
                .map(|x| x.abs())
                .fold(0.0f32, f32::max);
            let w = vertices(u);
            // Connected same-mesh faces are the ordinary surface, not a
            // separate dielectric interface. Keep opposing double sheets.
            if t.obj_idx == u.obj_idx
                && ndot > -0.9999
                && w.iter().any(|p| {
                    v.iter()
                        .any(|q| (0..3).all(|k| (p[k] - q[k]).abs() <= 4. * f32::EPSILON * scale))
                })
            {
                continue;
            }
            if separated(&v, &w, t.geo_n, margin) || separated(&v, &w, u.geo_n, margin) {
                continue;
            }
            let mut away = false;
            for x in [t.e1, t.e2, std::array::from_fn(|k| t.e2[k] - t.e1[k])] {
                for y in [u.e1, u.e2, std::array::from_fn(|k| u.e2[k] - u.e1[k])] {
                    let n = [
                        x[1] * y[2] - x[2] * y[1],
                        x[2] * y[0] - x[0] * y[2],
                        x[0] * y[1] - x[1] * y[0],
                    ];
                    if separated(&v, &w, n, margin) {
                        away = true;
                        break;
                    }
                }
                if away {
                    break;
                }
            }
            if !away {
                *flag = 1.;
                near.push(j as u32);
            }
        }
    };
    if parallel {
        ret.flags
            .par_iter_mut()
            .zip(&mut ret.near_partners)
            .enumerate()
            .for_each(nearby);
    } else {
        ret.flags
            .iter_mut()
            .zip(&mut ret.near_partners)
            .enumerate()
            .for_each(nearby);
    }
    ret
}

/// Conservative union of partner projections in source barycentric space.
/// Two 12-bit endpoints per axis, stored as an exactly representable integer
/// in a float component. Fall back to the full source for a degenerate basis.
#[cfg(target_os = "macos")]
pub(crate) fn partner_bounds(tris: &[PackedTri], source: usize, partners: &[u32]) -> [f32; 3] {
    let t = &tris[source];
    let a = t.e1.map(f64::from);
    let b = t.e2.map(f64::from);
    let dot = |x: [f64; 3], y: [f64; 3]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let aa = dot(a, a);
    let ab = dot(a, b);
    let bb = dot(b, b);
    let det = aa * bb - ab * ab;
    let pack = |lo: f64, hi: f64| -> f32 {
        let l = ((lo - 0.0005).clamp(0., 1.) * 4095.).floor() as u32;
        let h = ((hi + 0.0005).clamp(0., 1.) * 4095.).ceil() as u32;
        ((h << 12) | l) as f32
    };
    if det <= aa * bb * 1e-5 || partners.is_empty() {
        return [pack(0., 1.), pack(0., 1.), 0.];
    }
    let (mut ul, mut uh, mut vl, mut vh) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &i in partners {
        for p in vertices(&tris[i as usize]) {
            let q = std::array::from_fn(|k| f64::from(p[k]) - f64::from(t.v0[k]));
            let aq = dot(a, q);
            let bq = dot(b, q);
            let u = (bb * aq - ab * bq) / det;
            let v = (aa * bq - ab * aq) / det;
            ul = ul.min(u);
            uh = uh.max(u);
            vl = vl.min(v);
            vh = vh.max(v);
        }
    }
    [pack(ul, uh), pack(vl, vh), 0.]
}

/// Point projection on the actual coincident partner. Use f64 to avoid a
/// traversal tie or f32 zero-distance intersection defining event order.
pub(crate) fn partner_at(
    tris: &[PackedTri],
    pairs: &ContactPairs,
    source: u32,
    p: [f32; 3],
) -> Option<(u32, f32, f32)> {
    for &idx in pairs.partners.get(source as usize)? {
        let t = &tris[idx as usize];
        let a = t.e1.map(f64::from);
        let b = t.e2.map(f64::from);
        let q = std::array::from_fn::<_, 3, _>(|k| f64::from(p[k]) - f64::from(t.v0[k]));
        let dot64 = |x: [f64; 3], y: [f64; 3]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let aa = dot64(a, a);
        let ab = dot64(a, b);
        let bb = dot64(b, b);
        let aq = dot64(a, q);
        let bq = dot64(b, q);
        let det = aa * bb - ab * ab;
        if det <= 1e-30 {
            continue;
        }
        let u = (bb * aq - ab * bq) / det;
        let v = (aa * bq - ab * aq) / det;
        if u >= -1e-7 && v >= -1e-7 && u + v <= 1. + 1e-7 {
            return Some((idx, u.max(0.) as f32, v.max(0.) as f32));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tri(z: f32, flipped: bool, material: u32, object: u32) -> PackedTri {
        let (e1, e2, normal) = if flipped {
            ([0., 1., 0.], [1., 0., 0.], [0., 0., -1.])
        } else {
            ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.])
        };
        PackedTri {
            v0: [0., 0., z],
            e1,
            e2,
            n0: normal,
            n1: normal,
            n2: normal,
            geo_n: normal,
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx: material,
            obj_idx: object,
        }
    }
    #[test]
    fn isolated_glass_proof_never_skips_an_opposing_contact() {
        let glass = |m| m == 1;
        let mut scene = vec![tri(0.2, true, 1, 1), tri(0.2, false, 0, 1), tri(0.3, false, 0, 2)];
        assert!(isolated_dielectrics(&scene, glass));
        scene.push(tri(0.2, false, 0, 0));
        assert!(!isolated_dielectrics(&scene, glass));
        scene[3].e1[2] = 0.0005;
        scene[3].geo_n = [-0.0005, 0., 0.9999999];
        assert!(isolated_dielectrics(&scene, glass));
        assert!(!build_impl(&scene, glass, true, SWEEP_BLOCK).flags.contains(&2.));
        scene[3] = tri(0.2, false, 0, 0);
        scene[3].v0[2] += 1e-5;
        assert!(isolated_dielectrics(&scene, glass));
        scene[3].v0[2] = 0.2;
        scene[3].v0[0] = 1.5;
        assert!(isolated_dielectrics(&scene, glass));
        for i in 2..=32 {
            scene.push(tri(i as f32, true, 1, i));
        }
        assert!(isolated_dielectrics(&scene, glass));
        scene.push(tri(33., true, 1, 33));
        assert!(!isolated_dielectrics(&scene, glass));
    }

    #[test]
    fn small_patch_proof_agrees_with_global_sweep_at_boundaries() {
        let glass = |m| m == 1;
        let mut scene = Vec::new();
        // Interleave the triangles of different objects, including a partial
        // last patch. One opaque face touches only the chosen patch.
        for j in 0..35 {
            for obj in 0..12 {
                let mut t = tri(j as f32 * 0.25, true, 1, obj);
                t.v0[0] = obj as f32 * 2.;
                scene.push(t);
            }
        }
        for face in [0, 15, 16, 31, 32, 34] {
            for offset in [0., 0.002] {
                let mut t = tri(face as f32 * 0.25 + offset, false, 0, 42);
                t.v0[0] = 22.;
                scene.push(t);
                let paired = build_impl(&scene, glass, true, SWEEP_BLOCK).flags.contains(&2.);
                assert_eq!(paired, offset == 0.);
                assert_eq!(isolated_dielectrics(&scene, glass), !paired);
                scene.pop();
            }
        }
    }

    #[test]
    fn exact_partner_not_a_real_gap() {
        let a = tri(0.2, true, 1, 1);
        let b = tri(0.2, false, 0, 0);
        let tris = [a, b];
        let p = build(&tris, |m| m == 1);
        assert_eq!(p.flags, [2., 2.]);
        assert_eq!(partner_at(&tris, &p, 0, [0.2, 0.3, 0.2]), Some((1, 0.2, 0.3)));
        assert!(partner_at(&tris, &p, 0, [0.8, 0.8, 0.2]).is_none());
        let tris = [tri(0.200001, true, 1, 1), b];
        let p = build(&tris, |m| m == 1);
        assert_eq!(p.flags, [1., 0.]);
        assert!(p.partners.iter().all(Vec::is_empty));
    }
    #[test]
    fn tilted_interface_is_not_coincident() {
        let a = tri(0.2, true, 1, 1);
        let mut b = tri(0.2, false, 0, 0);
        b.e1[2] = 0.00001;
        // The loose normal-dot test alone would accept this pair.
        b.geo_n = [-0.00001, 0., 1.];
        let p = build(&[a, b], |m| m == 1);
        assert!(p.flags.iter().all(|&v| v < 1.5));
        assert!(p.partners.iter().all(Vec::is_empty));
    }
    /// The block sweep visits exactly the candidates of the plain scan (one block): same flags, same partner lists
    /// in the same order, on a scene mixing small glass tiles, coincident and near opaque tiles and large floors.
    #[test]
    fn block_sweep_matches_full_scan() {
        let mut seed = 0x9e3779b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut tris = Vec::new();
        for k in 0..900 {
            let (x, y, s) = (rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0, 0.02 + rnd() * 0.3);
            let z = [0.2, 0.2, 0.2000004, 0.35][k % 4];
            let mut t = tri(z, k % 2 == 0, (k % 2) as u32, (k % 7) as u32);
            t.v0 = [x, y, z];
            t.e1 = t.e1.map(|c| c * s);
            t.e2 = t.e2.map(|c| c * s);
            tris.push(t);
        }
        for (k, s) in [8.0f32, 12.0, 3.0].into_iter().enumerate() {
            let mut t = tri(0.2, false, 0, 100 + k as u32);
            t.v0 = [-s / 2.0, -s / 2.0, 0.2];
            t.e1 = [s, 0., 0.];
            t.e2 = [0., s, 0.];
            tris.push(t);
        }
        let glass = |m: u32| m == 1;
        let a = build_impl(&tris, glass, false, SWEEP_BLOCK);
        let b = build_impl(&tris, glass, false, tris.len());
        assert_eq!(a.flags, b.flags);
        assert_eq!(a.partners, b.partners);
        assert_eq!(a.near_partners, b.near_partners);
        assert!(a.flags.contains(&2.) && a.flags.contains(&1.));
    }
    #[test]
    fn parallel_contact_sweep_preserves_both_partner_orders() {
        let mut tris = Vec::new();
        for i in 0..1024 {
            // Several exact contacts per group, including a reversed cross
            // link and a near pair. Exercise both lists across chunk boundaries.
            for (normal, mat, obj, z) in [
                (false, 0, 0, 0.),
                (true, 1, 1, 0.),
                (true, 1, 2, 0.),
                (false, 0, 3, 0.),
                (true, 1, 4, 1e-5),
            ] {
                let mut t = tri(z, normal, mat, obj);
                t.v0[0] = (i % 32) as f32 * 1.5;
                t.v0[1] = (i / 32) as f32 * 1.5;
                tris.push(t);
            }
        }
        let glass = |m| m == 1;
        let a = build_impl(&tris, glass, true, SWEEP_BLOCK);
        let b = build_impl(&tris, glass, false, SWEEP_BLOCK);
        assert!(a.flags.contains(&2.) && a.flags.contains(&1.));
        assert_eq!(a.flags, b.flags);
        assert_eq!(a.partners, b.partners);
        assert_eq!(a.near_partners, b.near_partners);
    }

    #[test]
    fn distant_surface_uses_regular_origin() {
        let tris = [tri(0.3, true, 1, 1), tri(0.2, false, 0, 0)];
        assert_eq!(build(&tris, |m| m == 1).flags, [0., 0.]);
    }
}
