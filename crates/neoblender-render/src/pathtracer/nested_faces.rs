//! Remove the arbitrary closest-hit choice between nested, co-oriented planar faces.
//! Work on the flattened ray-tracing copy only. The smaller, more specific face
//! owns the overlap. The original larger face keeps both uncovered triangles.
//! Both materials still scatter, and no surface is moved along the normal.
use super::{Material, PackedTri};
use std::collections::HashMap;

fn eligible(m: &Material) -> bool {
    m.alpha == 1.
        && m.transmission == 0.
        && m.ray_hidden == 0
        && m.maps.is_none()
        && m.graph.is_none()
        && m.thickness.is_none()
        && (m.emission_strength == 0. || m.emission == [0.; 3])
}

// The two stored edges must lie on the same rays, with an identical
// anchor. Allow only rounding from independently exported f32 edges.
fn fraction(a: [f32; 3], b: [f32; 3]) -> Option<f32> {
    let axis = (0..3).max_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs()))?;
    let k = b[axis] / a[axis];
    if !(k > 0. && k < 1. - 8. * f32::EPSILON) {
        return None;
    }
    for i in 0..3 {
        let prod = a[i] * k;
        if !prod.is_finite() || !b[i].is_finite() || (prod - b[i]).abs() > 4. * f32::EPSILON * b[i].abs() {
            return None;
        }
    }
    Some(k)
}

fn nested(t: &PackedTri, u: &PackedTri) -> Option<[f32; 2]> {
    if t.obj_idx == u.obj_idx || t.mat_idx == u.mat_idx || t.v0 != u.v0 {
        return None;
    }
    // Check the actual plane in double precision separately from the
    // f32 edge alignment test. Never collapse two close parallel sheets.
    let a = t.e1.map(f64::from);
    let b = t.e2.map(f64::from);
    let n = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    if n == [0.; 3] {
        return None;
    }
    for edge in [u.e1, u.e2] {
        if (0..3).map(|i| n[i] * f64::from(edge[i])).sum::<f64>() != 0. {
            return None;
        }
    }
    Some([fraction(t.e1, u.e1)?, fraction(t.e2, u.e2)?])
}

fn split(outer: PackedTri, inner: PackedTri, [s, t]: [f32; 2]) -> [PackedTri; 2] {
    // OAB and Oab share O. Tile the remainder aABb with aAB and aBb.
    let mut lo = outer;
    lo.v0 = std::array::from_fn(|i| outer.v0[i] + inner.e1[i]);
    lo.e1 = std::array::from_fn(|i| outer.e1[i] - inner.e1[i]);
    lo.e2 = std::array::from_fn(|i| outer.e2[i] - inner.e1[i]);
    let mut hi = lo;
    hi.e1 = lo.e2;
    hi.e2 = std::array::from_fn(|i| inner.e2[i] - inner.e1[i]);
    // The geometric plane can have smoothed vertex normals on its rim.
    // Keep the pre-normalization linear field used by the intersection shader.
    lo.n0 = std::array::from_fn(|i| outer.n0[i] + s * (outer.n1[i] - outer.n0[i]));
    hi.n0 = lo.n0;
    hi.n1 = outer.n2;
    hi.n2 = std::array::from_fn(|i| outer.n0[i] + t * (outer.n2[i] - outer.n0[i]));
    let interpolate = |a: [f32; 2], b: [f32; 2], k: f32| std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k);
    lo.uv0 = interpolate(outer.uv0, outer.uv1, s);
    hi.uv0 = lo.uv0;
    hi.uv1 = outer.uv2;
    hi.uv2 = interpolate(outer.uv0, outer.uv2, t);
    let [o, a, b] = outer.extra_uv;
    lo.extra_uv[0] = interpolate(o, a, s);
    hi.extra_uv = [lo.extra_uv[0], b, interpolate(o, b, t)];
    [lo, hi]
}

pub(super) fn partition(tris: &mut Vec<PackedTri>, mats: &[Material]) -> usize {
    let mut groups: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        if t.v0.iter().all(|x| x.is_finite()) && eligible(&mats[t.mat_idx as usize]) {
            let key = t.v0.map(|x| if x == 0. { 0 } else { x.to_bits() });
            groups.entry(key).or_default().push(i);
        }
    }
    let mut pairs = Vec::new();
    for ids in groups.values() {
        // Avoid quadratic work on pathological high-valence meshes.
        if ids.len() > 512 || ids.iter().all(|&j| tris[j].obj_idx == tris[ids[0]].obj_idx) {
            continue;
        }
        let mut candidates = Vec::new();
        let mut degree = vec![0usize; ids.len()];
        for (a, &i) in ids.iter().enumerate() {
            for (b, &j) in ids.iter().enumerate() {
                if let Some(k) = nested(&tris[i], &tris[j]) {
                    candidates.push((a, b, k));
                    degree[a] += 1;
                    degree[b] += 1;
                }
            }
        }
        for (a, b, k) in candidates {
            if degree[a] == 1 && degree[b] == 1 {
                pairs.push((ids[a], ids[b], k));
            }
        }
    }
    // Preserve primitive indices for every untouched face and deterministic
    // append order regardless of the hash seed.
    pairs.sort_unstable_by_key(|p| p.0);
    let count = pairs.len();
    for (i, j, k) in pairs {
        let [a, b] = split(tris[i], tris[j], k);
        tris[i] = a;
        tris.push(b);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tri(id: u32, f: f32) -> PackedTri {
        let uv = [[0., 0.], [1., 0.], [0., 1.]];
        let n = [0., 0., 1.];
        PackedTri {
            v0: [1., -2., 3.],
            e1: [f, 0., 0.],
            e2: [0., f, 0.],
            geo_n: n,
            n0: n,
            n1: n,
            n2: n,
            uv0: uv[0],
            uv1: uv[1],
            uv2: uv[2],
            extra_uv: uv,
            mat_idx: id,
            obj_idx: id,
        }
    }
    #[test]
    fn area_winding_and_surface_coordinates_survive_both_orders() {
        let a = tri(0, 2.);
        let b = tri(1, 1.);
        for mut tris in [vec![a, b], vec![b, a]] {
            assert_eq!(partition(&mut tris, &[Material::default(), Material::default()]), 1);
            assert!(tris.contains(&b));
            let mut total = 0.;
            for t in tris {
                let det = t.e1[0] * t.e2[1] - t.e1[1] * t.e2[0];
                assert!(det > 0.);
                total += det;
                if t.obj_idx == 0 {
                    for (e, uv) in [[0.; 3], t.e1, t.e2].into_iter().zip([t.uv0, t.uv1, t.uv2]) {
                        assert_eq!(uv, [(t.v0[0] + e[0] - 1.) / 2., (t.v0[1] + e[1] + 2.) / 2.]);
                    }
                    assert_eq!(t.extra_uv, [t.uv0, t.uv1, t.uv2]);
                }
            }
            assert_eq!(total, 4.);
        }
    }
    #[test]
    fn ambiguous_or_nonplanar_geometry_is_unchanged() {
        let a = tri(0, 2.);
        let b = tri(1, 1.);
        let m = [Material::default(), Material::default(), Material::default()];
        for other in [
            PackedTri {
                v0: [1., -2., 3.000001],
                ..b
            },
            PackedTri {
                e1: [1., 0., 1e-8],
                ..b
            },
            PackedTri {
                e1: b.e2,
                e2: b.e1,
                ..b
            },
            PackedTri { obj_idx: 0, ..b },
            tri(1, 2.),
        ] {
            let mut v = vec![a, other];
            assert_eq!(partition(&mut v, &m), 0);
            assert_eq!(v, vec![a, other]);
        }
        assert_eq!(partition(&mut vec![a, b, tri(2, 0.5)], &m), 0);
    }
    #[test]
    fn smoothed_rim_keeps_linear_normals_until_shading() {
        let outer = PackedTri {
            n1: [0., 1., 0.],
            n2: [1., 0., 0.],
            ..tri(0, 2.)
        };
        let mut v = vec![outer, tri(1, 1.)];
        assert_eq!(partition(&mut v, &[Material::default(), Material::default()]), 1);
        assert_eq!(v[0].n0, [0., 0.5, 0.5]);
        assert_eq!(v[2].n0, v[0].n0);
        assert_eq!(v[2].n1, outer.n2);
        assert_eq!(v[2].n2, [0.5, 0., 0.5]);
    }
    #[test]
    fn preserve_glass_cutouts_hidden_faces_and_emitters() {
        for bad in [
            Material {
                transmission: 0.9,
                ..Material::default()
            },
            Material {
                ray_hidden: 1,
                ..Material::default()
            },
            Material {
                alpha: 0.999,
                ..Material::default()
            },
            Material {
                emission: [1.; 3],
                emission_strength: 1.,
                ..Material::default()
            },
        ] {
            assert_eq!(
                partition(&mut vec![tri(0, 2.), tri(1, 1.)], &[bad, Material::default()]),
                0
            );
        }
    }
}
