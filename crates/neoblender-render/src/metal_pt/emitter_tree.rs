//! A spatial light tree over contiguous runs of emissive triangles.
//! One shared tree supports point-dependent draws and reverse MIS PDFs.
//! The primitive index and triangle-to-emitter table never change.
use super::{slice_bytes, MeshL};
use crate::bvh::PackedTri;
use crate::envmap::build_alias_table;

pub(super) const MIN_LIGHTS: usize = 512;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Node {
    center: [f32; 3],
    power: f32,
    radius2: f32,
    parent: u32,
    start: u32,
    count: u32,
}

const _: () = assert!(std::mem::size_of::<Node>() == 32);

fn d2(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn branch(nodes: &mut Vec<Node>, i: usize, group: &mut [Node], lights: &mut [MeshL]) {
    if group.len() == 1 {
        let leaf = group[0];
        let run = &mut lights[leaf.start as usize..(leaf.start + leaf.count) as usize];
        for ml in run {
            ml._pad1 = i as u32;
        }
        nodes[i] = Node {
            parent: nodes[i].parent,
            ..leaf
        };
        return;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut power = 0.;
    for n in group.iter() {
        let radius = n.radius2.sqrt();
        power += n.power;
        for k in 0..3 {
            lo[k] = lo[k].min(n.center[k] - radius);
            hi[k] = hi[k].max(n.center[k] + radius);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap();
    let mid = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
    group.sort_by(|a, b| a.center[axis].total_cmp(&b.center[axis]));
    let split = group.partition_point(|n| n.center[axis] < mid[axis]);
    // Bound depth even for many coincident sources.
    let split = if split < group.len().div_ceil(4) || group.len() - split < group.len().div_ceil(4) {
        group.len() / 2
    } else {
        split
    };
    let first = nodes.len();
    nodes[i] = Node {
        center: mid,
        power,
        radius2: d2(mid, lo),
        parent: nodes[i].parent,
        start: first as u32,
        count: 0,
    };
    nodes.extend(
        [Node {
            parent: i as u32,
            ..Node::default()
        }; 2],
    );
    let (a, b) = group.split_at_mut(split);
    branch(nodes, first, a, lights);
    branch(nodes, first + 1, b, lights);
}

pub(super) fn build(tris: &[PackedTri], lights: &mut [MeshL], radius: f32) -> Option<Vec<u8>> {
    // Keep nearby triangles of one object and material together. The
    // scale is relative to the enclosing emitter sphere, in world space.
    if lights.len() < MIN_LIGHTS || lights.len() > u32::MAX as usize || !radius.is_finite() || radius <= 0. {
        return None;
    }
    let leaf_width = 0.007 * radius;
    let softness = 0.25;
    let mut groups = Vec::new();
    let mut weights = Vec::with_capacity(lights.len());
    let mut start = 0;
    while start < lights.len() {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut sum = 0.;
        let head = tris.get(lights[start].tri as usize)?;
        let mut end = start;
        for l in &lights[start..] {
            let t = tris.get(l.tri as usize)?;
            if head.obj_idx != t.obj_idx || t.mat_idx != head.mat_idx {
                break;
            }
            let (a, b) = t.aabb();
            if !a.iter().chain(b.iter()).all(|v| v.is_finite() && v.abs() <= 1e15) {
                return None;
            }
            let next_lo = std::array::from_fn(|k| lo[k].min(a[k]));
            let next_hi = std::array::from_fn(|k| hi[k].max(b[k]));
            if end > start && d2(next_lo, next_hi) > leaf_width * leaf_width {
                break;
            }
            lo = next_lo;
            hi = next_hi;
            let w = l.area * (0.2126 * l.le[0] + 0.7152 * l.le[1] + 0.0722 * l.le[2]).max(1e-8);
            if !w.is_finite() || w <= 0. || w > 1e20 {
                return None;
            }
            weights.push(w);
            sum += w;
            end += 1;
        }
        let center = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
        groups.push(Node {
            center,
            power: sum,
            radius2: d2(center, lo),
            start: start as u32,
            count: (end - start) as u32,
            parent: 0,
        });
        if groups.len() > 8192 {
            return None;
        }
        start = end;
    }
    if groups.len() < 2 || !weights.iter().sum::<f32>().is_finite() {
        return None;
    }
    // No fallback after this point. Encode the within-leaf probability
    // and a parent pointer in each light, retaining all global indices.
    let mut alias = Vec::with_capacity(lights.len());
    for group in &groups {
        let start = group.start as usize;
        let end = start + group.count as usize;
        for (l, w) in lights[start..end].iter_mut().zip(&weights[start..end]) {
            l.pm = *w / group.power;
        }
        for mut entry in build_alias_table(&weights[start..end]) {
            entry.alias += group.start;
            alias.push(entry);
        }
    }
    let mut nodes = vec![Node::default()];
    branch(&mut nodes, 0, &mut groups, lights);
    for n in &mut nodes {
        n.radius2 *= softness;
    }
    if super::timing() {
        eprintln!("NB_STAGE emitter_nodes {}", nodes.len());
    }
    // The Metal binding starts with exactly n_mesh 8-byte alias entries.
    // Each node in the suffix has a 32-byte stride (packed_float3 center).
    Some([slice_bytes(&alias), slice_bytes(&nodes)].concat())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envmap::AliasEntry;

    fn scene() -> (Vec<PackedTri>, Vec<MeshL>) {
        let mut tris = Vec::new();
        let mut lights = Vec::new();
        for i in 0..MIN_LIGHTS {
            let key = ((i / 8) * 31) % (MIN_LIGHTS / 8);
            tris.push(PackedTri {
                v0: [key as f32, 0., 0.],
                e1: [0.05, 0., 0.],
                e2: [0., 0.05, 0.],
                n0: [0., 0., 1.],
                n1: [0., 0., 1.],
                n2: [0., 0., 1.],
                geo_n: [0., 0., 1.],
                uv0: [0.; 2],
                uv1: [0.; 2],
                uv2: [0.; 2],
                extra_uv: [[0.; 2]; 3],
                mat_idx: 0,
                obj_idx: key as u32,
            });
            lights.push(MeshL {
                tri: i as u32,
                area: 0.00125,
                pm: 1. / MIN_LIGHTS as f32,
                _pad1: 0,
                le: [(1 + i % 7) as f32; 4],
            });
        }
        (tris, lights)
    }

    #[test]
    fn rejects_invalid_and_single_group_without_mutating_the_alias_table() {
        let (mut tris, mut lights) = scene();
        let before = slice_bytes(&lights).to_vec();
        assert!(build(&tris, &mut lights[..MIN_LIGHTS - 1], 32.).is_none());
        assert!(build(&tris, &mut lights, f32::NAN).is_none());
        tris[51].v0[0] = f32::NAN;
        assert!(build(&tris, &mut lights, 32.).is_none());
        for t in &mut tris {
            t.obj_idx = 0;
            t.v0 = [0.; 3];
        }
        assert!(build(&tris, &mut lights, 32.).is_none());
        assert_eq!(before, slice_bytes(&lights));
    }

    #[test]
    fn alias_draw_and_reverse_hit_have_identical_support_and_mass() {
        let (tris, mut lights) = scene();
        let blob = build(&tris, &mut lights, 32.).unwrap();
        let (a, t) = blob.split_at(lights.len() * 8);
        // The GPU receives the same contiguous byte sequence without any
        // padding after the alias records. All field bit patterns are valid.
        let nodes: Vec<Node> = t
            .chunks_exact(32)
            .map(|v| unsafe { v.as_ptr().cast::<Node>().read_unaligned() })
            .collect();
        assert_eq!(nodes.len(), 2 * MIN_LIGHTS / 8 - 1);
        let entries: Vec<AliasEntry> = a
            .chunks_exact(8)
            .map(|v| unsafe { v.as_ptr().cast::<AliasEntry>().read_unaligned() })
            .collect();
        for p in [[0., 1., 0.], [41., 0.01, 0.], [1e5, 42., 1.]] {
            let q = |i: usize| {
                let w = |n: Node| n.power / (d2(p, n.center) + n.radius2).max(1e-9);
                let first = nodes[i].start as usize;
                (w(nodes[first]) / (w(nodes[first]) + w(nodes[first + 1]))).clamp(0.005, 0.995)
            };
            let mut path = vec![1.; nodes.len()];
            let mut pdf = vec![0.; lights.len()];
            for (i, n) in nodes.iter().enumerate() {
                let first = n.start as usize;
                if n.count == 0 {
                    path[first] = path[i] * q(i);
                    path[first + 1] = path[i] * (1. - q(i));
                } else {
                    for j in first..first + n.count as usize {
                        let e = entries[j];
                        assert_eq!(lights[j]._pad1, i as u32);
                        assert_eq!(lights[e.alias as usize]._pad1, i as u32);
                        pdf[j] += path[i] * e.prob / n.count as f32;
                        pdf[e.alias as usize] += path[i] * (1. - e.prob) / n.count as f32;
                    }
                }
            }
            assert!((pdf.iter().sum::<f32>() - 1.).abs() < 2e-6);
            for (j, l) in lights.iter().enumerate() {
                assert_eq!(l.tri as usize, j);
                let mut reverse = l.pm;
                let mut i = l._pad1 as usize;
                while i != 0 {
                    let parent = nodes[i].parent as usize;
                    reverse *= if nodes[parent].start as usize == i {
                        q(parent)
                    } else {
                        1. - q(parent)
                    };
                    i = parent;
                }
                assert!(pdf[j] > 0. && (reverse / pdf[j] - 1.).abs() < 2e-6);
            }
        }
    }
}
