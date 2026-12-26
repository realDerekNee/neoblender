//! A scratch-memory cap alone cannot bound one large curve BLAS build.
//! Keep every strand intact, including its Catmull-Rom endpoints and root.
use super::{MTLAccelerationStructureInstanceDescriptor as Descriptor, Result, Shape};
use std::{collections::BTreeMap, ops::Range};

// Limit the input to one command, not just one acceleration structure.
// This leaves room for small meshes sharing its encoder.
pub(super) const BUILD_SEGMENTS: u32 = super::build_budget::SEGMENTS;
type Parts = BTreeMap<u32, Range<u32>>;

// Preserve all original asset and placement indices for edits and motion.
pub(super) fn partition(assets: &mut Vec<Shape>) -> Result<Parts> {
    let mut parts = Parts::new();
    for id in 0..assets.len() {
        let s = assets[id];
        if s.stride < 4 {
            continue;
        }
        let limit = BUILD_SEGMENTS / (s.stride - 3);
        if limit == 0 {
            return Err("single strand exceeds curve build budget".into());
        }
        if s.count <= limit {
            continue;
        }
        let n = s.count.div_ceil(limit);
        if assets.len() + n as usize - 1 > 32768 {
            return Err("curve asset budget".into());
        }
        let chunk = s.count.div_ceil(n);
        assets[id].count = chunk;
        let first = assets.len() as u32;
        for i in (chunk..s.count).step_by(chunk as usize) {
            let offset = i.checked_mul(s.stride).ok_or("curve span")?;
            assets.push(Shape {
                base: s.base.checked_add(offset).ok_or("curve point offset")?,
                channel: s.channel.checked_add(i).ok_or("curve root offset")?,
                count: chunk.min(s.count - i),
                ..s
            });
        }
        parts.insert(id as u32, first..assets.len() as u32);
    }
    Ok(parts)
}

pub(super) fn expand(
    parts: &Parts,
    descriptors: &mut Vec<Descriptor>,
    records: &[u8],
    copies: &mut Vec<(u32, u32)>,
) -> Result<Vec<u8>> {
    let mut out = records.to_vec();
    for (src, record) in records.chunks_exact(64).enumerate() {
        let mut desc = descriptors[src];
        if let Some(range) = parts.get(&desc.accelerationStructureIndex) {
            for mesh in range.clone() {
                if descriptors.len() >= 2_000_000 {
                    return Err("curve placement budget".into());
                }
                copies.push((src as u32, descriptors.len() as u32));
                desc.accelerationStructureIndex = mesh;
                descriptors.push(desc);
                out.extend_from_slice(&record[..48]);
                out.extend_from_slice(&(mesh as f32).to_le_bytes());
                out.extend_from_slice(&record[52..]);
            }
        }
    }
    Ok(out)
}

type Root = ([f32; 3], usize);

// Keeping the export order can put every BLAS over the whole emitter.
// Partition along the widest axis at each level, on whole-strand boundaries.
fn split(keys: &mut [Root], chunk: usize) {
    if keys.len() <= chunk {
        return;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (p, _) in keys.iter() {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let span = |i: usize| hi[i] - lo[i];
    let axis = (0..3).max_by(|&i, &j| span(i).total_cmp(&span(j))).unwrap();
    let mid = keys.len().div_ceil(chunk) / 2 * chunk;
    keys.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]).then(a.1.cmp(&b.1)));
    let (left, right) = keys.split_at_mut(mid);
    split(left, chunk);
    split(right, chunk);
}

fn reorder(points: &mut [u8], arcs: &mut [u8], roots: &mut [u8], stride: usize, chunk: usize) {
    let mut keys: Vec<Root> = points
        .chunks_exact(stride * 16)
        .enumerate()
        .map(|(i, p)| {
            let root = std::array::from_fn(|axis| {
                let start = 16 + axis * 4;
                f32::from_le_bytes(p[start..start + 4].try_into().unwrap())
            });
            (root, i)
        })
        .collect();
    split(&mut keys, chunk);
    for (buf, width) in [(points, 16 * stride), (arcs, 4 * stride), (roots, 32)] {
        let source = buf.to_vec();
        for (dest, (_, i)) in buf.chunks_exact_mut(width).zip(&keys) {
            dest.copy_from_slice(&source[i * width..][..width]);
        }
    }
}

// All three streams are private uploads. If two assets share storage,
// leave their index order intact so either can address the original data.
pub(super) fn cluster(
    assets: &[Shape],
    parts: &Parts,
    points: &mut super::Buffer,
    arcs: &mut super::Buffer,
    roots: &mut super::Buffer,
) -> Result<()> {
    let mut curves: Vec<_> = assets.iter().filter(|s| s.stride >= 4).collect();
    curves.sort_unstable_by_key(|s| s.base);
    if curves
        .windows(2)
        .any(|w| w[0].base as u64 + w[0].stride as u64 * w[0].count as u64 > w[1].base as u64)
    {
        return Ok(());
    }
    curves.sort_unstable_by_key(|s| s.channel);
    if curves
        .windows(2)
        .any(|w| w[0].channel as u64 + w[0].count as u64 > w[1].channel as u64)
    {
        return Ok(());
    }
    for (&id, range) in parts {
        let s = assets[id as usize];
        let count = s.count + range.clone().map(|j| assets[j as usize].count).sum::<u32>();
        let n = count.checked_mul(s.stride).ok_or("curve span")?;
        reorder(
            super::region(points, s.base, n, 16)?,
            super::region(arcs, s.base, n, 4)?,
            super::region(roots, s.channel, count, 32)?,
            s.stride as usize,
            s.count as usize,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::{instance, IDENTITY};
    use super::*;

    #[test]
    fn spatial_groups_keep_each_strands_attributes_and_endpoints() {
        // The first coordinate alternates between two distant emitters.
        let mut points = Vec::new();
        let mut arcs = Vec::new();
        let mut roots = Vec::new();
        for i in 0u8..10 {
            for k in 0u8..7 {
                for v in [((i % 2) as f32) * 100., i as f32, k as f32, 0.5] {
                    points.extend(v.to_le_bytes());
                }
                arcs.extend([i, k, 0, 0]);
            }
            roots.extend([i; 32]);
        }
        let before = points.clone();
        reorder(&mut points, &mut arcs, &mut roots, 7, 5);
        let mut seen = [false; 10];
        for (j, root) in roots.chunks_exact(32).enumerate() {
            let i = root[0] as usize;
            assert_eq!(i % 2, j / 5);
            assert!(!seen[i]);
            seen[i] = true;
            assert_eq!(root, [i as u8; 32]);
            assert_eq!(&points[j * 112..][..112], &before[i * 112..][..112]);
            for k in 0..7 {
                assert_eq!(&arcs[(j * 7 + k) * 4..][..4], &[i as u8, k as u8, 0, 0]);
            }
        }
    }

    fn shape(stride: u32, count: u32) -> Shape {
        Shape {
            base: 7,
            channel: 11,
            mat: 5,
            stride,
            count,
        }
    }

    #[test]
    fn partition_covers_each_control_point_and_root_once() {
        for stride in [4, 7, 19, 35, 67, 1027] {
            let capacity = BUILD_SEGMENTS / (stride - 3);
            for count in [1, capacity, capacity + 1, 3 * capacity + 5] {
                let strand = shape(stride, count);
                let mut assets = vec![shape(0, 7), strand, shape(4, 1)];
                let parts = partition(&mut assets).unwrap();
                assert_eq!(parts.is_empty(), count <= capacity);
                assert_eq!(assets[0].count, 7);
                assert_eq!(assets[2].count, 1);
                let mut cursor = 0;
                for id in std::iter::once(1).chain(parts.get(&1).cloned().unwrap_or_default()) {
                    let slice = assets[id as usize];
                    assert!(slice.count > 0 && slice.count * (stride - 3) <= BUILD_SEGMENTS);
                    assert_eq!(slice.base, strand.base + stride * cursor);
                    assert_eq!(slice.channel, strand.channel + cursor);
                    assert_eq!((slice.mat, slice.stride), (strand.mat, stride));
                    cursor += slice.count;
                }
                assert_eq!(cursor, count);
            }
        }
    }

    #[test]
    fn every_copy_preserves_placement_attributes_and_tracks_its_pose_source() {
        let mut assets = vec![shape(0, 4), shape(4, BUILD_SEGMENTS + 1)];
        let parts = partition(&mut assets).unwrap();
        let mut desc: Vec<_> = [1, 0, 1].map(|id| instance(id, [0.; 3], IDENTITY)).into();
        let mut records = [0u8; 192];
        for (i, d) in desc.iter_mut().enumerate() {
            d.mask = (i + 1) as u32;
            records[64 * i..64 * i + 64].fill(i as u8);
        }
        let mut copies = Vec::new();
        let expanded = expand(&parts, &mut desc, &records, &mut copies).unwrap();
        assert_eq!(copies, [(0, 3), (2, 4)]);
        assert_eq!(&expanded[..192], &records);
        for (src, dst) in copies {
            assert_eq!(desc[dst as usize].mask, desc[src as usize].mask);
            assert_eq!(desc[dst as usize].accelerationStructureIndex, 2);
            let mut expected = [src as u8; 64];
            expected[48..52].copy_from_slice(&2f32.to_le_bytes());
            assert_eq!(&expanded[dst as usize * 64..][..64], &expected);
        }
    }
}
