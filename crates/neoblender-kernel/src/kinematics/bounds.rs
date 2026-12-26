//! Exact rigid bounds for measurement, camera framing and playback.
//!
//! Transforming the corners of a mesh's local box invents points when a
//! part rotates or shears. Project the actual vertices instead. All reuse
//! is scoped to an immutable scene borrow. Skinning bypasses this cache.
use neoblender_ir::{Aabb, Mat4, SceneObservation, TriMesh, Vec3};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct RigidBounds<'s> {
    measured: Option<&'s SceneObservation>,
    entries: HashMap<&'s str, Entry>,
}

#[derive(Default)]
struct Entry {
    local: Option<Aabb>,
    last: Option<(Mat4, Aabb)>,
    blocks: Index,
    scans: u8,
}

const BLOCK: usize = 32;
const INDEX_AT: usize = 4096;

impl<'s> RigidBounds<'s> {
    pub(super) fn new(measured: Option<&'s SceneObservation>) -> Self {
        Self {
            measured,
            ..Self::default()
        }
    }
    pub(super) fn get(&mut self, id: &'s str, mesh: &TriMesh, world: &Mat4) -> Aabb {
        let m = &world.cols;
        if mesh.positions.len() < 32 || m[0][3] != 0. || m[1][3] != 0. || m[2][3] != 0. || m[3][3] != 1. {
            return mesh.transformed_aabb(world);
        }
        let entry = self.entries.entry(id).or_default();
        if m[0][1] == 0. && m[0][2] == 0. && m[1][0] == 0. && m[1][2] == 0. && m[2][0] == 0. && m[2][1] == 0. {
            let local = entry.local.get_or_insert_with(|| {
                self.measured
                    .and_then(|stats| stats.local_bounds(id))
                    .unwrap_or_else(|| mesh.aabb())
            });
            if !local.is_valid() {
                return Aabb::EMPTY;
            }
            let lo = world.transform_point(local.min);
            let hi = world.transform_point(local.max);
            return Aabb {
                min: lo.min(hi),
                max: lo.max(hi),
            };
        }
        // Keep translation separate, just like the last addition in
        // Mat4::transform_point. Instances often differ only in position.
        let offset = Vec3::new(m[3][0], m[3][1], m[3][2]);
        let mut linear = *world;
        linear.cols[3] = [0., 0., 0., 1.];
        let bounds = match entry.last {
            Some((previous, b)) if previous == linear => b,
            // Three or fewer distinct orientations are common for a
            // one-off check or a mirrored pair. Avoid paying to index them.
            Some(_) if mesh.positions.len() >= INDEX_AT && entry.scans >= 3 => {
                if entry.blocks.boxes.is_empty() {
                    entry.blocks = Index::build(&mesh.positions);
                }
                project(&mesh.positions, &entry.blocks, &linear)
            }
            _ => {
                entry.scans = entry.scans.saturating_add(1);
                mesh.transformed_aabb(&linear)
            }
        };
        entry.last = Some((linear, bounds));
        Aabb {
            min: bounds.min + offset,
            max: bounds.max + offset,
        }
    }
}

// Leaves normally refer to contiguous vertex blocks. If those blocks
// span most of the part (e.g. unsorted imports), cluster indices by a
// coarse Morton code instead. The mesh is neither modified nor copied.
#[derive(Default)]
struct Index {
    boxes: Vec<Aabb>,
    order: Vec<u32>,
}

impl Index {
    fn build(points: &[[f64; 3]]) -> Self {
        let count = points.len().div_ceil(BLOCK);
        let mut index = Self {
            boxes: vec![Aabb::EMPTY; count * 2],
            order: Vec::new(),
        };
        for (b, chunk) in index.boxes[count..].iter_mut().zip(points.chunks(BLOCK)) {
            for &p in chunk {
                b.expand_point(Vec3::from_array(p));
            }
        }
        index.finish();
        let root = index.boxes[1];
        let sum: f64 = index.boxes[count..].iter().map(Aabb::surface_area).sum();
        if points.len() <= u32::MAX as usize && sum > 0.25 * count as f64 * root.surface_area() {
            index.order = spatial_order(points, root);
            for (b, ids) in index.boxes[count..].iter_mut().zip(index.order.chunks(BLOCK)) {
                *b = Aabb::EMPTY;
                for &id in ids {
                    b.expand_point(Vec3::from_array(points[id as usize]));
                }
            }
            index.finish();
        }
        index
    }

    fn finish(&mut self) {
        let boxes = &mut self.boxes;
        for i in (1..boxes.len() / 2).rev() {
            boxes[i] = boxes[i * 2].merge(&boxes[i * 2 + 1]);
        }
    }
}

fn spatial_order(points: &[[f64; 3]], bounds: Aabb) -> Vec<u32> {
    // Interleave four bits per axis. Quantization affects visit order
    // only. Every support value below comes from an original vertex.
    fn spread(i: usize) -> usize {
        (i & 1) | ((i & 2) << 2) | ((i & 4) << 4) | ((i & 8) << 6)
    }
    let low = bounds.min.to_array();
    let scale = bounds.size().to_array().map(|v| if v > 0. { 16. / v } else { 0. });
    let key = |p: &[f64; 3]| {
        let axis = |i: usize| spread((((p[i] - low[i]) * scale[i]) as usize).min(15));
        axis(0) | (axis(1) << 1) | (axis(2) << 2)
    };
    let mut offsets = vec![0usize; 4096];
    for p in points {
        offsets[key(p)] += 1;
    }
    let mut pos = 0;
    for count in &mut offsets {
        pos += std::mem::replace(count, pos);
    }
    let mut order = vec![0; points.len()];
    for (i, p) in points.iter().enumerate() {
        let next = &mut offsets[key(p)];
        order[*next] = i as u32;
        *next += 1;
    }
    order
}

fn project(points: &[[f64; 3]], index: &Index, linear: &Mat4) -> Aabb {
    let mut lo = [0.; 3];
    let mut hi = [0.; 3];
    for axis in 0..3 {
        let direction = [linear.cols[0][axis], linear.cols[1][axis], linear.cols[2][axis]];
        hi[axis] = support(points, index, direction);
        lo[axis] = -support(points, index, direction.map(|v| -v));
    }
    Aabb {
        min: Vec3::from_array(lo),
        max: Vec3::from_array(hi),
    }
}

fn support(points: &[[f64; 3]], index: &Index, d: [f64; 3]) -> f64 {
    // The extreme corner is an upper bound, not a vertex. Use the same
    // sequence of multiplies and adds at internal nodes and at the leaves.
    #[inline]
    fn upper(b: &Aabb, d: [f64; 3]) -> f64 {
        let x = if d[0] < 0. { b.min.x } else { b.max.x };
        let y = if d[1] < 0. { b.min.y } else { b.max.y };
        let z = if d[2] < 0. { b.min.z } else { b.max.z };
        d[0] * x + d[1] * y + d[2] * z
    }
    fn visit(i: usize, best: f64, points: &[[f64; 3]], index: &Index, d: [f64; 3]) -> f64 {
        let boxes = &index.boxes;
        let count = boxes.len() / 2;
        if i >= count {
            let start = (i - count) * BLOCK;
            let range = start..(start + BLOCK).min(points.len());
            let dot = |v: f64, p: &[f64; 3]| v.max(d[0] * p[0] + d[1] * p[1] + d[2] * p[2]);
            return if index.order.is_empty() {
                points[range].iter().fold(best, dot)
            } else {
                index.order[range]
                    .iter()
                    .fold(best, |v, &i| dot(v, &points[i as usize]))
            };
        }
        let j = i * 2;
        let a = upper(&boxes[j], d);
        let b = upper(&boxes[j + 1], d);
        let (first, next, limit) = if a >= b { (j, j + 1, b) } else { (j + 1, j, a) };
        let best = visit(first, best, points, index, d);
        if limit <= best {
            best
        } else {
            visit(next, best, points, index, d)
        }
    }
    if d.iter().filter(|&&v| v != 0.).count() <= 1 {
        return upper(&index.boxes[1], d);
    }
    visit(1, f64::NEG_INFINITY, points, index, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(order: bool, n: usize) {
        let mut mesh = TriMesh::default();
        for i in 0..n {
            let t = i as f64 / n as f64;
            let a = t * std::f64::consts::TAU;
            mesh.positions.push([a.cos(), (a * 3.).sin() * 0.4, a.sin() + t * 0.24]);
        }
        if !order {
            let mut state = 41u32;
            for i in (1..n).rev() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                mesh.positions.swap(i, (state as usize) % (i + 1));
            }
        }
        let mut cache = RigidBounds::default();
        for i in 0..40 {
            let t = (i / 2) as f64 * 0.13;
            let mut world = Mat4::IDENTITY;
            world.cols[0] = [t.cos(), t.sin(), 0., 0.];
            world.cols[1] = [t.sin(), -t.cos(), 0., 0.];
            world.cols[2] = [0.37 * t, -0.09 * t, if i % 6 == 0 { 0. } else { 3. }, 0.];
            world.cols[3] = [0.07 * i as f64, 100_000_000.123, -2.3, 1.];
            // Non-affine input must never enter the projection hierarchy.
            if i == 39 {
                world.cols[1][3] = 0.001;
            }
            let mut expected = Aabb::EMPTY;
            for &p in &mesh.positions {
                expected.expand_point(world.transform_point(Vec3::from_array(p)));
            }
            assert_eq!(
                cache.get("m", &mesh, &world),
                expected,
                "count={n}, ordered={order}, step={i}"
            );
        }
        if n >= INDEX_AT {
            let blocks = &cache.entries["m"].blocks;
            assert!(!blocks.boxes.is_empty());
            assert_eq!(blocks.order.is_empty(), order);
        }
    }

    #[test]
    fn bounds_preserve_vertex_extrema_across_reflections_shear_offsets_and_scrambled_imports() {
        for n in [0, 1, 31, 32, INDEX_AT - 1, INDEX_AT, INDEX_AT + 1, INDEX_AT * 2 + 47] {
            check(true, n);
            check(false, n);
        }
    }
}
