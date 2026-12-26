//! Broad phase for indirect rays hitting analytic emitters on the CPU.
//!
//! Light selection and MIS still use all lights. Here delta emitters have no
//! surface to hit. Cull finite lights against a spatial tree *without* sorting
//! the actual contributions: order matters for float sums and the first AOV.
//! Up to 64 source IDs share one result word, so even coincident lights need
//! no per-ray allocation, candidate limit or fallback sort.

use super::{dot, sub, AnalyticLight, LightShape, MAX_LOCAL_LIGHTS, PANEL_BLOCK};
use crate::bvh::{ray_faces, ray_inverse};

pub(super) struct Index {
    direct: u64,
    blocks: Vec<Block>,
    panels: Vec<Vec<Option<Panel>>>,
}

// The local distribution only needs the center, orientation and two
// fixed scalar factors. Keep the direction-dependent part per sample.
pub(super) struct Panel {
    c: [f32; 3],
    n: [f32; 3],
    min_d2: f32,
    flux: f32,
}
impl Panel {
    fn from_light(l: &AnalyticLight) -> Option<Self> {
        let LightShape::Rect { c, n, lu, lv, .. } = l.shape else {
            return None;
        };
        let area = lu * lv;
        // RMS flux treats all three film channels symmetrically.
        Some(Self {
            c,
            n,
            min_d2: 0.25 * area,
            flux: (dot(l.le, l.le) / 3.).sqrt() * area,
        })
    }

    #[inline]
    pub(super) fn weight(&self, p: [f32; 3]) -> f32 {
        let to = sub(p, self.c);
        let front = dot(to, self.n);
        if front <= 0. {
            return 0.;
        }
        let d2 = dot(to, to);
        let projected = (front / d2.max(1e-20).sqrt()).max(0.05);
        self.flux * projected / d2.max(self.min_d2)
    }
}

struct Block {
    base: usize,
    always: u64,
    nodes: Vec<Node>,
}

struct Bounds {
    center: [f32; 3],
    half: [f32; 3],
    bit: u64,
}

struct Node {
    lo: [f32; 3],
    hi: [f32; 3],
    after: usize,
    mask: u64,
}

impl Index {
    pub(super) fn build(lights: &[AnalyticLight]) -> Self {
        let mut index = Self {
            direct: 0,
            blocks: Vec::new(),
            panels: Vec::new(),
        };
        // Mesh and world lighting may add two distribution entries.
        if lights.len() + 2 > MAX_LOCAL_LIGHTS {
            index.panels = lights
                .chunks(PANEL_BLOCK)
                .map(|chunk| {
                    if chunk.iter().any(|l| matches!(l.shape, LightShape::Rect { .. })) {
                        chunk.iter().map(Panel::from_light).collect()
                    } else {
                        Vec::new()
                    }
                })
                .collect();
        }
        for (i, chunk) in lights.chunks(64).enumerate() {
            let mut always = 0;
            let mut bounds = Vec::new();
            for (j, l) in chunk.iter().enumerate() {
                let bit = 1u64 << j;
                let (center, half) = match l.shape {
                    LightShape::Rect { c, u, v, lu, lv, .. } => {
                        (c, std::array::from_fn(|k| (u[k].abs() * lu + v[k].abs() * lv) * 0.5))
                    }
                    // A point light faces the original scattering position.
                    // Its disk has the same radius for every orientation.
                    LightShape::Point { p, r, spot: None } if r > 0. => (p, [r; 3]),
                    LightShape::Sun { cos_half, .. } if cos_half < 1. => {
                        always |= bit;
                        continue;
                    }
                    _ => continue,
                };
                if lights.len() <= MAX_LOCAL_LIGHTS || !center.iter().chain(&half).all(|x| x.is_finite()) {
                    always |= bit;
                } else {
                    bounds.push(Bounds { center, half, bit });
                }
            }
            if lights.len() <= MAX_LOCAL_LIGHTS {
                index.direct = always;
            } else if !bounds.is_empty() || always != 0 {
                let mut nodes = Vec::with_capacity(bounds.len());
                if !bounds.is_empty() {
                    build(&mut nodes, &mut bounds);
                }
                index.blocks.push(Block {
                    base: i * 64,
                    always,
                    nodes,
                });
            }
        }
        index
    }

    pub(super) fn panels(&self, slot: usize) -> Option<&[Option<Panel>]> {
        let block = self.panels.get(slot / PANEL_BLOCK)?;
        (!block.is_empty()).then_some(block.as_slice())
    }

    #[inline]
    pub(super) fn candidates(&self, origin: [f32; 3], dir: [f32; 3], limit: f32) -> impl Iterator<Item = usize> + '_ {
        let mut mask = self.direct;
        let mut base = 0;
        let mut blocks = self.blocks.iter();
        let ray = (!self.blocks.is_empty()).then(|| Ray::new(origin, dir, limit));
        std::iter::from_fn(move || loop {
            if mask != 0 {
                let index = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                return Some(base + index);
            }
            let block = blocks.next()?;
            base = block.base;
            mask = block.intersect(ray.as_ref()?);
        })
    }
}

fn build(nodes: &mut Vec<Node>, items: &mut [Bounds]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut mask = 0;
    for b in items.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(b.center[k] - b.half[k]);
            hi[k] = hi[k].max(b.center[k] + b.half[k]);
        }
        mask |= b.bit;
    }
    // Dot products can lose precision on any axis when another
    // coordinate or the length of a rotated strip light is large.
    let extent = lo.iter().chain(&hi).fold(1.0_f32, |a, x| a.max(x.abs()));
    let pad = 64. * f32::EPSILON * extent;
    for k in 0..3 {
        lo[k] -= pad;
        hi[k] += pad;
    }
    let root = nodes.len();
    let leaf = items.len() <= 4;
    nodes.push(Node {
        lo,
        hi,
        after: root + 1,
        mask: if leaf { mask } else { 0 },
    });
    if !leaf {
        let axis = (0..3)
            .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
            .unwrap();
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| a.center[axis].total_cmp(&b.center[axis]));
        let (left, right) = items.split_at_mut(mid);
        build(nodes, left);
        build(nodes, right);
        // Preorder traversal skips an entire missed subtree without a stack.
        nodes[root].after = nodes.len();
    }
}

struct Ray {
    o: [f32; 3],
    inv: [f32; 3],
    pad: f32,
    limit: f32,
}
impl Ray {
    fn new(o: [f32; 3], dir: [f32; 3], limit: f32) -> Self {
        let pad = 64. * f32::EPSILON * o[0].abs().max(o[1].abs()).max(o[2].abs());
        Self {
            o,
            inv: ray_inverse(dir),
            pad,
            limit,
        }
    }

    #[inline]
    fn overlaps(&self, node: &Node) -> bool {
        let mut near = 0.0_f32;
        let mut far = self.limit;
        for i in 0..3 {
            let (front, back) = ray_faces(node.lo[i] - self.pad, node.hi[i] + self.pad, self.inv[i]);
            near = near.max((front - self.o[i]) * self.inv[i]);
            far = far.min((back - self.o[i]) * self.inv[i]);
        }
        near <= far
    }
}

impl Block {
    #[inline(never)]
    fn intersect(&self, ray: &Ray) -> u64 {
        let mut mask = self.always;
        let mut i = 0;
        while let Some(node) = self.nodes.get(i) {
            if ray.overlaps(node) {
                mask |= node.mask;
                i += 1;
            } else {
                i = node.after;
            }
        }
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pathtracer::{add, look_at_axes, make_frame, normalize, rect_intersect, round_light_hit, scale, sub};

    fn lamp(shape: LightShape) -> AnalyticLight {
        AnalyticLight::new(shape, [1.; 3], 0)
    }

    fn hits(l: &AnalyticLight, o: [f32; 3], d: [f32; 3], source: [f32; 3], limit: f32) -> bool {
        match l.shape {
            LightShape::Rect { c, u, v, lu, lv, n } => {
                rect_intersect(o, d, c, u, v, lu, lv, n).is_some_and(|t| t < limit)
            }
            _ => round_light_hit(l, o, d, source, limit).is_some(),
        }
    }

    #[test]
    fn parallel_rays_on_a_light_bound_keep_the_candidate() {
        let node = Node {
            lo: [0., 0., 1.],
            hi: [1., 1., 2.],
            after: 1,
            mask: 1,
        };
        for dx in [0., -0.] {
            let ray = |limit| Ray::new([0.; 3], [dx, -dx, 1.], limit);
            assert!(ray(1.).overlaps(&node));
            assert!(!ray(0.5).overlaps(&node));
        }
    }

    #[test]
    fn overlapping_disks_keep_source_order_and_do_not_truncate() {
        for count in [0, 1, 16, 17, 63, 64, 65, 127, 128, 129, 257, 1025] {
            let lights: Vec<_> = (0..count)
                .map(|i| {
                    lamp(LightShape::Point {
                        p: [1., 0., 3.],
                        r: if (64..128).contains(&i) || i % 7 == 0 { 0. } else { 1. },
                        spot: None,
                    })
                })
                .collect();
            let index = Index::build(&lights);
            let got: Vec<_> = index.candidates([0.; 3], [-0., 0., 1.], 4.).collect();
            let want: Vec<_> = (0..count).filter(|i| !(64..128).contains(i) && i % 7 != 0).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn spatial_culling_matches_exhaustive_hits_at_mixed_scales() {
        let mut random = 17u32;
        let mut next = || {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (random >> 8) as f32 / 8388608. - 1.
        };
        for scale_factor in [0.001, 1., 1e6] {
            let mut lights = Vec::new();
            let mut centers = Vec::new();
            for i in 0..197 {
                let c = [next(), next(), next()].map(|x| x * scale_factor);
                centers.push(c);
                let x = [next(), next(), next()];
                let shape = match i % 5 {
                    0 | 1 => {
                        let (u, v, n) = look_at_axes(c, add(c, scale(x, scale_factor)));
                        LightShape::Rect {
                            c,
                            u,
                            v,
                            n,
                            lu: 0.21 * scale_factor,
                            lv: 0.16 * scale_factor,
                        }
                    }
                    2 => LightShape::Point {
                        p: c,
                        r: 0.075 * scale_factor,
                        spot: None,
                    },
                    3 => LightShape::Point {
                        p: c,
                        r: 0.,
                        spot: None,
                    },
                    _ => {
                        let d = normalize(x);
                        LightShape::Sun {
                            d,
                            cos_half: if i % 2 == 0 { 1. } else { 0.98 },
                            frame: make_frame(d),
                        }
                    }
                };
                lights.push(lamp(shape));
            }
            let index = Index::build(&lights);
            let mut total = 0;
            for i in 0..3000 {
                let k = i % lights.len();
                let mut o = [next(), next(), next()].map(|x| x * 2. * scale_factor);
                let mut target = centers[k];
                if let LightShape::Rect { u, v, n, lu, lv, .. } = lights[k].shape {
                    // Aim at the center, corners and near-tangent grazing hits.
                    if i % 3 == 0 {
                        target = add(target, add(scale(u, lu * 0.5), scale(v, lv * 0.5)));
                    }
                    if i % 7 == 0 {
                        o = add(target, add(scale(u, scale_factor), scale(n, scale_factor * 1e-5)));
                    }
                }
                let d = if i % 17 == 0 {
                    [0., -0., 1.]
                } else {
                    normalize(sub(target, o))
                };
                let source = if i % 3 == 0 {
                    sub(o, scale(d, scale_factor * 0.5))
                } else {
                    o
                };
                let limit = if i % 4 == 0 { scale_factor } else { f32::INFINITY };
                let hit = |&j: &usize| hits(&lights[j], o, d, source, limit);
                let expected: Vec<_> = (0..lights.len()).filter(hit).collect();
                let got: Vec<_> = index.candidates(o, d, limit).filter(hit).collect();
                assert_eq!(got, expected, "scale={scale_factor} o={o:?} d={d:?} k={k}");
                total += got.len();
            }
            assert!(total > 1000);
        }
    }

    #[test]
    fn elongated_panels_near_a_distant_axis_keep_corner_hits() {
        let c = [0., 1.0e7, -5.];
        let (u, v, n) = look_at_axes(c, [0.25, 0.0, 0.6]);
        let lu = 2300.;
        let lv = 0.7;
        let lights: Vec<_> = (0..129)
            .map(|_| lamp(LightShape::Rect { c, u, v, n, lu, lv }))
            .collect();
        let index = Index::build(&lights);
        let mut count = 0;
        for x in [-0.5, -0.49, 0., 0.49, 0.5] {
            for y in [-0.5, -0.48, 0., 0.48, 0.5] {
                let target = add(c, add(scale(u, x * lu), scale(v, y * lv)));
                for o in [[0.; 3], add(target, scale(n, 4.)), [1.2e5, 1., 1.]] {
                    let d = normalize(sub(target, o));
                    let limit = f32::INFINITY;
                    if hits(&lights[0], o, d, o, limit) {
                        count += 1;
                        assert!(index.candidates(o, d, limit).eq(0..lights.len()));
                    }
                }
            }
        }
        assert!(count >= 12);
    }

    #[test]
    fn selection_blocks_include_partial_blocks_and_extra_entries() {
        let mut lights: Vec<_> = (0..PANEL_BLOCK)
            .map(|_| {
                lamp(LightShape::Point {
                    p: [0.; 3],
                    r: 0.,
                    spot: None,
                })
            })
            .collect();
        lights.push(lamp(LightShape::Rect {
            c: [0.; 3],
            u: [1., 0., 0.],
            v: [0., 1., 0.],
            lu: 1.,
            lv: 1.,
            n: [0., 0., -1.],
        }));
        let index = Index::build(&lights);
        assert!(index.panels(PANEL_BLOCK - 1).is_none());
        assert!(index.panels(PANEL_BLOCK).is_some());
        assert!(index.panels(PANEL_BLOCK + 2).is_some());
        assert!(index.panels(2 * PANEL_BLOCK).is_none());
    }
}
