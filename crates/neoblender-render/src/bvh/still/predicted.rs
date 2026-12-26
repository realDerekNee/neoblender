//! Exact input records for stills too large to retain a traversal vertex array.
//! Adjacent triangles in a strip often share an origin and have the same
//! edge in opposite slots. Grid components also repeat every other face.

use super::{Bvh, PackedNode, PackedTri};
use crate::bvh::reorder_in_place;

type Tags = [u8; 3];

// Each component is +0, the previous triangle's corresponding component
// with edges exchanged, the one two triangles back, or a literal u32.
// This is an injective encoding: given the preceding two exact triangles
// every tag and literal determines exactly one bit pattern, including -0.
// Use the same encoder on a hit, comparing as we go without a decode buffer.
fn encode<'a>(
    input: impl Iterator<Item = &'a PackedTri>,
    mut tags: impl FnMut(Tags) -> bool,
    mut literal: impl FnMut(u32) -> bool,
) -> bool {
    let mut prev = [[0; 3]; 3];
    let mut older = prev;
    for t in input {
        let now = [t.v0, t.e1, t.e2].map(|v| v.map(f32::to_bits));
        let mut codes = [0u8; 3];
        for (k, last) in [0, 2, 1].into_iter().enumerate() {
            for (axis, &bits) in now[k].iter().enumerate() {
                let code = if bits == 0 {
                    0u8
                } else if bits == prev[last][axis] {
                    1
                } else if bits == older[k][axis] {
                    2
                } else {
                    if !literal(bits) {
                        return false;
                    }
                    3
                };
                codes[k] |= code << (2 * axis);
            }
        }
        if !tags(codes) {
            return false;
        }
        older = prev;
        prev = now;
    }
    true
}

pub(super) struct Predicted {
    core: bool,
    order: Box<[u32]>,
    nodes: Box<[PackedNode]>,
    tags: Box<[Tags]>,
    words: Box<[u32]>,
}

impl Predicted {
    pub(super) fn promising(raw: &[PackedTri], cap: usize) -> bool {
        // Reject nearly incompressible input cheaply. A sample can only
        // skip a capture, never authorize a hit. Even the smallest topology
        // and permutation need 6 bytes/face on top of the three tags.
        let sample = raw
            .chunks(raw.len().div_ceil(16).max(1))
            .flat_map(|c| c.iter().take(128));
        let mut faces = 0u64;
        let mut words = 0u64;
        encode(
            sample,
            |_| {
                faces += 1;
                true
            },
            |_| {
                words += 1;
                true
            },
        );
        words <= 8 * faces && (9 * faces + 4 * words) * raw.len() as u64 <= cap as u64 * faces
    }

    pub(super) fn capture(tree: &Bvh, order: Vec<u32>, core: bool, cap: usize) -> Option<Self> {
        if tree.nodes.len() > PackedNode::INDEX_MASK as usize + 1 {
            return None;
        }
        // Charge exact boxed lengths. CAP already reserves the Arc counters.
        let fixed = size_of::<Self>()
            + order.len() * (size_of::<u32>() + size_of::<Tags>())
            + tree.nodes.len() * size_of::<PackedNode>();
        let limit = cap.checked_sub(fixed)? / size_of::<u32>();

        // Delay allocation until the builder's primitive arena has gone
        // away. Recover original input order with one temporary u32/face.
        let mut inverse = vec![0u32; order.len()];
        for (i, &src) in order.iter().enumerate() {
            inverse[src as usize] = i as u32;
        }
        let mut tags = Vec::with_capacity(order.len());
        let mut words = Vec::with_capacity(limit.min(order.len() * 9));
        let ok = encode(
            inverse.iter().map(|&i| &tree.tris[i as usize]),
            |code| {
                tags.push(code);
                true
            },
            |bits| {
                // The first occurrence of any nonfinite value must be literal.
                if words.len() == limit || !f32::from_bits(bits).is_finite() {
                    return false;
                }
                words.push(bits);
                true
            },
        );
        if !ok {
            return None;
        }
        drop(inverse);
        Some(Self {
            core,
            order: order.into_boxed_slice(),
            tags: tags.into_boxed_slice(),
            words: words.into_boxed_slice(),
            nodes: PackedNode::collect(&tree.nodes)?,
        })
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>()
            + size_of_val(self.order.as_ref())
            + size_of_val(self.nodes.as_ref())
            + size_of_val(self.tags.as_ref())
            + size_of_val(self.words.as_ref())
    }

    pub(super) fn matches(&self, raw: &[PackedTri], core: bool) -> bool {
        let mut tags = self.tags.iter();
        let mut words = self.words.iter();
        self.core == core
            && self.order.len() == raw.len()
            && encode(
                raw.iter(),
                |code| tags.next() == Some(&code),
                |bits| words.next() == Some(&bits),
            )
            && tags.len() == 0
            && words.len() == 0
    }

    pub(super) fn restore(&self, mut tris: Vec<PackedTri>) -> Bvh {
        // Mutate only the new shading records after complete validation.
        // A scratch permutation avoids a second million-face triangle array.
        reorder_in_place(&mut tris, &mut self.order.to_vec());
        let nodes = PackedNode::expand(&self.nodes, &tris, self.core);
        Bvh { nodes, tris }
    }
}
