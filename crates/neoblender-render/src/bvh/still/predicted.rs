//! Exact input records for stills too large to retain a traversal vertex array.
//! Adjacent triangles in a strip often share an origin and have the same
//! edge in opposite slots. Grid components also repeat every other face.

use super::{Bvh, PackedNode, PackedTri};
use crate::bvh::reorder_in_place;
use std::collections::HashMap;

type Tags = [u8; 3];
// The builder's input index is bounded by the same limit as a leaf.
// Three bytes keep the original permutation without retaining unused bits.
type InputIndex = [u8; 3];
const _: () = assert!(super::MAX_PREDICTED <= 1 << 24);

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
    order: Box<[InputIndex]>,
    nodes: Box<[PackedNode]>,
    tags: Box<[Tags]>,
    // A direct stream for most scenes. For large repeated meshes with
    // many more literals than distinct f32 values, store indices into the
    // exact bits instead. No lookup table survives capture.
    words: Box<[u32]>,
    indices: Box<[u16]>,
}

impl Predicted {
    pub(super) fn estimate(raw: &[PackedTri], cap: usize) -> Option<usize> {
        // Reject nearly incompressible input cheaply. A sample can only
        // skip a capture, never authorize a hit. Even the smallest topology
        // and permutation need 5 bytes/face on top of the three tags.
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
        let n = raw.len() as u64;
        // Even indexed literals need two bytes each. Do not try to
        // allocate a permutation for an unlikely fit.
        if faces == 0 || words > 8 * faces || (8 * faces + 2 * words) * n > cap as u64 * faces {
            return None;
        }
        Some((words * n).div_ceil(faces) as usize)
    }

    fn fixed_bytes(faces: usize, nodes: usize) -> usize {
        size_of::<Self>() + faces * (size_of::<InputIndex>() + size_of::<Tags>()) + nodes * size_of::<PackedNode>()
    }

    pub(super) fn try_capture(tree: &Bvh, order: Vec<u32>, core: bool, cap: usize, estimate: usize) -> Option<Self> {
        // The actual split count can leave too little space even for u16
        // literals. Allow a 5% margin for sample boundaries and variation.
        let available = cap.checked_sub(Self::fixed_bytes(order.len(), tree.nodes.len()))?;
        if estimate * size_of::<u16>() > available + available / 20 {
            return None;
        }
        Self::capture(tree, order, core, cap, estimate)
    }

    pub(super) fn capture(tree: &Bvh, order: Vec<u32>, core: bool, cap: usize, estimate: usize) -> Option<Self> {
        if tree.nodes.len() > PackedNode::INDEX_MASK as usize + 1 {
            return None;
        }
        // Charge exact boxed lengths. CAP already reserves the Arc counters.
        let mut remaining = cap.checked_sub(Self::fixed_bytes(order.len(), tree.nodes.len()))?;
        // Don't pay for a dictionary when the literals already fit.
        // Small scenes use the direct representation even in scaled tests.
        let mut indexed = order.len() > u16::MAX as usize && estimate > remaining / size_of::<u32>();

        // Delay allocation until the builder's primitive arena has gone
        // away. Recover original input order with one temporary u32/face.
        let mut inverse = vec![0u32; order.len()];
        for (i, &src) in order.iter().enumerate() {
            inverse[src as usize] = i as u32;
        }
        let mut tags = Vec::with_capacity(order.len());
        let limit = remaining / size_of::<u32>();
        let mut words = Vec::with_capacity(if indexed {
            limit.min(1 << 16)
        } else {
            limit.min(order.len() * 9)
        });
        let mut dictionary = HashMap::new();
        // Most repeated literal values can skip the hash table. A slot
        // only predicts the index. Always check its exact bits first.
        let mut recent = if indexed { vec![0u16; 1 << 16] } else { Vec::new() };
        let mut indices = Vec::with_capacity(if indexed {
            (remaining / size_of::<u16>()).min(order.len() * 9)
        } else {
            0
        });
        let ok = encode(
            inverse.iter().map(|&i| &tree.tris[i as usize]),
            |code| {
                tags.push(code);
                true
            },
            |bits| {
                // The first occurrence of any nonfinite value must be literal.
                if indexed {
                    let Some(left) = remaining.checked_sub(size_of::<u16>()) else {
                        return false;
                    };
                    remaining = left;
                    let slot = (bits.wrapping_mul(0x9e37_79b1) >> 16) as usize;
                    let predicted = recent[slot];
                    if words.get(predicted as usize) == Some(&bits) {
                        indices.push(predicted);
                        return true;
                    }
                    if let Some(&i) = dictionary.get(&bits) {
                        recent[slot] = i;
                        indices.push(i);
                        return true;
                    }
                    if let Ok(i) = u16::try_from(words.len()) {
                        recent[slot] = i;
                        dictionary.insert(bits, i);
                        indices.push(i);
                    } else {
                        // A dense sample can overestimate the number of
                        // literals. Widen the prefix once if it still fits.
                        if indices.len() >= limit {
                            return false;
                        }
                        indexed = false;
                        let mut direct = Vec::with_capacity(limit.min(order.len() * 9));
                        direct.extend(std::mem::take(&mut indices).into_iter().map(|i| words[i as usize]));
                        remaining = (limit - direct.len()) * size_of::<u32>();
                        words = direct;
                    }
                }
                if remaining < size_of::<u32>() || !f32::from_bits(bits).is_finite() {
                    return false;
                }
                remaining -= size_of::<u32>();
                words.push(bits);
                true
            },
        );
        if !ok {
            return None;
        }
        drop(inverse);
        drop(dictionary);
        drop(recent);
        Some(Self {
            core,
            order: order
                .into_iter()
                .map(|src| {
                    let [a, b, c, _] = src.to_le_bytes();
                    [a, b, c]
                })
                .collect(),
            tags: tags.into_boxed_slice(),
            words: words.into_boxed_slice(),
            indices: indices.into_boxed_slice(),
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
            + size_of_val(self.indices.as_ref())
    }

    pub(super) fn matches(&self, raw: &[PackedTri], core: bool) -> bool {
        if self.core != core || self.order.len() != raw.len() {
            return false;
        }
        if self.indices.is_empty() {
            self.compare(raw, self.words.iter().copied())
        } else {
            self.compare(raw, self.indices.iter().map(|&i| self.words[i as usize]))
        }
    }

    fn compare(&self, raw: &[PackedTri], mut words: impl ExactSizeIterator<Item = u32>) -> bool {
        let mut tags = self.tags.iter();
        encode(
            raw.iter(),
            |code| tags.next() == Some(&code),
            |bits| words.next() == Some(bits),
        ) && tags.len() == 0
            && words.len() == 0
    }

    pub(super) fn restore(&self, mut tris: Vec<PackedTri>) -> Bvh {
        // Mutate only the new shading records after complete validation.
        // A scratch permutation avoids a second million-face triangle array.
        let mut order: Vec<_> = self
            .order
            .iter()
            .map(|&[a, b, c]| u32::from_le_bytes([a, b, c, 0]))
            .collect();
        reorder_in_place(&mut tris, &mut order);
        drop(order);
        let nodes = PackedNode::expand(&self.nodes, &tris, self.core);
        Bvh { nodes, tris }
    }
}
