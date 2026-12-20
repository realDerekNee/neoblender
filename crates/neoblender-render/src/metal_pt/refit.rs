//! Exact shared-position check for edits to one unindexed AS at a time.
//! Read the previous vertex buffer before patching. No per-corner index is
//! needed on first frame, resize, or shading-only updates.
use rayon::prelude::*;
use std::collections::HashMap;

type Key = [u32; 3];

#[inline]
fn key(p: [f32; 3]) -> Key {
    p.map(|v| if v == 0. { 0 } else { v.to_bits() })
}

#[inline]
fn bucket([x, y, z]: Key) -> usize {
    let h = x ^ y.rotate_left(11) ^ z.rotate_left(22);
    (h.wrapping_mul(0x9e3779b9) >> 16) as usize
}

/// A shared vertex may move only if *all* its copies move to one position.
/// Every changed slot is counted once. Counting matching old vertices over
/// the whole buffer catches any stationary copy, even outside the edit.
/// Checking each predecessor also conservatively protects vertices that
/// coincided only after a previous refit, until the next full build.
pub(super) fn permits(old: &[[f32; 3]], edits: impl Iterator<Item = (usize, [f32; 3])>) -> bool {
    let mut moved = HashMap::new();
    let mut filter = [0u64; 1024];
    let mut changed = 0;
    let mut next = 0;
    for (i, p) in edits {
        if i < next || i >= old.len() || !p.iter().all(|x| x.is_finite()) {
            return false;
        }
        next = i + 1;
        if old[i] == p {
            continue;
        }
        let from = key(old[i]);
        let to = key(p);
        if moved.insert(from, to).is_some_and(|other| other != to) {
            return false;
        }
        let bit = bucket(from);
        filter[bit / 64] |= 1 << (bit % 64);
        changed += 1;
    }
    if changed == 0 {
        return true;
    }
    let copies = old
        .par_iter()
        .with_min_len(16384)
        .filter(|&&v| {
            let k = key(v);
            let bit = bucket(k);
            // The bitset can only skip negatives. Always resolve collisions.
            filter[bit / 64] & (1 << (bit % 64)) != 0 && moved.contains_key(&k)
        })
        .count();
    copies == changed
}

/// Validate one opacity group in its actual AS order. Never combine the
/// vertex sets of the opaque and non-opaque builds: each may move alone.
pub(super) fn permits_snapshot(old: &[[f32; 3]], xyz: &[f32]) -> bool {
    old.len() * 3 == xyz.len()
        && permits(old, xyz.chunks_exact(3).enumerate().map(|(i, p)| (i, [p[0], p[1], p[2]])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_upload_checks_each_position_and_class() {
        let a = [4., 0., 5.];
        let b = [4., -0., 5.];
        let c = [3., 2., 1.];
        let opaque = [a, b, c];
        let transparent = [a, c, c];
        assert!(permits_snapshot(&opaque, &[c, c, a].concat()));
        assert!(permits_snapshot(&transparent, &transparent.concat()));
        assert!(!permits_snapshot(&opaque, &[a, c, a].concat()));
        assert!(!permits_snapshot(&transparent, &[c, c, a].concat()));
        assert!(!permits_snapshot(&opaque, &[a, b].concat()));
        assert!(!permits_snapshot(&opaque, &[a, b, [0., f32::NAN, 0.]].concat()));
    }

    #[test]
    fn split_rejected_even_if_other_copy_is_outside_the_edit() {
        let old = [[1., 2., 0.], [4., 1., 5.], [1., 2., -0.]];
        let a = [7., 1., 2.];
        let b = [0., 0., 0.];
        assert!(!permits(&old, [(0, a)].into_iter()));
        assert!(!permits(&old, [(0, a), (2, b)].into_iter()));
        assert!(!permits(&old, [(0, a), (0, a)].into_iter()));
        assert!(!permits(&old, [(3, a)].into_iter()));
        assert!(!permits(&old, [(1, [f32::NAN; 3])].into_iter()));
        assert!(permits(&old, [(0, a), (2, a)].into_iter()));
        assert!(permits(&old, [(1, old[0])].into_iter()));
        assert!(!permits(&[old[0]; 3], [(1, a)].into_iter()));
    }

    #[test]
    fn filter_collision_across_workers_keeps_distinct_points_separate() {
        let a = [1., 1., 1.];
        let b = [
            f32::from_bits(1f32.to_bits() ^ (1 << 11)),
            f32::from_bits(1f32.to_bits() ^ 1),
            1.,
        ];
        assert_eq!(bucket(key(a)), bucket(key(b)));
        let mut old = vec![b; 65536];
        old[0] = a;
        assert!(permits(&old, [(0, b)].into_iter()));
        old[65535] = a;
        assert!(!permits(&old, [(0, b)].into_iter()));
        assert!(permits(&old, [(0, b), (65535, b)].into_iter()));
    }

    #[test]
    fn sparse_and_full_checks_agree_on_all_subsets() {
        use super::super::RefitTopology;
        let a = [1., 2., 0.];
        let b = [4., 1., 5.];
        let c = [0., 0., 0.];
        let old = [a, b, c, [1., 2., -0.], b, a, c, [9.; 3], c];
        let full = RefitTopology::build(&[old.concat(), vec![]]).unwrap();
        for mask in 0..1 << old.len() {
            let mut new = old;
            let edits: Vec<_> = (0..old.len())
                .filter(|&i| mask & (1 << i) != 0)
                .map(|i| {
                    new[i][0] += 1.;
                    (i, new[i])
                })
                .collect();
            assert_eq!(
                permits(&old, edits.into_iter()),
                full.permits(&[new.concat(), vec![]]),
                "mask {mask}"
            );
        }
    }
}
