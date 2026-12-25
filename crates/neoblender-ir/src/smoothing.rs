//! Topology shared by the f64 exporter and the f32 renderer.
//! Each caller computes angles and normals in its own coordinate space.

/// Build vertex-to-face ranges in source order. The faces of vertex
/// `v` are `faces[offsets[v]..offsets[v + 1]]`. Only include valid,
/// non-degenerate triangles. The predicate must give the same result in
/// both passes and accepted face and vertex IDs must fit their buffers.
pub fn incident_faces(
    vertices: usize,
    indices: &[[u32; 3]],
    include: impl Fn(usize) -> bool,
) -> (Vec<usize>, Vec<u32>) {
    let mut offsets = vec![0usize; vertices + 1];
    for (i, tri) in indices.iter().enumerate() {
        if include(i) {
            for &v in tri {
                offsets[v as usize] += 1;
            }
        }
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    // Fill backwards, leaving each range start in the offset table.
    let mut faces = vec![0u32; offsets[vertices]];
    for (i, tri) in indices.iter().enumerate().rev() {
        if include(i) {
            for &v in tri {
                let v = v as usize;
                offsets[v] -= 1;
                faces[offsets[v]] = i as u32;
            }
        }
    }
    (offsets, faces)
}

/// Corner slot of a vertex in its incident triangle and the two neighbors
/// in winding order.
#[inline]
pub fn corner(tri: [u32; 3], v: usize) -> (usize, [usize; 2]) {
    let [a, b, c] = tri.map(|x| x as usize);
    if v == a {
        (0, [b, c])
    } else if v == b {
        (1, [c, a])
    } else {
        (2, [a, b])
    }
}

/// Reusable per-worker storage for partitioning the incident triangles of
/// one vertex into smooth fans. A boundary or non-manifold edge is sharp.
pub struct SmoothFans {
    base: usize,
    edges: Vec<(u32, u32)>,
    parent: Vec<usize>,
}

impl SmoothFans {
    /// All neighbor vertex IDs must be within `base..end`.
    pub fn new(base: usize, end: usize) -> Self {
        Self {
            base,
            edges: vec![(0, 0); end.saturating_sub(base)],
            parent: Vec::new(),
        }
    }

    /// Return one local root per incident face. Two faces belong to a
    /// common fan if smooth manifold edges connect them around `v`.
    /// `smooth` takes two global face IDs, in input order.
    #[inline]
    pub fn groups(
        &mut self,
        v: usize,
        faces: &[u32],
        indices: &[[u32; 3]],
        smooth: impl Fn(usize, usize) -> bool,
    ) -> &[usize] {
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let parent = &mut self.parent;
        parent.clear();
        parent.extend(0..faces.len());
        if faces.len() < 2 {
            return parent;
        }
        // For a fixed v, x uniquely identifies an edge (v,x). Count its
        // incident faces and XOR their slots to get the other slot in O(1).
        // Clear on first use so the next vertex needs no table reset.
        let others = |t: u32| corner(indices[t as usize], v).1;
        for (i, &t) in faces.iter().enumerate() {
            for x in others(t) {
                let edge = &mut self.edges[x - self.base];
                edge.0 += 1;
                edge.1 ^= i as u32;
            }
        }
        for (i, &t) in faces.iter().enumerate() {
            for x in others(t) {
                let (count, pair) = std::mem::take(&mut self.edges[x - self.base]);
                if count == 2 {
                    let j = (pair ^ i as u32) as usize;
                    if smooth(t as usize, faces[j] as usize) {
                        let a = find(parent, i);
                        let b = find(parent, j);
                        parent[a] = b;
                    }
                }
            }
        }
        for i in 0..faces.len() {
            parent[i] = find(parent, i);
        }
        parent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifold_paths_join_transitively_and_clear_neighbor_slots() {
        // An open chain, a disconnected face and a three-face edge.
        let triangles = [
            [4, 5, 6],
            [6, 4, 7],
            [8, 7, 4],
            [4, 9, 10],
            [11, 12, 4],
            [4, 12, 13],
            [12, 4, 14],
            [4, 14, 15],
            [999, 4, 4],
        ];
        let (offsets, faces) = incident_faces(16, &triangles, |t| t < 8);
        assert_eq!(&faces[offsets[4]..offsets[5]], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&faces[offsets[12]..offsets[13]], &[4, 5, 6]);
        let mut work = SmoothFans::new(4, 16);
        let at = |v: usize| &faces[offsets[v]..offsets[v + 1]];
        for _ in 0..3 {
            let g = work.groups(4, at(4), &triangles, |a, b| {
                assert!(a < b);
                true
            });
            assert!(g[0] == g[1] && g[1] == g[2]);
            assert_ne!(g[0], g[3]);
            assert!(g[4] != g[5] && g[4] != g[6] && g[5] != g[6]);
            assert_eq!(g[6], g[7]);
            let g = work.groups(12, at(12), &triangles, |_, _| true);
            assert_eq!(g, [0, 1, 2]);
            let g = work.groups(4, at(4), &triangles, |a, b| (a, b) != (1, 2));
            assert_eq!(g[0], g[1]);
            assert_ne!(g[1], g[2]);
        }
    }

    #[test]
    fn many_incident_faces_form_one_fan_in_source_order() {
        let n = 8192u32;
        let wheel: Vec<_> = (0..n).map(|i| [0, i + 1, (i + 1) % n + 1]).collect();
        let (offsets, faces) = incident_faces(n as usize + 1, &wheel, |_| true);
        assert_eq!(offsets[1], n as usize);
        let center = &faces[..offsets[1]];
        assert!(center.iter().copied().eq(0..n));
        let mut work = SmoothFans::new(0, n as usize + 1);
        let groups = work.groups(0, center, &wheel, |_, _| true);
        assert!(groups.iter().all(|&g| g == groups[0]));
        let groups = work.groups(0, center, &wheel, |_, _| false);
        assert!(groups.iter().copied().eq(0..n as usize));
    }
}
