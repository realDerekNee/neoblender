use super::Program;

// The VM encodes input registers in the three rows following each
// instruction. Compact live ranges without moving any instruction,
// texture address or attribute. Pin slot zero for absent sockets.
pub(super) fn compact(p: &mut Program) -> usize {
    let rows = &mut p.rows;
    let n = rows[11][0] as usize;
    let mut last: Vec<usize> = (0..n).collect();
    let mut ip = 12;
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        offsets.push(ip);
        for &v in rows[ip + 1..ip + 4].iter().flatten() {
            last[v as usize] = i;
        }
        ip += 4 + rows[ip][2] as usize;
    }
    let pairs = if p.queries {
        ao_pairs(rows, &offsets)
    } else {
        Vec::new()
    };
    let leaves = rows[11][1] as usize;
    for j in 0..leaves {
        let start = ip + 8 * j;
        // Leaf header z references the automatic displacement normal.
        last[rows[start][2] as usize] = n;
        for &v in rows[start + 1..start + 8].iter().flatten() {
            last[v as usize] = n;
        }
    }
    last[0] = n;
    let mut slots = vec![0usize; n];
    let mut until = Vec::<usize>::new();
    for (i, at) in offsets.into_iter().enumerate() {
        let slot = until.iter().position(|&t| t < i).unwrap_or(until.len());
        if slot == until.len() {
            until.push(last[i]);
        } else {
            until[slot] = last[i];
        }
        slots[i] = slot;
        rows[at][3] = slot as f32;
        for v in rows[at + 1..at + 4].iter_mut().flatten() {
            *v = slots[*v as usize] as f32;
        }
    }
    for j in 0..leaves {
        let start = ip + 8 * j;
        rows[start][2] = slots[rows[start][2] as usize] as f32;
        for v in rows[start + 1..start + 8].iter_mut().flatten() {
            *v = slots[*v as usize] as f32;
        }
    }
    // The last unused AO operand is metadata, not a register. Install it
    // only after compaction so distances cannot be mistaken for indices.
    for (first, second, radius) in pairs {
        rows[first + 3][3] = radius;
        rows[second + 3][3] = -1.;
    }
    until.len()
}

// The query sampler is passed by value, so matching instructions use the
// very same rays. Only pair disjoint queries with the same normal producer,
// hemisphere, locality and sample count. Compare SSA IDs before slot reuse.
fn ao_pairs(rows: &[[f32; 4]], offsets: &[usize]) -> Vec<(usize, usize, f32)> {
    let mut pairs = Vec::new();
    let mut previous = None;
    for &at in offsets {
        if rows[at][0] != 37. {
            continue;
        }
        let mode = rows[at][1] as u32;
        let inputs = rows[at + 1];
        let r = offsets[inputs[0] as usize];
        if mode & 2 != 0 || rows[r][0] != 0. || rows[r + 4][0] <= 0. {
            previous = None;
            continue;
        }
        let key = (mode & !1, inputs[1] as usize);
        if let Some((first, old)) = previous {
            if old == key {
                pairs.push((first, at, rows[r + 4][0]));
                previous = None;
                continue;
            }
        }
        previous = Some((at, key));
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_nodes::Atlas;
    use serde_json::json;
    use std::path::Path;

    fn chain(n: usize) -> Program {
        let mut nodes = vec![
            json!(["constant", 0, [], [[0, 0, 0, 0]]]),
            json!(["constant", 0, [], [[1, 1, 1, 1]]]),
        ];
        for i in 2..n {
            nodes.push(json!(["scalar", 0, [i - 1], []]));
        }
        let mut a = [0; 28];
        let mut b = [0; 28];
        a[0] = 1;
        a[27] = n - 1;
        b[26] = n / 2;
        let desc = json!({"node_instance":vec![[0.;4];11],"channels":[],
            "node_graph":{"version":2,"ops":nodes,"leaves":[[0,0,a],[0,0,b]]}});
        Program::read_instanced(Path::new("."), &desc, &mut Atlas::default()).unwrap()
    }

    #[test]
    fn displacement_reference_survives_register_reuse_without_a_socket() {
        let mut inputs = [0; 28];
        inputs[2] = 2;
        inputs[3] = 6;
        let mut desc = json!({
            "node_instance": vec![[0.;4];11], "channels": [],
            "node_graph": {
                "version": 2,
                "ops": [
                    ["constant", 0, [], [[0,0,0,0]]],
                    ["constant", 0, [], [[1,1,1,1]]],
                    ["normal", 0, [0,1], []],
                    ["coord", 4, [], []],
                    ["bump", 2, [0,0,0,3,1,1], []],
                    ["scalar", 0, [0], []],
                    ["scalar", 0, [5], []]
                ],
                "leaves": [[0,0,inputs]], "bump_reference": 4
            }
        });
        let read = |d: &serde_json::Value| Program::read_instanced(Path::new("."), d, &mut Atlas::default());
        let mut p = read(&desc).unwrap();
        compact(&mut p);
        let normal = 12 + 2 * 5;
        let bump = normal + 2 * 4;
        let leaf = bump + 3 * 4;
        assert_eq!(p.rows[leaf][2], p.rows[bump][3]);
        assert_eq!(p.rows[leaf + 1][2], p.rows[normal][3]);
        assert_ne!(p.rows[leaf][2], p.rows[leaf + 1][2]);
        assert_ne!(p.rows[leaf][2], p.rows[leaf + 1][3]);
        for bad in [0, 2, 7] {
            desc["node_graph"]["bump_reference"] = json!(bad);
            assert!(read(&desc).is_err());
        }
    }

    #[test]
    fn texture_slots_preserve_tangent_offsets_and_displacement_registers() {
        // An sRGB colour map and a data map share a mesh. The same data map
        // is read again by automatic displacement, with a different filter.
        let mut inputs = [0; 28];
        inputs[1] = 2;
        inputs[2] = 4;
        let mut desc = json!({
            "node_instance": vec![[0.;4];11], "node_attr": 0, "channels": [],
            "node_graph": {
                "version": 2, "ops": [
                    ["constant", 0, [], [[0,0,0,0]]],
                    ["constant", 0, [], [[1,1,1,1]]],
                    ["image8", 65, [0], [[0,8,8,0]]],
                    ["image8", 1, [0], [[1,8,8,0]]],
                    ["normal", 0, [3,1], []],
                    ["coord", 4, [], []],
                    ["image8", 5, [0], [[1,8,8,0]]],
                    ["bump", 2, [6,6,6,5,1,1], []]
                ],
                "leaves": [[0,0,inputs]], "bump_reference": 7
            }
        });
        desc["node_instance"][10][3] = json!(1);
        let mut atlas = Atlas::streaming_textures(false);
        let mut source = Vec::new();
        for (hw, storage) in [(false, &mut Atlas::streaming()), (true, &mut atlas)] {
            // Planning may happen before any texture or tangent file exists.
            let mut program = Program::layout_instanced(Path::new("."), &desc, storage, 12).unwrap();
            compact(&mut program);
            let instructions = &program.rows;
            let mut cursor = 12;
            let starts: Vec<_> = (0..8)
                .map(|_| {
                    let start = cursor;
                    cursor += 4 + instructions[start][2] as usize;
                    start
                })
                .collect();
            assert_eq!(instructions[10][3], 1.);
            assert_eq!(instructions[11][2..], [(cursor + 8) as f32, 12.]);
            for (op, mode, slot) in [(2, 193., 1.), (3, 129., 2.), (6, 133., 2.)] {
                let at = starts[op];
                assert_eq!(instructions[at][1], mode);
                assert_eq!(instructions[at][2], if hw { 2. } else { 1. });
                if hw {
                    assert_eq!(instructions[at + 5][0], slot);
                }
            }
            let shading = instructions[starts[4]][3];
            let reference = instructions[starts[7]][3];
            assert_ne!(shading, reference);
            assert_eq!(instructions[cursor + 1][2], shading);
            assert_eq!(instructions[cursor][2], reference);
            source.push(program.specialize_compact().unwrap());
        }
        assert_ne!(
            source[0], source[1],
            "software preview cannot match a texture-slot program"
        );
        assert_eq!(atlas.textures().len(), 2);
    }

    #[test]
    fn occlusion_pairing_respects_sample_domain_and_register_lifetimes() {
        let offsets = [0, 5, 10, 14, 18, 22, 26];
        let mut rows = vec![[0.; 4]; 30];
        rows[4][0] = 0.25;
        rows[9][0] = 12.;
        for &at in &offsets[2..] {
            rows[at] = [37., 240., 0., 0.];
            rows[at + 1] = [1., 0., 0., 0.];
        }
        rows[15][0] = 0.;
        rows[14][1] = 241.; // scalar and colour read the same occlusion
        assert_eq!(ao_pairs(&rows, &offsets), vec![(10, 14, 0.25), (18, 22, 12.)]);
        for mode in [224., 244., 248., 2.] {
            rows[14][1] = mode;
            assert!(ao_pairs(&rows, &offsets[..4]).is_empty());
        }
        rows[14][1] = 240.;
        rows[15][1] = 1.;
        assert!(ao_pairs(&rows, &offsets[..4]).is_empty());
        rows[15][1] = 0.;
        rows[15][0] = 2.; // data-dependent radius
        assert!(ao_pairs(&rows, &offsets[..4]).is_empty());
    }

    #[test]
    fn all_live_leaf_inputs_and_zero_survive_reuse() {
        for n in [12, 44, 45, 384] {
            let mut p = chain(n);
            let old = p.rows.clone();
            let count = compact(&mut p);
            assert_eq!(count, 5);
            let mut slots = vec![usize::MAX; count];
            let mut at = 12;
            for i in 0..n {
                assert_eq!(p.rows[at][..3], old[at][..3]);
                if i >= 2 {
                    assert_eq!(slots[p.rows[at + 1][0] as usize], i - 1);
                }
                slots[p.rows[at][3] as usize] = i;
                at += 4 + p.rows[at][2] as usize;
            }
            for start in [at + 1, at + 9] {
                for row in start..start + 7 {
                    for j in 0..4 {
                        assert_eq!(slots[p.rows[row][j] as usize], old[row][j] as usize);
                    }
                }
            }
            assert_eq!(slots[0], 0);
            assert_eq!(p.rows[11], old[11]);
            if n <= 44 {
                let emitted = p.specialize_compact().unwrap();
                assert!(!emitted.contains(&format!("r,{}u,", n - 1)));
                assert!(emitted.contains("node_op(g,q,r,2u,2u,"));
            } else {
                assert!(p.specialize_compact().is_none());
            }
        }
    }
}
