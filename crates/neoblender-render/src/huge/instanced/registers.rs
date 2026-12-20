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
    let leaves = rows[11][1] as usize;
    for j in 0..leaves {
        let start = ip + 8 * j;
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
        for v in rows[start + 1..start + 8].iter_mut().flatten() {
            *v = slots[*v as usize] as f32;
        }
    }
    until.len()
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
