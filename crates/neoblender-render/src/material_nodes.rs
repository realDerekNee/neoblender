//! Checked storage for the evaluated Blender surface DAG. No shader source from files.
//! Each op is a header, 3 float4s of backward references and an optional payload.
//! Each terminal has a header and 7 float4s of references. See material_nodes.metal.
use serde_json::Value;
use std::{fs, path::Path};
type Row = [f32; 4];

#[derive(Default)]
pub(crate) struct Atlas {
    pub rows: Vec<Row>,
    loaded: std::collections::HashMap<(usize, usize), usize>,
}

pub(crate) struct Program {
    pub rows: Vec<Row>,
    pub transparent: bool,
}

fn list(v: &Value) -> Result<&[Value], String> {
    v.as_array().map(Vec::as_slice).ok_or_else(|| "expected array".into())
}
fn index(v: &Value, max: usize) -> Result<usize, String> {
    v.as_u64()
        .filter(|x| *x < max as u64)
        .map(|x| x as usize)
        .ok_or_else(|| format!("invalid graph index {v} (bound {max})"))
}
fn refs(v: &Value, count: usize, limit: usize, rows: &mut [Row]) -> Result<(), String> {
    let args = list(v)?;
    if args.len() != count {
        return Err(format!("expected {count} operands, got {}", args.len()));
    }
    for (value, slot) in args.iter().zip(rows.iter_mut().flatten()) {
        *slot = index(value, limit)? as f32;
    }
    Ok(())
}
fn asset(root: &Path, name: String, count: Option<usize>, rows: &mut Vec<Row>) -> Result<usize, String> {
    let path = root.join(name);
    let len = fs::metadata(&path).map_err(|e| e.to_string())?.len();
    if len == 0
        || len % 16 != 0
        || count.is_some_and(|n| n as u64 * 16 != len)
        || len / 16 + rows.len() as u64 >= 1 << 26
    {
        return Err(format!("invalid or excessive node asset {}", path.display()));
    }
    let bytes = fs::read(&path).map_err(|e| e.to_string())?;
    if bytes.len() as u64 != len {
        return Err("node asset changed".into());
    }
    let offset = rows.len();
    rows.extend(
        bytes
            .chunks_exact(16)
            .map(|b| std::array::from_fn(|i| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))),
    );
    if rows[offset..].iter().flatten().any(|x| !x.is_finite()) {
        return Err("nonfinite node asset".into());
    }
    Ok(offset)
}

impl Program {
    pub fn read(root: &Path, desc: &Value, atlas: &mut Atlas) -> Result<Self, String> {
        let graph = &desc["node_graph"];
        let ops = list(&graph["ops"])?;
        let leaves = list(&graph["leaves"])?;
        if (graph["version"] != 1 && graph["version"] != 2)
            || !(1..=64).contains(&ops.len())
            || !(1..=8).contains(&leaves.len())
        {
            return Err("invalid node program size or version".into());
        }
        let instance: [Row; 11] = serde_json::from_value(desc["node_instance"].clone()).map_err(|e| e.to_string())?;
        let mut rows = instance.to_vec();
        rows.push([ops.len() as f32, leaves.len() as f32, 0., 0.]);
        let mut images = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let (code, n) = match op[0].as_str() {
                Some("constant") => (0, 0),
                Some("coord") => (1, 0),
                Some("scalar") => (2, 1),
                Some("weight") => (3, 2),
                Some("math") => (4, 3),
                Some("vector") => (5, 4),
                Some("mix") => (6, 3),
                Some("channel") => (7, 1),
                Some("combine") => (8, 3),
                Some("mapping") => (9, 4),
                Some("ramp") => (10, 1),
                Some("fresnel") => (11, 2),
                Some("attribute") => (12, 0),
                Some("bump") => (13, 6),
                Some("normal") => (14, 2),
                Some("image") => (15, 1),
                Some("gradient") => (16, 1),
                Some("checker") => (17, 4),
                Some("noise") => (18, 6),
                Some("voronoi") => (19, 3),
                Some("wave") => (20, 7),
                Some("magic") => (21, 3),
                Some("brick") => (22, 10),
                Some("white") => (23, 1),
                Some("curves") => (24, 2),
                Some("hue_sat") => (25, 5),
                Some("scatter") => (26, 3),
                _ => return Err("unknown node operation".into()),
            };
            let mode = index(&op[1], 256)?;
            let payload = list(&op[3])?.len();
            let valid = match code {
                0 | 15 | 22 => payload == 1,
                24 => payload == 257,
                10 => (2..=64).contains(&payload) && payload % 2 == 0,
                _ => payload == 0,
            };
            if (i == 0 && code != 0) || !valid || (code == 7 && mode > 3) || (code == 12 && !desc["node_attr"].is_u64())
            {
                return Err("invalid node payload".into());
            }
            let mut inputs = [[0.; 4]; 3];
            refs(&op[2], n, i, &mut inputs)?;
            rows.push([code as f32, mode as f32, payload as f32, 0.]);
            rows.extend(inputs);
            if code == 15 {
                let image = &op[3][0];
                let id = index(&image[0], 16384)?;
                let w = index(&image[1], 65537)?;
                let h = index(&image[2], 65537)?;
                if w == 0 || h == 0 {
                    return Err("empty node image".into());
                }
                images.push((rows.len(), id, w * h));
            }
            for row in list(&op[3])? {
                rows.push(serde_json::from_value::<Row>(row.clone()).map_err(|e| e.to_string())?);
            }
        }
        for leaf in leaves {
            let kind = index(&leaf[0], 8)?;
            let multi = index(&leaf[1], 2)?;
            rows.push([kind as f32, multi as f32, 0., 0.]);
            let mut inputs = [[0.; 4]; 7];
            refs(
                &leaf[2],
                if graph["version"] == 2 { 28 } else { 26 },
                ops.len(),
                &mut inputs,
            )?;
            rows.extend(inputs);
        }

        for (slot, id, size) in images {
            let offset = if let Some(off) = atlas.loaded.get(&(id, size)) {
                *off
            } else {
                atlas.rows.resize(atlas.rows.len().next_multiple_of(256), [0.; 4]);
                let off = asset(root, format!("node{id}.rgba"), Some(size), &mut atlas.rows)? / 256;
                atlas.loaded.insert((id, size), off);
                off
            };
            rows[slot][0] = offset as f32;
        }
        if desc["node_attr"].is_u64() {
            let id = index(&desc["node_attr"], 16384)?;
            let offset = asset(root, format!("attr{id}.rgba"), None, &mut rows)?;
            if rows.len() >= 1 << 24 {
                return Err("oversized attribute buffer".into());
            }
            rows[11][2] = offset as f32;
            rows[11][3] = (rows.len() - offset) as f32;
        }
        if rows.iter().flatten().any(|f| !f.is_finite()) {
            return Err("nonfinite node data".into());
        }
        Ok(Self {
            rows,
            transparent: desc["node_transparent"] == true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn rejects_forward_refs_and_bad_sizes() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":1,
            "ops":[["constant",0,[],[[1,1,1,1]]],["scalar",1,[0],[]]],"leaves":[[1,0,vec![0;26]]]}});
        let load = |x: &Value| Program::read(Path::new("."), x, &mut Atlas::default());
        assert!(load(&d).is_ok());
        d["node_graph"]["ops"][1][2] = json!([1]);
        assert!(load(&d).is_err());
        d["node_graph"]["ops"][1][2] = json!([0]);
        d["node_graph"]["leaves"][0][2] = json!([0]);
        assert!(load(&d).is_err());
    }

    #[test]
    fn version_two_requires_two_extra_socket_references() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
            "ops":[["constant",0,[],[[0,0,0,0]]],["scatter",0,[0,0,0],[]]],
            "leaves":[[0,1,vec![0;28]]]}});
        let load = |x: &Value| Program::read(Path::new("."), x, &mut Atlas::default());
        d["node_graph"]["leaves"][0][2][26] = json!(1);
        assert!(load(&d).is_ok());
        d["node_graph"]["leaves"][0][2][27] = json!(2);
        assert!(load(&d).is_err());
        d["node_graph"]["leaves"][0][2] = json!(vec![0; 26]);
        assert!(load(&d).is_err());
        d["node_graph"]["version"] = json!(7);
        assert!(load(&d).is_err());
    }
    #[test]
    fn validates_payloads_and_image_dimensions() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":1,
            "ops":[["constant",0,[],[[1,1,1,1]]],["curves",0,[0,0],vec![[0.;4];256]]],
            "leaves":[[1,0,vec![0;26]]]}});
        let load = |x: &Value| Program::read(Path::new("."), x, &mut Atlas::default());
        assert!(load(&d).is_err());
        d["node_graph"]["ops"][1][3] = json!(vec![[0.; 4]; 257]);
        assert!(load(&d).is_ok());
        for bad in [
            json!(["channel", 4, [0], []]),
            json!(["attribute", 0, [], []]),
            json!(["image", 0, [0], [[0, 0, 1024, 0]]]),
            json!(["image", 0, [0], [[0, 1, 1, 0]]]),
            json!(["unknown", 0, [], []]),
        ] {
            d["node_graph"]["ops"][1] = bad;
            assert!(load(&d).is_err());
        }
        d["node_graph"]["ops"] = json!(vec![json!(["constant", 0, [], [[0, 0, 0, 0]]]); 65]);
        assert!(load(&d).is_err());
    }
}
