//! Checked storage for the evaluated Blender surface DAG. No shader source from files.
//! Each op is a header, 3 float4s of backward references and an optional payload.
//! Each terminal has a header and 7 float4s of references. See material_nodes.metal.
use serde_json::Value;
use std::{fs, path::Path};
type Row = [f32; 4];

/// Float program bases and relative image offsets must round-trip through
/// binary32. Keep small programs packed. Above 2^24 rows align all starts
/// (including the image atlas) to 16 float4s, exact through 2^28 rows.
pub(crate) fn atlas_layout(
    prefix: usize,
    programs: impl Iterator<Item = usize> + Clone,
    images: usize,
) -> Result<(usize, usize), String> {
    let overflow = "node offset overflow";
    let sizes = std::iter::once(prefix).chain(programs);
    let total = |align: usize| {
        sizes
            .clone()
            .try_fold(0usize, |offset, rows| {
                offset.checked_add(rows.checked_next_multiple_of(align)?)
            })
            .ok_or(overflow)
    };
    let alignment = if total(1)? >= 1 << 24 { 16 } else { 1 };
    let start = total(alignment)?;
    if start >= (1 << 24) * alignment || start.checked_add(images).ok_or(overflow)? > u32::MAX as usize {
        return Err(overflow.into());
    }
    Ok((alignment, start))
}

#[derive(Default)]
pub(crate) struct Atlas {
    pub rows: Vec<Row>,
    loaded: std::collections::HashMap<(usize, usize, usize), usize>,
}

pub(crate) struct Program {
    pub rows: Vec<Row>,
    pub transparent: bool,
    pub medium: bool,
    pub queries: bool,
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
// SSA IDs in the snapshot are not Metal register offsets. A linear scan
// can reuse storage after the last use. Queries reread their inputs after
// evaluation, so they have the same lifetime as BSDF parameters.
fn registers(ops: &[Value], leaves: &[Value]) -> Result<Vec<u8>, String> {
    let n = ops.len();
    if n <= 64 {
        return Ok((0..n as u8).collect());
    }
    let mut last: Vec<usize> = (0..n).collect();
    last[0] = n; // Unspecified operands read slot zero.
    for (i, op) in ops.iter().enumerate() {
        let end = if op[0] == "occlusion" { n } else { i };
        for arg in list(&op[2])? {
            let id = index(arg, i)?;
            last[id] = last[id].max(end);
        }
    }
    for leaf in leaves {
        for arg in list(&leaf[2])? {
            last[index(arg, n)?] = n;
        }
    }
    let mut available = [0; 64];
    let mut slots = Vec::with_capacity(n);
    for (i, end) in last.into_iter().enumerate() {
        let slot = available
            .iter()
            .position(|&start| start <= i)
            .ok_or("over 64 live registers")?;
        available[slot] = end + 1;
        slots.push(slot as u8);
    }
    Ok(slots)
}

fn refs(v: &Value, count: usize, slots: &[u8], rows: &mut [Row]) -> Result<(), String> {
    let args = list(v)?;
    if args.len() != count {
        return Err(format!("expected {count} operands, got {}", args.len()));
    }
    for (value, slot) in args.iter().zip(rows.iter_mut().flatten()) {
        *slot = slots[index(value, slots.len())?] as f32;
    }
    Ok(())
}
fn asset(root: &Path, name: String, count: Option<usize>, packed: bool, rows: &mut Vec<Row>) -> Result<usize, String> {
    let path = root.join(name);
    let len = fs::metadata(&path).map_err(|e| e.to_string())?.len();
    // The atlas uses 256-row page indices, distinct from the 24-bit
    // program offsets. Opt in to a second GiB only on larger machines.
    let large_atlas = count.is_some() && std::env::var("NB_LARGE_ATLAS").as_deref() == Ok("1");
    let max_rows = if large_atlas { 1 << 27 } else { 1 << 26 };
    if len == 0
        || len % 16 != 0
        || count.is_some_and(|n| n as u64 * 16 != len)
        || len / 16 + rows.len() as u64 >= max_rows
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
    if !packed && rows[offset..].iter().flatten().any(|x| !x.is_finite()) {
        return Err("nonfinite node asset".into());
    }
    Ok(offset)
}

impl Program {
    // Only structural integers validated by read() may enter this text.
    // Literal values, image offsets and instance attributes remain buffer
    // reads. The same source can therefore serve different animation frames.
    pub(crate) fn specialize(&self, single_light: bool) -> Option<String> {
        use std::fmt::Write;
        let count = self.rows[11][0] as usize;
        if count > 40 {
            return None;
        }
        // The unrolled evaluator is independent of the lighting estimator.
        // Single-proposal rendering additionally enables fixed sockets.
        let mut out = String::from("#define NB_UNROLLED 1\n");
        if single_light {
            out.push_str("#define NB_SPECIALIZED 1\n");
        }
        let mut offset = 12;
        let mut literals = Vec::with_capacity(count);
        let mut ray_input = false;
        let mut attributes_only = true;
        for i in 0..count {
            let [code, mode, len, _] = self.rows[offset].map(|x| x as usize);
            ray_input |= (35..=37).contains(&code);
            // Math, color, ramp and procedural operations use only their
            // input registers. Attribute reads require barycentrics and IDs.
            attributes_only &= matches!(code, 0 | 2..=10 | 12 | 18..=23);
            let rows = offset + 4;
            literals.push((code == 0).then(|| self.rows[rows]));
            if code == 0 {
                // These literals also control disabled branches (e.g. Wave
                // distortion). The generated source is the cache key: a
                // keyframe leaving zero must select a different program.
                let value = self.rows[rows];
                // Mode 1 is a varying constant (e.g. an animated Wave phase).
                // It must keep the same source even when passing through 0 or 1.
                if mode != 1 && (value == [0.; 4] || value == [1.; 4]) {
                    writeln!(out, "r[{i}]=float4({}.f);", value[0] as u32).ok()?;
                } else {
                    writeln!(out, "r[{i}]=g[{rows}];").ok()?;
                }
            } else {
                let [a, b, c, d] = self.rows[offset + 1].map(|x| x as usize);
                let [e, f, h, j] = self.rows[offset + 2].map(|x| x as usize);
                let [u, v, _, _] = self.rows[offset + 3].map(|x| x as usize);
                writeln!(out,"node_op(g,q,r,{i}u,{code}u,{mode}u,{len}u,uint4({a},{b},{c},{d}),uint4({e},{f},{h},{j}),uint2({u},{v}),g+{rows});").ok()?;
            }
            offset = rows + len;
        }
        // Promote a plain, opaque metallic workflow to the fixed closure.
        // Check every inaccessible socket on the *validated* data, so stale
        // exporter hints cannot erase a layer or silently drop a normal.
        let index = |i: usize| self.rows[offset + 1 + i / 4][i % 4] as usize;
        let constant = |i: usize, v: f32| literals[index(i)].is_some_and(|row| row[..3] == [v; 3]);
        if single_light
            && self.rows[11][1] == 1.
            && self.rows[offset][..2] == [0., 1.]
            && !self.transparent
            && !ray_input
            && [0, 7, 17].into_iter().all(|i| constant(i, 1.))
            && [2, 6, 8, 12, 13, 18, 20, 21, 24, 25, 26, 27]
                .into_iter()
                .all(|i| constant(i, 0.))
            && constant(16, 0.5)
        {
            if attributes_only {
                out.push_str("#define NB_ATTRIBUTES_ONLY 1\n");
            }
            writeln!(out, "#define NB_SOCKET_REGISTERS {count}").ok()?;
            writeln!(out,"#define NB_FIXED_SOCKETS 1\n#define NB_BASE_REG {}\n#define NB_ROUGH_REG {}\n#define NB_IOR_REG {}\n#define NB_METAL_REG {}",index(1),index(3),index(4),index(5)).ok()?;
        }
        writeln!(out, "return g+{offset};").ok()?;
        Some(out)
    }

    pub fn read(root: &Path, desc: &Value, atlas: &mut Atlas) -> Result<Self, String> {
        let graph = &desc["node_graph"];
        let ops = list(&graph["ops"])?;
        let leaves = list(&graph["leaves"])?;
        if (graph["version"] != 1 && graph["version"] != 2)
            || !(1..=512).contains(&ops.len())
            || !(1..=8).contains(&leaves.len())
        {
            return Err("invalid node program size or version".into());
        }
        let slots = registers(ops, leaves)?;
        let instance: [Row; 11] = serde_json::from_value(desc["node_instance"].clone()).map_err(|e| e.to_string())?;
        let mut rows = instance.to_vec();
        // An unused inverse-transpose padding component. Older snapshots
        // inherit Blender's enabled default without shifting any offsets.
        rows[8][3] = match graph.get("bump_map_correction") {
            None | Some(Value::Bool(true)) => 0.,
            Some(Value::Bool(false)) => -1.,
            _ => return Err("invalid bump map correction switch".into()),
        };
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
                Some("image" | "image8" | "gray8" | "rgb8") => (15, 1),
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
                Some("brightness") => (27, 3),
                Some("gamma") => (28, 2),
                Some("range") => (29, 6),
                Some("clamp") => (30, 3),
                Some("spectrum") => (31, 1),
                Some("camera") => (32, 0),
                Some("falloff") => (33, 2),
                Some("wire") => (34, 1),
                Some("tangent") => (35, 0),
                Some("path") => (36, 0),
                Some("occlusion") => (37, 3),
                Some("gabor") => (38, 5),
                Some("ies") => (39, 2),
                Some("voronoi_smooth") => (40, 4),
                Some("hetero_terrain") => (41, 7),
                _ => return Err("unknown node operation".into()),
            };
            // The low seven bits describe filtering, alpha and transfer.
            // Storage is independent of those socket properties.
            let (layout, texel_bytes) = match op[0].as_str() {
                Some("image8") => (1, 4),
                Some("gray8") => (2, 1),
                Some("rgb8") => (3, 3),
                _ => (0, 16),
            };
            let mode = if code == 15 {
                index(&op[1], 128)? | (layout << 7)
            } else if code == 37 {
                let query = index(&op[1], 128 << 4)?;
                if query & 2 != 0 && query != 2 {
                    return Err("invalid bevel flags".into());
                }
                query
            } else {
                index(&op[1], 256)?
            };
            let payload = list(&op[3])?.len();
            let valid = match code {
                0 | 15 | 22 => payload == 1,
                24 | 31 | 39 => payload == 257,
                10 => (2..=64).contains(&payload) && payload % 2 == 0,
                _ => payload == 0,
            };
            if (i == 0 && code != 0) || !valid || (code == 7 && mode > 3) || (code == 12 && !desc["node_attr"].is_u64())
            {
                return Err("invalid node payload".into());
            }
            let mut inputs = [[0.; 4]; 3];
            refs(&op[2], n, &slots[..i], &mut inputs)?;
            rows.push([code as f32, mode as f32, payload as f32, slots[i] as f32]);
            rows.extend(inputs);
            if code == 15 {
                let image = &op[3][0];
                let id = index(&image[0], 16384)?;
                let w = index(&image[1], 65537)?;
                let h = index(&image[2], 65537)?;
                if w == 0 || h == 0 {
                    return Err("empty node image".into());
                }
                images.push((rows.len(), id, w * h, texel_bytes));
            }
            for row in list(&op[3])? {
                rows.push(serde_json::from_value::<Row>(row.clone()).map_err(|e| e.to_string())?);
            }
        }
        if leaves.iter().any(|l| l[0].as_u64().is_some_and(|v| v >= 11))
            && (leaves.len() != 1
                || desc["node_transparent"] != true
                || ops.iter().any(|op| {
                    !matches!(op[0].as_str(), Some("constant" | "scalar" | "math")) && !(op[0] == "path" && op[1] == 0)
                }))
        {
            return Err("a medium must be the only closure on a null boundary".into());
        }
        for leaf in leaves {
            let kind = index(&leaf[0], 14)?;
            // Microfacet mode 2 is Beckmann on Glossy, Glass and Refraction.
            let multi = index(&leaf[1], if matches!(kind, 2..=4) { 3 } else { 2 })?;
            rows.push([kind as f32, multi as f32, 0., 0.]);
            let mut inputs = [[0.; 4]; 7];
            refs(
                &leaf[2],
                if graph["version"] == 2 { 28 } else { 26 },
                &slots,
                &mut inputs,
            )?;
            rows.extend(inputs);
        }

        for (slot, id, size, texel_bytes) in images {
            let key = (id, size, texel_bytes);
            let offset = if let Some(off) = atlas.loaded.get(&key) {
                *off
            } else {
                atlas.rows.resize(atlas.rows.len().next_multiple_of(256), [0.; 4]);
                // Byte formats can contain bit patterns that are NaNs as floats.
                let count = size
                    .checked_mul(texel_bytes)
                    .ok_or("node image size overflow")?
                    .div_ceil(16);
                let off = asset(
                    root,
                    format!("node{id}.rgba"),
                    Some(count),
                    texel_bytes != 16,
                    &mut atlas.rows,
                )? / 256;
                atlas.loaded.insert(key, off);
                off
            };
            rows[slot][0] = offset as f32;
        }
        if desc["node_attr"].is_u64() {
            let id = index(&desc["node_attr"], 16384)?;
            let offset = asset(root, format!("attr{id}.rgba"), None, false, &mut rows)?;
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
            medium: leaves.iter().any(|l| l[0].as_u64().is_some_and(|v| v >= 11)),
            queries: ops.iter().any(|op| op[0] == "occlusion"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn atlas_layout_preserves_large_offsets_without_padding_small_scenes() {
        let rows = [8_910_329, 8_246_569, 113];
        let (align, start) = atlas_layout(11, rows.into_iter(), 1 << 20).unwrap();
        assert_eq!(align, 16);
        let mut base = 11usize;
        for len in rows {
            base = base.next_multiple_of(align);
            assert_eq!(base, (base as f32) as usize);
            assert_eq!(start - base, ((start - base) as f32) as usize);
            base += len;
        }
        assert_eq!(base.next_multiple_of(align), start);
        assert_eq!(atlas_layout(9, [17, 3].into_iter(), 0).unwrap(), (1, 29));
        for n in [1 << 28, usize::MAX] {
            assert!(atlas_layout(2, [n].into_iter(), 0).is_err());
            assert!(atlas_layout(2, [12].into_iter(), n.saturating_mul(16)).is_err());
        }
    }

    #[test]
    fn reuse_dead_temporaries_without_aliasing_late_operands() {
        let mut ops = vec![json!(["constant", 0, [], [[0, 0, 0, 0]]])];
        for i in 1..130 {
            ops.push(json!(["scalar", 0, [i - 1], []]));
        }
        let mut leaf = vec![0; 28];
        leaf[3] = 129;
        let desc = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
            "ops":ops,"leaves":[[0,0,leaf]]}});
        let p = Program::read(Path::new("."), &desc, &mut Atlas::default()).unwrap();
        assert!(p.specialize(true).is_none());
        let mut prev = 0.;
        for i in 1..130 {
            let off = 17 + (i - 1) * 4;
            assert_eq!(p.rows[off + 1][0], prev);
            let dst = p.rows[off][3];
            assert!(dst > 0. && dst <= 2. && dst != prev);
            prev = dst;
        }
        assert_eq!(p.rows[17 + 129 * 4 + 1][3], prev);
        ops[68][2] = json!([68]);
        assert!(registers(&ops, &[]).is_err());
    }

    #[test]
    fn occlusion_sample_bits_are_bounded_and_separate_from_bevel() {
        for (mode, valid) in [
            (0, true),
            (2, true),
            (245, true),
            (2045, true),
            (2048, false),
            (18, false),
        ] {
            let d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
                "ops":[["constant",0,[],[[1,1,1,1]]],["occlusion",mode,[0,0,0],[]]],
                "leaves":[[0,0,vec![0;28]]]}});
            let result = Program::read(Path::new("."), &d, &mut Atlas::default());
            assert_eq!(result.is_ok(), valid, "query mode {mode}");
            if let Ok(program) = result {
                assert_eq!(program.rows[17][1], mode as f32);
            }
        }
    }

    #[test]
    fn query_inputs_stay_live_for_the_geometry_pass() {
        let mut ops = vec![json!(["constant", 0, [], [[0, 0, 0, 0]]]); 64];
        ops.push(json!(["occlusion", 0, [61, 62, 63], []]));
        let args: Vec<_> = (1..=60).collect();
        let leaves = vec![json!([0, 0, args])];
        assert!(registers(&ops, &leaves).is_err());
        ops.push(json!(["constant", 0, [], [[0, 0, 0, 0]]]));
        let slots = registers(&ops, &[]).unwrap();
        assert!(!slots[61..=63].contains(&slots[65]));
    }

    #[test]
    fn beckmann_mode_only_on_supported_closures() {
        for kind in [0, 1, 2, 3, 4, 5, 6, 7, 8] {
            let d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
                "ops":[["constant",0,[],[[1,1,1,1]]]],"leaves":[[kind,2,vec![0;28]]]}});
            let ok = Program::read(Path::new("."), &d, &mut Atlas::default()).is_ok();
            assert_eq!(ok, (2..=4).contains(&kind));
        }
    }

    #[test]
    fn generated_code_is_structural_and_never_embeds_payloads() {
        let mut args = vec![0; 28];
        for i in [0, 7, 17] {
            args[i] = 1;
        }
        args[16] = 2;
        args[1] = 3;
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
             "ops":[["constant",0,[],[[0,0,0,0]]],["constant",0,[],[[1,1,1,1]]],["constant",0,[],[[0.5,0.5,0.5,0.5]]],
             ["constant",0,[],[[0.23456,0,0,0]]]],"leaves":[[0,1,args]]}});
        let load = |d: &Value| {
            Program::read(Path::new("."), d, &mut Atlas::default())
                .unwrap()
                .specialize(true)
                .unwrap()
        };
        let a = load(&d);
        assert!(a.contains("NB_FIXED_SOCKETS"));
        assert!(a.contains("NB_ATTRIBUTES_ONLY") && a.contains("NB_SOCKET_REGISTERS 4"));
        let mut varying = d.clone();
        varying["node_graph"]["ops"][3] = json!(["coord", 0, [], []]);
        assert!(!load(&varying).contains("NB_ATTRIBUTES_ONLY"));
        let quality = Program::read(Path::new("."), &d, &mut Atlas::default())
            .unwrap()
            .specialize(false)
            .unwrap();
        assert!(quality.contains("NB_UNROLLED"));
        assert!(!quality.contains("NB_SPECIALIZED") && !quality.contains("NB_FIXED_SOCKETS"));
        assert!(!a.contains("23456"));
        d["node_graph"]["ops"][3][3][0][0] = json!(0.8);
        assert_eq!(a, load(&d));
        assert!(a.contains("r[0]=float4(0.f)") && a.contains("r[1]=float4(1.f)"));
        d["node_graph"]["ops"][3][3][0] = json!([0, 0, 0, 0]);
        assert_ne!(a, load(&d));
        d["node_graph"]["ops"][3][1] = json!(1);
        for phase in [0., 1., 0.156, -0.25] {
            d["node_graph"]["ops"][3][3][0] = json!([phase, phase, phase, phase]);
            assert_eq!(a, load(&d));
        }
        d["node_graph"]["leaves"][0][2][13] = json!(1);
        assert!(!load(&d).contains("NB_FIXED_SOCKETS"));
    }

    #[test]
    fn bump_shadow_correction_defaults_on_and_round_trips_off() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
            "ops":[["constant",0,[],[[1,1,1,1]]]],"leaves":[[1,0,vec![0;28]]]}});
        let load = |d: &Value| Program::read(Path::new("."), d, &mut Atlas::default());
        assert_eq!(load(&d).unwrap().rows[8][3], 0.);
        d["node_graph"]["bump_map_correction"] = json!(false);
        assert_eq!(load(&d).unwrap().rows[8][3], -1.);
        d["node_graph"]["bump_map_correction"] = json!(0);
        assert!(load(&d).is_err());
    }

    #[test]
    fn reject_non_uniform_or_mixed_medium() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_transparent":true,
          "node_graph":{"version":2,"ops":[["constant",0,[],[[0,0,0,0]]]],"leaves":[[11,0,vec![0;28]]]}});
        let load = |d: &Value| Program::read(Path::new("."), d, &mut Atlas::default());
        assert!(load(&d).unwrap().medium);
        d["node_graph"]["ops"]
            .as_array_mut()
            .unwrap()
            .push(json!(["coord", 0, [], []]));
        assert!(load(&d).is_err());
        d["node_graph"]["ops"].as_array_mut().unwrap().pop();
        d["node_graph"]["leaves"]
            .as_array_mut()
            .unwrap()
            .push(json!([0, 1, vec![0; 28]]));
        assert!(load(&d).is_err());
    }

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
    fn packed_image_rows_are_bounded_and_keep_byte_patterns() {
        let root = std::env::temp_dir().join(format!("nb-node-bytes-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let file = root.join("node0.rgba");
        fs::write(&file, [255u8; 16]).unwrap();
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
            "ops":[["constant",0,[],[[0,0,0,0]]],["image8",0,[0],[[0,2,2,0]]]],"leaves":[[0,1,vec![0;28]]]}});
        let mut atlas = Atlas::default();
        let program = Program::read(&root, &d, &mut atlas).unwrap();
        assert_eq!(program.rows[17][1], 128.);
        assert_eq!(atlas.rows[0][3].to_bits(), u32::MAX);
        d["node_graph"]["ops"][1][3][0][1] = json!(3);
        assert!(Program::read(&root, &d, &mut atlas).is_err());
        d["node_graph"]["ops"][1] = json!(["image", 0, [0], [[0, 1, 1, 0]]]);
        assert!(Program::read(&root, &d, &mut atlas).is_err());
        for (name, mode, pixels) in [("gray8", 256., 16), ("rgb8", 384., 5)] {
            d["node_graph"]["ops"][1] = json!([name, 64, [0], [[0, pixels, 1, 0]]]);
            let p = Program::read(&root, &d, &mut atlas).unwrap();
            assert_eq!(p.rows[17][1], mode + 64.);
            d["node_graph"]["ops"][1][3][0][1] = json!(pixels + 1);
            assert!(Program::read(&root, &d, &mut atlas).is_err());
        }
        fs::remove_file(file).unwrap();
        fs::remove_dir(root).unwrap();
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
        // The program cap is independent of register pressure. These
        // literals have disjoint lifetimes, apart from the pinned zero.
        let literal = json!(["constant", 0, [], [[0, 0, 0, 0]]]);
        for n in [64, 65, 512, 513] {
            d["node_graph"]["ops"] = json!(vec![literal.clone(); n]);
            assert_eq!(load(&d).is_ok(), n <= 512, "program length {n}");
        }
    }
}
