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
    // Instanced programs only. Resolve offsets during validation, then
    // read each checked byte range directly into shared Metal memory.
    plan: Option<Streams>,
    loaded: std::collections::HashMap<(usize, usize, bool), usize>,
}

#[derive(Default)]
struct Streams {
    rows: usize,
    spans: Vec<(std::path::PathBuf, usize, usize, bool)>,
    textures: Option<Textures>,
}

/// Rows at the start of a streamed atlas that hold Metal texture handles,
/// two 8-byte handles per row.
pub(crate) const TEXTURE_TABLE_ROWS: usize = 2048;
/// Largest side of a hardware-sampled node image.
pub(crate) const TEXTURE_MAX_SIDE: usize = 16384;

/// A node image that the instanced renderer samples through a Metal texture.
/// It is read from its own file and takes no atlas rows.
pub(crate) struct NodeTexture {
    pub path: std::path::PathBuf,
    pub width: usize,
    pub height: usize,
    pub packed: bool,
}

impl NodeTexture {
    /// Length of the image file: packed images are padded to whole rows.
    pub(crate) fn bytes(&self) -> usize {
        let texels = self.width * self.height;
        (if self.packed { texels.div_ceil(4) } else { texels }) * 16
    }
}

#[derive(Default)]
struct Textures {
    float_filter: bool,
    images: Vec<NodeTexture>,
    // Image id, width, height and packing -> 1-based table slot.
    slots: std::collections::HashMap<(usize, usize, usize, bool), u32>,
}

impl Textures {
    /// The table slot of an image, or 0 when it must stay in the atlas.
    fn slot(&mut self, root: &Path, id: usize, width: usize, height: usize, packed: bool) -> u32 {
        if width.max(height) > TEXTURE_MAX_SIDE || !(packed || self.float_filter) {
            return 0;
        }
        let next = self.images.len() + 1;
        if let Some(slot) = self.slots.get(&(id, width, height, packed)) {
            return *slot;
        }
        if next > 2 * TEXTURE_TABLE_ROWS {
            return 0;
        }
        let path = root.join(format!("node{id}.rgba"));
        self.images.push(NodeTexture {
            path,
            width,
            height,
            packed,
        });
        self.slots.insert((id, width, height, packed), next as u32);
        next as u32
    }
}

#[cfg(any(test, feature = "huge-scenes"))]
impl Atlas {
    pub(crate) fn streaming() -> Self {
        Self {
            plan: Some(Streams::default()),
            ..Default::default()
        }
    }

    /// A streaming atlas whose images are also sampled through Metal textures.
    /// Float images need `float_filter` (32-bit float filtering) to qualify.
    pub(crate) fn streaming_textures(float_filter: bool) -> Self {
        Self {
            plan: Some(Streams {
                rows: TEXTURE_TABLE_ROWS,
                textures: Some(Textures {
                    float_filter,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    pub(crate) fn stream_rows(&self) -> usize {
        self.plan.as_ref().expect("streaming atlas").rows
    }

    /// Images to upload as textures, in table order (slot k is index k - 1).
    pub(crate) fn textures(&self) -> &[NodeTexture] {
        self.plan
            .as_ref()
            .and_then(|p| p.textures.as_ref())
            .map(|t| t.images.as_slice())
            .unwrap_or(&[])
    }

    pub(crate) fn read_span(path: &Path, dst: &mut [u8], packed: bool) -> Result<(), String> {
        use std::io::Read;
        let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if f.metadata().map_err(|e| e.to_string())?.len() != dst.len() as u64 {
            return Err(format!("invalid node asset {}", path.display()));
        }
        f.read_exact(dst).map_err(|e| e.to_string())?;
        if f.read(&mut [0u8]).map_err(|e| e.to_string())? != 0 {
            return Err("node asset changed".into());
        }
        if !packed
            && dst
                .chunks_exact(4)
                .any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite())
        {
            return Err("nonfinite node asset".into());
        }
        Ok(())
    }

    pub(crate) fn read_into(&self, mut output: &mut [u8]) -> Result<(), String> {
        use rayon::prelude::*;
        let plan = self.plan.as_ref().ok_or("expected a streaming atlas")?;
        if plan.rows * 16 != output.len() {
            return Err("atlas buffer length".into());
        }
        let mut cursor = 0;
        let mut jobs = Vec::with_capacity(plan.spans.len());
        for (path, first, size, packed) in &plan.spans {
            let (padding, data) = output.split_at_mut((first - cursor) * 16);
            padding.fill(0);
            let (slice, rest) = data.split_at_mut(size * 16);
            jobs.push((path, slice, *packed));
            output = rest;
            cursor = first + size;
        }
        jobs.into_par_iter()
            .try_for_each(|(path, dst, packed)| Self::read_span(path, dst, packed))
    }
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
fn asset(
    root: &Path,
    name: String,
    count: Option<usize>,
    packed: bool,
    rows: &mut Vec<Row>,
    instanced: bool,
) -> Result<usize, String> {
    let path = root.join(name);
    let len = fs::metadata(&path).map_err(|e| e.to_string())?.len();
    // The atlas uses 256-row page indices, distinct from the 24-bit
    // program offsets. Opt in to a second GiB only on larger machines.
    let large_atlas = count.is_some() && std::env::var("NB_LARGE_ATLAS").as_deref() == Ok("1");
    let max_rows = if instanced && count.is_some() {
        6u64 << 26
    } else if large_atlas {
        1 << 27
    } else {
        1 << 26
    };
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
    #[cfg(test)]
    pub(crate) fn specialize(&self, single_light: bool) -> Option<String> {
        self.emit_graph(single_light, false)
    }

    #[cfg(feature = "huge-scenes")]
    pub(crate) fn specialize_compact(&self) -> Option<String> {
        self.emit_graph(false, true)
    }

    #[cfg(any(test, feature = "huge-scenes"))]
    fn emit_graph(&self, single_light: bool, compact: bool) -> Option<String> {
        use std::fmt::Write;
        let count = self.rows[11][0] as usize;
        if count > if compact { 44 } else { 40 } {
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
        for i in 0..count {
            let [code, mode, len, slot] = self.rows[offset].map(|x| x as usize);
            let i = if compact { slot } else { i };
            ray_input |= (35..=37).contains(&code);
            let rows = offset + 4;
            literals.push((code == 0).then(|| self.rows[rows]));
            if code == 0 {
                writeln!(out, "r[{i}]=g[{rows}];").ok()?;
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
            writeln!(out,"#define NB_FIXED_SOCKETS 1\n#define NB_BASE_REG {}\n#define NB_ROUGH_REG {}\n#define NB_IOR_REG {}\n#define NB_METAL_REG {}",index(1),index(3),index(4),index(5)).ok()?;
        }
        writeln!(out, "return g+{offset};").ok()?;
        Some(out)
    }

    pub fn read(root: &Path, desc: &Value, atlas: &mut Atlas) -> Result<Self, String> {
        Self::read_impl(root, desc, atlas, false, None)
    }

    #[cfg(any(test, feature = "huge-scenes"))]
    pub(crate) fn read_instanced(root: &Path, desc: &Value, atlas: &mut Atlas) -> Result<Self, String> {
        Self::read_impl(root, desc, atlas, true, None)
    }

    // Geometry determines the length of the final, per-corner block.
    // Plan its offset now. The caller must fill it after the publication barrier.
    #[cfg(any(test, feature = "huge-scenes"))]
    pub(crate) fn layout_instanced(
        root: &Path,
        desc: &Value,
        atlas: &mut Atlas,
        corners: usize,
    ) -> Result<Self, String> {
        Self::read_impl(root, desc, atlas, true, Some(corners))
    }

    fn read_impl(
        root: &Path,
        desc: &Value,
        atlas: &mut Atlas,
        instanced: bool,
        corners: Option<usize>,
    ) -> Result<Self, String> {
        let graph = &desc["node_graph"];
        let ops = list(&graph["ops"])?;
        let leaves = list(&graph["leaves"])?;
        if (graph["version"] != 1 && graph["version"] != 2)
            || !(1..=if instanced { 384 } else { 64 }).contains(&ops.len())
            || !(1..=8).contains(&leaves.len())
        {
            return Err("invalid node program size or version".into());
        }
        let instance: [Row; 11] = serde_json::from_value(desc["node_instance"].clone()).map_err(|e| e.to_string())?;
        let mut rows = instance.to_vec();
        // Use inverse-transpose padding. Instanced programs reserve 8.w for
        // their opcode mask. Older snapshots inherit Blender's enabled default.
        let correction_row = if instanced { 9 } else { 8 };
        rows[correction_row][3] = match graph.get("bump_map_correction") {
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
                Some("image" | "image8") => (15, 1),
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
                Some("strand") if instanced => (40, 0),
                Some("window") if instanced => (41, 0),
                Some("channel_data") if instanced => (42, 0),
                Some("hosek_sky") if instanced => (43, 1),
                _ => return Err("unknown node operation".into()),
            };
            let packed = op[0] == "image8";
            let mode = if code == 15 {
                {
                    let mode = index(&op[1], if instanced { 384 } else { 128 })?;
                    if mode & 128 != 0 {
                        return Err("reserved image bit".into());
                    }
                    mode | (usize::from(packed) << 7)
                }
            } else if code == 37 {
                let query = index(&op[1], 128 << 4)?;
                if query & 2 != 0 && query != 2 {
                    return Err("invalid bevel flags".into());
                }
                query
            } else {
                index(&op[1], 256)?
            };
            if (code == 42 && (mode / 8 >= list(&desc["channels"])?.len() || mode >= 64)) || (code == 40 && mode >= 6) {
                return Err("invalid instance channel".into());
            }
            let payload = list(&op[3])?.len();
            let valid = match code {
                0 | 15 | 22 => payload == 1,
                // Bump endpoints and their matching coordinate differences share
                // a filter width. Older captures carry no explicit socket value.
                1 | 13 | 42 if instanced && payload == 1 => op[3][0][0]
                    .as_f64()
                    .is_some_and(|width| width >= 0.0 && (width as f32).is_finite()),
                24 | 31 | 39 => payload == 257,
                43 => mode == 0 && payload == 11,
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
                images.push((rows.len(), id, w, h, packed, mode & 256 != 0));
            }
            for row in list(&op[3])? {
                rows.push(serde_json::from_value::<Row>(row.clone()).map_err(|e| e.to_string())?);
            }
            if code == 15 && atlas.plan.as_ref().is_some_and(|p| p.textures.is_some()) {
                // A second payload row carries the texture slot (set below).
                let header = rows.len() - 5;
                rows[header][2] = 2.;
                rows.push([0.; 4]);
            }
        }
        if leaves
            .iter()
            .any(|l| l[0].as_u64().is_some_and(|v| (11..=13).contains(&v)))
            && (leaves.len() != 1
                || desc["node_transparent"] != true
                || !instanced
                    && ops.iter().any(|op| {
                        !matches!(op[0].as_str(), Some("constant" | "scalar" | "math"))
                            && !(op[0] == "path" && op[1] == 0)
                    }))
        {
            return Err("a medium must be the only closure on a null boundary".into());
        }
        let bump_reference = match graph.get("bump_reference") {
            None => 0,
            Some(id) if instanced && graph["version"] == 2 && leaves.len() == 1 => {
                let slot = index(id, ops.len())?;
                if ops[slot][0] != "bump" {
                    return Err("invalid displacement normal".into());
                }
                slot
            }
            Some(_) => return Err("unsupported displacement normal".into()),
        };
        for leaf in leaves {
            let kind = index(&leaf[0], if instanced { 16 } else { 14 })?;
            // Only v2 instanced Glossy understands distribution 2 (Beckmann).
            let glossy = instanced && graph["version"] == 2 && kind == 2;
            let mode = index(&leaf[1], if glossy { 3 } else { 2 })?;
            rows.push([kind as f32, mode as f32, bump_reference as f32, 0.]);
            let mut inputs = [[0.; 4]; 7];
            refs(
                &leaf[2],
                if graph["version"] == 2 { 28 } else { 26 },
                ops.len(),
                &mut inputs,
            )?;
            rows.extend(inputs);
        }

        for (slot, id, w, h, packed, cubic) in images {
            // Cubic filtering reads the atlas in the shader; the rest go
            // through the sampler and keep no copy in the atlas.
            if let Some(t) = atlas.plan.as_mut().and_then(|p| p.textures.as_mut()).filter(|_| !cubic) {
                let k = t.slot(root, id, w, h, packed);
                if k != 0 {
                    rows[slot][0] = 0.;
                    rows[slot + 1][0] = k as f32;
                    continue;
                }
            }
            let size = w * h;
            let offset = if let Some(off) = atlas.loaded.get(&(id, size, packed)) {
                *off
            } else {
                let count = if packed { size.div_ceil(4) } else { size };
                let off = if let Some(plan) = &mut atlas.plan {
                    let first = plan.rows.next_multiple_of(256);
                    if !instanced || count == 0 || first + count >= 6usize << 26 {
                        return Err("invalid or excessive streamed node asset".into());
                    }
                    plan.spans
                        .push((root.join(format!("node{id}.rgba")), first, count, packed));
                    plan.rows = first + count;
                    first / 256
                } else {
                    atlas.rows.resize(atlas.rows.len().next_multiple_of(256), [0.; 4]);
                    asset(
                        root,
                        format!("node{id}.rgba"),
                        Some(count),
                        packed,
                        &mut atlas.rows,
                        instanced,
                    )? / 256
                };
                atlas.loaded.insert((id, size, packed), off);
                off
            };
            rows[slot][0] = offset as f32;
        }
        if desc["node_attr"].is_u64() {
            let id = index(&desc["node_attr"], 16384)?;
            let offset = rows.len();
            if let Some(count) = corners {
                if count == 0 || count >= (1 << 24) - offset {
                    return Err("invalid planned attribute length".into());
                }
                rows[11][2] = offset as f32;
                rows[11][3] = count as f32;
            } else {
                asset(root, format!("attr{id}.rgba"), None, false, &mut rows, false)?;
                if rows.len() >= 1 << 24 {
                    return Err("oversized attribute buffer".into());
                }
                rows[11][2] = offset as f32;
                rows[11][3] = (rows.len() - offset) as f32;
            }
        }
        if rows.iter().flatten().any(|f| !f.is_finite()) {
            return Err("nonfinite node data".into());
        }
        Ok(Self {
            rows,
            transparent: desc["node_transparent"] == true,
            medium: leaves
                .iter()
                .any(|l| l[0].as_u64().is_some_and(|v| (11..=13).contains(&v))),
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
            let mut instance = d.clone();
            instance["channels"] = json!([]);
            let query = Program::read_instanced(Path::new("."), &instance, &mut Atlas::default());
            assert_eq!(query.is_ok(), valid, "instance query mode {mode}");
            assert_eq!(result.is_ok(), valid, "query mode {mode}");
            if let Ok(program) = result {
                assert_eq!(program.rows[17][1], mode as f32);
            }
        }
    }

    #[test]
    fn beckmann_tag_is_specific_to_instanced_glossy() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"channels":[],"node_graph":{"version":2,
            "ops":[["constant",0,[],[[1,1,1,1]]]],"leaves":[[2,2,vec![0;28]]]}});
        let load = |d: &Value| Program::read_instanced(Path::new("."), d, &mut Atlas::default());
        let p = load(&d).unwrap();
        assert_eq!(p.rows[p.rows.len() - 8], [2., 2., 0., 0.]);
        assert!(Program::read(Path::new("."), &d, &mut Atlas::default()).is_err());
        d["node_graph"]["leaves"][0][0] = json!(3);
        assert!(load(&d).is_err());
        d["node_graph"]["leaves"][0][0] = json!(2);
        d["node_graph"]["leaves"][0][1] = json!(3);
        assert!(load(&d).is_err());
    }

    #[test]
    fn bump_shadow_correction_defaults_on_and_round_trips_off() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
            "ops":[["constant",0,[],[[1,1,1,1]]]],"leaves":[[1,0,vec![0;28]]]}});
        let load = |d: &Value| Program::read(Path::new("."), d, &mut Atlas::default());
        assert_eq!(load(&d).unwrap().rows[8][3], 0.);
        let instanced = |d: &Value| Program::read_instanced(Path::new("."), d, &mut Atlas::default());
        d["channels"] = json!([]);
        assert_eq!(instanced(&d).unwrap().rows[9][3], 0.);
        d["node_graph"]["bump_map_correction"] = json!(false);
        assert_eq!(load(&d).unwrap().rows[8][3], -1.);
        d["node_instance"][8][3] = json!(7);
        let p = instanced(&d).unwrap();
        assert_eq!(p.rows[8][3], 7.);
        assert_eq!(p.rows[9][3], -1.);
        d["node_graph"]["bump_map_correction"] = json!(0);
        assert!(load(&d).is_err());
        assert!(instanced(&d).is_err());
    }

    #[test]
    fn sky_requires_direction_and_all_xyz_coefficients() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"node_graph":{"version":2,
            "ops":[["constant",0,[],[[1,1,1,1]]],["hosek_sky",0,[0],vec![[1.;4];11]]],
            "leaves":[[7,0,vec![0;28]]]}});
        let read = |v: &Value| Program::read_instanced(Path::new("."), v, &mut Atlas::default());
        assert!(read(&d).is_ok());
        d["node_graph"]["ops"][1][3].as_array_mut().unwrap().pop();
        assert!(read(&d).is_err());
    }

    #[test]
    fn hair_graph_requires_the_instanced_geometry_and_checked_attributes() {
        let mut d = json!({"node_instance":vec![[0.;4];11],"channels":[["uv","UVMap"]],
          "node_graph":{"version":2,"ops":[["constant",0,[],[[1,1,1,1]]],["strand",1,[],[]],["channel_data",1,[],[]]],
          "leaves":[[14,0,vec![0;28]],[14,1,vec![0;28]]]}});
        let read = |x: &Value| Program::read_instanced(Path::new("."), x, &mut Atlas::default());
        assert!(Program::read(Path::new("."), &d, &mut Atlas::default()).is_err());
        let program = read(&d).unwrap();
        assert_eq!(program.rows[11][..2], [3., 2.]);
        assert!(!program.transparent && !program.medium);
        d["node_graph"]["leaves"][0][0] = json!(15);
        assert!(Program::read(Path::new("."), &d, &mut Atlas::default()).is_err());
        assert!(!read(&d).unwrap().medium);
        d["node_graph"]["leaves"][0][0] = json!(16);
        assert!(read(&d).is_err());
        d["node_graph"]["leaves"][0][0] = json!(14);
        for (i, bad) in [(1, 6), (2, 8)] {
            let mode = d["node_graph"]["ops"][i][1].take();
            d["node_graph"]["ops"][i][1] = json!(bad);
            assert!(read(&d).is_err());
            d["node_graph"]["ops"][i][1] = mode;
        }
        d["node_graph"]["leaves"][0][2][4] = json!(3);
        assert!(read(&d).is_err());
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
        let quality = Program::read(Path::new("."), &d, &mut Atlas::default())
            .unwrap()
            .specialize(false)
            .unwrap();
        assert!(quality.contains("NB_UNROLLED"));
        assert!(!quality.contains("NB_SPECIALIZED") && !quality.contains("NB_FIXED_SOCKETS"));
        assert!(!a.contains("23456"));
        d["node_graph"]["ops"][3][3][0][0] = json!(0.8);
        assert_eq!(a, load(&d));
        d["node_graph"]["leaves"][0][2][13] = json!(1);
        assert!(!load(&d).contains("NB_FIXED_SOCKETS"));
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
    fn staged_attributes_match_eager_program_and_reject_short_and_nan_spans() {
        let root = std::env::temp_dir().join(format!("nb-stage-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let d = json!({"node_instance":vec![[0.;4];11],"node_attr":2, "node_graph":{"version":2,
            "ops":[["constant",0,[],[[0,0,0,0]]]],"leaves":[[0,1,vec![0;28]]]}});
        let layout = |n| Program::layout_instanced(&root, &d, &mut Atlas::streaming(), n);
        assert!(layout(0).is_err() && layout(1 << 24).is_err());
        let staged = layout(3).unwrap();
        let path = root.join("attr2.rgba");
        let mut dst = [0u8; 48];
        assert!(Atlas::read_span(&path, &mut dst, false).is_err());
        fs::write(&path, [255u8; 48]).unwrap();
        assert!(Atlas::read_span(&path, &mut dst, false).is_err());
        fs::write(&path, [0u8; 48]).unwrap();
        assert!(Atlas::read_span(&path, &mut dst[..32], false).is_err());
        Atlas::read_span(&path, &mut dst, false).unwrap();
        let eager = Program::read_instanced(&root, &d, &mut Atlas::streaming()).unwrap();
        let len = staged.rows.len();
        assert_eq!(staged.rows, eager.rows[..len]);
        assert_eq!(eager.rows.len(), len + 3);
        fs::remove_dir_all(&root).unwrap();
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
        let mut stream = Atlas::streaming();
        let p = Program::read_instanced(&root, &d, &mut stream).unwrap();
        assert_eq!(p.rows, program.rows);
        Program::read_instanced(&root, &d, &mut stream).unwrap();
        assert_eq!(stream.stream_rows(), 1);
        assert!(stream.rows.is_empty());
        let mut bytes = [0u8; 16];
        stream.read_into(&mut bytes).unwrap();
        assert_eq!(bytes, [255u8; 16]);
        assert!(stream.read_into(&mut bytes[..15]).is_err());
        // The same image through a texture: a table slot instead of a page.
        let mut sampled = Atlas::streaming_textures(false);
        for _ in 0..2 {
            let p = Program::read_instanced(&root, &d, &mut sampled).unwrap();
            assert_eq!(p.rows.len(), program.rows.len() + 1);
            assert_eq!((p.rows[17][2], p.rows[21][0], p.rows[22][0]), (2., 0., 1.));
        }
        assert_eq!((sampled.textures().len(), sampled.textures()[0].bytes()), (1, 16));
        assert_eq!(sampled.stream_rows(), TEXTURE_TABLE_ROWS);
        d["node_graph"]["ops"][1][3][0][1] = json!(3);
        assert!(Program::read(&root, &d, &mut atlas).is_err());
        d["node_graph"]["ops"][1] = json!(["image", 0, [0], [[0, 1, 1, 0]]]);
        assert!(Program::read(&root, &d, &mut atlas).is_err());
        let mut float = Atlas::streaming();
        Program::read_instanced(&root, &d, &mut float).unwrap();
        assert!(float.read_into(&mut bytes).is_err());
        fs::write(&file, [0u8; 17]).unwrap();
        assert!(stream.read_into(&mut bytes).is_err());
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
        d["node_graph"]["ops"] = json!(vec![json!(["constant", 0, [], [[0, 0, 0, 0]]]); 65]);
        assert!(load(&d).is_err());
    }
}
