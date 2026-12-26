//! Native two-level rendering of evaluated material programs. All images, geometry
//! and hair come from the render dependency graph. No access to reference films.
use super::*;
use crate::material_nodes::{Atlas, NodeTexture, Program};
use serde_json::{json, Value};
use std::io::Write;

mod adaptive;
mod archive;
mod bands;
mod build_budget;
mod features;
mod footprint;
mod guides;
mod moments;
mod motion;
mod optics;
#[cfg(test)]
mod path_features_test;
mod pipeline;
#[cfg(test)]
mod range_test;
#[cfg(test)]
mod rectangle_test;
mod registers;
mod ribbons;
mod shared;
mod world;

const CAMERA_SPP: std::ops::RangeInclusive<u32> = 1..=8192;

// fault[0] remains the hard error mask. Only diagnostic builds of the shader
// can access the two nine-word records following it (see trace_interval).
const INTERVAL_WORDS: usize = 9;
const WALK_WORDS: usize = 1 + 2 * INTERVAL_WORDS;

fn log_intervals(status: &[u32; WALK_WORDS]) {
    let (records, _) = status[1..].as_chunks::<INTERVAL_WORDS>();
    for (site, record) in ["transmit_scene", "scatter_disk"].into_iter().zip(records) {
        let [count, x, y, prior, distance, next, curve, instance, primitive] = *record;
        if count == 0 {
            eprintln!("NB_DEBUG_INTERVAL {site} none");
            continue;
        }
        eprintln!(
            "NB_DEBUG_INTERVAL {site} count={count} pixel=({x},{y}) prior={:?} distance={:?} next={:?} \
             bits=[{prior:08x},{distance:08x},{next:08x}] curve={curve} instance={instance} primitive={primitive}",
            f32::from_bits(prior),
            f32::from_bits(distance),
            f32::from_bits(next),
        );
    }
}

// Specialize small layouts, not texture IDs or constants. If any program
// needs the VM, zero selects the interpreted branch of the same kernel.
#[derive(Default)]
struct Layouts {
    bodies: Vec<String>,
    ops: usize,
    // Bit i records a valid medium program with layout i. A layout can
    // first occur on a surface and be reused later by a volume.
    media: u32,
    fallback: bool,
}

impl Layouts {
    fn observe(&mut self, p: &mut Program) {
        p.rows[8][3] = 0.;
        let Some(body) = p.specialize_compact() else {
            self.fallback = true;
            return;
        };
        let id = self.bodies.iter().position(|x| *x == body).unwrap_or(self.bodies.len());
        if id == self.bodies.len() {
            let cost = p.rows[11][0] as usize;
            if id >= 32 || self.ops + cost > 896 {
                self.fallback = true;
                return;
            }
            self.ops += cost;
            self.bodies.push(body);
        }
        if p.medium {
            self.media |= 1 << id;
        }
        // xyz is the original inverse row. w was padding, unrelated to
        // the independent shadow opcode in row 7 and tangent flag in 10.
        p.rows[8][3] = (id + 1) as f32;
    }
    fn source(&self) -> String {
        if self.bodies.is_empty() {
            return String::new();
        }
        if self.fallback {
            self.graph(u32::MAX)
        } else {
            format!("#define NB_UNROLLED 1\n{}", self.graph(u32::MAX))
        }
    }
    // Emitted inside the optical depth loop. Do not inline all of the
    // surface shaders in every path and shadow step. Share the original
    // slot numbering, leaf offsets, register operands and runtime data.
    fn medium_source(&self) -> String {
        if self.media == 0 {
            return "return node_eval(g,q,r);".into();
        }
        let mut code = self.graph(self.media);
        // A long surface graph can share the scene with small volume graphs.
        // Layout zero always executes the original interpreter.
        if self.fallback {
            code.push_str("return node_eval(g,q,r);");
        }
        code
    }
    fn graph(&self, mask: u32) -> String {
        let mut code = String::from("switch(uint(g[8].w)){\n");
        for (i, body) in self.bodies.iter().enumerate() {
            if mask & (1 << i) == 0 {
                continue;
            }
            code.push_str(&format!(
                "case {}u:{{{}}}\n",
                i + 1,
                body.replace("#define NB_UNROLLED 1", "")
            ));
        }
        code.push_str(if self.fallback {
            "default:break;}\n"
        } else {
            "default:return g;}\n"
        });
        code
    }
}

fn depth_pass(has_passes: bool, threshold: Option<f32>) -> Result<Option<f32>> {
    if let Some(alpha) = threshold {
        if !has_passes || !(0.0..=1.0).contains(&alpha) {
            return Err("invalid view layer depth alpha threshold".into());
        }
    }
    Ok(threshold)
}

#[derive(Deserialize)]
struct Spec {
    basis: String,
    width: u32,
    height: u32,
    /// Optional diagnostic window, in top-left coordinates of the full film.
    #[serde(default)]
    border: Option<[u32; 4]>,
    camera: [[f32; 4]; 10],
    #[serde(default)]
    environment: Option<[u32; 2]>,
    /// A linked background can be visible without participating in light draws.
    #[serde(default)]
    environment_bsdf_only: bool,
    #[serde(default)]
    camera_passes: Option<[f32; 4]>,
    /// A connected Depth socket uses the evaluated layer's alpha cutoff.
    #[serde(default)]
    depth_alpha_threshold: Option<f32>,
    #[serde(default)]
    pixel_filter: footprint::Filter,
    lamps: Vec<[[f32; 4]; 6]>,
    #[serde(default)]
    lamp_ranges: Vec<[f32; 4]>,
    #[serde(default)]
    light_tree: bool,
    materials: Vec<Value>,
    assets: Vec<Shape>,
    stats: Counts,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Delta {
    #[serde(default)]
    locations: std::collections::BTreeMap<usize, [f32; 3]>,
    camera: Option<[[f32; 4]; 10]>,
    #[serde(default)]
    lamps: std::collections::BTreeMap<usize, [[f32; 4]; 6]>,
    #[serde(default)]
    materials: std::collections::BTreeMap<usize, Value>,
}
impl Delta {
    fn apply(self, s: &mut Spec) -> Result<std::collections::BTreeMap<usize, [f32; 3]>> {
        if self
            .locations
            .iter()
            .any(|(&idx, xyz)| idx >= s.stats.placements as usize || !xyz.iter().all(|x| x.is_finite()))
        {
            return Err("invalid placement edit".into());
        }
        if let Some(camera) = self.camera {
            s.camera = camera;
        }
        for (k, lamp) in self.lamps {
            *s.lamps.get_mut(k).ok_or("unknown light")? = lamp;
        }
        for (k, m) in self.materials {
            let old = s.materials.get_mut(k).ok_or("unknown material")?;
            if ["name", "channels", "node_attr", "node_instance"]
                .iter()
                .any(|key| m[*key] != old[*key])
            {
                return Err("incompatible material update".into());
            }
            *old = m;
        }
        Ok(self.locations)
    }
}
#[derive(Clone, Copy, Deserialize)]
struct Shape {
    base: u32,
    count: u32,
    stride: u32,
    channel: u32,
    mat: usize,
}
#[derive(Deserialize)]
struct Counts {
    corners: u32,
    points: u32,
    strands: u32,
    placements: u32,
    extra: u32,
}
type Device = ProtocolObject<dyn MTLDevice>;

// These operators are functions of other registers only. Any operation
// consulting a position, texture, time or ray must keep spatial integration.
fn homogeneous(m: &Value) -> bool {
    m["node_graph"]["ops"].as_array().is_some_and(|ops| {
        !ops.is_empty()
            && ops
                .iter()
                .all(|op| matches!(op[0].as_str(), Some("constant" | "math" | "vector" | "scalar")))
    })
}

fn read_stream(d: &Device, dir: &Path, name: &str, count: u32, stride: u32) -> Result<Buffer> {
    let n = count as usize * stride as usize;
    if n > 3 << 30 {
        return Err(format!("invalid stream {name}"));
    }
    let mut file: Box<dyn Read> = match File::open(dir.join(name)) {
        Ok(f) => {
            if f.metadata().map_err(|e| e.to_string())?.len() != n as u64 {
                return Err(format!("invalid stream {name}"));
            }
            Box::new(f)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let f = File::open(dir.join(format!("{name}.gz"))).map_err(|e| format!("{name}: {e}"))?;
            Box::new(flate2::read::MultiGzDecoder::new(BufReader::new(f)))
        }
        Err(e) => return Err(e.to_string()),
    };
    let mut b = d
        .newBufferWithLength_options(n.max(16), MTLResourceOptions::StorageModeShared)
        .ok_or("stream allocation")?;
    let bytes = region(&mut b, 0, count, stride as usize)?;
    file.read_exact(bytes).map_err(|e| e.to_string())?;
    // Force end-of-stream (including gzip trailer verification). Never decode
    // into an unbounded intermediate even for a corrupt input.
    if file.read(&mut [0u8]).map_err(|e| e.to_string())? != 0 {
        return Err(format!("overlong stream {name}"));
    }
    validate_positions(bytes)?;
    Ok(b)
}

/// An unconnected Mix branch often contains an expensive colour graph
/// even though the shader is fully opaque for shadow rays. Prove a zero
/// null weight from constants and Is Camera Ray only. Unknowns stay dynamic.
/// Called after Program has validated all register and terminal references.
fn opaque_for_shadow(m: &Value) -> bool {
    let g = &m["node_graph"];
    let mut zero = Vec::new();
    let ops = g["ops"].as_array().unwrap();
    for op in ops {
        let arg = |i: usize| zero[op[2][i].as_u64().unwrap() as usize];
        let mode = op[1].as_u64().unwrap();
        let z = match op[0].as_str() {
            Some("constant") => op[3][0][0].as_f64() == Some(0.),
            Some("path") => mode == 0,
            Some("weight") => arg(0) || (mode != 0 && arg(1)),
            Some("math") if mode == 2 => arg(0) || arg(1),
            _ => false,
        };
        zero.push(z);
    }
    g["leaves"].as_array().unwrap().iter().all(|l| {
        let reg = |i: usize| l[2][i].as_u64().unwrap() as usize;
        match l[0].as_u64().unwrap() {
            6 => zero[reg(0)],
            0 => ops[reg(7)][0] == "constant" && ops[reg(7)][3][0][0].as_f64() == Some(1.),
            11..=13 => false,
            _ => true,
        }
    })
}

// Untransformed shape areas do not account for scaled instances. Sum
// transformed edge cross products, without subtracting translated points.
fn triangle_light_areas(corners: &[u8], basis: [[f32; 3]; 3]) -> impl Iterator<Item = f64> + '_ {
    let point = move |bytes: &[u8]| -> [f64; 3] {
        let x = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as f64;
        std::array::from_fn(|k| x(0) * basis[0][k] as f64 + x(4) * basis[1][k] as f64 + x(8) * basis[2][k] as f64)
    };
    corners.chunks_exact(96).map(move |tri| {
        let a = point(tri);
        let b = point(&tri[32..]);
        let c = point(&tri[64..]);
        0.5 * (0..3)
            .map(|k| {
                let j = (k + 1) % 3;
                ((b[k] - a[k]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[k] - a[k])).powi(2)
            })
            .sum::<f64>()
            .sqrt()
    })
}

// The light draw knows the surface point and incoming direction, but
// not the path history. One transparent closure may gate the emission.
// Scattering mixtures, ray queries and media keep the hit estimator.
fn emitter_program(material: &Value) -> bool {
    let g = &material["node_graph"];
    let Some(leaves) = g["leaves"].as_array() else {
        return false;
    };
    let transparent = material["node_transparent"] == true;
    match leaves.as_slice() {
        [e] if e[0] == 7 && !transparent => {}
        [a, b] if transparent && ((a[0] == 6 && b[0] == 7) || (a[0] == 7 && b[0] == 6)) => {}
        _ => return false,
    }
    material.get("medium_index").is_none()
        && g["ops"].as_array().is_some_and(|ops| {
            ops.iter().all(|op| match op[0].as_str() {
                // Generated, Object, UV, Position, Backfacing and Reflection.
                Some("coord") => match op[1].as_u64() {
                    Some(0..=3) => true,
                    Some(7 | 9) => transparent,
                    _ => false,
                },
                Some("constant" | "mapping" | "gradient" | "math" | "image" | "mix" | "ramp") => true,
                Some("weight" | "hosek_sky" | "curves" | "hue_sat") => transparent,
                _ => false,
            })
        })
}

#[derive(Default)]
struct Emitters {
    area: f64,
    // Raw float words in the existing shading buffer. IDs must not be
    // rounded through a numeric conversion at either end.
    cdf: Vec<[f32; 3]>,
    disabled: bool,
}

impl Emitters {
    // to_unit() supplies 24 random bits. At most half the distribution
    // belongs to mesh lights, even if all of them support direct draws.
    const GRID: u32 = 1 << 24;

    fn disable(&mut self) {
        self.cdf = Vec::new();
        self.area = 0.;
        self.disabled = true;
    }

    fn accepts(&self, mask: u32) -> bool {
        // Shadow visibility controls intersections along a shadow ray.
        // It does not exclude a light from the direct distribution. In
        // particular, a BSDF ray stops at the near side of a non-shadowing
        // shell while a light draw can also see its far side.
        !self.disabled && mask & 14 == 14
    }

    fn push(&mut self, instance: u32, triangle: u32, area: f64) {
        if self.disabled || area <= 0. {
            return;
        }
        let end = self.area + area;
        // A rounded prefix may equal its predecessor. Reserve a distinct
        // interval for it in append(), once the full density is known.
        if !(end as f32).is_finite() || self.cdf.len() >= (Self::GRID / 2) as usize {
            self.disable();
            return;
        }
        self.area = end;
        self.cdf
            .push([f32::from_bits(instance), f32::from_bits(triangle), end as f32]);
    }

    fn append(self, tables: &mut Vec<f32>, inv_area: f32) -> f32 {
        let offset = f32::from_bits(tables.len() as u32);
        // inv_area includes hit-only lights. Reserve the closest whole
        // number of draws for this subset, then round its internal edges.
        let scale = f64::from(inv_area) * f64::from(Self::GRID);
        let slots = (self.area * scale).round() as u32;
        let count = self.cdf.len() as u32;
        if count == 0 || slots < count || slots > Self::GRID / 2 {
            // mesh_hit can only identify support for the table as a whole.
            // Keep every BSDF hit if even one triangle would be unreachable.
            tables.extend([0., 0.]);
            return offset;
        }
        let probability = |i: u32| i as f32 / Self::GRID as f32;
        tables.reserve(2 + 3 * self.cdf.len());
        tables.extend([f32::from_bits(count), probability(slots)]);
        let mut previous = 0;
        for (i, [instance, triangle, area]) in self.cdf.into_iter().enumerate() {
            let remaining = count - i as u32 - 1;
            let ideal = (f64::from(area) * scale).round() as u32;
            let upper = if remaining == 0 {
                slots
            } else {
                ideal.clamp(previous + 1, slots - remaining)
            };
            tables.extend([instance, triangle, probability(upper)]);
            previous = upper;
        }
        offset
    }
}

fn mesh_emission(m: &Value) -> bool {
    let graph = &m["node_graph"];
    if m["emission_sampling"] == "NONE" {
        return false;
    }
    let active = |index: &Value, lanes: usize| {
        let Some(reg) = index.as_u64() else {
            return true;
        };
        let instr = &graph["ops"][reg as usize];
        instr[0] != "constant" || (0..lanes).any(|k| instr[3][0][k].as_f64() != Some(0.))
    };
    graph["leaves"].as_array().unwrap().iter().any(|leaf| {
        let slots = &leaf[2];
        let color = if leaf[0] == 7 {
            1
        } else if leaf[0] == 0 {
            23
        } else {
            return false;
        };
        active(&slots[0], 1) && active(&slots[24], 1) && active(&slots[color], 3)
    })
}

// A terminal ray can stop at a known dark surface after accounting for
// analytic lamp hits. Zero RGB must be proven, including all three lanes.
fn may_emit(m: &Value) -> bool {
    let graph = &m["node_graph"];
    graph["leaves"].as_array().unwrap().iter().any(|leaf| {
        if leaf[0] == 7 {
            return true;
        }
        let Some(index) = leaf[2][23].as_u64() else { return true };
        let op = &graph["ops"][index as usize];
        op[0] != "constant" || (0..3).any(|k| op[3][0][k].as_f64() != Some(0.))
    })
}

// Emit only the dependencies of the shadow transmission. All numeric data
// (including colours, texture IDs, ramp knots) stays in the validated buffer.
// Keep the full interpreter when the live opacity subgraph is too large.
#[derive(Default)]
struct Shadows {
    bodies: Vec<String>,
    fallback: bool,
    scattering: bool,
    varying_medium: bool,
    // Bit i corresponds to shadow program i, including the reserved zero slot.
    ray_dependent: u32,
}
impl Shadows {
    fn add(&mut self, m: &Value, program: &mut Program) -> u32 {
        if program.medium {
            let graph = &m["node_graph"];
            let clear = graph["leaves"].as_array().unwrap().iter().all(|leaf| {
                let density = &graph["ops"][leaf[2][3].as_u64().unwrap() as usize];
                matches!(leaf[0].as_u64(), Some(11..=13))
                    && density[0] == "constant"
                    && density[3][0][0].as_f64() == Some(0.)
            });
            self.scattering |= !clear;
            self.varying_medium |= !homogeneous(m);
            return if clear { 8 } else { 0 };
        }
        if !program.transparent || opaque_for_shadow(m) {
            return 4;
        }
        if let Some((body, ray_dependent)) = Self::slice(m, &program.rows) {
            let id = self.bodies.iter().position(|x| x == &body).unwrap_or(self.bodies.len());
            if id < 24 {
                if id == self.bodies.len() {
                    self.bodies.push(body);
                }
                if ray_dependent {
                    self.ray_dependent |= 1 << (id + 1);
                }
                program.rows[7][3] = (id + 1) as f32;
                return 16;
            }
        }
        self.fallback = true;
        0
    }

    fn slice(m: &Value, rows: &[[f32; 4]]) -> Option<(String, bool)> {
        use std::fmt::Write;
        let graph = &m["node_graph"];
        let ops = graph["ops"].as_array()?;
        let mut live = vec![false; ops.len()];
        let mut terms = Vec::new();
        for l in graph["leaves"].as_array()? {
            let reg = |i: usize| l[2][i].as_u64().unwrap() as usize;
            match l[0].as_u64()? {
                6 => {
                    live[reg(0)] = true;
                    live[reg(1)] = true;
                    terms.push((reg(0), reg(1), false));
                }
                0 => {
                    let alpha = &ops[reg(7)];
                    if alpha[0] != "constant" || alpha[3][0][0].as_f64() != Some(1.) {
                        // A Principled surface contributes its uncovered fraction.
                        // Its BSDF, normal and emission are dead on this shadow ray.
                        live[reg(0)] = true;
                        live[reg(7)] = true;
                        terms.push((reg(0), reg(7), true));
                    }
                }
                11..=13 => return None,
                _ => {}
            }
        }
        for (i, op) in ops.iter().enumerate().rev() {
            if live[i] {
                for reg in op[2].as_array()? {
                    live[reg.as_u64()? as usize] = true;
                }
            }
        }
        // A traversal-order query cannot assign the transparent depth
        // of an individual crossing. Keep this case on ordered hits.
        if ops
            .iter()
            .zip(&live)
            .any(|(op, live)| *live && op[0] == "path" && op[1] == 12)
        {
            return None;
        }
        // Flags 2 (shadow) and 36 (diffuse reflection) differ in bits 1,
        // 2 and 5. Ignore unrelated camera tests and dead graph branches.
        let ray_dependent = ops
            .iter()
            .zip(&live)
            .any(|(op, used)| *used && op[0] == "path" && matches!(op[1].as_u64(), Some(1 | 2 | 5)));
        let n = live.iter().filter(|v| **v).count();
        if n == 0 || n > 32 {
            return None;
        }
        let mut out = format!("float4 r[{n}];float3 t=0;\n");
        let mut slots = vec![0; ops.len()];
        let (mut pos, mut dst) = (12, 0);
        for (i, op) in ops.iter().enumerate() {
            let [code, mode, len, _] = rows[pos].map(|x| x as usize);
            let data = pos + 4;
            if live[i] {
                let mut args = [0; 10];
                for (r, val) in args.iter_mut().zip(op[2].as_array()?) {
                    *r = slots[val.as_u64()? as usize];
                }
                let [a, b, c, d, e, f, h, j, u, v] = args;
                writeln!(out,"node_op(g,q,r,{dst}u,{code}u,{mode}u,{len}u,uint4({a},{b},{c},{d}),uint4({e},{f},{h},{j}),uint2({u},{v}),g+{data});").ok()?;
                slots[i] = dst;
                dst += 1;
            }
            pos = data + len;
        }
        for (w, value, alpha) in terms {
            if alpha {
                writeln!(out, "t+=r[{}].x*(1.f-saturate(r[{}].x));", slots[w], slots[value]).ok()?;
            } else {
                writeln!(out, "t+=r[{}].x*max(r[{}].xyz,0.f);", slots[w], slots[value]).ok()?;
            }
        }
        out.push_str("return max(t,0.f);");
        Some((out, ray_dependent))
    }
    fn source(&self) -> String {
        let mut out = format!(
            "#define NB_SHADOW_VM {}\n#define NB_SCATTERING {}\n",
            u8::from(self.fallback),
            u8::from(self.scattering)
        );
        if self.scattering && !self.varying_medium {
            out.push_str("#define NB_HOMOGENEOUS_MEDIA 1\n");
        }
        if self.ray_dependent != 0 {
            out.push_str(&format!("#define NB_RAY_SHADOWS {}u\n", self.ray_dependent));
        }
        out.push_str(
            "inline float3 shadow_graph(device const float4 *g,thread const NodePoint &q){switch(uint(g[7].w)){\n",
        );
        for (i, body) in self.bodies.iter().enumerate() {
            out.push_str(&format!("case {}u:{{{body}}}\n", i + 1));
        }
        out.push_str("default:return float3(0);}}\n");
        out
    }
}

fn wave_stages(wave: bool, scattering: bool, depth: usize) -> usize {
    if wave {
        1 + depth.min(pipeline::queued_depth(scattering))
    } else {
        1
    }
}

/// Separate storage batching from scheduling. Expensive visibility queries
/// and participating media add work at each vertex. Bound the number of
/// primary paths (including simultaneous sample lanes) per wave submission.
/// Each path can enqueue at most one continuation at each subsequent depth.
fn wave_rows(w: u32, h: u32, lanes: u32, expensive: bool) -> u32 {
    let budget = if expensive { 1 << 19 } else { 1 << 21 };
    (budget / w / lanes).clamp(1, h)
}

/// Specialize only properties shared by every emitter after live edits.
/// A variable count avoids unrolling long lists or keying the pipeline
/// archive by arbitrary scene sizes. Position, color and power stay dynamic.
fn lamp_defines(lamps: &[[[f32; 4]; 6]]) -> String {
    let mut code = String::new();
    if lamps.iter().any(|l| l[4][3] >= 64.) {
        code.push_str("#define NB_LAMP_POLICY 1\n");
    }
    if lamps.len() <= 1 {
        code.push_str(&format!("#define NB_FIXED_LAMP_COUNT {}u\n", lamps.len()));
    }
    if let Some(first) = lamps.first() {
        let kind = first[0][3];
        if (0.0..=4.0).contains(&kind) && kind.fract() == 0. && lamps.iter().all(|l| l[0][3] == kind) {
            code.push_str(&format!("#define NB_FIXED_LAMP_KIND {}u\n", kind as u32));
        }
    }
    // The environment is always visible to all three surface components.
    if lamps.iter().all(|l| l[4][3] as u32 & 14 == 14) {
        code.push_str("#define NB_FULL_SURFACE_LIGHTS 1\n");
    }
    code
}

/// Bound simultaneous sample storage. Batches keep independent path state,
/// never borrow a sample from another pixel, and preserve summation order.
fn sample_group(pixels: u32, spp: u32, visibility: Option<usize>, wave: bool) -> u32 {
    let film = pixels as usize * 48;
    let queues = if wave {
        pixels as usize * (192 * 2 + 8)
    } else {
        visibility.unwrap_or_default()
    };
    if queues > 0 {
        // Also batch odd multiples of three without tracing padded rays.
        for n in [4, 2, 3] {
            if spp % n == 0 && n as usize * (film + queues) <= 4usize << 30 && pixels * n <= 12_000_000 {
                return n;
            }
        }
    }
    1
}

/// Populate the on-disk pipeline archive for an existing project manifest.
/// This is optional and separate from the first-render timer. No image or
/// acceleration structure can be created through this entry point.
pub fn precompile(dir: &Path, spp: u32) -> Result<Value> {
    if !CAMERA_SPP.contains(&spp) || std::env::var_os("NB_INSTANCED_PROFILE").is_some() {
        return Err("invalid precompile request".into());
    }
    autoreleasepool(|_| {
        let start = Instant::now();
        let dev = system_default_device().ok_or("Metal required")?;
        if !dev.supportsRaytracing() {
            return Err("Metal ray tracing required".into());
        }
        let generator = pipeline::Generator {
            layer_offset: crate::metal_pt::shading_tables().len(),
            spp,
            profile: false,
            adaptive: false,
            debug: "#define NB_BORDER 0\n",
        };
        let plan = generator.plan_snapshot(dir)?;
        let (_, mut stats) = archive::compile(&dev, &plan.source, &plan.entries)?;
        if stats["fallback"] != false
            || stats["bytes"].as_u64().unwrap_or_default() == 0
            || stats["errors"] != json!([])
        {
            return Err(format!("could not verify archive: {stats}"));
        }
        stats["precompile_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        Ok(stats)
    })
}

pub fn render(dir: &Path, spp: u32, seed: u32, runs: u32, tag: &str) -> Result<Value> {
    if !CAMERA_SPP.contains(&spp)
        || !(1..=25).contains(&runs)
        || (runs > 8 && std::env::var_os("NB_FILM_FD").is_none())
        || tag.is_empty()
        || !tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return Err("invalid render request".into());
    }
    std::thread::scope(|scope| autoreleasepool(|_| render_inner(scope, dir, spp, seed, runs, tag)))
}
fn render_inner<'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    dir: &Path,
    spp: u32,
    seed: u32,
    runs: u32,
    tag: &str,
) -> Result<Value> {
    let launch = Instant::now();
    let staged = std::env::var("NB_PROJECT_STAGED").as_deref() == Ok("1");
    let dev = system_default_device().ok_or("Metal required")?;
    let d = &*dev;
    if !d.supportsRaytracing() {
        return Err("Metal ray tracing required".into());
    }
    let queue = d.newCommandQueue().ok_or("queue")?;
    let mut shading = crate::metal_pt::shading_tables();
    let layer_offset = shading.len();
    moments::append(&mut shading);
    // During a staged first open, these setup costs overlap file load.
    // The start of the measured frame is still Blender's open_mainfile.
    let setup_ms = launch.elapsed().as_secs_f64() * 1e3;
    let early = staged && std::env::var("NB_EARLY_BOOTSTRAP").as_deref() == Ok("1");
    let wait_for = |fence: &str| -> Result<()> {
        while !dir.join(fence).try_exists().map_err(|e| e.to_string())? {
            if launch.elapsed().as_secs() >= 100 {
                return Err(format!("missing Blender fence {fence}"));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(())
    };
    let start = if early {
        if !dir.join("begin").is_file() {
            return Err("missing capture start".into());
        }
        wait_for("graph")?;
        Instant::now()
    } else {
        launch
    };
    let bootstrap_ms = (start - launch).as_secs_f64() * 1e3;
    let compile = |source: String, entries: Vec<&'static str>| {
        let device = dev.clone();
        std::thread::Builder::new()
            .name("scene-pipeline".into())
            .spawn_scoped(scope, move || {
                autoreleasepool(|_| {
                    let (pipes, stats) = archive::compile(&device, &source, &entries)?;
                    Ok::<_, String>((pipes, stats, start.elapsed().as_secs_f64() * 1e3))
                })
            })
            .map_err(|e| e.to_string())
    };
    let preview = if early && dir.join("programs.json").is_file() {
        let generator = pipeline::Generator {
            layer_offset,
            spp,
            profile: false,
            adaptive: false,
            debug: "#define NB_BORDER 0\n",
        };
        let prediction = generator.predict(dir);
        let worker = match prediction {
            Ok(p) => {
                let task = compile(p.source.clone(), p.entries.clone())?;
                Some(((p.source, p.entries), task))
            }
            Err(reason) => {
                eprintln!("skipping pipeline preview: {reason}");
                None
            }
        };
        wait_for("manifest")?;
        worker
    } else {
        None
    };
    let mut spec: Spec = serde_json::from_reader(BufReader::new(
        File::open(dir.join("native.json")).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    let delta = dir.join("delta.json");
    let locations = if delta.try_exists().map_err(|e| e.to_string())? {
        let patch: Delta = serde_json::from_reader(BufReader::new(File::open(delta).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
        patch.apply(&mut spec)?
    } else {
        Default::default()
    };
    const STEPS: usize = 6;
    let profile = std::env::var_os("NB_INSTANCED_PROFILE").is_some();
    if profile && (spp != 1 || runs != 1) {
        return Err("replay requires one sample and one frame".into());
    }
    let debug = if profile {
        format!("#define NB_REPLAY {STEPS}u\n")
    } else {
        String::new()
    };
    let full = (spec.width, spec.height);
    let [left, top, w, h] = spec.border.unwrap_or([0, 0, full.0, full.1]);
    if left > full.0
        || top > full.1
        || w > full.0 - left
        || h > full.1 - top
        || u64::from(full.0) * u64::from(full.1) > 10_000_000
        || (profile && spec.border.is_some())
    {
        return Err("invalid diagnostic window".into());
    }
    let debug_interval = std::env::var("NB_DEBUG_INTERVAL").as_deref() == Ok("1");
    let mut debug = format!("{debug}#define NB_BORDER {}\n", u8::from(spec.border.is_some()));
    if debug_interval {
        debug.push_str("#define NB_DEBUG_INTERVAL 1\n");
    }
    let extended_film = spec.camera_passes.is_some() && !profile;
    // An explicit consumer pass set takes priority over the old transparent-film
    // convention. Material graph AO is evaluated independently of the film.
    let ao_pass = match std::env::var("NB_INSTANCED_AO").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        Err(std::env::VarError::NotPresent) => spec.camera_passes.map_or(spec.camera[5][3] > 0., |v| v[3] > 0.),
        _ => return Err("invalid film AO request".into()),
    };
    let debug = format!("{debug}#define NB_FILM_AO {}\n", u8::from(ao_pass));
    let with_guides = std::env::var("NB_INSTANCED_GUIDES").as_deref() == Ok("1");
    if with_guides && (profile || staged || std::env::var_os("NB_DENOISED_FD").is_none()) {
        return Err("camera guides require in-frame denoising".into());
    }
    let live = std::env::var("NB_LIVE_FILM").as_deref() == Ok("1");
    if with_guides && std::env::var("NB_INSTANCED_NOISY_GUIDES").as_deref() == Ok("1") {
        return Err("guided films require accurate OIDN prefiltering".into());
    }
    let debug = format!("{debug}#define NB_CAMERA_GUIDES {}\n", u8::from(with_guides));
    let detail = match std::env::var("NB_INSTANCED_DETAIL").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("invalid camera detail policy".into()),
    };
    let debug = format!(
        "{debug}#define NB_WORLD {}\n#define NB_CAMERA_PASSES {}\n",
        u8::from(spec.environment.is_some()),
        u8::from(extended_film)
    );
    let depth_cutoff = depth_pass(spec.camera_passes.is_some(), spec.depth_alpha_threshold)?;
    let debug = if extended_film && depth_cutoff.is_some() {
        format!("{debug}#define NB_CAMERA_DEPTH 1\n")
    } else {
        debug
    };
    let light_code = lamp_defines(&spec.lamps);
    let mut debug = format!("{debug}{light_code}");
    let non_tree_clamp = !spec.light_tree
        && !spec.lamps.is_empty()
        && spec.environment.is_none()
        && (spec.camera[8][0] > 0. || spec.camera[8][1] > 0.);
    if non_tree_clamp {
        debug.push_str("#define NB_CLAMP_LAMPS 1\n");
    }
    let ranged = !spec.lamp_ranges.is_empty();
    if ranged
        && (spec.lamp_ranges.len() != spec.lamps.len()
            || spec.lamp_ranges.iter().any(|v| {
                !v.iter().all(|x| x.is_finite()) || (v[1] < 0. && (v[0] < 0. || ![-1., -2., -3.].contains(&v[1])))
            }))
    {
        return Err("invalid light distance ranges".into());
    }
    let debug = if ranged {
        format!("{debug}#define NB_LAMP_RANGE 1\n")
    } else {
        debug
    };
    let world = world::append(dir, spec.environment, spec.environment_bsdf_only, &mut shading)?;
    let c = &spec.stats;
    if spec.basis != "catmull_rom"
        || w == 0
        || h == 0
        || u64::from(w) * u64::from(h) > 10000000
        || spec.assets.is_empty()
        || spec.assets.len() > 32768
        || spec.lamps.len() > 4096
        || c.corners > 60000000
        || c.points > 44000000
        || c.placements > 2000000
        || c.placements == 0
        || c.strands > 10000000
        || c.extra > 64000000
    {
        return Err("asset budget".into());
    }
    let registers = spec
        .materials
        .iter()
        .filter_map(|m| m["node_graph"]["ops"].as_array().map(Vec::len))
        .max()
        .unwrap_or(0);
    if !(1..=384).contains(&registers) {
        return Err("register count".into());
    }
    // Node images are also uploaded as Metal textures and filtered by the
    // sampler hardware. NB_INSTANCED_TEXTURES=0 keeps the software filter.
    let hardware_images = std::env::var("NB_INSTANCED_TEXTURES").as_deref() != Ok("0");
    let mut atlas = if hardware_images {
        Atlas::streaming_textures(d.supports32BitFloatFiltering())
    } else {
        Atlas::streaming()
    };
    let mut code = Vec::new();
    let mut offsets = Vec::new();
    let mut max_regs = 0;
    let mut layouts = Layouts::default();
    let mut shadows = Shadows::default();
    let mut features = features::Features::default();
    // A fresh exporter may still be computing MikkTSpace and decoding
    // image data. Only the immutable graph and indexed mesh counts are needed
    // to specialize the pipeline. Never submit a ray before the final fence.
    let mut corners = vec![0usize; spec.materials.len()];
    for shape in &spec.assets {
        let size = corners.get_mut(shape.mat).ok_or("bad shader index")?;
        if shape.stride == 0 {
            *size = 3 * shape.count as usize;
        }
    }
    let mut attributes = Vec::new();
    for (i, m) in spec.materials.iter().enumerate() {
        let pending = staged && m["node_attr"].is_u64();
        let mut program = if pending {
            Program::layout_instanced(dir, m, &mut atlas, corners[i])
        } else {
            Program::read_instanced(dir, m, &mut atlas)
        }
        .map_err(|e| format!("{}: {e}", m["name"]))?;
        features.observe(m);
        let n = code.len();
        offsets.push((
            n,
            u32::from(program.medium) * 2
                + u32::from(program.transparent)
                + 128 * u32::from(program.queries)
                + shadows.add(m, &mut program)
                + 64 * u32::from(may_emit(m))
                + 32 * u32::from(
                    m["node_graph"]["leaves"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|leaf| leaf[0] == 7),
                ),
            program.rows[11][3] as u32,
        ));
        // Shadow slicing above relies on the original DAG numbering.
        max_regs = max_regs.max(registers::compact(&mut program));
        layouts.observe(&mut program);
        code.extend(program.rows);
        if pending {
            let id = m["node_attr"].as_u64().ok_or("missing attribute id")?;
            attributes.push((code.len() * 16, corners[i] * 16, dir.join(format!("attr{id}.rgba"))));
            if code.len() + corners[i] >= 1 << 26 {
                return Err("excessive program length".into());
            }
            code.resize(code.len() + corners[i], [0.; 4]);
        }
        code.resize(code.len().next_multiple_of(256), [0.; 4]);
        if code.len() >= 1 << 26 {
            return Err("program offset".into());
        }
    }
    for &(i, _, _) in &offsets {
        code[i + 7][2] = (code.len() - i) as f32;
    }
    let reference = crate::pathtracer::physics_reference();
    let unclamped = crate::pathtracer::physics_unclamped();
    let mut effective = [spec.camera[6], spec.camera[7], spec.camera[8]];
    if reference {
        effective[1][2] = 0.;
    }
    if unclamped {
        effective[2][0..2].fill(0.);
    }

    let inputs = pipeline::Inputs::from_scene(&spec, w, h);
    let (depth, radius, round) = (inputs.depth, inputs.radius, inputs.round);
    let noise_target = adaptive::threshold()?;
    if detail && noise_target.is_none() {
        return Err("measured edges require the uniform adaptive camera".into());
    }
    if noise_target.is_some() && (profile || !with_guides) {
        return Err("adaptive trace requires the guided camera path".into());
    }
    let generator = pipeline::Generator {
        layer_offset,
        spp,
        profile,
        adaptive: noise_target.is_some(),
        debug: &debug,
    };
    let inputs_separate = inputs.separate_channels;
    let mut plan = generator.build(inputs, max_regs, &features, &shadows, &layouts);
    // Studio R5 is a transport probe, isolated from the scoring build.
    // Never run two reconstructions over the same Combined pass.
    let optical_tree = cfg!(feature = "huge-optical-probe")
        && !detail
        && noise_target.is_some()
        && plan.wave
        && !shadows.scattering
        && !features.extended
        && !features.mixed
        && !features.queries
        && !features.emitter
        && !round
        && !extended_film
        && !ao_pass
        && !reference
        && with_guides
        && spec.pixel_filter == footprint::Filter::BlackmanHarris
        && !inputs_separate
        && optics::ideal_dielectric(&spec.materials);
    if optical_tree {
        plan.source.insert_str(0, "#define NB_OPTICAL_TREE 1\n");
        plan.source = plan
            .source
            .replace("// NB_OPTICAL_LIBRARY", include_str!("instanced/optics.metal"));
        plan.entries
            .retain(|entry| !matches!(*entry, "dispatch_paths" | "order_paths"));
    }
    let predicted = preview.as_ref().is_some_and(|(code, _)| plan.same_code(code));
    let pipeline::Plan {
        group,
        pending_size,
        specialize,
        reconstruct,
        deferred,
        wave,
        query,
        source,
        entries,
    } = plan;
    let compile = match preview {
        Some((_, worker)) if predicted => worker,
        other => {
            // Discard a bad prediction. Never run stale code, and never
            // overlap two heavy compiler jobs in a single guarded process.
            if let Some((_, worker)) = other {
                let _ = worker.join();
            }
            compile(source, entries)?
        }
    };
    // The compiler only consumes source. Wait for Batch to finish writing
    // all streams before uploading buffers or starting any BLAS builds.
    let pending_geometry = Instant::now();
    if early {
        wait_for("layout")?;
    }
    let geometry_wait_ms = pending_geometry.elapsed().as_secs_f64() * 1e3;
    let stream = |name, count, stride| read_stream(d, dir, name, count, stride);
    let mut corners = stream("corners.bin", c.corners, 32)?;
    let mut points = stream("points.bin", c.points, 16)?;
    let mut roots = stream("roots.bin", c.strands, 32)?;
    let mut arcs = stream("arcs.bin", c.points, 4)?;
    let mut channels = stream("channels.bin", c.extra, 16)?;
    let mut placements = stream("instances.bin", c.placements, 64)?;
    let draw_mesh = non_tree_clamp && wave && !shadows.scattering && !optical_tree;
    let mut area_lights = motion::AreaLights::new(draw_mesh, shading.len());
    let can_draw: Vec<_> = spec.materials.iter().map(|m| draw_mesh && emitter_program(m)).collect();
    let mut descriptors = Vec::new();
    let data = region(&mut placements, 0, c.placements, 64)?;
    for (idx, xyz) in locations {
        let base = idx * 64 + 36;
        for (out, value) in data[base..base + 12].chunks_exact_mut(4).zip(xyz) {
            out.copy_from_slice(&value.to_le_bytes());
        }
    }
    for item in data.chunks_exact(64) {
        let f = |i: usize| f32::from_le_bytes(item[i * 4..i * 4 + 4].try_into().unwrap());
        let v = |i| [f(i), f(i + 1), f(i + 2)];
        if !(0.0..spec.assets.len() as f32).contains(&f(12)) || f(12).fract() != 0. || !(0.0..64.).contains(&f(13)) {
            return Err("bad instanced geometry index".into());
        }
        let mut inst = instance(f(12) as u32, v(9), [v(0), v(3), v(6)]);
        inst.mask = f(13) as u32;
        if non_tree_clamp && inst.mask & 46 != 0 {
            let asset = &spec.assets[f(12) as usize];
            let material = spec.materials.get(asset.mat).ok_or("material index")?;
            if asset.stride == 0 && mesh_emission(material) {
                // Append large transparent emitters after the original table.
                // Otherwise a large prefix can swallow small triangles in f32.
                let transparent = can_draw[asset.mat] && material["node_transparent"] == true;
                area_lights.push(descriptors.len() as u32, transparent);
            }
        }
        descriptors.push(inst);
    }
    let [lamp_share, inv_area, mesh_table] = area_lights.rebuild(
        &spec.assets,
        &can_draw,
        data,
        region(&mut corners, 0, c.corners, 32)?,
        &mut shading,
    )?;
    if profile {
        let mut uses = vec![0; spec.assets.len()];
        for i in &descriptors {
            uses[i.accelerationStructureIndex as usize] += 1;
        }
        for i in &mut descriptors {
            let k = i.accelerationStructureIndex as usize;
            if spec.assets[k].stride == 0 && i.mask & 1 != 0 {
                i.mask |= if uses[k] == 1 { 192 } else { 64 };
            }
        }
    }
    let parts = ribbons::partition(&mut spec.assets)?;
    let meshes = build_budget::Meshes::new(&spec.assets)?;
    let mut copies = Vec::new();
    if !parts.is_empty() {
        ribbons::cluster(&spec.assets, &parts, &mut points, &mut arcs, &mut roots)?;
    }
    if !parts.is_empty() || !meshes.extra.is_empty() {
        let mut expanded = ribbons::expand(&parts, &mut descriptors, data, &mut copies)?;
        meshes.expand(&mut descriptors, &mut expanded, &mut copies)?;
        placements = buf_with(d, &expanded).ok_or("partitioned placements")?;
    }
    let instance_count = descriptors.len();
    let mut instances = buf_with(d, &descriptors).ok_or("instances")?;
    drop(descriptors);
    let mut meta = vec![];
    let mut index = vec![];
    for s in &spec.assets {
        let &(offset, flags, attrs) = offsets.get(s.mat).ok_or("material index")?;
        let base = s.base as u64;
        let count = s.count as u64;
        let stride = s.stride as u64;
        let nch = spec.materials[s.mat]["channels"].as_array().ok_or("channels")?.len() as u64;
        if count == 0
            || nch > 8
            || if stride > 0 {
                stride < 4
                    || nch > 1
                    || base + stride * count > c.points as u64
                    || s.channel as u64 + count > c.strands as u64
                    || !matches!(attrs, 0)
            } else {
                base + 3 * count > c.corners as u64
                    || s.channel as u64 + 3 * count * nch > c.extra as u64
                    || (attrs != 0 && attrs as u64 != 3 * count)
            }
        {
            return Err("invalid geometry span".into());
        }
        // Hair uses the last lane for root UVs. A solid triangle can
        // instead reference the interior shader on the same physical hit.
        let mut extra = u32::from(spec.materials[s.mat]["channels"][0][0] == "uv");
        let mut flags = flags;
        if non_tree_clamp && stride == 0 && mesh_emission(&spec.materials[s.mat]) {
            if can_draw[s.mat] {
                flags |= 4096;
            }
            // Front/back bits describe the selected emission sampling
            // sides. The surface's own visible emission is unaffected.
            flags |= match spec.materials[s.mat]["emission_sampling"].as_str() {
                Some("FRONT") => 1024,
                Some("BACK") => 2048,
                _ => 1024 | 2048,
            };
        }
        if let Some(id) = spec.materials[s.mat].get("medium_index") {
            let id = id
                .as_u64()
                .filter(|&i| i < spec.materials.len() as u64)
                .ok_or("bad interior")? as usize;
            let (start, domain, attr) = offsets[id];
            if stride != 0
                || flags & 2 != 0
                || domain & 2 == 0
                || attr != 0
                || domain & 128 != 0
                || !spec.materials[id]["channels"].as_array().is_some_and(Vec::is_empty)
            {
                return Err("invalid interior shader".into());
            }
            flags |= 256 | (u32::from(homogeneous(&spec.materials[id])) << 9);
            extra = u32::try_from(start).map_err(|_| "interior offset")?;
        } else if flags & 2 != 0 && homogeneous(&spec.materials[s.mat]) {
            flags |= 512;
        }
        meta.push([
            s.base,
            s.count,
            s.stride,
            s.channel,
            offset as u32,
            flags,
            index.len() as u32,
            extra,
        ]);
        if stride > 0 {
            if index.len() as u64 + (stride - 3) * count > 44000000 {
                return Err("hair index budget".into());
            }
            for i in 0..s.count {
                index.extend((0..s.stride - 3).map(|j| i * s.stride + j));
            }
        }
    }
    if index.is_empty() {
        index.push(0);
    }
    let indices = buf_with(d, &index).ok_or("curve indices")?;
    drop(index);
    let meta_buffer = buf_with(d, &meta).ok_or("meta")?;
    let mut tables = buf_with(d, &shading).ok_or("BSDF tables")?;
    let net: Vec<u32> = crate::sampler::SOBOL_BYTES
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect();
    // Independent inverse-CDF camera samples allow each pixel to stop
    // without tracing a halo or correlating the inputs to the denoiser.
    let filter = if noise_target.is_some() {
        buf_with(d, &spec.pixel_filter.inverse())
    } else if reconstruct && spec.pixel_filter == footprint::Filter::Gaussian {
        buf_with(d, &footprint::gaussian(radius))
    } else if reconstruct {
        buf_with(d, &footprint::table(radius))
    } else {
        buf_with(d, &spec.pixel_filter.inverse())
    }
    .ok_or("pixel filter")?;
    let sobol = buf_with(d, &net).ok_or("Sobol tables")?;
    let mut lights = std::mem::take(&mut spec.lamps);
    let nlights = lights.len() as u32;
    if lights.is_empty() {
        lights.push([[0.; 4]; 6]);
    }
    let lamps = if ranged {
        let mut rows = Vec::with_capacity(lights.len() * 7);
        for (lamp, range) in lights.iter().zip(&spec.lamp_ranges) {
            rows.extend_from_slice(lamp);
            rows.push(*range);
        }
        buf_with(d, &rows)
    } else {
        buf_with(d, &lights)
    }
    .ok_or("lamps")?;
    let mut camera = spec.camera.to_vec();
    camera.push([left as f32, top as f32, full.0 as f32, full.1 as f32]);
    camera.push(world);
    camera.push(spec.camera_passes.unwrap_or_default());
    if depth_cutoff.is_some() || non_tree_clamp {
        camera.push([depth_cutoff.unwrap_or_default(), lamp_share, inv_area, mesh_table]);
    }
    let mut cam = buf_with(d, &camera).ok_or("camera")?;
    let output_size = (w * h) as usize * if extended_film { 64 } else { 48 };
    let film = d
        .newBufferWithLength_options(output_size * group as usize, MTLResourceOptions::StorageModeShared)
        .ok_or("film")?;
    let guide_count = (w * h * group) as usize;
    let camera_guides = if with_guides {
        let storage = if reconstruct {
            MTLResourceOptions::StorageModePrivate
        } else {
            MTLResourceOptions::StorageModeShared
        };
        Some(
            d.newBufferWithLength_options(guide_count * 24, storage)
                .ok_or("camera guide buffer")?,
        )
    } else {
        None
    };
    let filtered_guides = if with_guides && reconstruct {
        Some(
            d.newBufferWithLength_options((w * h) as usize * 24, MTLResourceOptions::StorageModeShared)
                .ok_or("reconstructed camera guides")?,
        )
    } else {
        None
    };
    let stages = wave_stages(wave && !optical_tree, shadows.scattering, depth as usize);
    // A shared footprint can spread one outlier to adjacent pixels.
    // The adaptive inverse-CDF path has independent footprints instead.
    let scattered_guides = with_guides && reconstruct && wave && shadows.scattering;
    let shared_scatter = scattered_guides && noise_target.is_none();
    let post_filter = !optical_tree && (noise_target.is_none() || detail);
    let primary_match = post_filter && scattered_guides && noise_target.is_some() && !extended_film;
    let mut peak = d.currentAllocatedSize();
    eprintln!("Ready for build {:.1} MiB", peak as f64 / 1048576.);
    let prep = start.elapsed().as_secs_f64() * 1e3;
    // Count physical command buffers, including BLAS, TLAS, motion
    // updates and each stage of a split submission. A phase subtotal
    // can span more than one command and is not a latency bound.
    let metal_commands = std::cell::Cell::new((0_u64, 0.0_f64, true));
    let pressure = std::cell::RefCell::new(crate::metal_budget::Pressure::default());
    let throttle = std::cell::Cell::new(build_budget::Throttle::default());
    // A pipelined band is committed before retirement. Count it once at
    // the same completion fence as serial bands, without submitting twice.
    let retire = |cb: &ProtocolObject<dyn MTLCommandBuffer>| -> Result<[f64; 2]> {
        let (count, max_ms, valid) = metal_commands.get();
        let location = || cb.label().map_or(String::new(), |s| format!(" [{s}]"));
        let times = super::completed_times(cb).map_err(|e| format!("{e} #{}{}", count + 1, location()))?;
        #[cfg(feature = "bench-oidn-commands")]
        if count == 0 {
            crate::oidn::commands::install(cb);
        }
        let ms = (times[1] - times[0]) * 1000.;
        let mut next = throttle.get();
        if pressure
            .borrow_mut()
            .observe(times, crate::metal_budget::LIMIT_MS)
            .map_err(|e| format!("instanced Metal command #{}{}: {e}", count + 1, location()))?
        {
            next.reduce();
        } else {
            next.recover(ms);
        }
        throttle.set(next);
        metal_commands.set((
            count + 1,
            max_ms.max(ms),
            valid && times[0] > 0. && ms.is_finite() && ms > 0.,
        ));
        Ok(times)
    };
    let complete = |cb: &ProtocolObject<dyn MTLCommandBuffer>| {
        cb.commit();
        retire(cb)
    };
    let mut intervals = vec![];
    let mut blas = vec![];
    let updates = std::env::var_os("NB_FRAME_UPDATES").map(std::path::PathBuf::from);
    if updates.is_some() && (profile || staged || spec.border.is_some() || dir.join("delta.json").exists()) {
        return Err("frame changes require a completed, full, unedited capture".into());
    }
    let mut geometry = Vec::new();
    // Bound transient memory. Independent bottom-level builds share an encoder
    // but never overlap their scratch buffers.
    let mut batch = Vec::new();
    let mut load = build_budget::Batch::default();
    let mut submit = |batch: &mut Vec<(Retained<MTLPrimitiveAccelerationStructureDescriptor>, usize, usize)>,
                      load: build_budget::Batch,
                      blas: &mut Vec<As>,
                      peak: &mut usize|
     -> Result<()> {
        autoreleasepool(|_| {
            let cb = queue.commandBuffer().ok_or("BLAS command")?;
            cb.setLabel(Some(&NSString::from_str(&format!(
                "instanced-blas-{}-{}-tri{}-seg{}-scratch{}",
                blas.len(),
                batch.len(),
                load.triangles,
                load.segments,
                load.scratch
            ))));
            let ae = cb.accelerationStructureCommandEncoder().ok_or("BLAS encoder")?;
            let mut temps = Vec::new();
            for (desc, size, tmp) in batch.drain(..) {
                let b = d.newAccelerationStructureWithSize(size).ok_or("BLAS")?;
                let scratch = d
                    .newBufferWithLength_options(tmp.max(16), MTLResourceOptions::StorageModePrivate)
                    .ok_or("scratch")?;
                ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&b, &desc, &scratch, 0);
                temps.push(scratch);
                blas.push(b);
            }
            ae.endEncoding();
            *peak = (*peak).max(d.currentAllocatedSize());
            intervals.push(complete(&cb)?);
            Ok(())
        })
    };
    for (id, s) in meshes.shapes.iter().enumerate() {
        let geo: Retained<MTLAccelerationStructureGeometryDescriptor> = if s.stride == 0 {
            let tri = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            tri.setVertexBuffer(Some(&corners));
            tri.setVertexStride(32);
            unsafe {
                tri.setVertexBufferOffset(s.base as usize * 32);
            }
            tri.setTriangleCount(s.count as usize);
            Retained::into_super(tri)
        } else {
            let curve = MTLAccelerationStructureCurveGeometryDescriptor::descriptor();
            curve.setCurveType(MTLCurveType::Flat);
            curve.setCurveBasis(MTLCurveBasis::CatmullRom);
            curve.setCurveEndCaps(MTLCurveEndCaps::None);
            curve.setIndexType(MTLIndexType::UInt32);
            curve.setControlPointFormat(MTLAttributeFormat::Float3);
            curve.setRadiusFormat(MTLAttributeFormat::Float);
            unsafe {
                curve.setSegmentControlPointCount(4);
                curve.setSegmentCount((s.count * (s.stride - 3)) as usize);
                curve.setControlPointCount((s.count * s.stride) as usize);
                curve.setControlPointBuffer(Some(&points));
                curve.setControlPointBufferOffset(s.base as usize * 16);
                curve.setControlPointStride(16);
                curve.setRadiusBuffer(Some(&points));
                curve.setRadiusBufferOffset(s.base as usize * 16 + 12);
                curve.setRadiusStride(16);
                curve.setIndexBuffer(Some(&indices));
                curve.setIndexBufferOffset(meta[id][6] as usize * 4);
            }
            Retained::into_super(curve)
        };
        geo.setOpaque(!round || s.stride == 0);
        if query || features.queries {
            geo.setAllowDuplicateIntersectionFunctionInvocation(false);
        }
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[geo])));
        desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
        let sizes = d.accelerationStructureSizesWithDescriptor(&desc);
        // Retain the exact BLAS slices and their indices. After pressure
        // retire each remaining build separately, never replaying a slice.
        if throttle.get().flush(load) {
            submit(&mut batch, load, &mut blas, &mut peak)?;
            load = build_budget::Batch::default();
        }
        let prior = load;
        if load.push(*s, sizes.buildScratchBufferSize)? {
            submit(&mut batch, prior, &mut blas, &mut peak)?;
        }
        if updates.is_some() {
            geometry.push((desc.clone(), sizes.buildScratchBufferSize));
        }
        batch.push((desc, sizes.accelerationStructureSize, sizes.buildScratchBufferSize));
    }
    if !batch.is_empty() {
        submit(&mut batch, load, &mut blas, &mut peak)?;
    }
    let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
    desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&blas)));
    desc.setInstanceDescriptorBuffer(Some(&instances));
    desc.setInstanceCount(instance_count);
    desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
    let sizes = d.accelerationStructureSizesWithDescriptor(&desc);
    let top = d
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
        .ok_or("TLAS")?;
    let cb = queue.commandBuffer().ok_or("TLAS command")?;
    cb.setLabel(Some(&NSString::from_str(&format!("instanced-tlas-{instance_count}"))));
    let ae = cb.accelerationStructureCommandEncoder().ok_or("TLAS encoder")?;
    let scratch = d
        .newBufferWithLength_options(
            sizes.buildScratchBufferSize.max(16),
            MTLResourceOptions::StorageModePrivate,
        )
        .ok_or("scratch")?;
    ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&top, &desc, &scratch, 0);
    ae.endEncoding();
    peak = peak.max(d.currentAllocatedSize());
    intervals.push(complete(&cb)?);
    let bvh_done = start.elapsed().as_secs_f64() * 1e3;
    // Neither BVH level reads the material atlas or deferred tangents.
    // The producer must finish all its streams before any path is traced.
    let waiting = Instant::now();
    if staged {
        while !dir.join("ready").try_exists().map_err(|e| e.to_string())? {
            if waiting.elapsed().as_secs() >= 100 {
                return Err("Blender did not finish attribute export".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    let wait_ms = waiting.elapsed().as_secs_f64() * 1e3;
    let bytes = (code.len() + atlas.stream_rows()) * 16;
    let mut program_buffer = d
        .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
        .ok_or("program and atlas")?;
    let target = region(&mut program_buffer, 0, (bytes / 16) as u32, 16)?;
    let (instructions, textures) = target.split_at_mut(code.len() * 16);
    // Bounded, disjoint ranges. The driver cannot consume this buffer until
    // both the graph copy and all checked texture reads have completed.
    let atlas_start = Instant::now();
    let (copied, loaded) = rayon::join(
        || -> Result<()> {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    code.as_ptr().cast::<u8>(),
                    instructions.as_mut_ptr(),
                    instructions.len(),
                );
            }
            for (offset, len, path) in attributes {
                let span = instructions.get_mut(offset..offset + len).ok_or("attribute span")?;
                Atlas::read_span(&path, span, false)?;
            }
            Ok(())
        },
        || atlas.read_into(textures),
    );
    copied?;
    loaded?;
    let texture_ms = atlas_start.elapsed().as_secs_f64() * 1e3;
    // Read each hardware-sampled image straight into its own texture, texels
    // unchanged (RGBA8 bytes or RGBA32 floats), through a bounded staging
    // buffer. Its handle goes into the table at the start of the atlas.
    // Decoding stays in the shader after filtering.
    let upload_start = Instant::now();
    let mut node_textures = Vec::with_capacity(atlas.textures().len());
    if !atlas.textures().is_empty() {
        use rayon::prelude::*;
        const STAGING: usize = build_budget::UPLOAD;
        let mut groups: Vec<(Vec<&NodeTexture>, usize)> = vec![];
        for t in atlas.textures() {
            match groups.last_mut() {
                Some((group, bytes)) if group.len() < 32 && *bytes + t.bytes() <= STAGING => {
                    group.push(t);
                    *bytes += t.bytes();
                }
                _ => groups.push((vec![t], t.bytes())),
            }
        }
        let largest = groups.iter().map(|g| g.1).max().unwrap_or(0).min(STAGING);
        let mut staging = d
            .newBufferWithLength_options(largest, MTLResourceOptions::StorageModeShared)
            .ok_or("texture staging")?;
        for (batch, (group, bytes)) in groups.into_iter().enumerate() {
            let mut stream = if bytes > STAGING {
                let path = &group[0].path;
                let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
                if file.metadata().map_err(|e| e.to_string())?.len() != bytes as u64 {
                    return Err(format!("invalid node asset {}", path.display()));
                }
                Some(file)
            } else {
                let mut rest = region(&mut staging, 0, (bytes / 16) as u32, 16)?;
                let mut reads = Vec::with_capacity(group.len());
                for t in &group {
                    let (span, tail) = rest.split_at_mut(t.bytes());
                    reads.push((*t, span));
                    rest = tail;
                }
                reads
                    .into_par_iter()
                    .try_for_each(|(t, span)| Atlas::read_span(&t.path, span, t.packed))?;
                None
            };
            let mut cb = queue.commandBuffer().ok_or("texture command")?;
            let mut blit = cb.blitCommandEncoder().ok_or("texture blit")?;
            let mut offset = 0;
            let mut textures = group.into_iter().peekable();
            while let Some(t) = textures.next() {
                let desc = MTLTextureDescriptor::new();
                desc.setTextureType(MTLTextureType::Type2D);
                desc.setPixelFormat(if t.packed {
                    MTLPixelFormat::RGBA8Unorm
                } else {
                    MTLPixelFormat::RGBA32Float
                });
                unsafe {
                    desc.setWidth(t.width);
                    desc.setHeight(t.height);
                }
                desc.setStorageMode(MTLStorageMode::Private);
                desc.setUsage(MTLTextureUsage::ShaderRead);
                let texture = d.newTextureWithDescriptor(&desc).ok_or("node texture")?;
                let row = t.width * if t.packed { 4 } else { 16 };
                // Recheck the limit after each fence. A streamed image
                // refills offset zero, a resident one advances within its
                // original staging span, including across a new command.
                let mut y = 0;
                while y < t.height {
                    let rows = throttle.get().strip_rows(row, t.height)?;
                    let height = rows.min(t.height - y);
                    if let Some(file) = stream.as_mut() {
                        // The preceding strip has retired before we reuse the
                        // staging range. Only the file's final row has padding.
                        let dst = region(&mut staging, 0, (row * height) as u32, 1)?;
                        let tail = (y + height == t.height).then_some(t.bytes() - row * t.height);
                        build_budget::read_strip(file, dst, t.packed, tail)?;
                    }
                    // SAFETY: a streamed image occupies its own group at offset
                    // zero. Other groups contain complete images in table order.
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            &staging,
                            if stream.is_some() { 0 } else { offset + y * row },
                            row,
                            row * height,
                            MTLSize { width: t.width, height, depth: 1 },
                            &texture,
                            0,
                            0,
                            MTLOrigin { x: 0, y, z: 0 },
                        );
                    }
                    let flush = y + height < t.height || (throttle.get().active() && textures.peek().is_some());
                    if flush {
                        blit.endEncoding();
                        cb.setLabel(Some(&NSString::from_str(&format!("instanced-texture-{batch}-row{y}"))));
                        complete(&cb)?;
                        cb = queue.commandBuffer().ok_or("texture command")?;
                        blit = cb.blitCommandEncoder().ok_or("texture blit")?;
                    }
                    y += height;
                }
                offset += t.bytes();
                node_textures.push(texture);
            }
            blit.endEncoding();
            // The staging buffer is refilled by the next group.
            cb.setLabel(Some(&NSString::from_str(&format!("instanced-texture-{batch}-end"))));
            complete(&cb)?;
        }
        let table = unsafe {
            program_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(code.len() * 16)
                .cast::<u64>()
        };
        for (k, texture) in node_textures.iter().enumerate() {
            // MTLResourceID is the 64-bit handle a shader reads from a buffer.
            let id: u64 = unsafe { std::mem::transmute(texture.gpuResourceID()) };
            // SAFETY: the table holds 2 * TEXTURE_TABLE_ROWS handles and the
            // planner never assigns more slots.
            unsafe { table.add(k).write(id) };
        }
        peak = peak.max(d.currentAllocatedSize());
    }
    let texture_upload_ms = upload_start.elapsed().as_secs_f64() * 1e3;
    drop(atlas);
    drop(code);
    let (mut pipes, mut cache, pipeline_ms) = compile.join().map_err(|_| "Metal pipeline worker panicked")??;
    cache["matched_preview"] = json!(predicted);
    let mut pipe = |name: &str| pipes.remove(name).ok_or_else(|| format!("missing pipeline {name}"));
    let pso = pipe("trace_instanced")?;
    eprintln!("Pipeline {pipeline_ms:.1} ms, acceleration structures {bvh_done:.1} ms");
    // The optical stack stays in one invocation. Batching one lane-row
    // at a time allows even a single expensive scanline to be split.
    let dispatch_lanes = if optical_tree { 1 } else { group };
    let bands_per_row = group / dispatch_lanes;
    let rows = if optical_tree {
        crate::metal_budget::Bands::optical_capacity(w, h * group)
    } else if wave {
        wave_rows(w, h, group, shadows.scattering || features.queries)
    } else {
        h
    };
    // Only adaptive waves can dispatch beyond a fully occupied queue's
    // row count. Queue allocation itself is unchanged.
    let sparse = wave && !optical_tree && noise_target.is_some() && rows < h;
    let max_span = if sparse { h } else { rows };
    let mut widths_per_group = Vec::new();
    let mut rows_per_band = Vec::new();
    let mut bands_per_group = Vec::new();
    // Queue entries keep an absolute film address. Ranks and path records
    // are local to a band, so only their peak live span needs storage.
    let continuations = if wave && !optical_tree {
        let capacity = (w * rows * group) as usize;
        let paths = || {
            d.newBufferWithLength_options(capacity * 192, MTLResourceOptions::StorageModePrivate)
                .ok_or("continuation")
        };
        // One slot per band in flight. The host clears and reads a slot
        // only after the band that last used it has completed.
        let counter = || {
            d.newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .ok_or("counts")
        };
        let counters = [counter()?, counter()?];
        let rank = || {
            d.newBufferWithLength_options(capacity * 4, MTLResourceOptions::StorageModePrivate)
                .ok_or("ranks")
        };
        let p = pipe("order_paths")?;
        let scan = pipe("dispatch_paths")?;
        let args = d
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModePrivate)
            .ok_or("indirect size")?;
        Some((counters, [paths()?, paths()?], rank()?, rank()?, p, scan, args))
    } else {
        None
    };
    let fold = if wave && !reconstruct && group > 1 {
        Some(pipe("fold_samples")?)
    } else {
        None
    };
    let mapped = shared::frames(
        d,
        "NB_FILM_FD",
        output_size,
        if live { 1 } else { runs },
        (live || reconstruct) && spec.border.is_none() && !profile && !staged,
    )?;
    // Independent storage keeps the original sums available to Noisy Image.
    let clean = shared::frames(d, "NB_DENOISED_FD", (w * h) as usize * 12, 1, live && mapped.is_some())?;
    let clean_ao = shared::frames(
        d,
        "NB_DENOISED_AO_FD",
        (w * h) as usize * 12,
        1,
        with_guides && clean.is_some() && ao_pass,
    )?;
    let mut denoise_ms = Vec::new();
    let path_stats = if with_guides && reconstruct {
        Some(
            d.newBufferWithLength_options(
                (w * h) as usize * std::mem::size_of::<guides::PathStats>(),
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or("camera path statistics")?,
        )
    } else {
        None
    };
    let mut sample_maps = Vec::new();
    let sampling = noise_target
        .map(|goal| crate::camera_sampling::Sampling::request(spp, goal))
        .transpose()?;
    let estimate = if let Some(plan) = sampling {
        if !reconstruct {
            return Err("adaptive sampling requires finite camera footprints".into());
        }
        let pixels = (w * h) as usize;
        let map = d
            .newBufferWithLength_options(pixels * 4, MTLResourceOptions::StorageModeShared)
            .ok_or("camera sample counts")?;
        let half = d
            .newBufferWithLength_options(pixels * 16, MTLResourceOptions::StorageModePrivate)
            .ok_or("camera class A")?;
        Some((map, half, pipe("filter_camera")?, plan))
    } else {
        None
    };
    let reconstruction = if reconstruct {
        let weight_bytes = if estimate.is_some() {
            8
        } else {
            (w * h * group) as usize * 8
        };
        let weights = d
            .newBufferWithLength_options(weight_bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or("filter weights")?;
        let accumulated = if let Some(frames) = &mapped {
            frames[0].clone()
        } else {
            d.newBufferWithLength_options(output_size, MTLResourceOptions::StorageModeShared)
                .ok_or("filter accumulation")?
        };
        let kernel = pipe("reconstruct_instanced")?;
        Some((weights, accumulated, kernel))
    } else {
        None
    };
    // Only one camera strip owns these slots. A deferred walk can
    // outlive a submission, even when a full strip is just one row.
    let walks = if deferred {
        let capacity = crate::metal_budget::SERIAL_PATHS.max((w * group) as usize);
        let slots = d
            .newBufferWithLength_options(capacity * 384, MTLResourceOptions::StorageModePrivate)
            .ok_or("walk checkpoints")?;
        let pending = d
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .ok_or("walk status")?;
        Some((slots, pending))
    } else {
        None
    };
    let resolve = if deferred {
        let b = d
            .newBufferWithLength_options(pending_size * group as usize, MTLResourceOptions::StorageModePrivate)
            .ok_or("shadow queue")?;
        let pipe = pipe("resolve_instanced")?;
        Some((b, pipe))
    } else {
        None
    };
    let replay = if profile {
        if output_size > 140 << 20 {
            return Err("ray replay budget".into());
        }
        let alloc = |n| {
            d.newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared)
                .ok_or("replay buffer")
        };
        let bank = alloc(STEPS * output_size)?;
        // Zero masks terminate the per-pixel histories.
        unsafe {
            bank.contents()
                .as_ptr()
                .cast::<u8>()
                .write_bytes(0, STEPS * output_size);
        }
        let result = alloc(output_size / 3)?;
        let pipe = pipe("replay_instanced")?;
        Some((bank, result, pipe))
    } else {
        None
    };
    peak = peak.max(d.currentAllocatedSize());
    let ready = start.elapsed().as_secs_f64() * 1e3;
    eprintln!("Ready to trace at {ready:.1} ms");
    // Material programs reach BLAS objects and node textures only through
    // handles, so every material encoder declares them resident.
    let resources: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = blas
        .iter()
        .map(|b| NonNull::from(ProtocolObject::from_ref(&**b)))
        .chain(
            node_textures
                .iter()
                .map(|t| NonNull::from(ProtocolObject::from_ref(&**t))),
        )
        .collect();
    let mut times = vec![];
    let mut gpu = vec![];
    let mut stream_counts = vec![];
    // A shader guard trips only on an invalid or exhausted walk.
    // The frame must fail closed rather than publish incomplete lighting.
    let words = if debug_interval { WALK_WORDS } else { 1 };
    // The host may retire a band while the next one writes its guard.
    // Match the two counter slots. Interval diagnostics stay serial.
    let status = || buf_with(d, &[0u32; WALK_WORDS][..words]).ok_or("walk status");
    let faults = [status()?, status()?];
    let diagnostics = || {
        if debug_interval {
            // SAFETY: debug mode allocates WALK_WORDS and callers have fenced the writers.
            log_intervals(unsafe { &*faults[0].contents().as_ptr().cast::<[u32; WALK_WORDS]>() });
        }
    };
    let mut submissions = Vec::new();
    let mut submission_ms = Vec::new();
    let mut handoff = vec![];
    let mut probes = vec![];
    let mut shadows_ms = vec![];
    let mut counts = [0u64; 4];
    let mut longest = [0u32; 4];
    // Optional diagnostic. Force independent GPU timestamps around the
    // queue scan / permutation, each path stage and the final film filter.
    // Separate command buffers add overhead; never mix these with timings.
    let split = std::env::var_os("NB_INSTANCED_TIMESTAMPS").is_some();
    // A cheap background band does not predict the cost of a dense region
    // on the next scanline. Limit expanded lanes before the scheduler has
    // feedback, and keep the final full-frame film work in its own command.
    let dense_scene = !profile && (c.corners >= 4_000_000 || c.points >= 1_000_000 || instance_count >= 65_536);
    let mut timestamps = Vec::new();
    let mut camera_target = 0.;
    let mut frame_updates = Vec::new();
    // Optional lockstep benchmark. The compositor owns the wall clock,
    // starts each frame and waits for its fully published film before reading it.
    if live {
        println!("READY");
    }
    for i in 0..runs {
        if live {
            let mut command = String::new();
            std::io::stdin().read_line(&mut command).map_err(|e| e.to_string())?;
            if command.trim() != format!("FRAME {i}") {
                return Err("out of order live film request".into());
            }
        }
        let begin = Instant::now();
        // The first group starts dense, even after a sparse frame. The
        // visibility grid has its own ray cost and is also addressable.
        // More than 8 MiB of 64-byte instance records can also make a
        // camera wave expensive, even without material queries or fog.
        let mut camera = if optical_tree {
            crate::metal_budget::Bands::optical(h * group, w)
        } else {
            crate::metal_budget::Bands::camera(
                h,
                w * group,
                wave,
                features.queries || c.placements > 131_072,
                shadows.scattering,
            )
        };
        let mut visibility = crate::metal_budget::Bands::new(h, w * group, false, false, true);
        camera_target = camera.target();
        // Every command from frame i-1 has completed, including resolve and
        // handoff. Only change shared storage inside this quiescent interval.
        if let Some(path) = updates.as_deref() {
            let frame = motion::Frame::load(path, i, &spec)?;
            let changed = frame.changed_assets(&spec.assets)?;
            if changed
                .iter()
                .any(|&id| !spec.materials[spec.assets[id].mat]["node_attr"].is_null())
            {
                return Err("frame mesh patch shares corners with an asset using auxiliary tangents".into());
            }
            frame.pose(&spec, &mut cam, &mut placements, &mut instances, &copies)?;
            let mut build = Vec::new();
            for &source in &frame.meshes {
                motion::patch(path, i, source, &spec, &mut corners, &mut channels)?;
            }
            for source in changed {
                for id in meshes.builds(source) {
                    let (shape, bytes) = &geometry[id];
                    let work = d
                        .newBufferWithLength_options((*bytes).max(16), MTLResourceOptions::StorageModePrivate)
                        .ok_or("patch scratch")?;
                    let cmd = queue.commandBuffer().ok_or("patch command")?;
                    cmd.setLabel(Some(&NSString::from_str(&format!("instanced-patch-{i}-{id}"))));
                    let enc = cmd.accelerationStructureCommandEncoder().ok_or("patch encoder")?;
                    enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        &blas[id], shape, &work, 0,
                    );
                    enc.endEncoding();
                    peak = peak.max(d.currentAllocatedSize());
                    build.push(complete(&cmd)?);
                }
            }
            if area_lights.touched(&frame) {
                let weights = area_lights.rebuild(
                    &spec.assets,
                    &can_draw,
                    region(&mut placements, 0, c.placements, 64)?,
                    region(&mut corners, 0, c.corners, 32)?,
                    &mut shading,
                )?;
                if draw_mesh {
                    // The number of nondegenerate triangles and the sampling
                    // layout can change. Rebind the entire current table.
                    tables = buf_with(d, &shading).ok_or("frame emitter tables")?;
                }
                motion::AreaLights::write_camera(&mut cam, weights)?;
            }
            if frame.moved() != 0 || !frame.meshes.is_empty() {
                let cmd = queue.commandBuffer().ok_or("frame TLAS command")?;
                cmd.setLabel(Some(&NSString::from_str(&format!(
                    "instanced-frame-tlas-{i}-{instance_count}"
                ))));
                let enc = cmd.accelerationStructureCommandEncoder().ok_or("frame TLAS encoder")?;
                enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&top, &desc, &scratch, 0);
                enc.endEncoding();
                build.push(complete(&cmd)?);
            }
            frame_updates.push(json!({"ms":begin.elapsed().as_secs_f64()*1e3,"intervals":build,"moved":frame.moved(),"meshes":frame.meshes}));
        }
        let shared_output = mapped.as_ref().map(|f| &f[if live { 0 } else { i as usize }]);
        let mut active_widths = Vec::new();
        let mut busy = 0.;
        let mut shadow = 0.;
        for pass in 0..if profile { 20 } else { spp / group } {
            // When the whole frame converges, skip empty groups but still
            // visit the final reconstruction to normalize every plane.
            if !active_widths.is_empty() && active_widths.iter().all(|&v| v == 0) && (pass + 1) * group < spp {
                continue;
            }
            let mode = if pass > 15 && profile {
                pass - 10
            } else if profile {
                (pass + 2) / 3
            } else {
                0
            };
            let sample = if profile { 0 } else { pass * group };
            // Complete all camera rows before resolving any deferred shadows.
            // A wave owns its bounded queues through the last bounce.
            let mut counts_by_depth = vec![0u32; stages - 1];
            let dispatch_rows = h * bands_per_row;
            camera.start_group(dispatch_rows, false);
            let widths = if sparse { active_widths.as_slice() } else { &[] };
            let mut next_row = 0;
            let mut next_shadow = if deferred { 0 } else { h };
            let mut bands = 0u32;
            // Without deferred walks the host makes no decision between two
            // bands of a group. Commit the next band before waiting on the
            // previous one, so the GPU never idles while this thread wakes,
            // reads counts and encodes. Sizing lags by one measured band.
            let mut overlap =
                wave && !deferred && !split && !profile && !debug_interval && !dense_scene && continuations.is_some();
            let mut inflight: Option<(Obj<dyn MTLCommandBuffer>, u32, u32, usize, u32, usize)> = None;
            let mut sequence = 0usize;
            loop {
                // A second band may already be on the queue when we
                // observe pressure. Retire that slot before switching to
                // serial dispatch, without advancing either cursor again.
                overlap &= !throttle.get().active();
                let more = next_row < dispatch_rows || next_shadow < h;
                if !more && inflight.is_none() {
                    break;
                }
                // (first row, height, phase, pixels, counter slot, GPU ms)
                let mut finished = None;
                let mut retired = None;
                if more && (overlap || inflight.is_none()) {
                    let phase = usize::from(next_row == dispatch_rows);
                    let (first_row, height, pixels) = {
                        let (cursor, end, scheduler) = if phase == 0 {
                            (&mut next_row, dispatch_rows, &mut camera)
                        } else {
                            (&mut next_shadow, h, &mut visibility)
                        };
                        let first_row = *cursor;
                        let wanted = if profile {
                            end
                        } else {
                            scheduler.next(first_row, end - first_row)
                        };
                        let wanted = if dense_scene {
                            wanted.min(build_budget::trace_rows(w, dispatch_lanes))
                        } else {
                            wanted
                        };
                        // Diagnostic replay indexes one complete ray bank.
                        // Production kernels address each row absolutely.
                        let wanted = if profile { wanted } else { throttle.get().rows(wanted) };
                        let (height, pixels) = if widths.is_empty() || phase != 0 {
                            let count = wanted.min(rows);
                            (count, w * count)
                        } else {
                            bands::fit(widths, first_row, wanted, rows * w)
                        };
                        if height == 0 {
                            return Err("wave queue cannot fit one row".into());
                        }
                        *cursor += height;
                        (first_row, height, pixels)
                    };
                    bands += u32::from(phase == 0);
                    let last = next_row == dispatch_rows && next_shadow == h;
                    let slot = if overlap { sequence % 2 } else { 0 };
                    sequence += 1;
                    if let Some((active, ..)) = &continuations {
                        // SAFETY: the band that last used this slot has completed.
                        unsafe {
                            active[slot].contents().as_ptr().cast::<u8>().write_bytes(0, 4096);
                        }
                    }
                    let walk = walks.as_ref().filter(|_| phase == 0);
                    let mut submit = |segment: u32| {
                        autoreleasepool(|_| -> Result<(Option<Obj<dyn MTLCommandBuffer>>, f64)> {
                            let mut cb = queue.commandBuffer().ok_or("frame")?;
                            let steps = if phase == 0 { stages } else { 1 };
                            let has_film = last && (reconstruction.is_some() || fold.is_some());
                            let label = |cb: &ProtocolObject<dyn MTLCommandBuffer>, name: &str, stage: usize| {
                                cb.setLabel(Some(&NSString::from_str(&format!(
                                    "instanced-{name}-f{i}-pass{pass}-stage{stage}-y{first_row}x{height}-segment{segment}"
                                ))));
                            };
                            let mut subtotal = 0.;
                            let mut boundary =
                                |cb: &mut Obj<dyn MTLCommandBuffer>, name: &str, stage: usize| -> Result<()> {
                                    label(cb, name, stage);
                                    let span = complete(cb)?;
                                    let ms = (span[1] - span[0]) * 1000.;
                                    if split {
                                        timestamps.push(json!([i, pass, phase, stage, name, ms]));
                                    }
                                    subtotal += ms;
                                    *cb = queue.commandBuffer().ok_or("timestamp")?;
                                    Ok(())
                                };
                            for stage in 0..steps {
                                // Replay and adaptive mode are mutually exclusive.
                                // Band origins are independent of the packed job count.
                                let params = [
                                    w,
                                    h,
                                    sample,
                                    spp,
                                    seed,
                                    nlights,
                                    mode,
                                    (stage as u32).max(segment),
                                    first_row,
                                ];
                                if stage > 0 {
                                    let (active, _, ranks, order, sort, scan, args) = continuations.as_ref().unwrap();
                                    let active = &active[slot];
                                    let e = cb.computeCommandEncoder().ok_or("queue length")?;
                                    e.setComputePipelineState(scan);
                                    unsafe {
                                        e.setBytes_length_atIndex(
                                            NonNull::from(&params).cast(),
                                            std::mem::size_of_val(&params),
                                            1,
                                        );
                                        e.setBuffer_offset_atIndex(Some(active), 0, 19);
                                        e.setBuffer_offset_atIndex(Some(args), 0, 24);
                                    }
                                    let simd = MTLSize {
                                        width: 32,
                                        height: 1,
                                        depth: 1,
                                    };
                                    e.dispatchThreads_threadsPerThreadgroup(simd, simd);
                                    e.endEncoding();
                                    if throttle.get().stages(dense_scene) == 1 {
                                        boundary(&mut cb, "queue_length", stage)?;
                                    }
                                    let e = cb.computeCommandEncoder().ok_or("reorder")?;
                                    e.setComputePipelineState(sort);
                                    unsafe {
                                        e.setBytes_length_atIndex(
                                            NonNull::from(&params).cast(),
                                            std::mem::size_of_val(&params),
                                            1,
                                        );
                                        e.setBuffer_offset_atIndex(Some(active), 0, 19);
                                        e.setBuffer_offset_atIndex(Some(ranks), 0, 22);
                                        e.setBuffer_offset_atIndex(Some(order), 0, 23);
                                    }
                                    unsafe {
                                        e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                    args, 0, simd,
                                );
                                    }
                                    e.endEncoding();
                                    if split || throttle.get().stages(dense_scene) == 1 {
                                        boundary(&mut cb, "order", stage)?;
                                    }
                                }
                                let enc = cb.computeCommandEncoder().ok_or("encode")?;
                                enc.setComputePipelineState(if phase == 1 {
                                    &resolve.as_ref().unwrap().1
                                } else if mode == 0 || mode > 5 {
                                    &pso
                                } else {
                                    &replay.as_ref().unwrap().2
                                });
                                // The indirectly referenced BLAS objects stay alive through
                                // completion. Declare the entire read set with one Metal call.
                                if let Some(first) = resources.first() {
                                    unsafe {
                                        enc.useResources_count_usage(
                                            NonNull::from(first),
                                            resources.len(),
                                            MTLResourceUsage::Read,
                                        );
                                    }
                                }
                                unsafe {
                                    if let Some((active, queues, ranks, order, ..)) = &continuations {
                                        enc.setBuffer_offset_atIndex(Some(ranks), 0, 22);
                                        enc.setBuffer_offset_atIndex(Some(order), 0, 23);
                                        enc.setBuffer_offset_atIndex(Some(&active[slot]), 0, 19);
                                        enc.setBuffer_offset_atIndex(Some(&queues[stage % 2]), 0, 20);
                                        enc.setBuffer_offset_atIndex(Some(&queues[(stage + 1) % 2]), 0, 21);
                                    }
                                    if let Some((map, ..)) = &estimate {
                                        enc.setBuffer_offset_atIndex(Some(map), 0, 25);
                                    }
                                    if let Some(g) = &camera_guides {
                                        enc.setBuffer_offset_atIndex(Some(g), 0, 24);
                                    }
                                    if let Some((weights, ..)) = &reconstruction {
                                        enc.setBuffer_offset_atIndex(Some(weights), 0, 15);
                                    }
                                    if let Some((state, pending)) = walk {
                                        enc.setBuffer_offset_atIndex(Some(state), 0, 26);
                                        enc.setBuffer_offset_atIndex(Some(pending), 0, 27);
                                    }
                                    if let Some((ticket, _)) = &resolve {
                                        enc.setBuffer_offset_atIndex(Some(ticket), 0, 17);
                                    }
                                    if let Some((bank, result, _)) = &replay {
                                        enc.setBuffer_offset_atIndex(Some(bank), 0, 15);
                                        enc.setBuffer_offset_atIndex(Some(result), 0, 16);
                                    }
                                    enc.setAccelerationStructure_atBufferIndex(Some(&top), 0);
                                    enc.setBuffer_offset_atIndex(Some(&filter), 0, 18);
                                    enc.setBuffer_offset_atIndex(Some(&faults[slot]), 0, 28);
                                    enc.setBytes_length_atIndex(
                                        NonNull::from(&params).cast(),
                                        std::mem::size_of_val(&params),
                                        1,
                                    );
                                    for (j, b) in [
                                        &cam,
                                        &lamps,
                                        &meta_buffer,
                                        &placements,
                                        &corners,
                                        &points,
                                        &roots,
                                        &arcs,
                                        &channels,
                                        &program_buffer,
                                        &tables,
                                        &film,
                                        &sobol,
                                    ]
                                    .iter()
                                    .enumerate()
                                    {
                                        enc.setBuffer_offset_atIndex(Some(*b), 0, j + 2);
                                    }
                                }
                                if stage > 0 {
                                    let args = &continuations.as_ref().unwrap().6;
                                    unsafe {
                                        enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                    args,
                                    0,
                                    MTLSize {
                                        width: 32,
                                        height: 1,
                                        depth: 1,
                                    },
                                );
                                    }
                                } else {
                                    enc.dispatchThreads_threadsPerThreadgroup(
                                        MTLSize {
                                            width: w as usize,
                                            height: if phase == 0 || reconstruct {
                                                (height * dispatch_lanes) as usize
                                            } else {
                                                height as usize
                                            },
                                            depth: 1,
                                        },
                                        MTLSize {
                                            width: if optical_tree {
                                                32
                                            } else if phase == 1 {
                                                16
                                            } else {
                                                8
                                            },
                                            height: if optical_tree {
                                                1
                                            } else if phase == 1 {
                                                8
                                            } else {
                                                4
                                            },
                                            depth: 1,
                                        },
                                    );
                                }
                                enc.endEncoding();
                                let more_stages = stage + 1 < steps;
                                let limit = throttle.get();
                                if (more_stages || has_film)
                                    && (split
                                        || (stage + 1).is_multiple_of(limit.stages(dense_scene))
                                        || (!more_stages && (dense_scene || limit.active())))
                                {
                                    boundary(&mut cb, if phase == 1 { "visibility" } else { "trace_shade" }, stage)?;
                                }
                            }
                            // Neighbouring filter footprints can straddle a band edge.
                            // Reconstruct exactly once from the complete sample group.
                            if let (true, Some((weights, accumulated, kernel))) = (last, &reconstruction) {
                                let params = [w, h, sample, spp, seed, nlights, 0, 0, 0];
                                let mut enc = cb.computeCommandEncoder().ok_or("reconstruct")?;
                                enc.setComputePipelineState(kernel);
                                unsafe {
                                    enc.setBytes_length_atIndex(
                                        NonNull::from(&params).cast(),
                                        std::mem::size_of_val(&params),
                                        1,
                                    );
                                    enc.setBuffer_offset_atIndex(Some(&cam), 0, 2);
                                    enc.setBuffer_offset_atIndex(Some(&film), 0, 13);
                                    enc.setBuffer_offset_atIndex(Some(weights), 0, 15);
                                    enc.setBuffer_offset_atIndex(Some(shared_output.unwrap_or(accumulated)), 0, 16);
                                    if let Some((map, half, _, plan)) = &estimate {
                                        let config = if plan.check(sample + group) {
                                            plan.params()
                                        } else {
                                            [0.; 2]
                                        };
                                        enc.setBytes_length_atIndex(NonNull::from(&config).cast(), 8, 3);
                                        enc.setBuffer_offset_atIndex(Some(half), 0, 14);
                                        enc.setBuffer_offset_atIndex(Some(map), 0, 25);
                                    }
                                    if let (Some(raw), Some(out)) = (&camera_guides, &filtered_guides) {
                                        enc.setBuffer_offset_atIndex(Some(raw), 0, 17);
                                        enc.setBuffer_offset_atIndex(Some(out), 0, 18);
                                    }
                                    if let Some(stats) = &path_stats {
                                        enc.setBuffer_offset_atIndex(Some(stats), 0, 19);
                                    }
                                }
                                enc.dispatchThreads_threadsPerThreadgroup(
                                    MTLSize {
                                        width: w as usize,
                                        height: h as usize,
                                        depth: 1,
                                    },
                                    MTLSize {
                                        width: 16,
                                        height: 8,
                                        depth: 1,
                                    },
                                );
                                if let Some((map, half, filter, plan)) = &estimate {
                                    if plan.check(sample + group) {
                                        // The mask needs the full reconstructed frame.
                                        // Under pressure fence it before the filter
                                        // and restore the latter's batch binding.
                                        if throttle.get().active() {
                                            enc.endEncoding();
                                            boundary(&mut cb, "reconstruct", steps)?;
                                            enc = cb.computeCommandEncoder().ok_or("camera filter")?;
                                            unsafe {
                                                enc.setBytes_length_atIndex(
                                                    NonNull::from(&params).cast(),
                                                    std::mem::size_of_val(&params),
                                                    1,
                                                );
                                            }
                                        }
                                        enc.setComputePipelineState(filter);
                                        unsafe {
                                            enc.setBuffer_offset_atIndex(Some(half), 0, 14);
                                            enc.setBuffer_offset_atIndex(Some(map), 0, 25);
                                        }
                                        enc.dispatchThreads_threadsPerThreadgroup(
                                            MTLSize {
                                                width: w as usize,
                                                height: h as usize,
                                                depth: 1,
                                            },
                                            MTLSize {
                                                width: 16,
                                                height: 8,
                                                depth: 1,
                                            },
                                        );
                                    }
                                }
                                enc.endEncoding();
                            }
                            if let (true, Some(pipeline)) = (last, &fold) {
                                let pixels = w * h;
                                let enc = cb.computeCommandEncoder().ok_or("fold")?;
                                enc.setComputePipelineState(pipeline);
                                unsafe {
                                    enc.setBuffer_offset_atIndex(Some(&film), 0, 0);
                                    enc.setBytes_length_atIndex(NonNull::from(&pixels).cast(), 4, 1);
                                }
                                enc.dispatchThreads_threadsPerThreadgroup(
                                    MTLSize {
                                        width: pixels as usize,
                                        height: 1,
                                        depth: 1,
                                    },
                                    MTLSize {
                                        width: 64,
                                        height: 1,
                                        depth: 1,
                                    },
                                );
                                enc.endEncoding();
                            }
                            peak = peak.max(d.currentAllocatedSize());
                            let end_name = if has_film && (split || dense_scene || throttle.get().active()) {
                                "film"
                            } else if phase == 1 {
                                "visibility"
                            } else {
                                "trace_shade"
                            };
                            label(&cb, end_name, steps);
                            if overlap {
                                cb.commit();
                                return Ok((Some(cb), subtotal));
                            }
                            let span = complete(&cb)?;
                            let ms = (span[1] - span[0]) * 1000.;
                            if split {
                                timestamps.push(json!([i, pass, phase, steps, end_name, ms]));
                            }
                            Ok((None, subtotal + ms))
                        })
                    };
                    let mut measured = 0.;
                    let mut segment = 0;
                    loop {
                        if let Some((_, pending)) = walk {
                            // SAFETY: the sole previous writer has completed.
                            unsafe { pending.contents().as_ptr().cast::<u32>().write(0) };
                        }
                        let (committed, ms) = submit(segment)?;
                        if let Some(cb) = committed {
                            // Only the previous band can still be running. It
                            // is retired, checked and recorded below.
                            retired = inflight.replace((cb, first_row, height, phase, pixels, slot));
                            break;
                        }
                        // SAFETY: submit waits for all encoders which reference the shared word.
                        let flags = unsafe { faults[slot].contents().as_ptr().cast::<u32>().read() };
                        if flags != 0 {
                            diagnostics();
                            return Err(format!(
                                "instance walk guard {flags:#x} frame {i} group {pass} phase {phase} rows {first_row}+{height} segment {segment}"
                            ));
                        }
                        measured += ms;
                        if !split && !profile {
                            submissions.push((i, pass, phase, first_row, height, segment, ms));
                            submission_ms.push(ms);
                        }
                        let Some((_, pending)) = walk else { break };
                        // SAFETY: submit fences this shared word before returning.
                        if unsafe { pending.contents().as_ptr().cast::<u32>().read() } == 0 {
                            break;
                        }
                        segment += 1;
                        if segment >= 48 {
                            return Err("deferred walk exceeded 96 steps".into());
                        }
                    }
                    if !overlap {
                        finished = Some((first_row, height, phase, pixels, slot, measured));
                    }
                } else {
                    retired = inflight.take();
                }
                if let Some((cb, first_row, height, phase, pixels, slot)) = retired {
                    let span = retire(&cb).map_err(|error| {
                        // A hard stop cannot cancel a buffer already on the
                        // queue. Fence it before releasing shared storage.
                        if let Some((queued, ..)) = inflight.take() {
                            if let Err(other) = retire(&queued) {
                                return format!("{error}, queued band also failed: {other}");
                            }
                        }
                        error
                    })?;
                    let ms = (span[1] - span[0]) * 1000.;
                    // SAFETY: only the retired band writes this slot. The
                    // following band uses the other one until its own fence.
                    let flags = unsafe { faults[slot].contents().as_ptr().cast::<u32>().read() };
                    if flags != 0 {
                        diagnostics();
                        return Err(format!(
                            "instance walk guard {flags:#x} frame {i} group {pass} phase {phase} rows {first_row}+{height} segment 0"
                        ));
                    }
                    submissions.push((i, pass, phase, first_row, height, 0, ms));
                    submission_ms.push(ms);
                    finished = Some((first_row, height, phase, pixels, slot, ms));
                }
                let Some((first_row, height, phase, pixels, slot, measured)) = finished else {
                    continue;
                };
                if mode != 0 {
                    probes.push(measured);
                    continue;
                }
                if let Some((_, result, _)) = &replay {
                    let recorded = unsafe {
                        std::slice::from_raw_parts(result.contents().as_ptr().cast::<u32>(), output_size / 12)
                    };
                    for pixel in recorded.chunks_exact(4) {
                        for j in 0..4 {
                            counts[j] += pixel[j] as u64;
                            longest[j] = longest[j].max(pixel[j]);
                        }
                    }
                }
                busy += measured;
                if !profile {
                    if phase == 0 {
                        camera.record(first_row, height, measured);
                    } else {
                        visibility.record(first_row, height, measured);
                    }
                }
                if wave && !split && !profile {
                    rows_per_band.push(height);
                }
                if phase == 1 {
                    shadow += measured;
                }
                if let Some((active, ..)) = &continuations {
                    let n = unsafe {
                        std::slice::from_raw_parts(active[slot].contents().as_ptr().cast::<u32>(), stages + 1)
                    };
                    if n[stages] != 0 || n[1..].windows(2).any(|p| p[0] < p[1]) || n[1] > pixels * group {
                        return Err("invalid continuation counts".into());
                    }
                    for (count, alive) in counts_by_depth.iter_mut().zip(&n[1..stages]) {
                        *count += alive;
                    }
                }
            }
            if wave && !split && !profile {
                bands_per_group.push(bands);
                if sparse {
                    widths_per_group.push(widths.to_vec());
                }
            }
            if let Some((map, _, _, plan)) = &estimate {
                let end = sample + group;
                if plan.check(end) || end == spp {
                    // The full-group fence covers reconstruction and both filter axes.
                    let counts =
                        unsafe { std::slice::from_raw_parts(map.contents().as_ptr().cast::<u32>(), (w * h) as usize) };
                    if end == spp {
                        sample_maps.push(plan.summary(counts.iter().copied())?);
                    } else {
                        active_widths = bands::active_widths(w, counts);
                    }
                }
            }
            if wave && sample == 0 {
                stream_counts.push(counts_by_depth);
            }
            if sample == 0 || (sample + group) % 8 == 0 {
                eprintln!("samples {} GPU {busy:.1} ms", sample + group);
            }
        }
        times.push(begin.elapsed().as_secs_f64() * 1e3);
        gpu.push(busy);
        shadows_ms.push(shadow);
        let write_start = Instant::now();
        let final_film = reconstruction
            .as_ref()
            .map_or(&film, |(_, b, _)| shared_output.unwrap_or(b));
        let pixels = unsafe { std::slice::from_raw_parts(final_film.contents().as_ptr().cast::<u8>(), output_size) };
        validate_positions(pixels)?;
        if let Some(buffer) = shared_output {
            if reconstruction.is_none() {
                // The renderer and reader own this slot in strict alternation.
                // A monolithic shader also has private per-lane scratch.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pixels.as_ptr(),
                        buffer.contents().as_ptr().cast::<u8>(),
                        output_size,
                    );
                }
            }
        } else {
            File::create(dir.join(format!("{tag}-{i}.film")))
                .and_then(|mut f| f.write_all(pixels))
                .map_err(|e| e.to_string())?;
        }
        handoff.push(write_start.elapsed().as_secs_f64() * 1e3);
        if let Some(slot) = &clean {
            let start = Instant::now();
            if crate::oidn::device_kind() != Some("metal") {
                return Err("instanced denoising requires Metal OIDN".into());
            }
            let inv = 1.0 / spp as f32;

            let aux = if let Some(g) = &camera_guides {
                // Reconstruction has applied the RGB weights across all lanes.
                // A direct film keeps one accumulated record per lane instead.
                let (g, count) = match &filtered_guides {
                    Some(out) => (out, (w * h) as usize),
                    None => (g, guide_count),
                };
                let raw = unsafe { std::slice::from_raw_parts(g.contents().as_ptr().cast::<[f32; 6]>(), count) };
                Some(guides::fold(raw, (w * h) as usize, spp)?)
            } else {
                None
            };
            for (offset, buffer) in [(0, Some(slot)), (32, clean_ao.as_ref())] {
                let Some(buffer) = buffer else { continue };
                let color: Vec<[f32; 3]> = pixels
                    .par_chunks_exact(if extended_film { 64 } else { 48 })
                    .map(|p| {
                        std::array::from_fn(|i| {
                            let start = offset + 4 * i;
                            f32::from_le_bytes(p[start..start + 4].try_into().unwrap()) * inv
                        })
                    })
                    .collect();
                // Camera statistics are available only with a reconstructed,
                // guided Combined. Never use them on compositor data passes.
                let stats = path_stats.as_ref().filter(|_| offset == 0).map(|buffer| {
                    // One fully initialized Metal float4 per pixel after the frame fence.
                    unsafe {
                        std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<guides::PathStats>(), color.len())
                    }
                });
                let mut guided = None;
                if let Some(stats) = stats.filter(|_| shared_scatter) {
                    let (albedo, normal) = aux.as_ref().ok_or("missing camera guides")?;
                    guided = Some(guides::reduce_scattered(w as usize, &color, stats, albedo, normal));
                }
                let (mut rgb, device) = crate::oidn::denoise_on_profile(
                    w as usize,
                    h as usize,
                    guided.as_deref().unwrap_or(&color),
                    aux.as_ref().map(|a| a.0.as_slice()),
                    aux.as_ref().map(|a| a.1.as_slice()),
                    spp,
                    true,
                    // Prefilter albedo and camera normal separately before the cleanAux colour pass.
                    true,
                )
                .ok_or("failed to denoise film pass")?;
                if device != "metal"
                    || rgb.len() != (w * h) as usize
                    || !rgb.par_iter().all(|v| v.iter().all(|x| x.is_finite()))
                {
                    return Err("invalid Metal OIDN output".into());
                }
                // The guided network has already separated texture from noise.
                // Mixing in a fraction of the noisy film reintroduces independent
                // path noise even on a perfectly flat surface. Keep Combined as
                // returned by OIDN for the standard inverse-CDF camera.
                if offset == 0 && optical_tree {
                    optics::reconstruct(
                        w as usize,
                        radius,
                        &color,
                        &mut rgb,
                        stats.ok_or("missing optical film statistics")?,
                    )?;
                } else if offset == 0 && post_filter {
                    if let Some(stats) = stats {
                        guides::filter_isolated(w as usize, &color, &mut rgb, stats)?;
                        if primary_match {
                            let aux = aux.as_ref().ok_or("missing camera guides")?;
                            guides::restore_contrast(w as usize, &color, &mut rgb, stats, aux);
                        } else {
                            guides::reduce_residual(w as usize, &mut rgb, stats);
                        }
                    }
                    if detail {
                        adaptive::restore(w as usize, &color, &mut rgb);
                    }
                    if with_guides && extended_film {
                        guides::match_radiance(&color, &mut rgb, None)?;
                    } else if primary_match {
                        guides::match_radiance(&color, &mut rgb, stats)?;
                    }
                }
                if !rgb.iter().flatten().all(|v| v.is_finite()) {
                    return Err("non-finite reconstructed film pass".into());
                }
                // Each unlinked mapping is exactly one RGB frame. Its consumer
                // cannot resume until FILM and finishes reading before the next FRAME.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        rgb.as_ptr(),
                        buffer[0].contents().as_ptr().cast::<[f32; 3]>(),
                        rgb.len(),
                    );
                }
            }
            denoise_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
        if live {
            println!("FILM {i}");
        }
    }
    let diagnostic = if let Some((bank, _, _)) = replay {
        let mut available = vec![];
        if let Some(sets) = d.counterSets() {
            for set in sets.iter() {
                for counter in set.counters().iter() {
                    available.push(counter.name().to_string());
                }
            }
        }
        let mut tally = vec![vec![0u32; spec.assets.len() + 1]; STEPS];
        let recorded =
            unsafe { std::slice::from_raw_parts(bank.contents().as_ptr().cast::<u32>(), STEPS * output_size / 4) };
        for (i, rec) in recorded.chunks_exact(12).enumerate() {
            if rec[8] != 0 {
                tally[i / (w * h) as usize][(rec[9] as usize).min(spec.assets.len())] += 1;
            }
        }
        json!({"available_counters":available,"stages":["primary","primary_mesh","primary_single_mesh","segments","segments_nodes"],
               "ms":probes[..15].chunks_exact(3).collect::<Vec<_>>(),"cuts":["no_visibility","camera_only","stop_on_fiber","stop_on_long_graph"],"cut_ms":&probes[15..],"counts":counts,"max":longest,"asset_hits_miss_last":tally})
    } else {
        Value::Null
    };
    let mut report = json!({"geometry_wait_ms":geometry_wait_ms,"bootstrap_ms":bootstrap_ms,"setup_ms":setup_ms,"timestamps":timestamps,"archive":cache,"staged":staged,"attribute_wait_ms":wait_ms,"texture_ms":texture_ms,"shared_filter":reconstruct && estimate.is_none(),"effective_controls":effective,"specialized_layouts":if specialize {layouts.bodies.len()} else {0},"sample_group":group,"compact":!features.extended,"lobe_slots":features.slots(),"border":spec.border,"continuations":stream_counts,"stages":stages,"ribbon":round,"query":query,"resolve_ms":shadows_ms,"shadow_variants":shadows.bodies.len(),"shadow_vm":shadows.fallback,"scattering":shadows.scattering,"device":d.name().to_string(),"metal_rt":d.supportsRaytracing(),"apple9":d.supportsFamily(MTLGPUFamily::Apple9),"replay":diagnostic,"handoff_ms":handoff,"spp":spp,"seed":seed,"width":w,"height":h,"prep_ms":prep,"load_ms":ready,"pipeline_ready_ms":pipeline_ms,"bvh_ready_ms":bvh_done,"intervals":intervals,"ms":times,"trace_ms":gpu,"metal":peak,"max_registers":max_regs});
    report["texture_upload_ms"] = json!(texture_upload_ms);
    report["node_textures"] = json!(node_textures.len());
    diagnostics();
    // The scalar reports the peak. Exact per-pass boundaries are recorded
    // alongside the command timestamps, in frame, sample and row order.
    report["submissions"] = json!(submissions);
    report["wave_bands"] = json!(bands_per_group.iter().max().copied().unwrap_or(h.div_ceil(rows)));
    if wave && !split && !profile {
        report["wave_target_ms"] = json!(camera_target);
        if optical_tree {
            report["optical_tree"] = json!(true);
            report["wave_rows_per_pixel"] = json!(bands_per_row);
        }
        report["wave_capacity_rows"] = json!(max_span);
        report["wave_capacity_paths"] = json!(rows * w * dispatch_lanes);
        if sparse {
            report["wave_active_widths"] = json!(widths_per_group);
        }
        report["wave_bands_per_group"] = json!(bands_per_group);
        report["wave_rows"] = json!(rows_per_band);
    }
    report["submission_ms"] = json!(submission_ms);
    let (count, max_ms, valid) = metal_commands.get();
    report["metal_commands"] = json!({"count":count,"max_ms":max_ms,"valid":valid});
    report["film_ao"] = json!(ao_pass);
    if clean.is_some() {
        report["denoise_ao"] = json!(clean_ao.is_some());
        report["denoise_ms"] = json!(denoise_ms);
        report["denoiser"] = json!("metal_oidn");
        report["denoise_guides"] = json!(with_guides);
        report["noisy_guides"] = json!(false);
        if with_guides {
            report["guide_prefilter"] = json!("accurate");
            report["guide_normal"] = json!("camera_forward_z");
        }
        report["reconstructed_guides"] = json!(filtered_guides.is_some());
        if with_guides {
            report["filter_isolated"] = json!(path_stats.is_some() && post_filter);
            if optical_tree {
                report["optical_reconstruction"] = json!("full");
            }
            report["variance_filter"] = json!(path_stats.is_some() && post_filter && !primary_match);
            report["scattered_filter"] = json!(shared_scatter);
            report["primary_match"] = json!(primary_match);
            report["guide_contrast"] = json!(primary_match);
        }
    }
    if let Some(plan) = sampling {
        report["adaptive"] = json!({"detail":if detail {"measured_edges"} else {"oidn"},
            "filter":"inverse_cdf","estimator":"cycles_half","target":plan.target,
            "pilot":plan.first,"tile":1,"frames":sample_maps});
    }
    report["pixel_filter"] = json!(spec.pixel_filter);
    report["environment"] = json!(spec.environment);
    report["lamp_defines"] = json!(light_code);
    report["distance_lights"] = json!(spec.lamp_ranges.iter().filter(|r| r[1] != 0.).count());
    report["camera_passes"] = json!(spec.camera_passes);
    report["depth_alpha_threshold"] = json!(depth_cutoff);
    report["material_queries"] = json!(features.queries);
    if updates.is_some() {
        report["frame_updates"] = Value::Array(frame_updates);
    }
    report["cycles_directional"] = json!(!reference);
    report["shared_film"] = json!(mapped.is_some());
    Ok(report)
}

#[cfg(test)]
mod beckmann_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_lamp_intervals_are_half_open() {
        // Exercise the scalar comparison without a Metal device. A slot
        // just below a non-integral edge must not round onto that edge.
        let source = include_str!("instanced.metal");
        let draw = source.split_once("inline SampledLamp draw_lamp(").unwrap().1;
        assert!(draw.contains("if(i!=last && lamp_next(mass,u.x,upper,budget))continue;"));
        fn add((sum, tail): (f32, f32), a: f32) -> (f32, f32) {
            let (big, small) = (sum.max(a), sum.min(a));
            let hi = big + small;
            let lo = ((big - hi) + small) + tail;
            let rounded = hi + lo;
            (rounded, (hi - rounded) + lo)
        }
        let grid = Emitters::GRID;
        let pick = |weights: [f32; 3], mesh: u32, slot: u32| {
            let x = (slot - mesh) as f32 / grid as f32;
            let budget = 1. - mesh as f32 / grid as f32;
            let (total, tail) = weights.into_iter().fold((0., 0.), add);
            let last = weights.iter().rposition(|&a| a > 0.);
            let mut upper = (0., 0.);
            weights.into_iter().enumerate().find_map(|(i, a)| {
                upper = add(upper, a);
                let edge = upper.0 * budget;
                let high = total.mul_add(x, -edge);
                let low = (-upper.0).mul_add(budget, edge);
                let next = high >= upper.1.mul_add(budget, -tail.mul_add(x, low));
                (a > 0. && (Some(i) == last || !next)).then_some(i)
            })
        };
        for mesh in [0, grid / 2] {
            let red = (grid - mesh - 1) as f32;
            assert_eq!(pick([red, 1., 0.], mesh, grid - 2), Some(0));
            assert_eq!(pick([red, 1., 0.], mesh, grid - 1), Some(1));
            assert_eq!(pick([1., red, 0.], mesh, mesh), Some(0));
            assert_eq!(pick([1., red, 0.], mesh, mesh + 1), Some(1));
            for scale in [1., 3.] {
                // With scale 3, (grid-4)*3+3 rounds up in f32.
                let rgb = [(grid - mesh - 4) as f32 * scale, scale, 3. * scale];
                assert_eq!(pick(rgb, mesh, grid - 4), Some(1));
                assert_eq!(pick(rgb, mesh, grid - 3), Some(2));
            }
        }
        // Losing two unit increments or ignoring a nonrepresentable
        // total's residual changes which lamp owns a near-terminal slot.
        assert_eq!(pick([grid as f32, 1., 1.], 0, grid - 1), Some(1));
        assert_eq!(pick([grid as f32, 1., 2.], 0, grid - 3), Some(0));
        assert_eq!(pick([5., 1., 0.], 0, grid * 5 / 6), Some(0));
        assert_eq!(pick([5., 1., 0.], 0, grid * 5 / 6 + 1), Some(1));
        // The final residual rounds to negative zero. Skip dark lamps.
        assert_eq!(pick([0., f32::MIN_POSITIVE, 0.], 0, grid - 1), Some(1));
    }

    #[test]
    fn emitter_pdf_uses_instance_scale_and_discards_zero_area() {
        let mut v = [0u8; 192];
        v[32..36].copy_from_slice(&1.0f32.to_le_bytes());
        v[68..72].copy_from_slice(&1.0f32.to_le_bytes());
        let basis = [[-2., 0., 0.], [1., 3., 0.], [0., 0., 1.]];
        assert_eq!(triangle_light_areas(&v, basis).sum::<f64>(), 3.);
        assert_eq!(triangle_light_areas(&v, [[0.; 3]; 3]).sum::<f64>(), 0.);
    }

    #[test]
    fn direct_emitter_cdf_keeps_instance_ids_and_skips_degenerate_triangles() {
        let mut e = Emitters::default();
        assert!(e.accepts(30));
        assert!(!e.accepts(22));
        assert!(e.accepts(63));
        e.push(7, 1, 2.);
        e.push(7, 2, 0.);
        e.push(11, 3, 0.5);
        let mut tables = vec![1.; 3];
        // 1.5 area from a fourth, hit-only light participates in density.
        let pos = e.append(&mut tables, 0.5 / 4.).to_bits() as usize;
        let t = &tables[pos..];
        assert_eq!(t[0].to_bits(), 2);
        assert_eq!(t[1], 0.3125);
        assert_eq!((t[2].to_bits(), t[3].to_bits(), t[4]), (7, 1, 0.25));
        assert_eq!((t[5].to_bits(), t[6].to_bits(), t[7]), (11, 3, 0.3125));
        let mut e = Emitters::default();
        e.push(9, 1, 1.);
        assert!(e.accepts(47));
        assert!(e.accepts(14));
        assert!(!e.accepts(12));
        assert!(e.accepts(63));
        assert!(!e.disabled && e.cdf.len() == 1 && e.area == 1.);
    }

    #[test]
    fn tiny_emitters_keep_distinct_draws_on_the_shader_grid() {
        let grid = Emitters::GRID as f32;
        for (areas, total, expected) in [
            ([1., 1., 16_777_214.], 16_777_216., [1, 2, 8_388_608]),
            ([1., 1., 8_388_606.], 8_388_608., [1, 2, 8_388_608]),
            // Additional hit-only lights halve the direct draw budget.
            ([1., 1., 16_777_214.], 33_554_432., [1, 2, 4_194_304]),
            // A large prefix can swallow a tiny increment even in f64.
            (
                [16_777_216., 1e-12, 1e-12],
                16_777_216.,
                [8_388_606, 8_388_607, 8_388_608],
            ),
        ] {
            let mut e = Emitters::default();
            for (i, area) in areas.into_iter().enumerate() {
                e.push(2, 65_535 + i as u32, area);
            }
            let mut t = Vec::new();
            e.append(&mut t, 0.5 / total);
            assert_eq!(t[0].to_bits(), 3);
            assert_eq!(t[1], t[10]);
            let mut start = 0;
            for (i, end) in expected.into_iter().enumerate() {
                assert_eq!(t[4 + 3 * i] * grid, end as f32);
                // Both endpoints of each discrete half-open interval
                // must resolve to this face, including one-draw intervals.
                for slot in [start, end - 1] {
                    let x = slot as f32 / grid;
                    let picked = [t[4], t[7], t[10]].partition_point(|&upper| upper <= x);
                    assert_eq!(t[3 + 3 * picked].to_bits(), 65_535 + i as u32);
                }
                start = end;
            }
        }
    }

    #[test]
    fn direct_table_falls_back_as_a_whole_if_draws_run_out() {
        // Two eligible faces but only one slot after including hit-only
        // emitters. A nonzero header would discount both reciprocal hits.
        let mut e = Emitters::default();
        e.push(9, 1, 1.);
        e.push(9, 2, 1.);
        let mut t = vec![42.];
        let offset = e.append(&mut t, 0.5 / 16_777_216.).to_bits();
        assert_eq!(offset, 1);
        assert_eq!(t, [42., 0., 0.]);
    }

    #[test]
    fn direct_emission_requires_a_point_evaluable_program() {
        let mut m = json!({"node_graph":{"leaves":[[7]],"ops":[["constant"],["coord",1],["mapping"]]}});
        assert!(emitter_program(&m));
        m["node_graph"]["ops"][1][1] = json!(6);
        assert!(!emitter_program(&m));
        m["node_graph"]["ops"] = json!([["constant"]]);
        m["node_graph"]["leaves"] = json!([[6], [7]]);
        assert!(!emitter_program(&m));
        m["node_transparent"] = json!(true);
        m["node_graph"]["ops"] = json!([
            ["coord", 7],
            ["coord", 9],
            ["weight"],
            ["hosek_sky"],
            ["curves"],
            ["hue_sat"]
        ]);
        assert!(emitter_program(&m));
        m["node_graph"]["leaves"] = json!([[7], [6]]);
        assert!(emitter_program(&m));
        m["node_graph"]["leaves"] = json!([[7], [6], [7]]);
        assert!(!emitter_program(&m));
        m["node_graph"]["leaves"] = json!([[7], [6]]);
        m["node_graph"]["ops"][1] = json!(["path", 1]);
        assert!(!emitter_program(&m));
    }

    #[test]
    fn mesh_emission_requires_an_active_surface_and_enabled_sampling() {
        let mut slots = [0; 28];
        slots[0] = 1;
        slots[1] = 1;
        slots[24] = 1;
        let mut m = json!({"node_graph":{"ops":[["constant",0,[],[[0,0,0,0]]],
            ["constant",0,[],[[1,1,1,1]]],["coord"]],"leaves":[[0,1,slots]]}});
        assert!(!mesh_emission(&m));
        m["node_graph"]["leaves"][0][2][23] = json!(2);
        assert!(mesh_emission(&m));
        m["node_graph"]["leaves"][0][2][24] = json!(0);
        assert!(!mesh_emission(&m));
        m["node_graph"]["leaves"][0] = json!([7, 1, slots]);
        assert!(mesh_emission(&m));
        m["emission_sampling"] = json!("NONE");
        assert!(!mesh_emission(&m));
    }

    #[test]
    fn homogeneous_extinction_requires_position_independent_operands() {
        let mut graph = json!({"node_graph":{"ops":[["constant"],["vector"],["math"]]}});
        assert!(homogeneous(&graph));
        for name in ["generated", "image", "path", "noise", "occlusion"] {
            graph["node_graph"]["ops"][0][0] = json!(name);
            assert!(!homogeneous(&graph));
        }
        assert!(!homogeneous(&json!({})));
    }

    #[test]
    fn sparse_tails_stop_sorting_before_the_transport_limit() {
        assert_eq!(wave_stages(false, true, 8), 1);
        assert_eq!(wave_stages(true, false, 12), 13);
        for depth in 1..=12 {
            assert_eq!(wave_stages(true, true, depth), 1 + depth.min(2));
        }
        assert_eq!(wave_stages(true, false, 32), 13);
        assert_eq!(wave_stages(true, true, 32), 3);
    }

    #[test]
    fn wave_commands_bound_all_sample_lanes_even_on_the_last_band() {
        for (w, h, lanes) in [(23, 17, 1), (2560, 1081, 2), (1920, 1080, 4), (4096, 63, 3)] {
            for expensive in [false, true] {
                let rows = wave_rows(w, h, lanes, expensive);
                let budget = if expensive { 1 << 19 } else { 1 << 21 };
                assert!(rows * w * lanes <= budget);
                let covered = (0..h.div_ceil(rows)).flat_map(|band| band * rows..((band + 1) * rows).min(h));
                assert!(covered.eq(0..h));
            }
        }
        assert_eq!(wave_rows(1 << 19, 4, 1, true), 1);
        assert_eq!(wave_rows(320, 180, 1, true), 180);
    }

    #[test]
    fn lamp_specialization_requires_uniform_kind_and_complete_visibility() {
        let mut sun = [[0.; 4]; 6];
        sun[0][3] = 2.;
        sun[4][3] = 62.;
        let mut area = sun;
        area[0][3] = 0.;
        assert!(lamp_defines(&[]).contains("NB_FIXED_LAMP_COUNT 0u"));
        let single = lamp_defines(&[sun]);
        assert!(single.contains("NB_FIXED_LAMP_COUNT 1u"));
        assert!(single.contains("NB_FIXED_LAMP_KIND 2u"));
        assert!(single.contains("NB_FULL_SURFACE_LIGHTS"));
        assert!(!single.contains("NB_LAMP_POLICY"));
        let mut limited = sun;
        limited[4][3] += 64. + 128. * 3.;
        let encoded = lamp_defines(&[sun, limited]);
        assert!(encoded.contains("NB_LAMP_POLICY"));
        assert!(encoded.contains("NB_FULL_SURFACE_LIGHTS"));
        let many = lamp_defines(&[area, area]);
        assert!(!many.contains("NB_FIXED_LAMP_COUNT"));
        assert!(many.contains("NB_FIXED_LAMP_KIND 0u"));
        let mixed = lamp_defines(&[sun, area]);
        assert!(!mixed.contains("NB_FIXED_LAMP_KIND"));
        assert!(mixed.contains("NB_FULL_SURFACE_LIGHTS"));
        area[4][3] = 6.;
        assert!(lamp_defines(&[sun, area]).is_empty());
        area[0][3] = 1.5;
        assert!(!lamp_defines(&[area]).contains("NB_FIXED_LAMP_KIND"));
    }

    #[test]
    fn batching_respects_the_sampling_budget_and_working_set() {
        const HD: u32 = 2160 * 1080;
        assert_eq!(sample_group(HD, 32, Some(HD as usize * 64 * 5), false), 4);
        assert_eq!(sample_group(HD, 30, Some(HD as usize * 64 * 5), false), 2);
        assert_eq!(sample_group(HD, 31, Some(HD as usize * 64 * 5), false), 1);
        assert_eq!(sample_group(HD, 32, None, false), 1);
        assert_eq!(sample_group(HD, 1, None, true), 1);
        assert_eq!(sample_group(HD, 9, None, true), 3);
        assert_eq!(sample_group(3_000_000, 32, None, true), 2);
        assert_eq!(sample_group(10_000_000, 32, Some(650 << 20), false), 1);
        for n in 1..=128 {
            let lanes = sample_group(HD, n, None, true);
            assert!(n % lanes == 0 && lanes <= 4);
            assert!(u64::from(lanes * HD) * 440 <= 4 << 30);
        }
    }
    fn material(kind: u32) -> Value {
        let instance = [[0.; 4]; 11];
        let mut inputs = [0; 28];
        inputs[0] = 1;
        inputs[1] = 1;
        json!({"node_instance":instance, "node_transparent":true, "channels":[],
            "node_graph":{"version":2,
               "ops":[["constant",0,[],[[0,0,0,0]]],["constant",0,[],[[1,1,1,1]]],["path",1,[],[]],["weight",1,[1,2],[]]],
               "leaves":[[kind,0,inputs]]}})
    }

    #[test]
    fn variant_keeps_short_layouts_and_interprets_long_ones() {
        let mut m = material(6);
        let mut programs = Layouts::default();
        for v in [0.2, 0.7] {
            m["node_graph"]["ops"][1][3][0] = json!([v, v, v, 1]);
            let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
            p.rows[7][3] = 19.;
            programs.observe(&mut p);
            assert_eq!(p.rows[8][3], 1.);
            assert_eq!(p.rows[7][3], 19.);
        }
        assert_eq!(programs.bodies.len(), 1);
        assert_eq!(programs.source().matches("NB_UNROLLED").count(), 1);
        assert!(!programs.source().contains("0.7"));
        let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        p.rows[11][0] = 45.;
        programs.observe(&mut p);
        assert_eq!(p.rows[8][3], 0.);
        assert!(programs.source().contains("case 1u:"));
        assert!(programs.source().contains("default:break;"));
        assert!(!programs.source().contains("NB_UNROLLED"));
    }

    #[test]
    fn medium_dispatch_keeps_sparse_ids_and_shared_layouts() {
        let m = material(6);
        let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        let mut layouts = Layouts::default();
        layouts.observe(&mut p);
        assert_eq!(layouts.media, 0);
        assert!(layouts.medium_source().contains("node_eval"));
        assert_eq!(layouts.medium_source().matches("case ").count(), 0);
        // Simulate a second layout before the identical medium ops.
        p.rows[11][0] = 3.;
        layouts.observe(&mut p);
        p.medium = true;
        layouts.observe(&mut p);
        assert_eq!(p.rows[8][3], 2.);
        assert_eq!(layouts.media, 2);
        let src = layouts.medium_source();
        assert!(!src.contains("case 1u:"));
        assert!(src.contains("case 2u:"));
        assert_eq!(layouts.source().matches("case ").count(), 2);
        p.rows[11][0] = 4.;
        layouts.observe(&mut p);
        assert_eq!(layouts.medium_source().matches("case ").count(), 2);
        p.rows[11][0] = 45.;
        layouts.observe(&mut p);
        assert!(layouts.medium_source().contains("node_eval"));
        assert_eq!(layouts.medium_source().matches("case ").count(), 2);
    }

    #[test]
    fn specialize_only_live_shadow_inputs() {
        let mut m = material(6);
        m["node_graph"]["leaves"][0][2][0] = json!(3);
        let mut shaders = Shadows::default();
        let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        assert_eq!(shaders.add(&m, &mut p), 16);
        assert_eq!(p.rows[7][3], 1.);
        assert_eq!(shaders.bodies[0].matches("node_op(").count(), 3);
        m["node_graph"]["ops"][1][3][0] = json!([0.2, 0.5, 0.7, 1]);
        let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        shaders.add(&m, &mut p);
        assert_eq!(shaders.bodies.len(), 1);
        assert!(!shaders.source().contains("0.7"));
        let mut m = material(0);
        m["node_graph"]["leaves"][0][2][7] = json!(2);
        let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        assert_eq!(shaders.add(&m, &mut p), 16);
        assert!(!shaders.fallback);
        assert!(shaders.bodies[1].contains("1.f-saturate("));
        assert_eq!(shaders.bodies[1].matches("node_op(").count(), 2);
        assert_eq!(shaders.ray_dependent, (1 << 1) | (1 << 2));
    }

    #[test]
    fn oversized_principled_alpha_keeps_the_shadow_interpreter() {
        let mut m = material(0);
        let ops = m["node_graph"]["ops"].as_array_mut().unwrap();
        for input in 3..35 {
            ops.push(json!(["weight", 1, [1, input], []]));
        }
        m["node_graph"]["leaves"][0][2][7] = json!(35);
        let mut program = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        let mut shadows = Shadows::default();
        assert_eq!(shadows.add(&m, &mut program), 0);
        assert!(shadows.fallback);
        assert!(shadows.bodies.is_empty());
    }

    #[test]
    fn transparent_depth_needs_ordered_shadow_hits() {
        let mut m = material(6);
        m["node_graph"]["ops"][2][1] = json!(12);
        m["node_graph"]["leaves"][0][2][0] = json!(3);
        let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
        let mut shadows = Shadows::default();
        assert_eq!(shadows.add(&m, &mut p), 0);
        assert!(shadows.fallback);
    }

    #[test]
    fn shadow_specialization_tracks_only_relevant_visibility_tests() {
        for (mode, live, paired) in [
            (1, false, false),
            (1, true, true),
            (2, true, true),
            (5, true, true),
            (3, true, false),
        ] {
            let mut m = material(6);
            m["node_graph"]["ops"][2][1] = json!(mode);
            if live {
                m["node_graph"]["leaves"][0][2][0] = json!(3);
            }
            let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
            let mut shaders = Shadows::default();
            assert_eq!(shaders.add(&m, &mut p), 16);
            assert_eq!(shaders.ray_dependent, if paired { 2 } else { 0 });
            assert_eq!(shaders.source().contains("NB_RAY_SHADOWS 2u"), paired);
        }
    }

    #[test]
    fn one_varying_domain_keeps_the_medium_step_loop() {
        let mut shaders = Shadows::default();
        for (spatial, uniform) in [(false, true), (true, false), (false, false)] {
            let mut m = material(13);
            m["node_graph"]["leaves"][0][2][3] = json!(1);
            m["node_graph"]["ops"].as_array_mut().unwrap().truncate(2);
            if spatial {
                m["node_graph"]["ops"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!(["coord", 0, [], []]));
                m["node_graph"]["leaves"][0][2][1] = json!(2);
            }
            let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
            shaders.add(&m, &mut p);
            assert_eq!(shaders.source().contains("#define NB_HOMOGENEOUS_MEDIA 1"), uniform);
        }
    }

    #[test]
    fn only_constant_zero_density_can_skip_shadow_extinction() {
        let mut m = material(13);
        for i in [0, 1, 2] {
            m["node_graph"]["leaves"][0][2][3] = json!(i);
            let mut p = Program::read_instanced(Path::new("."), &m, &mut Atlas::default()).unwrap();
            let mut shaders = Shadows::default();
            assert_eq!(shaders.add(&m, &mut p), if i == 0 { 8 } else { 0 });
            assert_eq!(shaders.scattering, i != 0);
        }
    }

    #[test]
    fn depth_cutoff_belongs_to_an_extended_film() {
        for alpha in [0., 0.5, 1.] {
            assert_eq!(depth_pass(true, Some(alpha)).unwrap(), Some(alpha));
            assert!(depth_pass(false, Some(alpha)).is_err());
        }
        for alpha in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            assert!(depth_pass(true, Some(alpha)).is_err());
        }
        assert_eq!(depth_pass(false, None).unwrap(), None);
        assert_eq!(depth_pass(true, None).unwrap(), None);
    }

    #[test]
    fn delta_must_preserve_bindings_and_indices() {
        let m = material(0);
        let mut spec = Spec {
            environment: None,
            environment_bsdf_only: false,
            camera_passes: None,
            depth_alpha_threshold: None,
            pixel_filter: Default::default(),
            basis: "catmull_rom".into(),
            width: 16,
            height: 16,
            border: None,
            camera: [[0.; 4]; 10],
            lamps: vec![],
            lamp_ranges: vec![],
            light_tree: false,
            materials: vec![m.clone()],
            assets: vec![],
            stats: Counts {
                corners: 0,
                points: 0,
                strands: 0,
                placements: 0,
                extra: 0,
            },
        };
        let read = |s: Value| serde_json::from_str::<Delta>(&s.to_string());
        let mut edit = m.clone();
        edit["node_graph"]["ops"][1][3][0] = json!([0.3, 0.2, 0.5, 1]);
        read(json!({"materials":{"0":edit}})).unwrap().apply(&mut spec).unwrap();
        assert_eq!(spec.materials[0], edit);
        assert!(read(json!({"materials":{"1":edit}})).unwrap().apply(&mut spec).is_err());
        edit["node_attr"] = json!(3);
        assert!(read(json!({"materials":{"0":edit}})).unwrap().apply(&mut spec).is_err());
        assert!(read(json!({"assets":[]})).is_err());
        let loc = json!({"locations":{"0":[1,2,-3]}});
        assert!(read(loc.clone()).unwrap().apply(&mut spec).is_err());
        spec.stats.placements = 1;
        assert_eq!(read(loc).unwrap().apply(&mut spec).unwrap()[&0], [1., 2., -3.]);
    }

    #[test]
    fn last_segment_must_keep_emission_and_any_unknown() {
        let mut m = material(0);
        m["node_graph"]["leaves"][0][2][23] = json!(0);
        assert!(!may_emit(&m));
        m["node_graph"]["ops"][0][3][0][2] = json!(0.5);
        assert!(may_emit(&m));
        m["node_graph"]["ops"][0][3][0][2] = json!(0.);
        m["node_graph"]["leaves"][0][2][23] = json!(3);
        assert!(may_emit(&m));
        m["node_graph"]["leaves"][0][2][23] = json!(0);
        m["node_graph"]["leaves"][0][0] = json!(7);
        assert!(may_emit(&m));
    }

    #[test]
    fn shadow_proof_rejects_variable_null_weights() {
        let mut m = json!({"node_graph":{"ops":[["constant",0,[],[[1,1,1,1]]],["path",0,[],[]],["math",2,[1,0,0],[]],["weight",1,[0,2],[]]],
             "leaves":[[6,0,[3]],[14,0,[0]]]}});
        assert!(opaque_for_shadow(&m));
        m["node_graph"]["ops"][1][1] = json!(1);
        assert!(!opaque_for_shadow(&m));
        m["node_graph"]["ops"][1][1] = json!(0);
        m["node_graph"]["ops"][3][1] = json!(0);
        assert!(!opaque_for_shadow(&m));
    }
}
