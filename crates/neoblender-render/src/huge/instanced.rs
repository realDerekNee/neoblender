//! Native two-level rendering of evaluated material programs. All images, geometry
//! and hair come from the render dependency graph. No access to reference films.
use super::*;
use crate::material_nodes::{Atlas, Program};
use serde_json::{json, Value};
use std::io::Write;

#[derive(Deserialize)]
struct Spec {
    basis: String,
    width: u32,
    height: u32,
    camera: [[f32; 4]; 10],
    lamps: Vec<[[f32; 4]; 6]>,
    materials: Vec<Value>,
    assets: Vec<Shape>,
    stats: Counts,
}
#[derive(Deserialize)]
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

fn read_stream(d: &Device, dir: &Path, name: &str, count: u32, stride: u32) -> Result<Buffer> {
    let n = count as usize * stride as usize;
    let mut file = File::open(dir.join(name)).map_err(|e| e.to_string())?;
    if n > 3 << 30 || file.metadata().map_err(|e| e.to_string())?.len() != n as u64 {
        return Err(format!("invalid stream {name}"));
    }
    let mut b = d
        .newBufferWithLength_options(n.max(16), MTLResourceOptions::StorageModeShared)
        .ok_or("stream allocation")?;
    let bytes = region(&mut b, 0, count, stride as usize)?;
    file.read_exact(bytes).map_err(|e| e.to_string())?;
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

pub fn render(dir: &Path, spp: u32, seed: u32, runs: u32, tag: &str) -> Result<Value> {
    if !(1..=4096).contains(&spp)
        || !(1..=8).contains(&runs)
        || tag.is_empty()
        || !tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return Err("invalid render request".into());
    }
    autoreleasepool(|_| render_inner(dir, spp, seed, runs, tag))
}
fn render_inner(dir: &Path, spp: u32, seed: u32, runs: u32, tag: &str) -> Result<Value> {
    let start = Instant::now();
    let spec: Spec = serde_json::from_reader(BufReader::new(
        File::open(dir.join("native.json")).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    let dev = system_default_device().ok_or("Metal required")?;
    let d = &*dev;
    let queue = d.newCommandQueue().ok_or("queue")?;
    let (w, h) = (spec.width, spec.height);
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
    let source = format!(
        "#define NB_PROJECT_REGS {registers}\n#define NB_INSTANCED 1\n#define NB_NODES 1\n#define NB_REF {}\n{}",
        u8::from(crate::pathtracer::physics_reference()),
        include_str!("../metal_pt.metal")
            .replace("// NB_NODE_LIBRARY", include_str!("../material_nodes.metal"))
            .replace("// NB_INSTANCED_LIBRARY", include_str!("instanced.metal"))
    );
    let lib = d
        .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let kernel = lib
        .newFunctionWithName(&NSString::from_str("trace_instanced"))
        .ok_or("entry")?;
    let pso = d
        .newComputePipelineStateWithFunction_error(&kernel)
        .map_err(|e| e.localizedDescription().to_string())?;
    eprintln!("Pipeline {} ms", start.elapsed().as_millis());
    let stream = |name, count, stride| read_stream(d, dir, name, count, stride);
    let corners = stream("corners.bin", c.corners, 32)?;
    let points = stream("points.bin", c.points, 16)?;
    let roots = stream("roots.bin", c.strands, 32)?;
    let arcs = stream("arcs.bin", c.points, 4)?;
    let channels = stream("channels.bin", c.extra, 16)?;
    let mut placements = stream("instances.bin", c.placements, 64)?;
    let mut descriptors = Vec::new();
    for item in region(&mut placements, 0, c.placements, 64)?.chunks_exact(64) {
        let f = |i: usize| f32::from_le_bytes(item[i * 4..i * 4 + 4].try_into().unwrap());
        let v = |i| [f(i), f(i + 1), f(i + 2)];
        if !(0.0..spec.assets.len() as f32).contains(&f(12)) || f(12).fract() != 0. || !(0.0..64.).contains(&f(13)) {
            return Err("bad instanced geometry index".into());
        }
        let mut inst = instance(f(12) as u32, v(9), [v(0), v(3), v(6)]);
        inst.mask = f(13) as u32;
        descriptors.push(inst);
    }
    let instances = buf_with(d, &descriptors).ok_or("instances")?;
    drop(descriptors);
    let mut atlas = Atlas::default();
    let mut code = Vec::new();
    let mut offsets = Vec::new();
    let mut max_regs = 0;
    for m in &spec.materials {
        let program = Program::read_instanced(dir, m, &mut atlas).map_err(|e| format!("{}: {e}", m["name"]))?;
        let n = code.len();
        max_regs = max_regs.max(program.rows[11][0] as u32);
        if program.queries {
            return Err("AO/bevel node query on instanced geometry not supported".into());
        }
        offsets.push((
            n,
            u32::from(program.medium) * 2
                + u32::from(program.transparent)
                + 4 * u32::from(program.transparent && opaque_for_shadow(m)),
            program.rows[11][3] as u32,
        ));
        code.extend(program.rows);
        code.resize(code.len().next_multiple_of(256), [0.; 4]);
        if code.len() >= 1 << 26 {
            return Err("program offset".into());
        }
    }
    for &(i, _, _) in &offsets {
        code[i + 7][2] = (code.len() - i) as f32;
    }
    let bytes = (code.len() + atlas.rows.len()) * 16;
    let mut program_buffer = d
        .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
        .ok_or("program and atlas")?;
    let row_bytes = |rows: &[[f32; 4]]| rows.len() * 16;
    let target = region(&mut program_buffer, 0, (bytes / 16) as u32, 16)?;
    let mut pos = 0;
    for src in [&code, &atlas.rows] {
        // Plain float4 rows, including packed RGBA8 bit patterns, to shared Metal memory.
        let len = row_bytes(src);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), target.as_mut_ptr().add(pos), len);
        }
        pos += len;
    }
    drop(atlas);
    drop(code);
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
        meta.push([
            s.base,
            s.count,
            s.stride,
            s.channel,
            offset as u32,
            flags,
            index.len() as u32,
            u32::from(spec.materials[s.mat]["channels"][0][0] == "uv"),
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
    let tables = buf_with(d, &crate::metal_pt::shading_tables()).ok_or("BSDF tables")?;
    let net: Vec<u32> = crate::sampler::SOBOL_BYTES
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect();
    let sobol = buf_with(d, &net).ok_or("Sobol tables")?;
    let mut lights = spec.lamps;
    let nlights = lights.len() as u32;
    if lights.is_empty() {
        lights.push([[0.; 4]; 6]);
    }
    let lamps = buf_with(d, &lights).ok_or("lamps")?;
    let cam = buf_with(d, &spec.camera).ok_or("camera")?;
    let output_size = (w * h) as usize * 48;
    let film = d
        .newBufferWithLength_options(output_size, MTLResourceOptions::StorageModeShared)
        .ok_or("film")?;
    let mut peak = d.currentAllocatedSize();
    eprintln!("Ready for build {:.1} MiB", peak as f64 / 1048576.);
    let prep = start.elapsed().as_secs_f64() * 1e3;
    let mut intervals = vec![];
    let mut blas = vec![];
    // Bound transient memory. Independent bottom-level builds share an encoder
    // but never overlap their scratch buffers.
    let mut batch = Vec::new();
    let mut transient = 0;
    let mut submit = |batch: &mut Vec<(Retained<MTLPrimitiveAccelerationStructureDescriptor>, usize, usize)>,
                      blas: &mut Vec<As>,
                      peak: &mut usize|
     -> Result<()> {
        autoreleasepool(|_| {
            let cb = queue.commandBuffer().ok_or("BLAS command")?;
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
    for (s, g) in spec.assets.iter().zip(&meta) {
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
                curve.setIndexBufferOffset(g[6] as usize * 4);
            }
            Retained::into_super(curve)
        };
        geo.setOpaque(true);
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[geo])));
        desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
        let sizes = d.accelerationStructureSizesWithDescriptor(&desc);
        transient += sizes.buildScratchBufferSize;
        batch.push((desc, sizes.accelerationStructureSize, sizes.buildScratchBufferSize));
        if transient > 384 << 20 || batch.len() >= 64 {
            submit(&mut batch, &mut blas, &mut peak)?;
            transient = 0;
        }
    }
    if !batch.is_empty() {
        submit(&mut batch, &mut blas, &mut peak)?;
    }
    let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
    desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&blas)));
    desc.setInstanceDescriptorBuffer(Some(&instances));
    desc.setInstanceCount(c.placements as usize);
    desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
    let sizes = d.accelerationStructureSizesWithDescriptor(&desc);
    let top = d
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
        .ok_or("TLAS")?;
    let cb = queue.commandBuffer().ok_or("TLAS command")?;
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
    let ready = start.elapsed().as_secs_f64() * 1e3;
    eprintln!("BVH complete at {ready:.1} ms");
    let mut times = vec![];
    let mut gpu = vec![];
    let mut handoff = vec![];
    for i in 0..runs {
        let begin = Instant::now();
        let mut busy = 0.;
        for sample in 0..spp {
            busy += autoreleasepool(|_| -> Result<f64> {
                let cb = queue.commandBuffer().ok_or("frame")?;
                let enc = cb.computeCommandEncoder().ok_or("encode")?;
                enc.setComputePipelineState(&pso);
                for b in &blas {
                    enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read);
                }
                let params = [w, h, sample, spp, seed, nlights, 0, 0];
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(&top), 0);
                    enc.setBytes_length_atIndex(NonNull::from(&params).cast(), 32, 1);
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
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: w as usize,
                        height: h as usize,
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 4,
                        depth: 1,
                    },
                );
                enc.endEncoding();
                peak = peak.max(d.currentAllocatedSize());
                let span = complete(&cb)?;
                Ok((span[1] - span[0]) * 1000.)
            })?;
            if sample == 0 || sample % 8 == 7 {
                eprintln!("sample {sample} GPU {busy:.1} ms");
            }
        }
        times.push(begin.elapsed().as_secs_f64() * 1e3);
        gpu.push(busy);
        let write_start = Instant::now();
        let pixels = unsafe { std::slice::from_raw_parts(film.contents().as_ptr().cast::<u8>(), output_size) };
        validate_positions(pixels)?;
        File::create(dir.join(format!("{tag}-{i}.film")))
            .and_then(|mut f| f.write_all(pixels))
            .map_err(|e| e.to_string())?;
        handoff.push(write_start.elapsed().as_secs_f64() * 1e3);
    }
    Ok(
        json!({"handoff_ms":handoff,"spp":spp,"seed":seed,"width":w,"height":h,"prep_ms":prep,"load_ms":ready,"intervals":intervals,"ms":times,"trace_ms":gpu,"metal":peak,"max_registers":max_regs}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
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
