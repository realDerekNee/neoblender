//! Experimental macOS 14+ path for assets that would be prohibitive as a Vec<PackedTri>.
//! A manifest describes shared assets in local space. Binary streams go straight
//! into shared Metal buffers; neither the CPU BVH nor an expanded mesh is built.
//! Only opaque Lambert shading, static instances, linear round hairs and a pinhole
//! camera are supported. See bench/huge for the complete file format.

use crate::metal_pt::{buf_with, system_default_device};
use neoblender_ir::{EvaluatedFrame, Scene, TriMesh};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
    ptr::NonNull,
    time::Instant,
};

type Obj<T> = Retained<ProtocolObject<T>>;
type Buffer = Obj<dyn MTLBuffer>;
type As = Obj<dyn MTLAccelerationStructure>;
type V = [f32; 3];
type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
struct Manifest {
    assets: Vec<Asset>,
    eye: V,
    up: Option<V>,
    target: V,
    lens: f32,
    sky: V,
    sun: V,
    energy: f32,
}

#[derive(Deserialize)]
struct Asset {
    verts: u32,
    faces: u32,
    size: u32,
    color: V,
    offsets: Vec<V>,
    #[serde(skip)]
    bases: Vec<[V; 3]>,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Geometry {
    color: [f32; 4],
    vertex: u32,
    index: u32,
    uv: u32,
    texture: u32,
    size: u32,
    pad: [u32; 3],
}

#[derive(Default, Copy, Clone)]
struct Layout {
    vertices: u32,
    indices: u32,
    uvs: u32,
    texels: u32,
    radii: u32,
}

fn add(a: u32, b: u32) -> Result<u32> {
    a.checked_add(b).ok_or("32-bit scene offset overflow".into())
}

impl Layout {
    fn append(&mut self, a: &Asset) -> Result<Geometry> {
        if a.verts == 0 || a.offsets.is_empty() || !finite(a.color) || a.offsets.iter().any(|&o| !finite(o)) {
            return Err("invalid geometry or translation".into());
        }
        let g = Geometry {
            color: vec4(a.color, 1.),
            vertex: self.vertices,
            index: self.indices,
            uv: self.uvs,
            texture: self.texels,
            size: a.size,
            pad: [u32::from(!a.bases.is_empty()), 0, 0],
        };
        self.vertices = add(self.vertices, a.verts)?;
        if a.faces == 0 {
            if a.verts % 2 != 0 || a.size != 0 {
                return Err("expected pairs of untextured curve controls".into());
            }
            self.indices = add(self.indices, a.verts / 2)?;
            self.radii = add(self.radii, a.verts)?;
        } else {
            self.indices = add(self.indices, a.faces.checked_mul(3).ok_or("triangle count overflow")?)?;
            if a.size != 0 {
                if !a.size.is_power_of_two() || a.size > 32768 {
                    return Err("expected power of two texture".into());
                }
                self.uvs = add(self.uvs, a.verts)?;
                self.texels = add(self.texels, a.size * a.size)?;
            }
        }
        Ok(g)
    }
}

fn finite(v: V) -> bool {
    v.into_iter().all(f32::is_finite)
}
fn vec4([x, y, z]: V, w: f32) -> [f32; 4] {
    [x, y, z, w]
}
fn cross([x, y, z]: V, [a, b, c]: V) -> V {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn unit(v: V) -> Result<V> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm < 1e-10 || !norm.is_finite() {
        return Err("invalid camera or light axis".into());
    }
    Ok(v.map(|x| x / norm))
}

#[repr(C)]
struct Params {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    sun: [f32; 4],
    sky: [f32; 4],
    frame: [u32; 4],
    batch: [u32; 4],
}

impl Params {
    fn new(s: &Manifest, w: u32, h: u32) -> Result<Self> {
        let d = unit(std::array::from_fn(|i| s.target[i] - s.eye[i]))?;
        let x = unit(cross(d, s.up.unwrap_or([0., 0., 1.])))?;
        let y = cross(x, d);
        if !(1.0..=5000.).contains(&s.lens) || !finite(s.sky) || !s.energy.is_finite() {
            return Err("invalid light or lens".into());
        }
        Ok(Self {
            eye: vec4(s.eye, 0.),
            forward: vec4(d.map(|v| v * s.lens / 36.), 0.),
            right: vec4(x, 0.),
            up: vec4(y, 0.),
            sun: vec4(unit(s.sun)?, s.energy / std::f32::consts::PI),
            sky: vec4(s.sky, 0.),
            frame: [w, h, 0, 0],
            batch: [0; 4],
        })
    }
}

const IDENTITY: [V; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
fn instance(mesh: u32, offset: V, [x, y, z]: [V; 3]) -> MTLAccelerationStructureInstanceDescriptor {
    let columns = [x, y, z, offset].map(|[x, y, z]| MTLPackedFloat3 { x, y, z });
    MTLAccelerationStructureInstanceDescriptor {
        transformationMatrix: MTLPackedFloat4x3 { columns },
        mask: 255,
        intersectionFunctionTableOffset: 0,
        options: MTLAccelerationStructureInstanceOptions::Opaque
            | MTLAccelerationStructureInstanceOptions::DisableTriangleCulling,
        accelerationStructureIndex: mesh,
    }
}

// Called exclusively on freshly allocated shared (zero-initialized) buffers,
// before descriptor creation or GPU use. Offsets are in elements, not bytes.
fn region(buffer: &mut Buffer, offset: u32, count: u32, stride: usize) -> Result<&mut [u8]> {
    let start = offset as usize * stride;
    let len = count as usize * stride;
    if start + len > buffer.length() {
        return Err("stream out of bounds".into());
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>().add(start), len) })
}

fn validate_positions(bytes: &[u8]) -> Result<()> {
    if bytes.par_chunks(1 << 20).any(|chunk| {
        chunk
            .chunks_exact(4)
            .any(|b| !f32::from_le_bytes(b.try_into().unwrap()).is_finite())
    }) {
        return Err("non-finite coordinate".into());
    }
    Ok(())
}

fn validate_indices(bytes: &[u8], n: u32) -> Result<()> {
    if bytes.par_chunks(1 << 20).any(|chunk| {
        chunk
            .chunks_exact(4)
            .any(|b| u32::from_le_bytes(b.try_into().unwrap()) >= n)
    }) {
        return Err("invalid local vertex index".into());
    }
    Ok(())
}

struct Streams {
    xyz: Buffer,
    idx: Buffer,
    uv: Buffer,
    atlas: Buffer,
    radius: Buffer,
}

impl Streams {
    fn read(&mut self, dir: &Path, key: usize, a: &Asset, g: &Geometry, radius: u32) -> Result<()> {
        let mut f = File::open(dir.join(format!("{key}.bin"))).map_err(|e| e.to_string())?;
        let mut load = |dst: &mut [u8]| f.read_exact(dst).map_err(|e| e.to_string());
        let p = region(&mut self.xyz, g.vertex, a.verts, 12)?;
        load(p)?;
        validate_positions(p)?;
        if a.faces == 0 {
            let widths = region(&mut self.radius, radius, a.verts, 4)?;
            load(widths)?;
            if widths.par_chunks(1 << 20).any(|chunk| {
                chunk.chunks_exact(4).any(|b| {
                    let r = f32::from_le_bytes(b.try_into().unwrap());
                    !r.is_finite() || r <= 0.
                })
            }) {
                return Err("invalid curve radius".into());
            }
            region(&mut self.idx, g.index, a.verts / 2, 4)?
                .par_chunks_mut(1 << 20)
                .enumerate()
                .for_each(|(chunk, bytes)| {
                    let first = (chunk << 18) as u32;
                    for (i, b) in bytes.chunks_exact_mut(4).enumerate() {
                        b.copy_from_slice(&(2 * (first + i as u32)).to_le_bytes());
                    }
                });
        } else {
            let idx = region(&mut self.idx, g.index, a.faces * 3, 4)?;
            load(idx)?;
            validate_indices(idx, a.verts)?;
        }
        if a.size > 0 {
            let uv = region(&mut self.uv, g.uv, a.verts, 8)?;
            load(uv)?;
            validate_positions(uv)?;
            let mut t = File::open(dir.join(format!("{key}.tga"))).map_err(|e| e.to_string())?;
            let mut hdr = [0; 18];
            t.read_exact(&mut hdr).map_err(|e| e.to_string())?;
            if hdr[..3] != [0, 0, 2]
                || hdr[16..] != [32, 8]
                || hdr[12..14] != (a.size as u16).to_le_bytes()
                || hdr[14..16] != hdr[12..14]
            {
                return Err("expected bottom-up BGRA8 TGA".into());
            }
            t.read_exact(region(&mut self.atlas, g.texture, a.size * a.size, 4)?)
                .map_err(|e| e.to_string())?;
        }
        if f.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("trailing geometry data".into());
        }
        Ok(())
    }

    fn descriptor(
        &self,
        a: &Asset,
        g: &Geometry,
        radius: u32,
    ) -> Retained<MTLPrimitiveAccelerationStructureDescriptor> {
        let geo: Retained<MTLAccelerationStructureGeometryDescriptor> = if a.faces == 0 {
            let curve = MTLAccelerationStructureCurveGeometryDescriptor::descriptor();
            curve.setCurveType(MTLCurveType::Round);
            curve.setCurveBasis(MTLCurveBasis::Linear);
            curve.setCurveEndCaps(MTLCurveEndCaps::Sphere);
            curve.setControlPointFormat(MTLAttributeFormat::Float3);
            curve.setRadiusFormat(MTLAttributeFormat::Float);
            curve.setIndexType(MTLIndexType::UInt32);
            // Layout checked when reading. One segment per two controls, no cross-strand joins.
            unsafe {
                curve.setSegmentControlPointCount(2);
                curve.setSegmentCount(a.verts as usize / 2);
                curve.setControlPointCount(a.verts as usize);
                curve.setControlPointBuffer(Some(&self.xyz));
                curve.setControlPointBufferOffset(g.vertex as usize * 12);
                curve.setControlPointStride(12);
                curve.setRadiusBuffer(Some(&self.radius));
                curve.setRadiusBufferOffset(radius as usize * 4);
                curve.setRadiusStride(4);
                curve.setIndexBuffer(Some(&self.idx));
                curve.setIndexBufferOffset(g.index as usize * 4);
            }
            Retained::into_super(curve)
        } else {
            let tri = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            tri.setVertexBuffer(Some(&self.xyz));
            tri.setVertexStride(12);
            tri.setIndexBuffer(Some(&self.idx));
            tri.setIndexType(MTLIndexType::UInt32);
            tri.setTriangleCount(a.faces as usize);
            unsafe {
                tri.setVertexBufferOffset(g.vertex as usize * 12);
                tri.setIndexBufferOffset(g.index as usize * 4);
            }
            Retained::into_super(tri)
        };
        geo.setOpaque(true);
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[geo])));
        desc
    }
}

fn ir_assets<'a>(scene: &'a Scene, frame: &EvaluatedFrame) -> Result<(Manifest, Vec<&'a TriMesh>)> {
    use neoblender_ir::{EnvPreset, LightKind, ProceduralTex};
    let [source] = scene.lights.as_slice() else {
        return Err("expected one sun".into());
    };
    let LightKind::Sun {
        direction,
        angle_deg: 0.,
    } = source.kind
    else {
        return Err("expected a sharp sun".into());
    };
    let env = &scene.environment;
    let camera = scene.cameras.first().cloned().unwrap_or_default();
    if source.color != [1.; 3]
        || env.preset != EnvPreset::Solid
        || env.hdri_path.is_some()
        || env.fog_density != 0.
        || env.camera_background.is_some()
        || env.camera_background_map.is_some()
        || env.raster_fog.is_some()
        || env.raster_lighting.is_some()
        || camera.dof_fstop.is_some()
    {
        return Err("expected a pinhole camera, solid world and white light".into());
    }
    let mut grouped = std::collections::BTreeMap::new();
    let mut assets: Vec<Asset> = Vec::new();
    let mut meshes = Vec::new();
    for o in scene.objects.values().filter(|o| o.visible) {
        if o.rig_attach.is_some() {
            return Err("rigs unsupported".into());
        }
        let world = frame.object_world.get(&o.id).ok_or("missing evaluated transform")?;
        let col = |i: usize| -> V { std::array::from_fn(|j| world.cols[i][j] as f32) };
        let axes = [col(0), col(1), col(2)];
        let det = cross(axes[0], axes[1])
            .into_iter()
            .zip(axes[2])
            .map(|(x, y)| x * y)
            .sum::<f32>();
        if !det.is_finite() || det == 0. {
            return Err("singular rotation or scale".into());
        }
        let key = (&o.mesh_id, &o.material_id);
        let k = match grouped.get(&key) {
            Some(&i) => i,
            None => {
                let m = scene.meshes.get(&o.mesh_id).ok_or("missing geometry")?;
                let a = scene.materials.get(&o.material_id).ok_or("missing material")?;
                if m.indices.is_empty()
                    || !m.skin_weights.is_empty()
                    || a.metallic != 0.
                    || a.transmission != 0.
                    || a.alpha != 1.
                    || a.clearcoat != 0.
                    || a.emission_strength != 0.
                    || a.maps.is_some()
                    || a.graph.is_some()
                    || a.procedural != ProceduralTex::None
                {
                    return Err("expected opaque untextured mesh".into());
                }
                let k = assets.len();
                grouped.insert(key, k);
                meshes.push(m);
                assets.push(Asset {
                    verts: u32::try_from(m.positions.len()).map_err(|_| "vertex count")?,
                    faces: u32::try_from(m.indices.len()).map_err(|_| "face count")?,
                    color: a.base_color,
                    offsets: Vec::new(),
                    bases: Vec::new(),
                    size: 0,
                });
                k
            }
        };
        assets[k].offsets.push(col(3));
        assets[k].bases.push(axes);
    }
    let manifest = Manifest {
        assets,
        eye: frame.camera_pos.map(|v| v as f32),
        target: frame.camera_target.map(|v| v as f32),
        up: Some(camera.up_at(frame.frame).map(|v| v as f32)),
        lens: (camera.lens_mm * 36. / camera.sensor_width_mm) as f32,
        sky: env.bg_color.map(|v| v * env.strength),
        sun: direction.map(|d| -d as f32),
        energy: source.energy,
    };
    Ok((manifest, meshes))
}

impl Streams {
    fn upload_mesh(&mut self, mesh: &TriMesh, a: &Asset, g: &Geometry) -> Result<()> {
        let xyz = region(&mut self.xyz, g.vertex, a.verts, 12)?;
        for (b, v) in xyz.chunks_exact_mut(4).zip(mesh.positions.iter().flatten()) {
            b.copy_from_slice(&(*v as f32).to_le_bytes());
        }
        validate_positions(xyz)?;
        let idx = region(&mut self.idx, g.index, a.faces * 3, 4)?;
        for (b, v) in idx.chunks_exact_mut(4).zip(mesh.indices.iter().flatten()) {
            b.copy_from_slice(&v.to_le_bytes());
        }
        validate_indices(idx, a.verts)
    }
}

pub struct Renderer {
    dev: Obj<dyn MTLDevice>,
    queue: Obj<dyn MTLCommandQueue>,
    pipeline: Obj<dyn MTLComputePipelineState>,
    streams: Streams,
    bottom: Vec<As>,
    top: As,
    params: Params,
    meshes: Buffer,
    instances: Buffer,
    output: Buffer,
    filter: Obj<dyn MTLComputePipelineState>,
    guides: Buffer,
    pub build_interval: [f64; 2],
    pub build_ms: f64,
    pub peak_metal: usize,
    pub precompiled: bool,
    pub trace_ms: f64,
}

fn complete(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<[f64; 2]> {
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        return Err(format!("huge Metal command failed: {:?}", cb.error()));
    }
    Ok([cb.GPUStartTime(), cb.GPUEndTime()])
}

impl Renderer {
    pub fn load(dir: &Path, w: u32, h: u32) -> Result<Self> {
        let scene: Manifest = serde_json::from_reader(BufReader::new(
            File::open(dir.join("scene.json")).map_err(|e| e.to_string())?,
        ))
        .map_err(|e| e.to_string())?;
        autoreleasepool(|_| Self::prepare(scene, w, h, |b, k, a, g, r| b.read(dir, k, a, g, r)))
    }

    /// Flat, diffuse base-color preview of static IR geometry. One BLAS per
    /// mesh/material pair, with arbitrary nonsingular affine placements. This
    /// intentionally does not approximate Principled glossy lobes or smooth normals.
    pub fn diffuse_preview(scene: &Scene, frame: &EvaluatedFrame, w: u32, h: u32) -> Result<Self> {
        let (desc, meshes) = ir_assets(scene, frame)?;
        autoreleasepool(|_| Self::prepare(desc, w, h, |b, k, a, g, _| b.upload_mesh(meshes[k], a, g)))
    }

    fn prepare(
        scene: Manifest,
        w: u32,
        h: u32,
        upload: impl Fn(&mut Streams, usize, &Asset, &Geometry, u32) -> Result<()>,
    ) -> Result<Self> {
        let pixels = w
            .checked_mul(h)
            .filter(|n| (1..=64_000_000).contains(n))
            .ok_or("invalid image size")?;
        let params = Params::new(&scene, w, h)?;
        let dev = system_default_device().ok_or("Metal device required")?;
        if !dev.supportsRaytracing() {
            return Err("hardware ray tracing unavailable".into());
        }
        let queue = dev.newCommandQueue().ok_or("Metal queue unavailable")?;
        const AIR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/huge.metallib"));
        let binary = (!AIR.is_empty())
            .then(|| {
                dev.newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(AIR))
                    .ok()
            })
            .flatten();
        let precompiled = binary.is_some();
        let lib = match binary {
            Some(library) => library,
            None => dev
                .newLibraryWithSource_options_error(&NSString::from_str(include_str!("huge.metal")), None)
                .map_err(|e| e.localizedDescription().to_string())?,
        };
        let kernel = lib
            .newFunctionWithName(&NSString::from_str("huge_trace"))
            .ok_or("huge_trace missing")?;
        let pipeline = dev
            .newComputePipelineStateWithFunction_error(&kernel)
            .map_err(|e| e.localizedDescription().to_string())?;
        let filter = dev
            .newComputePipelineStateWithFunction_error(
                &*lib
                    .newFunctionWithName(&NSString::from_str("reconstruct"))
                    .ok_or("reconstruct missing")?,
            )
            .map_err(|e| e.localizedDescription().to_string())?;
        if scene.assets.is_empty() || scene.assets.len() > 65535 {
            return Err("invalid asset count".into());
        }
        let mut layout = Layout::default();
        let mut metadata = Vec::new();
        let mut offsets = Vec::new();
        let mut placements = Vec::new();
        for (k, a) in scene.assets.iter().enumerate() {
            offsets.push(layout.radii);
            metadata.push(layout.append(a)?);
            placements.extend(
                a.offsets
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| instance(k as u32, p, a.bases.get(i).copied().unwrap_or(IDENTITY))),
            );
        }
        if placements.len() > 0xffffff {
            return Err("too many instances".into());
        }
        let alloc = |count: u32, stride: usize| {
            dev.newBufferWithLength_options((count as usize * stride).max(16), MTLResourceOptions::StorageModeShared)
                .ok_or("shared buffer allocation failed")
        };
        let mut streams = Streams {
            xyz: alloc(layout.vertices, 12)?,
            idx: alloc(layout.indices, 4)?,
            uv: alloc(layout.uvs, 8)?,
            atlas: alloc(layout.texels, 4)?,
            radius: alloc(layout.radii, 4)?,
        };
        for (k, a) in scene.assets.iter().enumerate() {
            upload(&mut streams, k, a, &metadata[k], offsets[k])?;
        }
        let meshes = buf_with(&dev, &metadata).ok_or("geometry metadata")?;
        let instances = buf_with(&dev, &placements).ok_or("instance data")?;
        let output = alloc(pixels, 16)?;
        let guides = alloc(1, 64)?;
        let start = Instant::now();
        let cb = queue.commandBuffer().ok_or("build buffer")?;
        let ae = cb.accelerationStructureCommandEncoder().ok_or("build encoder")?;
        let build = |ae: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
                     d: &MTLAccelerationStructureDescriptor|
         -> Result<As> {
            let sizes = dev.accelerationStructureSizesWithDescriptor(d);
            let accel = dev
                .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                .ok_or("AS allocation")?;
            let tmp = dev
                .newBufferWithLength_options(
                    sizes.buildScratchBufferSize.max(16),
                    MTLResourceOptions::StorageModePrivate,
                )
                .ok_or("AS scratch")?;
            ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, d, &tmp, 0);
            Ok(accel)
        };
        let mut bottom = Vec::new();
        for (k, a) in scene.assets.iter().enumerate() {
            let desc = streams.descriptor(a, &metadata[k], offsets[k]);
            if a.faces != 0 {
                desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
            }
            bottom.push(build(&ae, &desc)?);
        }
        let top_desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        top_desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&bottom)));
        top_desc.setInstanceDescriptorBuffer(Some(&instances));
        top_desc.setInstanceCount(placements.len());
        top_desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
        ae.endEncoding();
        // A distinct encoder orders TLAS consumption after all its BLAS writes.
        let second = cb.accelerationStructureCommandEncoder().ok_or("TLAS encoder")?;
        let top = build(&second, &top_desc)?;
        second.endEncoding();
        let peak_metal = dev.currentAllocatedSize();
        let build_interval = complete(&cb)?;
        let peak_metal = peak_metal.max(dev.currentAllocatedSize());
        let build_ms = start.elapsed().as_secs_f64() * 1000.;
        Ok(Self {
            dev,
            queue,
            pipeline,
            streams,
            bottom,
            top,
            params,
            meshes,
            instances,
            output,
            filter,
            guides,
            build_interval,
            build_ms,
            peak_metal,
            precompiled,
            trace_ms: 0.,
        })
    }

    /// Path trace and return linear RGB. Includes submission, waits,
    /// readback and sample normalization. No denoising, reuse or tone mapping.
    pub fn render(&mut self, spp: u32, seed: u32) -> Result<Vec<[f32; 3]>> {
        self.trace(spp, seed, false)
    }

    /// Split-sample estimator for dense hair. Up to spp primary and two
    /// indirect samples per pixel, with early stopping on flat, non-curve
    /// regions and spatial reconstruction. Biased. Use render() for references.
    pub fn render_filtered(&mut self, spp: u32, seed: u32) -> Result<Vec<[f32; 3]>> {
        if !(4..=64).contains(&spp) {
            return Err("filtered requires 4..64 samples".into());
        }
        let [w, h, ..] = self.params.frame;
        let size = (w * h) as usize * 64;
        if self.guides.length() < size {
            self.guides = self
                .dev
                .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
                .ok_or("guide buffer")?;
        }
        self.trace(spp, seed, true)
    }

    fn trace(&mut self, spp: u32, seed: u32, split: bool) -> Result<Vec<[f32; 3]>> {
        if !(1..=65536).contains(&spp) {
            return Err("invalid samples".into());
        }
        let [w, h, ..] = self.params.frame;
        self.params.frame = [w, h, seed, spp];
        let budget = if split { 8_000_000 } else { 4_000_000 };
        let step = (budget / (w * h)).clamp(1, 16);
        self.trace_ms = 0.;
        for first in (0..spp).step_by(step as usize) {
            self.params.batch = [first, step.min(spp - first), split as u32, 0];
            let interval = autoreleasepool(|_| self.dispatch())?;
            self.trace_ms += (interval[1] - interval[0]) * 1000.;
            self.peak_metal = self.peak_metal.max(self.dev.currentAllocatedSize());
        }
        // Every dispatch has completed. Shared output holds one float4 per pixel.
        let pixels =
            unsafe { std::slice::from_raw_parts(self.output.contents().as_ptr().cast::<[f32; 4]>(), (w * h) as usize) };
        let inv = 1. / spp as f32;
        Ok(pixels.iter().map(|p| [p[0] * inv, p[1] * inv, p[2] * inv]).collect())
    }

    fn dispatch(&self) -> Result<[f64; 2]> {
        let cb = self.queue.commandBuffer().ok_or("render buffer")?;
        let enc = cb.computeCommandEncoder().ok_or("render encoder")?;
        enc.setComputePipelineState(&self.pipeline);
        for b in &self.bottom {
            enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read);
        }
        enc.useResource_usage(ProtocolObject::from_ref(&*self.streams.radius), MTLResourceUsage::Read);
        // Bound buffers outlive the encoder and are kept alive through completion.
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&self.top), 0);
            enc.setBytes_length_atIndex(NonNull::from(&self.params).cast(), std::mem::size_of::<Params>(), 1);
            for (i, b) in [
                &self.meshes,
                &self.instances,
                &self.streams.xyz,
                &self.streams.idx,
                &self.streams.uv,
                &self.streams.atlas,
                &self.output,
                &self.guides,
            ]
            .into_iter()
            .enumerate()
            {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 2);
            }
        }
        let [w, h, ..] = self.params.frame;
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: w as usize,
                height: h as usize,
                depth: 1,
            },
            MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        );
        enc.endEncoding();
        let [first, n, split, _] = self.params.batch;
        if split != 0 && first + n == self.params.frame[3] {
            let filter = cb.computeCommandEncoder().ok_or("filter encoder")?;
            filter.setComputePipelineState(&self.filter);
            unsafe {
                filter.setBytes_length_atIndex(NonNull::from(&self.params).cast(), std::mem::size_of::<Params>(), 0);
                filter.setBuffer_offset_atIndex(Some(&self.guides), 0, 1);
                filter.setBuffer_offset_atIndex(Some(&self.output), 0, 2);
            }
            filter.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: w as usize,
                    height: h as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            filter.endEncoding();
        }
        complete(&cb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn asset(verts: u32, faces: u32, size: u32) -> Asset {
        Asset {
            verts,
            faces,
            size,
            bases: vec![],
            color: [1.; 3],
            offsets: vec![[0.; 3]],
        }
    }
    #[test]
    fn shader_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<Geometry>(), 48);
        assert_eq!(offset_of!(Geometry, vertex), 16);
        assert_eq!(size_of::<Params>(), 128);
        assert_eq!(size_of::<MTLAccelerationStructureInstanceDescriptor>(), 64);
        let inst = instance(9, [1., 3., 7.], IDENTITY);
        assert_eq!(inst.transformationMatrix.columns[3].z, 7.);
        assert_eq!(inst.accelerationStructureIndex, 9);
    }
    #[test]
    fn array_costs_one_mesh_and_one_descriptor_per_copy() {
        let mut layout = Layout::default();
        let mut building = asset(50_000, 100_000, 0);
        building.offsets = vec![[0.; 3]; 64_000];
        layout.append(&building).unwrap();
        assert_eq!(layout.vertices, 50_000);
        assert_eq!(layout.indices, 300_000);
        assert_eq!(layout.radii, 0);
    }
    #[test]
    fn mixed_units_and_large_atlas() {
        let mut layout = Layout::default();
        layout.append(&asset(20_000_000, 0, 0)).unwrap();
        assert_eq!(layout.radii, 20_000_000);
        for i in 0..12 {
            let g = layout.append(&asset(12, 4, 8192)).unwrap();
            assert_eq!(g.texture, i * 8192 * 8192);
            assert_eq!(g.vertex, 20_000_000 + i * 12);
            assert_eq!(g.uv, i * 12);
            assert_eq!(g.index, 10_000_000 + i * 12);
        }
        assert_eq!(layout.texels as usize * 4, 3 << 30);
    }
    #[test]
    fn validation_covers_partial_last_chunk() {
        let mut bytes = vec![0; (1 << 20) + 4];
        assert!(validate_indices(&bytes, 2).is_ok());
        bytes[1 << 20..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(validate_positions(&bytes).is_err());
        assert!(validate_indices(&bytes, 2).is_err());
    }

    #[test]
    fn bad_inputs_never_reach_as_builder() {
        for bad in [asset(3, 0, 0), asset(4, 0, 4), asset(4, 2, 17), asset(3, u32::MAX, 0)] {
            assert!(Layout::default().append(&bad).is_err());
        }
        assert!(validate_indices(&3u32.to_le_bytes(), 3).is_err());
        assert!(validate_positions(&f32::NAN.to_le_bytes()).is_err());
        assert!(unit([0.; 3]).is_err());
    }
    fn translated_scene() -> (Scene, EvaluatedFrame) {
        use neoblender_ir::{EnvPreset, Light, LightKind, Mat4, SceneObject, Transform, Vec3};
        let mut scene = Scene::new();
        scene.environment.preset = EnvPreset::Solid;
        scene.environment.bg_color = [0.; 3];
        scene.lights.push(Light {
            id: "key".into(),
            kind: LightKind::Sun {
                direction: [0., 1., 0.],
                angle_deg: 0.,
            },
            energy: 3.,
            color: [1.; 3],
        });
        scene.meshes.insert(
            "plate".into(),
            TriMesh::new(vec![[-0.5, 0., -0.5], [0.5, 0., -0.5], [0., 0., 0.5]], vec![[0, 1, 2]]),
        );
        let mut frame = EvaluatedFrame {
            camera_pos: [0., -4., 0.],
            camera_target: [0.; 3],
            ..Default::default()
        };
        for (key, x) in [("a", -0.65), ("b", 0.65)] {
            scene.objects.insert(
                key.into(),
                SceneObject {
                    id: key.into(),
                    mesh_id: "plate".into(),
                    material_id: "studio_clay".into(),
                    transform: Transform::IDENTITY,
                    parent: None,
                    rig_attach: None,
                    collection: "main".into(),
                    tags: vec![],
                    visible: true,
                },
            );
            frame
                .object_world
                .insert(key.into(), Mat4::from_translation(Vec3::new(x, 0., 0.)));
        }
        (scene, frame)
    }

    #[test]
    fn evaluated_instances_share_storage_and_reject_incompatible_materials() {
        let (mut scene, frame) = translated_scene();
        let (manifest, meshes) = ir_assets(&scene, &frame).unwrap();
        assert_eq!(meshes.len(), 1);
        assert_eq!(manifest.assets[0].offsets, vec![[-0.65, 0., 0.], [0.65, 0., 0.]]);
        scene.materials.get_mut("studio_clay").unwrap().metallic = 1.;
        assert!(ir_assets(&scene, &frame).is_err());
    }

    #[test]
    #[ignore = "requires Metal RT and the shared GPU lease"]
    fn real_instances_and_render_reset() {
        let (s, mut f) = translated_scene();
        f.object_world.get_mut("b").unwrap().cols[0][1] = 0.5;
        let mut r = Renderer::diffuse_preview(&s, &f, 128, 64).unwrap();
        assert_eq!(r.bottom.len(), 1);
        let first = r.render(8, 19).unwrap();
        let second = r.render_filtered(8, 19).unwrap();
        for samples in [&first, &second] {
            let at = |x: usize| samples[32 * 128 + x][0];
            assert_eq!(at(64), 0.);
            assert!(at(35) > 0.6 && at(93) > 0.5 && at(35) > at(93));
        }
        assert_eq!(first, r.render(8, 19).unwrap());
        assert!(r.render_filtered(3, 11).is_err());
        assert!(r.render_filtered(65, 11).is_err());
        // The early pilot and both indirect samples must survive a batch
        // boundary. Central plate pixels see a constant, unoccluded sun.
        for spp in [9, 17, 32] {
            let hot = r.render_filtered(spp, 19).unwrap();
            assert!((first[32 * 128 + 35][0] - hot[32 * 128 + 35][0]).abs() < 1e-5);
        }
    }
}
