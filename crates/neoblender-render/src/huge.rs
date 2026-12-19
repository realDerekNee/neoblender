//! Experimental macOS 14+ path for assets that would be prohibitive as a Vec<PackedTri>.
//! A manifest describes shared assets in local space. Binary streams go straight
//! into shared Metal buffers; neither the CPU BVH nor an expanded mesh is built.
//! Static instances, linear round hairs and a pinhole camera. See bench/huge
//! for supported closures and the packed benchmark format.

pub mod instanced;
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
#[serde(deny_unknown_fields)]
struct Manifest {
    assets: Vec<Asset>,
    eye: V,
    up: Option<V>,
    target: V,
    lens: f32,
    sky: V,
    sun: V,
    energy: f32,
    limits: Option<[u32; 2]>,
    near: Option<f32>,
    #[serde(default)]
    orient_curves: bool,
    #[serde(default)]
    lamps: Vec<Lamp>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lamp {
    position: V,
    color: V,
    power: f32,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "lowercase")]
enum Kind {
    #[default]
    Diffuse,
    Mirror,
    Glass,
    Burley,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Shading {
    kind: Kind,
    emission: V,
    radius: V,
    ior: f32,
    veins: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Closure {
    emission: [f32; 4],
    radius: [f32; 4],
    kind: u32,
    veins: u32,
    pad: [u32; 2],
}
impl Shading {
    fn pack(&self) -> Result<Closure> {
        let kind = match self.kind {
            Kind::Diffuse => 0,
            Kind::Mirror => 1,
            Kind::Glass if (1.0..=4.).contains(&self.ior) => 2,
            Kind::Burley if self.radius.iter().all(|r| (1e-4..=10.).contains(r)) => 3,
            _ => return Err("invalid glass IOR or BSSRDF radius".into()),
        };
        if !finite(self.emission) || self.emission.iter().any(|&e| e < 0.) {
            return Err("invalid radiance".into());
        }
        Ok(Closure {
            emission: vec4(self.emission, self.ior),
            radius: vec4(self.radius.map(|v| v / (4. * std::f32::consts::PI)), 0.),
            kind,
            veins: self.veins as u32,
            pad: [0; 2],
        })
    }
}

// The flat wire format predates material graphs. A flattened Shading used to
// silently discard e.g. glass roughness, turning it into a perfect interface.
// Decode the entire record strictly before allocating any device resources.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DiskAsset {
    verts: u32,
    faces: u32,
    size: u32,
    color: V,
    offsets: Vec<V>,
    #[serde(default)]
    bundles: Vec<u32>,
    #[serde(default)]
    kind: Kind,
    #[serde(default)]
    emission: V,
    #[serde(default)]
    radius: V,
    #[serde(default)]
    ior: f32,
    #[serde(default)]
    veins: bool,
}

#[derive(Deserialize)]
#[serde(from = "DiskAsset")]
struct Asset {
    verts: u32,
    faces: u32,
    size: u32,
    color: V,
    offsets: Vec<V>,
    shading: Shading,
    bundles: Vec<u32>,
    bases: Vec<[V; 3]>,
}

impl From<DiskAsset> for Asset {
    fn from(input: DiskAsset) -> Self {
        Self {
            verts: input.verts,
            faces: input.faces,
            size: input.size,
            color: input.color,
            offsets: input.offsets,
            bundles: input.bundles,
            shading: Shading {
                kind: input.kind,
                emission: input.emission,
                radius: input.radius,
                ior: input.ior,
                veins: input.veins,
            },
            bases: Vec::new(),
        }
    }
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
    affine: u32,
    radii: u32,
    material: u32,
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
        if !a.bundles.is_empty()
            && (a.faces != 0
                || a.bundles.len() > 65535
                || a.bundles.contains(&0)
                || a.bundles.iter().map(|&n| u64::from(n)).sum::<u64>() * 2 != u64::from(a.verts))
        {
            return Err("invalid curve bundle lengths".into());
        }
        let g = Geometry {
            color: vec4(a.color, 1.),
            vertex: self.vertices,
            index: self.indices,
            uv: self.uvs,
            texture: self.texels,
            size: a.size,
            affine: u32::from(!a.bases.is_empty()),
            radii: 0,
            material: 0,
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
    limits: [u32; 4],
    lo: [f32; 4],
    hi: [f32; 4],
    stage: [f32; 4],
}

impl Params {
    fn new(s: &Manifest, w: u32, h: u32) -> Result<Self> {
        let d = unit(std::array::from_fn(|i| s.target[i] - s.eye[i]))?;
        let x = unit(cross(d, s.up.unwrap_or([0., 0., 1.])))?;
        let y = cross(x, d);
        if !(1.0..=5000.).contains(&s.lens)
            || !finite(s.sky)
            || !s.energy.is_finite()
            || s.energy < 0.
            || s.sky.iter().any(|&c| c < 0.)
        {
            return Err("invalid light or lens".into());
        }
        let [total, diffuse] = s.limits.unwrap_or([1, 1]);
        let near = s.near.unwrap_or(0.1);
        if !(0.0..10000.).contains(&near) {
            return Err("invalid clipping distance".into());
        }
        if total > 32 || diffuse > total || s.lamps.len() > 512 {
            return Err("unsupported path or lamp budget".into());
        }
        Ok(Self {
            eye: vec4(s.eye, near),
            forward: vec4(d.map(|v| v * s.lens / 36.), s.lens / 36.),
            right: vec4(x, 0.),
            up: vec4(y, 0.),
            sun: vec4(unit(s.sun)?, s.energy / std::f32::consts::PI),
            sky: vec4(s.sky, 0.),
            frame: [w, h, 0, 0],
            batch: [0; 4],
            limits: [total, diffuse, s.lamps.len() as u32, 0],
            lo: [0.; 4],
            hi: [0.; 4],
            stage: [0.; 4],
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

// Each point pair stays attached to its own two radii. Group similar
// directions on a cube map and rotate each group rigidly so that its
// long axis is close to local Z. The TLAS applies the inverse transform.
struct Patch {
    start: u32,
    count: u32,
    axes: [V; 3],
    center: V,
}

fn difference(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// Strand bundles supplied by an exporter need neither an additional
// permutation nor a second copy of the control points. Coordinates in the
// file remain in the original world frame, including for the Cycles run.
fn orient_block(start: u32, points: &mut [[V; 2]], indices: &mut [u32]) -> Patch {
    let center = points[0][0];
    let mut dir = [0.; 3];
    for pair in points.iter().step_by((points.len() / 128).max(1)) {
        for (a, d) in dir.iter_mut().zip(difference(pair[1], pair[0])) {
            *a += d;
        }
    }
    let axes = frame_for(dir);
    for (j, pair) in points.iter_mut().enumerate() {
        indices[j] = (j * 2) as u32;
        for pt in pair {
            let local = difference(*pt, center);
            *pt = axes.map(|axis| dot(axis, local));
        }
    }
    Patch {
        start,
        count: points.len() as u32,
        axes,
        center,
    }
}

fn frame_for(dir: V) -> [V; 3] {
    let z = unit(dir).unwrap_or(IDENTITY[2]);
    let x = unit(cross(if z[2].abs() < 0.9 { IDENTITY[2] } else { IDENTITY[1] }, z)).unwrap_or(IDENTITY[0]);
    [x, cross(z, x), z]
}
fn partition(points: &mut [[V; 2]], radius: &mut [[f32; 2]], index: &mut [u32]) -> Vec<Patch> {
    const SIDE: usize = 5;
    const CELLS: usize = 6 * SIDE * SIDE;
    let mut hist = [0usize; CELLS];
    let mut sum = [[0.0f32; 3]; CELLS];
    let mut buckets = Vec::with_capacity(points.len());
    for &[a, b] in points.iter() {
        let v = difference(b, a);
        let i = if v[0].abs() >= v[1].abs() { 0 } else { 1 };
        let j = if v[2].abs() > v[i].abs() { 2 } else { i };
        let scale = (SIDE as f32 * 0.5) / v[j].abs().max(1e-20);
        let quant = |x: f32| ((x * scale + SIDE as f32 * 0.5) as usize).min(SIDE - 1);
        let face = j * 2 + usize::from(v[j] < 0.);
        let bin = face * SIDE * SIDE + quant(v[(j + 1) % 3]) * SIDE + quant(v[(j + 2) % 3]);
        buckets.push(bin as u16);
        hist[bin] += 1;
        for (x, y) in sum[bin].iter_mut().zip(v) {
            *x += y;
        }
    }
    let mut cursor = [0usize; CELLS];
    let mut frames = [IDENTITY; CELLS];
    let mut seen = [false; CELLS];
    let mut origin = [[0.0f32; 3]; CELLS];
    let mut patches = Vec::with_capacity(CELLS);
    let mut base = 0;
    for k in 0..CELLS {
        if hist[k] == 0 {
            continue;
        }
        frames[k] = frame_for(sum[k]);
        cursor[k] = base;
        base += hist[k];
    }
    let mut p = vec![[[0.; 3]; 2]; points.len()];
    let mut r = vec![[0.; 2]; points.len()];
    for (i, bin) in buckets.into_iter().enumerate() {
        let k = bin as usize;
        let slot = cursor[k];
        cursor[k] += 1;
        if !seen[k] {
            origin[k] = points[i][0];
            seen[k] = true;
        }
        p[slot] = points[i].map(|v| {
            let local = difference(v, origin[k]);
            frames[k].map(|axis| dot(axis, local))
        });
        r[slot] = radius[i];
    }
    for k in 0..CELLS {
        if hist[k] == 0 {
            continue;
        }
        let start = cursor[k] - hist[k];
        patches.push(Patch {
            start: start as u32,
            count: hist[k] as u32,
            axes: frames[k],
            center: origin[k],
        });
        for (i, v) in index[start..cursor[k]].iter_mut().enumerate() {
            *v = (2 * i) as u32;
        }
    }
    points.copy_from_slice(&p);
    radius.copy_from_slice(&r);
    patches
}

impl Streams {
    // Recognize a centered horizontal box under a single-placement set.
    // A conservative bound only accelerates misses. All ambiguous samples
    // fall through to the original full acceleration structure.
    fn stage(&mut self, assets: &[Asset], layout: Layout, params: &mut Params) -> Result<()> {
        let base = &assets[0];
        if base.verts != 8
            || base.faces != 12
            || base.size != 0
            || assets.len() < 2
            || assets.iter().any(|a| a.offsets != [[0.; 3]] || !a.bases.is_empty())
        {
            return Ok(());
        }
        let xyz = region(&mut self.xyz, 0, layout.vertices, 12)?;
        // Packed native float3, in bounds and four-byte aligned.
        let points = unsafe { std::slice::from_raw_parts(xyz.as_ptr().cast::<V>(), layout.vertices as usize) };
        let [x, y, z] = points[6];
        if x <= 0. || y <= 0. || params.eye[2] <= z || z <= points[0][2] {
            return Ok(());
        }
        let corners = [[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]];
        let idx = region(&mut self.idx, 0, 12, 4)?;
        if points[4..8] != corners
            || idx[24..]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .ne([4, 5, 6, 4, 6, 7])
            || points[..4]
                .iter()
                .any(|v| v[2] >= z || v[0].abs() > x || v[1].abs() > y)
        {
            return Ok(());
        }
        let init = || ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        let union = |(a, b): (V, V), (c, d): (V, V)| {
            (
                std::array::from_fn(|j| a[j].min(c[j])),
                std::array::from_fn(|j| b[j].max(d[j])),
            )
        };
        let (lo, hi) = points[8..]
            .par_chunks(65536)
            .map(|chunk| chunk.iter().fold(init(), |bounds, &p| union(bounds, (p, p))))
            .reduce(init, union);
        let inflation = region(&mut self.radius, 0, layout.radii, 4)?
            .par_chunks(1 << 20)
            .map(|chunk| {
                chunk
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .fold(0., f32::max)
            })
            .reduce(|| 0., f32::max)
            + 1.0e-4_f32;
        params.lo = vec4(lo.map(|a| a - inflation), 1.);
        params.hi = vec4(hi.map(|a| a + inflation), 0.);
        params.stage = [x, y, z, 4. * f32::EPSILON * x.max(y)];
        Ok(())
    }
    fn orient(
        &mut self,
        assets: &[Asset],
        geometry: &[Geometry],
        offsets: &[u32],
        layout: Layout,
    ) -> Result<Vec<Vec<Patch>>> {
        let xyz = region(&mut self.xyz, 0, layout.vertices, 12)?;
        let radii = region(&mut self.radius, 0, layout.radii, 4)?;
        let idx = region(&mut self.idx, 0, layout.indices, 4)?;
        let mut jobs = Vec::new();
        let (mut p, mut r, mut i) = (xyz, radii, idx);
        let (mut p0, mut r0, mut i0) = (0, 0, 0);
        for (k, a) in assets.iter().enumerate() {
            if a.faces != 0 || a.verts < 65536 || !a.bases.is_empty() {
                continue;
            }
            let n = a.verts as usize / 2;
            let g = geometry[k];
            let (points, tail) = p[((g.vertex - p0) as usize) * 12..].split_at_mut(n * 24);
            p = tail;
            p0 = g.vertex + a.verts;
            let (widths, tail) = r[((offsets[k] - r0) as usize) * 4..].split_at_mut(n * 8);
            r = tail;
            r0 = offsets[k] + a.verts;
            let (indices, tail) = i[((g.index - i0) as usize) * 4..].split_at_mut(n * 4);
            i = tail;
            i0 = g.index + a.verts / 2;
            // All offsets have four-byte alignment, data was validated on
            // upload and split_at_mut gives each parallel job disjoint ranges.
            unsafe {
                jobs.push((
                    k,
                    std::slice::from_raw_parts_mut(points.as_mut_ptr().cast::<[V; 2]>(), n),
                    std::slice::from_raw_parts_mut(widths.as_mut_ptr().cast::<[f32; 2]>(), n),
                    std::slice::from_raw_parts_mut(indices.as_mut_ptr().cast::<u32>(), n),
                ));
            }
        }
        let mut results: Vec<_> = (0..assets.len()).map(|_| Vec::new()).collect();
        for (k, parts) in jobs
            .into_par_iter()
            .map(|(k, mut p, r, mut i)| {
                let counts = &assets[k].bundles;
                if counts.is_empty() {
                    return (k, partition(p, r, i));
                }
                let mut parts = Vec::with_capacity(counts.len());
                let mut start = 0;
                for &count in counts {
                    let (part, tail) = p.split_at_mut(count as usize);
                    p = tail;
                    let (indices, tail) = i.split_at_mut(count as usize);
                    i = tail;
                    parts.push((start, part, indices));
                    start += count;
                }
                (
                    k,
                    parts
                        .into_par_iter()
                        .map(|(start, part, indices)| orient_block(start, part, indices))
                        .collect(),
                )
            })
            .collect::<Vec<_>>()
        {
            results[k] = parts;
        }
        Ok(results)
    }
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
        controls: u32,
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
                curve.setSegmentCount(controls as usize / 2);
                curve.setControlPointCount(controls as usize);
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
                    bundles: Vec::new(),
                    shading: Shading::default(),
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
        limits: None,
        lamps: vec![],
        near: None,
        orient_curves: false,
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
    closures: Buffer,
    lights: Buffer,
    extended: bool,
    group_samples: bool,
    single_mesh: bool,
    instances: Buffer,
    output: Buffer,
    filter: Option<Obj<dyn MTLComputePipelineState>>,
    guides: Buffer,
    pub build_interval: [f64; 2],
    pub build_intervals: Vec<[f64; 2]>,
    pub build_ms: f64,
    pub peak_metal: usize,
    pub precompiled: bool,
    pub trace_ms: f64,
}

fn complete(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<[f64; 2]> {
    cb.commit();
    completed_times(cb)
}

fn completed_times(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<[f64; 2]> {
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
        if scene.assets.is_empty() || scene.assets.len() > 65535 {
            return Err("invalid asset count".into());
        }
        if scene
            .assets
            .iter()
            .any(|a| a.faces == 0 && matches!(a.shading.kind, Kind::Burley))
        {
            return Err("disk diffusion requires a triangle surface".into());
        }
        let mut params = Params::new(&scene, w, h)?;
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
        let materials = scene
            .assets
            .iter()
            .map(|a| a.shading.pack())
            .collect::<Result<Vec<_>>>()?;
        let extended = scene.limits.is_some()
            || !scene.lamps.is_empty()
            || materials
                .iter()
                .any(|m| m.kind != 0 || m.veins != 0 || m.emission[..3] != [0.; 3]);
        let mut lamp_data = Vec::new();
        for l in &scene.lamps {
            if !finite(l.position)
                || !finite(l.color)
                || l.color.iter().any(|&x| x < 0.)
                || !(0.0..=1e18).contains(&l.power)
            {
                return Err("invalid point lamp".into());
            }
            let flux = l.color.map(|c| c * l.power / (4. * std::f32::consts::PI.powi(2)));
            lamp_data.push([vec4(l.position, 1.), vec4(flux, flux.iter().sum())]);
        }
        if lamp_data.is_empty() {
            lamp_data.push([[0.; 4]; 2]);
        }
        let closures = buf_with(&dev, &materials).ok_or("materials")?;
        let lights = buf_with(&dev, &lamp_data).ok_or("lamps")?;
        let single_mesh = extended
            && scene.assets.len() == 1
            && scene.assets[0].faces > 0
            && scene.assets[0].offsets == [[0.; 3]]
            && scene.assets[0].bases.is_empty();
        let matte = materials
            .iter()
            .all(|m| m.kind == 0 && m.veins == 0 && m.emission[..3] == [0.; 3]);
        let entry = if single_mesh {
            "huge_mesh"
        } else if extended && matte {
            "huge_matte"
        } else if extended {
            "huge_path"
        } else {
            "huge_trace"
        };
        let kernel = lib
            .newFunctionWithName(&NSString::from_str(entry))
            .ok_or("missing Metal entry point")?;
        let pipeline = dev
            .newComputePipelineStateWithFunction_error(&kernel)
            .map_err(|e| e.localizedDescription().to_string())?;
        let group_samples =
            pipeline.threadExecutionWidth() == 32 && (scene.orient_curves || materials.iter().any(|m| m.kind == 3));
        // Only the legacy split-sample preview needs a reconstruction pipeline.
        let filter = if extended {
            None
        } else {
            let reconstruct = lib
                .newFunctionWithName(&NSString::from_str("reconstruct"))
                .ok_or("reconstruct missing")?;
            Some(
                dev.newComputePipelineStateWithFunction_error(&reconstruct)
                    .map_err(|e| e.localizedDescription().to_string())?,
            )
        };
        let mut layout = Layout::default();
        let mut metadata = Vec::new();
        let mut offsets = Vec::new();
        let mut placements = Vec::new();
        let mut builds = Vec::new();
        for a in &scene.assets {
            offsets.push(layout.radii);
            metadata.push(layout.append(a)?);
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
        if !extended && scene.orient_curves {
            streams.stage(&scene.assets, layout, &mut params)?;
        }
        let patches = if scene.orient_curves {
            streams.orient(&scene.assets, &metadata, &offsets, layout)?
        } else {
            (0..scene.assets.len()).map(|_| Vec::new()).collect()
        };
        let mut geometry = Vec::new();
        for (k, a) in scene.assets.iter().enumerate() {
            let mut g = metadata[k];
            g.radii = offsets[k];
            g.material = k as u32;
            if !patches[k].is_empty() {
                for patch in &patches[k] {
                    let mut sub = g;
                    sub.affine = 1;
                    sub.radii += 2 * patch.start;
                    sub.vertex += patch.start * 2;
                    sub.index += patch.start;
                    let mesh = geometry.len() as u32;
                    geometry.push(sub);
                    builds.push((k, offsets[k] + 2 * patch.start, 2 * patch.count));
                    for pos in &a.offsets {
                        let origin = std::array::from_fn(|j| pos[j] + patch.center[j]);
                        placements.push(instance(mesh, origin, patch.axes));
                    }
                }
            } else {
                let mesh = geometry.len() as u32;
                geometry.push(g);
                builds.push((k, offsets[k], a.verts));
                placements.extend(
                    a.offsets
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| instance(mesh, p, a.bases.get(i).copied().unwrap_or(IDENTITY))),
                );
            }
            if geometry.len() > 65535 || placements.len() > 0xffffff {
                return Err("too many instances or patches".into());
            }
        }
        let meshes = buf_with(&dev, &geometry).ok_or("geometry metadata")?;
        let instances = buf_with(&dev, &placements).ok_or("instance data")?;
        let output = alloc(pixels, 16)?;
        let guides = alloc(1, 64)?;
        let start = Instant::now();
        let mut cb = queue.commandBuffer().ok_or("build buffer")?;
        let mut ae = cb.accelerationStructureCommandEncoder().ok_or("build encoder")?;
        let mut submitted = Vec::new();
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
        let mut pending = Vec::new();
        let mut needed = 0usize;
        for (g, (k, start, controls)) in geometry.iter().zip(builds) {
            let a = &scene.assets[k];
            let desc = streams.descriptor(a, g, start, controls);
            if a.faces != 0 || scene.orient_curves {
                desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
            }
            // Suballocate disjoint scratch space for concurrent BLAS
            // builds. Thousands of independent private buffer allocations
            // can cost more than encoding the actual builds.
            let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
            pending.push((desc, sizes.accelerationStructureSize, needed));
            needed = needed
                .checked_add(sizes.buildScratchBufferSize.max(16))
                .and_then(|v| v.checked_next_multiple_of(256))
                .ok_or("scratch overflow")?;
        }
        let scratch = dev
            .newBufferWithLength_options(needed, MTLResourceOptions::StorageModePrivate)
            .ok_or("BLAS scratch")?;
        let mut scheduled = 0usize;
        for (desc, size, offset) in pending {
            // Submit independent BLAS batches in queue order, allowing GPU
            // builds to overlap allocation and encoding for the next group.
            if scheduled >= 192 * 1024 * 1024 && scene.orient_curves {
                ae.endEncoding();
                cb.commit();
                submitted.push(cb);
                cb = queue.commandBuffer().ok_or("continuation buffer")?;
                ae = cb.accelerationStructureCommandEncoder().ok_or("continuation encoder")?;
                scheduled = 0;
            }
            scheduled += size;
            let accel = dev.newAccelerationStructureWithSize(size).ok_or("BLAS allocation")?;
            ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &desc, &scratch, offset);
            bottom.push(accel);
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
        let last = complete(&cb)?;
        let mut build_intervals = submitted
            .iter()
            .map(|prior| completed_times(prior))
            .collect::<Result<Vec<_>>>()?;
        build_intervals.push(last);
        let build_interval = [build_intervals[0][0], last[1]];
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
            closures,
            lights,
            extended,
            group_samples,
            single_mesh,
            instances,
            output,
            filter,
            guides,
            build_interval,
            build_intervals,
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
        if split && self.extended {
            return Err("filtered preview only supports simple diffuse scenes".into());
        }
        if !(1..=65536).contains(&spp) {
            return Err("invalid samples".into());
        }
        let [w, h, ..] = self.params.frame;
        self.params.frame = [w, h, seed, spp];
        let budget = if split { 8_000_000 } else { 6_500_000 };
        // One whole SIMD group per pixel for dense, short-coherence paths.
        // Keep submission size bounded for large films and use the scalar
        // loop for a partial group, a preview, or another execution width.
        let lanes = if self.group_samples && !split && h % 2 == 0 && w * h <= 2_200_000 && spp % 32 == 0 {
            32
        } else {
            1
        };
        let step = if lanes > 1 {
            lanes
        } else {
            (budget / (w * h)).clamp(1, 16)
        };
        self.trace_ms = 0.;
        for first in (0..spp).step_by(step as usize) {
            self.params.batch = [first, step.min(spp - first), split as u32, lanes];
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
            let world = if self.single_mesh { &self.bottom[0] } else { &self.top };
            enc.setAccelerationStructure_atBufferIndex(Some(world), 0);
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
                &self.closures,
                &self.lights,
                &self.streams.radius,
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
                width: (w * self.params.batch[3]) as usize,
                height: h as usize,
                depth: 1,
            },
            MTLSize {
                width: if self.params.batch[3] > 1 { 32 } else { 8 },
                height: if self.params.batch[3] > 1 { 2 } else { 8 },
                depth: 1,
            },
        );
        enc.endEncoding();
        let [first, n, split, _] = self.params.batch;
        if split != 0 && first + n == self.params.frame[3] {
            let filter = cb.computeCommandEncoder().ok_or("filter encoder")?;
            filter.setComputePipelineState(self.filter.as_deref().ok_or("missing preview filter")?);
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
            bundles: vec![],
            shading: Shading::default(),
            color: [1.; 3],
            offsets: vec![[0.; 3]],
        }
    }
    #[test]
    fn patches_preserve_world_segments_and_taper() {
        let mut points = vec![
            [[1., 2., 3.], [1.01, 2.02, 3.3]],
            [[2., 1., 3.], [2., 0., 3.]],
            [[-2., 1., -3.], [-2., 1., -4.]],
            [[0., 2., 3.], [0.1, 2.17, 4.]],
            [[3.; 3]; 2],
        ];
        let mut radii = vec![[1., 0.7], [2., 0.8], [3., 0.9], [4., 0.1], [5., 0.3]];
        let source = points.clone();
        let taper = radii.clone();
        let mut indices = vec![999; points.len()];
        let mut covered = vec![false; points.len()];
        let patches = partition(&mut points, &mut radii, &mut indices);
        assert!(patches.len() > 1);
        for patch in patches {
            let [x, y, z] = patch.axes;
            assert!((dot(cross(x, y), z) - 1.).abs() < 1e-5);
            for i in 0..patch.count {
                let slot = (patch.start + i) as usize;
                let original = radii[slot][0] as usize - 1;
                assert_eq!(radii[slot], taper[original]);
                assert!(!covered[original]);
                covered[original] = true;
                assert_eq!(indices[slot], 2 * i);
                for end in 0..2 {
                    for j in 0..3 {
                        let p = patch.center[j] + dot(points[slot][end], [x[j], y[j], z[j]]);
                        assert!((source[original][end][j] - p).abs() < 1e-5);
                    }
                }
            }
        }
        assert!(covered.iter().all(|&x| x));
    }

    #[test]
    fn disk_assets_never_drop_bsdf_inputs() {
        let mut a = serde_json::json!({
            "verts":3,"faces":1,"size":0,"color":[1,1,1],"offsets":[[0,0,0]],
            "kind":"glass","ior":1.52,"emission":[0,0,0],
        });
        let glass = serde_json::from_value::<Asset>(a.clone()).unwrap();
        assert_eq!(glass.shading.pack().unwrap().kind, 2);
        for field in ["roughness", "hair_bsdf", "nodes", "material_index", "normal_map"] {
            a[field] = serde_json::json!(0.25);
            assert!(serde_json::from_value::<Asset>(a.clone()).is_err(), "{field}");
            a.as_object_mut().unwrap().remove(field);
        }
        a["kind"] = serde_json::json!("principled_hair");
        assert!(serde_json::from_value::<Asset>(a).is_err());
    }

    #[test]
    fn closure_tags_and_invalid_parameters() {
        for (s, tag) in [
            (r#"{"kind":"glass","ior":1}"#, 2),
            (r#"{"kind":"burley","radius":[0.1,0.06,0.04]}"#, 3),
            (r#"{"kind":"mirror"}"#, 1),
            (r#"{}"#, 0),
        ] {
            let mat: Shading = serde_json::from_str(s).unwrap();
            assert_eq!(mat.pack().unwrap().kind, tag);
        }
        for s in [
            r#"{"kind":"glass","ior":0.1}"#,
            r#"{"kind":"burley"}"#,
            r#"{"emission":[1,0,-1]}"#,
        ] {
            let mat: Shading = serde_json::from_str(s).unwrap();
            assert!(mat.pack().is_err());
        }
    }
    #[test]
    fn malformed_bundles_are_rejected_before_splitting_buffers() {
        let mut a = asset(1_000_000, 0, 0);
        for bad in [vec![1, 2], vec![500_000, 0], vec![500_000, 1]] {
            a.bundles = bad;
            assert!(Layout::default().append(&a).is_err());
        }
        a.bundles = vec![1, 499_999];
        assert!(Layout::default().append(&a).is_ok());
    }
    #[test]
    #[ignore = "requires Metal RT and the shared GPU lease"]
    fn flat_furnace_and_point_power() {
        let (s, frame) = translated_scene();
        for kind in [Kind::Glass, Kind::Mirror, Kind::Burley, Kind::Diffuse] {
            let (mut m, meshes) = ir_assets(&s, &frame).unwrap();
            let base = [0.8, 0.55, 0.32];
            let a = &mut m.assets[0];
            a.bases.clear();
            a.offsets = vec![[0.; 3]];
            a.color = base;
            let point = matches!(kind, Kind::Diffuse);
            a.shading = Shading {
                kind,
                ior: 1.,
                radius: [0.03; 3],
                ..Default::default()
            };
            m.lens = 1000.;
            m.sky = if point { [0.; 3] } else { [1.; 3] };
            m.energy = 0.;
            m.limits = Some([1, 1]);
            if point {
                // Exercise the instanced, non-emissive multi-light kernel.
                m.assets[0].offsets.push([30., 0., 0.]);
                m.lamps = vec![Lamp {
                    position: [0., -2., 0.],
                    color: [1.; 3],
                    power: 16. * std::f32::consts::PI.powi(2),
                }];
            }
            let mut renderer =
                autoreleasepool(|_| Renderer::prepare(m, 32, 8, |b, k, a, g, _| b.upload_mesh(meshes[k], a, g)))
                    .unwrap();
            let rgb = renderer.render(64, 17431).unwrap();
            for ch in 0..3 {
                let avg = rgb.iter().map(|p| p[ch]).sum::<f32>() / (rgb.len() as f32);
                assert!((avg - base[ch]).abs() < 0.005, "unexpected energy {avg}");
            }
        }
    }
    #[test]
    fn shader_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<Geometry>(), 48);
        assert_eq!(offset_of!(Geometry, vertex), 16);
        assert_eq!(size_of::<Params>(), 192);
        assert_eq!(size_of::<Closure>(), 48);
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
