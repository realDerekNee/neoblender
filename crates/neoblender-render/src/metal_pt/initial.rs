//! Bulk first upload on unified memory. For a single opaque AS, the
//! primitive index is also the output index in every destination buffer.
use super::*;
use std::mem::{align_of, size_of, MaybeUninit};

pub(super) struct Direct {
    pub(super) geometry: Buffer,
    pub(super) edges: Buffer,
    pub(super) vertices: Buffer,
    pub(super) indices: Buffer,
    pub(super) large: bool,
}

/// Speculative data belongs to one move-only StagedWorld. Dirty and
/// topology_changed discard it before a modified triangle can be consumed.
pub(super) struct Prepared {
    pub(super) classes: Vec<u8>,
    pub(super) direct: Direct,
    pub(super) uv: Option<Buffer>,
    pub(super) blocks: Vec<u128>,
    pub(super) contacts: Option<ContactCache>,
}

impl Prepared {
    pub(super) fn new(tris: &[crate::bvh::PackedTri], glass: Vec<bool>) -> Option<Self> {
        use rayon::prelude::*;
        let _time = Stage::start("prepack_wall");
        let has_glass = glass.iter().any(|v| *v);
        let dielectric = |i: u32| glass[i as usize];
        // Hashes, dielectric proof and immutable shading planes need
        // only the input slice. Keep all Metal handles on the owner thread.
        // A failed proof discards the optimistic no-pair flags.
        let (direct, coords, contacts, blocks, isolated) = std::thread::scope(|scope| {
            let hashes = scope.spawn(|| {
                slice_bytes(tris)
                    .par_chunks(KEY_CHUNK)
                    .map(|v| fnv1a_128(&[v]))
                    .collect()
            });
            let proof = has_glass.then(|| scope.spawn(|| crate::contact_pair::isolated_dielectrics(tris, dielectric)));
            let task = has_glass.then(|| scope.spawn(|| ContactCache::from_palette(tris, dielectric)));
            let direct = gpu()
                .ok()
                .and_then(|g| upload(&g.dev, tris, Flags::Isolated(&glass), 0));
            // UV corners depend on neither the atlas pixels nor the material
            // palette. They belong to this immutable triangle stream only.
            let coords = if direct.is_some() && std::env::var_os("NB_FIRST_FRAME_STAGE_ATTRIBUTES").is_some() {
                gpu().ok().and_then(|g| uv(&g.dev, tris))
            } else {
                None
            };
            (
                direct,
                coords,
                task.map(|t| t.join().unwrap()),
                hashes.join().unwrap(),
                proof.is_none_or(|t| t.join().unwrap()),
            )
        });
        if !isolated {
            return None;
        }
        Some(Self {
            classes: glass.into_iter().map(|b| (b as u8) << 1).collect(),
            direct: direct?,
            uv: coords,
            blocks,
            contacts,
        })
    }
}

pub(super) enum Flags<'a> {
    Full(&'a [(f32, [f32; 3])]),
    Isolated(&'a [bool]),
}

fn allocate<T>(dev: &ProtocolObject<dyn MTLDevice>, count: usize) -> Option<Buffer> {
    let size = count.checked_mul(size_of::<T>())?;
    if size == 0 || size > isize::MAX as usize {
        return None;
    }
    dev.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
}

/// Only for fresh, never-bound shared buffers with no other live references.
unsafe fn prefix<T>(buf: &mut Buffer, n: usize) -> &mut [MaybeUninit<T>] {
    let ptr = buf.contents().as_ptr();
    assert_eq!(ptr.align_offset(align_of::<T>()), 0);
    assert!(n <= buf.length() / size_of::<T>());
    // SAFETY: caller owns the newly allocated buffer exclusively during the
    // fill. Uninitialized data is exposed solely through MaybeUninit.
    unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<T>>(), n) }
}

pub(super) fn uv(dev: &ProtocolObject<dyn MTLDevice>, tris: &[crate::bvh::PackedTri]) -> Option<Buffer> {
    use rayon::prelude::*;
    let _time = Stage::start("uv_upload");
    let mut uv = allocate::<TexTriG>(dev, tris.len())?;
    // SAFETY: the fresh buffer has one record per triangle, is exclusively
    // held here, and is completely initialized before binding it to Metal.
    unsafe { prefix::<TexTriG>(&mut uv, tris.len()) }
        .par_iter_mut()
        .zip_eq(tris)
        .with_min_len(8192)
        .for_each(|(dst, tri)| {
            dst.write(tex_triangle(tri));
        });
    Some(uv)
}

pub(super) fn upload(
    dev: &ProtocolObject<dyn MTLDevice>,
    tris: &[crate::bvh::PackedTri],
    flags: Flags<'_>,
    spare: usize,
) -> Option<Direct> {
    use rayon::prelude::*;
    let n = tris.len();
    let capacity = n.checked_add(spare)?;
    let alloc = Stage::start("mesh_alloc");
    let mut geometry = allocate::<TriG>(dev, capacity)?;
    let mut edges = allocate::<TriV>(dev, capacity)?;
    let mut vertices = allocate::<[[f32; 3]; 3]>(dev, capacity)?;
    let mut indices = allocate::<u32>(dev, n)?;
    drop(alloc);
    // SAFETY: four distinct new allocations, not submitted to Metal or
    // aliased. Workers borrow disjoint slices. Zip-equal and collect/reduce
    // cover the whole logical prefix before any buffer becomes visible.
    let (g, e, v, ids) = unsafe {
        (
            prefix(&mut geometry, n),
            prefix(&mut edges, n),
            prefix(&mut vertices, n),
            prefix(&mut indices, n),
        )
    };
    let _fill = Stage::start("mesh_fill");
    let large = tris
        .par_iter()
        .zip_eq(g)
        .zip_eq(e)
        .zip_eq(v)
        .zip_eq(ids)
        .enumerate()
        .with_min_len(8192)
        .map(|(i, ((((t, gt), et), vt), id))| {
            let flag = match flags {
                Flags::Full(values) => values[i],
                Flags::Isolated(glass) => (u8::from(glass[t.mat_idx as usize]) as f32, [0.; 3]),
            };
            let (geo, edge, points) = pack_triangle(t, flag.0, flag.1);
            gt.write(geo);
            et.write(edge);
            vt.write(points);
            id.write(i as u32);
            points.into_iter().any(needs_source_query)
        })
        // A short-circuiting any() over triangles would leave holes.
        .reduce(|| false, |a, b| a | b);
    Some(Direct {
        geometry,
        edges,
        vertices,
        indices,
        large,
    })
}

/// Speculative acceleration for the first immutable world. No shading data
/// or frame enters the GPU scene cache at this point.
pub(super) struct Build {
    vertices: Buffer,
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    pub(super) accel: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
}

impl Build {
    pub(super) fn start(tris: &[crate::bvh::PackedTri]) -> Result<Self, String> {
        use rayon::prelude::*;
        let _stage = Stage::start("early_submit");
        let gpu = gpu()?;
        let dev = &*gpu.dev;
        let n = tris.len();
        let mut vertices = allocate::<[[f32; 3]; 3]>(dev, n).ok_or("initial vertices")?;
        // SAFETY: single owner of a new shared allocation. Every worker
        // initializes its own complete range before the encoder can see it.
        let slots = unsafe { prefix::<[[f32; 3]; 3]>(&mut vertices, n) };
        slots
            .par_iter_mut()
            .zip_eq(tris)
            .with_min_len(8192)
            .for_each(|(dst, tri)| {
                dst.write(triangle_points(tri));
            });
        Self::submit(vertices, n)
    }

    pub(super) fn positions(points: &[[[f32; 3]; 3]]) -> Result<Self, String> {
        let _stage = Stage::start("early_submit");
        let vertices = buf_with(&gpu()?.dev, points).ok_or("provisional vertices")?;
        Self::submit(vertices, points.len())
    }

    pub(super) fn submit(vertices: Buffer, n: usize) -> Result<Self, String> {
        let gpu = gpu()?;
        let dev = &*gpu.dev;
        let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        geo.setVertexBuffer(Some(&vertices));
        geo.setVertexStride(12);
        geo.setTriangleCount(n);
        geo.setOpaque(true);
        geo.setAllowDuplicateIntersectionFunctionInvocation(false);
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setUsage(MTLAccelerationStructureUsage::Refit);
        let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
        let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
        let accel = dev
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
            .ok_or("initial AS")?;
        let scratch = dev
            .newBufferWithLength_options(
                sizes.buildScratchBufferSize.max(16),
                MTLResourceOptions::StorageModePrivate,
            )
            .ok_or("initial scratch")?;
        let cb = gpu.queue.commandBuffer().ok_or("initial command buffer")?;
        let ae = cb.accelerationStructureCommandEncoder().ok_or("initial AS encoder")?;
        ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &desc, &scratch, 0);
        ae.endEncoding();
        // The retaining command buffer owns scratch through completion.
        cb.commit();
        Ok(Self { vertices, cb, accel })
    }

    pub(super) fn wait(&self, attempt: &Attempt) -> Result<(), String> {
        let _stage = Stage::start("early_wait");
        attempt.wait(&self.cb, "initial AS build", 1)?;
        if timing() {
            eprintln!("NB_STAGE build {:.6}", gpu_elapsed(std::slice::from_ref(&self.cb), 0.));
        }
        Ok(())
    }

    pub(super) fn matches(&self, direct: &Direct) -> bool {
        // Only called for a completed, opaque, non-editable upload. Compare
        // against the *final* vertices, including order and signed zero.
        let a = &self.vertices;
        let b = &direct.vertices;
        if a.length() != b.length() {
            return false;
        }
        // SAFETY: the completed input and fresh upload both contain fully
        // initialized shared xyz triples, without spare capacity or padding.
        unsafe {
            let left = std::slice::from_raw_parts(a.contents().as_ptr().cast::<u8>(), a.length());
            let right = std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), b.length());
            left == right
        }
    }

    pub(super) fn command(self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        self.cb
    }
}
