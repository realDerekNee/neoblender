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

pub(super) fn upload(
    dev: &ProtocolObject<dyn MTLDevice>,
    tris: &[crate::bvh::PackedTri],
    flags: &[(f32, [f32; 3])],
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
        .zip_eq(flags)
        .zip_eq(g)
        .zip_eq(e)
        .zip_eq(v)
        .zip_eq(ids)
        .enumerate()
        .with_min_len(8192)
        .map(|(i, (((((t, flag), gt), et), vt), id))| {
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
