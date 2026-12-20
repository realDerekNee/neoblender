// Member of Resolve in the isolated A+B adapter. Add one unjittered
// primary per pixel for object IDs, rather than an additional PT pass.
pub(crate) fn capture(
    &mut self,
    s: &mut GpuAnimSession,
    cam: CameraFrame,
    worlds: &[[[f32; 4]; 3]],
    inverse: &[[[f32; 4]; 3]],
    hdr: &[[f32; 3]],
) -> Result<Key, String> {
    let n = self.w as usize * self.h as usize;
    let depth = alloc(s.g, n * 16)?;
    let slot = s.group_slot[0].ok_or("opaque AS missing")?;
    let p = self.params(cam, None);
    let cb = s.g.queue.commandBuffer().ok_or("primary command")?;
    let enc = cb.computeCommandEncoder().ok_or("primary encoder")?;
    enc.setComputePipelineState(&self.visibility);
    unsafe {
        enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<Inputs>(), 0);
        enc.setBuffer_offset_atIndex(Some(&depth), 0, 1);
        enc.setAccelerationStructure_atBufferIndex(Some(&s.accels[slot]), 2);
        enc.setBuffer_offset_atIndex(Some(&s.b_p2t), 0, 3);
        enc.setBuffer_offset_atIndex(Some(&s.b_tris), 0, 4);
        enc.setBuffer_offset_atIndex(Some(&self.flags), 0, 5);
        enc.setBuffer_offset_atIndex(Some(&s.b_tris), 0, 6);
        enc.setBuffer_offset_atIndex(Some(&s.b_tris), 0, 7);
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: self.w as usize,
            height: self.h as usize,
            depth: 1,
        },
        MTLSize {
            width: 16,
            height: 8,
            depth: 1,
        },
    );
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    completed(&cb)?;
    let state = s.stable.as_ref().ok_or("stable shutter not active")?;
    // Both current and adjacent frames must be trusted. The upstream filter
    // treats a missing object ID as invalid in both directions.
    unsafe {
        let surface = std::slice::from_raw_parts_mut(depth.contents().as_ptr().cast::<[u32; 4]>(), n);
        let flags = if state.applied {
            let buf = state.decisions.as_ref().ok_or("missing budget mask")?;
            Some(std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), n))
        } else {
            None
        };
        for (i, x) in surface.iter_mut().enumerate() {
            if !flags.is_some_and(|f| f[i] == 1) {
                x[1] = u32::MAX;
            }
        }
    }
    Ok(Key {
        view: cam.into(),
        depth,
        smooth: None,
        inverse: buf_with(&s.g.dev, inverse).ok_or("inverses")?,
        worlds: buf_with(&s.g.dev, worlds).ok_or("worlds")?,
        color: buf_with(&s.g.dev, hdr).ok_or("linear observations")?,
    })
}
