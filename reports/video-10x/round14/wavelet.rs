impl Resolve {
    pub(crate) fn spatial(&self, s: &mut GpuAnimSession, key: &Key) -> Result<(), String> {
        let cb = s.g.queue.commandBuffer().ok_or("spatial command")?;
        let grid = MTLSize {
            width: self.w as usize,
            height: self.h as usize,
            depth: 1,
        };
        let group = MTLSize { width: 16, height: 8, depth: 1 };
        for (level, stride) in [1, 3, 7, 13].into_iter().enumerate() {
            let enc = cb.computeCommandEncoder().ok_or("spatial encoder")?;
            let dims = [self.w, self.h, stride, level as u32];
            // The end of each encoder separates reads and writes. An even
            // number of scales leaves the output in the original ring slot.
            let (src, dst) = if level % 2 == 0 {
                (&key.color, &self.corrected)
            } else {
                (&self.corrected, &key.color)
            };
            enc.setComputePipelineState(&self.spatial);
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&dims).cast(), 16, 0);
                enc.setBuffer_offset_atIndex(Some(&key.depth), 0, 1);
                enc.setBuffer_offset_atIndex(Some(src), 0, 2);
                enc.setBuffer_offset_atIndex(Some(dst), 0, 3);
            }
            enc.dispatchThreads_threadsPerThreadgroup(grid, group);
            enc.endEncoding();
        }
        cb.commit();
        let list = std::slice::from_ref(&cb);
        wait_anim_trace(list, &s.pending_as)?;
        s.profile_trace(list);
        Ok(())
    }
}
