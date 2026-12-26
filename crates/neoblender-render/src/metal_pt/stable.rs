//! Optional fresh-prefix shutter. Only an opaque, uniform shutter can enter.
//! Keep the previous *linear* accumulator under its pool lease until the next
//! successful readback. A failed trace never advances the frame or clears bounds.
use super::*;

pub(super) struct State {
    prefix: u32,
    frame: Option<usize>,
    previous: Option<(usize, Params, AnimAcc)>,
    bounds: MovingGlass,
    decisions: Option<Buffer>,
    applied: bool,
}

impl State {
    pub(super) fn requested() -> Option<Self> {
        let prefix = neoblender_ir::envvar::var("ANIM_STABLE_SPP").ok()?.parse().ok()?;
        (1..64).contains(&prefix).then_some(Self {
            prefix,
            frame: None,
            previous: None,
            bounds: MovingGlass::default(),
            decisions: None,
            applied: false,
        })
    }

    pub(super) fn begin(&mut self, frame: usize, width: u32, samples: u32, aperture: f32) {
        let enabled = samples == 64 && width > 1 && self.prefix % width == 0 && aperture == 0.;
        self.frame = enabled.then_some(frame);
        if !enabled
            || !self
                .previous
                .as_ref()
                .is_some_and(|(i, _, _)| i.checked_add(1) == Some(frame))
        {
            self.previous = None;
        }
        self.bounds = MovingGlass::default();
        self.applied = false;
    }

    pub(super) fn moved(&mut self, tris: &[crate::bvh::PackedTri], old: &[TriV], dirty: &[std::ops::Range<usize>]) {
        if self.previous.is_none() || self.bounds.overflow {
            return;
        }
        for i in dirty.iter().cloned().flatten() {
            let (lo, hi) = tris[i].aabb();
            self.bounds.include(tris[i].obj_idx, lo, hi, old[i]);
            if self.bounds.overflow {
                break;
            }
        }
    }

    /// Run after the prefix has passed the normal independent replay check.
    /// Reuse the existing per-pixel refinement path: skipped slots contain
    /// validated reprojected radiance, never uninitialized or clamped samples.
    pub(super) fn prepare(
        &mut self,
        g: &Gpu,
        params: &mut Params,
        acc: &AccPool,
        lights: &Buffer,
        grid: ShutterGrid,
        commands: &mut TraceCommands,
    ) -> Result<(), TraceFailure> {
        let p = *params;
        if p.sample_start == 0 {
            self.applied = false;
        }
        let Some((_, prev, lease)) = self.previous.as_ref() else {
            return Ok(());
        };
        if self.frame.is_none()
            || self.bounds.overflow
            || p.width != prev.width
            || p.height != prev.height
            || p.width != p.film_w
            || p.height != p.film_h
            || p.aperture != 0.
            || !p.same_optics(prev)
            || p.sample_start < self.prefix
        {
            return Ok(());
        }
        if p.sample_start == self.prefix {
            let n = p.width as usize * p.height as usize;
            let prev_acc = lease.acc.as_ref().ok_or("stable history lease")?;
            let kernel = g
                .stable_pso
                .get_or_init(|| g.make_plain_pso("stable_merge"))
                .as_deref()
                .map_err(|s| s.clone())?;
            if self.decisions.as_ref().is_none_or(|b| b.length() < n) {
                self.decisions = Some(
                    g.dev
                        .newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared)
                        .ok_or("stable decision buffer")?,
                );
            }
            let flags = self.decisions.as_ref().unwrap();
            // Missing writes must fail closed, including when the whole command did not execute.
            unsafe {
                flags.contents().as_ptr().cast::<u8>().write_bytes(255, n);
            }
            let mut bounds = [[0f32; 4]; 2 * MAX_GLASS_GUARDS + 1];
            bounds[0][0] = self.bounds.swept.len() as f32;
            for (i, &(_, lo, hi)) in self.bounds.swept.iter().enumerate() {
                bounds[2 * i + 1] = v4(lo, 0.);
                bounds[2 * i + 2] = v4(hi, 0.);
            }
            let cb = g.queue.commandBuffer().ok_or("stable command")?;
            let enc = cb.computeCommandEncoder().ok_or("stable encoder")?;
            enc.setComputePipelineState(kernel);
            unsafe {
                for (index, buf) in [
                    &acc.acc_c,
                    &acc.acc_a,
                    &acc.acc_n,
                    &prev_acc.acc_c,
                    &prev_acc.acc_a,
                    &prev_acc.acc_n,
                    lights,
                    flags,
                ]
                .into_iter()
                .enumerate()
                {
                    enc.setBuffer_offset_atIndex(Some(buf), 0, index);
                }
                enc.setBytes_length_atIndex(NonNull::from(prev).cast(), std::mem::size_of::<Params>(), 8);
                enc.setBytes_length_atIndex(NonNull::from(&bounds).cast(), std::mem::size_of_val(&bounds), 9);
            }
            // Replay the history decision on separate input sums, too.
            for q in [p, grid.params(p)] {
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::from(&q).cast(), std::mem::size_of::<Params>(), 10);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: q.width as usize,
                        height: q.height as usize,
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
            }
            enc.endEncoding();
            cb.commit();
            commands.push(cb);
            self.applied = true;
        }
        if self.applied {
            params.guide_mode |= 0x100;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, p: Params, acc: AnimAcc) -> Result<(), TraceFailure> {
        let Some(frame) = self.frame else { return Ok(()) };
        let n = p.width as usize * p.height as usize;
        let (mut used, mut guarded) = (0usize, 0usize);
        if self.applied {
            // The merge and all later readers have completed. Counts are
            // checked separately on both the film and sparse replay grid.
            let flags = self.decisions.as_ref().unwrap();
            let values = unsafe { std::slice::from_raw_parts(flags.contents().as_ptr().cast::<u8>(), n) };
            for &x in values {
                match x {
                    0 => (),
                    1 => used += 1,
                    2 => guarded += 1,
                    _ => return Err(TraceFailure::Incomplete("incomplete shutter prefix".into())),
                }
            }
        } else if self.bounds.overflow {
            guarded = n;
        }
        let fresh = n as u64 * 64 - used as u64 * u64::from(64 - self.prefix);
        eprintln!("stable_spp {fresh} {used} {guarded} {}", self.prefix);
        self.previous = Some((frame, p, acc));
        self.frame = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_aligned_opaque_uniform_budget_can_borrow() {
        let mut s = State {
            prefix: 12,
            frame: None,
            previous: None,
            bounds: MovingGlass::default(),
            decisions: None,
            applied: false,
        };
        for (width, samples, aperture, valid) in [
            (4, 64, 0., true),
            (1, 64, 0., false), // unsupported shutter or scene
            (8, 64, 0., false), // no packet boundary at the fresh prefix
            (4, 16, 0., false),
            (4, 64, 0.1, false),
        ] {
            s.applied = true;
            s.bounds.overflow = true;
            s.begin(7, width, samples, aperture);
            assert_eq!(s.frame, valid.then_some(7));
            assert!(!s.applied && !s.bounds.overflow);
            assert!(s.previous.is_none());
        }
    }
}
