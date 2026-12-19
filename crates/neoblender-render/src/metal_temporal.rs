//! Bidirectional reprojection. Scene and AS are borrowed from the incremental
//! trace. The window holds four lighting observations or five moving views.
use super::*;
use crate::temporal::CameraFrame;

#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
}
impl From<CameraFrame> for View {
    fn from(c: CameraFrame) -> Self {
        Self {
            eye: v4(c.eye, 0.),
            fwd: v4(c.fwd, 0.),
            right: v4(c.right, c.half_w),
            up: v4(c.up, c.half_h),
        }
    }
}
#[repr(C)]
struct Inputs {
    camera: View,
    left: View,
    right: View,
    before: View,
    after: View,
    size: [u32; 4],
    weights: [f32; 4],
}
pub(crate) struct Key {
    view: View,
    color: Buffer,
    depth: Buffer,
    worlds: Buffer,
    inverse: Buffer,
    smooth: Option<(Buffer, u32, u32)>,
}
#[derive(Clone, Copy)]
pub(crate) struct Neighbors<'a> {
    pub left: &'a Key,
    pub right: &'a Key,
    pub before: &'a Key,
    pub after: &'a Key,
    pub weights: [f32; 4],
}

impl GpuAnimSession {
    pub(crate) fn supports_temporal_queue(&self) -> bool {
        self.texture_data.is_none() && !self.has_transparent && self.group_slot[0].is_some()
    }
}

pub(crate) struct Resolve {
    w: u32,
    h: u32,
    flags: Buffer,
    previous: Option<Buffer>,
    visibility: Pso,
    reconstruct: Pso,
    classify: Pso,
    motion: Pso,
    lighting: Pso,
    forecast: Buffer,
    corrected: Buffer,
    work: Buffer,
    result: Buffer,
    count: Buffer,
    indices: Buffer,
}
fn alloc(g: &Gpu, bytes: usize) -> Result<Buffer, String> {
    g.dev
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| "temporal buffer allocation failed".to_string())
}

impl Resolve {
    pub(crate) fn new(session: &GpuAnimSession, w: u32, h: u32, flags: &[u32]) -> Result<Self, String> {
        let g = session.g;
        let n = w as usize * h as usize;
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        let lib = g
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(include_str!("metal_temporal.metal")), Some(&opts))
            .map_err(|e| e.localizedDescription().to_string())?;
        let pipeline = |name: &str| -> Result<Pso, String> {
            let f = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or("temporal function missing")?;
            g.dev
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| e.localizedDescription().to_string())
        };
        Ok(Self {
            w,
            h,
            flags: buf_with(&g.dev, flags).ok_or("temporal object flags")?,
            previous: None,
            visibility: pipeline("primary_depth")?,
            reconstruct: pipeline("resolve_frame")?,
            classify: pipeline("find_detail")?,
            motion: pipeline("motion_filter")?,
            lighting: pipeline("light_residual")?,
            forecast: alloc(g, n * 16)?,
            corrected: alloc(g, n * 12)?,
            work: alloc(g, n * 16)?,
            result: alloc(g, n * 12)?,
            count: alloc(g, 4)?,
            indices: alloc(g, n * 4)?,
        })
    }

    fn count(&self) -> Result<usize, String> {
        let live = unsafe { self.count.contents().as_ptr().cast::<u32>().read() } as usize;
        (live <= self.w as usize * self.h as usize)
            .then_some(live)
            .ok_or_else(|| "invalid temporal queue count".into())
    }

    pub(crate) fn observation(
        &mut self,
        s: &mut GpuAnimSession,
        camera: &Camera,
        cam: CameraFrame,
        worlds: &[[[f32; 4]; 3]],
        inverse: &[[[f32; 4]; 3]],
        budget: Budget,
        seed: u32,
        custom: bool,
    ) -> Result<(Key, usize, AnimFrameGpu), String> {
        let d = alloc(s.g, self.w as usize * self.h as usize * 16)?;
        let inverse = buf_with(&s.g.dev, inverse).ok_or("temporal inverses")?;
        let worlds = buf_with(&s.g.dev, worlds).ok_or("temporal transforms")?;
        let smooth = if budget.coarse > 0 {
            let width = (self.w / budget.divisor).max(4);
            let height = (self.h / budget.divisor).max(4);
            let small = s
                .trace_substep(
                    camera,
                    None,
                    crate::pathtracer::Window::full(width, height),
                    0,
                    budget.coarse,
                    budget.coarse,
                    seed ^ 0x71fa3f24,
                    true,
                    false,
                    None,
                    true,
                    false,
                    false,
                    false,
                    None,
                )
                .map_err(|e| e.to_string())?
                .ok_or("missing radiance guide")?
                .finish()?;
            Some((
                buf_with(&s.g.dev, &small.hdr_color).ok_or("illumination buffer")?,
                width,
                height,
            ))
        } else {
            None
        };
        self.run(s, cam, &d, None, Some(budget.stratum), smooth.as_ref())?;
        if matches!(budget.stratum, Stratum::Moving | Stratum::MovingAndEdges) {
            self.previous = Some(d.clone());
        }
        let live = self.count()?;
        let samples = if live == 0 { budget.prefix } else { budget.detail };
        let pass = (live > 0 && samples > budget.prefix).then_some(Repair {
            indices: &self.indices,
            live,
            image: None,
            prefix: budget.prefix,
        });
        // With inv=0 the resident network normalises each pixel by its own
        // path count. Only explicit external denoisers read back the guides.
        let f = s
            .trace_substep(
                camera,
                None,
                crate::pathtracer::Window::full(self.w, self.h),
                0,
                samples,
                samples,
                seed,
                true,
                custom,
                pass,
                true,
                custom,
                false,
                false,
                None,
            )
            .map_err(|e| e.to_string())?
            .ok_or("no temporal observation")?
            .finish()?;
        let key = Key {
            view: cam.into(),
            smooth,
            color: alloc(s.g, self.w as usize * self.h as usize * 12)?,
            depth: d,
            worlds,
            inverse,
        };
        Ok((key, live, f))
    }

    pub(crate) fn motion<'a>(
        &'a mut self,
        s: &mut GpuAnimSession,
        cam: CameraFrame,
        keys: Neighbors<'_>,
        center: &Key,
    ) -> Result<(&'a [[f32; 3]], usize), String> {
        unsafe {
            self.count.contents().as_ptr().cast::<u32>().write(0);
        }
        let mut p = self.params(cam, Some(keys));
        if let Some((_, w, h)) = &center.smooth {
            p.size[2] = *w;
            p.size[3] = *h;
        }
        let cb = s.g.queue.commandBuffer().ok_or("motion command")?;
        let enc = cb.computeCommandEncoder().ok_or("motion encoder")?;
        enc.setComputePipelineState(&self.motion);
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<Inputs>(), 0);
        }
        for (i, b) in [
            &center.depth,
            &center.color,
            &keys.left.depth,
            &keys.left.color,
            &keys.right.depth,
            &keys.right.color,
            &keys.before.depth,
            &keys.before.color,
            &keys.after.depth,
            &keys.after.color,
            &center.inverse,
            &keys.left.worlds,
            &keys.right.worlds,
            &keys.before.worlds,
            &keys.after.worlds,
            &self.result,
            &self.count,
            center.smooth.as_ref().map_or(&center.color, |v| &v.0),
            keys.left.smooth.as_ref().map_or(&keys.left.color, |v| &v.0),
            keys.right.smooth.as_ref().map_or(&keys.right.color, |v| &v.0),
            keys.before.smooth.as_ref().map_or(&keys.before.color, |v| &v.0),
            keys.after.smooth.as_ref().map_or(&keys.after.color, |v| &v.0),
        ]
        .into_iter()
        .enumerate()
        {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        let grid = MTLSize {
            width: self.w as usize,
            height: self.h as usize,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(
            grid,
            MTLSize {
                width: 16,
                height: 8,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        wait_anim_trace(std::slice::from_ref(&cb), &s.pending_as)?;
        s.profile_trace(std::slice::from_ref(&cb));
        Ok((
            unsafe {
                std::slice::from_raw_parts(
                    self.result.contents().as_ptr().cast::<[f32; 3]>(),
                    grid.width * grid.height,
                )
            },
            self.count()?,
        ))
    }

    pub(crate) fn filter<'a>(
        &'a mut self,
        session: &mut GpuAnimSession,
        cam: CameraFrame,
        neighbors: Neighbors<'_>,
        samples: u32,
        seed: u32,
    ) -> Result<(&'a [[f32; 3]], usize), String> {
        let n = self.w as usize * self.h as usize;
        // Only one thread can own this pass. Both GPU commands complete
        // before CPU access; the image borrow expires before the next pass.
        self.run(session, cam, &self.work, Some(neighbors), None, None)?;
        let live = self.count()?;
        let image = unsafe { std::slice::from_raw_parts_mut(self.result.contents().as_ptr().cast::<[f32; 3]>(), n) };
        if live > 0 {
            let camera = Camera {
                eye: cam.eye,
                fwd: cam.fwd,
                right: cam.right,
                up: cam.up,
                half_w: cam.half_w,
                half_h: cam.half_h,
                aperture: 0.,
                focus: 1.,
            };
            let repair = Repair {
                indices: &self.indices,
                live,
                image: Some(image),
                prefix: 0,
            };
            session
                .trace_substep(
                    &camera,
                    None,
                    crate::pathtracer::Window::full(self.w, self.h),
                    0,
                    samples,
                    samples,
                    seed,
                    false,
                    true,
                    Some(repair),
                    false,
                    false,
                    false,
                    false,
                    None,
                )
                .map_err(|e| e.to_string())?;
        }
        if neighbors.weights[3] > 0. || live == 0 {
            return Ok((image, live));
        }
        let p = self.params(cam, Some(neighbors));
        let cb = session.g.queue.commandBuffer().ok_or("residual command")?;
        let enc = cb.computeCommandEncoder().ok_or("residual encoder")?;
        enc.setComputePipelineState(&self.lighting);
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<Inputs>(), 0);
        }
        for (i, b) in [
            &self.work,
            &self.forecast,
            &self.result,
            &self.corrected,
            &neighbors.left.color,
            &neighbors.right.color,
        ]
        .into_iter()
        .enumerate()
        {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        let grid = MTLSize {
            width: self.w as usize,
            height: self.h as usize,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(
            grid,
            MTLSize {
                width: 16,
                height: 8,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        wait_anim_trace(std::slice::from_ref(&cb), &session.pending_as)?;
        session.profile_trace(std::slice::from_ref(&cb));
        Ok((
            unsafe { std::slice::from_raw_parts(self.corrected.contents().as_ptr().cast::<[f32; 3]>(), n) },
            live,
        ))
    }

    fn params(&self, cam: CameraFrame, pair: Option<Neighbors<'_>>) -> Inputs {
        Inputs {
            camera: cam.into(),
            left: pair.map_or(cam.into(), |v| v.left.view),
            right: pair.map_or(cam.into(), |v| v.right.view),
            before: pair.map_or(cam.into(), |v| v.before.view),
            after: pair.map_or(cam.into(), |v| v.after.view),
            size: [self.w, self.h, 0, 0],
            weights: pair.map_or([0.; 4], |v| v.weights),
        }
    }

    fn run(
        &self,
        s: &mut GpuAnimSession,
        cam: CameraFrame,
        depth: &Buffer,
        pair: Option<Neighbors<'_>>,
        classify: Option<Stratum>,
        guide: Option<&(Buffer, u32, u32)>,
    ) -> Result<(), String> {
        let slot = s.group_slot[0].ok_or("temporal depth requires opaque geometry")?;
        unsafe { self.count.contents().as_ptr().cast::<u32>().write(0) };
        let mut p = self.params(cam, pair);
        // Observation and reconstruction use separate passes. A guide is only
        // bound while finding high-variance pixels in the current observation.
        if let Some((_, w, h)) = guide {
            p.weights[0] = *w as f32;
            p.weights[1] = *h as f32;
        }
        p.size[2] = classify.map_or(0, |b| b as u32);
        p.size[3] = u32::from(classify.is_some() && self.previous.is_some());
        let cb = s.g.queue.commandBuffer().ok_or("temporal command")?;
        let enc = cb.computeCommandEncoder().ok_or("temporal encoder")?;
        let grid = MTLSize {
            width: self.w as usize,
            height: self.h as usize,
            depth: 1,
        };
        let group = MTLSize {
            width: 16,
            height: 8,
            depth: 1,
        };
        enc.setComputePipelineState(&self.visibility);
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<Inputs>(), 0);
            enc.setBuffer_offset_atIndex(Some(depth), 0, 1);
            enc.setAccelerationStructure_atBufferIndex(Some(&s.accels[slot]), 2);
            enc.setBuffer_offset_atIndex(Some(&s.b_p2t), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&s.b_tris), 0, 4);
            enc.setBuffer_offset_atIndex(Some(guide.map_or(&s.b_tris, |g| &g.0)), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&self.flags), 0, 5);
        }
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
        if classify.is_some() {
            enc.setComputePipelineState(&self.classify);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.flags), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&self.count), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&self.indices), 0, 4);
                enc.setBuffer_offset_atIndex(Some(self.previous.as_ref().unwrap_or(depth)), 0, 5);
            }
            enc.dispatchThreads_threadsPerThreadgroup(grid, group);
        }
        if let Some(keys) = pair {
            let (l, r) = (keys.left, keys.right);
            enc.setComputePipelineState(&self.reconstruct);
            for (i, b) in [
                &l.color,
                &r.color,
                &l.depth,
                &r.depth,
                &self.count,
                &self.result,
                &self.indices,
                &keys.before.color,
                &keys.after.color,
                &keys.before.depth,
                &keys.after.depth,
                &self.forecast,
            ]
            .into_iter()
            .enumerate()
            {
                unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i + 2) };
            }
            enc.dispatchThreads_threadsPerThreadgroup(grid, group);
        }
        enc.endEncoding();
        cb.commit();
        wait_anim_trace(std::slice::from_ref(&cb), &s.pending_as)?;
        s.profile_trace(std::slice::from_ref(&cb));
        Ok(())
    }
}

// The queue contains at most one index per output pixel. The wavefront
// kernels already support compact launches with physical pixel coordinates.
pub(crate) struct Repair<'a> {
    pub(super) indices: &'a Buffer,
    pub(super) live: usize,
    pub(super) prefix: u32,
    image: Option<&'a mut [[f32; 3]]>,
}
impl Repair<'_> {
    pub(super) fn finish(self, acc: &Buffer, samples: u32) {
        let image = self.image.expect("repair requires a target");
        // The trace fence is complete; the caller still owns the pool lock.
        let ids = unsafe { std::slice::from_raw_parts(self.indices.contents().as_ptr().cast::<u32>(), self.live) };
        let colors = unsafe { std::slice::from_raw_parts(acc.contents().as_ptr().cast::<[f32; 4]>(), image.len()) };
        let scale = 1. / samples as f32;
        for &i in ids {
            let c = colors[i as usize];
            image[i as usize] = [c[0] * scale, c[1] * scale, c[2] * scale];
        }
    }
}

// Values shared with find_detail in metal_temporal.metal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Stratum {
    Static = 0,
    Moving = 1,
    MovingAndEdges = 2,
    Fine = 3,
}

#[derive(Clone, Copy)]
pub(crate) struct Budget {
    pub prefix: u32,
    pub detail: u32,
    pub stratum: Stratum,
    pub coarse: u32,
    pub divisor: u32,
}
impl Key {
    pub(crate) fn upload(&mut self, image: &[[f32; 3]]) {
        assert_eq!(self.color.length(), std::mem::size_of_val(image));
        // The new observation has no readers until publication to the window.
        unsafe {
            std::ptr::copy_nonoverlapping(image.as_ptr(), self.color.contents().as_ptr().cast(), image.len());
        }
    }
    pub(crate) fn image(&self) -> &[[f32; 3]] {
        unsafe { std::slice::from_raw_parts(self.color.contents().as_ptr().cast(), self.color.length() / 12) }
    }
}
