//! Bidirectional reprojection. Scene and AS are borrowed from the incremental
//! trace. A bounded four-frame window supports nonuniform lighting changes.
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
}
#[derive(Clone, Copy)]
pub(crate) struct Neighbors<'a> {
    pub left: &'a Key,
    pub right: &'a Key,
    pub before: &'a Key,
    pub after: &'a Key,
    pub weights: [f32; 4],
}

pub(crate) struct Resolve {
    w: u32,
    h: u32,
    visibility: Pso,
    reconstruct: Pso,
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
    pub(crate) fn new(session: &GpuAnimSession, w: u32, h: u32) -> Result<Self, String> {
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
            visibility: pipeline("primary_depth")?,
            reconstruct: pipeline("resolve_frame")?,
            work: alloc(g, n * 4)?,
            result: alloc(g, n * 12)?,
            count: alloc(g, 4)?,
            indices: alloc(g, n * 4)?,
        })
    }

    pub(crate) fn key(
        &self,
        session: &mut GpuAnimSession,
        cam: CameraFrame,
        image: &[[f32; 3]],
    ) -> Result<Key, String> {
        if image.len() != self.w as usize * self.h as usize {
            return Err("invalid temporal key".into());
        }
        let d = alloc(session.g, self.w as usize * self.h as usize * 4)?;
        let color = buf_with(&session.g.dev, image).ok_or("temporal color buffer")?;
        self.run(session, cam, &d, None)?;
        Ok(Key {
            view: cam.into(),
            color,
            depth: d,
        })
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
        unsafe { self.count.contents().as_ptr().cast::<u32>().write(0) };
        self.run(session, cam, &self.work, Some(neighbors))?;
        let live = unsafe { self.count.contents().as_ptr().cast::<u32>().read() } as usize;
        if live > n {
            return Err("invalid temporal repair count".into());
        }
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
                image,
            };
            session.trace_substep(
                &camera,
                None,
                self.w,
                self.h,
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
                None,
            )?;
        }
        Ok((image, live))
    }

    fn run(
        &self,
        s: &mut GpuAnimSession,
        cam: CameraFrame,
        depth: &Buffer,
        pair: Option<Neighbors<'_>>,
    ) -> Result<(), String> {
        let slot = s.group_slot[0].ok_or("temporal depth requires opaque geometry")?;
        let p = Inputs {
            camera: cam.into(),
            left: pair.map_or(cam.into(), |v| v.left.view),
            right: pair.map_or(cam.into(), |v| v.right.view),
            before: pair.map_or(cam.into(), |v| v.before.view),
            after: pair.map_or(cam.into(), |v| v.after.view),
            size: [self.w, self.h, 0, 0],
            weights: pair.map_or([0.; 4], |v| v.weights),
        };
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
        }
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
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
    image: &'a mut [[f32; 3]],
}
impl Repair<'_> {
    pub(super) fn finish(self, acc: &Buffer, samples: u32) {
        // The trace fence is complete; the caller still owns the pool lock.
        let ids = unsafe { std::slice::from_raw_parts(self.indices.contents().as_ptr().cast::<u32>(), self.live) };
        let colors =
            unsafe { std::slice::from_raw_parts(acc.contents().as_ptr().cast::<[f32; 4]>(), self.image.len()) };
        let scale = 1. / samples as f32;
        for &i in ids {
            let c = colors[i as usize];
            self.image[i as usize] = [c[0] * scale, c[1] * scale, c[2] * scale];
        }
    }
}
