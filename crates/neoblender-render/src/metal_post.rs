//! Experimental animation postprocess: identical temporal reprojection and
//! exact AgX LUT, but evaluated in one Metal dispatch on a dedicated queue.
use crate::metal_pt::{device_queue, AnimFrameGpu};
use crate::{temporal::CameraFrame, ImageBuffer};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{ffi::c_void, ptr::NonNull};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Camera {
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
}
impl From<CameraFrame> for Camera {
    fn from(c: CameraFrame) -> Self {
        let pack = |x: [f32; 3], w| [x[0], x[1], x[2], w];
        Self {
            eye: pack(c.eye, 0.),
            fwd: pack(c.fwd, 0.),
            right: pack(c.right, c.half_w),
            up: pack(c.up, c.half_h),
        }
    }
}
#[repr(C, align(16))]
struct Params {
    current: Camera,
    previous: Camera,
    size: [u32; 4],
    flags: [u32; 4],
    gamut: [[f32; 4]; 3],
    logs: [f32; 4],
}

pub(crate) struct MetalPost {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    width: u32,
    height: u32,
    lut_size: u32,
    lut: Buffer,
    gamut: [[f32; 4]; 3],
    logs: [f32; 4],
    current: [Buffer; 4],
    previous: [Buffer; 4],
    out: Buffer,
    rgba: Buffer,
    prev_cam: Option<CameraFrame>,
}
// Metal command queues/buffers use thread-safe reference counting. The ordered
// postprocess worker owns this state, with synchronous completion before reuse.
unsafe impl Send for MetalPost {}
fn copy<T: Copy>(dst: &Buffer, src: &[T]) {
    let bytes = std::mem::size_of_val(src);
    assert!(bytes <= dst.length());
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.contents().as_ptr().cast::<u8>(), bytes) };
}
impl MetalPost {
    pub(crate) fn new(width: u32, height: u32) -> Result<Self, String> {
        let (n, data, gamut, logs) = crate::tonemap::agx_gpu_lut().ok_or("exact AgX LUT unavailable")?;
        let (dev, _) = device_queue()?;
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(include_str!("metal_post.metal")), Some(&opts))
            .map_err(|e| e.localizedDescription().to_string())?;
        let f = lib
            .newFunctionWithName(&NSString::from_str("post_frame"))
            .ok_or("post function")?;
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| e.localizedDescription().to_string())?;
        let queue = dev.newCommandQueue().ok_or("post queue")?;
        let mk = |len| {
            dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .ok_or("post buffer")
        };
        let npx = (width as usize) * (height as usize);
        let lut = mk(std::mem::size_of_val(data))?;
        copy(&lut, data);
        let frames = || Ok::<_, String>([mk(npx * 12)?, mk(npx * 12)?, mk(npx * 12)?, mk(npx * 4)?]);
        Ok(Self {
            queue,
            pso,
            width,
            height,
            lut_size: n,
            lut,
            gamut,
            logs,
            current: frames()?,
            previous: frames()?,
            out: mk(npx * 12)?,
            rgba: mk(npx * 4)?,
            prev_cam: None,
        })
    }
    pub(crate) fn render(&mut self, frame: &AnimFrameGpu, cam: CameraFrame) -> Result<ImageBuffer, String> {
        let npx = self.width as usize * self.height as usize;
        if frame.hdr_color.len() != npx
            || frame.albedo.len() != npx
            || frame.normal.len() != npx
            || frame.depth.len() != npx
        {
            return Err("missing animation AOVs".into());
        }
        copy(&self.current[0], &frame.hdr_color);
        copy(&self.current[1], &frame.albedo);
        copy(&self.current[2], &frame.normal);
        copy(&self.current[3], &frame.depth);
        let prev = self.prev_cam.unwrap_or(cam);
        let p = Params {
            current: cam.into(),
            previous: prev.into(),
            size: [self.width, self.height, self.lut_size, self.prev_cam.is_some() as u32],
            flags: [(prev == cam) as u32, 1, 0, 0],
            gamut: self.gamut,
            logs: self.logs,
        };
        let cb = self.queue.commandBuffer().ok_or("post command buffer")?;
        let enc = cb.computeCommandEncoder().ok_or("post encoder")?;
        enc.setComputePipelineState(&self.pso);
        unsafe {
            enc.setBytes_length_atIndex(
                NonNull::new(&p as *const Params as *mut c_void).unwrap(),
                std::mem::size_of::<Params>(),
                0,
            );
            for (i, b) in self
                .current
                .iter()
                .chain(self.previous.iter())
                .chain([&self.lut, &self.out, &self.rgba])
                .enumerate()
            {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: npx,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return Err("Metal animation postprocess failed".into());
        }
        let mut image = ImageBuffer::new(self.width, self.height, [0, 0, 0, 255]);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.rgba.contents().as_ptr().cast::<u8>(),
                image.rgba.as_mut_ptr(),
                npx * 4,
            )
        };
        std::mem::swap(&mut self.out, &mut self.previous[0]);
        for i in 1..4 {
            std::mem::swap(&mut self.current[i], &mut self.previous[i]);
        }
        self.prev_cam = Some(cam);
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        temporal::TemporalFilter,
        tonemap::{display_rgba8, ViewTransform},
    };

    #[test]
    fn gpu_matches_cpu_animation_postprocess() {
        // Exact LUT is optional on machines without Blender installed.
        if !crate::tonemap::agx_is_exact() || device_queue().is_err() {
            return;
        }
        let (w, h) = (32, 24);
        let mut gpu = MetalPost::new(w, h).expect("Metal postprocess shader");
        let mut cpu = TemporalFilter::new(w as usize, h as usize);
        let mut cam = CameraFrame {
            eye: [0., -3., 1.],
            fwd: [0., 1., 0.],
            right: [1., 0., 0.],
            up: [0., 0., 1.],
            half_w: 0.6,
            half_h: 0.45,
        };
        let n = (w * h) as usize;
        for t in 0..4 {
            if t == 2 {
                cam.eye[0] += 0.03;
            }
            let frame = AnimFrameGpu {
                hdr_color: (0..n)
                    .map(|i| {
                        let x = (i % w as usize) as f32;
                        [0.03 + x * 0.03 + t as f32 * 0.01, 0.16 + x * 0.007, 0.4]
                    })
                    .collect(),
                albedo: (0..n)
                    .map(|i| {
                        if t >= 2 && i % (w as usize) < 8 {
                            [0.2, 0.4, 0.1]
                        } else {
                            [0.5; 3]
                        }
                    })
                    .collect(),
                normal: vec![[0., -1., 0.]; n],
                depth: (0..n)
                    .map(|i| {
                        if i % w as usize >= 24 {
                            65504.
                        } else if t >= 2 && i % (w as usize) < 8 {
                            2.
                        } else {
                            3.
                        }
                    })
                    .collect(),
            };
            let expected = cpu.filter_frame(
                &cam,
                &frame.hdr_color,
                frame.albedo.clone(),
                frame.normal.clone(),
                frame.depth.clone(),
            );
            let result = gpu.render(&frame, cam).expect("Metal postprocess dispatch");
            for (i, pixel) in result.rgba.chunks_exact(4).enumerate() {
                let reference = display_rgba8(expected[i], ViewTransform::AgX, 0.);
                for (a, b) in pixel.iter().zip(reference) {
                    assert!(a.abs_diff(b) <= 1, "frame {t}, pixel {i}: {pixel:?} vs {reference:?}");
                }
            }
        }
    }
}
