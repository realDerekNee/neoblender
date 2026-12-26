//! Experimental animation postprocess: identical temporal reprojection and
//! exact AgX LUT, but evaluated in one Metal dispatch on a dedicated queue.
pub(crate) mod shot;
pub(crate) mod transport;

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
    display: [f32; 4],
}

pub(crate) struct MetalPost {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_gpu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    width: u32,
    height: u32,
    lut_size: u32,
    lut: Buffer,
    gamut: [[f32; 4]; 3],
    logs: [f32; 4],
    display: [f32; 4],
    current: [Buffer; 4],
    previous: [Buffer; 4],
    out: Buffer,
    rgba: Buffer,
    prev_cam: Option<CameraFrame>,
    lens: crate::temporal::LensHistory,
}
// Metal command queues/buffers use thread-safe reference counting. The ordered
// postprocess worker owns this state, with synchronous completion before reuse.
unsafe impl Send for MetalPost {}
fn copy<T: Copy>(dst: &Buffer, src: &[T]) {
    let bytes = std::mem::size_of_val(src);
    assert!(bytes <= dst.length());
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.contents().as_ptr().cast::<u8>(), bytes) };
}
const PRECOMPILED_POST_LIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal_post.metallib"));

fn load_post_library(dev: &ProtocolObject<dyn MTLDevice>) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
    #[allow(clippy::const_is_empty)]
    if !PRECOMPILED_POST_LIB.is_empty() {
        let dir = std::env::temp_dir().join("neoblender-metallib");
        if std::fs::create_dir_all(&dir).is_ok() {
            let mut h: u64 = 0xcbf29ce484222325;
            for &b in PRECOMPILED_POST_LIB {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
            let path = dir.join(format!("metal_post_{h:016x}.metallib"));
            if !path.exists() {
                let tmp = dir.join(format!("metal_post_{h:016x}_{}.tmp", std::process::id()));
                if std::fs::write(&tmp, PRECOMPILED_POST_LIB).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            }
            let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
            if let Ok(lib) = dev.newLibraryWithURL_error(&url) {
                return Ok(lib);
            }
        }
    }
    let opts = MTLCompileOptions::new();
    opts.setMathMode(MTLMathMode::Safe);
    dev.newLibraryWithSource_options_error(&NSString::from_str(include_str!("metal_post.metal")), Some(&opts))
        .map_err(|e| e.localizedDescription().to_string())
}

impl MetalPost {
    pub(crate) fn prepare_lens(&mut self, lens: [f32; 2]) {
        if self.lens.changed(lens) {
            self.prev_cam = None;
        }
    }

    pub(crate) fn new(width: u32, height: u32) -> Result<Self, String> {
        let (n, data, gamut, logs) = crate::tonemap::agx_gpu_lut().ok_or("exact AgX LUT unavailable")?;
        let (dev, _) = device_queue()?;
        let lib = load_post_library(&dev)?;
        let f = lib
            .newFunctionWithName(&NSString::from_str("post_frame"))
            .ok_or("post function")?;
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| e.localizedDescription().to_string())?;
        let fg = lib
            .newFunctionWithName(&NSString::from_str("post_frame_gpu"))
            .ok_or("post_frame_gpu function")?;
        let pso_gpu = dev
            .newComputePipelineStateWithFunction_error(&fg)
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
            pso_gpu,
            width,
            height,
            lut_size: n,
            lut,
            gamut,
            logs,
            display: [1., 0., 0., 0.],
            current: frames()?,
            previous: frames()?,
            out: mk(npx * 12)?,
            rgba: mk(npx * 4)?,
            prev_cam: None,
            lens: Default::default(),
        })
    }
    /// Unsupported transforms fall back to the shared CPU display function.
    /// Punchy is registered by the optional studio look module.
    pub(crate) fn set_display(&mut self, view: crate::ViewTransform, exposure: f32) -> bool {
        let Some(display) = Self::display_params(view, exposure) else {
            return false;
        };
        self.display = display;
        true
    }

    pub(crate) fn display_params(view: crate::ViewTransform, exposure: f32) -> Option<[f32; 4]> {
        let mode = match view {
            crate::ViewTransform::AgX => 0.,
            crate::ViewTransform::Neutral => 1.,
            v if Some(v) == crate::ViewTransform::from_str_loose("agx-punchy") => 2.,
            _ => return None,
        };
        Some([exposure.exp2(), mode, 0., 0.])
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
        self.submit_frame(cam, true, 0.)
    }

    /// The bidirectional filter already resolved the HDR frame. Avoid a
    /// second temporal blend, uploading guides or another history rotation.
    pub(crate) fn display_only(
        &mut self,
        hdr: &[[f32; 3]],
        cam: CameraFrame,
        vignette: f32,
    ) -> Result<ImageBuffer, String> {
        if hdr.len() != self.width as usize * self.height as usize {
            return Err("invalid display size".into());
        }
        copy(&self.current[0], hdr);
        self.submit_frame(cam, false, vignette)
    }

    fn submit_frame(&mut self, cam: CameraFrame, temporal: bool, vignette: f32) -> Result<ImageBuffer, String> {
        let npx = self.width as usize * self.height as usize;
        let prev = self.prev_cam.unwrap_or(cam);
        let mut display = self.display;
        display[2] = vignette;
        let p = Params {
            current: cam.into(),
            previous: prev.into(),
            size: [self.width, self.height, self.lut_size, self.prev_cam.is_some() as u32],
            flags: [(prev == cam) as u32, temporal as u32, 0, 0],
            gamut: self.gamut,
            logs: self.logs,
            display,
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
        if !temporal {
            return Ok(image);
        }
        std::mem::swap(&mut self.out, &mut self.previous[0]);
        for i in 1..4 {
            std::mem::swap(&mut self.current[i], &mut self.previous[i]);
        }
        self.prev_cam = Some(cam);
        Ok(image)
    }

    /// Encode zero-copy GPU temporal reprojection + exact AgX tonemapping directly onto `cb`
    /// right after `metal_nn` (or tracer when `!denoise`), writing `rgba_dst` (one RGBA plane, or three for stage diagnostics).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gpu(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        curr_nn: Option<&Buffer>,
        acc_c: &Buffer,
        acc_a: &Buffer,
        acc_n: &Buffer,
        inv: f32,
        hist_weight: f32,
        cam: CameraFrame,
        temporal: bool,
        stage_dump: bool,
        rgba_dst: &Buffer,
    ) -> Result<(), String> {
        let npx = self.width as usize * self.height as usize;
        let prev = self.prev_cam.unwrap_or(cam);
        let mut logs = self.logs;
        logs[2] = inv;
        logs[3] = hist_weight;
        let p = Params {
            current: cam.into(),
            previous: prev.into(),
            size: [self.width, self.height, self.lut_size, self.prev_cam.is_some() as u32],
            flags: [
                (prev == cam) as u32,
                temporal as u32,
                curr_nn.is_none() as u32,
                stage_dump as u32,
            ],
            gamut: self.gamut,
            logs,
            display: self.display,
        };
        if rgba_dst.length() < npx * if stage_dump { 12 } else { 4 } {
            return Err("undersized animation post buffer".into());
        }
        let curr_buf = curr_nn.unwrap_or(&self.out);
        let enc = cb.computeCommandEncoder().ok_or("post_gpu encoder")?;
        enc.setComputePipelineState(&self.pso_gpu);
        unsafe {
            enc.setBytes_length_atIndex(
                NonNull::new(&p as *const Params as *mut c_void).unwrap(),
                std::mem::size_of::<Params>(),
                0,
            );
            let bufs: [&Buffer; 14] = [
                curr_buf,
                acc_c,
                acc_a,
                acc_n,
                &self.previous[0],
                &self.previous[1],
                &self.previous[2],
                &self.previous[3],
                &self.lut,
                &self.current[0],
                &self.current[1],
                &self.current[2],
                &self.current[3],
                rgba_dst,
            ];
            for (i, b) in bufs.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(*b), 0, i + 1);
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
        for i in 0..4 {
            std::mem::swap(&mut self.current[i], &mut self.previous[i]);
        }
        self.prev_cam = Some(cam);
        Ok(())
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
        if !crate::tonemap::agx_is_exact() {
            eprintln!("Skipping Metal postprocess comparison without the exact AgX LUT");
            return;
        }
        if let Err(reason) = device_queue() {
            eprintln!("Skipping Metal postprocess comparison without a device queue ({reason})");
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
                        // One-pixel oblique highlights, both unchanged and in
                        // motion, exercise the supported-peak history envelope.
                        let x = i % w as usize;
                        let y = i / w as usize;
                        // A persistent pin light, a single-frame flash and a
                        // disocclusion with no valid temporal evidence.
                        if (x, y) == (21, 8) || (t, x, y) == (1, 18, 14) || (t, x, y) == (2, 4, 5) {
                            return [4.0, 1.0, 0.25];
                        }
                        if x == 11 + y / 4 + t / 2 {
                            return [2.0, 0.78, 0.12];
                        }
                        let x = x as f32;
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
            let (view, exposure) = match t {
                1 => (ViewTransform::Neutral, 0.7),
                2 => (ViewTransform::AgX, -1.5),
                3 => (
                    ViewTransform::from_str_loose("agx-punchy").unwrap_or(ViewTransform::Neutral),
                    -0.4,
                ),
                _ => (ViewTransform::AgX, 0.),
            };
            assert!(gpu.set_display(view, exposure));
            let result = gpu.render(&frame, cam).expect("Metal postprocess dispatch");
            for (i, pixel) in result.rgba.chunks_exact(4).enumerate() {
                let reference = display_rgba8(expected[i], view, exposure);
                for (a, b) in pixel.iter().zip(reference) {
                    assert!(a.abs_diff(b) <= 1, "frame {t}, pixel {i}: {pixel:?} vs {reference:?}");
                }
            }
        }
    }
}
