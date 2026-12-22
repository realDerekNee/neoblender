//! Native wavefront sampling uses the resolved linear film, the class A
//! sum accumulated by wf_resolve, and the same error/filter as instances.
use super::*;

/// Native wavefront accumulators, including the optional specular guide
/// replacement, hold world-space normals. Project once at the film boundary.
/// Keep the length of the mean (coverage) and the zero vector for misses.
pub(super) fn camera_normals(pixels: &mut [[f32; 3]], axes: [[f32; 3]; 3]) {
    use rayon::prelude::*;
    pixels.par_iter_mut().with_min_len(32768).for_each(|pixel| {
        let [x, y, z] = *pixel;
        *pixel = axes.map(|[a, b, c]| a * x + b * y + c * z);
    });
}

#[test]
fn native_guide_uses_camera_forward_and_preserves_coverage() {
    let mut pixels = [[0., 0., 1.], [0., 0., -0.5], [0.; 3]];
    camera_normals(&mut pixels, [[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]]);
    assert_eq!(pixels, [[0., 0., -1.], [0., 0., 0.5], [0.; 3]]);
    // Looking down +X with Z up. This must rotate the basis, not just flip Z.
    let mut tilted = [[0.25, -0.5, 0.125], [-1., 0., 0.]];
    camera_normals(&mut tilted, [[0., -1., 0.], [0., 0., 1.], [1., 0., 0.]]);
    assert_eq!(tilted, [[0.5, 0.125, 0.25], [0., 0., -1.]]);
}

use crate::camera_sampling::{Sampling, STEP};
const HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define NB_NATIVE_CAMERA 1
struct Batch { uint w,h,hasBeam; };
"#;

const CHECK: &str = r#"
kernel void check_camera(constant Batch &b [[buffer(1)]], constant float2 &config [[buffer(2)]],
                         device const float4 *direct [[buffer(3)]],
                         device const float4 *sum [[buffer(4)]], device const float4 *counts [[buffer(5)]],
                         device float4 *classA [[buffer(14)]], device const uint *active [[buffer(25)]],
                         uint2 xy [[thread_position_in_grid]]) {
    uint i = xy.y*b.w + xy.x;
    float n = counts[i].w;
    // A deterministic beam contributes equally to both halves.
    float3 beam = b.hasBeam ? direct[i].xyz * n : float3(0.f);
    classA[i].w = float(active[i] != 0u &&
        camera_unconverged(sum[i].xyz + beam, classA[i].xyz + 0.5f * beam, n, config));
}
"#;

pub(super) struct Kernels {
    check: Pso,
    filter: Pso,
}
impl Kernels {
    fn compile(g: &Gpu) -> Result<Self, String> {
        let source = format!(
            "{HEADER}\n{}\n{CHECK}",
            include_str!("../huge/instanced/adaptive.metal")
        );
        let lib = g
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
            .map_err(|e| format!("shared camera source: {}", e.localizedDescription()))?;
        let make = |name: &str| -> Result<Pso, String> {
            let f = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("missing {name}"))?;
            g.dev
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| format!("{name}: {}", e.localizedDescription()))
        };
        Ok(Self {
            check: make("check_camera")?,
            filter: make("filter_camera")?,
        })
    }
}

pub(super) struct Camera<'a> {
    kernels: Option<&'a Kernels>,
    pub(super) plan: Sampling,
}

impl<'a> Camera<'a> {
    pub(super) fn new(g: &'a Gpu, spp: u32, goal: f32) -> Result<Self, String> {
        let plan = Sampling::request(spp, goal)?;
        let kernels = if plan.first < spp {
            Some(
                g.wf_common()?
                    .camera
                    .get_or_init(|| Kernels::compile(g))
                    .as_ref()
                    .map_err(Clone::clone)?,
            )
        } else {
            None
        };
        Ok(Self { kernels, plan })
    }

    pub(super) fn limit(&self, start: u32, count: u32) -> u32 {
        count.min(STEP - start % STEP)
    }

    pub(super) fn encode(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        p: &Params,
        rows: usize,
        color: &Buffer,
        counts: &Buffer,
        mask: &AdaptiveGpu,
        beam: Option<&Buffer>,
    ) {
        if p.replay_offset as usize + rows != p.height as usize || !self.plan.check(p.sample_start + p.sample_count) {
            return;
        }
        let kernels = self.kernels.unwrap();
        let grid = MTLSize {
            width: p.width as usize,
            height: p.height as usize,
            depth: 1,
        };
        let tg = MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        };
        let values = [p.width, p.height, u32::from(beam.is_some())];
        let config = self.plan.params();
        enc.setComputePipelineState(&kernels.check);
        // Matching Batch struct and float2. The in-order encoder consumes the
        // full resolution after all strips have been resolved, before raygen.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&values).cast(), 12, 1);
            enc.setBytes_length_atIndex(NonNull::from(&config).cast(), 8, 2);
            enc.setBuffer_offset_atIndex(Some(beam.unwrap_or(color)), 0, 3);
            enc.setBuffer_offset_atIndex(Some(color), 0, 4);
            enc.setBuffer_offset_atIndex(Some(counts), 0, 5);
            enc.setBuffer_offset_atIndex(Some(&mask.half_sum), 0, 14);
            enc.setBuffer_offset_atIndex(Some(&mask.active), 0, 25);
        }
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
        enc.setComputePipelineState(&kernels.filter);
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
    }

    pub(super) fn verify(&self, p: &Params, counts: &Buffer) -> Result<(), String> {
        // Read only after the last command buffer has completed.
        let n = (p.width * p.height) as usize;
        let actual = unsafe { std::slice::from_raw_parts(counts.contents().as_ptr().cast::<[f32; 4]>(), n) };
        if actual.iter().any(|a| a[3] != (a[3] as u32) as f32) {
            return Err("invalid per-pixel sample count".into());
        }
        let mut receipt = self.plan.summary(actual.iter().map(|a| a[3] as u32))?;
        receipt["estimator"] = serde_json::json!("cycles_half");
        eprintln!("CAMERA_RECEIPT {receipt}");
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the local Metal queue"]
fn camera_mask_matches_half_buffer_error_and_separable_dilation() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let (w, h) = (11u32, 9u32);
        let n = (w * h) as usize;
        let camera = Camera::new(g, 128, 0.01).unwrap();
        assert_eq!(camera.plan.first, 80);
        let mut mask = AdaptiveGpu::new(g, n, false).unwrap();
        let color = buf_with(&g.dev, &vec![[20_f32, 0., 0., 0.]; n]).unwrap();
        let counts = buf_with(&g.dev, &vec![[0_f32, 0., 0., 80.]; n]).unwrap();
        let beam = buf_with(&g.dev, &vec![[4_f32, 0., 0., 0.]; n]).unwrap();
        let mut half = vec![[10_f32, 0., 0., 0.]; n];
        // At I=0.25 and threshold 5*0.01 the allowed difference
        // in 80 samples is 2.0004. Cross-channel errors cannot cancel.
        half[0][0] = 8.99;
        half[5] = [9.49, 0.51, 0., 0.];
        half[n - 1][0] = 9.01;
        for (end, direct) in [(64, false), (80, false), (96, false), (112, true)] {
            if end == 96 {
                half.fill([10., 0., 0., 0.]);
                half[1][0] = 8.;
                // A paused pixel has no new sample and must not start a
                // second dilation. The active neighbour can revive pixel 2.
                half[n - 1][0] = 0.;
            }
            mask.half_sum = buf_with(&g.dev, &half).unwrap();
            let cb = g.queue.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            for (first, rows) in [(0, 4), (4, 5)] {
                let p = Params {
                    width: w,
                    height: h,
                    sample_start: end - 4,
                    sample_count: 4,
                    replay_offset: first,
                    ..Default::default()
                };
                camera.encode(&enc, &p, rows, &color, &counts, &mask, direct.then_some(&beam));
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            let elapsed = (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.;
            eprintln!("check at {end} spp, GPU {elapsed:.3} ms");
            assert!((0.0..crate::metal_budget::LIMIT_MS).contains(&elapsed));
            // SAFETY: this is a shared buffer, read only after completion.
            let active = unsafe { std::slice::from_raw_parts(mask.active.contents().as_ptr().cast::<u32>(), n) };
            for (i, &v) in active.iter().enumerate() {
                let (x, y) = (i % w as usize, i / w as usize);
                let expected = match end {
                    64 => true,
                    80 => y <= 1 && (x <= 1 || (4..=6).contains(&x)),
                    96 => y <= 1 && x <= 2,
                    112 => false, // equal deterministic energy in both halves
                    _ => unreachable!(),
                };
                assert_eq!(v, u32::from(expected), "end={end} pixel=({x},{y})");
            }
        }
    });
}
