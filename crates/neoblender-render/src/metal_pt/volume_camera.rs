//! Bind the instanced camera's pilot and allocation kernels to native
//! wavefront paths. There is no second estimator or CPU allocation rule.
//! The camera plans four lanes at a time even if the native queue can
//! trace only one of them per dispatch. A pilot belongs to exactly one film.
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

const LANES: u32 = 4;
const HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Batch { uint w,h,spp,sample,first,count,hasBeam; };
struct Frame { float4 rgb; };
struct Output { float4 radiance; half4 albedo, normal; };
static_assert(sizeof(Output)==32,"WfOut stride");
inline float avg3(float3 a) { return (a.x+a.y+a.z)*(1.f/3.f); }
"#;
const BINDINGS: &str = r#"
kernel void gather_camera(constant Batch &b [[buffer(1)]], device const Output *paths [[buffer(0)]],
                          device Frame *dst [[buffer(13)]], device const float4 *direct [[buffer(3)]], uint2 xy [[thread_position_in_grid]]){
    uint n=b.w*b.h;
    uint i=(b.first+xy.y)*b.w+xy.x;
    for(uint k=0;k<b.count;k++)dst[(b.sample+k)*n+i].rgb=paths[k*n+i].radiance+(b.hasBeam?direct[i]:float4(0.f));
}
kernel void expand_camera(constant Batch &b [[buffer(1)]], device const uint *budgets [[buffer(25)]],
                          device uint *mask [[buffer(0)]], uint2 xy [[thread_position_in_grid]]){
    mask[xy.y*b.w+xy.x]=uint(needs_camera(xy,b,budgets));
}
"#;
pub(super) struct Kernels {
    gather: Pso,
    estimate: Pso,
    allocate: Pso,
    expand: Pso,
}
impl Kernels {
    fn compile(g: &Gpu) -> Result<Self, String> {
        let source = format!(
            "#define NB_GROUP {LANES}u\n{HEADER}\n{}\n{BINDINGS}",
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
            gather: make("gather_camera")?,
            estimate: make("estimate_instanced")?,
            allocate: make("allocate_instanced")?,
            expand: make("expand_camera")?,
        })
    }
}
pub(super) struct Camera<'a> {
    kernels: &'a Kernels,
    paths: Buffer,
    stats: Buffer,
    budgets: Buffer,
    pub(super) goal: f32,
    spp: u32,
}
impl<'a> Camera<'a> {
    pub(super) fn new(g: &'a Gpu, w: u32, h: u32, spp: u32, goal: f32) -> Result<Self, String> {
        if w == 0
            || h == 0
            || w.saturating_mul(h) > u32::MAX / LANES
            || spp < LANES
            || spp % LANES != 0
            || !goal.is_finite()
            || !(1.0e-6..=1.).contains(&goal)
        {
            return Err("invalid adaptive camera parameters".into());
        }
        let kernels = g
            .wf_common()?
            .camera
            .get_or_init(|| Kernels::compile(g))
            .as_ref()
            .map_err(Clone::clone)?;
        let tiles = (w.div_ceil(8) * h.div_ceil(8)) as usize;
        let paths = g
            .dev
            .newBufferWithLength_options(
                w as usize * h as usize * LANES as usize * 16,
                MTLResourceOptions::StorageModePrivate,
            )
            .ok_or("camera pilot")?;
        let buffer = |bytes| {
            g.dev
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or("camera statistics")
        };
        Ok(Self {
            kernels,
            paths,
            stats: buffer(tiles * 8)?,
            budgets: buffer(tiles * 4)?,
            goal,
            spp,
        })
    }
    pub(super) fn limit(&self, start: u32, count: u32) -> u32 {
        count.min(LANES - start % LANES)
    }
    pub(super) fn encode(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        p: &Params,
        rows: usize,
        outputs: &Buffer,
        active: &Buffer,
        beam: Option<&Buffer>,
    ) {
        let end = p.sample_start + p.sample_count;
        let complete = p.replay_offset as usize + rows == p.height as usize;
        let update = complete && end % LANES == 0 && end < self.spp;
        if p.sample_start >= LANES && !update {
            return;
        }
        let bind = |sample: u32| {
            let values = [
                p.width,
                p.height,
                self.spp,
                sample,
                p.replay_offset,
                p.sample_count,
                u32::from(beam.is_some()),
            ];
            // Metal copies the seven u32 values immediately.
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&values).cast(), std::mem::size_of_val(&values), 1);
            }
        };
        let size = |width, height| MTLSize {
            width,
            height,
            depth: 1,
        };
        let tg = size(8, 8);
        let w = p.width as usize;
        let h = p.height as usize;
        if p.sample_start < LANES {
            enc.setComputePipelineState(&self.kernels.gather);
            bind(p.sample_start);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(outputs), 0, 0);
                enc.setBuffer_offset_atIndex(Some(beam.unwrap_or(outputs)), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&self.paths), 0, 13);
            }
            enc.dispatchThreads_threadsPerThreadgroup(size(w, rows), tg);
            if !complete || end < LANES {
                return;
            }
            enc.setComputePipelineState(&self.kernels.estimate);
            bind(0);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.stats), 0, 14);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(w.div_ceil(8), h.div_ceil(8)), tg);
            enc.setComputePipelineState(&self.kernels.allocate);
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&self.goal).cast(), 4, 2);
                enc.setBuffer_offset_atIndex(Some(&self.budgets), 0, 25);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(256, 1));
        }
        if update {
            enc.setComputePipelineState(&self.kernels.expand);
            bind(end);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(active), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.budgets), 0, 25);
            }
            enc.dispatchThreads_threadsPerThreadgroup(size(w, h), tg);
        }
    }
    pub(super) fn verify(&self, p: &Params, counts: &Buffer) -> Result<(), String> {
        let (w, h) = (p.width as usize, p.height as usize);
        let tiles = w.div_ceil(8) * h.div_ceil(8);
        // Read only after the command queue has completed all film writes.
        let expected = unsafe { std::slice::from_raw_parts(self.budgets.contents().as_ptr().cast::<u32>(), tiles) };
        let actual = unsafe { std::slice::from_raw_parts(counts.contents().as_ptr().cast::<[f32; 4]>(), w * h) };
        if let Some(path) = neoblender_ir::envvar::var_os("DUMP_AOV") {
            let path = std::path::PathBuf::from(path);
            let values =
                unsafe { std::slice::from_raw_parts(self.stats.contents().as_ptr().cast::<[f32; 2]>(), tiles) };
            let diagnostic = serde_json::json!({"budgets":expected,"pilot":values});
            std::fs::write(path.with_extension("tiles.json"), diagnostic.to_string()).map_err(|e| e.to_string())?;
        }
        let mut histogram = vec![0u32; self.spp as usize + 1];
        for (i, a) in actual.iter().enumerate() {
            let n = expected[(i / w / 8) * w.div_ceil(8) + (i % w) / 8];
            if n < LANES || n > self.spp || a[3] != n as f32 {
                return Err(format!("camera pixel {i} got {} paths, expected {n}", a[3]));
            }
            histogram[n as usize] += 1;
        }
        eprintln!(
            "CAMERA_RECEIPT {}",
            serde_json::json!({"target":self.goal,"pilot":LANES,"cap":self.spp,"histogram":histogram})
        );
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn volume_camera_uses_the_same_partial_tiles_for_split_and_full_pilots() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let (w, h) = (9u32, 11u32);
        let n = (w * h) as usize;
        for lanes in [1, 2, 4] {
            let camera = Camera::new(g, w, h, 12, 0.17).unwrap();
            let active = buf_with(&g.dev, &vec![u32::MAX; n]).unwrap();
            let fixed = buf_with(&g.dev, &vec![[0.01f32; 4]; n]).unwrap();
            // Exactly one column is noisy. It belongs to two partial
            // 8x8 tiles. Other tiles only contain a spatial gradient.
            let mut sources = Vec::new();
            let cb = g.queue.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            for start in (0..LANES).step_by(lanes as usize) {
                let mut outputs = Vec::<[f32; 8]>::new();
                for sample in start..start + lanes {
                    for i in 0..n {
                        let value = if i % 9 == 8 {
                            if sample == 0 {
                                16.
                            } else {
                                0.
                            }
                        } else {
                            (i % 8) as f32
                        };
                        outputs.push([value, value, value, 1., 0., 0., 0., 0.]);
                    }
                }
                let src = buf_with(&g.dev, &outputs).unwrap();
                for (first, rows) in [(0, 5), (5, 6)] {
                    let p = Params {
                        width: w,
                        height: h,
                        sample_start: start,
                        sample_count: lanes,
                        replay_offset: first,
                        ..Default::default()
                    };
                    camera.encode(&enc, &p, rows, &src, &active, Some(&fixed));
                }
                sources.push(src);
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            // SAFETY: the single command completed. The mask and four
            // budget entries are shared allocations owned by the test.
            let mask = unsafe { std::slice::from_raw_parts(active.contents().as_ptr().cast::<u32>(), n) };
            let budgets = unsafe { std::slice::from_raw_parts(camera.budgets.contents().as_ptr().cast::<u32>(), 4) };
            assert_eq!(budgets, [4, 12, 4, 12]);
            for (i, &m) in mask.iter().enumerate() {
                assert_eq!(m, u32::from(i % 9 == 8));
            }
        }
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires an idle Metal ray-tracing GPU"]
fn relative_camera_reclaims_only_unused_work_by_area() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let (w, h) = (9u32, 11u32);
        let n = (w * h) as usize;
        for (pattern, expected) in [
            (0u32, [4u32; 4]),
            (1, [4, 144, 4, 144]),
            // 64 pixels request 48, the other 35 request four. Rounding
            // 48 squared / (3212 / 99) down to a four-lane group gives 68.
            (2, [68, 4, 4, 4]),
            (3, [48; 4]),
            (4, [4; 4]),
        ] {
            for intensity in [0.03125, 1., 16.] {
                let camera = Camera::new(g, w, h, 144, 0.17 / 6.).unwrap();
                let active = buf_with(&g.dev, &vec![u32::MAX; n]).unwrap();
                let mut paths = Vec::<[f32; 8]>::new();
                for sample in 0..LANES {
                    for i in 0..n {
                        let varied = match pattern {
                            0 | 4 => false,
                            1 => i % 9 == 8,
                            2 => i % 9 < 8 && i / 9 < 8,
                            _ => true,
                        };
                        let v = intensity * if pattern == 4 {
                            0.
                        } else if varied {
                            if sample == 0 { 16. } else { 0. }
                        } else {
                            1.
                        };
                        paths.push([v, v, v, 1., 0., 0., 0., 0.]);
                    }
                }
                let src = buf_with(&g.dev, &paths).unwrap();
                let cb = g.queue.commandBuffer().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                let p = Params { width: w, height: h, sample_count: LANES, ..Default::default() };
                camera.encode(&enc, &p, h as usize, &src, &active, None);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                // SAFETY: the completed command wrote exactly four 8x8 tile budgets.
                let budgets = unsafe { std::slice::from_raw_parts(camera.budgets.contents().as_ptr().cast::<u32>(), 4) };
                assert_eq!(budgets, expected, "pattern={pattern}, intensity={intensity}");
            }
        }
    });
}
