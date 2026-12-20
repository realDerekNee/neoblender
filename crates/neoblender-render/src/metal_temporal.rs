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
// Keep the same row spacing in the classifier, prediction and reconstruction.
// Each row can have a different horizontal offset depending on the material.
const PROBE_PITCH: usize = 5;

fn probe_rows<T: Copy>(pixels: &[T], width: usize) -> Vec<T> {
    let rows = pixels.chunks_exact(width).skip(PROBE_PITCH / 2).step_by(PROBE_PITCH);
    let mut result = Vec::with_capacity(rows.len() * width);
    for row in rows {
        result.extend_from_slice(row);
    }
    result
}

pub(crate) struct Key {
    raw_rows: Option<Buffer>,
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
    pub(crate) observation_paths: u64,
    pub(crate) guide_paths: u64,
    pub(crate) repair_paths: u64,
    w: u32,
    h: u32,
    flags: Buffer,
    quality: bool,
    previous: Option<Buffer>,
    previous_guide: Option<Buffer>,
    // Only a stationary camera can reuse path/AOV sums at the same
    // screen coordinates. Keep the sums separate from filtered output.
    sums: Option<[Buffer; 3]>,
    gather: Pso,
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

// Called before the first trace, with exclusive access to this session.
// The material buffer is shared by all observations and interior repairs.
// Geometry and light updates never modify these material parameters.
fn prepare_layers(session: &mut GpuAnimSession) -> Result<bool, String> {
    if !crate::pathtracer::reciprocal_bsdf()
        || session.transport.directional != 0
        || session.material_count == 0
        || neoblender_ir::envvar::var("VIDEO_LAYER_CACHE").as_deref() == Ok("0")
    {
        return Ok(false);
    }
    let g = session.g;
    static PREPARE: OnceLock<Result<Pso, String>> = OnceLock::new();
    let pso = PREPARE
        .get_or_init(|| g.make_plain_pso("temporal_layer_means"))
        .as_ref()
        .map_err(Clone::clone)?;
    let cb = g.queue.commandBuffer().ok_or("temporal layer command")?;
    let enc = cb.computeCommandEncoder().ok_or("temporal layer encoder")?;
    enc.setComputePipelineState(pso);
    // SAFETY: Each invocation owns one MatG. Only the spare .w lanes of
    // emis and color2 are written. The transport table is read-only.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&session.b_mats), 0, 0);
        enc.setBuffer_offset_atIndex(Some(&g.tab), 0, 1);
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize { width: session.material_count, height: 1, depth: 1 },
        MTLSize { width: 32, height: 1, depth: 1 },
    );
    enc.endEncoding();
    cb.commit();
    wait_anim_command(&cb, "temporal layer integrals")?;
    Ok(true)
}

impl Resolve {
    pub(crate) fn new(session: &mut GpuAnimSession, w: u32, h: u32, flags: &[u32], quality: bool) -> Result<Self, String> {
        let cached = prepare_layers(session)?;
        if neoblender_ir::envvar::var("VIDEO_SAMPLE_LOG").as_deref() == Ok("1") {
            eprintln!(
                "NB_VIDEO_SHADER layer_cache={cached} materials={} bounce={} transport={:?}",
                session.material_count, session.max_bounce, session.transport
            );
        }
        let g = session.g;
        let n = w as usize * h as usize;
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        let source = format!(
            "#define PROBE_PITCH {PROBE_PITCH}\n#define TEMPORAL_QUALITY {}\n{}",
            u32::from(quality),
            include_str!("metal_temporal.metal")
        );
        let lib = g
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts))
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
            observation_paths: 0,
            guide_paths: 0,
            repair_paths: 0,
            w,
            h,
            quality,
            flags: buf_with(&g.dev, flags).ok_or("temporal object flags")?,
            previous: None,
            previous_guide: None,
            sums: None,
            gather: pipeline("gather_radiance")?,
            visibility: pipeline("primary_depth")?,
            reconstruct: pipeline("resolve_frame")?,
            classify: pipeline("find_detail")?,
            motion: pipeline("motion_filter")?,
            lighting: pipeline("light_residual")?,
            forecast: alloc(g, n * 16)?,
            corrected: alloc(g, n * 12)?,
            work: alloc(g, n * 16)?,
            result: alloc(g, n * 12)?,
            count: alloc(g, (TIERS + 1) * 4)?,
            indices: alloc(g, n * TIERS * 4)?,
        })
    }

    fn count(&self) -> Result<usize, String> {
        let live = unsafe { self.count.contents().as_ptr().cast::<u32>().read() } as usize;
        (live <= self.w as usize * self.h as usize)
            .then_some(live)
            .ok_or_else(|| "invalid temporal queue count".into())
    }

    fn plan(&self, prefix: u32, limits: [u32; TIERS]) -> Result<Plan, String> {
        // The classification command has finished. The shared counters
        // cannot be reused until the trace releases its borrow of Resolve.
        let counts = unsafe { self.count.contents().as_ptr().cast::<[u32; TIERS]>().read() };
        Plan::new(self.w as usize * self.h as usize, prefix, limits, counts)
    }

    // Only for offline profiling. Read back the dispatch list after classification
    // and before tracing reuses it. A plan is a uniform prefix plus disjoint
    // suffixes, so logging counts does not require per-ray GPU atomics.
    fn report_plan(&self, frame: usize, plan: &Plan, guide: u64) -> Result<(), String> {
        if neoblender_ir::envvar::var("VIDEO_SAMPLE_LOG").as_deref() != Ok("1") {
            return Ok(());
        }
        let (w, h) = (self.w as usize, self.h as usize);
        let cols = w.div_ceil(SAMPLE_TILE);
        let mut tiles = vec![[0_u32; TIERS]; cols * h.div_ceil(SAMPLE_TILE)];
        for (slot, &count) in plan.counts.iter().enumerate() {
            // SAFETY: plan.live() <= w*h. Each slot owns w*h indices in
            // shared storage, of which only the first count are initialized.
            let indices = unsafe {
                let base = self.indices.contents().as_ptr().cast::<u32>().add(slot * w * h);
                std::slice::from_raw_parts(base, count as usize)
            };
            count_tiles(&mut tiles, w, h, slot, indices)?;
        }
        eprintln!(
            "NB_VIDEO_PLAN frame={frame} width={w} height={h} tile={SAMPLE_TILE} prefix={} guide={guide} limits={:?} counts={:?} tiles={tiles:?}",
            plan.prefix, plan.limits, plan.counts
        );
        Ok(())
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
        guide_seed: u32,
        custom: bool,
        frame: usize,
    ) -> Result<(Key, usize, AnimFrameGpu), String> {
        let d = alloc(s.g, self.w as usize * self.h as usize * 16)?;
        let inverse = buf_with(&s.g.dev, inverse).ok_or("temporal inverses")?;
        let worlds = buf_with(&s.g.dev, worlds).ok_or("temporal transforms")?;
        let prior_paths = self.guide_paths;
        let smooth = if budget.coarse > 0 {
            let width = (self.w / budget.divisor).max(4);
            let height = (self.h / budget.divisor).max(4);
            self.guide_paths += u64::from(width) * u64::from(height) * u64::from(budget.coarse);
            let small = s
                .trace_substep(
                    camera,
                    None,
                    width,
                    height,
                    0,
                    budget.coarse,
                    budget.coarse,
                    guide_seed,
                    true,
                    false,
                    None,
                    true,
                    false,
                    false,
                    None,
                )?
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
        let stationary = budget.locked_camera();
        self.run(s, cam, &d, None, Some((budget.stratum, stationary)), smooth.as_ref())?;
        let mut plan = self.plan(budget.prefix, budget.limits())?;
        plan.serial = budget.quality && budget.stratum == Stratum::Static;
        // The fifth counter marks uncovered lanes. A zero-prefix pass
        // writes every output from either a fresh queue or a validated
        // history slot. Initialization and open backgrounds keep a prefix.
        if stationary && budget.quality && budget.detail > budget.prefix {
            // The classification command is complete and the counters
            // belong exclusively to this Resolve until the trace returns.
            let needs_prefix = unsafe { self.count.contents().as_ptr().cast::<u32>().add(TIERS).read() } != 0;
            let initialized = self.previous_guide.is_some() && self.previous.is_some() && self.sums.is_some();
            plan.compact_observation(initialized, needs_prefix);
        }
        self.report_plan(frame, &plan, self.guide_paths - prior_paths)?;
        self.observation_paths += plan.paths(self.w as usize * self.h as usize);
        let live = plan.live();
        // Even an empty suffix needs the gather when every visible
        // receiver passes the reuse test. Its new cost is just the prefix.
        let accumulate = stationary && (budget.quality || live > 0) && budget.detail > budget.prefix;
        let samples = if live == 0 && !accumulate {
            budget.prefix
        } else {
            budget.detail
        };
        if accumulate && self.sums.is_none() {
            let bytes = self.w as usize * self.h as usize * 16;
            self.sums = Some([alloc(s.g, bytes)?, alloc(s.g, bytes)?, alloc(s.g, bytes)?]);
        }
        let gather = if accumulate {
            let (guide, w, h) = smooth.as_ref().ok_or("missing temporal illumination guide")?;
            let previous = self.previous.as_ref().zip(self.previous_guide.as_ref());
            Some(Gather {
                pipeline: &self.gather,
                sums: self.sums.as_ref().unwrap(),
                depth: &d,
                previous: previous.map_or(&d, |x| x.0),
                flags: &self.flags,
                guide,
                prior: previous.map_or(guide, |x| x.1),
                size: [self.w, self.h, *w, *h],
                reset: previous.is_none(),
                prefix: plan.prefix,
                refresh: &self.forecast,
            })
        } else {
            None
        };
        let pass = (samples > budget.prefix).then_some(Repair {
            frame,
            indices: &self.indices,
            plan,
            image: None,
            gather,
        });
        // With inv=0 the resident network normalises each pixel by its own
        // path count. Only explicit external denoisers read back the guides.
        let before = s.profile.trace_gpu_ms;
        let f = s
            .trace_substep(
                camera, None, self.w, self.h, 0, samples, samples, seed, true, custom, pass, true, custom, false, None,
            )?
            .ok_or("no temporal observation")?
            .finish()?;
        if neoblender_ir::envvar::var("VIDEO_SAMPLE_LOG").as_deref() == Ok("1") {
            eprintln!(
                "NB_VIDEO_OBSERVATION frame={frame} wavefront_plan={} gpu_ms={:.6}",
                samples > budget.prefix,
                s.profile.trace_gpu_ms - before
            );
        }
        if smooth.is_some() {
            self.previous = Some(d.clone());
            // Never let a skipped pass supply an older set of sums.
            self.previous_guide = smooth.as_ref().filter(|_| accumulate).map(|v| v.0.clone());
        }
        // The external key filter receives a copy of the raw, per-pixel
        // normalized HDR image. Save only sensor rows used by light probes
        // before denoising it. A resident filter returns filtered colors and
        // must not supply an invented raw residual.
        let raw_rows = if custom && budget.stratum == Stratum::Static && self.h as usize > PROBE_PITCH / 2 {
            let rows = probe_rows(&f.hdr_color, self.w as usize);
            Some(buf_with(&s.g.dev, &rows).ok_or("temporal probe rows")?)
        } else {
            None
        };
        let key = Key {
            raw_rows,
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
        frame: usize,
    ) -> Result<(&'a [[f32; 3]], usize), String> {
        let n = self.w as usize * self.h as usize;
        // Only one thread can own this pass. Both GPU commands complete
        // before CPU access; the image borrow expires before the next pass.
        let dense = neighbors.weights[3] > 0.;
        let limits = if dense {
            [samples; TIERS]
        } else {
            repair_limits(samples, self.quality)
        };
        let mut plan = confirm_visibility(n, frame, self.quality && !dense, || {
            self.run(session, cam, &self.work, Some(neighbors), None, None)?;
            self.plan(0, limits)
        })?;
        plan.serial = self.quality && !dense;
        self.report_plan(frame, &plan, 0)?;
        self.repair_paths += plan.paths(n);
        let live = plan.live();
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
                frame,
                indices: &self.indices,
                plan,
                image: Some(image),
                gather: None,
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
        if neighbors.weights[3] > 0. || live == 0 {
            return Ok((image, live));
        }
        let mut p = self.params(cam, Some(neighbors));
        let paired = neighbors.left.raw_rows.as_ref().zip(neighbors.right.raw_rows.as_ref());
        p.size[2] = u32::from(paired.is_some());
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
            paired.map_or(&neighbors.left.color, |pair| pair.0),
            paired.map_or(&neighbors.right.color, |pair| pair.1),
            &neighbors.left.depth,
            &neighbors.right.depth,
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
        classify: Option<(Stratum, bool)>,
        guide: Option<&(Buffer, u32, u32)>,
    ) -> Result<(), String> {
        let slot = s.group_slot[0].ok_or("temporal depth requires opaque geometry")?;
        unsafe { self.count.contents().as_ptr().cast::<u32>().write_bytes(0, TIERS + 1) };
        let mut p = self.params(cam, pair);
        // Observation and reconstruction use separate passes. A guide is only
        // bound while finding high-variance pixels in the current observation.
        if let Some((_, w, h)) = guide {
            p.weights[0] = *w as f32;
            p.weights[1] = *h as f32;
        }
        p.size[2] = classify.map_or(0, |(b, _)| b as u32);
        if let Some((_, stationary)) = classify {
            p.weights[2] = u32::from(stationary) as f32;
        }
        p.size[3] = u32::from(
            classify.is_some()
                && self.previous.is_some()
                && (!self.quality || p.weights[2] == 0. || self.previous_guide.is_some()),
        );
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
            let prior = self
                .previous_guide
                .as_ref()
                .unwrap_or_else(|| guide.map_or(&s.b_tris, |g| &g.0));
            enc.setBuffer_offset_atIndex(Some(prior), 0, 7);
        }
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
        if classify.is_some() {
            enc.setComputePipelineState(&self.classify);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.flags), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&self.count), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&self.indices), 0, 4);
                enc.setBuffer_offset_atIndex(Some(self.previous.as_ref().unwrap_or(depth)), 0, 5);
                // Guide bindings 6 and 7 persist from primary_depth above.
                // The fixed-camera motion pass never uses the static-view
                // forecast, so that storage can track guide values at refresh.
                enc.setBuffer_offset_atIndex(Some(&self.forecast), 0, 8);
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

// The shader writes at most one entry per pixel. Independent ranges let
// each group finish its Sobol suffix without launching inactive paths.
// Use full u32 indices at every resolution, including UHD and larger.
const TIERS: usize = 4;
const SAMPLE_TILE: usize = 64;

fn count_tiles(tiles: &mut [[u32; TIERS]], w: usize, h: usize, tier: usize, indices: &[u32]) -> Result<(), String> {
    for &index in indices {
        let i = index as usize;
        if i >= w * h {
            return Err("temporal sample index outside image".into());
        }
        let tile = (i / w / SAMPLE_TILE) * w.div_ceil(SAMPLE_TILE) + (i % w / SAMPLE_TILE);
        tiles[tile][tier] += 1;
    }
    Ok(())
}

#[derive(Debug)]
pub(super) struct Plan {
    pub(super) prefix: u32,
    pub(super) serial: bool,
    limits: [u32; TIERS],
    counts: [u32; TIERS],
}

// A complete loss of reprojection on a slow camera move is unusual.
// Confirm it once, before tracing any paths or publishing counters.
// The second pass recomputes depth and both endpoint projections. It
// owns all the buffers used by the subsequent repair. A genuine full
// rejection remains a full rejection. Never retry a command failure.
fn confirm_visibility(
    pixels: usize,
    frame: usize,
    enabled: bool,
    mut classify: impl FnMut() -> Result<Plan, String>,
) -> Result<Plan, String> {
    let first = classify()?;
    if !enabled || first.counts[0] as usize != pixels {
        return Ok(first);
    }
    let confirmed = classify()?;
    eprintln!(
        "NB_VIDEO_VISIBILITY frame={frame} first={:?} confirmed={:?}",
        first.counts, confirmed.counts
    );
    Ok(confirmed)
}

impl Plan {
    fn new(pixels: usize, prefix: u32, limits: [u32; TIERS], counts: [u32; TIERS]) -> Result<Self, String> {
        let plan = Self {
            prefix,
            limits,
            counts,
            serial: false,
        };
        if plan.live() > pixels || limits.iter().any(|&n| n == 0 || n < prefix || n > limits[0]) {
            return Err("invalid temporal queue ranges".into());
        }
        Ok(plan)
    }

    fn compact_observation(&mut self, initialized: bool, needs_prefix: bool) {
        // A zero-work suffix still requires a full gather. Leave it on
        // the prefix path so the wavefront pool has a nonempty launch.
        if initialized && !needs_prefix && self.live() != 0 {
            self.prefix = 0;
        }
    }

    fn paths(&self, pixels: usize) -> u64 {
        let suffix: u64 = self
            .limits
            .iter()
            .zip(self.counts)
            .map(|(&end, count)| u64::from(end - self.prefix) * u64::from(count))
            .sum();
        self.prefix as u64 * pixels as u64 + suffix
    }

    pub(super) fn live(&self) -> usize {
        self.counts.iter().map(|&n| n as usize).sum()
    }
}

pub(super) struct Batch {
    pub(super) start: u32,
    pub(super) samples: u32,
    pub(super) live: usize,
    pub(super) offset: usize,
}

// Batches are submitted prefix first, then consecutive suffixes by
// tier. Count the buffers instead of adding timestamps or extra waits
// inside the trace. The gather (when present) is a separate final buffer.
#[derive(Default)]
pub(super) struct TraceBreakdown {
    counts: [usize; TIERS + 1],
}

impl TraceBreakdown {
    pub(super) fn record(&mut self, batch: &Batch, pixels: usize) {
        let group = if batch.live == 0 {
            0
        } else {
            1 + batch.offset / (pixels * std::mem::size_of::<u32>())
        };
        self.counts[group] += 1;
    }

    pub(super) fn report(&self, pass: &Repair<'_>, cbs: &TraceCommands, mut prior: f64) {
        let mut ms = [0.; TIERS + 2];
        let mut index = 0;
        for (slot, cb_count) in self.counts.iter().enumerate() {
            for cb in &cbs[index..index + cb_count] {
                let end = cb.GPUEndTime();
                ms[slot] += ((end - cb.GPUStartTime().max(prior)) * 1e3).max(0.);
                prior = prior.max(end);
            }
            index += cb_count;
        }
        ms[TIERS + 1] = gpu_elapsed(&cbs[index..], prior);
        eprintln!(
            "NB_VIDEO_STAGES frame={} buffers={:?} ms={ms:?}",
            pass.frame, self.counts,
        );
    }
}

// A normal full image has one range. A temporal observation has a
// possibly empty prefix and disjoint continuations. A repair has no prefix.
pub(super) fn batches(
    plan: Option<&Plan>,
    pixels: usize,
    samples: u32,
    batch: u32,
    full: u32,
    capacity: usize,
) -> impl Iterator<Item = Batch> + '_ {
    let (end, step) = plan.map_or((samples, batch), |p| (p.prefix, full));
    let prefix = (0..end).step_by(step as usize).map(move |start| Batch {
        start,
        samples: step.min(end - start),
        live: 0,
        offset: 0,
    });
    let compact = plan.into_iter().flat_map(move |p| {
        p.counts
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .flat_map(move |(slot, &count)| {
                let live = count as usize;
                let end = p.limits[slot];
                // Compact suffixes can fill the existing pool. Limit the
                // working set on larger images and never split one sample.
                let target = capacity.min(if p.serial { 768 * 1024 } else { 1024 * 1024 });
                let step = (target / live).max(1).min(end as usize) as u32;
                (p.prefix..end).step_by(step as usize).map(move |start| Batch {
                    start,
                    samples: step.min(end - start),
                    live,
                    offset: slot * pixels * 4,
                })
            })
    });
    prefix.chain(compact)
}

pub(crate) struct Repair<'a> {
    frame: usize,
    pub(super) gather: Option<Gather<'a>>,
    pub(super) indices: &'a Buffer,
    pub(super) plan: Plan,
    image: Option<&'a mut [[f32; 3]]>,
}
impl Repair<'_> {
    pub(super) fn finish(self, acc: &Buffer) {
        let image = self.image.expect("repair requires a target");
        // The trace fence is complete and the caller owns the pool lock.
        let ids = self.indices.contents().as_ptr().cast::<u32>();
        let colors = unsafe { std::slice::from_raw_parts(acc.contents().as_ptr().cast::<[f32; 4]>(), image.len()) };
        for (slot, &count) in self.plan.counts.iter().enumerate() {
            let indices = unsafe { std::slice::from_raw_parts(ids.add(slot * image.len()), count as usize) };
            let scale = 1. / self.plan.limits[slot] as f32;
            for &i in indices {
                let c = colors[i as usize];
                image[i as usize] = [c[0] * scale, c[1] * scale, c[2] * scale];
            }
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
    pub quality: bool,
}

// Fractions apply to the total paths at a physical pixel, including
// the prefix. Fine motion guides retain their full sample floor.
impl Budget {
    // Only a locked-off camera supplies valid same-pixel history.
    // Small, dense guides retain their independent per-time observations.
    pub(crate) fn locked_camera(self) -> bool {
        self.stratum == Stratum::Moving && self.divisor > 3
    }

    fn limits(self) -> [u32; TIERS] {
        let scale = |n: u32, base: u32| (self.detail * n).div_ceil(base).clamp(self.prefix, self.detail);
        match self.stratum {
            // Contours, probe sites / nearby receivers, bright fields, other fields.
            Stratum::Static if self.quality => [self.detail, scale(162, 168), scale(88, 168), scale(20, 168)],
            // Silhouettes, interiors and initial flat history, curves, then flat refreshes.
            Stratum::Moving if self.quality && self.locked_camera() => {
                // Keep every refreshed tier distinguishable from the check prefix.
                let fresh = |n| scale(n, 64).max((self.prefix + 1).min(self.detail));
                [self.detail, fresh(36), fresh(45), fresh(11)]
            }
            Stratum::Static => [self.detail, scale(128, 168), scale(42, 168), scale(17, 168)],
            Stratum::Moving if self.locked_camera() => [self.detail, scale(44, 64), scale(17, 64), scale(6, 64)],
            _ => [self.detail; TIERS],
        }
    }
}

fn repair_limits(samples: u32, quality: bool) -> [u32; TIERS] {
    if quality {
        // Disocclusions, sparse lighting measurements, bevels, dense penumbrae.
        return [
            samples,
            (samples * 160).div_ceil(350),
            (samples * 155).div_ceil(350),
            (samples * 310).div_ceil(350),
        ];
    }
    let probes = (samples * 128).div_ceil(168);
    let bevels = (samples * 96).div_ceil(168);
    [samples, probes, bevels, probes]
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

#[cfg(test)]
mod temporal_queue_tests {
    use super::*;

    #[test]
    fn observation_cost_distinguishes_prefix_and_sparse_tiers() {
        let pixels = 48;
        let plan = Plan::new(pixels, 2, [9, 9, 8, 6], [0, 3, 0, 2]).unwrap();
        let mut timing = TraceBreakdown::default();
        for step in batches(Some(&plan), pixels, 9, 1, 1, 6) {
            timing.record(&step, pixels);
        }
        assert_eq!(timing.counts, [2, 0, 4, 0, 2]);
    }

    #[test]
    fn range_checks_reject_excess_counts_and_inverted_budgets() {
        assert!(Plan::new(20, 2, [64; TIERS], [12, 9, 0, 0]).is_err());
        assert!(Plan::new(20, 2, [64, 12, 1, 2], [1; TIERS]).is_err());
        assert!(Plan::new(20, 2, [64, 65, 16, 8], [1; TIERS]).is_err());
        assert!(Plan::new(20, 0, [64, 0, 16, 8], [0; TIERS]).is_err());
    }

    #[test]
    fn fully_cached_observation_only_dispatches_the_check_prefix() {
        let plan = Plan::new(512, 2, [153, 153, 101, 27], [0; TIERS]).unwrap();
        let actual: Vec<_> = batches(Some(&plan), 512, 153, 4, 1, 2048).collect();
        assert_eq!(actual.len(), 2);
        assert!(actual.iter().all(|pass| pass.live == 0 && pass.samples == 1));
        assert_eq!(plan.paths(512), 1024);
    }

    #[test]
    fn first_flat_measurement_has_an_interior_budget() {
        let b = Budget {
            prefix: 1,
            detail: 153,
            coarse: 25,
            divisor: 6,
            stratum: Stratum::Moving,
            quality: true,
        };
        assert_eq!(b.limits(), [153, 87, 108, 27]);
        assert_eq!(Budget { quality: false, ..b }.limits(), [153, 106, 41, 15]);
    }

    #[test]
    fn refreshed_observation_never_aliases_the_history_check() {
        for detail in 2..=2048 {
            let b = Budget {
                prefix: (detail / 8).clamp(1, 48),
                detail,
                coarse: 36,
                divisor: 6,
                stratum: Stratum::Moving,
                quality: true,
            };
            assert!(b.limits().iter().all(|&n| n > b.prefix && n <= detail));
        }
    }

    #[test]
    fn audit_tiles_cover_partial_rows_and_columns() {
        let mut bins = [[0_u32; TIERS]; 4];
        count_tiles(&mut bins, 65, 66, 3, &[0, 64, 65, 65 * 64, 65 * 66 - 1]).unwrap();
        assert_eq!(bins.map(|row| row[3]), [2, 1, 1, 1]);
        assert!(count_tiles(&mut bins, 65, 66, 2, &[65 * 66]).is_err());
    }

    #[test]
    fn compact_observations_require_complete_history_and_active_work() {
        for ready in [false, true] {
            for miss in [false, true] {
                for active in [0, 2] {
                    let mut p = Plan::new(12, 1, [32, 20, 12, 6], [0, 0, 0, active]).unwrap();
                    p.compact_observation(ready, miss);
                    let compact = ready && !miss && active != 0;
                    assert_eq!(p.prefix == 0, compact);
                    let steps: Vec<_> = batches(Some(&p), 12, 32, 1, 1, 8).collect();
                    assert_eq!(steps.iter().all(|step| step.live > 0), compact);
                    assert_eq!(p.paths(12), if compact { 12 } else { 12 + u64::from(active) * 5 });
                    if compact {
                        assert_eq!(steps[0].start, 0);
                        assert_eq!(steps.iter().map(|s| s.samples).sum::<u32>(), 6);
                        assert!(steps.iter().all(|s| s.live == 2 && s.offset == 3 * 12 * 4));
                    }
                }
            }
        }
    }

    #[test]
    fn confirm_only_a_successful_complete_rejection_once() {
        let plan = |n| Plan::new(12, 0, [16, 8, 8, 12], [n, 0, 0, 0]);
        for (enabled, initial, next, calls) in
            [(false, 12, 4, 1), (true, 11, 4, 1), (true, 12, 4, 2), (true, 12, 12, 2)]
        {
            let mut runs = 0;
            let result = confirm_visibility(12, 0, enabled, || {
                runs += 1;
                plan(if runs == 1 { initial } else { next })
            })
            .unwrap();
            assert_eq!(runs, calls);
            assert_eq!(result.counts[0], if runs == 1 { initial } else { next });
        }
        for failure in [1, 2] {
            let mut runs = 0;
            let result = confirm_visibility(12, 0, true, || {
                runs += 1;
                if runs == failure {
                    Err("command failed".into())
                } else {
                    plan(12)
                }
            });
            assert_eq!(runs, failure);
            assert_eq!(result.unwrap_err(), "command failed");
        }
    }

    #[test]
    fn serial_dolly_preserves_path_totals_with_smaller_submissions() {
        let pixels = 1920 * 1080;
        for prefix in [0, 2] {
            let mut p = Plan::new(pixels, prefix, [350, 160, 155, 310], [20345, 67200, 154237, 27000]).unwrap();
            p.serial = true;
            let mut traced = 0;
            for batch in batches(Some(&p), pixels, 350, 4, 1, 2 * pixels) {
                assert!(batch.live * batch.samples as usize <= 768 * 1024);
                traced += (if batch.live == 0 { pixels } else { batch.live }) as u64 * batch.samples as u64;
            }
            assert_eq!(traced, p.paths(pixels));
        }
    }

    #[test]
    fn large_sparse_batches_keep_one_complete_sample_per_lane() {
        for live in [128_000, 512_000, 1_300_000] {
            let pixels = 1920 * 1080;
            let p = Plan::new(pixels, 0, [14; TIERS], [live, 0, 0, 0]).unwrap();
            let mut total = 0;
            for step in batches(Some(&p), pixels, 14, 1, 1, pixels) {
                assert_eq!(step.start, total);
                assert!(step.live * step.samples as usize <= (1024 * 1024).max(step.live));
                total += step.samples;
            }
            assert_eq!(total, 14);
        }
    }

    #[test]
    fn dense_repairs_are_disjoint_and_bounded() {
        assert_eq!(repair_limits(350, true), [350, 160, 155, 310]);
        assert_eq!(repair_limits(168, false), [168, 128, 96, 128]);
        for samples in 1..=2048 {
            let limits = repair_limits(samples, true);
            let plan = Plan::new(24, 0, limits, [3, 5, 7, 9]).unwrap();
            assert!(limits.iter().all(|n| (1..=samples).contains(n)));
            assert_eq!(
                plan.paths(24),
                limits.iter().zip([3, 5, 7, 9]).map(|(&a, n)| a as u64 * n).sum::<u64>()
            );
        }
    }

    #[test]
    fn only_stationary_coarse_observations_share_radiance() {
        let b = Budget {
            prefix: 1,
            detail: 64,
            stratum: Stratum::Moving,
            coarse: 22,
            divisor: 6,
            quality: false,
        };
        assert!(b.locked_camera());
        assert_eq!(b.limits(), [64, 44, 17, 6]);
        let start = Budget { prefix: 8, ..b };
        assert_eq!(start.limits(), [64, 44, 17, 8]);
        for other in [
            Budget { divisor: 2, ..b },
            Budget {
                stratum: Stratum::MovingAndEdges,
                ..b
            },
        ] {
            assert!(!other.locked_camera());
            assert_eq!(other.limits(), [64; TIERS]);
        }
    }

    #[test]
    fn probe_row_addresses_match_the_shader_for_partial_tiles() {
        for w in [1, 4, 5, 9, 67] {
            for h in 1..=3 * PROBE_PITCH {
                let pixels: Vec<_> = (0..w * h).collect();
                let rows = probe_rows(&pixels, w);
                for y in (PROBE_PITCH / 2..h).step_by(PROBE_PITCH) {
                    for x in 0..w {
                        assert_eq!(rows[y / PROBE_PITCH * w + x], y * w + x);
                    }
                }
                assert_eq!(rows.len(), (h + PROBE_PITCH / 2) / PROBE_PITCH * w);
            }
        }
    }

    #[test]
    fn lighting_paths_match_at_probes_and_scale_with_the_request() {
        for spp in 1u32..=2048 {
            let key = Budget {
                prefix: (spp * 2).div_ceil(64u32),
                detail: (spp * 168).div_ceil(64).min(2048),
                stratum: Stratum::Static,
                coarse: 0,
                divisor: 1,
                quality: false,
            };
            let limits = key.limits();
            let repair = repair_limits((spp * 168).div_ceil(64).min(2048), false);
            assert!(limits[0] >= limits[1] && limits[1] >= limits[2] && limits[2] >= limits[3]);
            assert!(limits[3] >= key.prefix);
            assert!(repair.iter().all(|&n| n > 0 && n <= repair[0]));
            // A one-path rounding difference is possible for fractional budgets.
            if spp <= 768 {
                assert!(limits[1].abs_diff(repair[1]) <= 1);
            }
            if spp == 64 {
                assert_eq!(limits, [168, 128, 42, 17]);
                assert_eq!(repair, [168, 128, 96, 128]);
                assert_eq!(limits[1], repair[1]);
            }
        }
    }

    #[test]
    fn ordered_prefix_and_disjoint_suffixes_fit_the_pool() {
        let plan = Plan::new(50, 2, [64, 32, 16, 12], [3, 0, 19, 1]).unwrap();
        let mut consumed = [0; TIERS];
        let mut primary = 0;
        for b in batches(Some(&plan), 50, 64, 3, 2, 100) {
            assert!(b.samples > 0);
            if b.live == 0 {
                assert_eq!(b.start, primary);
                primary += b.samples;
                consumed.fill(primary);
            } else {
                let slot = b.offset / (4 * 50);
                assert_eq!(b.live, plan.counts[slot] as usize);
                assert!(b.live * b.samples as usize <= 100);
                assert_eq!(b.start, consumed[slot]);
                consumed[slot] += b.samples;
            }
        }
        assert_eq!(consumed, [64, 2, 16, 12]);
        assert_eq!(plan.paths(50), 2 * 50 + 3 * 62 + 19 * 14 + 10);
    }

    #[test]
    fn light_variants_are_disjoint_and_fall_back_for_large_sets() {
        for n in [0, 1, 2, 3, 4, 5, 16, 17, 23, u32::MAX] {
            let key = fixed_light_count(n);
            assert_eq!(key, if n <= 4 { n } else { 0 });
            assert!(((key as usize) << 6 | 63) < WF_VARIANTS);
        }
    }

    #[test]
    fn compact_path_totals_match_the_batches_even_across_pool_sizes() {
        let pixels = 1920 * 1080;
        for (prefix, limits) in [
            (0, repair_limits(168, false)),
            (2, [168, 128, 42, 17]),
            (1, [64, 40, 16, 6]),
        ] {
            let plan = Plan::new(pixels, prefix, limits, [703, 524_291, 1_110_111, 0]).unwrap();
            for capacity in [pixels, 2 * pixels] {
                let mut total = 0;
                for b in batches(Some(&plan), pixels, limits[0], 1, 1, capacity) {
                    let paths = if b.live == 0 { pixels } else { b.live } * b.samples as usize;
                    assert!((1..=capacity).contains(&paths));
                    total += paths as u64;
                }
                assert_eq!(total, plan.paths(pixels));
            }
        }
    }

    #[test]
    fn probes_can_be_the_only_repair() {
        let plan = Plan::new(10, 0, [152, 76, 76, 76], [0, 6, 0, 0]).unwrap();
        let steps = batches(Some(&plan), 10, 152, 5, 1, 30);
        let mut paths = 0;
        for b in steps {
            assert_eq!((b.start, b.live, b.offset), (paths, 6, 40));
            paths += b.samples;
        }
        assert_eq!(paths, 76);
        assert_eq!(plan.paths(10), 6 * 76);
        assert!(Plan::new(10, 0, [64; TIERS], [4, 6, 1, 0]).is_err());
        assert!(Plan::new(10, 5, [64, 4, 8, 8], [0, 1, 0, 0]).is_err());
    }

    #[test]
    fn normal_wavefront_batching_is_unchanged() {
        let rows: Vec<_> = batches(None, 10, 13, 5, 1, 50)
            .map(|b| (b.start, b.samples, b.live))
            .collect();
        assert_eq!(rows, [(0, 5, 0), (5, 5, 0), (10, 3, 0)]);
    }
}

pub(super) struct Gather<'a> {
    refresh: &'a Buffer,
    pipeline: &'a Pso,
    sums: &'a [Buffer; 3],
    depth: &'a Buffer,
    previous: &'a Buffer,
    flags: &'a Buffer,
    guide: &'a Buffer,
    prior: &'a Buffer,
    size: [u32; 4],
    reset: bool,
    prefix: u32,
}

impl Gather<'_> {
    pub(super) fn encode(
        &self,
        g: &Gpu,
        acc: &AccPool,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        let cb = g.queue.commandBuffer().ok_or("temporal sums")?;
        let enc = cb.computeCommandEncoder().ok_or("temporal sums encoder")?;
        enc.setComputePipelineState(self.pipeline);
        let state = [u32::from(self.reset), self.prefix];
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&self.size).cast(), 16, 0);
            enc.setBytes_length_atIndex(NonNull::from(&state).cast(), 8, 1);
        }
        for (i, b) in [
            &acc.acc_c,
            &acc.acc_a,
            &acc.acc_n,
            &self.sums[0],
            &self.sums[1],
            &self.sums[2],
            self.depth,
            self.previous,
            self.flags,
            self.guide,
            self.prior,
            self.refresh,
        ]
        .into_iter()
        .enumerate()
        {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(b), 0, 2 + i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: self.size[0] as usize,
                height: self.size[1] as usize,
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
        Ok(cb)
    }
}
