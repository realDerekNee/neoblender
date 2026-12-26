//! Accumulate LightMix planes alongside the ordinary CPU estimator.
//! The unit implementation specializes the hooks away in regular stills.
use super::*;
use crate::lightmix::GroupPlan;

#[derive(Clone, Copy)]
pub(super) enum Emitter {
    World,
    Mesh,
    Analytic(u32),
}

pub(super) trait Record {
    // Transparent film can prove the primary footprint is clear. Other
    // estimators must still evaluate camera misses and world lighting.
    fn empty(&self, _index: usize) -> bool {
        false
    }
    fn pixel(&mut self, _index: usize) {}
    fn contribution(&mut self, _source: Emitter, _rgb: [f32; 3]) {}
    fn depth(&mut self, _distance: f32) {}
    fn clear_background(&self) -> bool {
        false
    }
    fn covered(&mut self) {}
    fn coverage_only(&self) -> bool {
        false
    }
    /// Number of samples contributing to straight color and guide means.
    fn color_samples(&mut self, _index: usize, paths: u32) -> u32 {
        paths
    }
    /// Finish adaptive pixels. Only transparent film can use unshaded
    /// camera samples beyond the point where RGB converged.
    fn adaptive_samples(&mut self, index: usize, paths: u32, _target: u32, _extra_hits: impl FnOnce() -> u32) -> u32 {
        self.color_samples(index, paths)
    }
    fn normalize(&mut self, _index: usize, _inv: f32) {}
}

impl Record for () {}

pub(super) trait Layers {
    fn bands(&mut self, span: usize, count: usize) -> impl IndexedParallelIterator<Item = impl Record + Send + '_>;
}

impl Layers for () {
    fn bands(&mut self, _span: usize, count: usize) -> impl IndexedParallelIterator<Item = impl Record + Send + '_> {
        (0..count).into_par_iter().map(|_| ())
    }
}

struct Film {
    plan: GroupPlan,
    depth: Vec<f32>,
    groups: Vec<Vec<[f32; 3]>>,
}

// Each worker writes into a disjoint range of every final layer. A short
// last band needs no padding or separate gather, even with adaptive passes.
struct Band<'a> {
    indices: &'a [u32],
    depth: &'a mut [f32],
    groups: arrayvec::ArrayVec<&'a mut [[f32; 3]], 10>,
    index: usize,
}

impl Layers for Film {
    fn bands(&mut self, span: usize, count: usize) -> impl IndexedParallelIterator<Item = impl Record + Send + '_> {
        let mut bands: Vec<_> = self
            .depth
            .chunks_mut(span)
            .map(|depth| Band {
                indices: &self.plan.indices,
                depth,
                groups: arrayvec::ArrayVec::new(),
                index: 0,
            })
            .collect();
        debug_assert_eq!(bands.len(), count);
        for layer in &mut self.groups {
            for (band, pixels) in bands.iter_mut().zip(layer.chunks_mut(span)) {
                band.groups.push(pixels);
            }
        }
        bands.into_par_iter()
    }
}

impl Record for Band<'_> {
    #[inline]
    fn pixel(&mut self, index: usize) {
        self.index = index;
    }

    #[inline]
    fn contribution(&mut self, source: Emitter, rgb: [f32; 3]) {
        let slot = match source {
            Emitter::World => 0,
            Emitter::Mesh => 1,
            Emitter::Analytic(i) => self.indices[i as usize] as usize,
        };
        let out = &mut self.groups[slot][self.index];
        *out = add(*out, rgb);
    }

    #[inline]
    fn depth(&mut self, distance: f32) {
        self.depth[self.index] += distance;
    }

    fn normalize(&mut self, index: usize, inv: f32) {
        self.depth[index] *= inv;
        for group in &mut self.groups {
            group[index] = scale(group[index], inv);
        }
    }
}

pub(super) fn capture(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    plan: GroupPlan,
) -> Result<crate::HdrFrame, String> {
    let t = Instant::now();
    let (width, height) = (opts.width.max(1), opts.height.max(1));
    let count = u64::from(width) * u64::from(height);
    // Raw, beauty, guides, depth and the light planes must coexist. A
    // single layer may fit in wasm32 even when their total cannot.
    let bytes_per_pixel = 12 * (4 + plan.names.len() as u64) + 4;
    if count > (isize::MAX as u64 / 36).min(u32::MAX as u64 / 4) || count > usize::MAX as u64 / bytes_per_pixel {
        return Err("invalid LightMix dimensions".into());
    }
    let (ctx, rays, aperture, focus) = prepare_still(scene, frame, opts, true, true, |_, _| {});
    if crate::haze::wanted(scene, &rays, width, height) {
        return Err("LightMix cannot separate camera-space haze or sun-disc post effects".into());
    }
    if ctx.lights.analytic.len() != plan.indices.len() {
        return Err("LightMix analytic light count mismatch".into());
    }
    prepare_cpu_tables(&ctx);
    let win = Window::full(width, height);
    let cam = CpuCam::from_rays(win, &rays, aperture, focus);
    let seed = (opts.seed as u32) ^ ((opts.seed >> 32) as u32);
    let spp = opts.samples.max(1);
    let denoise = opts.denoise && width >= 4 && height >= 4 && !denoise_disabled_by_env();
    let mode = CpuGuideMode::for_render(&ctx, true);
    let ideal = ideal_guide_samples(&ctx.mats, mode);
    let mut film = Film {
        depth: vec![0.; count as usize],
        groups: (0..plan.names.len()).map(|_| vec![[0.; 3]; count as usize]).collect(),
        plan,
    };
    let samples = CpuSamples::still(&ctx, spp, opts.glass_samples);
    let (raw, albedo, normal) = if let Some(a) = crate::adaptive::Adaptive::for_still(spp, denoise) {
        render_cpu_adaptive(&ctx, &cam, samples, seed, mode, &ideal, a, &mut film)
    } else {
        render_cpu_impl::<false>(&ctx, &cam, samples, seed, None, mode, &ideal, &mut film)
    };
    let trace_ms = t.elapsed().as_secs_f64() * 1000.;
    let transmissive = ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
    let (beauty, stats) = finish_hdr(
        Output::Capture,
        opts,
        win,
        spp,
        raw.as_slice().into(),
        albedo.as_slice().into(),
        normal.as_slice().into(),
        None,
        trace_ms,
        "cpu",
        transmissive,
    );
    Ok(crate::HdrFrame {
        width,
        height,
        beauty,
        raw,
        albedo,
        normal,
        depth: film.depth,
        groups: film.plan.names.into_iter().zip(film.groups).collect(),
        stats,
        opts: PathTraceOptions {
            width,
            height,
            samples: opts.samples.max(1),
            ..opts.clone()
        },
        transmissive,
        look: scene.environment.look,
        bloom: scene.environment.bloom.clone(),
    })
}
