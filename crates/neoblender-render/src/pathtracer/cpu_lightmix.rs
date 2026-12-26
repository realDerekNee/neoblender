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
    // First visible surface after null or camera-invisible events.
    fn primary(&mut self, _distance: f32, _direction: [f32; 3]) {}
    // Replace the full sample prefix, including prior adaptive passes.
    fn world_sums(&mut self, _index: usize, _color: [f32; 3], _depth: f32) {}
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
    fn world_tiles(&self, ctx: &Ctx, cam: &CpuCam, mode: CpuGuideMode) -> Option<cpu_film::WorldTiles> {
        cpu_film::WorldTiles::new(ctx, cam, mode)
    }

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

    fn world_sums(&mut self, index: usize, color: [f32; 3], depth: f32) {
        self.groups[0][index] = color;
        self.depth[index] = depth;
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

#[cfg(test)]
mod background_tests {
    use super::*;

    // Keep a regular estimator independent of any projected camera tiles.
    struct Full(Film);
    impl Layers for Full {
        fn world_tiles(&self, _: &Ctx, _: &CpuCam, _: CpuGuideMode) -> Option<cpu_film::WorldTiles> {
            None
        }

        fn bands(&mut self, span: usize, count: usize) -> impl IndexedParallelIterator<Item = impl Record + Send + '_> {
            self.0.bands(span, count)
        }
    }

    fn layers(ctx: &Ctx, pixels: usize) -> Film {
        Film {
            depth: vec![0.; pixels],
            groups: vec![vec![[0.; 3]; pixels]; 3],
            plan: GroupPlan {
                names: vec!["world".into(), "emissive".into(), "studio".into()],
                indices: vec![2; ctx.lights.analytic.len()],
            },
        }
    }

    #[test]
    fn empty_camera_tiles_equal_tracing_every_ray_including_adaptive_and_lightmix_sums() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
glass=sphere(.32,24,12) | move(-.3,.1,.32) | mat("clear_glass",alpha=1,transmission=.96)
cap=box(.25,.16,.44) | move(.27,-.15,.23) | mat("matte_black",alpha=.31)
cam("still",pos=(.2,-4,2),target=(0,0,.3),lens=44)
env("solid",color=#c28d2e,strength=.4123)
"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        let opts = PathTraceOptions {
            width: 79,
            height: 53,
            samples: 23,
            glass_samples: 35,
            device: RenderDevice::Cpu,
            ..Default::default()
        };
        let (mut ctx, rays, _, _) = prepare_still(scene, &frame, &opts, true, true, |_, _| {});
        prepare_cpu_tables(&ctx);
        let crop = Some(PixelRect {
            x: 7,
            y: 13,
            w: 55,
            h: 39,
        });
        let map = crate::textures::LoadedMap {
            spec: neoblender_ir::ImageMap {
                path: String::new(),
                transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                wrap_s: 1001,
                wrap_t: 1001,
                flip_y: false,
                srgb: false,
                channel: 0,
                uv_set: 0,
                nearest: false,
            },
            image: std::sync::Arc::new(crate::textures::Image {
                width: 2,
                height: 2,
                rgba: vec![0, 0, 0, 255, 255, 0, 255, 255, 0, 128, 70, 255, 70, 65, 199, 255],
            }),
        };
        let flat = ctx.env.clone();
        let directional = std::sync::Arc::new(EnvMap::from_environment_sized(
            &neoblender_ir::Environment {
                preset: neoblender_ir::EnvPreset::Sunset,
                ..Default::default()
            },
            16,
            8,
        ));
        for (background, window, mode, adaptive, mapped, sky) in [
            (None, None, CpuGuideMode::Off, false, false, false),
            (None, crop, CpuGuideMode::Standard, true, false, false),
            (
                Some([0.141, 0.014, 16.5]),
                crop,
                CpuGuideMode::Standard,
                false,
                false,
                true,
            ),
            (Some([0.24, 1.4, 1048576.]), None, CpuGuideMode::Hdr, true, false, false),
            (Some([1.; 3]), None, CpuGuideMode::Hdr, true, true, false),
            (None, crop, CpuGuideMode::Standard, false, true, false),
            (None, crop, CpuGuideMode::Standard, true, false, true),
            (None, None, CpuGuideMode::Off, false, false, true),
        ] {
            ctx.camera_background = background;
            ctx.camera_background_map = mapped.then(|| map.clone());
            ctx.env = if sky { directional.clone() } else { flat.clone() };
            let win = Window::new(opts.width, opts.height, window);
            for aperture in [0., 0.035] {
                let cam = CpuCam::from_rays(win, &rays, aperture, 3.);
                let pixels = (win.w * win.h) as usize;
                let world = cpu_film::WorldTiles::new(&ctx, &cam, mode).unwrap();
                let clear = (0..pixels).filter(|&i| world.at(i).is_some()).count();
                assert!(clear > pixels / 4 && clear < pixels);
                let mut fast = layers(&ctx, pixels);
                let mut slow = Full(layers(&ctx, pixels));
                let ideal = ideal_guide_samples(&ctx.mats, mode);
                let samples = || CpuSamples::still(&ctx, opts.samples, opts.glass_samples);
                let (a, b) = if adaptive {
                    let budget = crate::adaptive::Adaptive::new(opts.samples, 0.02, 4).unwrap();
                    (
                        render_cpu_adaptive(&ctx, &cam, samples(), 0, mode, &ideal, budget, &mut fast),
                        render_cpu_adaptive(&ctx, &cam, samples(), 0, mode, &ideal, budget, &mut slow),
                    )
                } else {
                    (
                        render_cpu_impl::<false>(&ctx, &cam, samples(), 73, None, mode, &ideal, &mut fast),
                        render_cpu_impl::<false>(&ctx, &cam, samples(), 73, None, mode, &ideal, &mut slow),
                    )
                };
                assert!(a.0 == b.0 && a.1 == b.1 && a.2 == b.2);
                assert!(fast.depth == slow.0.depth);
                assert!(fast.groups == slow.0.groups);
                let lens = CpuCam::from_rays(win, &rays, 0.01, 0.);
                assert!(cpu_film::WorldTiles::new(&ctx, &lens, mode).is_none());
                ctx.fog_density = 0.03;
                assert!(cpu_film::WorldTiles::new(&ctx, &cam, mode).is_none());
                ctx.fog_density = 0.;
            }
        }
    }
}
