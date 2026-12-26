//! Primary backgrounds. Keep the environment in light sampling, shadows,
//! reflections and refractions. Only an uncovered primary sample sees clear film.
use super::*;
use cpu_lightmix::{Layers, Record};
mod contact;
mod tiles;
mod world;
pub use contact::ContactShadow;
use tiles::Tiles;
pub(super) use world::{WorldSums, WorldTiles};

/// How direct camera rays that miss every visible surface appear in a still.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilmBackground {
    /// Render the camera background or world, using the usual device policy.
    #[default]
    Scene,
    /// CPU coverage from the path samples. RGB is unassociated with alpha.
    Transparent,
    /// Transparent CPU film with a virtual receiver for ambient contact shadows.
    Contact(ContactShadow),
}

impl FilmBackground {
    /// Both cut-out modes use straight alpha.
    pub fn is_transparent(self) -> bool {
        !matches!(self, Self::Scene)
    }

    /// Optional contact shadow settings on a cut-out.
    pub fn contact_shadow(self) -> Option<ContactShadow> {
        match self {
            Self::Contact(shadow) => Some(shadow),
            _ => None,
        }
    }

    /// Render a still, optionally with a transparent background. Transparent
    /// film keeps glass as a surface and uses the world behind it. A single
    /// coverage channel cannot describe depth-dependent volumes or a glow
    /// extending beyond the silhouette. An explicit GPU request returns
    /// an error if the device or the requested feature is unavailable.
    pub fn render(
        self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        opts: &PathTraceOptions,
    ) -> Result<(ImageBuffer, PathTraceStats), String> {
        match self {
            Self::Scene if opts.device == RenderDevice::Gpu => render_pathtrace_gpu_only(scene, frame, opts),
            Self::Scene => Ok(render_pathtrace_with_stats(scene, frame, opts)),
            Self::Transparent | Self::Contact(_) => transparent(scene, frame, opts, self.contact_shadow()),
        }
    }
}

// One u32 per pixel. Count only first visible surfaces, including those
// behind null/cutout events. On the final pass overwrite the counts with
// 8-bit coverage, using the actual path count (adaptive or extra glass).
struct Coverage {
    counts: Vec<u32>,
    tiles: Option<Tiles>,
}

struct Band<'a> {
    counts: &'a mut [u32],
    tiles: Option<&'a Tiles>,
    start: usize,
    index: usize,
}

impl Layers for Coverage {
    fn world_tiles(&self, _: &Ctx, _: &CpuCam, _: CpuGuideMode) -> Option<WorldTiles> {
        None
    }

    fn bands(&mut self, span: usize, count: usize) -> impl IndexedParallelIterator<Item = impl Record + Send + '_> {
        debug_assert_eq!(self.counts.len().div_ceil(span), count);
        let tiles = self.tiles.as_ref();
        self.counts
            .par_chunks_mut(span)
            .enumerate()
            .map(move |(i, counts)| Band {
                counts,
                tiles,
                start: i * span,
                index: 0,
            })
    }
}

impl Record for Band<'_> {
    fn empty(&self, index: usize) -> bool {
        self.tiles.is_some_and(|m| m.empty(self.start + index))
    }

    fn pixel(&mut self, index: usize) {
        self.index = index;
    }

    fn clear_background(&self) -> bool {
        true
    }

    fn covered(&mut self) {
        self.counts[self.index] += 1;
    }

    fn color_samples(&mut self, index: usize, paths: u32) -> u32 {
        let hits = self.counts[index];
        self.counts[index] = coverage_byte(hits, paths);
        hits.max(1)
    }

    fn adaptive_samples(&mut self, index: usize, paths: u32, target: u32, extra_hits: impl FnOnce() -> u32) -> u32 {
        let hits = self.counts[index];
        if paths < target && hits != 0 && hits < paths {
            // Even a black silhouette on black has coverage noise. Finish
            // its Sobol prefix, keeping the radiance and guide divisor
            // tied to shaded hits only.
            self.counts[index] = coverage_byte(hits + extra_hits(), target);
            hits
        } else {
            self.color_samples(index, paths)
        }
    }
}

fn coverage_byte(hits: u32, paths: u32) -> u32 {
    debug_assert!(hits <= paths && paths > 0);
    ((u64::from(hits) * 255 + u64::from(paths / 2)) / u64::from(paths)) as u32
}

struct Visibility(bool);

impl Record for Visibility {
    fn clear_background(&self) -> bool {
        true
    }
    fn covered(&mut self) {
        self.0 = true;
    }
    fn coverage_only(&self) -> bool {
        true
    }
}

// Share camera visibility, stochastic alpha, transparent bounce limits
// and contact handling with shaded rays. Stop at the first real surface.
pub(super) fn extra_hits(
    trace: &CpuTrace,
    cam: &CpuCam,
    index: usize,
    seed: u32,
    samples: std::ops::Range<u32>,
) -> u32 {
    let (fx, fy) = cam.frame_xy(index);
    let mut hits = 0;
    for si in samples {
        let (mut s, o, d) = cam.ray(fx, fy, seed, si);
        let mut visible = Visibility(false);
        trace_recorded::<false>(
            trace,
            o,
            d,
            &mut s,
            &mut GlassSplitSample::default(),
            CpuGuideMode::Off,
            &mut visible,
        );
        hits += u32::from(visible.0);
    }
    hits
}

// Empty samples would pull the foreground toward black during denoising.
// Extend the nearest covered pixel in L1 distance for a narrow border.
// The low byte remains the original coverage. Higher bits temporarily
// store how far a propagated value can still travel. Two sweeps suffice
// and require no extra image, even at high resolution.
const BORDER: u32 = 12;

impl FilmBackground {
    pub(crate) fn border(self, scene: &Scene, denoise: bool) -> u32 {
        if self.is_transparent() && (denoise || scene.environment.look.as_ref().is_some_and(|l| l.chromatic > 0.)) {
            BORDER
        } else {
            0
        }
    }
}

fn extend(alpha: &mut [u32], width: usize, color: &mut [[f32; 3]], albedo: &mut [[f32; 3]], normal: &mut [[f32; 3]]) {
    let reach = |a: u32| if a & 255 != 0 { BORDER + 1 } else { a >> 8 };
    let length = alpha.len();
    let mut propagate = |i: usize, j: usize| {
        let left = reach(alpha[j]).saturating_sub(1);
        if left > reach(alpha[i]) {
            alpha[i] = left << 8;
            color[i] = color[j];
            if !albedo.is_empty() {
                albedo[i] = albedo[j];
                normal[i] = normal[j];
            }
        }
    };
    for y in (0..length).step_by(width) {
        for i in y..y + width {
            if i > y {
                propagate(i, i - 1);
            }
            if y > 0 {
                propagate(i, i - width);
            }
        }
    }
    for y in (0..length).step_by(width).rev() {
        for i in (y..y + width).rev() {
            if i + 1 < y + width {
                propagate(i, i + 1);
            }
            if i + width < length {
                propagate(i, i + width);
            }
        }
    }
}

fn transparent(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    contact: Option<ContactShadow>,
) -> Result<(ImageBuffer, PathTraceStats), String> {
    if opts.device == RenderDevice::Gpu {
        return Err("transparent film requires CPU tracing".into());
    }
    let env = &scene.environment;
    if env.fog_box.is_some() || env.fog_density > 0. || crate::haze::haze_wanted(env) {
        return Err("transparent film requires a surface scene without volumes or haze".into());
    }
    if env.bloom.as_ref().is_some_and(|b| b.strength > 0.) {
        return Err("transparent film cannot preserve bloom outside the silhouette".into());
    }
    let t = Instant::now();
    let win = Window::new(opts.width.max(1), opts.height.max(1), opts.window);
    let count = u64::from(win.w) * u64::from(win.h);
    if count > (isize::MAX as u64 / 36).min(u32::MAX as u64 / 4) {
        return Err("invalid transparent film dimensions".into());
    }
    let (ctx, rays, aperture, focus) = prepare_still(scene, frame, opts, true, true, |_, _| {});
    prepare_cpu_tables(&ctx);
    let cam = CpuCam::from_rays(win, &rays, aperture, focus);
    let spp = opts.samples.max(1);
    let seed = (opts.seed as u32) ^ ((opts.seed >> 32) as u32);
    let samples = CpuSamples::still(&ctx, spp, opts.glass_samples);
    let denoise = opts.denoise && win.film_w >= 4 && win.film_h >= 4 && !denoise_disabled_by_env();
    let mode = CpuGuideMode::for_render(&ctx, denoise && win.w >= 4 && win.h >= 4);
    let mut film = Coverage {
        counts: vec![0; count as usize],
        tiles: Tiles::build(ctx.cpu_tree().tree(), &cam),
    };
    // Use only covered rays for the guide planes too. Independent pinhole
    // guides could sample the background and mix its colour into the edge.
    let (mut color, mut albedo, mut normal) = if let Some(a) = crate::adaptive::Adaptive::for_still(spp, denoise) {
        render_cpu_adaptive(&ctx, &cam, samples, seed, mode, &[], a, &mut film)
    } else {
        render_cpu_impl::<false>(&ctx, &cam, samples, seed, None, mode, &[], &mut film)
    };
    if FilmBackground::Transparent.border(scene, denoise) > 0 {
        extend(&mut film.counts, win.w as usize, &mut color, &mut albedo, &mut normal);
    }
    let contact = contact.filter(|c| c.opacity > 0.);
    if let Some(c) = contact {
        c.trace(&ctx, &cam, seed, spp, &mut film.counts);
    }
    let trace_ms = t.elapsed().as_secs_f64() * 1e3;
    let transmissive = ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
    let result = finish_render(
        opts,
        win,
        spp,
        color,
        albedo,
        normal,
        None,
        trace_ms,
        "cpu",
        transmissive,
        None,
        None,
        None,
        None,
        None,
    );
    let (mut img, mut stats) = apply_still_look(scene, opts, result);
    if let Some(c) = contact {
        let t = Instant::now();
        c.composite(&mut img, &film.counts, spp, denoise);
        stats.trace_ms += t.elapsed().as_secs_f64() * 1e3;
        return Ok((img, stats));
    }
    for (pixel, alpha) in img.rgba.chunks_exact_mut(4).zip(film.counts) {
        if alpha as u8 == 0 {
            pixel.fill(0);
        } else {
            pixel[3] = alpha as u8;
        }
    }
    Ok((img, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_kernel::evaluate_frame;

    fn scene(material: &str) -> Scene {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            &format!(
                r#"
env("studio_softbox", strength=.65)
subject = box(1.7,.2,1.2) | mat("{material}")
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=42)
"#
            ),
            true,
        )
        .unwrap();
        s.scene
    }

    fn opts() -> PathTraceOptions {
        PathTraceOptions {
            width: 56,
            height: 39,
            samples: 12,
            denoise: false,
            device: RenderDevice::Cpu,
            ..Default::default()
        }
    }

    fn draw(scene: &Scene, options: &PathTraceOptions) -> ImageBuffer {
        let frame = evaluate_frame(scene, 0.);
        let (img, st) = FilmBackground::Transparent.render(scene, &frame, options).unwrap();
        assert_eq!(st.device, "cpu");
        img
    }

    #[test]
    fn explicit_gpu_reports_unsupported_film_before_tracing() {
        let s = scene("clear_glass");
        let frame = evaluate_frame(&s, 0.);
        let mut o = opts();
        o.device = RenderDevice::Gpu;
        let rejected =
            |film: FilmBackground, options: &PathTraceOptions| film.render(&s, &frame, options).err().unwrap();
        assert!(rejected(FilmBackground::Transparent, &o).contains("transparent film"));
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        assert!(rejected(FilmBackground::Scene, &o).contains("GPU"));
        o.glass_samples = o.samples + 1;
        assert!(rejected(FilmBackground::Scene, &o).contains("glass"));
    }

    #[test]
    fn coverage_precedes_display_and_preserves_straight_edges() {
        let mut s = scene("emissive_cyan");
        s.environment.strength = 0.;
        s.environment.camera_background = Some([99., 0., 0.]);
        let image = draw(&s, &opts());
        let solid = image.get_pixel(28, 19);
        assert_eq!(solid[3], 255);
        assert!(solid[1] > 40);
        let mut partial = 0;
        for px in image.rgba.chunks_exact(4) {
            match px[3] {
                0 => assert_eq!(px, [0; 4]),
                255 => (),
                _ => {
                    partial += 1;
                    for i in 0..3 {
                        assert!(px[i].abs_diff(solid[i]) <= 1, "{px:?} {solid:?}");
                    }
                }
            }
        }
        assert!(partial > 20);
        s.environment.camera_background = Some([0., 100., 40.]);
        assert_eq!(draw(&s, &opts()).rgba, image.rgba);
        let rect = PixelRect {
            x: 8,
            y: 6,
            w: 38,
            h: 17,
        };
        let crop = draw(
            &s,
            &PathTraceOptions {
                window: Some(rect),
                ..opts()
            },
        );
        assert_eq!(crop.rgba, crate::region::crop(&image, rect).rgba);
    }

    #[test]
    fn glass_and_mirrors_retain_world_but_camera_hidden_objects_do_not_cover() {
        for material in ["chrome", "clear_glass"] {
            let mut s = scene(material);
            // The glass preset also has cutout alpha. Isolate physical
            // transmission from those independent null events here.
            let id = s.objects.values().next().unwrap().material_id.clone();
            s.materials.get_mut(&id).unwrap().alpha = 1.;
            let o = PathTraceOptions {
                samples: 4,
                glass_samples: 13,
                ..opts()
            };
            let image = draw(&s, &o);
            let solid = render_pathtrace(&s, &evaluate_frame(&s, 0.), &o);
            let p = image.get_pixel(28, 19);
            assert_eq!(p, solid.get_pixel(28, 19));
            assert_ne!(p, [0, 0, 0, 255]);
            assert_eq!(image.get_pixel(0, 0), [0; 4]);
            let id = s.objects.keys().next().unwrap().clone();
            s.ray_visibility.insert(
                id,
                neoblender_ir::RayVisibility {
                    camera: false,
                    ..Default::default()
                },
            );
            assert!(draw(&s, &o).rgba.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn foreground_extension_keeps_coverage_and_never_wraps_rows() {
        for (w, h) in [(37usize, 28usize), (1, 32), (35, 1), (3, 2)] {
            let mut alpha = vec![0u32; w * h];
            let mut rgb = vec![[0.; 3]; w * h];
            let a = (0, 0);
            let b = (w - 1, h - 1);
            alpha[0] = 1;
            alpha[w * h - 1] = 255;
            rgb[0] = [1.; 3];
            rgb[w * h - 1] = [2.; 3];
            let mut albedo = rgb.clone();
            let mut normal = rgb.clone();
            let before = alpha.clone();
            extend(&mut alpha, w, &mut rgb, &mut albedo, &mut normal);
            for i in 0..w * h {
                let d = |(x, y): (usize, usize)| x.abs_diff(i % w) + y.abs_diff(i / w);
                let nearest = d(a).min(d(b));
                let (signal, tap) = if nearest > BORDER as usize {
                    (0., nearest)
                } else if rgb[i] == [1.; 3] {
                    (1., d(a))
                } else {
                    (2., d(b))
                };
                assert_eq!(nearest, tap);
                assert_eq!(alpha[i] as u8, before[i] as u8);
                assert_eq!(rgb[i], [signal; 3]);
                assert_eq!(rgb[i], albedo[i]);
                assert_eq!(rgb[i], normal[i]);
            }
        }
    }

    #[test]
    fn cutout_and_glass_samples_follow_the_same_sobol_path() {
        let s = scene("clear_glass");
        let a = draw(
            &s,
            &PathTraceOptions {
                samples: 5,
                glass_samples: 37,
                ..opts()
            },
        );
        let b = draw(&s, &PathTraceOptions { samples: 37, ..opts() });
        // A full glass selection spends all 37 samples, counting only
        // paths with a real interaction even after both cutout layers.
        let p = a.get_pixel(28, 19);
        assert_eq!(p, b.get_pixel(28, 19));
        assert!(p[3] > 0 && p[3] < 255);
    }

    #[test]
    fn alpha_null_events_do_not_occupy_the_film() {
        let mut s = scene("matte_white");
        let id = s.objects.values().next().unwrap().material_id.clone();
        s.materials.get_mut(&id).unwrap().alpha = 0.;
        assert!(draw(&s, &opts()).rgba.iter().all(|&b| b == 0));
        s.materials.get_mut(&id).unwrap().alpha = 0.5;
        let image = draw(&s, &PathTraceOptions { samples: 64, ..opts() });
        let mut alpha = 0.;
        for y in 14..24 {
            for x in 23..33 {
                alpha += f64::from(image.get_pixel(x, y)[3]);
            }
        }
        // Both faces of the box must be skipped for a path to see the sky.
        assert!((0.68..0.82).contains(&(alpha / 25500.)));
    }

    #[test]
    fn tile_bounds_preserve_filtered_coverage_radiance_guides_and_adaptation() {
        let s = scene("clear_glass");
        let frame = evaluate_frame(&s, 0.);
        let options = PathTraceOptions {
            width: 157,
            height: 111,
            ..opts()
        };
        let (ctx, rays, _, focus) = prepare_still(&s, &frame, &options, true, true, |_, _| {});
        prepare_cpu_tables(&ctx);
        let tree = ctx.cpu_tree().tree();
        for (x, y, w, h) in [(0, 0, 157, 111), (2, 48, 143, 5), (97, 11, 55, 73), (4, 7, 23, 17)] {
            let win = Window::new(157, 111, Some(PixelRect { x, y, w, h }));
            for (aperture, plane) in [(0., focus), (0.08, 2.), (0.04, 8.)] {
                let cam = CpuCam::from_rays(win, &rays, aperture, plane);
                let size = (w * h) as usize;
                let render = |cull: bool, adapt: bool| {
                    let mut film = Coverage {
                        counts: vec![0; size],
                        tiles: cull.then(|| Tiles::build(tree, &cam).unwrap()),
                    };
                    if let Some(m) = &film.tiles {
                        assert!((0..size).any(|i| m.empty(i)));
                    }
                    let samples = CpuSamples::still(&ctx, 19, 23);
                    let mode = CpuGuideMode::for_render(&ctx, true);
                    let rgb = if adapt {
                        let a = crate::adaptive::Adaptive::new(19, 0.04, 4).unwrap();
                        render_cpu_adaptive(&ctx, &cam, samples, 7, mode, &[], a, &mut film)
                    } else {
                        render_cpu_impl::<false>(&ctx, &cam, samples, 7, None, mode, &[], &mut film)
                    };
                    (rgb, film.counts)
                };
                for adaptive in [false, true] {
                    let baseline = render(false, adaptive);
                    let fast = render(true, adaptive);
                    assert!(
                        baseline == fast,
                        "window {x} {y} {w} {h} adaptive {adaptive} aperture {aperture}"
                    );
                    if x == 0 {
                        assert!(fast.1.iter().any(|&v| v != 0 && v != 255));
                    }
                }
            }
        }
    }

    #[test]
    fn uncertain_tiles_trace_normally_and_empty_scenes_can_skip_every_pixel() {
        let s = scene("matte_white");
        let frame = evaluate_frame(&s, 0.);
        let (ctx, rays, _, focus) = prepare_still(&s, &frame, &opts(), true, true, |_, _| {});
        let mut cam = CpuCam::from_rays(Window::full(111, 81), &rays, 0., focus);
        let tree = ctx.cpu_tree().tree();
        let empty = Tiles::build(&crate::bvh::Bvh::empty(), &cam).unwrap();
        assert!((0..111 * 81).all(|i| empty.empty(i)));
        cam.aperture = 0.01;
        cam.focus = 4.;
        assert!(Tiles::build(tree, &cam).is_some());
        for f in [0., 0.001, f32::INFINITY, f32::NAN] {
            cam.focus = f;
            assert!(Tiles::build(tree, &cam).is_none());
        }
        cam.focus = focus;
        cam.aperture = f32::NAN;
        assert!(Tiles::build(tree, &cam).is_none());
        cam.aperture = 0.;
        cam.eye = [0.; 3];
        assert!(Tiles::build(tree, &cam).is_none());
        cam.eye = [0., 4., 0.];
        let behind = Tiles::build(tree, &cam).unwrap();
        assert!((0..111 * 81).all(|i| behind.empty(i)));
        cam.eye = rays.eye;
        cam.half_w = 1e-9;
        assert!(Tiles::build(tree, &cam).is_none());
        cam.half_w = rays.half_w;
        cam.right = cam.up;
        assert!(Tiles::build(tree, &cam).is_none());
    }

    #[test]
    fn layered_geometry_cannot_overflow_the_tile_difference_grid() {
        let s = scene("matte_white");
        let frame = evaluate_frame(&s, 0.);
        let (ctx, rays, _, focus) = prepare_still(&s, &frame, &opts(), true, true, |_, _| {});
        let tree = ctx.cpu_tree().tree();
        let cam = CpuCam::from_rays(Window::full(1280, 853), &rays, 0., focus);
        // All 8192 leaves overlap. The entire grid must still agree
        // with a single copy of the root. No triangles are read here.
        let mut root = tree.nodes[0];
        root.tri_count = 1;
        let mut layered = crate::bvh::Bvh::empty();
        layered.nodes.push(root);
        let one = Tiles::build(&layered, &cam).unwrap();
        layered.nodes.resize(16383, root);
        for (i, node) in layered.nodes.iter_mut().enumerate().take(8191) {
            node.tri_count = 0;
            node.left_or_first = (2 * i + 1) as u32;
        }
        let many = Tiles::build(&layered, &cam).unwrap();
        assert!(many.empty(0));
        assert!(!many.empty(426 * 1280 + 640));
        assert!((0..1280 * 853).all(|i| one.empty(i) == many.empty(i)));
    }

    #[test]
    fn adaptive_matte_finishes_mixed_pixels_without_changing_shaded_means() {
        // Force all shaded paths to stop at 16. Partial film coverage
        // must still equal a uniform 43, including with stochastic cutout,
        // lens sampling, a non-zero window origin and guide accumulation.
        for (mat, opacity, aperture) in [
            ("matte_black", 1., 0.),
            ("matte_white", 0.25, 0.13),
            ("clear_glass", 0.6, 0.),
        ] {
            let mut s = scene(mat);
            let id = s.objects.values().next().unwrap().material_id.clone();
            s.materials.get_mut(&id).unwrap().alpha = opacity;
            let frame = evaluate_frame(&s, 0.);
            let options = opts();
            let (ctx, rays, _, focus) = prepare_still(&s, &frame, &options, true, true, |_, _| {});
            prepare_cpu_tables(&ctx);
            let win = Window::new(
                56,
                39,
                Some(PixelRect {
                    x: 3,
                    y: 6,
                    w: 45,
                    h: 27,
                }),
            );
            let cam = CpuCam::from_rays(win, &rays, aperture, focus);
            let render = |target, adaptive| {
                let mut film = Coverage {
                    counts: vec![0; 45 * 27],
                    tiles: None,
                };
                let samples = CpuSamples::still(&ctx, target, 0);
                let mode = CpuGuideMode::for_render(&ctx, true);
                let planes = if adaptive {
                    let a = crate::adaptive::Adaptive::new(target, 1e6, 4).unwrap();
                    assert_eq!(a.first_check(), 16);
                    render_cpu_adaptive(&ctx, &cam, samples, 42, mode, &[], a, &mut film)
                } else {
                    render_cpu_impl::<false>(&ctx, &cam, samples, 42, None, mode, &[], &mut film)
                };
                (planes, film.counts)
            };
            let (shaded, low) = render(16, false);
            let (_, high) = render(43, false);
            let (refined, actual) = render(43, true);
            assert!(shaded == refined, "colour or guides changed for {mat}");
            let mut changed = 0;
            for i in 0..low.len() {
                let mixed = low[i] > 0 && low[i] < 255;
                assert_eq!(actual[i], if mixed { high[i] } else { low[i] }, "{mat} pixel {i}");
                changed += usize::from(actual[i] != low[i]);
            }
            assert!(changed > 10, "{mat} refined only {changed} pixels");
        }
    }

    #[test]
    fn adaptive_matte_skips_endpoints_and_completed_glass_paths() {
        let mut counts = [0, 16, 28, 35, 2, u32::MAX - 2];
        let mut band = Band {
            counts: &mut counts,
            tiles: None,
            start: 0,
            index: 0,
        };
        for (i, n, weight) in [(0, 16, 1), (1, 16, 16), (2, 32, 28), (3, 64, 35)] {
            assert_eq!(band.adaptive_samples(i, n, 32, || panic!("extra ray")), weight);
        }
        assert_eq!(band.adaptive_samples(4, 16, 32, || 10), 2);
        assert_eq!(band.adaptive_samples(5, u32::MAX - 1, u32::MAX, || 1), u32::MAX - 2);
        assert_eq!(counts, [0, 255, 223, 139, 96, 255]);
    }

    #[test]
    fn actual_counts_survive_partial_bands_multiple_passes_and_large_budgets() {
        let mut counts = [0, 0, u32::MAX];
        let mut band = Band {
            counts: &mut counts,
            tiles: None,
            start: 0,
            index: 0,
        };
        for _ in 0..2 {
            band.pixel(0);
            band.covered();
            band.pixel(1);
            band.covered();
        }
        assert_eq!(band.color_samples(0, 4), 2);
        assert_eq!(band.color_samples(1, 8), 2);
        assert_eq!(band.color_samples(2, u32::MAX), u32::MAX);
        assert_eq!(counts, [128, 64, 255]);
    }
}
