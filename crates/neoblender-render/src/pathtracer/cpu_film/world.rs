//! Camera samples that miss all geometry, even after pixel jitter. A
//! textured world still uses every original ray direction. A constant
//! world can share the entire prefix, including the adaptive strata.
//! Indirect lighting never uses these tiles.
use super::*;

#[derive(Default, Clone, Copy)]
pub(in crate::pathtracer) struct WorldSums {
    pub color: [f32; 3],
    pub half: [f32; 3],
    pub albedo: [f32; 3],
    pub depth: f32,
}

#[derive(Clone, Copy)]
struct Sample {
    color: [f32; 3],
    albedo: [f32; 3],
}

impl Sample {
    #[inline]
    fn miss(ctx: &Ctx, mode: CpuGuideMode, le: [f32; 3]) -> Self {
        // Primary miss, unit throughput, no competing light-sampling
        // technique. Reuse the same transport clamp as the estimator.
        let mut out = PathOut {
            sharp_caustics: ctx.sharp_caustics,
            ..Default::default()
        };
        add_path_contribution::<false>(
            ctx.transport,
            &mut out,
            GlassBranch::Other,
            &mut GlassSplitSample::default(),
            le,
            -1,
        );
        let albedo = if mode == CpuGuideMode::Off {
            [0.; 3]
        } else {
            path_guide([1.; 3], le, mode == CpuGuideMode::Hdr)
        };
        Self { color: out.l, albedo }
    }
}

impl WorldSums {
    #[inline]
    fn include<const ADAPTIVE: bool>(&mut self, sample: Sample, si: u32) {
        self.color = add(self.color, sample.color);
        self.albedo = add(self.albedo, sample.albedo);
        if ADAPTIVE && crate::adaptive::is_class_a(si) {
            self.half = add(self.half, sample.color);
        }
    }
}

pub(in crate::pathtracer) struct WorldTiles {
    tiles: Tiles,
    mode: CpuGuideMode,
    flat: Option<Sample>,
    sums: WorldSums,
}

impl WorldTiles {
    pub fn new(ctx: &Ctx, cam: &CpuCam, mode: CpuGuideMode) -> Option<Self> {
        if ctx.fog_density != 0. || ctx.fog_box.is_some() {
            return None;
        }
        let tiles = Tiles::build(ctx.cpu_tree().tree(), cam)?;
        let flat =
            if ctx.camera_background_map.is_none() && (ctx.camera_background.is_some() || ctx.env.solid.is_some()) {
                Some(Sample::miss(ctx, mode, ctx.camera_radiance([0., 0., 1.])))
            } else {
                None
            };
        Some(Self {
            tiles,
            mode,
            flat,
            sums: WorldSums::default(),
        })
    }

    pub fn for_rows(ctx: &Ctx, cam: &CpuCam) -> Option<Self> {
        // A row client may request one scanline of a very large image.
        // Never allocate more than 4 MiB of coverage for its entire film.
        if !Tiles::fits_row_cache(cam) {
            return None;
        }
        Self::new(ctx, cam, CpuGuideMode::Standard)
    }

    // Unlike a cumulative preview, each returned band is a fresh sum
    // over arbitrary sample indices. Workers can repeat or reorder bands.
    pub fn begin_band(&mut self, range: std::ops::Range<u32>) {
        self.sums = WorldSums::default();
        if self.flat.is_some() {
            self.advance::<false>(range);
        }
    }

    // Accumulate once per pass, in the same f32 order as each pixel
    // would. A multiply by spp would change both means and convergence.
    pub fn advance<const ADAPTIVE: bool>(&mut self, range: std::ops::Range<u32>) {
        for si in range {
            self.sums.depth += 65000.;
            if let Some(sample) = self.flat {
                self.sums.include::<ADAPTIVE>(sample, si);
            }
        }
    }

    #[inline]
    pub fn at(&self, index: usize) -> Option<&Self> {
        self.tiles.empty(index).then_some(self)
    }

    pub fn accumulate<const ADAPTIVE: bool>(
        &self,
        ctx: &Ctx,
        cam: &CpuCam,
        index: usize,
        seed: u32,
        range: std::ops::Range<u32>,
        mut prefix: WorldSums,
    ) -> WorldSums {
        if self.flat.is_some() {
            return self.sums;
        }
        let (x, y) = cam.frame_xy(index);
        prefix.depth = self.sums.depth;
        for si in range {
            let (_, _, d) = cam.ray(x, y, seed, si);
            prefix.include::<ADAPTIVE>(Sample::miss(ctx, self.mode, ctx.camera_radiance(d)), si);
        }
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_cache_handles_bands_out_of_order_changes_of_camera_and_new_sample_ranges() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"env("solid",color=#efd38b,strength=2.41)
orb=sphere(.4,20,12) | mat("clear_glass")"#,
            true,
        )
        .unwrap();
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
        let mut p = Progressive::new(&s.scene, &frame, 6);
        let mut camera = ProgressiveCamera {
            eye: [0., 0., 3.],
            fwd: [0., 0., -1.],
            right: [1., 0., 0.],
            up: [0., 1., 0.],
            half_w: 0.53,
            half_h: 0.37,
            aperture: 0.,
            focus: 3.,
        };
        let (w, h) = (77, 53);
        assert!(p.render_rows(&camera, w, h, 70, 83, 4, 5, 7).is_empty());
        assert!(p.background.is_none());
        for (spp, base, eye, aperture, focus, w) in [
            (3, 1, 0., 0., 3., w),
            (5, 18, 0., 0., 3., w),
            (2, 4, 0.55, 0., 3., w),
            (4, 0, 0.55, 0.1, 2., w),
            (1, 9, 0.55, 0.1, 5., w),
            (3, 3, 0., 0.1, 5., 101),
        ] {
            camera.eye[0] = eye;
            camera.aperture = aperture;
            camera.focus = focus;
            let after = p.render_rows(&camera, w, h, 17, h, spp, 17, base);
            let mut before = p.render_rows(&camera, w, h, 0, 17, spp, 17, base);
            let (cam, world) = p.background.as_mut().unwrap();
            assert!(world.is_some());
            assert_eq!(cam.w, w);
            assert_eq!(cam.eye, camera.eye);
            assert_eq!(cam.aperture, aperture);
            assert_eq!(cam.focus, focus);
            let saved = world.take();
            let reference = p.render_rows(&camera, w, h, 0, h, spp, 17, base);
            before.extend(after);
            assert!(before == reference);
            p.background.as_mut().unwrap().1 = saved;
        }
        let mut c = p.background.unwrap().0;
        c.w = 32000;
        c.h = 32000;
        assert!(!Tiles::fits_row_cache(&c));
    }
}
