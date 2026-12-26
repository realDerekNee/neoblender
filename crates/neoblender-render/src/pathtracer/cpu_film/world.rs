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
