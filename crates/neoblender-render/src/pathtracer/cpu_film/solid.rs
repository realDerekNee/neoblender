//! Share exactly the same unoccluded camera sums over a flat backdrop.
//! The environment seen by bounced paths is unaffected.
use super::*;

#[derive(Default, Clone, Copy)]
pub(in crate::pathtracer) struct Sums {
    pub color: [f32; 3],
    pub half: [f32; 3],
    pub albedo: [f32; 3],
    pub depth: f32,
}

pub(in crate::pathtracer) struct FlatWorld {
    tiles: Tiles,
    color: [f32; 3],
    albedo: [f32; 3],
    sums: Sums,
}

impl FlatWorld {
    pub fn new(ctx: &Ctx, cam: &CpuCam, mode: CpuGuideMode) -> Option<Self> {
        if ctx.camera_background_map.is_some() || ctx.fog_density != 0. || ctx.fog_box.is_some() {
            return None;
        }
        let le = match ctx.camera_background {
            Some(rgb) => rgb,
            None if ctx.env.solid.is_some() => ctx.env.eval([0., 0., 1.]),
            _ => return None,
        };
        let tiles = Tiles::build(ctx.cpu_tree().tree(), cam)?;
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
        Some(Self {
            tiles,
            color: out.l,
            albedo,
            sums: Sums::default(),
        })
    }

    // Accumulate once per pass, in the same f32 order as each pixel
    // would. A multiply by spp would change both means and convergence.
    pub fn advance<const ADAPTIVE: bool>(&mut self, range: std::ops::Range<u32>) {
        for si in range {
            self.sums.color = add(self.sums.color, self.color);
            self.sums.albedo = add(self.sums.albedo, self.albedo);
            self.sums.depth += 65000.;
            if ADAPTIVE && crate::adaptive::is_class_a(si) {
                self.sums.half = add(self.sums.half, self.color);
            }
        }
    }

    #[inline]
    pub fn at(&self, index: usize) -> Option<&Sums> {
        self.tiles.empty(index).then_some(&self.sums)
    }
}
