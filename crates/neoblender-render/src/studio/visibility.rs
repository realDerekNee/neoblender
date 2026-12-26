//! Reuse opaque visibility, never lit pixels. A fixed projection and a
//! fixed triangle address are both necessary: the primitive ID breaks
//! equal-depth ties and selects attributes for the deferred shader.
use super::{raster, GPixel, Projected, StudioSamples, TILE};
use rayon::prelude::*;

pub(super) fn bins(screen: &Projected, w: usize, h: usize, include: impl Fn(usize) -> bool) -> Vec<Vec<u32>> {
    let columns = w.div_ceil(TILE);
    let mut bins = vec![Vec::new(); columns * h.div_ceil(TILE)];
    for (i, chunk) in screen.0.iter().enumerate() {
        if !include(i) {
            continue;
        }
        for (j, st) in chunk.faces.iter().enumerate() {
            let id = (i * Projected::STRIDE + j) as u32;
            let tx0 = st.min_x as usize / TILE;
            let tx1 = st.max_x as usize / TILE;
            let ty0 = st.min_y as usize / TILE;
            let ty1 = st.max_y as usize / TILE;
            for ty in ty0..=ty1 {
                let row_off = ty * columns;
                for tx in tx0..=tx1 {
                    bins[row_off + tx].push(id);
                }
            }
        }
    }
    bins
}

pub(super) fn mostly_static(stable: &[bool]) -> bool {
    stable.iter().filter(|&&v| v).count() * 2 >= stable.len()
}

/// One sample per pixel per pass. Decline the extra buffer for large
/// viewports, sparse scenes, or materials requiring ordered alpha blending.
pub(super) struct StaticLayer {
    samples: Vec<Vec<GPixel>>,
    stride: usize,
}

impl StaticLayer {
    pub(super) fn from_samples(samples: Vec<Vec<GPixel>>, w: usize) -> Self {
        Self {
            samples,
            stride: w * TILE,
        }
    }

    pub(super) fn prepare(
        screen: &Projected,
        stable: &[bool],
        w: usize,
        h: usize,
        samples: StudioSamples,
    ) -> Option<Self> {
        const MAX: usize = (16 << 20) / std::mem::size_of::<GPixel>();
        let points = samples.points();
        let passes = points.len();
        if w.saturating_mul(h) > MAX / passes || !mostly_static(stable) {
            return None;
        }
        let bins = bins(screen, w, h, |i| stable[i]);
        let cols = w.div_ceil(TILE);
        let samples = points
            .par_iter()
            .map(|&sample| {
                let mut pass = vec![GPixel::default(); w * h];
                pass.par_chunks_mut(w * TILE).enumerate().for_each(|(ty, band)| {
                    let y0 = ty * TILE;
                    let th = (h - y0).min(TILE);
                    for (tx, bin) in bins[ty * cols..(ty + 1) * cols].iter().enumerate() {
                        let x0 = tx * TILE;
                        let mut tile = raster::Tile {
                            band,
                            x0,
                            y0,
                            tw: (w - x0).min(TILE),
                            th,
                            wu: w,
                            sample,
                        };
                        for &id in bin {
                            tile.draw::<false>(screen.get(id), id, |slot, hit, _| *slot = hit);
                        }
                    }
                });
                pass
            })
            .collect();
        Some(Self::from_samples(samples, w))
    }

    pub(super) fn band(&self, pass: usize, ty: usize) -> &[GPixel] {
        let data = &self.samples[pass];
        &data[ty * self.stride..((ty + 1) * self.stride).min(data.len())]
    }
}
#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::bvh::FrameBatch;

    fn fixture(alpha: bool, dense: bool) -> (Scene, Vec<EvaluatedFrame>) {
        let mut session = neoblender_dsl::SceneSession::new();
        // A and Z coincide at the midpoint but belong to different chunks.
        // The lower primitive ID must win the depth tie, even though its
        // moving chunk is drawn after all static surfaces.
        let (segs, rings) = if dense { (256, 132) } else { (128, 64) };
        session
            .eval_script(
                &format!(
                    r#"a=box(1,.08,.6)|mat("gold")
m=sphere(.7,{segs},{rings})|move(1.15,.25,0)|mat("wood")
z=box(1,.08,.6)|mat("steel")
cam("c",pos=(0,-5,.7),target=(0,0,0),lens=46)"#
                ),
                true,
            )
            .unwrap();
        let mut scene = session.scene;
        if alpha {
            for mat in scene.materials.values_mut() {
                mat.alpha = 0.44;
            }
        }
        let mut frames = Vec::new();
        for (i, x) in [-0.88, 0., 0.56, 0.75, -0.2].into_iter().enumerate() {
            let t = &mut scene.objects.get_mut("a").unwrap().transform;
            t.translation = [x, 0., 0.];
            t.scale = match i {
                2 => [-1., 1., 1.],
                3 => [0.; 3],
                _ => [1.; 3],
            };
            frames.push(neoblender_kernel::evaluate_frame(&scene, i as f64));
        }
        frames.last_mut().unwrap().camera_pos = [3., -3., 1.4];
        (scene, frames)
    }

    #[test]
    fn shared_coverage_handles_ties_mirrors_zero_scale_alpha_and_new_cameras() {
        for (alpha, dense) in [(false, false), (true, false), (false, true)] {
            let (scene, frames) = fixture(alpha, dense);
            let batch = FrameBatch::prepare(&scene, frames.iter()).unwrap();
            let opts = StudioOptions {
                width: 133,
                height: 87,
                view: StudioView::Camera,
                show_axes: false,
                show_labels: false,
                ssao: true,
                wireframe: false,
            };
            let bounds = resolve_scene_aabb(&scene, &frames[0]);
            let (cam, _) = build_view_camera(
                &scene,
                &frames[0],
                opts.view,
                &bounds,
                opts.width as f64 / opts.height as f64,
                None,
            );
            for samples in [StudioSamples::One, StudioSamples::Four, StudioSamples::Sixteen] {
                let resources = StudioResources::with_samples(samples);
                let cache = ProjectionCache::prepare(&batch, &scene, &cam, opts.width, opts.height, &resources);
                assert_eq!(cache.layer.is_some(), !alpha);
                assert!(!cache.stable[0]);
                assert!(*cache.stable.last().unwrap());
                for (i, fr) in frames.iter().enumerate() {
                    let (tris, materials) = batch.geometry(i);
                    assert_eq!(tris.shares(batch.base()), i != 3);
                    let opt = StudioOptions {
                        wireframe: i == 2,
                        ..opts.clone()
                    };
                    let actual = render_prepared(
                        &scene,
                        fr,
                        &opt,
                        &tris,
                        Some(&cache),
                        materials,
                        &resources,
                        &OnceLock::new(),
                    );
                    let expected = render_studio_sampled(&scene, fr, &opt, samples);
                    assert!(actual.rgba == expected.rgba, "frame {i}, {samples:?}, alpha={alpha}");
                }
                // Different resolution and samples must never see stale hits.
                let (tris, materials) = batch.geometry(1);
                let opt = StudioOptions {
                    width: 145,
                    height: 93,
                    ..opts.clone()
                };
                let actual = render_prepared(
                    &scene,
                    &frames[1],
                    &opt,
                    &tris,
                    Some(&cache),
                    materials,
                    &StudioResources::default(),
                    &OnceLock::new(),
                );
                assert!(actual.rgba == render_studio(&scene, &frames[1], &opt).rgba);
            }
        }
    }

    #[test]
    fn extra_depth_memory_is_bounded_for_high_sample_counts() {
        let screen = Projected(Vec::new());
        assert!(super::StaticLayer::prepare(&screen, &[], 512, 512, StudioSamples::Sixteen).is_none());
    }
}
