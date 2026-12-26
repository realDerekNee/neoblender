//! For dense thumbnails, test projected faces for visibility while the
//! chunk is still hot. Keep a face only if at least one sample accepted
//! its depth. Opaque draw order is unchanged, including coplanar ties.
use super::{
    clip_project_tri, raster, GPixel, Projected, ProjectedChunk, ScreenTri, StudioSamples, Triangles, ViewCamera, TILE,
};
use rayon::prelude::*;
use std::sync::Arc;

pub(super) struct Hits {
    pub screen: Projected,
    pub samples: Vec<Vec<GPixel>>,
}

/// Parallelize across cameras when possible. A lone view needs enough
/// independent depth buffers to distribute the projection work. Limit
/// their combined size to 16 MiB and to half the estimated space for a
/// projected face per input triangle.
pub(super) fn partitions(
    faces: usize,
    pixels: usize,
    samples: StudioSamples,
    views: usize,
    workers: usize,
) -> Option<usize> {
    // Concurrent views already split projection across workers. Even
    // two faces per pixel can justify streaming in the single-sample case.
    let concurrent = views > 1 && samples == StudioSamples::One;
    let density = if concurrent { 2 } else { 4 };
    if faces < 65_536 || faces < pixels.saturating_mul(density) {
        return None;
    }
    let budget = (faces.saturating_mul(std::mem::size_of::<ScreenTri>()) / 2).min(16 << 20);
    let limit = budget / std::mem::size_of::<GPixel>() / pixels.max(1) / samples.points().len();
    let n = if views >= workers.min(8) {
        workers.min(4).min(limit)
    } else if limit >= workers.min(4) {
        workers.min(16).min(limit)
    } else if concurrent && limit >= workers.min(4).div_ceil(views) {
        workers.min(4).min(limit)
    } else {
        return None;
    };
    (n > 0).then_some(n)
}

impl Hits {
    pub fn render(
        tris: &Triangles<'_>,
        cam: &ViewCamera,
        w: usize,
        h: usize,
        samples: StudioSamples,
        n: usize,
        stable: Option<&[bool]>,
    ) -> Self {
        assert!(tris.len() <= u32::MAX as usize / 2);
        let points = samples.points();
        if n == 1 {
            return Self::part(tris, cam, w, h, points, stable, 0..tris.chunks());
        }
        // Multiple jobs per view keep the last camera in a sheet from
        // serializing the end of a render. Merge in input order: lower
        // depths win, and the earlier primitive wins an exact tie.
        let groups: Vec<_> = (0..n)
            .into_par_iter()
            .map(|i| {
                Self::part(
                    tris,
                    cam,
                    w,
                    h,
                    points,
                    stable,
                    (i * tris.chunks() / n)..((i + 1) * tris.chunks() / n),
                )
            })
            .collect();
        let mut groups = groups.into_iter();
        let mut result = groups.next().unwrap();
        for next in groups {
            result.screen.0.extend(next.screen.0);
            for (out, pass) in result.samples.iter_mut().zip(next.samples) {
                for (dst, src) in out.iter_mut().zip(pass) {
                    if src.z_ndc < dst.z_ndc {
                        *dst = src;
                    }
                }
            }
        }
        result
    }

    fn part(
        tris: &Triangles<'_>,
        cam: &ViewCamera,
        w: usize,
        h: usize,
        points: &[[f32; 2]],
        stable: Option<&[bool]>,
        range: std::ops::Range<usize>,
    ) -> Self {
        let mut hits = vec![vec![GPixel::default(); w * h]; points.len()];
        let mut chunks = Vec::with_capacity(range.len());
        for i in range {
            let mut out = ProjectedChunk {
                faces: Vec::new(),
                clipped: Vec::new(),
            };
            // A chunk containing a moving object still needs its complete
            // projection for the first pose. Keep its faces out of the
            // static depth buffer, even if they happen to be hidden now.
            let fixed = stable.is_none_or(|chunks| chunks[i]);
            let mut accept = |st: &ScreenTri, slot: usize| {
                if !fixed {
                    return true;
                }
                let id = (i * Projected::STRIDE + slot) as u32;
                if points.len() == 1 {
                    return draw(st, id, &mut hits[0], w, h, points[0]);
                }
                let mut any = false;
                for (gbuf, &point) in hits.iter_mut().zip(points) {
                    any |= draw(st, id, gbuf, w, h, point);
                }
                any
            };
            for (j, tri) in tris.chunk(i).iter().enumerate() {
                clip_project_tri(
                    (i * Projected::CHUNK + j) as u32,
                    tri,
                    cam,
                    w as f32,
                    h as f32,
                    &mut out,
                    &mut accept,
                );
            }
            chunks.push(Arc::new(out));
        }
        Self {
            screen: Projected(chunks),
            samples: hits,
        }
    }
}

#[inline]
fn draw(st: &ScreenTri, id: u32, gbuf: &mut [GPixel], w: usize, h: usize, sample: [f32; 2]) -> bool {
    let mut any = false;
    let store = |slot: &mut GPixel, hit: GPixel, _| {
        *slot = hit;
        any = true;
    };
    // Within a tile the bounding box itself determines the edge function
    // origins. Crossing a tile calls for a fresh origin and rounding.
    let (lx, rx) = (st.min_x as usize / TILE, st.max_x as usize / TILE);
    let (ly, ry) = (st.min_y as usize / TILE, st.max_y as usize / TILE);
    if lx == rx && ly == ry {
        let mut tile = raster::Tile {
            band: gbuf,
            x0: 0,
            y0: 0,
            tw: w,
            th: h,
            wu: w,
            sample,
        };
        tile.draw::<false>(st, id, store);
    } else {
        let mut store = store;
        for ty in ly..=ry {
            let y0 = ty * TILE;
            for tx in lx..=rx {
                let x0 = tx * TILE;
                let mut tile = raster::Tile {
                    band: &mut gbuf[y0 * w..],
                    x0,
                    y0,
                    tw: TILE.min(w - x0),
                    th: TILE.min(h - y0),
                    wu: w,
                    sample,
                };
                tile.draw::<false>(st, id, &mut store);
            }
        }
    }
    any
}
#[cfg(test)]
mod tests {
    use super::super::{visibility, Vec3};
    use super::*;
    use crate::bvh::PackedTri;

    #[test]
    fn streamed_depth_keeps_identical_coverage_for_clipping_tiles_and_depth_ties() {
        let (w, h) = (123, 79);
        let cam = ViewCamera::build_persp(
            Vec3::ZERO,
            -Vec3::Z,
            Vec3::Y,
            std::f64::consts::FRAC_PI_2,
            w as f64 / h as f64,
            1.,
            8.,
        );
        let mut seed = 387693u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32
        };
        let mut tris = Vec::new();
        for i in 0..=(Projected::CHUNK * 2 + 17) {
            let mut tri = PackedTri {
                v0: [rand() * 8. - 4., rand() * 6. - 3., -rand() * 6. - 0.2],
                e1: [rand() * 0.8, rand() * 0.5, -rand() * 0.7],
                e2: [-rand() * 0.4, rand() * 0.7, rand() * 0.3],
                ..Default::default()
            };
            if i % 79 == 0 {
                tri.v0 = [0., 0.3, -0.5];
                tri.e1 = [-0.8, -0.7, -1.5];
                tri.e2 = [0.8, -0.7, -1.5];
            }
            tris.push(tri);
            if i % 151 == 0 {
                tris.push(tri);
            }
        }
        let reference = Projected::new(&tris, &cam, w as u32, h as u32);
        let mut stable = vec![true; reference.0.len()];
        for partial in [false, true] {
            stable[1] = !partial;
            for samples in [StudioSamples::One, StudioSamples::Four, StudioSamples::Sixteen] {
                let layer = visibility::StaticLayer::prepare(&reference, &stable, w, h, samples).unwrap();
                for n in [1, 3] {
                    let actual = Hits::render(
                        &Triangles::borrowed(&tris),
                        &cam,
                        w,
                        h,
                        samples,
                        n,
                        partial.then_some(&stable),
                    );
                    if partial {
                        let changed = &actual.screen.0[1];
                        let expected = &reference.0[1];
                        assert_eq!(changed.faces.len(), expected.faces.len());
                        assert_eq!(changed.clipped.len(), expected.clipped.len());
                    }
                    assert!(actual.screen.ordered().count() < reference.ordered().count());
                    for (pass, hits) in actual.samples.iter().enumerate() {
                        for (ty, band) in hits.chunks(w * TILE).enumerate() {
                            for (hit, expected) in band.iter().zip(layer.band(pass, ty)) {
                                assert_eq!(hit.z_ndc.to_bits(), expected.z_ndc.to_bits());
                                assert_eq!(hit.b0.to_bits(), expected.b0.to_bits());
                                assert_eq!(hit.b1.to_bits(), expected.b1.to_bits());
                                if expected.tri_idx == u32::MAX {
                                    assert_eq!(hit.tri_idx, u32::MAX);
                                    continue;
                                }
                                let st = actual.screen.get(hit.tri_idx);
                                let old = reference.get(expected.tri_idx);
                                assert_eq!(st.source, old.source);
                                assert_eq!(
                                    st.bary(&actual.screen, hit.b0, hit.b1),
                                    old.bary(&reference, expected.b0, expected.b1)
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn depth_buffers_are_budgeted_across_partitions_and_passes() {
        use StudioSamples::{Four, One, Sixteen};
        assert_eq!(partitions(780_000, 30_000, One, 9, 8), Some(4));
        assert_eq!(partitions(120_000, 30_000, Four, 9, 8), Some(2));
        assert_eq!(partitions(120_000, 30_000, Sixteen, 9, 8), None);
        assert_eq!(partitions(780_000, 30_000, One, 1, 8), Some(8));
        assert_eq!(partitions(780_000, 30_000, Sixteen, 1, 8), None);
        assert_eq!(partitions(780_000, 30_000, One, 1, 1), Some(1));
        assert_eq!(partitions(780_000, 65_536, Sixteen, 9, 8), Some(1));
        assert_eq!(partitions(780_000, 65_537, Sixteen, 9, 8), None);
        assert_eq!(partitions(780_000, 320 * 192, Four, 1, 8), Some(4));
        assert_eq!(partitions(780_000, 640 * 360, One, 1, 8), None);
        assert_eq!(partitions(780_000, 400_000, One, 9, 8), None);
        assert_eq!(partitions(30_000, 10_000, One, 9, 8), None);
        assert_eq!(partitions(1_036_800, 960 * 540, One, 2, 4), Some(2));
        assert_eq!(partitions(1_036_800, 960 * 540, One, 1, 4), None);
        assert_eq!(partitions(1_036_800, 960 * 540, Four, 2, 4), None);
    }
}
