//! Reject empty camera tiles before taking any paths. Bounds here affect
//! primary camera rays only. Leave lighting and secondary rays alone.
use super::{CpuCam, Vec3, FILTER_WIDTH};
use crate::bvh::{Bvh, BvhNode};

const TILE: usize = 8;

pub(super) struct Tiles {
    pixels_per_row: usize,
    tiles_per_row: usize,
    coverage: Vec<i16>,
}

impl Tiles {
    pub(super) fn fits_row_cache(cam: &CpuCam) -> bool {
        let count = |n: u32| u64::from(n).div_ceil(TILE as u64);
        count(cam.w) * count(cam.h) <= (4 << 20) / size_of::<i16>() as u64
    }

    #[inline]
    pub(super) fn empty(&self, pixel: usize) -> bool {
        let x = pixel % self.pixels_per_row;
        let y = pixel / self.pixels_per_row;
        self.coverage[(y / TILE) * self.tiles_per_row + x / TILE] == 0
    }

    pub(super) fn build(tree: &Bvh, cam: &CpuCam) -> Option<Self> {
        Self::project(tree, cam, None)
    }

    // Both filter passes take their values from the same immutable
    // estimates. If the two-pixel halo contains only zeros, both
    // filtered values are exactly zero, regardless of the guide.
    pub(super) fn shadow_filter(film: &[u32], width: usize) -> Self {
        let height = film.len() / width;
        let cols = width.div_ceil(TILE);
        let rows = height.div_ceil(TILE);
        let mut coverage = vec![0i16; cols * rows];
        for (i, occupied) in coverage.iter_mut().enumerate() {
            let (x, y) = (i % cols * TILE, i / cols * TILE);
            let left = x.saturating_sub(2);
            let right = (x + TILE + 2).min(width);
            let mut scan = y.saturating_sub(2)..(y + TILE + 2).min(height);
            *occupied =
                i16::from(scan.any(|row| film[row * width + left..row * width + right].iter().any(|&p| p > 255)));
        }
        Self {
            pixels_per_row: width,
            tiles_per_row: cols,
            coverage,
        }
    }

    pub(super) fn contact(tree: &Bvh, cam: &CpuCam, receiver: super::ContactShadow) -> Option<Self> {
        Self::project(tree, cam, Some(receiver))
    }

    fn project(tree: &Bvh, cam: &CpuCam, receiver: Option<super::ContactShadow>) -> Option<Self> {
        let projection = Projection::new(cam)?;
        let w = cam.win.w as usize;
        let h = cam.win.h as usize;
        let cols = w.div_ceil(TILE);
        let rows = h.div_ceil(TILE);
        let mut coverage = vec![0i16; cols * rows];
        if !tree.nodes.is_empty() {
            // Cap the tree at 8192 terminal nodes. The difference grid
            // accumulates overlapping rectangles in constant time each,
            // even if every rectangle covers the entire film. Both signed
            // differences and prefix sums fit in i16 at this depth.
            let max_depth = coverage.len().next_power_of_two().ilog2().clamp(6, 13);
            let mut stack = vec![(0, 0)];
            while let Some((i, depth)) = stack.pop() {
                let node = &tree.nodes[i];
                let [x0, y0, x1, y1] = match receiver {
                    Some(plane) => {
                        let Some(bounds) = plane.footprint(node) else { continue };
                        projection.rect(&bounds)?
                    }
                    None => projection.rect(node)?,
                };
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                let (x0, x1) = (x0 / TILE, x1.div_ceil(TILE));
                let (y0, y1) = (y0 / TILE, y1.div_ceil(TILE));
                if (x1 - x0) * (y1 - y0) > 4 && node.tri_count == 0 && depth < max_depth {
                    let left = node.left_or_first as usize;
                    stack.extend([(left + 1, depth + 1), (left, depth + 1)]);
                    continue;
                }
                coverage[y0 * cols + x0] += 1;
                if x1 < cols {
                    coverage[y0 * cols + x1] -= 1;
                }
                if y1 < rows {
                    coverage[y1 * cols + x0] -= 1;
                    if x1 < cols {
                        coverage[y1 * cols + x1] += 1;
                    }
                }
            }
            for y in 0..rows {
                let mut line = 0;
                for x in 0..cols {
                    let i = y * cols + x;
                    line += coverage[i];
                    coverage[i] = if y == 0 { line } else { line + coverage[i - cols] };
                    debug_assert!(coverage[i] >= 0);
                }
            }
        }
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            let clear = coverage.iter().filter(|&&v| v == 0).count();
            eprintln!("hb: film skips {clear} of {} camera tiles", coverage.len());
        }
        if coverage.iter().all(|&v| v != 0) {
            return None;
        }
        Some(Self {
            pixels_per_row: w,
            tiles_per_row: cols,
            coverage,
        })
    }
}

fn vector(a: [f32; 3]) -> Vec3 {
    Vec3::from_array(a.map(f64::from))
}

// In the frame of the actual ray basis, a lens sample at (u, v, 0)
// aims through (sx F, sy F, F). Its horizontal slope at depth z differs
// from the pinhole slope by u * (1/z - 1/F), likewise for v. On either
// side of the focus plane the largest shift occurs at a depth endpoint.
// Expanding before clipping also covers out-of-frame bokeh and crops.
struct Defocus {
    radius: f64,
    inv_focus: f64,
    slope_error: f64,
}

impl Defocus {
    fn new(cam: &CpuCam, right: Vec3, up: Vec3, fwd: Vec3, eye: Vec3) -> Option<Self> {
        let radius = f64::from(cam.aperture);
        if radius == 0. {
            return Some(Self {
                radius,
                inv_focus: 0.,
                slope_error: 0.,
            });
        }
        let focus = f64::from(cam.focus);
        let origin = eye.abs().max_elem() / focus;
        if !(1e-8..=1e12).contains(&focus) || !(0.0..=focus).contains(&radius) || origin > 1024. {
            return None;
        }
        // CpuCam::lens uses dot(dir, fwd), so F in this basis can
        // differ slightly from focus. Bound the dot residual across
        // the full film, including the reconstruction filter support.
        let extent = |half: f32, n: u32| f64::from(half) * (1. + f64::from(FILTER_WIDTH) / f64::from(n));
        let x = extent(cam.half_w, cam.w);
        let y = extent(cam.half_h, cam.h);
        let residual = (fwd.length_sq() - 1.).abs() + x * right.dot(fwd).abs() + y * up.dot(fwd).abs();
        if residual > 0.001 {
            return None;
        }
        // Include f32 normalisation and cancellation when subtracting
        // the displaced eye from the world-space focus point.
        let angle = 1. + x.max(y);
        let rounding = 128. * f64::from(f32::EPSILON) * angle * (angle + origin + radius / focus);
        Some(Self {
            radius,
            inv_focus: 1. / focus,
            slope_error: rounding + radius * residual / focus,
        })
    }

    fn margin(&self, near: f64, far: f64) -> f64 {
        if self.radius == 0. {
            return 0.;
        }
        let shift = (1. / near - self.inv_focus)
            .abs()
            .max((1. / far - self.inv_focus).abs());
        self.radius * shift + self.slope_error
    }
}

struct Projection<'a> {
    lens: Defocus,
    cam: &'a CpuCam,
    right: Vec3,
    down: Vec3,
    forward: Vec3,
    eye: Vec3,
}

impl<'a> Projection<'a> {
    fn new(cam: &'a CpuCam) -> Option<Self> {
        if cam.w.max(cam.h) > 65536 || !(0.001..=16.).contains(&cam.half_w) || !(0.001..=16.).contains(&cam.half_h) {
            return None;
        }
        let [right, up, fwd, eye] = [cam.right, cam.up, cam.fwd, cam.eye].map(vector);
        // Invert the actual f32 ray basis in double precision. Even a
        // small residual in a dot-product projection grows at long lenses.
        let det = fwd.dot(right.cross(up));
        if !(0.99..=1.01).contains(&det.abs())
            || !eye.length_sq().is_finite()
            || [right, up, fwd].iter().any(|a| (a.length_sq() - 1.).abs() > 1e-4)
            || right.dot(up).abs() > 1e-4
            || right.dot(fwd).abs() > 1e-4
            || up.dot(fwd).abs() > 1e-4
        {
            return None;
        }
        Some(Self {
            cam,
            lens: Defocus::new(cam, right, up, fwd, eye)?,
            right: up.cross(fwd) / det,
            down: fwd.cross(right) / -det,
            forward: right.cross(up) / det,
            eye,
        })
    }

    // Project a conservative interval on each axis. For negative offsets
    // the smaller depth gives the lower screen coordinate. Clip against
    // the requested window only after expanding for all filter samples.
    fn rect(&self, node: &BvhNode) -> Option<[usize; 4]> {
        let lo = vector(node.aabb_min);
        let hi = vector(node.aabb_max);
        let center = (hi + lo) * 0.5 - self.eye;
        let half = (hi - lo) * 0.5;
        if !center.length_sq().is_finite() || !half.length_sq().is_finite() || half.min_elem() < 0. {
            return None;
        }
        let cam = self.cam;
        // Include world-space cancellation, f32 ray arithmetic and the
        // extra error of oblique directions. Fall back at the eye plane.
        let scale = self.eye.abs().max_elem() + center.abs().max_elem() + half.max_elem() + self.lens.radius;
        let guard = scale.max(1e-6) * 64. * f32::EPSILON as f64 * (1. + cam.half_w.max(cam.half_h) as f64);
        let interval = |axis: Vec3| {
            let c = center.dot(axis);
            let r = half.dot(axis.abs()) + guard;
            (c - r, c + r)
        };
        let (near, far) = interval(self.forward);
        if far < 0. {
            return Some([0; 4]);
        }
        if near <= 0. {
            return None;
        }
        let blur = self.lens.margin(near, far);
        let span = |axis: Vec3, lens: f32, film: u32, start: u32, size: u32| {
            let (a, b) = interval(axis);
            let a = a / if a < 0. { near } else { far };
            let b = b / if b < 0. { far } else { near };
            let pixel = |v: f64| (v / f64::from(lens) + 1.) * 0.5 * f64::from(film) - f64::from(start);
            let pad = 1. + 0.5 * f64::from(FILTER_WIDTH);
            (
                (pixel(a - blur) - pad).floor().clamp(0., f64::from(size)) as usize,
                (pixel(b + blur) + pad).ceil().clamp(0., f64::from(size)) as usize,
            )
        };
        let (x0, x1) = span(self.right, cam.half_w, cam.w, cam.win.x, cam.win.w);
        let (y0, y1) = span(self.down, cam.half_h, cam.h, cam.win.y, cam.win.h);
        Some([x0, y0, x1, y1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pathtracer::{PixelRect, Window};

    #[test]
    fn lens_rays_never_leave_projected_bounds() {
        // Rotated frame, near/far defocus, shallow focus at a world
        // offset, a telephoto strip and samples on the aperture rim.
        let mut checked = 0;
        for (half_w, focus, aperture, offset) in [
            (0.36, 3., 0.007, 0.),
            (1.7, 1., 0.8, 0.),
            (0.013, 100., 1., -0.7),
            (0.6, 0.25, 0.09, 14.),
            (0.7, 0.001, 0.0001, -0.8),
        ] {
            let (w, h) = (1003, 617);
            for region in [
                None,
                Some(PixelRect {
                    x: 11,
                    y: 465,
                    w: 951,
                    h: 3,
                }),
            ] {
                let win = Window::new(w, h, region);
                let cam = CpuCam {
                    w,
                    h,
                    win,
                    eye: [offset, -offset, offset * 0.4],
                    fwd: [-0.48, 0.64, -0.6],
                    right: [0.8, 0.6, 0.],
                    up: [-0.36, 0.48, 0.8],
                    half_w,
                    half_h: half_w * h as f32 / w as f32,
                    aperture,
                    focus,
                };
                let projection = Projection::new(&cam).unwrap();
                for i in 0..512 {
                    let x = (i * 397) % win.w;
                    let y = (i * 227) % win.h;
                    let fx = (x + win.x) as f32 + if i & 1 == 0 { -1. } else { 2. };
                    let fy = (y + win.y) as f32 + if i & 2 == 0 { -1. } else { 2. };
                    let (u, v) = [(0., 0.5), (1., 0.5), (0.5, 0.), (0.5, 1.), (0.5, 0.5), (0., 1.)][i as usize / 4 % 6];
                    let (o, d) = cam.lens(cam.dir(fx, fy), u, v);
                    for scale in [0.2, 0.7, 1., 1.5, 4., 73.] {
                        let p = std::array::from_fn(|j| o[j] + d[j] * (focus * scale));
                        let node = BvhNode {
                            aabb_min: p,
                            aabb_max: p,
                            left_or_first: 0,
                            tri_count: 1,
                        };
                        let Some([x0, y0, x1, y1]) = projection.rect(&node) else {
                            continue;
                        };
                        checked += 1;
                        assert!(
                            (x0..x1).contains(&(x as usize)) && (y0..y1).contains(&(y as usize)),
                            "missed {x} {y} at depth scale {scale} with aperture {aperture}"
                        );
                    }
                }
            }
        }
        assert!(checked > 30000);
    }
}
