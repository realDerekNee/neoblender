//! Reject empty camera tiles before taking any paths. Bounds here affect
//! transparent primary rays only. Leave lighting and secondary rays alone.
use super::{CpuCam, Vec3, FILTER_WIDTH};
use crate::bvh::{Bvh, BvhNode};

const TILE: usize = 8;

pub(super) struct Tiles {
    pixels_per_row: usize,
    tiles_per_row: usize,
    coverage: Vec<i16>,
}

impl Tiles {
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
        // Pinhole rays all share an origin. A lens needs a different bound.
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
            eprintln!("hb: transparent film skips {clear} of {} camera tiles", coverage.len());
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

struct Projection<'a> {
    cam: &'a CpuCam,
    right: Vec3,
    down: Vec3,
    forward: Vec3,
    eye: Vec3,
}

impl<'a> Projection<'a> {
    fn new(cam: &'a CpuCam) -> Option<Self> {
        if cam.aperture != 0.
            || cam.w.max(cam.h) > 65536
            || !(0.001..=16.).contains(&cam.half_w)
            || !(0.001..=16.).contains(&cam.half_h)
        {
            return None;
        }
        let [right, up, fwd, eye] = [cam.right, cam.up, cam.fwd, cam.eye].map(vector);
        // Invert the actual f32 ray basis in double precision. Even a
        // small residual in a dot-product projection grows at long lenses.
        let det = fwd.dot(right.cross(up));
        if !(0.99..=1.01).contains(&det.abs()) || !eye.length_sq().is_finite() {
            return None;
        }
        Some(Self {
            cam,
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
        let scale = self.eye.abs().max_elem() + center.abs().max_elem() + half.max_elem();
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
        let span = |axis: Vec3, lens: f32, film: u32, start: u32, size: u32| {
            let (a, b) = interval(axis);
            let a = a / if a < 0. { near } else { far };
            let b = b / if b < 0. { far } else { near };
            let pixel = |v: f64| (v / f64::from(lens) + 1.) * 0.5 * f64::from(film) - f64::from(start);
            let pad = 1. + 0.5 * f64::from(FILTER_WIDTH);
            (
                (pixel(a) - pad).floor().clamp(0., f64::from(size)) as usize,
                (pixel(b) + pad).ceil().clamp(0., f64::from(size)) as usize,
            )
        };
        let (x0, x1) = span(self.right, cam.half_w, cam.w, cam.win.x, cam.win.w);
        let (y0, y1) = span(self.down, cam.half_h, cam.h, cam.win.y, cam.win.h);
        Some([x0, y0, x1, y1])
    }
}
