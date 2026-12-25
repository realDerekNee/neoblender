//! Opt-in preflight, separate from photometric acceptance. The source must see
//! the right part at the right depth. A clamped border is not an observation.
use super::choose::{depth_map, H, W};
use super::*;
use crate::pathtracer::resolve_gpu_camera;
use crate::temporal::CameraFrame;
use rayon::prelude::*;
use serde_json::{json, Value};

type Cell = (f32, u32);
type V = [f32; 3];
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

struct View {
    cam: CameraFrame,
    grid: Vec<Cell>,
}

impl View {
    fn sees(&self, eye: V, ray: V, (iz, id): Cell) -> bool {
        let c = self.cam;
        // Work in homogeneous coordinates. A sky sample stays at infinity.
        let v = std::array::from_fn(|i| ray[i] + (eye[i] - c.eye[i]) * iz);
        let z = dot(c.fwd, v);
        if !z.is_finite() || z <= 1.0e-5 {
            return false;
        }
        let x = 0.5 + 0.5 * dot(c.right, v) / (c.half_w * z);
        let y = 0.5 - 0.5 * dot(c.up, v) / (c.half_h * z);
        if !(0.0..1.0).contains(&x) || !(0.0..1.0).contains(&y) {
            return false;
        }
        let col = (x * W as f32) as usize;
        let row = (y * H as f32) as usize;
        let expected = iz / z;
        for yy in row.saturating_sub(1)..=(row + 1).min(H - 1) {
            for xx in col.saturating_sub(1)..=(col + 1).min(W - 1) {
                let (q, other) = self.grid[yy * W + xx];
                if id == other && (q - expected).abs() <= 0.04 * expected {
                    return true;
                }
            }
        }
        false
    }
}

#[derive(Default)]
struct Risk {
    missing: usize,
    edge: usize,
    near: usize,
    largest: usize,
    glossy: usize,
    sharp: usize,
    sky: usize,
    nearest: f32,
    peak: f32,
}
impl Risk {
    fn inspect(&self) -> Vec<&'static str> {
        let mut reasons = vec![];
        if self.near >= 12 {
            reasons.push("near_parallax");
        }
        if self.edge >= 12 {
            reasons.push("uncovered_border");
        }
        if self.missing >= 72 || self.largest >= 16 {
            reasons.push("disocclusion");
        }
        if self.sharp >= 72 {
            reasons.push("mirror_or_transmission");
        }
        reasons
    }
    fn record(&self, index: usize) -> Value {
        json!({"frame":index,"missing":self.missing,"edge":self.edge,"near":self.near,
        "largest":self.largest,"glossy":self.glossy,"sharp":self.sharp,"sky":self.sky,
        "min_depth":self.nearest,"peak_shift":self.peak,"blocked":self.inspect()})
    }
}

// Evaluate all border strips including the first and last column.
// Keep a connected-component test independent of the total repair budget.
fn risk(v: &View, a: &View, b: &View) -> Risk {
    let mut out = Risk::default();
    let c = v.cam;
    let step = sub(a.cam.eye, b.cam.eye);
    let distance = dot(step, step).sqrt();
    let mut holes = [false; W * H];
    let mut max_iz = 0f32;
    for (i, &(iz, id)) in v.grid.iter().enumerate() {
        let col = i % W;
        let row = i / W;
        out.sharp += usize::from((id & 3) == 3);
        out.glossy += usize::from((id & 3) >= 2);
        out.sky += usize::from(id == 0);
        max_iz = max_iz.max(iz);
        let drift = distance * iz / (2. * c.half_w);
        out.peak = out.peak.max(drift);
        if drift > 0.30 {
            out.near += 1;
        }
        let x = ((col as f32 + 0.5) * 2. / W as f32 - 1.) * c.half_w;
        let y = (1. - (row as f32 + 0.5) * 2. / H as f32) * c.half_h;
        let beam = std::array::from_fn(|k| c.fwd[k] + x * c.right[k] + y * c.up[k]);
        if a.sees(c.eye, beam, (iz, id)) || b.sees(c.eye, beam, (iz, id)) {
            continue;
        }
        holes[i] = true;
        out.missing += 1;
        out.edge += usize::from(!(6..W - 6).contains(&col) || !(6..H - 6).contains(&row));
    }
    if max_iz > 0. {
        out.nearest = 1. / max_iz;
    }
    out.largest = largest_gap(&mut holes);
    out
}

fn largest_gap(holes: &mut [bool]) -> usize {
    let mut best = 0;
    let mut stack = Vec::new();
    for i in 0..holes.len() {
        if !holes[i] {
            continue;
        }
        holes[i] = false;
        stack.push(i);
        let mut n = 0;
        while let Some(q) = stack.pop() {
            n += 1;
            for next in [
                q.saturating_sub(W),
                (q + W).min(holes.len() - 1),
                q.saturating_sub(1),
                q + 1,
            ] {
                if next < holes.len() && (next % W).abs_diff(q % W) + (next / W).abs_diff(q / W) == 1 && holes[next] {
                    holes[next] = false;
                    stack.push(next);
                }
            }
        }
        best = best.max(n);
    }
    best
}

/// Return per-frame evidence, never a colour image or a reference score.
/// The offline guard validates the actual RGBA before releasing a GOP.
#[doc(hidden)]
pub fn shot_coverage(s: &Scene, frames: &[EvaluatedFrame]) -> Result<Value, String> {
    let first = frames.first().ok_or("empty shot")?;
    let moving = frames.iter().any(|f| {
        f.object_world != first.object_world || f.object_aabb != first.object_aabb || f.bone_world != first.bone_world
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .map_err(|e| e.to_string())?;
    let views: Vec<_> = pool.install(|| {
        frames
            .par_iter()
            .map(|f| {
                let (cam, _, _) = resolve_gpu_camera(s, f, W as f64 / H as f64);
                View {
                    cam,
                    grid: depth_map(s, f),
                }
            })
            .collect()
    });
    let all: Vec<_> = pool.install(|| {
        views
            .par_iter()
            .enumerate()
            .map(|(i, view)| {
                let a = i / 20 * 20;
                let b = (a + 20).min(views.len() - 1);
                risk(view, &views[a], &views[b]).record(i)
            })
            .collect()
    });
    let unsupported = s.objects.values().filter(|o| o.visible).any(|o| {
        s.materials
            .get(&o.material_id)
            .is_none_or(|m| m.alpha < 1. || m.transmission > 0. || m.maps.as_ref().is_some_and(|t| t.transparent))
    });
    Ok(json!({"motion":moving,"unsupported":unsupported,"width":W,"height":H,"frames":all}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn view() -> View {
        View {
            cam: CameraFrame {
                eye: [0.; 3],
                fwd: [0., 0., 1.],
                right: [1., 0., 0.],
                up: [0., 1., 0.],
                half_w: 1.,
                half_h: 1.,
            },
            grid: vec![(1., 5); W * H],
        }
    }
    #[test]
    fn edge_is_not_an_infinite_donor() {
        let s = view();
        assert!(s.sees([0.; 3], [0.999, 0., 1.], (1., 5)));
        assert!(!s.sees([0.; 3], [1., 0., 1.], (1., 5)));
        assert!(!s.sees([0.; 3], [-1.01, 0., 1.], (1., 5)));
        assert!(!s.sees([0.; 3], [0., 0., 1.], (1., 9)));
        assert!(!s.sees([0.; 3], [0., 0., 1.], (0.5, 5)));
    }
    #[test]
    fn gap_in_last_column_overrides_budget() {
        let mut v = view();
        let a = view();
        for y in 0..H {
            v.grid[(y + 1) * W - 1] = (1., 9);
        }
        let loss = risk(&v, &a, &a);
        assert_eq!((loss.missing, loss.edge, loss.largest), (H, H, H));
        assert!(loss.inspect().contains(&"uncovered_border"));
        assert_eq!(risk(&v, &v, &a).missing, 0);
    }
    #[test]
    fn avoid_row_wrap_and_protect_near_camera() {
        let mut holes = vec![false; 2 * W];
        holes[W - 1] = true;
        holes[W] = true;
        assert_eq!(largest_gap(&mut holes), 1);
        let a = view();
        let mut b = view();
        b.cam.eye[0] = 1.;
        assert!(risk(&a, &a, &b).inspect().contains(&"near_parallax"));
    }
}
