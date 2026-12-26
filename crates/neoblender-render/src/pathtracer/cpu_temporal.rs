//! Match primary surface IDs and depths against a single previous
//! observation. Keep pixels before the artistic look and per-frame grain.
use super::{
    add, cpu_samples::first_visible, len, scale, sub, Ctx, EvaluatedFrame, ImageBuffer, PendingAnimFrame, Scene,
};
use crate::haze::CameraRays;
use crate::temporal::CameraFrame;
use neoblender_ir::{Mat4, Vec3};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

const SKY: u32 = u32::MAX;
#[derive(Clone, Copy)]
struct Surface {
    object: u32,
    distance: f32,
}

struct Observation {
    camera: CameraFrame,
    surfaces: Vec<Surface>,
    worlds: Vec<Option<Mat4>>,
}

pub(super) struct History {
    width: usize,
    height: usize,
    current: Option<Arc<Observation>>,
    previous: Option<Sample>,
    pub ms: f64,
    pub changed: usize,
    pub min_changed: Option<usize>,
}

enum Motion {
    Fixed,
    Transformed(Mat4),
    Unknown,
}

impl Motion {
    fn between(current: Option<Mat4>, previous: Option<Mat4>) -> Self {
        match (current, previous) {
            (Some(now), Some(old)) if old == now => Self::Fixed,
            (Some(now), Some(old)) => now
                .inverse()
                .map_or(Self::Unknown, |inv| Self::Transformed(old.mul(&inv))),
            _ => Self::Unknown,
        }
    }
}

fn worlds(scene: &Scene, frame: &EvaluatedFrame) -> Vec<Option<Mat4>> {
    // Same visible mesh order as the packed triangles. A deforming mesh
    // cannot be matched with a single rigid transform.
    scene
        .objects
        .iter()
        .filter(|(_, o)| o.visible && scene.meshes.contains_key(&o.mesh_id))
        .map(|(id, o)| {
            if o.rig_attach.as_ref().is_some_and(|a| a.bone_name.is_none()) {
                return None;
            }
            Some(
                frame
                    .object_world
                    .get(id)
                    .copied()
                    .unwrap_or_else(|| o.transform.to_mat4()),
            )
        })
        .collect()
}

impl Observation {
    fn project(&self, i: usize, old: &Self, motion: &[Motion], w: usize, h: usize) -> Option<[f32; 2]> {
        let surface = self.surfaces[i];
        let x = (i % w) as f32;
        let y = (i / w) as f32;
        let wf = w as f32;
        let hf = h as f32;
        let camera = &self.camera;
        let m = if surface.object == SKY {
            &Motion::Fixed
        } else {
            motion.get(surface.object as usize)?
        };
        if matches!(m, Motion::Unknown) {
            return None;
        }
        let (u, v, dist) = if *camera == old.camera && matches!(m, Motion::Fixed) {
            (x, y, surface.distance)
        } else {
            let ray = camera.ray_dir(x + 0.5, y + 0.5, wf, hf);
            let dir = if surface.object == SKY {
                ray
            } else {
                let mut pos = add(camera.eye, scale(ray, surface.distance));
                if let Motion::Transformed(t) = m {
                    pos = t
                        .transform_point(Vec3::new(pos[0] as f64, pos[1] as f64, pos[2] as f64))
                        .to_f32_array();
                }
                sub(pos, old.camera.eye)
            };
            let (u, v) = old.camera.project_dir(dir, wf, hf)?;
            (u - 0.5, v - 0.5, len(dir))
        };
        if !(u >= 0. && u <= wf - 1. && v >= 0. && v <= hf - 1.) {
            return None;
        }
        let other = old.surfaces[v.round() as usize * w + u.round() as usize];
        if surface.object != other.object {
            return None;
        }
        if surface.object != SKY {
            let pixel_width = 2. * (old.camera.half_w / wf).max(old.camera.half_h / hf);
            if (other.distance - dist).abs() > dist * (pixel_width * 3.).clamp(0.001, 0.03) {
                return None;
            }
        }
        Some([u, v])
    }
}

impl History {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            current: None,
            previous: None,
            ms: 0.,
            changed: 0,
            min_changed: None,
        }
    }

    pub fn observe(&mut self, scene: &Scene, frame: &EvaluatedFrame, ctx: &Ctx, rays: &CameraRays) {
        let start = Instant::now();
        let (w, h) = (self.width, self.height);
        let camera = CameraFrame {
            eye: rays.eye,
            fwd: rays.fwd,
            right: rays.right,
            up: rays.up,
            half_w: rays.half_w,
            half_h: rays.half_h,
        };
        let surfaces = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let ray = camera.ray_dir((i % w) as f32 + 0.5, (i / w) as f32 + 0.5, w as f32, h as f32);
                if let Some(hit) = first_visible(ctx, camera.eye, ray) {
                    Surface {
                        object: ctx.cpu_tris()[hit.tri as usize].obj_idx,
                        distance: hit.t,
                    }
                } else {
                    Surface {
                        object: SKY,
                        distance: f32::INFINITY,
                    }
                }
            })
            .collect();
        let current = Observation {
            camera,
            surfaces,
            worlds: worlds(scene, frame),
        };
        debug_assert_eq!(current.worlds.len(), ctx.obj_inv.len());
        self.current = Some(Arc::new(current));
        self.ms += start.elapsed().as_secs_f64() * 1e3;
    }

    // The hold cache contains *independent* observations. Even on a hit
    // the predecessor advances, so the first moving frame sees the right
    // seed and geometry. A view or object change always retraces.
    pub fn resolve(&mut self, pending: PendingAnimFrame) -> PendingAnimFrame {
        let start = Instant::now();
        let pixels = match pending {
            PendingAnimFrame::Ready(frame) => Arc::new(frame),
            PendingAnimFrame::CpuHold(frame) => frame,
            #[allow(unreachable_patterns)]
            _ => unreachable!("CPU observations require CPU sampling"),
        };
        let state = self
            .current
            .take()
            .unwrap_or_else(|| Arc::clone(&self.previous.as_ref().expect("cache hits follow a trace").state));
        let sample = Sample { pixels, state };
        let result = match &self.previous {
            Some(old) if !Arc::ptr_eq(&sample.pixels, &old.pixels) => {
                let (filtered, changed) = sample.denoise(old, self.width, self.height);
                self.changed += changed;
                self.min_changed = Some(self.min_changed.map_or(changed, |n| n.min(changed)));
                PendingAnimFrame::Ready(filtered)
            }
            _ => PendingAnimFrame::CpuHold(Arc::clone(&sample.pixels)),
        };
        self.previous = Some(sample);
        self.ms += start.elapsed().as_secs_f64() * 1e3;
        result
    }
}

struct Sample {
    pixels: Arc<ImageBuffer>,
    state: Arc<Observation>,
}

type Rgb = [f32; 3];

#[inline]
fn color(frame: &ImageBuffer, i: usize) -> Rgb {
    let px = &frame.rgba[4 * i..][..3];
    [px[0] as f32, px[1] as f32, px[2] as f32]
}

#[inline]
fn energy(rgb: Rgb) -> f32 {
    (rgb[0] * rgb[0] + rgb[1] * rgb[1] + rgb[2] * rgb[2]) / 3.
}

#[derive(Clone, Copy)]
struct Residual {
    object: u32,
    projected: Rgb,
    screen: Option<Rgb>,
}

impl Sample {
    fn residual(&self, prev: &Sample, motion: &[Motion], i: usize, w: usize, h: usize) -> Option<Residual> {
        let [u, v] = self.state.project(i, &prev.state, motion, w, h)?;
        let object = self.state.surfaces[i].object;
        let c = color(&self.pixels, i);
        let screen = (prev.state.surfaces[i].object == object).then(|| sub(color(&prev.pixels, i), c));
        let projected = if u == (i % w) as f32 && v == (i / w) as f32 {
            screen?
        } else {
            let history = crate::temporal::resample_history(w, h, u, v, |j| color(&prev.pixels, j));
            sub(history, c)
        };
        Some(Residual {
            object,
            projected,
            screen,
        })
    }

    fn denoise(&self, prev: &Self, w: usize, h: usize) -> (ImageBuffer, usize) {
        let motion = self
            .state
            .worlds
            .iter()
            .zip(&prev.state.worlds)
            .map(|(&a, &b)| Motion::between(a, b))
            .collect::<Vec<_>>();
        let mut image = (*self.pixels).clone();
        // Stream bands with one halo row on each side. Avoid a second
        // full-sized float history at high resolutions.
        const ROWS: usize = 32;
        let changed = image
            .rgba
            .par_chunks_mut(w * 4 * ROWS)
            .enumerate()
            .map_init(Vec::new, |band, (row, target)| {
                let mut changes = 0;
                let start = row * ROWS * w;
                let end = start + target.len() / 4;
                let first = start.saturating_sub(w);
                band.clear();
                band.extend((first..(end + w).min(w * h)).map(|i| self.residual(prev, &motion, i, w, h)));
                for (j, rgba) in target.chunks_exact_mut(4).enumerate() {
                    let i = start + j;
                    if i < w || i >= w * (h - 1) || i % w == 0 || i % w == w - 1 {
                        continue;
                    }
                    if let Some(delta) = correction(band, i - first, w) {
                        let original = [rgba[0], rgba[1], rgba[2]];
                        for k in 0..3 {
                            rgba[k] = (rgba[k] as f32 + delta[k]).round() as u8;
                        }
                        changes += usize::from(original != rgba[..3]);
                    }
                }
                changes
            })
            .sum();
        (image, changed)
    }
}

#[derive(Default)]
struct Patch {
    sum: Rgb,
    power: f32,
}
impl Patch {
    fn add(&mut self, d: Rgb) {
        self.sum = add(self.sum, d);
        self.power += energy(d);
    }
    fn error(&self, center: Rgb, n: f32) -> f32 {
        0.2 * energy(center) + 0.8 * self.power / n
    }
}

fn correction(band: &[Option<Residual>], i: usize, w: usize) -> Option<Rgb> {
    let p = band[i]?;
    let mut projected = Patch::default();
    let mut stationary = Patch::default();
    let mut screen = p.screen;
    let mut count = 0.;
    for j in [i - w - 1, i - w, i - w + 1, i - 1, i + 1, i + w - 1, i + w, i + w + 1] {
        let Some(q) = band[j] else { continue };
        if q.object != p.object {
            continue;
        }
        projected.add(q.projected);
        if let Some(d) = q.screen {
            stationary.add(d)
        } else {
            screen = None
        }
        count += 1.;
    }
    if count < 4. {
        return None;
    }
    // Reflections can be much more stable than their underlying surface.
    // Use an unshifted sample only if its whole patch agrees better and
    // belongs to the same object in both frames.
    let mut error = projected.error(p.projected, count);
    let (change, sum) = if let Some(d) = screen.filter(|d| stationary.error(*d, count) < error) {
        error = stationary.error(d, count);
        (d, stationary.sum)
    } else {
        (p.projected, projected.sum)
    };
    // Coherent colour change (e.g. a passing shadow) is not random
    // variation. Reject it, and never correct more than eight display
    // levels per channel. A single observation supplies at most half.
    let incoherent = (1. - energy(scale(sum, 1. / count)) / (error + 0.01)).max(0.);
    let weight = 0.5 * incoherent * (1. - error / (32. * 32.)).max(0.);
    Some(change.map(|v| (v * weight).clamp(-8., 8.)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation() -> Observation {
        Observation {
            camera: CameraFrame {
                eye: [0.; 3],
                fwd: [0., 0., -1.],
                right: [1., 0., 0.],
                up: [0., 1., 0.],
                half_w: 1.,
                half_h: 1.,
            },
            surfaces: vec![
                Surface {
                    object: 0,
                    distance: 5.
                };
                25
            ],
            worlds: vec![Some(Mat4::IDENTITY)],
        }
    }

    #[test]
    fn match_rigid_object_and_camera_in_previous_coordinates() {
        let current = observation();
        let mut old = observation();
        let previous = Mat4::from_translation(Vec3::new(2., 0., 0.));
        let rigid = [Motion::between(Some(Mat4::IDENTITY), Some(previous))];
        old.surfaces[13].distance = 29f32.sqrt();
        let uv = current.project(12, &old, &rigid, 5, 5).unwrap();
        assert!((uv[0] - 3.).abs() < 1e-5 && (uv[1] - 2.).abs() < 1e-5);
        // Camera translation alone induces the same correspondence.
        old.camera.eye[0] = -2.;
        assert_eq!(current.project(12, &old, &[Motion::Fixed], 5, 5), Some(uv));
        old.surfaces[13].object = 3;
        assert!(current.project(12, &old, &[Motion::Fixed], 5, 5).is_none());
        old.surfaces[13] = Surface {
            object: 0,
            distance: 3.,
        };
        assert!(current.project(12, &old, &[Motion::Fixed], 5, 5).is_none());
        old.camera.eye[0] = -12.;
        assert!(current.project(12, &old, &[Motion::Fixed], 5, 5).is_none());
        let singular = Mat4::from_scale(Vec3::new(1., 0., 1.));
        for motion in [
            Motion::between(Some(singular), Some(previous)),
            Motion::between(None, None),
        ] {
            assert!(current.project(12, &current, &[motion], 5, 5).is_none());
        }
    }

    #[test]
    fn reject_coherent_colour_changes_and_foreign_taps() {
        let sample = Residual {
            object: 3,
            projected: [4., -8., 2.],
            screen: None,
        };
        let mut patch = [Some(sample); 9];
        assert!(correction(&patch, 4, 3).unwrap().iter().all(|v| v.abs() < 0.5));
        patch[4] = Some(Residual { object: 9, ..sample });
        assert!(correction(&patch, 4, 3).is_none());
        patch[4] = None;
        assert!(correction(&patch, 4, 3).is_none());
        patch.fill(Some(Residual {
            object: 3,
            projected: [0.; 3],
            screen: None,
        }));
        patch[4] = Some(Residual {
            projected: [26.; 3],
            ..sample
        });
        assert_eq!(correction(&patch, 4, 3).unwrap(), [8.; 3]);
        patch[4] = Some(Residual {
            projected: [250.; 3],
            ..sample
        });
        assert_eq!(correction(&patch, 4, 3).unwrap(), [0.; 3]);
    }

    #[test]
    fn next_frame_reads_the_observation_not_the_last_blend() {
        fn source(center: u8) -> Arc<ImageBuffer> {
            let mut rgba = [84, 82, 80, 255].repeat(25);
            rgba[12 * 4] = center;
            Arc::new(ImageBuffer {
                width: 5,
                height: 5,
                rgba,
            })
        }
        fn resolved(frame: PendingAnimFrame) -> u8 {
            match frame {
                PendingAnimFrame::Ready(frame) => frame.rgba[12 * 4],
                PendingAnimFrame::CpuHold(frame) => frame.rgba[12 * 4],
                #[allow(unreachable_patterns)]
                _ => unreachable!(),
            }
        }
        let mut history = History::new(5, 5);
        history.current = Some(Arc::new(observation()));
        let first = source(84);
        let second = source(96);
        assert_eq!(resolved(history.resolve(PendingAnimFrame::CpuHold(first))), 84);
        let filtered = resolved(history.resolve(PendingAnimFrame::CpuHold(second.clone())));
        assert!(filtered > 84 && filtered < 96);
        assert_eq!(history.changed, 1);
        assert_eq!(second.rgba[12 * 4], 96);
        history.current = Some(Arc::new(observation()));
        assert_eq!(resolved(history.resolve(PendingAnimFrame::CpuHold(source(96)))), 96);
        assert_eq!(history.min_changed, Some(0));
    }
}
