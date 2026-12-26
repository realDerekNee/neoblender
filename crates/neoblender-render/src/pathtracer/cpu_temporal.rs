//! Match primary surface IDs and depths in adjacent independent observations.
//! Keep pixels before the artistic look and per-frame grain.
use super::{
    add,
    cpu_samples::{primary, Targets},
    dot, len, scale, sub, CpuCam, CpuSamples, Ctx, EvaluatedFrame, ImageBuffer, PendingAnimFrame, Scene, Window,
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

/// Thin-lens blur radius in pixels at an axial surface depth.
/// This needs two constants per observation and no per-pixel storage.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Defocus {
    scale: f32,
    bias: f32,
}

impl Defocus {
    pub(super) fn new((aperture, focus): (f32, f32), width: usize, half_w: f32) -> Self {
        if aperture <= 0. {
            return Self::default();
        }
        let scale = aperture * (0.5 * width as f32 / half_w);
        Self {
            scale,
            bias: scale / focus,
        }
    }

    fn scaled(self, ratio: f32) -> Self {
        Self {
            scale: self.scale * ratio,
            bias: self.bias * ratio,
        }
    }

    pub(super) fn radius(self, depth: f32) -> f32 {
        if self.scale == 0. {
            0.
        } else {
            self.scale / depth - self.bias
        }
    }

    fn agrees(self, previous: Self, z: f32, old_z: f32) -> bool {
        // The circular pupil produces the same disc on either side
        // of the focal plane. Allow the 3x3 footprint plus a fraction
        // of the blur the two observations already have in common.
        let r = self.radius(z).abs();
        let old = previous.radius(old_z).abs();
        (r - old).abs() <= 1.5 + 0.5 * r.min(old)
    }

    fn always_agrees(self, previous: Self) -> bool {
        // At constant projected aperture this bounds the difference
        // at every depth. Includes the common pair of pinhole frames.
        self.scale == previous.scale && (self.bias - previous.bias).abs() <= 1.5
    }
}

struct Observation {
    camera: CameraFrame,
    blur: Defocus,
    surfaces: Vec<Surface>,
    worlds: Vec<Option<Mat4>>,
}

pub(super) struct History {
    width: usize,
    height: usize,
    current: Option<Arc<Observation>>,
    previous: Option<Sample>,
    // Centred mode delays one raw frame until its successor is available.
    queued: Option<Sample>,
    pub filtered: crate::video::FilteredHolds,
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

#[derive(Debug, PartialEq)]
enum Match {
    Fixed,
    Projected([f32; 2]),
}

struct Reprojection<'a> {
    now: &'a Observation,
    old: &'a Observation,
    motion: &'a [Motion],
    w: usize,
    h: usize,
    fixed_view: bool,
    fixed_blur: bool,
    blur: Defocus,
    old_blur: Defocus,
    tolerance: f32,
}

impl<'a> Reprojection<'a> {
    fn new(now: &'a Observation, old: &'a Observation, motion: &'a [Motion], w: usize, h: usize) -> Self {
        let pixel_width = 2. * (old.camera.half_w / w as f32).max(old.camera.half_h / h as f32);
        // Compare blur in the same film coordinates. A zoom also
        // enlarges the reprojected footprint of the old observation.
        // Work in pixels of the wider view so the rule is symmetric.
        let half_w = now.camera.half_w.max(old.camera.half_w);
        let blur = now.blur.scaled(now.camera.half_w / half_w);
        let old_blur = old.blur.scaled(old.camera.half_w / half_w);
        Self {
            now,
            old,
            blur,
            old_blur,
            motion,
            w,
            h,
            fixed_view: now.camera == old.camera,
            fixed_blur: blur.always_agrees(old_blur),
            tolerance: (pixel_width * 3.).clamp(0.001, 0.03),
        }
    }

    fn agrees(&self, surface: Surface, index: usize, distance: f32) -> bool {
        let other = self.old.surfaces[index];
        surface.object == other.object
            && (surface.object == SKY || (other.distance - distance).abs() <= distance * self.tolerance)
    }

    fn project(&self, i: usize) -> Option<Match> {
        let surface = self.now.surfaces[i];
        let m = if surface.object == SKY {
            &Motion::Fixed
        } else {
            self.motion.get(surface.object as usize)?
        };
        match m {
            Motion::Unknown => return None,
            Motion::Fixed if self.fixed_view => {
                if !self.agrees(surface, i, surface.distance) {
                    return None;
                }
                if self.fixed_blur {
                    return Some(Match::Fixed);
                }
                let ray = self.now.camera.ray_dir(
                    (i % self.w) as f32 + 0.5,
                    (i / self.w) as f32 + 0.5,
                    self.w as f32,
                    self.h as f32,
                );
                let z = dot(ray, self.now.camera.fwd) * surface.distance;
                return self.blur.agrees(self.old_blur, z, z).then_some(Match::Fixed);
            }
            _ => {}
        }
        let camera = &self.now.camera;
        let old = self.old;
        let x = (i % self.w) as f32;
        let y = (i / self.w) as f32;
        let wf = self.w as f32;
        let hf = self.h as f32;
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
        if self.blur.scale != 0. || self.old_blur.scale != 0. {
            let z = dot(ray, camera.fwd) * surface.distance;
            let old_z = if surface.object == SKY {
                f32::INFINITY
            } else {
                dot(dir, old.camera.fwd)
            };
            if !self.blur.agrees(self.old_blur, z, old_z) {
                return None;
            }
        }
        let (u, v) = old.camera.project_dir(dir, wf, hf)?;
        let (u, v) = (u - 0.5, v - 0.5);
        if !(u >= 0. && u <= wf - 1. && v >= 0. && v <= hf - 1.) {
            return None;
        }
        let j = v.round() as usize * self.w + u.round() as usize;
        self.agrees(surface, j, len(dir)).then_some(Match::Projected([u, v]))
    }
}

impl History {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            current: None,
            previous: None,
            queued: None,
            filtered: crate::video::FilteredHolds::new(width as u64 * height as u64),
            ms: 0.,
            changed: 0,
            min_changed: None,
        }
    }

    pub fn observe(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        ctx: &Ctx,
        rays: &CameraRays,
        lens: (f32, f32),
        samples: &mut CpuSamples,
    ) -> f64 {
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
        let pinhole = CpuCam::from_rays(Window::full(w as u32, h as u32), rays, 0., 0.);
        let query = |i: usize, saved: Option<&mut Targets>| {
            let (hit, targets) = primary(ctx, &pinhole, i);
            if let Some(t) = saved {
                *t = targets;
            }
            if let Some(hit) = hit {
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
        };
        let surfaces = match samples.observe(ctx, w * h) {
            Some(mask) => mask
                .par_iter_mut()
                .enumerate()
                .map(|(i, flag)| query(i, Some(flag)))
                .collect(),
            None => (0..w * h).into_par_iter().map(|i| query(i, None)).collect(),
        };
        let current = Observation {
            camera,
            blur: Defocus::new(lens, w, camera.half_w),
            surfaces,
            worlds: worlds(scene, frame),
        };
        debug_assert_eq!(current.worlds.len(), ctx.obj_inv.len());
        self.current = Some(Arc::new(current));
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        self.ms += elapsed;
        elapsed
    }

    // The hold cache contains *independent* observations. Even on a hit
    // the predecessor advances, so the first moving frame sees the right
    // seed and geometry. A view or object change always retraces.
    fn observation(&mut self, pending: PendingAnimFrame) -> Sample {
        let held = matches!(&pending, PendingAnimFrame::CpuHold(_));
        let pixels = match pending {
            PendingAnimFrame::Ready(frame) => Arc::new(frame),
            PendingAnimFrame::CpuHold(frame) => frame,
            #[allow(unreachable_patterns)]
            _ => unreachable!("CPU observations require CPU sampling"),
        };
        let state = self.current.take().unwrap_or_else(|| {
            let last = self
                .queued
                .as_ref()
                .or(self.previous.as_ref())
                .expect("cache hits follow a trace");
            Arc::clone(&last.state)
        });
        Sample { pixels, state, held }
    }

    fn emit(&mut self, sample: Sample, following: Option<&Sample>, centered: bool) -> PendingAnimFrame {
        let mut neighbours = self
            .previous
            .iter()
            .chain(following)
            .filter(|other| !Arc::ptr_eq(&sample.pixels, &other.pixels));
        let result = if let Some(first) = neighbours.next() {
            let second = neighbours.next();
            // Every raw input must be an exact hold from the same radiance
            // run. No neighbour aliases the centre, so the centre can also
            // mark an absent second neighbour in the key.
            let last = second.unwrap_or(&sample);
            // A centred clip's two endpoints cannot recur in the
            // interior. Leave all four slots for the repeating phases.
            let complete = !centered || second.is_some();
            let key = (complete && sample.held && first.held && last.held).then_some([
                &sample.pixels,
                &first.pixels,
                &last.pixels,
            ]);
            let (filtered, changed) = self
                .filtered
                .resolve(key, || sample.denoise(first, second, self.width, self.height));
            self.changed += changed;
            self.min_changed = Some(self.min_changed.map_or(changed, |n| n.min(changed)));
            filtered
        } else {
            PendingAnimFrame::CpuHold(Arc::clone(&sample.pixels))
        };
        self.previous = Some(sample);
        result
    }

    pub fn resolve(&mut self, pending: PendingAnimFrame) -> PendingAnimFrame {
        let start = Instant::now();
        let sample = self.observation(pending);
        let result = self.emit(sample, None, false);
        self.ms += start.elapsed().as_secs_f64() * 1e3;
        result
    }

    // A cut can pass the observation just beyond its end here. At the
    // end of the timeline, None flushes the last frame with one neighbour.
    pub fn centered(&mut self, pending: Option<PendingAnimFrame>) -> Option<PendingAnimFrame> {
        let start = Instant::now();
        let next = pending.map(|frame| self.observation(frame));
        let result = self.queued.take().map(|center| self.emit(center, next.as_ref(), true));
        self.queued = next;
        self.ms += start.elapsed().as_secs_f64() * 1e3;
        result
    }
}

struct Sample {
    held: bool,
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
    projected: Delta,
    screen: Option<Delta>,
}

impl Sample {
    fn residual(&self, prev: &Sample, view: &Reprojection<'_>, i: usize) -> Option<Residual> {
        let point = view.project(i)?;
        let object = self.state.surfaces[i].object;
        let c = color(&self.pixels, i);
        let Match::Projected([u, v]) = point else {
            // The entire object is stationary. Both candidate patches
            // would be identical, including the same visibility failures.
            return Some(Residual {
                object,
                projected: Delta::new(sub(color(&prev.pixels, i), c)),
                screen: None,
            });
        };
        let (w, h) = (view.w, view.h);
        let screen = (prev.state.surfaces[i].object == object).then(|| sub(color(&prev.pixels, i), c));
        let projected = if u == (i % w) as f32 && v == (i / w) as f32 {
            screen?
        } else {
            let history = crate::temporal::resample_history(w, h, u, v, |j| color(&prev.pixels, j));
            sub(history, c)
        };
        Some(Residual {
            object,
            projected: Delta::new(projected),
            screen: screen.map(Delta::new),
        })
    }

    fn motion_from(&self, other: &Self) -> Vec<Motion> {
        self.state
            .worlds
            .iter()
            .zip(&other.state.worlds)
            .map(|(&a, &b)| Motion::between(a, b))
            .collect()
    }

    fn denoise(&self, prev: &Self, next: Option<&Self>, w: usize, h: usize) -> (ImageBuffer, usize) {
        let motion = self.motion_from(prev);
        let view = Reprojection::new(&self.state, &prev.state, &motion, w, h);
        let following = next.map(|other| (other, self.motion_from(other)));
        let second = following
            .as_ref()
            .map(|&(other, ref motion)| (other, Reprojection::new(&self.state, &other.state, motion, w, h)));
        let mut image = (*self.pixels).clone();
        // Stream bands with one halo row on each side. Avoid a second
        // full-sized float history at high resolutions.
        // Schedule a whole number of bands per worker when possible.
        // Two neighbours share the same 24-row scratch budget plus halos.
        let rows = {
            let cap = if next.is_some() { 12 } else { 24 };
            let workers = rayon::current_num_threads();
            let waves = h.div_ceil(cap * workers).max(2);
            h.div_ceil(waves * workers).max(10)
        };
        let changed = image
            .rgba
            .par_chunks_mut(w * 4 * rows)
            .enumerate()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(band, later), (row, target)| {
                    let mut changes = 0;
                    let start = row * rows * w;
                    let end = start + target.len() / 4;
                    let first = start.saturating_sub(w);
                    let range = first..(end + w).min(w * h);
                    band.clear();
                    band.extend(range.clone().map(|i| self.residual(prev, &view, i)));
                    if let Some((other, mapping)) = &second {
                        later.clear();
                        later.extend(range.map(|i| self.residual(other, mapping, i)));
                    }
                    for (j, rgba) in target.chunks_exact_mut(4).enumerate() {
                        let i = start + j;
                        if i < w || i >= w * (h - 1) || i % w == 0 || i % w == w - 1 {
                            continue;
                        }
                        let delta = if second.is_some() {
                            combine(proposal(band, i - first, w), proposal(later, i - first, w))
                        } else {
                            correction(band, i - first, w)
                        };
                        if let Some(delta) = delta {
                            let original = [rgba[0], rgba[1], rgba[2]];
                            for k in 0..3 {
                                rgba[k] = (rgba[k] as f32 + delta[k]).round() as u8;
                            }
                            changes += usize::from(original != rgba[..3]);
                        }
                    }
                    changes
                },
            )
            .sum();
        (image, changed)
    }
}

// Each valid pixel can be a neighbour eight times. Compute its energy
// once, and sum it in the same order as the colour components.
#[derive(Default, Clone, Copy)]
struct Delta {
    sum: Rgb,
    power: f32,
}
impl Delta {
    fn new(d: Rgb) -> Self {
        Self {
            sum: d,
            power: energy(d),
        }
    }
    fn add(&mut self, d: Self) {
        self.sum = add(self.sum, d.sum);
        self.power += d.power;
    }
    fn error(&self, center: Self, n: f32) -> f32 {
        0.2 * center.power + 0.8 * self.power / n
    }
}

struct Proposal {
    change: Rgb,
    error: f32,
    incoherent: f32,
}

fn proposal(band: &[Option<Residual>], i: usize, w: usize) -> Option<Proposal> {
    let p = band[i]?;
    // Zero residuals still count in the neighbours' support.
    if p.projected.power == 0. && p.screen.unwrap_or_default().power == 0. {
        return None;
    }
    let mut projected = Delta::default();
    let mut stationary = Delta::default();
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
    // A coherent colour change (e.g. a passing shadow) is not random
    // variation. Reject it even if the centre residual is small.
    let incoherent = (1. - energy(scale(sum, 1. / count)) / (error + 0.01)).max(0.);
    Some(Proposal {
        change: change.sum,
        error,
        incoherent,
    })
}

fn limit(change: Rgb) -> Rgb {
    change.map(|v| v.clamp(-8., 8.))
}

impl Proposal {
    fn weight(&self, confidence: f32) -> f32 {
        0.5 * confidence * (1. - self.error / (32. * 32.)).max(0.)
    }

    fn single(self) -> Rgb {
        limit(scale(self.change, self.weight(self.incoherent)))
    }
}

fn correction(band: &[Option<Residual>], i: usize, w: usize) -> Option<Rgb> {
    proposal(band, i, w).map(Proposal::single)
}

fn combine(a: Option<Proposal>, b: Option<Proposal>) -> Option<Rgb> {
    // A rejected prediction must never raise the opposite one's weight.
    let accepted = |p: &Proposal| p.incoherent > 0. && p.error < 32. * 32.;
    let (a, b) = match (a.filter(accepted), b.filter(accepted)) {
        (Some(a), Some(b)) => (a, b),
        (Some(p), None) | (None, Some(p)) => return Some(p.single()),
        (None, None) => return None,
    };
    // Two independent predictions that agree more closely than their
    // local errors suggest can tolerate a less conservative noise test.
    let ratio = (energy(sub(a.change, b.change)) / (a.error + b.error + 0.01)).min(1.);
    let contribution = |p: &Proposal| {
        let root = p.incoherent.sqrt();
        let w = p.weight(root + (p.incoherent - root) * ratio);
        // Convert the pair weight to a count relative to the current
        // frame. Either neighbour can contribute at most one observation.
        w / (1. - w)
    };
    let (x, y) = (contribution(&a), contribution(&b));
    Some(limit(scale(
        add(scale(a.change, x), scale(b.change, y)),
        1. / (1. + x + y),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation() -> Observation {
        Observation {
            blur: Defocus::default(),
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
    fn changing_focus_rejects_a_stale_disc_even_when_the_view_is_fixed() {
        let mut now = observation();
        let mut old = observation();
        let fixed = [Motion::Fixed];
        let check = |now: &Observation, old: &Observation| Reprojection::new(now, old, &fixed, 5, 5).project(12);
        now.blur = Defocus::new((0.1, 5.), 1000, 0.5);
        old.blur = Defocus::new((0.1, 8.), 1000, 0.5);
        assert_eq!(check(&now, &old), None);
        old.blur = Defocus::new((0.1, 5.025), 1000, 0.5);
        assert_eq!(check(&now, &old), Some(Match::Fixed));
        // A stop change leaves the focal plane sharp.
        old.blur = Defocus::new((0.05, 5.), 1000, 0.5);
        assert_eq!(check(&now, &old), Some(Match::Fixed));
        now.surfaces[12].distance = 10.;
        old.surfaces[12] = now.surfaces[12];
        assert_eq!(check(&now, &old), None);
        now.surfaces[12] = Surface {
            object: SKY,
            distance: f32::INFINITY,
        };
        old.surfaces[12] = now.surfaces[12];
        assert_eq!(check(&now, &old), None);
        old.blur = now.blur;
        assert_eq!(check(&now, &old), Some(Match::Fixed));
    }

    #[test]
    fn blur_follows_axial_depth_after_reprojection_and_respects_units() {
        let mut now = observation();
        let mut old = observation();
        now.blur = Defocus::new((0.02, 5.), 2000, 0.4);
        let mm = Defocus::new((20., 5000.), 2000, 0.4);
        assert!(now.blur.agrees(mm, 4., 4000.));
        old.blur = now.blur;
        old.camera.eye = [0., 0., 5.];
        old.surfaces[12].distance = 10.;
        let fixed = [Motion::Fixed];
        let check = |old: &Observation| Reprojection::new(&now, old, &fixed, 5, 5).project(12);
        assert_eq!(check(&old), None);
        old.blur = Defocus::new((0.02, 10.), 2000, 0.4);
        assert_eq!(check(&old), Some(Match::Projected([2., 2.])));
    }

    #[test]
    fn blur_accounts_for_moving_depth_even_with_an_unchanged_lens() {
        let mut now = observation();
        let mut old = observation();
        now.blur = Defocus::new((0.1, 5.), 1000, 0.5);
        old.blur = now.blur;
        let deeper = [Motion::Transformed(Mat4::from_translation(Vec3::new(0., 0., -5.)))];
        old.surfaces[12].distance = 10.;
        let check = |old: &Observation| Reprojection::new(&now, old, &deeper, 5, 5).project(12);
        assert_eq!(check(&old), None);
        old.blur = Defocus::new((0.1, 10.), 1000, 0.5);
        assert_eq!(check(&old), Some(Match::Projected([2., 2.])));
    }

    #[test]
    fn focus_at_an_off_axis_surface_uses_axial_depth() {
        let mut now = observation();
        let mut old = observation();
        let fixed = [Motion::Fixed];
        // At the image corner the distance along the ray is much
        // greater than the focus setting, but the depth is still 5.
        let ray = now.camera.ray_dir(0.5, 0.5, 5., 5.);
        now.surfaces[0].distance = 5. / dot(ray, now.camera.fwd);
        old.surfaces[0] = now.surfaces[0];
        now.blur = Defocus::new((0.1, 5.), 1000, 0.5);
        let check = |old: &Observation| Reprojection::new(&now, old, &fixed, 5, 5).project(0);
        assert_eq!(check(&old), Some(Match::Fixed));
        old.blur = Defocus::new((0.1, 9.), 1000, 0.5);
        assert_eq!(check(&old), None);
    }

    #[test]
    fn equal_circular_discs_can_straddle_the_focal_plane() {
        let a = Defocus::new((0.1, 4.), 1000, 0.5);
        let b = Defocus::new((0.1, 1. / 0.15), 1000, 0.5);
        assert!(!a.always_agrees(b));
        assert!(a.agrees(b, 5., 5.));
        assert!(!a.agrees(b, 4., 4.));
        assert!(!a.agrees(b, f32::INFINITY, f32::INFINITY));
    }

    #[test]
    fn pure_image_magnification_preserves_projected_disc_size() {
        let mut now = observation();
        let mut old = observation();
        now.camera.half_w = 0.25;
        now.camera.half_h = 0.25;
        now.blur = Defocus::new((0.1, 10.), 1000, now.camera.half_w);
        old.blur = Defocus::new((0.1, 10.), 1000, old.camera.half_w);
        let fixed = [Motion::Fixed];
        let check = |a: &Observation, b: &Observation| Reprojection::new(a, b, &fixed, 5, 5).project(12);
        assert_eq!(check(&now, &old), Some(Match::Projected([2., 2.])));
        assert_eq!(check(&old, &now), Some(Match::Projected([2., 2.])));
        old.blur = Defocus::default();
        assert_eq!(check(&now, &old), None);
        assert_eq!(check(&old, &now), None);
    }

    #[test]
    fn fixed_view_checks_disocclusion_and_accepts_static_sky() {
        let mut current = observation();
        let mut old = observation();
        let fixed = [Motion::Fixed];
        let check = |now: &Observation, old: &Observation| Reprojection::new(now, old, &fixed, 5, 5).project(12);
        assert_eq!(check(&current, &old), Some(Match::Fixed));
        old.surfaces[12].object = 1;
        assert_eq!(check(&current, &old), None);
        old.surfaces[12].object = 0;
        old.surfaces[12].distance = 1.;
        assert_eq!(check(&current, &old), None);
        current.surfaces[12] = Surface {
            object: SKY,
            distance: f32::INFINITY,
        };
        assert_eq!(check(&current, &old), None);
        old.surfaces[12] = current.surfaces[12];
        assert_eq!(check(&current, &old), Some(Match::Fixed));
    }

    #[test]
    fn zero_correction_still_supports_a_neighbour_and_a_moving_reflection() {
        let mut band = [Some(Residual {
            object: 7,
            projected: Delta::new([0.; 3]),
            screen: None,
        }); 9];
        assert!(correction(&band, 4, 3).is_none());
        // With a single outlier, supporting zeros allow four valid taps.
        for i in [0, 2, 6, 8] {
            band[i] = None;
        }
        band[4].as_mut().unwrap().projected = Delta::new([12.; 3]);
        assert!(correction(&band, 4, 3).unwrap()[0] > 5.);
        // The projected centre is perfect, yet a moving neighbourhood
        // makes the unshifted centre the better whole-patch candidate.
        band.fill(Some(Residual {
            object: 7,
            projected: Delta::new([24.; 3]),
            screen: Some(Delta::new([0.; 3])),
        }));
        band[4] = Some(Residual {
            object: 7,
            projected: Delta::new([0.; 3]),
            screen: Some(Delta::new([6.; 3])),
        });
        assert!(correction(&band, 4, 3).unwrap()[0] > 2.);
    }

    #[test]
    fn match_rigid_object_and_camera_in_previous_coordinates() {
        let current = observation();
        let mut old = observation();
        let previous = Mat4::from_translation(Vec3::new(2., 0., 0.));
        let rigid = [Motion::between(Some(Mat4::IDENTITY), Some(previous))];
        old.surfaces[13].distance = 29f32.sqrt();
        let project = |old: &Observation, motion: &[Motion]| Reprojection::new(&current, old, motion, 5, 5).project(12);
        let Some(Match::Projected(uv)) = project(&old, &rigid) else {
            panic!("missing correspondence")
        };
        assert!((uv[0] - 3.).abs() < 1e-5 && (uv[1] - 2.).abs() < 1e-5);
        // Camera translation alone induces the same correspondence.
        old.camera.eye[0] = -2.;
        assert_eq!(project(&old, &[Motion::Fixed]), Some(Match::Projected(uv)));
        old.surfaces[13].object = 3;
        assert!(project(&old, &[Motion::Fixed]).is_none());
        old.surfaces[13] = Surface {
            object: 0,
            distance: 3.,
        };
        assert!(project(&old, &[Motion::Fixed]).is_none());
        old.camera.eye[0] = -12.;
        assert!(project(&old, &[Motion::Fixed]).is_none());
        let singular = Mat4::from_scale(Vec3::new(1., 0., 1.));
        for motion in [
            Motion::between(Some(singular), Some(previous)),
            Motion::between(None, None),
        ] {
            assert!(project(&current, &[motion]).is_none());
        }
    }

    #[test]
    fn reject_coherent_colour_changes_and_foreign_taps() {
        let sample = Residual {
            object: 3,
            projected: Delta::new([4., -8., 2.]),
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
            projected: Delta::new([0.; 3]),
            screen: None,
        }));
        patch[4] = Some(Residual {
            projected: Delta::new([26.; 3]),
            ..sample
        });
        assert_eq!(correction(&patch, 4, 3).unwrap(), [8.; 3]);
        patch[4] = Some(Residual {
            projected: Delta::new([250.; 3]),
            ..sample
        });
        assert_eq!(correction(&patch, 4, 3).unwrap(), [0.; 3]);
    }

    #[test]
    fn two_sided_prediction_is_symmetric_bounded_and_rejects_foreign_evidence() {
        let red = |d| Proposal {
            change: [d, 0., 0.],
            error: 100.,
            incoherent: 0.5,
        };
        assert_eq!(combine(Some(red(6.)), Some(red(-6.))), Some([0.; 3]));
        assert_eq!(
            combine(Some(red(6.)), Some(red(4.))),
            combine(Some(red(4.)), Some(red(6.)))
        );
        assert!(combine(Some(red(6.)), Some(red(6.))).unwrap()[0] > red(6.).single()[0]);
        assert_eq!(combine(Some(red(62.)), Some(red(62.))).unwrap()[0], 8.);
        assert_eq!(combine(Some(red(-62.)), Some(red(-62.))).unwrap()[0], -8.);
        for rejected in [
            None,
            Some(Proposal {
                incoherent: 0.,
                ..red(10.)
            }),
            Some(Proposal {
                error: 1024.,
                ..red(2.)
            }),
        ] {
            assert_eq!(combine(rejected, Some(red(6.))), Some(red(6.).single()));
        }
        assert!(combine(None, None).is_none());
    }

    #[test]
    fn endpoints_leave_space_for_every_repeating_phase() {
        let phases: [_; 4] = std::array::from_fn(|n| {
            let mut img = ImageBuffer::new(5, 5, [90, 90, 90, 255]);
            img.rgba[48] = 80 + 5 * n as u8;
            Arc::new(img)
        });
        for centered in [false, true] {
            let mut history = History::new(5, 5);
            history.current = Some(Arc::new(observation()));
            for frame in phases.iter().cycle().take(72) {
                let held = PendingAnimFrame::CpuHold(Arc::clone(frame));
                if centered {
                    history.centered(Some(held));
                } else {
                    history.resolve(held);
                }
            }
            if centered {
                history.centered(None);
            }
            // Four distinct windows plus the non-repeating endpoint(s).
            assert_eq!(history.filtered.hits, if centered { 66 } else { 67 });
        }
    }

    #[test]
    fn centered_window_delays_one_image_and_never_blends_filtered_pixels() {
        let pixel = |r: u8| {
            let mut img = ImageBuffer::new(5, 5, [90, 90, 90, 255]);
            img.rgba[48] = r;
            Arc::new(img)
        };
        let read = |frame: Option<PendingAnimFrame>| match frame.unwrap() {
            PendingAnimFrame::Ready(v) => v.rgba[48],
            PendingAnimFrame::CpuHold(v) => v.rgba[48],
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
        let mut history = History::new(5, 5);
        assert!(history.centered(None).is_none());
        history.current = Some(Arc::new(observation()));
        let one = pixel(80);
        let two = pixel(90);
        let three = pixel(100);
        assert!(history.centered(Some(PendingAnimFrame::CpuHold(one.clone()))).is_none());
        let first = read(history.centered(Some(PendingAnimFrame::CpuHold(two.clone()))));
        let center = read(history.centered(Some(PendingAnimFrame::CpuHold(three.clone()))));
        let last = read(history.centered(None));
        assert!((81..90).contains(&first));
        assert_eq!(center, 90);
        assert!((91..100).contains(&last));
        assert_eq!(history.changed, 2);
        assert_eq!(history.min_changed, Some(0));
        assert!(history.centered(None).is_none());
        assert_eq!((one.rgba[48], two.rgba[48], three.rgba[48]), (80, 90, 100));
        let mut single = History::new(5, 5);
        single.current = Some(Arc::new(observation()));
        assert!(single.centered(Some(PendingAnimFrame::CpuHold(one))).is_none());
        assert_eq!(read(single.centered(None)), 80);
        assert_eq!(single.changed, 0);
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
