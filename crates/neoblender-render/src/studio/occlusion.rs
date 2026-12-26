//! Reject depth samples that lie on or under the receiver's tangent
//! plane. A plane viewed at a slant has a depth gradient even though
//! none of its points actually occlude one another.
use super::{dot3, ViewCamera};

pub(super) struct Projection {
    // World-space steps per screen pixel at unit linear depth.
    step_x: [f32; 3],
    step_y: [f32; 3],
    to_eye: [f32; 3],
    center_x: f32,
    center_y: f32,
    ortho: bool,
}

impl Projection {
    pub fn new(camera: &ViewCamera, w: u32, h: u32, sample: [f32; 2]) -> Self {
        Self {
            step_x: (camera.right * (2. * camera.half_w / w as f64)).to_f32_array(),
            step_y: (camera.up * (-2. * camera.half_h / h as f64)).to_f32_array(),
            to_eye: (-camera.forward).to_f32_array(),
            center_x: w as f32 * 0.5 - sample[0],
            center_y: h as f32 * 0.5 - sample[1],
            ortho: camera.is_ortho,
        }
    }

    #[inline]
    pub fn plane(&self, normal: [f32; 3], x: i32, y: i32) -> Plane {
        let dx = dot3(normal, self.step_x);
        let dy = dot3(normal, self.step_y);
        let mut dz = dot3(normal, self.to_eye);
        if !self.ortho {
            dz += dx * (self.center_x - x as f32) + dy * (self.center_y - y as f32);
        }
        Plane {
            dx,
            dy,
            dz,
            ortho: self.ortho,
        }
    }
}

pub(super) struct Plane {
    dx: f32,
    dy: f32,
    dz: f32,
    ortho: bool,
}

impl Plane {
    /// Signed height of the tap above the receiver, in world units.
    /// Perspective footprints grow with the tap's linear depth.
    #[inline]
    pub fn height(&self, dx: i32, dy: i32, z: f32, depth_difference: f32) -> f32 {
        let scale = if self.ortho { 1. } else { z };
        self.dz * depth_difference + (self.dx * dx as f32 + self.dy * dy as f32) * scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::PackedTri;
    use crate::studio::{render_single_view, StudioOptions, StudioResources};
    use neoblender_ir::{Aabb, EvaluatedFrame, Material, Scene, Vec3};

    #[test]
    fn projected_heights_match_world_space_reconstruction() {
        let eye = Vec3::new(3., -4., 2.);
        let up = Vec3::new(0.6, 0.1, 1.);
        for cam in [
            ViewCamera::build_persp(eye, Vec3::ZERO, up, 1.3, 153. / 101., 0.05, 100.),
            ViewCamera::build_ortho(eye, Vec3::ZERO, up, 3., 2., 0.02, 19.),
        ] {
            for sample in [[0.5, 0.5], [0.03125, 0.90625], [0.875, 0.375]] {
                let projection = Projection::new(&cam, 153, 101, sample);
                let point = |x: i32, y: i32, z: f64| {
                    let (o, d) = cam.pixel_ray(
                        (x as f64 + sample[0] as f64) * 2. / 153. - 1.,
                        1. - (y as f64 + sample[1] as f64) * 2. / 101.,
                    );
                    o + d * (z / d.dot(cam.forward))
                };
                let n = Vec3::new(-0.4, 0.6, 0.1).normalized();
                for x in (0..153).step_by(5) {
                    for y in (0..101).step_by(3) {
                        let plane = projection.plane(n.to_f32_array(), x, y);
                        let p = point(x, y, 6.25);
                        for (dx, dy, z) in [(-14, 0, 5.75), (9, -7, 6.25), (-3, 9, 6.125), (8, 5, 7.)] {
                            let sx = (x + dx).clamp(0, 152);
                            let sy = (y + dy).clamp(0, 100);
                            let exact = n.dot(point(sx, sy, z) - p);
                            let estimate = plane.height(sx - x, sy - y, z as f32, 6.25 - z as f32);
                            assert!((exact - estimate as f64).abs() < 1e-6);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tilted_plate_does_not_occlude_itself_but_a_raised_patch_does() {
        let cam = ViewCamera::build_ortho(Vec3::new(0., 0., 6.), Vec3::ZERO, Vec3::Y, 1.5, 1.1, 0.1, 24.);
        let n = Vec3::new(-0.9, 0., 1.).normalized().to_f32_array();
        let plate = PackedTri {
            v0: [-4., -4., -3.6],
            e1: [12., 0., 10.8],
            e2: [0., 12., 0.],
            n0: n,
            n1: n,
            n2: n,
            ..Default::default()
        };
        let patch = PackedTri {
            v0: [-0.4, -0.4, -0.2],
            e1: [1., 0., 0.9],
            e2: [0., 1., 0.],
            obj_idx: 1,
            ..plate
        };
        let bounds = Aabb {
            min: Vec3::new(-2., -2., -1.),
            max: Vec3::new(2., 2., 1.),
        };
        let render = |tris: &[PackedTri], ssao: bool, bounds: &Aabb| {
            let opts = StudioOptions {
                width: 99,
                height: 97,
                show_axes: false,
                show_labels: false,
                ssao,
                ..Default::default()
            };
            render_single_view(
                &Scene::default(),
                &EvaluatedFrame::default(),
                &crate::bvh::Triangles::borrowed(tris),
                None,
                &[Material::default()],
                bounds,
                &cam,
                "",
                &opts,
                &StudioResources::default(),
                &std::sync::OnceLock::new(),
            )
            .rgba
        };
        let changed = |tris: &[PackedTri]| {
            let flat = render(tris, false, &bounds);
            let shaded = render(tris, true, &bounds);
            flat.chunks_exact(4)
                .zip(shaded.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count()
        };
        assert_eq!(changed(&[plate]), 0);
        assert!(changed(&[plate, patch]) > 40);

        // Emulate the far end of an inclined floor with small subjects. The
        // per-pixel depth step of 0.027 exceeds the 0.0225 silhouette limit.
        // Reducing the subject bounds must not draw an edge on the floor.
        let small = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(0.5, 0., 0.),
        };
        assert_eq!(render(&[plate], false, &small), render(&[plate], false, &bounds));
    }
}
