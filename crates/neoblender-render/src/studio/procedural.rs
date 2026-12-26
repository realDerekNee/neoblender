//! Object-space procedural material sampling and filtered Studio bump normals.
use super::{dot3, norm3, shading::Shader, GPixel, Scene, ViewCamera};
use neoblender_ir::{Material, ProceduralTex};

/// World-to-material transforms in the same visible object order as
/// render_tris and FrameBatch. A supersampled view only prepares these once.
pub(super) struct TextureFrame {
    inverse: Vec<Space>,
    pixel_width: f32,
    uses_heights: bool,
}

struct Space {
    matrix: [[f32; 4]; 3],
    pitch: f32,
}

// Avoid a height prepass for cheap discrete patterns. Checker edges use
// exact parity samples so their relief cannot bleed into adjacent cells.
fn shares_noise(mat: &Material) -> bool {
    matches!(
        mat.procedural,
        ProceduralTex::Noise { .. }
            | ProceduralTex::Marble { .. }
            | ProceduralTex::WoodGrain { .. }
            | ProceduralTex::BrushedMetal { .. }
    )
}

impl TextureFrame {
    pub(super) fn new(
        scene: &Scene,
        frame: &neoblender_ir::EvaluatedFrame,
        cam: &ViewCamera,
        height: u32,
        samples: usize,
    ) -> Self {
        let pixel_width = (2. * cam.half_h / f64::from(height)) as f32;
        let spacing = pixel_width / (samples.max(1) as f32).sqrt();
        let mut uses_heights = false;
        let inverse = if scene
            .materials
            .values()
            .any(|m| !matches!(m.procedural, neoblender_ir::ProceduralTex::None))
        {
            scene
                .objects
                .iter()
                .filter(|(_, o)| o.visible)
                .filter_map(|(id, obj)| {
                    let mesh = scene.meshes.get(&obj.mesh_id)?;
                    let mat = scene.materials.get(&obj.material_id);
                    uses_heights |= !mesh.indices.is_empty() && mat.is_some_and(shares_noise);
                    let world = frame
                        .object_world
                        .get(id)
                        .copied()
                        .unwrap_or_else(|| obj.transform.to_mat4());
                    let matrix = crate::bvh::texture_inverse(&world, mesh.texture_space());
                    // Project the camera footprint through the linear part
                    // of the texture transform. A very thin backing board
                    // must not erase the detail on its front surface.
                    let [dx, dy, dz] = matrix.map(|[x, y, z, _]| {
                        let v = neoblender_ir::Vec3::new(x as f64, y as f64, z as f64);
                        (v.dot(cam.right).powi(2) + v.dot(cam.up).powi(2)) as f32
                    });
                    let stretch = match mat.map(|m| &m.procedural) {
                        Some(ProceduralTex::WoodGrain { ring_scale, .. }) => {
                            // wood_fac applies the cross-grain frequency to the
                            // pitch. Project X in the same units as Y and Z.
                            let [along, across, _] = crate::cycles_tex::wood_mapping(*ring_scale);
                            dy.max(dz).max(dx * (along / across).powi(2))
                        }
                        Some(ProceduralTex::BrushedMetal { scale, .. }) => dx
                            .max(dz)
                            .max(dy * ((*scale * 0.08).max(1.) / scale.abs().max(1.)).powi(2)),
                        _ => dx.max(dy).max(dz),
                    }
                    .sqrt();
                    Some(Space {
                        matrix,
                        pitch: spacing * stretch,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            inverse,
            pixel_width,
            uses_heights,
        }
    }

    #[inline]
    fn surface(&self, mat: &Material, object: u32, wp: [f32; 3], n: &mut [f32; 3], depth: f32) -> ([f32; 3], f32) {
        const IDENTITY: [[f32; 4]; 3] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
        let (inv, pitch) = self
            .inverse
            .get(object as usize)
            .map(|s| (&s.matrix, s.pitch * depth))
            .unwrap_or((&IDENTITY, 0.));
        let eps = (0.1 * depth * self.pixel_width).max(1e-5);
        crate::pathtracer::sample_procedural(mat, crate::cycles_tex::material_bump(mat), inv, wp, n, eps, pitch)
    }
}

/// Screen-space height gradients for visible opaque fragments. Reuse
/// samples only within one projected triangle, including clipped faces.
/// Thin features, boundaries and transparent overlays get the full shader.
pub(super) struct Pixel<'a> {
    pub gbuf: &'a [GPixel],
    pub width: usize,
    pub x: usize,
    pub i: usize,
}

impl Pixel<'_> {
    #[inline]
    fn gradient(self) -> Option<[f32; 3]> {
        let Self { gbuf, width: w, x, i } = self;
        let h = gbuf[i].z_ndc;
        if !h.is_finite() {
            return None;
        }
        let face = gbuf[i].tri_idx;
        let dx = if x + 1 < w && gbuf[i + 1].tri_idx == face {
            gbuf[i + 1].z_ndc - h
        } else if x > 0 && gbuf[i - 1].tri_idx == face {
            h - gbuf[i - 1].z_ndc
        } else {
            return None;
        };
        let dy = if i + w < gbuf.len() && gbuf[i + w].tri_idx == face {
            gbuf[i + w].z_ndc - h
        } else if i >= w && gbuf[i - w].tri_idx == face {
            h - gbuf[i - w].z_ndc
        } else {
            return None;
        };
        Some([h, dx, dy])
    }
}

fn screen_bump(
    cam: &ViewCamera,
    view: [f32; 3],
    n: [f32; 3],
    strength: f32,
    distance: f32,
    dx: f32,
    dy: f32,
) -> [f32; 3] {
    let f = cam.forward.to_array().map(|x| x as f32);
    let r = cam.right.to_array().map(|x| x as f32);
    let u = cam.up.to_array().map(|x| x as f32);
    // Screen Y points down. Find the 3D gradient with those image-plane
    // components and zero derivative along the view ray, then project
    // onto the tangent plane. This also handles orthographic cameras.
    let slope: [f32; 3] = std::array::from_fn(|i| r[i] * dx - u[i] * dy);
    let z = dot3(view, slope) / dot3(view, f).min(-1e-5);
    let g = std::array::from_fn(|i| slope[i] - z * f[i]);
    let along = dot3(n, g);
    let b = norm3(std::array::from_fn(|i| n[i] - distance * (g[i] - n[i] * along)));
    norm3(std::array::from_fn(|i| strength * b[i] + (1. - strength) * n[i]))
}

impl Shader<'_> {
    pub(super) fn prepare_heights(&self, gbuf: &mut [GPixel]) {
        use rayon::prelude::*;
        if !self.texture_frame.uses_heights {
            return;
        }
        // Opaque depth and all overlay depths have been resolved. This
        // storage is reset before the next subpixel pass.
        gbuf.par_chunks_mut(1024)
            .for_each_init(crate::cycles_tex::NoiseRow::default, |row, chunk| {
                // Within a contiguous face run only the barycentric coordinates
                // change. Resolve face attributes and the binding once.
                for pixels in chunk.chunk_by_mut(|a, b| a.tri_idx == b.tri_idx) {
                    let face = pixels[0].tri_idx;
                    if face == u32::MAX {
                        continue;
                    }
                    let st = self.screen.get(face);
                    let t = &self.tris[st.source as usize];
                    let mat = &self.materials[t.mat_idx as usize];
                    if !shares_noise(mat) {
                        continue;
                    }
                    let Some(inv) = self.texture_frame.inverse.get(t.obj_idx as usize) else {
                        for gp in pixels {
                            gp.z_ndc = f32::NAN;
                        }
                        continue;
                    };
                    let p = st.attributes(self.screen, t).pos;
                    for gp in pixels {
                        let [b0, b1] = [gp.b0, gp.b1];
                        let b2 = 1. - b0 - b1;
                        let wp = std::array::from_fn(|i| b0 * p[0][i] + b1 * p[1][i] + b2 * p[2][i]);
                        let co = crate::pathtracer::xform_point(&inv.matrix, wp);
                        let depth = if self.cam.is_ortho {
                            1.
                        } else {
                            b0 * st.lin_z[0] + b1 * st.lin_z[1] + b2 * st.lin_z[2]
                        };
                        gp.z_ndc = row.height(&mat.procedural, co, inv.pitch * depth);
                    }
                }
            });
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn procedural(
        &self,
        mat: &Material,
        object: u32,
        wp: [f32; 3],
        n: &mut [f32; 3],
        pz: f32,
        view_dir: [f32; 3],
        pixel: Option<Pixel<'_>>,
    ) -> ([f32; 3], f32) {
        let cam = self.cam;
        let depth = if cam.is_ortho { 1. } else { pz };
        let cached =
            pixel.filter(|p| self.texture_frame.uses_heights && shares_noise(mat) && p.gbuf[p.i].z_ndc.is_finite());
        if let Some(pixel) = cached {
            let hc = if let Some((strength, distance)) = crate::cycles_tex::material_bump(mat) {
                let Some([hc, dx, dy]) = pixel.gradient() else {
                    return self.texture_frame.surface(mat, object, wp, n, depth);
                };
                let pitch = (self.texture_frame.pixel_width * depth).max(1e-5);
                *n = screen_bump(cam, view_dir, *n, strength, distance / pitch, dx, dy);
                hc
            } else {
                pixel.gbuf[pixel.i].z_ndc
            };
            let sample = crate::cycles_tex::graph_from_fac(&mat.procedural, mat.base_color, mat.roughness, hc);
            (sample.albedo, sample.roughness)
        } else {
            self.texture_frame.surface(mat, object, wp, n, depth)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::{EvaluatedFrame, Mat4, Transform, Vec3};

    #[test]
    fn object_slots_skip_hidden_and_missing_meshes_and_respect_texture_space() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            "a=cube(1)\nb=cube(1)\nc=cube(1)\nd=cube(1)|mat(\"oak\",tex=\"wood\")",
            true,
        )
        .unwrap();
        let scene = &mut s.scene;
        scene.objects.get_mut("a").unwrap().visible = false;
        scene.objects.get_mut("b").unwrap().mesh_id = "missing".into();
        let world = Transform {
            translation: [4., -1., 3.],
            rotation_deg: [0., 0., 90.],
            scale: [1., 2., 0.0001],
        }
        .to_mat4();
        let mut pose = EvaluatedFrame::default();
        pose.object_world.insert("d".into(), world);
        let texture = Mat4::from_translation(Vec3::new(0.4, -0.1, 0.));
        scene
            .meshes
            .get_mut(&scene.objects["d"].mesh_id)
            .unwrap()
            .texture_spaces = vec![Some(texture)];
        let cam = ViewCamera::build_ortho(Vec3::Z * 4., Vec3::ZERO, Vec3::Y, 1., 1., 0.1, 12.);
        let frame = TextureFrame::new(scene, &pose, &cam, 200, 4);
        let (_, _, visible) = crate::bvh::render_tris(scene, &pose);
        assert_eq!(visible, ["c", "d"]);
        assert_eq!(frame.inverse.len(), visible.len());
        assert!(frame.uses_heights);
        let space = &frame.inverse[1];
        let p = Vec3::new(0.35, 0.2, 0.);
        let q = world.transform_point(p).to_array().map(|x| x as f32);
        let co = crate::pathtracer::xform_point(&space.matrix, q);
        for (got, want) in co.into_iter().zip(texture.transform_point(p).to_array()) {
            assert!((got - want as f32).abs() < 1e-4, "{got} != {want}");
        }
        // A compressed axis perpendicular to the view plane cannot
        // turn the front face of the panel into a solid-colour patch.
        // The projected cross-grain axis is local Y, stretched by two.
        assert!((space.pitch - 0.0025).abs() < 1e-6, "{}", space.pitch);
        scene.objects.get_mut("d").unwrap().visible = false;
        assert!(!TextureFrame::new(scene, &pose, &cam, 200, 1).uses_heights);
    }

    #[test]
    fn derivatives_do_not_wrap_or_cross_faces_and_reverse_at_borders() {
        let mut gbuf = std::array::from_fn::<_, 9, _>(|i| GPixel {
            z_ndc: i as f32,
            tri_idx: 2,
            ..GPixel::default()
        });
        let grad = |gbuf: &[GPixel], i: usize| {
            Pixel {
                gbuf,
                width: 3,
                x: i % 3,
                i,
            }
            .gradient()
        };
        assert_eq!(grad(&gbuf, 0), Some([0., 1., 3.]));
        assert_eq!(grad(&gbuf, 8), Some([8., 1., 3.]));
        gbuf[5].tri_idx = 3;
        assert_eq!(grad(&gbuf, 4), Some([4., 1., 3.]));
        gbuf[3].tri_idx = 4;
        assert_eq!(grad(&gbuf, 4), None);
        gbuf[3].tri_idx = 2;
        gbuf[4].tri_idx = 3;
        assert_eq!(grad(&gbuf, 3), None);
        assert_eq!(grad(&gbuf, 4), None);
    }

    #[test]
    fn bump_respects_screen_y_and_removes_view_and_normal_components() {
        let cam = ViewCamera::build_ortho(Vec3::Z * 4., Vec3::ZERO, Vec3::Y, 1., 1., 0.1, 12.);
        let n = [0., 0., 1.];
        let b = screen_bump(&cam, n, n, 1., 0.5, 1., 2.);
        assert_eq!(b, norm3([-0.5, 1., 1.]));
        let cam = ViewCamera::build_persp(Vec3::Z * 4., Vec3::ZERO, Vec3::Y, 1., 1., 0.1, 12.);
        let v = norm3([1., 0., 2.]);
        let b = screen_bump(&cam, v, [0., 1., 0.], 1., 1., 1., 0.);
        let want = norm3([-1., 1., 0.5]);
        assert!(b.into_iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-6));
    }
}
