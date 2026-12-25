use super::{
    build_studio_lights, dot3, ggx_spec, materials::Bindings, norm3, GPixel, PackedTri, Projected, Scene, StudioLight,
    ViewCamera,
};
use crate::procedural::{eval_environment, eval_material_albedo, eval_material_roughness};
use crate::textures::Surface;
use neoblender_ir::{Environment, Material, Vec3};
use std::f32::consts::PI;

pub(super) struct Shaded {
    pub color: [f32; 3],
    pub depth: f32,
    pub normal: [f32; 3],
    pub object: u32,
    pub emissive: bool,
}

pub(super) struct Shader<'a> {
    pub screen: &'a Projected,
    pub tris: &'a [PackedTri],
    pub materials: &'a [Material],
    pub bindings: &'a Bindings,
    pub cam: &'a ViewCamera,
    env: &'a Environment,
    lights: Vec<StudioLight>,
    contact: &'a super::contact::Contact,
}

impl<'a> Shader<'a> {
    pub fn new(
        scene: &'a Scene,
        cam: &'a ViewCamera,
        screen: &'a Projected,
        tris: &'a [PackedTri],
        materials: &'a [Material],
        bindings: &'a Bindings,
        contact: &'a super::contact::Contact,
    ) -> Self {
        Self {
            screen,
            cam,
            tris,
            materials,
            bindings,
            env: &scene.environment,
            lights: build_studio_lights(scene, cam),
            contact,
        }
    }
    #[inline(always)]
    pub fn shade(&self, gp: GPixel, bg: [f32; 3]) -> Shaded {
        let screen_tris = self.screen;
        let tris = self.tris;
        let materials = self.materials;
        let cam = self.cam;
        let studio_lights = &self.lights;
        let env = self.env;
        let st = screen_tris.get(gp.tri_idx);
        let b0 = gp.b0;
        let b1 = gp.b1;
        let b2 = 1.0 - b0 - b1;

        let source = &tris[st.source as usize];
        let attrs = st.attributes(screen_tris, source);
        let pz = b0 * st.lin_z[0] + b1 * st.lin_z[1] + b2 * st.lin_z[2];

        let wp = [
            b0 * attrs.pos[0][0] + b1 * attrs.pos[1][0] + b2 * attrs.pos[2][0],
            b0 * attrs.pos[0][1] + b1 * attrs.pos[1][1] + b2 * attrs.pos[2][1],
            b0 * attrs.pos[0][2] + b1 * attrs.pos[1][2] + b2 * attrs.pos[2][2],
        ];
        let wp_v3 = Vec3::new(wp[0] as f64, wp[1] as f64, wp[2] as f64);

        let view_dir = if cam.is_ortho {
            [-cam.forward.x as f32, -cam.forward.y as f32, -cam.forward.z as f32]
        } else {
            norm3([
                cam.eye.x as f32 - wp[0],
                cam.eye.y as f32 - wp[1],
                cam.eye.z as f32 - wp[2],
            ])
        };

        let mut n = norm3([
            b0 * attrs.nrm[0][0] + b1 * attrs.nrm[1][0] + b2 * attrs.nrm[2][0],
            b0 * attrs.nrm[0][1] + b1 * attrs.nrm[1][1] + b2 * attrs.nrm[2][1],
            b0 * attrs.nrm[0][2] + b1 * attrs.nrm[1][2] + b2 * attrs.nrm[2][2],
        ]);
        if dot3(n, view_dir) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }

        let mat = &materials[source.mat_idx as usize];
        let (albedo, rough) = if matches!(mat.procedural, neoblender_ir::ProceduralTex::None) {
            (mat.base_color, mat.roughness)
        } else {
            let uv = [
                (b0 * attrs.uv[0][0] + b1 * attrs.uv[1][0] + b2 * attrs.uv[2][0]) as f64,
                (b0 * attrs.uv[0][1] + b1 * attrs.uv[1][1] + b2 * attrs.uv[2][1]) as f64,
            ];

            (
                eval_material_albedo(mat, wp_v3, uv),
                eval_material_roughness(mat, wp_v3, uv),
            )
        };
        let (albedo, rough, metallic, emission, ambient) = if let Some(images) = self.bindings.get(source.mat_idx) {
            // Interpolate the source barycentrics in perspective, including for
            // fragments of a face split by the camera's near plane. Each map
            // then picks its own UV set, transform, colour space and sampler.
            let [_, u, v] = st.bary(screen_tris, b0, b1);
            let surface = images.maps.shade(
                mat,
                source,
                u,
                v,
                Surface {
                    base: albedo,
                    rough,
                    metallic: mat.metallic,
                    emission: mat.emission,
                    normal: n,
                },
            );
            if images.maps.unlit {
                return Shaded {
                    color: surface.emission.map(|v| v * mat.emission_strength),
                    depth: pz,
                    normal: n,
                    object: source.obj_idx,
                    emissive: true,
                };
            }
            n = surface.normal;
            (
                surface.base,
                surface.rough,
                surface.metallic,
                surface.emission,
                images.ambient(source, u, v),
            )
        } else {
            (albedo, rough, mat.metallic, mat.emission, 1.)
        };
        let rough = rough.clamp(0.02, 1.);
        let metallic = metallic.clamp(0., 1.);
        let clearcoat = mat.clearcoat.clamp(0.0, 1.0);
        let ndotv = dot3(n, view_dir).clamp(0.02, 1.0);

        let f0_d = ((mat.ior.clamp(1.01, 2.5) - 1.0) / (mat.ior.clamp(1.01, 2.5) + 1.0)).powi(2);
        let f0 = [
            f0_d + (albedo[0] - f0_d) * metallic,
            f0_d + (albedo[1] - f0_d) * metallic,
            f0_d + (albedo[2] - f0_d) * metallic,
        ];

        // Direct studio key / fill / rim lighting
        let mut col = [0.0f32; 3];
        for l in studio_lights {
            let cosine = dot3(n, l.dir);
            if cosine <= -0.12 {
                continue;
            }
            let ndotl = cosine.max(0.0);
            // Gentle wrap diffuse for smooth clay legibility on grazing turns
            let wrap_diff = ((cosine + 0.12) / 1.12).max(0.0);
            let h_vec = norm3([view_dir[0] + l.dir[0], view_dir[1] + l.dir[1], view_dir[2] + l.dir[2]]);
            let ndoth = dot3(n, h_vec).max(0.0);
            let vdoth = dot3(view_dir, h_vec).max(0.0);
            let fres_t = (1.0 - vdoth).powi(5);
            let f = [
                f0[0] + (1.0 - f0[0]) * fres_t,
                f0[1] + (1.0 - f0[1]) * fres_t,
                f0[2] + (1.0 - f0[2]) * fres_t,
            ];

            let spec_s = if ndotl > 0.0 {
                ggx_spec(ndoth, ndotv, ndotl, rough) * ndotl
            } else {
                0.0
            };
            let diff_k = (1.0 - metallic) * (1.0 / PI) * wrap_diff;
            col[0] += l.color[0] * (albedo[0] * diff_k * (1.0 - f[0]) + f[0] * spec_s);
            col[1] += l.color[1] * (albedo[1] * diff_k * (1.0 - f[1]) + f[1] * spec_s);
            col[2] += l.color[2] * (albedo[2] * diff_k * (1.0 - f[2]) + f[2] * spec_s);

            if clearcoat > 0.01 && ndotl > 0.0 {
                let cc_s = ggx_spec(ndoth, ndotv, ndotl, mat.clearcoat_roughness.clamp(0.03, 0.8))
                    * ndotl
                    * 0.25
                    * clearcoat
                    * (0.04 + 0.96 * fres_t);
                col[0] += l.color[0] * cc_s;
                col[1] += l.color[1] * cc_s;
                col[2] += l.color[2] * cc_s;
            }
        }

        // Analytical IBL studio reflection + hemisphere ambient
        let refl = norm3([
            2.0 * ndotv * n[0] - view_dir[0],
            2.0 * ndotv * n[1] - view_dir[1],
            2.0 * ndotv * n[2] - view_dir[2],
        ]);
        let env_refl = eval_environment(env, Vec3::new(refl[0] as f64, refl[1] as f64, refl[2] as f64));
        let hemi = 0.5 + 0.5 * n[2];
        let amb_sky = [0.16 + 0.22 * hemi, 0.17 + 0.24 * hemi, 0.20 + 0.28 * hemi];
        let fres_v = (1.0 - ndotv).powi(5);
        let fv = [
            f0[0] + (1.0 - f0[0]) * fres_v,
            f0[1] + (1.0 - f0[1]) * fres_v,
            f0[2] + (1.0 - f0[2]) * fres_v,
        ];
        let env_weight = (1.0 - rough * 0.72).clamp(0.12, 0.95);
        let ibl_spec = [
            (env_refl[0] * env_weight + amb_sky[0] * (1.0 - env_weight)) * 0.45,
            (env_refl[1] * env_weight + amb_sky[1] * (1.0 - env_weight)) * 0.45,
            (env_refl[2] * env_weight + amb_sky[2] * (1.0 - env_weight)) * 0.45,
        ];

        col[0] += ((1.0 - metallic) * albedo[0] * amb_sky[0] * 0.55 + fv[0] * ibl_spec[0]) * ambient;
        col[1] += ((1.0 - metallic) * albedo[1] * amb_sky[1] * 0.55 + fv[1] * ibl_spec[1]) * ambient;
        col[2] += ((1.0 - metallic) * albedo[2] * amb_sky[2] * 0.55 + fv[2] * ibl_spec[2]) * ambient;

        if clearcoat > 0.01 {
            let cc_f = (0.04 + 0.96 * fres_v) * clearcoat * 0.35 * ambient;
            col[0] += env_refl[0] * cc_f;
            col[1] += env_refl[1] * cc_f;
            col[2] += env_refl[2] * cc_f;
        }

        // Glass / transmissive preview polish so crystal/glass stands out in Studio mode
        if mat.transmission > 0.1 {
            let t_amt = mat.transmission.clamp(0.0, 1.0);
            let glass_f = (0.06 + 0.94 * (1.0 - ndotv).powi(4)).clamp(0.06, 0.98);
            let refr_tint = [
                (bg[0] * 0.85 + 0.08) * albedo[0],
                (bg[1] * 0.85 + 0.10) * albedo[1],
                (bg[2] * 0.85 + 0.13) * albedo[2],
            ];
            let glass_col = [
                refr_tint[0] * (1.0 - glass_f) + env_refl[0] * glass_f * 0.72 + col[0] * 0.28,
                refr_tint[1] * (1.0 - glass_f) + env_refl[1] * glass_f * 0.72 + col[1] * 0.28,
                refr_tint[2] * (1.0 - glass_f) + env_refl[2] * glass_f * 0.72 + col[2] * 0.28,
            ];
            col[0] = col[0] * (1.0 - t_amt) + glass_col[0] * t_amt;
            col[1] = col[1] * (1.0 - t_amt) + glass_col[1] * t_amt;
            col[2] = col[2] * (1.0 - t_amt) + glass_col[2] * t_amt;
        }

        // Only the upward surface of the chosen support receives contact.
        if self.contact.receives(source) {
            let value = self.contact.factor(wp[0], wp[1]);
            col = col.map(|c| c * value);
        }

        // Emissive contribution
        if mat.emission_strength > 0.01 {
            col[0] += emission[0] * mat.emission_strength;
            col[1] += emission[1] * mat.emission_strength;
            col[2] += emission[2] * mat.emission_strength;
        }

        Shaded {
            color: col,
            depth: pz,
            normal: n,
            object: source.obj_idx,
            emissive: mat.emission_strength > 0.01,
        }
    }
}
