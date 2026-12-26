//! Evaluate the CPU material graph at covered texels. Base colour is
//! encoded as sRGB. Roughness and tangent-space normals are linear.
use super::raster::Hit;
use crate::cycles_tex::{eval_height, graph_from_fac, heights, material_bump};
use crate::image::linear_to_srgb_u8;
use neoblender_ir::{ImageMap, Material, ProceduralTex, SceneImages, TriMesh, Vec3};
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct Slots {
    base: bool,
    rough: bool,
    bump: Option<(f32, f32)>,
}

impl Slots {
    pub(super) fn for_material(m: &Material) -> Self {
        use ProceduralTex::*;
        Self {
            base: !matches!(m.procedural, BrushedMetal { .. }),
            rough: matches!(m.procedural, WoodGrain { .. } | BrushedMetal { .. }),
            bump: material_bump(m),
        }
    }
    pub(super) fn count(self) -> usize {
        self.base as usize + self.rough as usize + self.bump.is_some() as usize
    }
}

#[derive(Clone, Copy)]
struct Pixel {
    color: [u8; 3],
    rough: u8,
    normal: [u8; 3],
}

fn byte(v: f32) -> u8 {
    (255.0 * v.clamp(0., 1.) + 0.5) as u8
}

struct Surface<'a> {
    mesh: &'a TriMesh,
    side: u32,
    mat: &'a Material,
    slots: Slots,
    normal_scale: f32,
}
impl Surface<'_> {
    fn pixel(&self, hit: Hit) -> Pixel {
        let mut normal = [128, 128, 255];
        let m = self.mat;
        let mesh = self.mesh;
        if hit.empty() {
            return Pixel {
                color: m.base_color.map(linear_to_srgb_u8),
                rough: byte(m.roughness),
                normal,
            };
        }
        let ids = mesh.indices[hit.face as usize];
        let [a, b, c] = ids.map(|v| Vec3::from_array(mesh.positions[v as usize]));
        let (ab, ac) = (b - a, c - a);
        let (u, v) = (f64::from(hit.u), f64::from(hit.v));
        let pos = a + ab * u + ac * v;
        let frame = mesh.texture_space();
        let co = frame
            .map_or(pos, |f| f.transform_point(pos))
            .to_array()
            .map(|x| x as f32);
        let height = if let Some((strength, distance)) = self.slots.bump {
            // Match the tangent and handedness used by the image-map shader.
            // A half-texel derivative approximates the screen-space bump filter.
            let [uv0, uv1, uv2] = ids.map(|v| mesh.uvs[v as usize]);
            let d = |uv: [f64; 2], k: usize| (uv[k] - uv0[k]) * f64::from(self.side);
            let (ux, vx, uy, vy) = (d(uv1, 0), d(uv1, 1), d(uv2, 0), d(uv2, 1));
            let det = ux * vy - vx * uy;
            let dpdu = (ab * vy - ac * vx) / det;
            let dpdv = (ac * ux - ab * uy) / det;
            let [na, nb, nc] = ids.map(|v| Vec3::from_array(mesh.normals[v as usize]));
            let n = (na * (1. - u - v) + nb * u + nc * v).normalized();
            let t = (dpdu - n * n.dot(dpdu)).normalized();
            let mut b = n.cross(t);
            if b.dot(dpdv) < 0. {
                b = -b;
            }
            let eps = (0.5 * dpdu.length().min(dpdv.length())).max(1e-7);
            let offset = |axis: Vec3| {
                let step = frame.map_or(axis, |f| f.transform_vector(axis)) * eps;
                let delta = step.to_array();
                std::array::from_fn(|i| co[i] + delta[i] as f32)
            };
            let [hc, hx, hy] = heights(&m.procedural, [co, offset(t), offset(b)]);
            let slope = -distance / eps as f32;
            let (x, y) = (slope * (hx - hc), slope * (hy - hc));
            let w = strength / (1. + x * x + y * y).sqrt();
            // The glTF normal map points up the image in green. NeoBlender's
            // internal bitangent follows increasing v, hence the sign flip.
            let xyz = [
                x * w / self.normal_scale,
                -y * w / self.normal_scale,
                w + (1. - strength),
            ];
            let len = xyz.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            normal = xyz.map(|v| byte(0.5 + v * (0.5 / len)));
            hc
        } else {
            eval_height(&m.procedural, co)
        };
        let s = graph_from_fac(&m.procedural, m.base_color, m.roughness, height);
        Pixel {
            color: s.albedo.map(linear_to_srgb_u8),
            rough: byte(s.roughness),
            normal,
        }
    }
}

pub(super) fn bake(
    mesh: &TriMesh,
    side: u32,
    hits: &[Hit],
    m: &mut Material,
    images: &mut SceneImages,
    prefix: &str,
) -> Result<(), String> {
    let slots = Slots::for_material(m);
    let s = slots.bump.map_or(1., |(s, _)| (s / (1. - s).max(0.01)).clamp(0.05, 1.));
    let surface = Surface {
        mesh,
        side,
        mat: m,
        slots,
        normal_scale: s,
    };
    let pixels: Vec<_> = hits.par_iter().with_min_len(4096).map(|&h| surface.pixel(h)).collect();
    let mut register = |suffix: &str, srgb: bool, encode: fn(&Pixel) -> [u8; 4]| -> Result<ImageMap, String> {
        let path = format!("{prefix}-{suffix}.png");
        let mut data = Vec::with_capacity(4 * pixels.len());
        for p in &pixels {
            data.extend_from_slice(&encode(p));
        }
        images.insert(&path, side, side, data)?;
        Ok(ImageMap {
            path,
            transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            wrap_s: 33071,
            wrap_t: 33071,
            flip_y: false,
            srgb,
            channel: 0,
            uv_set: 0,
            nearest: false,
        })
    };
    let maps = m.maps.get_or_insert_with(Default::default);
    if slots.base {
        maps.base_color = Some(register("base", true, |p| [p.color[0], p.color[1], p.color[2], 255])?);
        m.base_color = [1.; 3];
    }
    if slots.rough {
        let orm = register("orm", false, |p| [255, p.rough, 255, 255])?;
        maps.roughness = Some(orm.clone());
        maps.metallic = Some(orm);
        m.roughness = 1.;
    }
    if slots.bump.is_some() {
        maps.normal = Some(register("normal", false, |p| {
            [p.normal[0], p.normal[1], p.normal[2], 255]
        })?);
        maps.normal_scale = [s, -s];
    }
    m.procedural = ProceduralTex::None;
    m.bump_strength = None;
    Ok(())
}
