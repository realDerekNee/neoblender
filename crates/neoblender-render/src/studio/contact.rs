//! Camera-independent ground contact for the Studio preview. Project
//! actual triangles toward the ground from the key light, attenuate with
//! height, then soften the footprint at several world-space scales.
use super::{materials::Bindings, Aabb, EvaluatedFrame, GroundShadows, LightKind, Material, PackedTri, Scene, Vec3};
use crate::bvh::Triangles;
use neoblender_ir::RayVisibility;

const SIDE: usize = 144;
const MAX_FACES: usize = 131_072;
const MAX_SAMPLES: usize = SIDE * SIDE * 48;

pub(crate) struct Contact {
    pub z: f64,
    receivers: Vec<bool>,
    shadow: Shadow,
}

enum Shadow {
    Empty,
    Map(Footprint),
    Bounds(GroundShadows),
}

impl Contact {
    pub(super) fn new(
        scene: &Scene,
        frame: &EvaluatedFrame,
        bounds: &Aabb,
        tris: &Triangles<'_>,
        materials: &[Material],
        bindings: &Bindings,
    ) -> Self {
        let mut z = if (-0.05..=0.15).contains(&bounds.min.z) {
            0.
        } else {
            bounds.min.z
        };
        let mut receivers = Vec::new();
        let mut floors = Vec::new();
        let mut placements = Vec::new();
        let mut next_bounds = crate::bvh::ordered_bounds(frame);
        let tolerance = (bounds.diagonal() * 1.0e-5).max(1.0e-6);
        // PackedTri object IDs follow visible objects with a mesh, including
        // meshes with no triangles. A rotated panel must not become a floor.
        for (id, obj) in &scene.objects {
            if !obj.visible || !scene.meshes.contains_key(&obj.mesh_id) {
                continue;
            }
            let index = receivers.len();
            receivers.push(false);
            let Some(b) = next_bounds(id).filter(|b| b.is_valid()) else {
                continue;
            };
            placements.push((index, b));
            if !obj.tags.iter().any(|s| s == "floor") && !matches!(id.as_str(), "ground" | "floor") {
                continue;
            }
            let d = b.size();
            if d.z <= d.x.min(d.y) * 0.1
                // A wall or decorative trim may extend a little below the slab.
                && b.max.z <= bounds.min.z + (bounds.size().z*0.035).max(d.z) + tolerance
                && b.max.x >= bounds.min.x
                && b.min.x <= bounds.max.x
                && b.max.y >= bounds.min.y
                && b.min.y <= bounds.max.y
            {
                // One global receiver height can only come from a solid
                // support. A transparent overlay must not take contact
                // away from the floor visible through it. Test the actual
                // upward faces with the same coverage rules as the rasterizer.
                if tris.object(index).any(|tri| {
                    tri.geo_n[2] > 0.99999
                        && (tri.v0[2] as f64 - b.max.z).abs() <= tolerance
                        && tri.e1[2].abs() as f64 <= tolerance
                        && tri.e2[2].abs() as f64 <= tolerance
                        && materials[tri.mat_idx as usize].transmission <= 0.1
                        && bindings.coverage(tri, materials).is_none()
                }) {
                    floors.push((index, b.max.z));
                }
            }
        }
        if let Some(top) = floors.iter().map(|(_, h)| *h).reduce(f64::max) {
            z = top;
            for (i, h) in floors {
                receivers[i] = (h - z).abs() <= tolerance;
            }
        } else {
            receivers.clear();
        }
        // The framing box excludes all tagged planes. Include vertical
        // panels in the footprint, and exclude even a very large receiver.
        let subject = if receivers.is_empty() {
            *bounds
        } else {
            placements
                .into_iter()
                .filter(|(idx, b)| !receivers[*idx] && b.max.z >= z - tolerance)
                .fold(Aabb::EMPTY, |a, (_, b)| a.merge(b))
        };
        let shadow = if tris.len() == 0 || scene.objects.is_empty() || !subject.is_valid() {
            Shadow::Empty
        } else if let Some(map) = Footprint::build(scene, &subject, tris, materials, bindings, z, &receivers) {
            Shadow::Map(map)
        } else {
            let casters = super::collect_shadow_casters(scene, frame, z, &receivers);
            Shadow::Bounds(GroundShadows::new(casters, &subject))
        };
        Self { z, receivers, shadow }
    }

    #[inline]
    pub(super) fn receives(&self, tri: &PackedTri) -> bool {
        !self.receivers.is_empty() && self.receivers[tri.obj_idx as usize] && tri.geo_n[2] > 0.999
    }

    #[inline]
    pub(super) fn factor(&self, x: f32, y: f32) -> f32 {
        match &self.shadow {
            Shadow::Empty => 1.,
            Shadow::Map(m) => m.factor(x, y),
            Shadow::Bounds(b) => b.factor(x, y),
        }
    }
}

// Keep the fallback direction fixed in world coordinates when moving
// the camera. Limit very long grazing shadows in the contact pass.
fn slope(scene: &Scene, center: Vec3) -> [f32; 2] {
    for light in scene.lights.iter().filter(|l| l.energy > 0.).take(4) {
        if !scene.visibility(&light.id).shadow {
            continue;
        }
        let to_light = match light.kind {
            LightKind::Sun { direction, .. } => -Vec3::from_array(direction),
            LightKind::Point { position, .. } => Vec3::from_array(position) - center,
            LightKind::Spot { position, target, .. } | LightKind::Area { position, target, .. } => {
                Vec3::from_array(position) - Vec3::from_array(target)
            }
        };
        if to_light.z > 1.0e-6 {
            let f = 0.84 / to_light.z.max(to_light.length() * 0.91);
            return [(-to_light.x * f) as f32, (-to_light.y * f) as f32];
        }
    }
    [0.36, 0.25]
}

struct Footprint {
    origin: [f32; 2],
    scale: f32,
    pixels: Vec<f32>,
}

impl Footprint {
    fn build(
        scene: &Scene,
        bounds: &Aabb,
        tris: &Triangles<'_>,
        materials: &[Material],
        bindings: &Bindings,
        z: f64,
        receivers: &[bool],
    ) -> Option<Self> {
        if tris.len() > MAX_FACES {
            return None;
        }
        let center = bounds.center();
        let d = bounds.size();
        let slope = slope(scene, center);
        let span = (d.x as f32 + slope[0].abs() * d.z as f32)
            .max(d.y as f32 + slope[1].abs() * d.z as f32)
            .max(d.z as f32 * 0.4)
            .max(1.0e-5);
        let scale = (SIDE - 24) as f32 / span;
        let h = (center.z - z) as f32;
        let origin = [center.x as f32 + slope[0] * h, center.y as f32 + slope[1] * h];
        let mut mask = vec![0u16; SIDE * SIDE];
        let mut budget = MAX_SAMPLES;
        for tri in tris.iter() {
            if !receivers.is_empty() && receivers[tri.obj_idx as usize] {
                continue;
            }
            let m = &materials[tri.mat_idx as usize];
            if m.ray_hidden & RayVisibility::SHADOW != 0 {
                continue;
            }
            let weight = 1. - 0.77 * m.transmission.clamp(0., 1.);
            let base = tri.v0;
            let h0 = base[2] - z as f32;
            let hz = tri.e1[2];
            let vz = tri.e2[2];
            let x0 = (base[0] + slope[0] * h0 - origin[0]) * scale + (SIDE as f32 - 1.) * 0.5;
            let y0 = (base[1] + slope[1] * h0 - origin[1]) * scale + (SIDE as f32 - 1.) * 0.5;
            let ux = (tri.e1[0] + slope[0] * hz) * scale;
            let uy = (tri.e1[1] + slope[1] * hz) * scale;
            let vx = (tri.e2[0] + slope[0] * vz) * scale;
            let vy = (tri.e2[1] + slope[1] * vz) * scale;
            let det = ux * vy - uy * vx;
            if det.abs() < 1.0e-7 {
                continue;
            }
            let left = (x0 + ux.min(vx).min(0.)).ceil() as usize;
            let right = ((x0 + ux.max(vx).max(0.)).floor() as i32).min(SIDE as i32 - 1);
            let bottom = (y0 + uy.min(vy).min(0.)).ceil() as usize;
            let top = ((y0 + uy.max(vy).max(0.)).floor() as i32).min(SIDE as i32 - 1);
            if left as i64 > right as i64 || bottom as i64 > top as i64 || left >= SIDE || bottom >= SIDE {
                continue;
            }
            budget = budget.checked_sub((right as usize - left + 1) * (top as usize - bottom + 1))?;
            let inv = det.recip();
            let coverage = if bindings.alpha {
                bindings.coverage(tri, materials)
            } else {
                None
            };
            for y in bottom..=top as usize {
                let dy = y as f32 - y0;
                for x in left..=right as usize {
                    let dx = x as f32 - x0;
                    let u = (dx * vy - dy * vx) * inv;
                    let v = (dy * ux - dx * uy) * inv;
                    let w = 1. - u - v;
                    if u.min(v).min(w) < -1.0e-5 {
                        continue;
                    }
                    let height = (h0 + u * hz + v * vz) / span;
                    if height < -1.0e-5 {
                        continue;
                    }
                    let alpha = coverage.as_ref().map_or(1., |c| c.opacity([w, u, v]));
                    let strength = alpha * weight / (1. + height.max(0.) * 5.5);
                    let cell = &mut mask[y * SIDE + x];
                    *cell = (*cell).max((strength * 4095.) as u16);
                }
            }
        }
        Some(Self {
            origin,
            scale,
            pixels: soften(mask),
        })
    }

    #[inline]
    fn factor(&self, x: f32, y: f32) -> f32 {
        let x = (x - self.origin[0]) * self.scale + (SIDE as f32 - 1.) * 0.5;
        let y = (y - self.origin[1]) * self.scale + (SIDE as f32 - 1.) * 0.5;
        if !(x >= 0. && x < (SIDE - 1) as f32 && y >= 0. && y < (SIDE - 1) as f32) {
            return 1.;
        }
        let (i, j) = (x as usize, y as usize);
        let (u, v) = (x - i as f32, y - j as f32);
        let p = &self.pixels[j * SIDE + i..];
        let a = p[0] + u * (p[1] - p[0]);
        let b = p[SIDE] + u * (p[SIDE + 1] - p[SIDE]);
        1. - (a + v * (b - a))
    }
}

// A summed-area table avoids repeated kernel walks. With 12-bit coverage
// even a fully covered image fits in i32, with exact cancellation.
fn soften(mask: Vec<u16>) -> Vec<f32> {
    const STRIDE: usize = SIDE + 1;
    let mut sums = vec![0i32; STRIDE * STRIDE];
    for y in 0..SIDE {
        let mut row = 0;
        for x in 0..SIDE {
            row += mask[y * SIDE + x] as i32;
            sums[(y + 1) * STRIDE + x + 1] = row + sums[y * STRIDE + x + 1];
        }
    }
    let mut out = vec![0.; SIDE * SIDE];
    for y in 1..SIDE - 1 {
        for x in 1..SIDE - 1 {
            let sample = |r: usize| {
                let x0 = x.saturating_sub(r);
                let y0 = y.saturating_sub(r);
                let x1 = (x + r + 1).min(SIDE);
                let y1 = (y + r + 1).min(SIDE);
                (sums[y1 * STRIDE + x1] - sums[y1 * STRIDE + x0] - sums[y0 * STRIDE + x1] + sums[y0 * STRIDE + x0])
                    as f32
                    / (4095. * ((2 * r + 1) * (2 * r + 1)) as f32)
            };
            out[y * SIDE + x] = 0.28 * sample(1) + 0.30 * sample(3) + 0.19 * sample(8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::{flatten_scene_tris, resolve_scene_aabb};
    use neoblender_dsl::SceneSession;
    use neoblender_kernel::evaluate_frame;

    fn shadow(code: &str) -> Contact {
        let mut session = SceneSession::new();
        session
            .eval_script(
                &format!(
                    "floor=plane(18,18)\n{code}\nlight_area(\"key\",pos=(0,0,4),target=(0,0,0),size=(1,1),energy=80)"
                ),
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let frame = evaluate_frame(scene, 0.);
        let (tris, materials, _) = flatten_scene_tris(scene, &frame);
        let bounds = resolve_scene_aabb(scene, &frame);
        Contact::new(
            scene,
            &frame,
            &bounds,
            &Triangles::borrowed(&tris),
            &materials,
            &Bindings::load(scene, &materials),
        )
    }

    #[test]
    fn instances_and_arrays_have_the_same_separate_footprints() {
        let array = shadow("body=cube(.5) | ground() | move(-1,0,0) | array(3,offset=(1,0,0))");
        let copies = shadow("inst(cube(.5),at=[(-1,0,0),(0,0,0),(1,0,0)])");
        for i in -150..=150 {
            let x = i as f32 * 0.01;
            assert_eq!(copies.factor(x, 0.), array.factor(x, 0.));
        }
        for x in [-1., 0., 1.] {
            assert!(array.factor(x, 0.) < 0.4);
        }
        for x in [-0.5, 0.5] {
            assert_eq!(array.factor(x, 0.), 1.);
        }
        let washer = shadow("ring = revolve([(.7,0),(1,0),(1,.2),(.7,.2)],closed=true)");
        assert_eq!(washer.factor(0., 0.), 1.);
        assert!(washer.factor(0.85, 0.) < 0.5);
    }

    #[test]
    fn support_height_and_shadow_visibility_control_contact() {
        let touching = shadow("body=cube(1) | ground()");
        let floating = shadow("body=cube(1) | ground() | move(0,0,1)");
        let disabled = shadow("body=cube(1) | ground()\nray_visibility(\"body\", shadow=false)");
        let empty = shadow("");
        assert_eq!(floating.z, 0.);
        assert!(touching.factor(0., 0.) < floating.factor(0., 0.));
        assert!(floating.factor(0., 0.) < 1.);
        assert_eq!(disabled.factor(0., 0.), 1.);
        assert_eq!(empty.factor(0., 0.), 1.);
        let below = shadow("wall=box(4,.2,5) | move(0,2,2.44)\nbody=cube(1) | ground()");
        assert!(below.receivers[1]);
        let tilted = shadow("panel=plane(5,5) | rot(1,0,0) | move(0,0,.09)\nbody=cube(1) | ground()");
        assert!(tilted.receivers[1] && !tilted.receivers[2]);
    }

    #[test]
    fn transparent_overlay_cannot_steal_contact_from_the_opaque_floor() {
        // shadow() adds floor at z=0. The second plane also has the
        // floor tag and is just high enough to win a height-only test.
        let setup = |alpha| {
            shadow(&format!(
                r#"
body=cube(1) | ground()
overlay=plane(1,1) | move(0,0,.02) | mat("matte_white",alpha={alpha})
"#
            ))
        };
        let hidden = setup(0.);
        assert_eq!(hidden.z, 0.);
        assert_eq!(hidden.receivers, [false, true, false]);
        assert!(hidden.factor(0., 0.) < 0.4);
        let solid = setup(1.);
        assert!((solid.z - 0.02).abs() < 1e-6);
        assert_eq!(solid.receivers, [false, false, true]);
    }

    #[test]
    fn a_tagged_panel_is_a_caster_when_turned_upright() {
        let panel = shadow("wall=plane(2,1) | rot(90,0,0) | ground()");
        assert!(panel.receivers[0] && !panel.receivers[1]);
        assert!(panel.factor(0., 0.) < 1.);
    }

    #[test]
    fn contact_respects_mapped_alpha_and_uv1() {
        use neoblender_ir::{ImageMap, MaterialMaps};
        let mut scene = Scene::default();
        scene
            .images
            .insert("holes", 2, 1, vec![255, 0, 0, 255, 255, 255, 255, 255])
            .unwrap();
        let map = ImageMap {
            path: "holes".into(),
            srgb: false,
            nearest: true,
            flip_y: false,
            uv_set: 1,
            channel: 1,
            wrap_s: 33071,
            wrap_t: 33071,
            transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        };
        let mat = Material {
            maps: Some(MaterialMaps {
                alpha: Some(map),
                alpha_test: 0.5,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mats = [mat];
        let bindings = Bindings::load(&scene, &mats);
        let bounds = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(1., 1., 0.),
        };
        let mut tri = PackedTri {
            v0: [0.; 3],
            e1: [1., 0., 0.],
            e2: [0., 1., 0.],
            extra_uv: [[0.25, 0.5]; 3],
            ..Default::default()
        };
        let factor = |tri| {
            Footprint::build(&scene, &bounds, &Triangles::borrowed(&[tri]), &mats, &bindings, 0., &[])
                .unwrap()
                .factor(0.25, 0.25)
        };
        assert_eq!(factor(tri), 1.);
        tri.extra_uv = [[0.75, 0.5]; 3];
        assert!(factor(tri) < 0.4);
    }
}
