//! Lighting by role and by effect: the DSL's `light_rig(...)` and `light_*(..., highlight= | direct= | shadow=)`.
//!
//! The design follows the "Light Rig" and "Place Light" tools of angelo (call-me-sensei-app/angelo, a Blender fork
//! with an agent, GPL-3.0-or-later): role lights placed around the subject as the camera sees it, power in
//! photographic stops from a target irradiance, size from angular softness; and single lights placed by what they
//! do. Only the design, including the role table values, was taken from angelo's public design description; no
//! angelo source code was read or copied. This implementation is NeoBlender's own.
//!
//! Both resolve against the finished scene (subject boxes and the camera pose at the timeline's start frame,
//! auto-framing included) into ordinary [`Light`]s, so exporters and render backends see plain lights.
//!
//! Light units follow Cycles, as NeoBlender's path tracer does (`neoblender-render` `build_lights`):
//! * area light of power `P` (W): a one-sided Lambertian rectangle (it emits toward its target only) of radiance
//!   `P / (π A)`; on its axis at distance `d`, on a surface facing it, `E = P / (π d²)` (W/m²) while it is small
//!   against `d`. Power is computed with the exact on-axis rectangle formula ([`area_axis_factor`]): a rig's 30° key
//!   gets 9% more than the small-light formula, its 50° fill 29%, its 60° top 44%.
//! * point and spot light of power `P`: intensity `P / (4π)` (W/sr) in every direction (a spot's cone only masks
//!   it); `E = P / (4π d²)`
//! * sun of strength `S`: the irradiance itself, `E = S` (Blender's Sun at strength 3 gives 3 W/m²)
//!
//! A colored light's power is divided by the luminance of its color, so the luminance of the irradiance stays the
//! requested value.

use crate::bvh::{MeshBvh, RayHit};
use crate::kinematics::{camera_pose, framing_box};
use crate::measure::world_mesh;
use neoblender_ir::{Aabb, EvaluatedFrame, Light, LightKind, Ray, Scene, TriMesh, Vec3};
use std::f64::consts::PI;

/// A light's job in a [`LightRigSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RigRole {
    Key,
    Fill,
    Rim,
    Back,
    Top,
}

/// Where a role sits and how strong and soft it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoleGeometry {
    /// Degrees around the subject from the camera's side (0 = between subject and camera), toward the role's side.
    pub azimuth_deg: f64,
    /// Degrees above the horizontal plane through the subject's center.
    pub elevation_deg: f64,
    /// Photographic stops relative to the key (irradiance x 2^stops).
    pub stops: f64,
    /// Angular size seen from the subject's center: sets an area light's side, a point light's radius, a sun's angle.
    pub angular_size_deg: f64,
}

impl RigRole {
    /// Every role, in rig order (light order in the scene).
    pub const ALL: [RigRole; 5] = [RigRole::Key, RigRole::Fill, RigRole::Rim, RigRole::Back, RigRole::Top];

    pub fn name(self) -> &'static str {
        match self {
            RigRole::Key => "key",
            RigRole::Fill => "fill",
            RigRole::Rim => "rim",
            RigRole::Back => "back",
            RigRole::Top => "top",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|r| r.name() == s.trim().to_ascii_lowercase())
    }

    /// The role table (angelo's Light Rig values).
    pub fn geometry(self) -> RoleGeometry {
        let (azimuth_deg, elevation_deg, stops, angular_size_deg) = match self {
            RigRole::Key => (40.0, 35.0, 0.0, 30.0),
            RigRole::Fill => (55.0, 10.0, -1.5, 50.0),
            RigRole::Rim => (145.0, 25.0, 0.5, 15.0),
            RigRole::Back => (180.0, 50.0, 0.0, 20.0),
            RigRole::Top => (0.0, 85.0, -1.0, 60.0),
        };
        RoleGeometry {
            azimuth_deg,
            elevation_deg,
            stops,
            angular_size_deg,
        }
    }

    /// +1 on the key's side, -1 on the opposite side (fill and rim).
    fn side_sign(self) -> f64 {
        match self {
            RigRole::Fill | RigRole::Rim => -1.0,
            RigRole::Key | RigRole::Back | RigRole::Top => 1.0,
        }
    }
}

/// The kind of light a rig is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigLightType {
    Area,
    Spot,
    Point,
    Sun,
}

impl RigLightType {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "area" => RigLightType::Area,
            "spot" => RigLightType::Spot,
            "point" => RigLightType::Point,
            "sun" => RigLightType::Sun,
            _ => return None,
        })
    }
}

/// Spot cone blend of rig spots (Blender `spot_blend`).
pub const RIG_SPOT_BLEND: f64 = 0.25;

/// A role-based light rig, resolved by [`resolve_light_rig`].
#[derive(Debug, Clone, PartialEq)]
pub struct LightRigSpec {
    /// Light ids are `<id>_<role>` (`rig_key`, `rig_fill`, ...).
    pub id: String,
    /// Objects lit; empty = every visible object except floors and backdrops (as `cam(frame="all")`).
    pub subject: Vec<String>,
    pub roles: Vec<RigRole>,
    /// Key on the camera's right (`true`, default) or left; fill and rim go to the other side.
    pub key_right: bool,
    pub light_type: RigLightType,
    /// Key irradiance at the subject's center in W/m² (luminance for colored light).
    pub key_irradiance: f64,
    /// Color temperature in Kelvin (`None`: white).
    pub temperature_k: Option<f64>,
    /// Camera seen from (`None`: the active camera).
    pub camera: Option<String>,
    /// Light distance in subject bounding radii (half the box diagonal).
    pub distance: f64,
}

impl LightRigSpec {
    pub fn light_id(&self, role: RigRole) -> String {
        format!("{}_{}", self.id, role.name())
    }
}

/// Linear Rec.709 color of a black body at `kelvin`, scaled so its largest channel is 1: Planck's law integrated
/// against the CIE 1931 2° observer (Wyman, Sloan & Shirley 2013 analytic fit), 380-780 nm.
pub fn blackbody_rgb(kelvin: f64) -> [f32; 3] {
    let lobe = |x: f64, mu: f64, s1: f64, s2: f64| {
        let t = (x - mu) / if x < mu { s1 } else { s2 };
        (-0.5 * t * t).exp()
    };
    let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
    let t = kelvin.clamp(800.0, 40_000.0);
    for i in 0..=80 {
        let nm = 380.0 + 5.0 * i as f64;
        let m = nm * 1e-9;
        let planck = 1.0 / (m.powi(5) * ((1.438_776_877e-2 / (m * t)).exp() - 1.0));
        let xb = 1.056 * lobe(nm, 599.8, 37.9, 31.0) + 0.362 * lobe(nm, 442.0, 16.0, 26.7)
            - 0.065 * lobe(nm, 501.1, 20.4, 26.2);
        let yb = 0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1);
        let zb = 1.217 * lobe(nm, 437.0, 11.8, 36.0) + 0.681 * lobe(nm, 459.0, 26.0, 13.8);
        cx += planck * xb;
        cy += planck * yb;
        cz += planck * zb;
    }
    let rgb = [
        3.240_454_2 * cx - 1.537_138_5 * cy - 0.498_531_4 * cz,
        -0.969_266_0 * cx + 1.876_010_8 * cy + 0.041_556_0 * cz,
        0.055_643_4 * cx - 0.204_025_9 * cy + 1.057_225_2 * cz,
    ]
    .map(|c: f64| c.max(0.0));
    let m = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-30);
    rgb.map(|c| (c / m) as f32)
}

/// Rec.709 luminance of a linear color.
pub fn luminance(c: [f32; 3]) -> f64 {
    0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64
}

/// `E / L` on the axis of a Lambertian `w` x `h` rectangle of radiance `L`, at distance `d` on a surface facing it
/// (the rectangle's view factor x π, from four corner rectangles); tends to `w h / d²` for a small rectangle. Sides
/// are clamped to 1e-4 like the renderer's.
pub fn area_axis_factor(w: f64, h: f64, d: f64) -> f64 {
    let (x, y) = (w.max(1e-4) * 0.5, h.max(1e-4) * 0.5);
    let (rx, ry) = ((x * x + d * d).sqrt(), (y * y + d * d).sqrt());
    2.0 * (x / rx * (y / rx).atan() + y / ry * (x / ry).atan())
}

/// Power in W (sun: strength in W/m²) of a light of `kind` that gives irradiance `e` (W/m²) at distance `d` on its
/// axis, on a surface facing it.
pub fn power_for_irradiance(kind: &LightKind, e: f64, d: f64) -> f64 {
    match kind {
        LightKind::Area { size, .. } => {
            let (w, h) = (size[0].max(1e-4), size[1].max(1e-4));
            e * PI * w * h / area_axis_factor(w, h, d)
        }
        LightKind::Point { .. } | LightKind::Spot { .. } => e * 4.0 * PI * d * d,
        LightKind::Sun { .. } => e,
    }
}

/// On-axis irradiance (W/m²) at distance `d` of a light of `kind` and power `p` (inverse of [`power_for_irradiance`]).
pub fn irradiance_from_power(kind: &LightKind, p: f64, d: f64) -> f64 {
    match kind {
        LightKind::Area { size, .. } => {
            let (w, h) = (size[0].max(1e-4), size[1].max(1e-4));
            p / (PI * w * h) * area_axis_factor(w, h, d)
        }
        LightKind::Point { .. } | LightKind::Spot { .. } => p / (4.0 * PI * d * d),
        LightKind::Sun { .. } => p,
    }
}

fn unknown_object(scene: &Scene, id: &str) -> String {
    let mut names: Vec<&str> = scene.objects.keys().map(|s| s.as_str()).take(12).collect();
    if scene.objects.len() > names.len() {
        names.push("…");
    }
    format!("no object '{id}' (objects: {})", names.join(", "))
}

/// World box of a visible object at the frame, or a clear error.
fn object_box(scene: &Scene, ev: &EvaluatedFrame, id: &str) -> Result<Aabb, String> {
    if !scene.objects.contains_key(id) {
        return Err(unknown_object(scene, id));
    }
    ev.object_aabb
        .get(id)
        .copied()
        .ok_or_else(|| format!("object '{id}' is hidden or empty"))
}

fn camera_eye(scene: &Scene, ev: &EvaluatedFrame, cam: Option<&str>) -> Result<(Vec3, Vec3, Vec3), String> {
    if scene.cameras.is_empty() {
        return Err("no camera: add cam(...) (anywhere in the script; lights resolve after it)".into());
    }
    camera_pose(scene, ev, cam).ok_or_else(|| {
        let ids: Vec<&str> = scene.cameras.iter().map(|c| c.id.as_str()).collect();
        format!("no camera '{}' (cameras: {})", cam.unwrap_or(""), ids.join(", "))
    })
}

/// Horizontal unit vectors of the camera's view of `center`: `toward` (azimuth 0, from the subject toward the
/// camera) and `right` (the camera's right). A camera straight above or below uses the bottom of its frame (`-up`)
/// as its side, then world front (-Y).
pub fn camera_side_frame(center: Vec3, eye: Vec3, up: Vec3) -> (Vec3, Vec3) {
    let horizontal = |v: Vec3| Vec3::new(v.x, v.y, 0.0);
    let v = eye - center;
    let mut toward = horizontal(v);
    if toward.length() <= 1e-9 * v.length().max(1e-12) {
        toward = horizontal(-up);
    }
    if toward.length() <= 1e-9 {
        toward = Vec3::new(0.0, -1.0, 0.0);
    }
    let toward = toward.normalized();
    (toward, Vec3::Z.cross(toward))
}

/// Unit direction from the subject toward a light at `azimuth_deg` (positive toward `right`) and `elevation_deg`.
pub fn rig_direction(toward: Vec3, right: Vec3, azimuth_deg: f64, elevation_deg: f64) -> Vec3 {
    let (az, el) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    ((toward * az.cos() + right * az.sin()) * el.cos() + Vec3::Z * el.sin()).normalized()
}

/// The rig's lights (one per role, ids `<id>_<role>`), placed around the subject as the camera sees it at `ev`.
pub fn resolve_light_rig(scene: &Scene, ev: &EvaluatedFrame, spec: &LightRigSpec) -> Result<Vec<Light>, String> {
    let mut subject = Aabb::EMPTY;
    for id in &spec.subject {
        subject = subject.merge(&object_box(scene, ev, id)?);
    }
    if spec.subject.is_empty() {
        subject = framing_box(scene, &ev.object_aabb, ev.scene_aabb, &[]);
    }
    if !subject.is_valid() {
        return Err("nothing visible to light (subject \"all\" with no visible objects)".into());
    }
    let radius = subject.diagonal() * 0.5;
    if !(radius > 1e-9) {
        return Err("the subject has no size (a single point)".into());
    }
    let center = subject.center();
    let (eye, _, up) = camera_eye(scene, ev, spec.camera.as_deref())?;
    let (toward, right) = camera_side_frame(center, eye, up);
    let d = spec.distance * radius;
    let key_sign = if spec.key_right { 1.0 } else { -1.0 };
    let color = spec.temperature_k.map(blackbody_rgb).unwrap_or([1.0; 3]);
    let lum = luminance(color).max(1e-6);
    let mut lights = Vec::with_capacity(spec.roles.len());
    for &role in &spec.roles {
        let g = role.geometry();
        let dir = rig_direction(
            toward,
            right,
            g.azimuth_deg * key_sign * role.side_sign(),
            g.elevation_deg,
        );
        let position = (center + dir * d).to_array();
        let target = center.to_array();
        let half = (g.angular_size_deg * 0.5).to_radians();
        let kind = match spec.light_type {
            RigLightType::Area => {
                let side = 2.0 * d * half.tan();
                LightKind::Area {
                    position,
                    target,
                    size: [side, side],
                }
            }
            RigLightType::Point => LightKind::Point {
                position,
                radius: d * half.tan(),
            },
            RigLightType::Spot => {
                // Fully lit (inside the blend) out to the subject's bounding sphere.
                let cos_sphere = (1.0 - (1.0 / spec.distance).powi(2)).max(0.0).sqrt();
                let cos_half = ((cos_sphere - RIG_SPOT_BLEND) / (1.0 - RIG_SPOT_BLEND)).clamp(-1.0, 1.0);
                LightKind::Spot {
                    position,
                    target,
                    spot_deg: (2.0 * cos_half.acos().to_degrees()).clamp(1.0, 180.0),
                    blend: RIG_SPOT_BLEND,
                }
            }
            RigLightType::Sun => LightKind::Sun {
                direction: (-dir).to_array(),
                angle_deg: g.angular_size_deg,
            },
        };
        let e = spec.key_irradiance * 2f64.powf(g.stops) / lum;
        lights.push(Light {
            id: spec.light_id(role),
            energy: power_for_irradiance(&kind, e, d) as f32,
            kind,
            color,
        });
    }
    Ok(lights)
}

/// What a single light is placed for.
#[derive(Debug, Clone, PartialEq)]
pub enum EffectTarget {
    /// The point where the camera's ray toward the object's box center meets the object.
    Object(String),
    /// A world point: for highlight / direct, the first surface the camera sees in its direction (the point as it
    /// appears in the picture; a point slightly off the surface is fine); for a shadow, the point itself.
    Point([f64; 3]),
}

#[derive(Debug, Clone, PartialEq)]
pub enum LightEffect {
    /// The light sits on the camera ray mirrored about the surface normal: its specular highlight lands on the point.
    Highlight(EffectTarget),
    /// The light sits on the surface normal, facing the point.
    Direct(EffectTarget),
    /// The light sits on the line from the point through the caster's center, beyond the caster.
    Shadow { at: EffectTarget, caster: EffectTarget },
}

/// Placement of one light by its effect, resolved by [`place_by_effect`].
#[derive(Debug, Clone, PartialEq)]
pub struct EffectPlacement {
    pub effect: LightEffect,
    /// Distance from the point to the light. Default: the camera's distance to the point (highlight / direct);
    /// three times the caster's distance, and at least two caster radii beyond it (shadow).
    pub distance: Option<f64>,
    /// Irradiance at the point in W/m²: sets the power from the distance (inverse square) instead of `energy=`.
    pub irradiance: Option<f64>,
    /// Camera seen from (`None`: the active camera).
    pub camera: Option<String>,
}

/// A resolved placement: where the light goes and what it aims at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub position: Vec3,
    /// The point lit (the light's aim).
    pub target: Vec3,
    /// Surface point the placement was computed from and its normal (facing the camera); shadows: the point, no
    /// normal.
    pub normal: Option<Vec3>,
}

/// A camera-ray hit with the surface's shading normal turned toward the camera.
#[derive(Debug, Clone)]
pub struct SurfaceHit {
    pub object: String,
    pub point: Vec3,
    pub normal: Vec3,
}

fn tri_points(m: &TriMesh, t: usize) -> [Vec3; 3] {
    m.indices[t].map(|i| Vec3::from_array(m.positions[i as usize]))
}

fn face_normal(m: &TriMesh, t: usize) -> Vec3 {
    let [a, b, c] = tri_points(m, t);
    (b - a).cross(c - a).normalized()
}

fn corner_angle(m: &TriMesh, t: usize, vi: u32) -> f64 {
    let tri = m.indices[t];
    let k = tri.iter().position(|&x| x == vi).unwrap_or(0);
    let p = Vec3::from_array(m.positions[vi as usize]);
    let a = Vec3::from_array(m.positions[tri[(k + 1) % 3] as usize]) - p;
    let b = Vec3::from_array(m.positions[tri[(k + 2) % 3] as usize]) - p;
    let l = a.length() * b.length();
    if l <= 0.0 {
        0.0
    } else {
        (a.dot(b) / l).clamp(-1.0, 1.0).acos()
    }
}

/// Shading normal at barycentrics `(u, v)` of triangle `t`, as the renderer (and Blender) shade it: each corner takes
/// the corner-angle-weighted face normals of its smooth fan; edges sharper than `smooth_angle_deg` and non-manifold
/// edges split fans (`<= 0`: flat, `>= 179.9`: all smooth).
pub fn shading_normal(m: &TriMesh, t: usize, u: f64, v: f64) -> Vec3 {
    let g = face_normal(m, t);
    let sa = m.smooth_angle_deg;
    if sa <= 0.0 || g == Vec3::ZERO {
        return g;
    }
    let all_smooth = sa >= 179.9;
    let cos_sharp = sa.clamp(0.0, 180.0).to_radians().cos();
    let mut n = Vec3::ZERO;
    for (k, &vi) in m.indices[t].iter().enumerate() {
        let incident: Vec<usize> = (0..m.indices.len())
            .filter(|&i| m.indices[i].contains(&vi) && face_normal(m, i) != Vec3::ZERO)
            .collect();
        let others = |i: usize| {
            let tri = m.indices[i];
            let p = tri.iter().position(|&x| x == vi).unwrap_or(0);
            [tri[(p + 1) % 3], tri[(p + 2) % 3]]
        };
        let mut fan = vec![t];
        let mut q = 0;
        while q < fan.len() {
            let a = fan[q];
            q += 1;
            for x in others(a) {
                let sharing: Vec<usize> = incident.iter().copied().filter(|&b| others(b).contains(&x)).collect();
                if sharing.len() != 2 {
                    continue;
                }
                let b = if sharing[0] == a { sharing[1] } else { sharing[0] };
                if !fan.contains(&b) && (all_smooth || face_normal(m, a).dot(face_normal(m, b)) >= cos_sharp) {
                    fan.push(b);
                }
            }
        }
        let acc = fan
            .iter()
            .fold(Vec3::ZERO, |acc, &b| acc + face_normal(m, b) * corner_angle(m, b, vi));
        let corner = if acc.length() > 1e-12 { acc.normalized() } else { g };
        n += corner * [1.0 - u - v, u, v][k];
    }
    if n.length() > 1e-12 {
        n.normalized()
    } else {
        g
    }
}

/// First hit of `ray` on `m`. A ray through a shared vertex or edge can slip between its triangles in floating
/// point (a camera on a sphere's axis aims right at a vertex), so a miss is retried with the direction tilted by
/// 1e-7 rad four ways (moving the hit by 1e-7 of its distance).
fn hit_mesh(m: &TriMesh, ray: &Ray, t_max: f64) -> Option<(RayHit, Ray)> {
    let bvh = MeshBvh::build(m);
    if let Some(h) = bvh.raycast(m, ray, 0.0, t_max) {
        return Some((h, *ray));
    }
    let d = ray.dir;
    let a = if d.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let a = d.cross(a).normalized();
    let b = d.cross(a);
    [a, -a, b, -b].into_iter().find_map(|tilt| {
        let r = Ray::new(ray.origin, d + tilt * 1e-7);
        bvh.raycast(m, &r, 0.0, t_max).map(|h| (h, r))
    })
}

/// Turns a hit into a [`SurfaceHit`] facing the ray's origin (a surface seen from behind uses its seen side).
fn surface_hit(object: &str, m: &TriMesh, h: &RayHit, ray: &Ray) -> SurfaceHit {
    let mut n = shading_normal(m, h.tri_idx, h.u, h.v);
    if h.normal.dot(ray.dir) > 0.0 {
        n = -n;
    }
    if n.dot(ray.dir) >= 0.0 {
        n = if h.normal.dot(ray.dir) > 0.0 {
            -h.normal
        } else {
            h.normal
        };
    }
    SurfaceHit {
        object: object.to_string(),
        point: h.point,
        normal: n,
    }
}

fn fmt_point(p: Vec3) -> String {
    format!("({:.4}, {:.4}, {:.4})", p.x, p.y, p.z)
}

/// First surface of any visible object along `ray` before `t_max`.
fn first_hit(scene: &Scene, ev: &EvaluatedFrame, ray: &Ray, t_max: f64) -> Result<Option<SurfaceHit>, String> {
    let mut candidates: Vec<(f64, &str)> = scene
        .objects
        .values()
        .filter(|o| o.visible && scene.meshes.contains_key(&o.mesh_id))
        .filter_map(|o| {
            let bb = ev.object_aabb.get(&o.id)?;
            bb.intersect_ray(ray, 0.0, t_max).map(|t| (t, o.id.as_str()))
        })
        .collect();
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(y.1)));
    let mut best: Option<SurfaceHit> = None;
    let mut t_max = t_max;
    for (t_enter, id) in candidates {
        if t_enter > t_max {
            break;
        }
        let m = world_mesh(scene, ev, id)?;
        if let Some((h, r)) = hit_mesh(&m, ray, t_max) {
            t_max = h.t;
            best = Some(surface_hit(id, &m, &h, &r));
        }
    }
    Ok(best)
}

/// The surface point for a highlight / direct placement, seen from `eye`.
pub fn camera_surface_point(
    scene: &Scene,
    ev: &EvaluatedFrame,
    eye: Vec3,
    at: &EffectTarget,
) -> Result<SurfaceHit, String> {
    match at {
        EffectTarget::Object(id) => {
            let center = object_box(scene, ev, id)?.center();
            if (center - eye).length() <= 1e-12 {
                return Err(format!("the camera sits at the center of '{id}'"));
            }
            let ray = Ray::new(eye, center - eye);
            let m = world_mesh(scene, ev, id).map_err(|e| e.trim_start_matches("measure: ").to_string())?;
            let (h, r) = hit_mesh(&m, &ray, f64::INFINITY).ok_or_else(|| {
                format!(
                    "the camera's ray toward the center of '{id}' misses it (hollow or ring-shaped?); give a point (x,y,z) on its surface instead"
                )
            })?;
            Ok(surface_hit(id, &m, &h, &r))
        }
        EffectTarget::Point(p) => {
            let p = Vec3::from_array(*p);
            let to = p - eye;
            if to.length() <= 1e-12 {
                return Err("the point is the camera's position".into());
            }
            first_hit(scene, ev, &Ray::new(eye, to), f64::INFINITY)?
                .ok_or_else(|| format!("the camera sees no surface toward {}", fmt_point(p)))
        }
    }
}

/// Where a light goes to produce `placement.effect`, seen from the placement's camera at `ev`.
pub fn place_by_effect(scene: &Scene, ev: &EvaluatedFrame, placement: &EffectPlacement) -> Result<Placed, String> {
    if let Some(d) = placement.distance {
        if !(d > 0.0) || !d.is_finite() {
            return Err(format!("dist must be a positive distance (got {d})"));
        }
    }
    let (eye, _, _) = camera_eye(scene, ev, placement.camera.as_deref())?;
    match &placement.effect {
        LightEffect::Highlight(at) | LightEffect::Direct(at) => {
            let hit = camera_surface_point(scene, ev, eye, at)?;
            let view = (eye - hit.point).normalized();
            let dir = match placement.effect {
                // Mirror the view direction about the normal: R = 2 (N.V) N - V.
                LightEffect::Highlight(_) => hit.normal * (2.0 * hit.normal.dot(view)) - view,
                _ => hit.normal,
            };
            let d = placement.distance.unwrap_or_else(|| (eye - hit.point).length());
            let dir = dir.normalized();
            let position = hit.point + dir * d;
            // The light must reach the point: e.g. a highlight low on a ball, seen from above, needs a light
            // under the floor.
            let eps = 1e-6 * d.max(1e-3);
            let ray = Ray::new(hit.point + hit.normal * eps, dir);
            if let Some(block) = first_hit(scene, ev, &ray, d - 2.0 * eps)? {
                return Err(format!(
                    "the light would sit at {} where '{}' blocks it (at {}); pick a point facing more toward the camera, a shorter dist=, or another camera",
                    fmt_point(position),
                    block.object,
                    fmt_point(block.point)
                ));
            }
            Ok(Placed {
                position,
                target: hit.point,
                normal: Some(hit.normal),
            })
        }
        LightEffect::Shadow { at, caster } => {
            let point = match at {
                EffectTarget::Point(p) => Vec3::from_array(*p),
                EffectTarget::Object(_) => camera_surface_point(scene, ev, eye, at)?.point,
            };
            let (center, caster_radius, caster_name) = match caster {
                EffectTarget::Object(id) => {
                    let bb = object_box(scene, ev, id)?;
                    (bb.center(), bb.diagonal() * 0.5, format!("'{id}'"))
                }
                EffectTarget::Point(c) => (Vec3::from_array(*c), 0.0, fmt_point(Vec3::from_array(*c))),
            };
            let span = (center - point).length();
            if span <= 1e-9 {
                return Err(format!("the caster {caster_name} is centered on the shadow point"));
            }
            let reach = span + caster_radius;
            let d = match placement.distance {
                Some(d) if d <= reach => {
                    return Err(format!(
                        "dist={d} puts the light inside or before the caster {caster_name}; it must be beyond {reach:.4} (caster center {span:.4} away + its radius {caster_radius:.4})"
                    ))
                }
                Some(d) => d,
                None => (3.0 * span).max(span + 2.0 * caster_radius),
            };
            Ok(Placed {
                position: point + (center - point) / span * d,
                target: point,
                normal: None,
            })
        }
    }
}

/// Moves `light` to `placed` (area / spot aim at the point, a sun shines along the same line; a point light just
/// moves) and, with `irradiance`, sets its power for that irradiance at the point.
pub fn apply_placement(light: &mut Light, placed: &Placed, irradiance: Option<f64>) {
    let (p, t) = (placed.position.to_array(), placed.target.to_array());
    match &mut light.kind {
        LightKind::Area { position, target, .. } | LightKind::Spot { position, target, .. } => {
            (*position, *target) = (p, t);
        }
        LightKind::Point { position, .. } => *position = p,
        LightKind::Sun { direction, .. } => *direction = (placed.target - placed.position).normalized().to_array(),
    }
    if let Some(e) = irradiance {
        let d = (placed.position - placed.target).length();
        light.energy = (power_for_irradiance(&light.kind, e, d) / luminance(light.color).max(1e-6)) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::evaluate_frame;
    use crate::primitives::{make_box, make_plane, make_sphere, make_torus};
    use neoblender_ir::{AutoFrameSpec, Camera, Material, SceneObject, Transform};

    fn add(scene: &mut Scene, id: &str, mesh: TriMesh, at: [f64; 3]) {
        scene.meshes.insert(format!("mesh_{id}"), mesh);
        scene
            .materials
            .entry("m".into())
            .or_insert_with(|| Material::preset("chrome"));
        scene.objects.insert(
            id.into(),
            SceneObject {
                id: id.into(),
                mesh_id: format!("mesh_{id}"),
                material_id: "m".into(),
                transform: Transform {
                    translation: at,
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: Vec::new(),
            },
        );
    }

    fn cam_at(scene: &mut Scene, id: &str, pos: [f64; 3], target: [f64; 3]) {
        scene.cameras.push(Camera {
            id: id.into(),
            position: pos,
            target,
            ..Camera::default()
        });
    }

    fn spec(roles: &[RigRole]) -> LightRigSpec {
        LightRigSpec {
            id: "rig".into(),
            subject: vec!["s".into()],
            roles: roles.to_vec(),
            key_right: true,
            light_type: RigLightType::Area,
            key_irradiance: 3.0,
            temperature_k: None,
            camera: None,
            distance: 3.0,
        }
    }

    fn pos_target(l: &Light) -> (Vec3, Vec3) {
        match l.kind {
            LightKind::Area { position, target, .. } | LightKind::Spot { position, target, .. } => {
                (Vec3::from_array(position), Vec3::from_array(target))
            }
            LightKind::Point { position, .. } => (Vec3::from_array(position), Vec3::ZERO),
            LightKind::Sun { .. } => panic!("sun"),
        }
    }

    /// Azimuth (positive toward the camera's right) and elevation of `p` around `c`, seen from `eye`.
    fn az_el(c: Vec3, eye: Vec3, p: Vec3) -> (f64, f64, f64) {
        let (toward, right) = camera_side_frame(c, eye, Vec3::Z);
        let v = p - c;
        let h = Vec3::new(v.x, v.y, 0.0);
        let az = h.dot(right).atan2(h.dot(toward)).to_degrees();
        let el = v.z.atan2(h.length()).to_degrees();
        (az, el, v.length())
    }

    fn sphere_scene() -> Scene {
        let mut s = Scene::new();
        add(&mut s, "s", make_sphere(1.0, 48, 32), [0.0, 0.0, 0.0]);
        cam_at(&mut s, "cam", [0.0, -10.0, 0.0], [0.0, 0.0, 0.0]);
        s
    }

    #[test]
    fn roles_sit_at_their_azimuth_elevation_and_distance() {
        let s = sphere_scene();
        let ev = evaluate_frame(&s, 0.0);
        let lights = resolve_light_rig(&s, &ev, &spec(&RigRole::ALL)).unwrap();
        let ids: Vec<&str> = lights.iter().map(|l| l.id.as_str()).collect();
        assert_eq!(ids, ["rig_key", "rig_fill", "rig_rim", "rig_back", "rig_top"]);
        let bb = ev.object_aabb["s"];
        let (c, r) = (bb.center(), bb.diagonal() * 0.5);
        let eye = Vec3::new(0.0, -10.0, 0.0);
        // key right (+), fill and rim left (-), back and top on the key's side
        let want = [(40.0, 35.0), (-55.0, 10.0), (-145.0, 25.0), (180.0, 50.0), (0.0, 85.0)];
        for (l, (waz, wel)) in lights.iter().zip(want) {
            let (p, t) = pos_target(l);
            assert!((t - c).length() < 1e-12, "{} aims at the subject center", l.id);
            let (az, el, d) = az_el(c, eye, p);
            let daz = ((az - waz + 540.0) % 360.0 - 180.0).abs();
            assert!(daz < 1e-9 && (el - wel).abs() < 1e-9, "{}: az {az} el {el}", l.id);
            assert!((d - 3.0 * r).abs() < 1e-9, "{}: distance {d} vs 3r {}", l.id, 3.0 * r);
        }
        // Camera at -Y looking +Y: its right is +X, so the key is at +X, the fill and rim at -X.
        assert!(pos_target(&lights[0]).0.x > 0.0 && pos_target(&lights[1]).0.x < 0.0);
        assert!(pos_target(&lights[2]).0.y > 0.0, "rim is behind the subject");
    }

    #[test]
    fn side_left_mirrors_every_role() {
        let s = sphere_scene();
        let ev = evaluate_frame(&s, 0.0);
        let right = resolve_light_rig(&s, &ev, &spec(&RigRole::ALL)).unwrap();
        let mut left_spec = spec(&RigRole::ALL);
        left_spec.key_right = false;
        let left = resolve_light_rig(&s, &ev, &left_spec).unwrap();
        for (a, b) in right.iter().zip(&left) {
            let (pa, pb) = (pos_target(a).0, pos_target(b).0);
            assert!((pa.x + pb.x).abs() < 1e-9 && (pa.y - pb.y).abs() < 1e-9 && (pa.z - pb.z).abs() < 1e-9);
            assert_eq!(a.energy, b.energy);
        }
        assert!(pos_target(&left[0]).0.x < 0.0, "key on the camera's left");
    }

    #[test]
    fn power_comes_from_irradiance_per_light_type() {
        let s = sphere_scene();
        let ev = evaluate_frame(&s, 0.0);
        let r = ev.object_aabb["s"].diagonal() * 0.5;
        let d = 3.0 * r;
        for ty in [
            RigLightType::Area,
            RigLightType::Spot,
            RigLightType::Point,
            RigLightType::Sun,
        ] {
            let mut sp = spec(&RigRole::ALL);
            sp.light_type = ty;
            for l in resolve_light_rig(&s, &ev, &sp).unwrap() {
                let g = RigRole::parse(l.id.trim_start_matches("rig_")).unwrap().geometry();
                let e = 3.0 * 2f64.powf(g.stops);
                let want = match ty {
                    RigLightType::Sun => e,
                    RigLightType::Spot | RigLightType::Point => e * 4.0 * PI * d * d,
                    // Exact on-axis rectangle: E = P / (pi A) * F, with F -> A / d^2 for a small light.
                    RigLightType::Area => {
                        let side = 2.0 * d * (g.angular_size_deg * 0.5).to_radians().tan();
                        e * PI * side * side / area_axis_factor(side, side, d)
                    }
                };
                assert!(
                    (l.energy as f64 - want).abs() <= 1e-5 * want,
                    "{ty:?} {}: {} vs {want}",
                    l.id,
                    l.energy
                );
                let back = irradiance_from_power(&l.kind, l.energy as f64, d);
                assert!((back - e).abs() < 1e-5 * e);
            }
        }
        // Softness: an area key subtends 30 degrees from the subject's center.
        let lights = resolve_light_rig(&s, &ev, &spec(&[RigRole::Key])).unwrap();
        let LightKind::Area { size, .. } = lights[0].kind else {
            panic!()
        };
        assert!(((2.0 * (size[0] * 0.5 / d).atan()).to_degrees() - 30.0).abs() < 1e-9);
    }

    #[test]
    fn area_axis_factor_is_the_exact_irradiance() {
        // Midpoint-rule integral of cos * cos / r^2 over a w x h rectangle facing a point at distance d.
        let numeric = |w: f64, h: f64, d: f64| {
            let n = 400;
            let (dx, dy) = (w / n as f64, h / n as f64);
            let mut s = 0.0;
            for i in 0..n {
                for j in 0..n {
                    let (x, y) = (-w / 2.0 + (i as f64 + 0.5) * dx, -h / 2.0 + (j as f64 + 0.5) * dy);
                    let r2 = x * x + y * y + d * d;
                    s += d * d / (r2 * r2) * dx * dy;
                }
            }
            s
        };
        for (w, h, d) in [(1.0, 1.0, 1.0), (0.3, 1.2, 0.8), (2.0, 0.5, 3.0)] {
            let (f, n) = (area_axis_factor(w, h, d), numeric(w, h, d));
            assert!((f - n).abs() < 1e-5 * n, "{w}x{h} at {d}: {f} vs {n}");
        }
        // Small light: the familiar E = P / (pi d^2).
        let tiny = LightKind::Area {
            position: [0.0; 3],
            target: [0.0, 0.0, -1.0],
            size: [1e-3, 1e-3],
        };
        assert!((power_for_irradiance(&tiny, 3.0, 2.0) / (3.0 * PI * 4.0) - 1.0).abs() < 1e-6);
        // A 50 degree softbox needs 1 / 0.777 of the small-light power for the same irradiance.
        let t = (25f64).to_radians().tan() * 2.0;
        assert!((t * t / area_axis_factor(t, t, 1.0) - 1.0 / 0.7771).abs() < 2e-3);
    }

    #[test]
    fn colored_rig_keeps_luminance() {
        let s = sphere_scene();
        let ev = evaluate_frame(&s, 0.0);
        let white = resolve_light_rig(&s, &ev, &spec(&[RigRole::Key])).unwrap();
        let mut warm = spec(&[RigRole::Key]);
        warm.temperature_k = Some(3200.0);
        let warm = resolve_light_rig(&s, &ev, &warm).unwrap();
        let (cw, ww) = (warm[0].color, warm[0].energy as f64);
        assert!(cw[0] > cw[1] && cw[1] > cw[2] && cw[0] == 1.0, "{cw:?}");
        assert!((ww * luminance(cw) - white[0].energy as f64).abs() < 1e-3 * ww);
        let d65 = blackbody_rgb(6500.0);
        assert!(d65.iter().all(|&c| c > 0.85), "6500 K is near white: {d65:?}");
        let cool = blackbody_rgb(12000.0);
        assert!(cool[2] == 1.0 && cool[0] < 0.9, "{cool:?}");
    }

    #[test]
    fn rig_follows_scale_and_the_auto_framed_camera() {
        let mut s = Scene::new();
        add(&mut s, "s", make_box(1.0, 1.0, 1.0), [0.0, 0.0, 0.5]);
        add(&mut s, "floor", make_plane(20.0, 20.0, 0.02), [0.0, 0.0, 0.0]);
        s.cameras.push(Camera {
            id: "hero".into(),
            auto_frame: Some(AutoFrameSpec {
                target_ids: Vec::new(),
                azimuth_deg: -120.0,
                elevation_deg: 20.0,
                fill: 0.7,
            }),
            ..Camera::default()
        });
        let mut sp = spec(&[RigRole::Key]);
        sp.subject.clear(); // "all": the floor is left out, as in cam(frame="all")
        let ev = evaluate_frame(&s, 0.0);
        let key = resolve_light_rig(&s, &ev, &sp).unwrap();
        let eye = Vec3::from_array(ev.camera_pos);
        let c = ev.object_aabb["s"].center();
        let (az, el, d) = az_el(c, eye, pos_target(&key[0]).0);
        assert!((az - 40.0).abs() < 1e-9 && (el - 35.0).abs() < 1e-9, "{az} {el}");
        assert!((d - 3.0 * ev.object_aabb["s"].diagonal() * 0.5).abs() < 1e-9);
        // x10: the rig keeps its angles, distance and irradiance; power grows with d^2.
        s.objects.get_mut("s").unwrap().transform.scale = [10.0; 3];
        let ev10 = evaluate_frame(&s, 0.0);
        let key10 = resolve_light_rig(&s, &ev10, &sp).unwrap();
        let c10 = ev10.object_aabb["s"].center();
        let (az10, el10, d10) = az_el(c10, Vec3::from_array(ev10.camera_pos), pos_target(&key10[0]).0);
        assert!((az10 - 40.0).abs() < 1e-9 && (el10 - 35.0).abs() < 1e-9);
        assert!((d10 / d - 10.0).abs() < 1e-9);
        assert!((key10[0].energy / key[0].energy - 100.0).abs() < 1e-3);
    }

    #[test]
    fn top_down_camera_uses_the_bottom_of_its_frame() {
        let mut s = Scene::new();
        add(&mut s, "s", make_sphere(1.0, 24, 16), [0.0, 0.0, 0.0]);
        s.cameras.push(Camera {
            id: "top".into(),
            position: [0.0, 0.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            ..Camera::default()
        });
        let ev = evaluate_frame(&s, 0.0);
        let key = resolve_light_rig(&s, &ev, &spec(&[RigRole::Key])).unwrap();
        let p = pos_target(&key[0]).0;
        // Frame up = +Y, so the camera "stands" at -Y and its right is +X.
        assert!(p.x > 0.0 && p.y < 0.0 && p.z > 0.0, "{p:?}");
    }

    #[test]
    fn highlight_reflects_to_the_camera() {
        let s = sphere_scene();
        let ev = evaluate_frame(&s, 0.0);
        let eye = Vec3::new(0.0, -10.0, 0.0);
        // A point on the sphere up and to the left, as the camera sees it.
        let p = Vec3::new(-0.4, -0.6, 0.5).normalized();
        let placement = EffectPlacement {
            effect: LightEffect::Highlight(EffectTarget::Point(p.to_array())),
            distance: Some(4.0),
            irradiance: None,
            camera: None,
        };
        let placed = place_by_effect(&s, &ev, &placement).unwrap();
        let n = placed.normal.unwrap();
        // The tessellated sphere's surface is within its chord error of the exact one; normals agree closely.
        assert!((placed.target - p).length() < 0.01, "{:?}", placed.target);
        assert!(n.dot(p) > 0.999, "shading normal ~ the sphere normal: {n:?}");
        let to_light = (placed.position - placed.target).normalized();
        let to_eye = (eye - placed.target).normalized();
        // Mirror law: equal angles, coplanar with the normal; the reflected light ray goes to the camera.
        assert!((to_light.dot(n) - to_eye.dot(n)).abs() < 1e-9);
        assert!(n.dot(to_light.cross(to_eye)).abs() < 1e-9);
        let reflected = (-to_light).reflect(n);
        assert!(reflected.dot(to_eye) > 1.0 - 1e-9);
        assert!(((placed.position - placed.target).length() - 4.0).abs() < 1e-9);
        // Default distance: the camera's distance to the point.
        let mut d = placement.clone();
        d.distance = None;
        let pd = place_by_effect(&s, &ev, &d).unwrap();
        assert!(((pd.position - pd.target).length() - (eye - pd.target).length()).abs() < 1e-9);
        // Direct: on the normal.
        let mut direct = placement.clone();
        direct.effect = LightEffect::Direct(EffectTarget::Object("s".into()));
        let pl = place_by_effect(&s, &ev, &direct).unwrap();
        assert!(
            (pl.target - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-6,
            "{:?}",
            pl.target
        );
        assert!(
            (pl.position - Vec3::new(0.0, -5.0, 0.0)).length() < 0.01,
            "{:?}",
            pl.position
        );
    }

    #[test]
    fn highlight_on_a_flat_face_and_a_face_seen_from_behind() {
        let mut s = Scene::new();
        // An open quad (normal +Z) seen from below: the normal flips to the camera's side.
        let quad = TriMesh::new(
            vec![[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        add(&mut s, "p", quad, [0.0, 0.0, 0.0]);
        cam_at(&mut s, "cam", [0.0, -3.0, -3.0], [0.0, 0.0, 0.0]);
        let ev = evaluate_frame(&s, 0.0);
        let placed = place_by_effect(
            &s,
            &ev,
            &EffectPlacement {
                effect: LightEffect::Highlight(EffectTarget::Object("p".into())),
                distance: Some(2.0),
                irradiance: None,
                camera: None,
            },
        )
        .unwrap();
        let n = placed.normal.unwrap();
        assert!(n.z < -0.999, "{n:?}");
        // Mirror of the camera ray about -Z: the light is below the plane at +Y.
        let want = Vec3::new(0.0, 1.0, -1.0).normalized() * 2.0;
        assert!(
            (placed.position - placed.target - want).length() < 1e-9,
            "{:?}",
            placed.position
        );
    }

    #[test]
    fn shadow_falls_on_the_point() {
        let mut s = Scene::new();
        add(&mut s, "floor", make_plane(10.0, 10.0, 0.02), [0.0, 0.0, 0.0]);
        add(&mut s, "ball", make_sphere(0.5, 24, 16), [0.0, 0.0, 1.5]);
        cam_at(&mut s, "cam", [0.0, -8.0, 3.0], [0.0, 0.0, 0.5]);
        let ev = evaluate_frame(&s, 0.0);
        let p = Vec3::new(1.0, 0.5, 0.01);
        let mk = |d| EffectPlacement {
            effect: LightEffect::Shadow {
                at: EffectTarget::Point(p.to_array()),
                caster: EffectTarget::Object("ball".into()),
            },
            distance: d,
            irradiance: Some(2.0),
            camera: None,
        };
        let placed = place_by_effect(&s, &ev, &mk(Some(6.0))).unwrap();
        let c = ev.object_aabb["ball"].center();
        // Light, caster center and point are collinear, the caster between the two.
        let (a, b) = ((placed.position - p).normalized(), (c - p).normalized());
        assert!(a.cross(b).length() < 1e-12 && a.dot(b) > 0.0);
        assert!(((placed.position - p).length() - 6.0).abs() < 1e-9);
        assert!((placed.target - p).length() < 1e-12);
        // The segment light -> point passes through the ball (its shadow covers the point).
        let ray = Ray::new(placed.position, p - placed.position);
        let m = world_mesh(&s, &ev, "ball").unwrap();
        assert!(hit_mesh(&m, &ray, (p - placed.position).length()).is_some());
        // Irradiance sets the power at the point's distance (inverse square).
        let mut light = Light {
            id: "k".into(),
            kind: LightKind::Spot {
                position: [0.0; 3],
                target: [0.0; 3],
                spot_deg: 30.0,
                blend: 0.2,
            },
            color: [1.0; 3],
            energy: 1.0,
        };
        apply_placement(&mut light, &placed, Some(2.0));
        assert!((light.energy as f64 - 2.0 * 4.0 * PI * 36.0).abs() < 1e-3);
        // Too close: inside the caster.
        let e = place_by_effect(&s, &ev, &mk(Some(1.0))).unwrap_err();
        assert!(e.contains("inside or before the caster 'ball'"), "{e}");
        // Default distance: 3x the caster's distance.
        let pd = place_by_effect(&s, &ev, &mk(None)).unwrap();
        assert!(((pd.position - p).length() - 3.0 * (c - p).length()).abs() < 1e-9);
    }

    #[test]
    fn placement_errors_are_clear() {
        let mut s = Scene::new();
        add(&mut s, "ring", make_torus(1.0, 0.2, 32, 12), [0.0, 0.0, 0.0]);
        let ev = evaluate_frame(&s, 0.0);
        let hl = |at: EffectTarget, cam: Option<&str>| EffectPlacement {
            effect: LightEffect::Highlight(at),
            distance: None,
            irradiance: None,
            camera: cam.map(String::from),
        };
        let e = place_by_effect(&s, &ev, &hl(EffectTarget::Object("ring".into()), None)).unwrap_err();
        assert!(e.starts_with("no camera"), "{e}");
        let e = resolve_light_rig(
            &s,
            &ev,
            &LightRigSpec {
                subject: vec!["ring".into()],
                ..spec(&[RigRole::Key])
            },
        )
        .unwrap_err();
        assert!(e.starts_with("no camera"), "{e}");
        // Looking down the ring's axis: the ray toward its center goes through the hole.
        cam_at(&mut s, "cam", [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]);
        let ev = evaluate_frame(&s, 0.0);
        let e = place_by_effect(&s, &ev, &hl(EffectTarget::Object("ring".into()), None)).unwrap_err();
        assert!(e.contains("misses it"), "{e}");
        let e = place_by_effect(&s, &ev, &hl(EffectTarget::Object("nope".into()), None)).unwrap_err();
        assert!(e.starts_with("no object 'nope' (objects: ring)"), "{e}");
        let e = place_by_effect(&s, &ev, &hl(EffectTarget::Point([3.0, 3.0, 0.0]), None)).unwrap_err();
        assert!(
            e.starts_with("the camera sees no surface toward (3.0000, 3.0000, 0.0000)"),
            "{e}"
        );
        // The underside of the tube: the highlight goes where the camera sees that point, on the top.
        let under = place_by_effect(&s, &ev, &hl(EffectTarget::Point([1.0, 0.0, -0.2]), None)).unwrap();
        assert!(under.target.z > 0.15 && under.normal.unwrap().z > 0.9, "{under:?}");
        let e = place_by_effect(&s, &ev, &hl(EffectTarget::Point([1.0, 0.0, 0.2]), Some("zz"))).unwrap_err();
        assert!(e.starts_with("no camera 'zz' (cameras: cam)"), "{e}");
        assert!(place_by_effect(&s, &ev, &hl(EffectTarget::Point([1.0, 0.0, 0.2]), Some("cam"))).is_ok());
        let e = resolve_light_rig(
            &s,
            &ev,
            &LightRigSpec {
                subject: vec!["nope".into()],
                ..spec(&[RigRole::Key])
            },
        )
        .unwrap_err();
        assert!(e.starts_with("no object 'nope'"), "{e}");
    }

    #[test]
    fn a_blocked_light_is_an_error() {
        let mut s = Scene::new();
        add(&mut s, "floor", make_plane(10.0, 10.0, 0.02), [0.0, 0.0, 0.0]);
        add(&mut s, "ball", make_sphere(0.5, 48, 32), [0.0, 0.0, 0.5]);
        cam_at(&mut s, "cam", [0.0, -4.0, 1.6], [0.0, 0.0, 0.5]);
        let ev = evaluate_frame(&s, 0.0);
        let at = |d: [f64; 3]| {
            let n = Vec3::from_array(d).normalized();
            EffectPlacement {
                effect: LightEffect::Highlight(EffectTarget::Point((Vec3::new(0.0, 0.0, 0.5) + n * 0.5).to_array())),
                distance: Some(2.0),
                irradiance: None,
                camera: None,
            }
        };
        // Low on the ball: the mirrored camera ray points down, through the floor.
        let e = place_by_effect(&s, &ev, &at([0.3, -0.9, -0.35])).unwrap_err();
        assert!(e.contains("where 'floor' blocks it"), "{e}");
        assert!(place_by_effect(&s, &ev, &at([0.3, -0.9, 0.35])).is_ok());
    }

    #[test]
    fn camera_pose_matches_the_rendered_camera() {
        let mut s = Scene::new();
        add(&mut s, "s", make_box(1.0, 2.0, 1.0), [0.3, 0.0, 0.5]);
        let af = AutoFrameSpec {
            target_ids: Vec::new(),
            azimuth_deg: 30.0,
            elevation_deg: 25.0,
            fill: 0.72,
        };
        for id in ["a", "b"] {
            s.cameras.push(Camera {
                id: id.into(),
                auto_frame: Some(af.clone()),
                ..Camera::default()
            });
        }
        cam_at(&mut s, "c", [1.0, -5.0, 2.0], [0.0, 0.0, 0.5]);
        let ev = evaluate_frame(&s, 0.0);
        let (eye, target, up) = camera_pose(&s, &ev, None).unwrap();
        assert_eq!((eye.to_array(), target.to_array()), (ev.camera_pos, ev.camera_target));
        assert_eq!(up, Vec3::Z);
        // An inactive camera with the same framing resolves to the same pose as the active one.
        let (eb, tb, _) = camera_pose(&s, &ev, Some("b")).unwrap();
        assert_eq!((eb.to_array(), tb.to_array()), (ev.camera_pos, ev.camera_target));
        let (ec, tc, _) = camera_pose(&s, &ev, Some("c")).unwrap();
        assert_eq!((ec.to_array(), tc.to_array()), ([1.0, -5.0, 2.0], [0.0, 0.0, 0.5]));
        assert!(camera_pose(&s, &ev, Some("zz")).is_none());
    }

    #[test]
    fn shading_normal_follows_creases() {
        // A box: flat faces even though its corner vertices are shared.
        let b = make_box(2.0, 2.0, 2.0);
        for t in 0..b.indices.len() {
            let n = shading_normal(&b, t, 0.2, 0.3);
            assert!((n - face_normal(&b, t)).length() < 1e-9);
        }
        // A sphere: smooth, close to the exact normal.
        let sp = make_sphere(1.0, 32, 16);
        let t = sp.indices.len() / 3;
        let [a, b2, c] = tri_points(&sp, t);
        let p = a * 0.2 + b2 * 0.3 + c * 0.5;
        let n = shading_normal(&sp, t, 0.3, 0.5);
        assert!(n.dot(p.normalized()) > 0.999);
    }
}
