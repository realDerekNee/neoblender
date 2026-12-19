//! `shot(...)`: one line that turns a modelled subject into a finished product or cinematic shot.
//!
//! A shot is a camera, a backdrop, a set of lights, a world and a grade that were designed together, the way a
//! product photographer's set is: a seamless cyclorama (or an endless floor), large soft sources placed for what
//! they draw on the subject (a key for shape, tall strip lights for the edge highlights that outline metal and glass,
//! a top light for the sheen and the pool of light on the floor), a long lens from a low, heroic angle, and the
//! exposure, view transform and lens/film look that go with them. The preset table encodes those choices; every
//! distance and size is in subject radii and every power is an irradiance at the subject in photographic stops,
//! so a 40 mm watch and a 4 m car get the same picture.
//!
//! Everything resolves after the script, from the finished subject and camera (like `light_rig`), into ordinary
//! scene data: area lights, one backdrop mesh with its own material, camera depth of field, `env`, `look` and the
//! grade. Exporters and every render backend (CPU, Metal, CUDA, Blender Cycles through `.blend`) therefore see the
//! same set, which keeps comparisons against Cycles fair.
//!
//! Units follow [`crate::light_rig`]: an area light's power gives the requested irradiance on its axis at the
//! subject's center (exact rectangle formula).

use crate::kinematics::{camera_at, framing_box};
use crate::light_rig::{blackbody_rgb, camera_side_frame, luminance, power_for_irradiance, rig_direction};
use neoblender_ir::{
    Aabb, BloomSettings, EnvPreset, EvaluatedFrame, Light, LightKind, LookSettings, Material, Scene, TriMesh, Vec3,
};
use std::f64::consts::PI;

/// What the shot puts behind and under the subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backdrop {
    /// A seamless sweep: floor, a curved cove and a wall behind the subject (as the camera sees it).
    Cyc,
    /// A large round floor only; the world shows above its horizon.
    Floor,
    /// Nothing: the scene's own floor and walls stay as they are.
    None,
}

impl Backdrop {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cyc" | "sweep" | "seamless" | "cyclorama" => Some(Self::Cyc),
            "floor" | "ground" => Some(Self::Floor),
            "none" | "off" | "no" => Some(Self::None),
            _ => None,
        }
    }
}

/// One light of a preset, placed around the subject as the camera sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShotLight {
    pub role: &'static str,
    /// Degrees around the subject from the camera (0), positive toward the key's side.
    pub azimuth_deg: f64,
    /// Degrees above the horizontal plane through the subject's center.
    pub elevation_deg: f64,
    /// Distance from the subject's center, in subject radii.
    pub dist: f64,
    /// Width (horizontal) and height of the rectangle, in subject radii.
    pub size: (f64, f64),
    /// Irradiance at the subject relative to the preset's key, in stops.
    pub stops: f64,
    /// Colour temperature; `None` is neutral white.
    pub kelvin: Option<f64>,
}

/// A designed set: camera, backdrop, lights, world and grade.
#[derive(Debug, Clone, PartialEq)]
pub struct ShotPreset {
    pub name: &'static str,
    pub summary: &'static str,
    /// Camera azimuth / elevation (degrees, `cam(angle=)` convention), lens (mm, full frame) and fill.
    pub angle: (f64, f64),
    pub lens_mm: f64,
    pub fill: f64,
    /// Depth of field: `0` off; otherwise how many pixels (at 1920 wide) the subject's nearest and farthest points
    /// may blur, which sets the f-stop (the subject stays crisp, what is behind it falls off).
    pub dof_blur_px: f64,
    pub backdrop: Backdrop,
    /// Backdrop colour (linear), roughness and specular (a coat that reflects the subject on a dark glossy floor).
    pub backdrop_color: [f32; 3],
    pub backdrop_roughness: f32,
    pub backdrop_coat: f32,
    /// Backdrop IOR: 1.5 reflects like acrylic or paper; 1.0 has no specular at all (black velvet).
    pub backdrop_ior: f32,
    /// Wall distance behind the subject's center (radii) and the floor's drop below the subject's lowest point
    /// (fraction of the subject's height; > 0 floats the subject over its shadow).
    pub wall_dist: f64,
    pub floor_drop: f64,
    /// Key irradiance at the subject (W/m²) and the lights.
    pub key_irradiance: f64,
    pub lights: &'static [ShotLight],
    /// World: preset, strength, colour (for `solid`).
    pub env: EnvPreset,
    pub env_strength: f32,
    pub env_color: [f32; 3],
    /// Grade: view transform name, exposure (stops), bloom strength (0 = off).
    pub view: &'static str,
    pub exposure: f32,
    pub bloom: f32,
    pub look: LookSettings,
}

const fn light(
    role: &'static str,
    azimuth_deg: f64,
    elevation_deg: f64,
    dist: f64,
    size: (f64, f64),
    stops: f64,
) -> ShotLight {
    ShotLight {
        role,
        azimuth_deg,
        elevation_deg,
        dist,
        size,
        stops,
        kelvin: None,
    }
}

const fn warm(l: ShotLight, k: f64) -> ShotLight {
    ShotLight { kelvin: Some(k), ..l }
}

const NO_LOOK: LookSettings = LookSettings {
    vignette: 0.0,
    chromatic: 0.0,
    halation: 0.0,
    grain: 0.0,
};

/// Every preset `shot(...)` knows.
pub fn presets() -> &'static [ShotPreset] {
    const HERO_DARK: &[ShotLight] = &[
        // A large scrim low on the far side of the camera: flat faces turned to the camera mirror it as a gradient.
        light("key", -30.0, 20.0, 4.5, (5.0, 3.5), 0.0),
        // Tall strips just outside the frame: edge highlights on the sides, no reflection on the floor in shot.
        light("strip_l", -100.0, 28.0, 4.0, (0.6, 5.0), 0.3),
        light("strip_r", 100.0, 28.0, 4.0, (0.6, 5.0), 0.0),
        // Top light behind: sheen on the top edges and a soft pool on the floor.
        light("top", 160.0, 70.0, 4.0, (5.0, 3.0), -0.5),
    ];
    const HERO_LIGHT: &[ShotLight] = &[
        light("top", 15.0, 70.0, 4.0, (6.0, 4.5), 0.0),
        light("key", -25.0, 22.0, 4.5, (5.0, 3.5), -0.6),
        light("strip_l", -110.0, 25.0, 4.0, (0.6, 5.0), -0.6),
        light("strip_r", 110.0, 25.0, 4.0, (0.6, 5.0), -0.9),
    ];
    const GLASS_DARK: &[ShotLight] = &[
        // Dark-field: tall strips just outside the silhouette behind the glass draw every edge white.
        light("strip_l", -150.0, 6.0, 3.0, (0.7, 6.0), 1.0),
        light("strip_r", 150.0, 6.0, 3.0, (0.7, 6.0), 0.8),
        light("top", 180.0, 72.0, 4.0, (4.0, 3.0), -0.4),
        light("key", 62.0, 28.0, 4.5, (1.6, 2.4), -0.8),
    ];
    const CINEMATIC: &[ShotLight] = &[
        warm(light("key", 72.0, 30.0, 4.5, (1.1, 1.1), 0.0), 3400.0),
        warm(light("rim", -150.0, 30.0, 3.6, (0.6, 3.5), 1.1), 9000.0),
        warm(light("fill", 10.0, 12.0, 5.0, (4.0, 3.0), -3.5), 5200.0),
    ];
    static PRESETS: std::sync::OnceLock<Vec<ShotPreset>> = std::sync::OnceLock::new();
    PRESETS.get_or_init(|| {
        vec![
            ShotPreset {
                name: "hero_dark",
                summary: "product on black: glossy black floor, strip-light edges, top sheen, 85 mm low angle",
                angle: (28.0, 9.0),
                lens_mm: 85.0,
                fill: 0.74,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Floor,
                backdrop_color: [0.004, 0.004, 0.0045],
                backdrop_roughness: 0.28,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                wall_dist: 3.0,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: HERO_DARK,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.0, 0.0, 0.0],
                view: "agx-punchy",
                exposure: 0.4,
                bloom: 0.1,
                look: LookSettings {
                    vignette: 0.18,
                    chromatic: 0.0,
                    halation: 0.06,
                    grain: 0.0,
                },
            },
            ShotPreset {
                name: "hero_light",
                summary: "product on white: seamless white sweep, big top softbox, soft contact shadow, neutral colour",
                angle: (26.0, 14.0),
                lens_mm: 85.0,
                fill: 0.72,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Cyc,
                backdrop_color: [0.82, 0.82, 0.82],
                backdrop_roughness: 0.9,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                wall_dist: 3.5,
                floor_drop: 0.0,
                key_irradiance: 2.0,
                lights: HERO_LIGHT,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [1.0, 1.0, 1.0],
                view: "neutral",
                exposure: 0.0,
                bloom: 0.0,
                look: NO_LOOK,
            },
            ShotPreset {
                name: "float_light",
                summary: "product floating over a white sweep: its soft shadow below, 85 mm near eye level",
                angle: (24.0, 7.0),
                lens_mm: 85.0,
                fill: 0.58,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Cyc,
                backdrop_color: [0.82, 0.82, 0.82],
                backdrop_roughness: 0.9,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                wall_dist: 3.5,
                floor_drop: 0.35,
                key_irradiance: 2.0,
                lights: HERO_LIGHT,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [1.0, 1.0, 1.0],
                view: "neutral",
                exposure: 0.0,
                bloom: 0.0,
                look: NO_LOOK,
            },
            ShotPreset {
                name: "glass_dark",
                summary: "glass and liquids: black sweep, tall back strips that draw every edge (dark-field), 100 mm",
                angle: (18.0, 6.0),
                lens_mm: 100.0,
                fill: 0.7,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Cyc,
                backdrop_color: [0.002, 0.002, 0.0022],
                backdrop_roughness: 1.0,
                backdrop_coat: 0.0,
                backdrop_ior: 1.0,
                wall_dist: 3.2,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: GLASS_DARK,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.0, 0.0, 0.0],
                view: "agx-punchy",
                exposure: 0.5,
                bloom: 0.08,
                look: LookSettings {
                    vignette: 0.15,
                    chromatic: 0.0,
                    halation: 0.08,
                    grain: 0.0,
                },
            },
            ShotPreset {
                name: "cinematic",
                summary: "moody film still: warm hard key, cold rim, dark floor, 50 mm with depth of field",
                angle: (34.0, 6.0),
                lens_mm: 50.0,
                fill: 0.56,
                dof_blur_px: 2.5,
                backdrop: Backdrop::Floor,
                backdrop_color: [0.02, 0.02, 0.022],
                backdrop_roughness: 0.72,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                wall_dist: 3.0,
                floor_drop: 0.0,
                key_irradiance: 3.5,
                lights: CINEMATIC,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.002, 0.0025, 0.0035],
                view: "agx-punchy",
                exposure: -0.2,
                bloom: 0.35,
                look: LookSettings {
                    vignette: 0.32,
                    chromatic: 0.12,
                    halation: 0.3,
                    grain: 0.12,
                },
            },
        ]
    })
}

pub fn preset(name: &str) -> Option<&'static ShotPreset> {
    let n = name.trim().to_ascii_lowercase();
    let n = match n.as_str() {
        "dark" | "hero" | "apple_dark" | "product_dark" => "hero_dark",
        "light" | "white" | "apple_light" | "product_light" => "hero_light",
        "float" | "floating" => "float_light",
        "glass" => "glass_dark",
        "cinema" | "film" | "moody" => "cinematic",
        other => other,
    };
    presets().iter().find(|p| p.name == n)
}

pub fn preset_names() -> Vec<&'static str> {
    presets().iter().map(|p| p.name).collect()
}

/// A `shot(...)` call, resolved after the script by [`resolve_shot`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShotSpec {
    pub id: String,
    pub preset: &'static ShotPreset,
    /// Objects to shoot; empty = every visible object except floors and backdrops.
    pub subject: Vec<String>,
    /// The camera the shot is built around: its own (`id`, created by the call) unless `cam=` named another.
    pub camera: String,
    pub own_camera: bool,
    pub backdrop: Backdrop,
    pub backdrop_color: Option<[f32; 3]>,
    /// Extra stops on every light.
    pub key_stops: f64,
    pub key_right: bool,
    /// `dof=`: `Some(0)` off, `Some(px)` blur budget, `None` the preset's.
    pub dof_blur_px: Option<f64>,
    /// `fstop=`: an explicit f-stop (overrides `dof=`).
    pub fstop: Option<f64>,
    /// Roles whose light the script declared again under the same id: the script's light stays, the shot's goes.
    pub dropped: Vec<String>,
}

impl ShotSpec {
    pub fn light_id(&self, role: &str) -> String {
        format!("{}_{role}", self.id)
    }
    pub fn backdrop_id(&self) -> String {
        format!("{}_backdrop", self.id)
    }
    pub fn light_ids(&self) -> Vec<String> {
        self.preset
            .lights
            .iter()
            .filter(|l| !self.dropped.iter().any(|d| d == l.role))
            .map(|l| self.light_id(l.role))
            .collect()
    }
}

/// What a shot puts into the scene once the subject and camera are known.
#[derive(Debug, Clone)]
pub struct ResolvedShot {
    pub lights: Vec<Light>,
    /// World-space backdrop mesh (identity transform) and its material.
    pub backdrop: Option<(TriMesh, Material)>,
    /// Depth of field for the shot's camera: (f-stop, focus distance).
    pub dof: Option<(f64, f64)>,
}

/// The subject's box: the named objects, or everything visible except floors and backdrops.
pub fn subject_box(scene: &Scene, ev: &EvaluatedFrame, subject: &[String]) -> Result<Aabb, String> {
    for id in subject {
        if !scene.objects.contains_key(id) {
            return Err(format!("no object '{id}'"));
        }
        if !ev.object_aabb.contains_key(id) {
            return Err(format!("object '{id}' is hidden or empty"));
        }
    }
    let b = framing_box(scene, &ev.object_aabb, ev.scene_aabb, subject);
    if !b.is_valid() {
        return Err("nothing visible to shoot".into());
    }
    Ok(b)
}

/// Resolve a shot against the finished scene at `ev`. The backdrop object itself must already be excluded from
/// `subject` (it is tagged `backdrop`, which [`framing_box`] skips).
pub fn resolve_shot(scene: &Scene, ev: &EvaluatedFrame, spec: &ShotSpec) -> Result<ResolvedShot, String> {
    let p = spec.preset;
    let sb = subject_box(scene, ev, &spec.subject)?;
    let radius = (sb.diagonal() * 0.5).max(1e-6);
    let center = sb.center();
    let cam = camera_at(scene, ev, Some(spec.camera.as_str())).ok_or_else(|| format!("no camera '{}'", spec.camera))?;
    let eye = Vec3::from_array(cam.position);
    let up = Vec3::from_array(cam.up_at(ev.frame));
    let (toward, right) = camera_side_frame(center, eye, up);
    let key_sign = if spec.key_right { 1.0 } else { -1.0 };

    let mut lights = Vec::with_capacity(p.lights.len());
    for l in p.lights.iter().filter(|l| !spec.dropped.iter().any(|d| d == l.role)) {
        let dir = rig_direction(toward, right, l.azimuth_deg * key_sign, l.elevation_deg);
        let d = l.dist * radius;
        let position = center + dir * d;
        let (w, h) = (l.size.0 * radius, l.size.1 * radius);
        let color = l.kelvin.map(blackbody_rgb).unwrap_or([1.0; 3]);
        let e = p.key_irradiance * 2f64.powf(l.stops + spec.key_stops) / luminance(color).max(1e-6);
        let kind = LightKind::Area {
            position: position.to_array(),
            target: center.to_array(),
            size: [w, h],
        };
        let energy = power_for_irradiance(&kind, e, d);
        lights.push(Light {
            id: spec.light_id(l.role),
            kind,
            color,
            energy: energy as f32,
        });
    }

    let backdrop = match spec.backdrop {
        Backdrop::None => None,
        kind => {
            let height = (sb.max.z - sb.min.z).max(0.0);
            let floor_z = sb.min.z - p.floor_drop * height - 2e-4 * radius;
            let dist_cam = (center - eye).length();
            let half_fov = (cam.sensor_width_mm / (2.0 * cam.lens_mm)).atan();
            let mesh = match kind {
                Backdrop::Cyc => cyc_mesh(center, toward, right, floor_z, radius, p.wall_dist, dist_cam, half_fov),
                _ => floor_mesh(center, floor_z, radius, dist_cam, half_fov),
            };
            let mut mat = Material::preset("studio_clay");
            mat.name = spec.backdrop_id();
            mat.base_color = spec.backdrop_color.unwrap_or(p.backdrop_color);
            mat.roughness = p.backdrop_roughness;
            mat.metallic = 0.0;
            mat.clearcoat = p.backdrop_coat;
            mat.ior = p.backdrop_ior;
            Some((mesh, mat))
        }
    };

    let blur = spec.dof_blur_px.unwrap_or(p.dof_blur_px);
    let focus = (center - eye).length();
    let dof = if let Some(n) = spec.fstop {
        Some((n, focus))
    } else if blur > 0.0 {
        auto_fstop(cam.lens_mm, cam.sensor_width_mm, focus, radius, blur).map(|n| (n, focus))
    } else {
        None
    };
    Ok(ResolvedShot { lights, backdrop, dof })
}

/// The f-stop at which a point `depth` in front of or behind the focus plane blurs by `blur_px` pixels on a
/// 1920-pixel-wide frame (thin lens). `None` when that would need more than f/22 (no visible depth of field).
pub fn auto_fstop(lens_mm: f64, sensor_mm: f64, focus_m: f64, depth_m: f64, blur_px: f64) -> Option<f64> {
    let f = lens_mm / 1000.0;
    let s = focus_m.max(f * 1.5);
    let c = blur_px * (sensor_mm / 1000.0) / 1920.0;
    // Blur circle of a point at distance D when focused at s: b = f² |D - s| / (N (s - f) D); worst case is the
    // near side, D = s - depth.
    let dn = (s - depth_m).max(f * 1.1);
    let n = f * f * (s - dn).abs() / (c * (s - f) * dn);
    if !(n.is_finite() && n > 0.0) || n > 22.0 {
        return None;
    }
    Some(n.max(1.4))
}

/// Seamless cyclorama in world space: a floor from under the camera to the wall, a quarter-circle cove and a wall,
/// spanning the camera's view with margin. `toward` points from the subject to the camera (horizontal).
#[allow(clippy::too_many_arguments)]
fn cyc_mesh(
    center: Vec3,
    toward: Vec3,
    right: Vec3,
    floor_z: f64,
    radius: f64,
    wall_dist: f64,
    dist_cam: f64,
    half_fov: f64,
) -> TriMesh {
    let back = -toward;
    let wall = wall_dist * radius; // wall plane distance behind the center
    let cove = (1.6 * radius).min(wall * 0.8);
    let reach = dist_cam + wall; // camera to wall
    let half_w = (reach * half_fov.tan() * 1.6).max(6.0 * radius);
    let height = (reach * half_fov.tan() * 1.4 + (center.z - floor_z)).max(6.0 * radius);
    let front = dist_cam * 1.2 + 2.0 * radius;
    // Profile (s along `back`, z above the floor): floor from -front to the cove start, cove, wall up to height.
    let mut prof: Vec<(f64, f64)> = vec![(-front, 0.0), (0.0, 0.0)];
    let s0 = wall - cove;
    if s0 > 0.0 {
        prof.push((s0, 0.0));
    }
    let segs = 24;
    for i in 1..=segs {
        let a = (i as f64 / segs as f64) * PI * 0.5;
        prof.push((s0 + cove * a.sin(), cove * (1.0 - a.cos())));
    }
    prof.push((wall, height));
    let origin = Vec3::new(center.x, center.y, floor_z);
    let mut positions = Vec::with_capacity(prof.len() * 2);
    for &(s, z) in &prof {
        for side in [-1.0, 1.0] {
            let p = origin + back * s + right * (side * half_w) + Vec3::Z * z;
            positions.push(p.to_array());
        }
    }
    let mut indices = Vec::with_capacity((prof.len() - 1) * 2);
    for i in 0..prof.len() as u32 - 1 {
        let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
        // Facing the subject (up on the floor, toward the camera on the wall).
        if right.cross(back).z > 0.0 {
            indices.push([a, b, d]);
            indices.push([a, d, c]);
        } else {
            indices.push([a, d, b]);
            indices.push([a, c, d]);
        }
    }
    let mut m = TriMesh::new(positions, indices);
    m.compute_normals(60.0);
    m
}

/// A large round floor (48-gon) under the subject, facing up, wide enough to reach past the frame's edges.
fn floor_mesh(center: Vec3, floor_z: f64, radius: f64, dist_cam: f64, half_fov: f64) -> TriMesh {
    let r = (dist_cam * (1.0 + 3.0 * half_fov.tan()) * 4.0).max(40.0 * radius);
    let n = 48u32;
    let mut positions = vec![[center.x, center.y, floor_z]];
    for i in 0..n {
        let a = i as f64 / n as f64 * 2.0 * PI;
        positions.push([center.x + r * a.cos(), center.y + r * a.sin(), floor_z]);
    }
    let indices = (0..n).map(|i| [0, 1 + i, 1 + (i + 1) % n]).collect();
    TriMesh::new(positions, indices)
}

/// The preset's bloom as the renderer's linear-HDR bloom settings (`None` when off).
pub fn bloom_settings(strength: f32) -> Option<BloomSettings> {
    (strength > 0.0).then_some(BloomSettings {
        threshold: 1.0,
        strength,
        radius: 0.4,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_resolve_by_name_and_alias() {
        for p in presets() {
            assert_eq!(preset(p.name).unwrap().name, p.name);
        }
        assert_eq!(preset("glass").unwrap().name, "glass_dark");
        assert!(preset("nope").is_none());
    }

    #[test]
    fn auto_fstop_keeps_subject_within_budget() {
        // 50 mm at 2 m on a 10 cm deep subject with a 2 px budget: the near edge blurs by exactly the budget.
        let n = auto_fstop(50.0, 36.0, 2.0, 0.1, 2.0).unwrap();
        let f: f64 = 0.05;
        let (s, d) = (2.0, 1.9);
        let b = f * f * (s - d) / (n * (s - f) * d);
        let px = b / 0.036 * 1920.0;
        assert!((px - 2.0).abs() < 1e-6, "{px}");
        // A real-size phone at 85 mm and 0.6 m needs about f/68 to stay within 1 px: no depth of field.
        assert!(auto_fstop(85.0, 36.0, 0.6, 0.05, 1.0).is_none());
    }

    #[test]
    fn cyc_faces_the_camera_and_floor_faces_up() {
        let m = cyc_mesh(
            Vec3::ZERO,
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            0.0,
            1.0,
            3.0,
            8.0,
            0.2,
        );
        // First quad is floor: its normal points up.
        let n = m.normals[0];
        assert!(n[2] > 0.9, "{n:?}");
        // Last ring is wall (behind the subject at +Y): normal points toward the camera (-Y).
        let k = m.normals.len() - 1;
        assert!(m.normals[k][1] < -0.9, "{:?}", m.normals[k]);
        let f = floor_mesh(Vec3::ZERO, 0.0, 1.0, 8.0, 0.2);
        assert!(f.normals[0][2] > 0.99);
    }
}
