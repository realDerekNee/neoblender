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
    /// Off unless a light balance (`balance=`) turns it on: a light the preset's own look does not use, such as the
    /// overhead `over` of the top-lit balance.
    pub dormant: bool,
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
    /// Backdrop self-light (a lightbox sweep): keeps a white sweep pure white with lights low enough that white
    /// products keep their shading; shadows on it lighten by as much. 0 = an ordinary backdrop.
    pub backdrop_glow: f32,
    /// Room below the subject the framing keeps, as a fraction of its height (a reflection on a glossy floor).
    pub frame_below: f64,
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

impl ShotPreset {
    /// A light backdrop (white or pale sweep): the overhead light carries both the subject and the background.
    pub fn is_light_set(&self) -> bool {
        luminance(self.backdrop_color) > 0.5
    }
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
        dormant: false,
    }
}

const fn warm(l: ShotLight, k: f64) -> ShotLight {
    ShotLight { kelvin: Some(k), ..l }
}

const fn dormant(l: ShotLight) -> ShotLight {
    ShotLight { dormant: true, ..l }
}

/// A softbox over the subject on the camera side, close: faces toward the camera fall off from top to bottom (the
/// top-lit balance). Off in the presets' own look.
const OVER: ShotLight = dormant(light("over", 0.0, 78.0, 1.7, (1.0, 0.8), 2.0));
/// A narrow softbox close on the key's side, a little above: faces fall off from one upper corner across to the
/// other side (the low-key balance). Off in the presets' own look.
const SIDE: ShotLight = dormant(light("side", -80.0, 20.0, 1.8, (0.5, 2.5), 1.0));

const NO_LOOK: LookSettings = LookSettings {
    vignette: 0.0,
    chromatic: 0.0,
    halation: 0.0,
    grain: 0.0,
};

/// Every preset `shot(...)` knows.
///
/// Values follow product-photography practice (round 0 research, `neoblender-renderer/round0`): big scrims placed
/// where flat faces mirror them (soft gradients that show the light's direction and the material), tall strips just
/// outside the frame for edge highlights, a top light for the sheen and the contact shadow, flags by omission (black
/// world), no glow on highlights. Product presets frame the subject's projected box edge to edge (`fill`).
pub fn presets() -> &'static [ShotPreset] {
    const HERO_DARK: &[ShotLight] = &[
        // A large scrim low on the far side: faces turned to the camera mirror it as a top-to-bottom gradient.
        light("key", -40.0, 14.0, 4.0, (5.0, 2.2), 0.0),
        light("top", 170.0, 65.0, 4.0, (5.0, 3.0), -0.3),
        light("strip_l", -105.0, 25.0, 4.0, (0.6, 6.0), 0.5),
        light("strip_r", 110.0, 25.0, 4.0, (0.6, 6.0), 0.2),
        // A small soft kicker from the camera side so the face toward us reads.
        light("kicker", 25.0, 40.0, 5.0, (2.0, 2.0), -1.6),
        OVER,
        SIDE,
    ];
    const HERO_LIGHT: &[ShotLight] = &[
        // Top light almost straight down: the soft contact shadow under the subject.
        light("top", 0.0, 84.0, 3.5, (4.0, 3.5), 0.0),
        light("key", -35.0, 20.0, 4.0, (5.0, 3.5), -0.5),
        light("strip_l", -115.0, 25.0, 4.0, (0.6, 5.0), -0.8),
        light("strip_r", 115.0, 25.0, 4.0, (0.6, 5.0), -1.0),
        OVER,
        SIDE,
    ];
    const FLOAT_LIGHT: &[ShotLight] = &[
        // Directly overhead so the shadow lands under the floating subject.
        light("top", 0.0, 88.0, 3.5, (3.0, 3.0), 0.0),
        light("key", -35.0, 18.0, 4.0, (5.0, 3.5), -0.4),
        light("strip_l", -115.0, 22.0, 4.0, (0.6, 5.0), -0.8),
        light("strip_r", 115.0, 22.0, 4.0, (0.6, 5.0), -1.0),
        OVER,
        SIDE,
    ];
    const GLASS_DARK: &[ShotLight] = &[
        // Dark-field: strips behind the glass, just outside its silhouette, draw every edge white; high enough that the
        // black acrylic floor reflects them out of frame.
        light("strip_l", -150.0, 65.0, 3.0, (0.5, 4.0), 0.8),
        light("strip_r", 150.0, 65.0, 3.0, (0.5, 4.0), 0.6),
        // A panel straight behind, smaller than the silhouette: seen only through the glass, it lights the liquid.
        light("back", 180.0, 0.0, 2.2, (0.7, 1.0), 0.8),
        light("top", 180.0, 72.0, 4.0, (4.0, 3.0), -0.6),
        light("key", 55.0, 22.0, 4.5, (2.5, 3.0), -0.2),
        OVER,
        SIDE,
    ];
    const PACKSHOT: &[ShotLight] = &[
        // E-commerce packshot: a small key far up on one side draws a clean, defined shadow across the white floor;
        // a big soft fill from the camera keeps the shadow side readable; a top light lifts the sweep to white.
        light("key", -50.0, 48.0, 6.0, (0.7, 0.7), 0.0),
        light("fill", 12.0, 12.0, 5.0, (6.0, 4.0), -1.0),
        light("top", 0.0, 84.0, 4.0, (5.0, 4.0), -1.2),
        OVER,
        SIDE,
    ];
    const CINEMATIC: &[ShotLight] = &[
        warm(light("key", 55.0, 30.0, 4.5, (1.2, 1.2), 0.0), 3400.0),
        warm(light("rim", -150.0, 30.0, 3.6, (0.6, 3.5), 1.0), 9000.0),
        warm(light("fill", 5.0, 12.0, 5.0, (4.0, 3.0), -1.7), 5200.0),
        // A pool on the floor behind the subject: separation from the dark.
        warm(light("pool", 180.0, 60.0, 3.5, (3.0, 3.0), -1.4), 4200.0),
        OVER,
        SIDE,
    ];
    const LINEUP: &[ShotLight] = &[
        // A row seen from slightly above: a wide scrim on the far side for the gradient on every back, a top light for
        // the tops, and strips behind on both sides that draw every phone's outline against the black (even a black
        // one).
        light("key", -35.0, 22.0, 4.5, (8.0, 3.0), 0.0),
        light("top", 160.0, 70.0, 4.0, (8.0, 3.0), 0.0),
        light("edge_l", -145.0, 18.0, 3.5, (0.6, 5.0), 1.2),
        light("edge_r", 150.0, 18.0, 3.5, (0.6, 5.0), 1.0),
        light("strip_l", -100.0, 25.0, 4.5, (0.7, 5.0), 0.3),
        light("kicker", 25.0, 45.0, 5.0, (3.0, 2.0), -1.2),
        OVER,
        SIDE,
    ];
    const PRODUCT_LOOK: LookSettings = LookSettings {
        vignette: 0.1,
        chromatic: 0.0,
        halation: 0.0,
        grain: 0.0,
    };
    static PRESETS: std::sync::OnceLock<Vec<ShotPreset>> = std::sync::OnceLock::new();
    PRESETS.get_or_init(|| {
        vec![
            ShotPreset {
                name: "hero_dark",
                summary: "product on black: glossy black floor, scrim gradients on faces, strip-lit edges, 85 mm",
                angle: (30.0, 6.0),
                lens_mm: 85.0,
                fill: 0.88,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Floor,
                backdrop_color: [0.004, 0.004, 0.0045],
                backdrop_roughness: 0.12,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                backdrop_glow: 0.0,
                frame_below: 0.0,
                wall_dist: 3.0,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: HERO_DARK,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.0, 0.0, 0.0],
                view: "agx-punchy",
                exposure: 0.6,
                bloom: 0.0,
                look: PRODUCT_LOOK,
            },
            ShotPreset {
                name: "closeup",
                summary: "product-page close-up on black: long lens, the subject fills the frame and runs out at the bottom, shallow focus",
                angle: (32.0, 4.0),
                lens_mm: 100.0,
                fill: 1.45,
                dof_blur_px: 4.0,
                backdrop: Backdrop::None,
                backdrop_color: [0.004, 0.004, 0.0045],
                backdrop_roughness: 0.12,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                backdrop_glow: 0.0,
                frame_below: 0.0,
                wall_dist: 3.0,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: HERO_DARK,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.0, 0.0, 0.0],
                view: "agx-punchy",
                exposure: 0.6,
                bloom: 0.0,
                look: PRODUCT_LOOK,
            },
            ShotPreset {
                name: "hero_light",
                summary: "product on white: seamless sweep, top light with a soft contact shadow, true colour, 85 mm",
                angle: (25.0, 14.0),
                lens_mm: 85.0,
                fill: 0.82,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Cyc,
                backdrop_color: [0.85, 0.85, 0.85],
                backdrop_roughness: 0.9,
                backdrop_coat: 0.0,
                backdrop_ior: 1.0,
                backdrop_glow: 0.0,
                frame_below: 0.0,
                wall_dist: 3.5,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: HERO_LIGHT,
                env: EnvPreset::Solid,
                env_strength: 0.18,
                env_color: [1.0, 1.0, 1.0],
                view: "neutral",
                exposure: 0.0,
                bloom: 0.0,
                look: NO_LOOK,
            },
            ShotPreset {
                name: "packshot",
                summary: "catalogue packshot: pure white sweep, one clean directional shadow, true colour, 85 mm",
                // Straight on, a little above: a catalogue shows the front (and its label) square to the camera.
                angle: (0.0, 5.0),
                lens_mm: 85.0,
                fill: 0.72,
                dof_blur_px: 0.0,
                backdrop: Backdrop::Cyc,
                backdrop_color: [0.92, 0.92, 0.92],
                backdrop_roughness: 1.0,
                backdrop_coat: 0.0,
                backdrop_ior: 1.0,
                // A lightbox sweep: lights 0.6 stop lower so white plastics keep their shading, the sweep stays white.
                backdrop_glow: 0.15,
                frame_below: 0.0,
                wall_dist: 4.0,
                floor_drop: 0.0,
                key_irradiance: 2.0,
                lights: PACKSHOT,
                // A white world from the open front evens the wall out with the floor.
                env: EnvPreset::Solid,
                env_strength: 0.5,
                env_color: [1.0, 1.0, 1.0],
                // Standard sRGB so the lit sweep clips to pure white while the subject stays just below it.
                view: "standard",
                exposure: -0.45,
                bloom: 0.0,
                look: NO_LOOK,
            },
            ShotPreset {
                name: "float_light",
                summary: "product floating over a white sweep, its soft shadow right below, 85 mm near eye level",
                angle: (24.0, 6.0),
                lens_mm: 85.0,
                fill: 0.92,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Cyc,
                backdrop_color: [0.85, 0.85, 0.85],
                backdrop_roughness: 0.9,
                backdrop_coat: 0.0,
                backdrop_ior: 1.0,
                backdrop_glow: 0.0,
                frame_below: 0.0,
                wall_dist: 3.5,
                floor_drop: 0.2,
                key_irradiance: 3.0,
                lights: FLOAT_LIGHT,
                env: EnvPreset::Solid,
                env_strength: 0.18,
                env_color: [1.0, 1.0, 1.0],
                view: "neutral",
                exposure: 0.0,
                bloom: 0.0,
                look: NO_LOOK,
            },
            ShotPreset {
                name: "glass_dark",
                summary: "glass and liquids on black acrylic: back strips draw every edge, a panel behind lights the liquid, a faint reflection grounds it, 100 mm",
                angle: (18.0, 5.0),
                lens_mm: 100.0,
                fill: 0.84,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Floor,
                backdrop_color: [0.0, 0.0, 0.0],
                backdrop_roughness: 0.07,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                backdrop_glow: 0.0,
                frame_below: 0.35,
                wall_dist: 3.5,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: GLASS_DARK,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.0, 0.0, 0.0],
                view: "agx",
                exposure: 0.4,
                bloom: 0.0,
                look: PRODUCT_LOOK,
            },
            ShotPreset {
                name: "lineup",
                summary: "a row of the subject (copies=, colors=) on black, seen from slightly above, cropped at the bottom",
                angle: (22.0, 20.0),
                lens_mm: 85.0,
                fill: 1.12,
                dof_blur_px: 1.0,
                backdrop: Backdrop::Floor,
                backdrop_color: [0.0, 0.0, 0.0],
                backdrop_roughness: 1.0,
                backdrop_coat: 0.0,
                backdrop_ior: 1.0,
                backdrop_glow: 0.0,
                frame_below: 0.0,
                wall_dist: 3.0,
                floor_drop: 0.0,
                key_irradiance: 3.0,
                lights: LINEUP,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.0, 0.0, 0.0],
                view: "agx-punchy",
                exposure: 0.6,
                bloom: 0.0,
                look: PRODUCT_LOOK,
            },
            ShotPreset {
                name: "cinematic",
                summary: "film still: warm hard key, cold rim, a pool of light behind, dark floor, 50 mm",
                angle: (34.0, 4.0),
                lens_mm: 50.0,
                fill: 0.75,
                dof_blur_px: 2.5,
                backdrop: Backdrop::Floor,
                backdrop_color: [0.03, 0.03, 0.032],
                backdrop_roughness: 0.7,
                backdrop_coat: 0.0,
                backdrop_ior: 1.5,
                backdrop_glow: 0.0,
                frame_below: 0.0,
                wall_dist: 3.0,
                floor_drop: 0.0,
                key_irradiance: 3.5,
                lights: CINEMATIC,
                env: EnvPreset::Solid,
                env_strength: 1.0,
                env_color: [0.002, 0.0025, 0.0035],
                view: "agx-punchy",
                exposure: 0.4,
                bloom: 0.0,
                look: LookSettings {
                    vignette: 0.3,
                    chromatic: 0.08,
                    halation: 0.08,
                    grain: 0.1,
                },
            },
        ]
    })
}

pub fn preset(name: &str) -> Option<&'static ShotPreset> {
    let n = name.trim().to_ascii_lowercase();
    let n = match n.as_str() {
        "dark" | "hero" | "apple_dark" | "product_dark" => "hero_dark",
        "close" | "close_up" | "detail" | "macro" | "closeup_dark" => "closeup",
        "light" | "white" | "apple_light" | "product_light" => "hero_light",
        "pack" | "pack_shot" | "catalog" | "catalogue" | "ecommerce" | "white_packshot" => "packshot",
        "float" | "floating" => "float_light",
        "glass" => "glass_dark",
        "cinema" | "film" | "moody" => "cinematic",
        "row" | "lineup_dark" | "colors" => "lineup",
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
    /// Framing of the shot's own camera (`None` with `cam=`).
    pub framing: Option<ShotFraming>,
    /// `copies=`: the subject repeated side by side (a product line-up), `colors=` for each copy's main material.
    pub copies: u32,
    pub colors: Vec<[f32; 3]>,
    /// `fan=`: degrees each copy turns about its own vertical axis more than the one before (a fanned row whose side
    /// frames catch the light); 0 = all parallel.
    pub fan_deg: f64,
    /// `balance=`: a light balance over the preset's lights (`None` = the preset's own).
    pub balance: Option<&'static LightBalance>,
    /// Every light on at its preset power, dormant ones included and `balance=` ignored: the capture a light sheet
    /// relights into every balance (`balance_gains`).
    pub capture: bool,
}

/// How the shot's own camera frames the subject: from `angle` (azimuth / elevation, degrees, `cam(angle=)`
/// convention) with a `lens_mm` lens, at the distance where the subject's projected box spans `fill` of the frame
/// in its limiting direction (1 = edge to edge; above 1 crops it, as product heroes often do) for a picture of
/// `aspect` (width / height).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShotFraming {
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub lens_mm: f64,
    pub fill: f64,
    pub aspect: f64,
    /// Space kept above the subject, as a fraction of the frame height. The subject sits in the band below it;
    /// when it is taller than the band it is cropped at the bottom, never at the top.
    pub headroom: f64,
}

/// Eye and target that frame `subject` as `f` asks (projected box, not a bounding sphere: a tall phone fills a
/// 16:9 frame's height instead of floating in a sphere's worth of empty space).
pub fn fit_camera(subject: Aabb, f: &ShotFraming) -> (Vec3, Vec3) {
    let corners: Vec<Vec3> = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { subject.min.x } else { subject.max.x },
                if i & 2 == 0 { subject.min.y } else { subject.max.y },
                if i & 4 == 0 { subject.min.z } else { subject.max.z },
            )
        })
        .collect();
    fit_camera_points(subject, &corners, f)
}

/// [`fit_camera`] on the corners of the subject's parts (each object's own box), so a diagonal row is framed by
/// what is there, not by the empty corners of the row's overall box; centred horizontally as the camera sees it.
pub fn fit_camera_points(subject: Aabb, corners: &[Vec3], f: &ShotFraming) -> (Vec3, Vec3) {
    let c = subject.center();
    let (az, el) = (f.azimuth_deg.to_radians(), f.elevation_deg.to_radians());
    let dir = Vec3::new(el.cos() * az.sin(), -el.cos() * az.cos(), el.sin()).normalized();
    let fwd = -dir;
    let right = {
        let r = fwd.cross(Vec3::Z);
        if r.length() < 1e-9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            r.normalized()
        }
    };
    let up = right.cross(fwd);
    let tx = 36.0 / (2.0 * f.lens_mm.max(1.0));
    let ty = tx / f.aspect.max(0.1);
    let extent = |d: f64| {
        let eye = c + dir * d;
        corners
            .iter()
            .map(|&p| {
                let v = p - eye;
                let z = v.dot(fwd);
                if z <= 1e-9 {
                    f64::INFINITY
                } else {
                    (v.dot(right).abs() / (z * tx)).max(v.dot(up).abs() / (z * ty))
                }
            })
            .fold(0.0, f64::max)
    };
    let radius = (subject.diagonal() * 0.5).max(1e-6);
    let fill = f.fill.clamp(0.2, 2.0);
    // Extent falls as the camera backs off: bisect between "inside the box" and "far enough".
    let (mut lo, mut hi) = (radius * 1.001, radius * 2.0);
    while extent(hi) > fill && hi < radius * 1e6 {
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if extent(mid) > fill {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Vertical placement: centre the subject in the band under the headroom, or pin its top under the headroom and
    // crop the bottom when it does not fit. Pan the camera (eye and target together) along its up axis.
    let top = 1.0 - 2.0 * f.headroom.clamp(0.0, 0.4);
    let bottom = -0.94;
    let mut target = c;
    for _ in 0..6 {
        let eye = target + dir * hi;
        let (mut xlo, mut xhi, mut lo, mut hi_y) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for &p in corners {
            let v = p - eye;
            let z = v.dot(fwd).max(1e-9);
            let (x, y) = (v.dot(right) / (z * tx), v.dot(up) / (z * ty));
            xlo = xlo.min(x);
            xhi = xhi.max(x);
            lo = lo.min(y);
            hi_y = hi_y.max(y);
        }
        let shift = if hi_y - lo <= top - bottom {
            0.5 * (lo + hi_y) - 0.5 * (top + bottom)
        } else {
            hi_y - top
        };
        let shift_x = 0.5 * (xlo + xhi);
        if shift.abs() < 1e-4 && shift_x.abs() < 1e-4 {
            break;
        }
        // NDC moves by -shift when the camera pans by shift * depth * t at the subject's depth.
        let depth = (c - eye).dot(fwd).max(1e-9);
        target = target + up * (shift * depth * ty) + right * (shift_x * depth * tx);
    }
    (target + dir * hi, target)
}

impl ShotSpec {
    pub fn light_id(&self, role: &str) -> String {
        format!("{}_{role}", self.id)
    }
    pub fn backdrop_id(&self) -> String {
        format!("{}_backdrop", self.id)
    }
    pub fn light_ids(&self) -> Vec<String> {
        self.active_lights().map(|(l, _)| self.light_id(l.role)).collect()
    }
    /// The preset's lights this shot puts in the scene, with each one's gain (linear RGB on its preset power): the
    /// script's own same-id lights and lights the balance turns off are left out.
    pub fn active_lights(&self) -> impl Iterator<Item = (&'static ShotLight, [f32; 3])> + '_ {
        self.preset
            .lights
            .iter()
            .filter(|l| !self.dropped.iter().any(|d| d == l.role))
            .filter_map(|l| {
                let g = if self.capture {
                    [1.0; 3]
                } else {
                    match self.balance {
                        Some(b) => b.gain(self.preset, l),
                        None if l.dormant => [0.0; 3],
                        None => [1.0; 3],
                    }
                };
                (g.iter().copied().fold(0.0f32, f32::max) > 0.0).then_some((l, g))
            })
    }
}

/// A light balance: gains on a preset's lights by role. Lights not listed keep their power; dormant lights not
/// listed stay off. The same table drives `shot(..., balance=)` and the light sheet (`--lights`), so a cell picked
/// on the sheet is one word in the script.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightBalance {
    pub name: &'static str,
    /// Caption on the light sheet.
    pub label: &'static str,
    pub gains: &'static [(&'static str, [f32; 3])],
    /// Gains on a light set (`hero_light`, `float_light`), when they differ: there the big overhead `top` is the main
    /// light and also lights the sweep, so turning it off greys everything (empty = `gains`).
    pub light_set: &'static [(&'static str, [f32; 3])],
}

impl LightBalance {
    pub fn gain(&self, p: &ShotPreset, l: &ShotLight) -> [f32; 3] {
        let table = if !self.light_set.is_empty() && p.is_light_set() {
            self.light_set
        } else {
            self.gains
        };
        table
            .iter()
            .find(|(r, _)| *r == l.role)
            .map(|(_, g)| *g)
            .unwrap_or(if l.dormant { [0.0; 3] } else { [1.0; 3] })
    }
}

const fn g(v: f32) -> [f32; 3] {
    [v, v, v]
}

/// Every light balance, in light-sheet order. Each reads as a different light at a glance, not a brighter or darker
/// copy of the preset: low key turns the front lights off and keeps a soft light from one upper side and the edges
/// (mostly dark, the product still readable), edges turns the faces down and the strips up (a rim-lit silhouette),
/// top lights from close overhead so faces fall off from top to bottom.
pub fn balances() -> &'static [LightBalance] {
    const B: &[LightBalance] = &[
        LightBalance {
            name: "as_lit",
            label: "as lit",
            gains: &[],
            light_set: &[],
        },
        LightBalance {
            name: "low_key",
            label: "low key",
            gains: &[
                ("side", g(0.25)),
                ("strip_l", g(0.8)),
                ("edge_l", g(0.8)),
                ("strip_r", g(0.3)),
                ("edge_r", g(0.3)),
                ("key", g(0.0)),
                ("top", g(0.0)),
                ("kicker", g(0.0)),
                ("fill", g(0.0)),
            ],
            light_set: &[
                // Only the close side light on the subject: it falls off before the sweep, which drops to grey.
                ("side", g(0.8)),
                ("key", g(0.0)),
                ("top", g(0.22)),
                ("strip_l", g(0.0)),
                ("strip_r", g(0.0)),
            ],
        },
        LightBalance {
            name: "edges",
            label: "edges",
            gains: &[
                ("strip_l", g(3.0)),
                ("strip_r", g(3.0)),
                ("edge_l", g(3.0)),
                ("edge_r", g(3.0)),
                ("rim", g(2.5)),
                ("key", g(0.12)),
                ("top", g(0.2)),
                ("kicker", g(0.0)),
                ("fill", g(0.2)),
            ],
            light_set: &[
                ("strip_l", g(1.6)),
                ("strip_r", g(1.6)),
                ("key", g(0.25)),
                ("top", g(0.5)),
            ],
        },
        LightBalance {
            name: "top",
            label: "top lit",
            gains: &[
                ("over", g(1.5)),
                ("top", g(0.3)),
                ("key", g(0.0)),
                ("kicker", g(0.0)),
                ("fill", g(0.0)),
                ("strip_l", g(0.15)),
                ("strip_r", g(0.15)),
                ("edge_l", g(0.15)),
                ("edge_r", g(0.15)),
            ],
            light_set: &[
                ("over", g(1.2)),
                ("top", g(0.35)),
                ("key", g(0.1)),
                ("strip_l", g(0.2)),
                ("strip_r", g(0.2)),
            ],
        },
        LightBalance {
            name: "warm",
            label: "warm",
            gains: &[
                ("key", [1.15, 0.92, 0.7]),
                ("top", [1.1, 0.9, 0.72]),
                ("fill", [1.1, 0.92, 0.75]),
            ],
            light_set: &[],
        },
        LightBalance {
            name: "cool",
            label: "cool",
            gains: &[
                ("key", [0.8, 0.92, 1.15]),
                ("top", [0.82, 0.93, 1.12]),
                ("strip_l", [0.8, 0.95, 1.2]),
                ("strip_r", [0.8, 0.95, 1.2]),
            ],
            light_set: &[],
        },
    ];
    B
}

/// A balance by name; spaces, hyphens and a few synonyms are accepted ("top lit", "low-key", "rim", "default").
pub fn balance(name: &str) -> Option<&'static LightBalance> {
    let n = name.trim().to_ascii_lowercase().replace([' ', '-'], "_");
    let n = match n.as_str() {
        "default" | "preset" | "none" | "aslit" => "as_lit",
        "lowkey" | "dark" | "moody" => "low_key",
        "rim" | "outline" | "silhouette" | "edge" => "edges",
        "top_lit" | "toplit" | "overhead" => "top",
        other => other,
    };
    balances().iter().find(|b| b.name == n)
}

pub fn balance_names() -> Vec<&'static str> {
    balances().iter().map(|b| b.name).collect()
}

/// Gains that turn a light-sheet capture (`ShotSpec::capture`: every light of the preset at its own power) into
/// `b`, keyed by the scene's light ids (`<shot id>_<role>`).
pub fn balance_gains(spec: &ShotSpec, b: &LightBalance) -> std::collections::BTreeMap<String, [f32; 3]> {
    spec.preset
        .lights
        .iter()
        .filter(|l| !spec.dropped.iter().any(|d| d == l.role))
        .map(|l| (spec.light_id(l.role), b.gain(spec.preset, l)))
        .collect()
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

/// Area-weighted luminance of the subject's base colours (metals count as their reflectance).
pub fn subject_albedo(scene: &Scene, subject: &[String], ev: &EvaluatedFrame) -> f64 {
    let ids: Vec<&String> = if subject.is_empty() {
        ev.object_aabb
            .keys()
            .filter(|id| {
                scene
                    .objects
                    .get(*id)
                    .is_some_and(|o| o.visible && !o.tags.iter().any(|t| t == "floor" || t == "backdrop"))
            })
            .collect()
    } else {
        subject.iter().collect()
    };
    let (mut sum, mut area) = (0.0, 0.0);
    for id in ids {
        let Some(o) = scene.objects.get(id) else { continue };
        let (Some(m), Some(mat)) = (scene.meshes.get(&o.mesh_id), scene.materials.get(&o.material_id)) else {
            continue;
        };
        let a: f64 = m
            .indices
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| Vec3::from_array(m.positions[i as usize]));
                0.5 * (b - a).cross(c - a).length()
            })
            .sum();
        sum += a * luminance(mat.base_color);
        area += a;
    }
    if area > 0.0 {
        sum / area
    } else {
        0.0
    }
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
    // A bright sweep reflects back into pale ceramics and machined metal.
    // Set the background and illumination together. Respect authored colors,
    // unbacked scenes and catalog packshots. Compute the area average once.
    let pale = spec.backdrop != Backdrop::None
        && spec.backdrop_color.is_none()
        && p.name != "packshot"
        && luminance(p.backdrop_color) > 0.5
        && subject_albedo(scene, &spec.subject, ev) > 0.55;
    let separate = pale && p.name == "hero_light";
    let stops = spec.key_stops - if separate { 0.45 } else { 0.0 };
    let key_sign = if spec.key_right { 1.0 } else { -1.0 };

    let mut lights = Vec::with_capacity(p.lights.len());
    for (l, gain) in spec.active_lights() {
        let dir = rig_direction(toward, right, l.azimuth_deg * key_sign, l.elevation_deg);
        let d = l.dist * radius;
        let position = center + dir * d;
        let target = center;
        let (w, mut h) = (l.size.0 * radius, l.size.1 * radius);
        // A light must not reach through the floor: below it, it would graze the floor with a bright streak. Keep
        // its lower edge a little above the floor (shrinking the rectangle's height, its power follows).
        let floor_z = sb.min.z - p.floor_drop * (sb.max.z - sb.min.z);
        let fwd = (target - position).normalized();
        let xa = fwd.cross(Vec3::Z);
        if xa.length() > 1e-6 {
            let ya = (-fwd).cross(xa.normalized());
            let reach = 0.5 * h * ya.z.abs();
            let room = position.z - floor_z - 0.05 * radius;
            if reach > room && ya.z.abs() > 1e-6 {
                h = (2.0 * room / ya.z.abs()).max(0.2 * radius);
            }
        }
        let color = l.kelvin.map(blackbody_rgb).unwrap_or([1.0; 3]);
        let e = p.key_irradiance * 2f64.powf(l.stops + stops) / luminance(color).max(1e-6);
        // The balance's gain: its largest channel scales the power, the rest tints the colour (colours stay <= 1).
        let gmax = gain.iter().copied().fold(0.0f32, f32::max);
        let color = [0, 1, 2].map(|i| color[i] * gain[i] / gmax);
        let e = e * gmax as f64;
        let kind = LightKind::Area {
            position: position.to_array(),
            target: target.to_array(),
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
            let floor_z = sb.min.z - p.floor_drop * height - 0.01 * radius;
            let dist_cam = (center - eye).length();
            let half_fov = (cam.sensor_width_mm / (2.0 * cam.lens_mm)).atan();
            let mesh = match kind {
                Backdrop::Cyc => cyc_mesh(center, toward, right, floor_z, radius, p.wall_dist, dist_cam, half_fov),
                _ => floor_mesh(center, floor_z, radius, dist_cam, half_fov),
            };
            let mut mat = Material::preset("studio_clay");
            mat.name = spec.backdrop_id();
            mat.base_color = if separate {
                [0.25, 0.30, 0.38]
            } else if pale {
                [0.6, 0.605, 0.615]
            } else {
                spec.backdrop_color.unwrap_or(p.backdrop_color)
            };
            mat.roughness = p.backdrop_roughness;
            mat.metallic = 0.0;
            mat.clearcoat = p.backdrop_coat;
            mat.ior = p.backdrop_ior;
            if p.backdrop_glow > 0.0 {
                mat.emission = [1.0; 3];
                mat.emission_strength = p.backdrop_glow;
            }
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
    // Straight runs are cut into steps of about one subject radius: no long sliver triangles.
    let step = radius.max(1e-6);
    let s0 = wall - cove;
    let mut prof: Vec<(f64, f64)> = Vec::new();
    let n_floor = (((s0.max(0.0) + front) / step).ceil() as usize).clamp(2, 400);
    for k in 0..=n_floor {
        prof.push((-front + (s0.max(0.0) + front) * k as f64 / n_floor as f64, 0.0));
    }
    let segs = 24;
    for i in 1..=segs {
        let a = (i as f64 / segs as f64) * PI * 0.5;
        prof.push((s0 + cove * a.sin(), cove * (1.0 - a.cos())));
    }
    let z_cove = cove;
    let n_wall = (((height - z_cove) / step).ceil() as usize).clamp(1, 400);
    for k in 1..=n_wall {
        prof.push((wall, z_cove + (height - z_cove) * k as f64 / n_wall as f64));
    }
    let origin = Vec3::new(center.x, center.y, floor_z);
    let to3 =
        |(ps, pz): (f64, f64), side: f64| (origin + back * ps + right * (side * half_w) + Vec3::Z * pz).to_array();
    // A closed slab: the profile, and the same profile pushed `thick` away from the subject (down under the floor,
    // back behind the wall), swept across the width and capped at both ends, so lint and export checks see a solid.
    let thick = 0.02 * radius;
    let n = prof.len();
    let mut off = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = (prof[i.saturating_sub(1)], prof[(i + 1).min(n - 1)]);
        let (ts, tz) = (b.0 - a.0, b.1 - a.1);
        let l = (ts * ts + tz * tz).sqrt().max(1e-12);
        off.push((prof[i].0 + tz / l * thick, prof[i].1 - ts / l * thick));
    }
    slab_mesh(&prof, &off, &to3, right.cross(back).z < 0.0)
}

/// Closed slab from a front polyline `f` and its offset `o` (same length), swept between sides -1 and +1 by `to3`.
/// `flip` swaps the winding so the front faces the subject.
fn slab_mesh(f: &[(f64, f64)], o: &[(f64, f64)], to3: &dyn Fn((f64, f64), f64) -> [f64; 3], flip: bool) -> TriMesh {
    let n = f.len() as u32;
    // Columns across the width keep the triangles short (no sliver spanning the whole sweep).
    const COLS: u32 = 32;
    let cols = COLS + 1;
    let mut positions = Vec::with_capacity(2 * cols as usize * f.len());
    for c in 0..cols {
        let side = -1.0 + 2.0 * c as f64 / COLS as f64;
        positions.extend(f.iter().map(|&p| to3(p, side)));
        positions.extend(o.iter().map(|&p| to3(p, side)));
    }
    // Vertex index: column c (0 left .. COLS right), layer l (0 front, 1 offset), profile point i.
    let v = |c: u32, l: u32, i: u32| c * 2 * n + l * n + i;
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut quad = |a: u32, b: u32, c: u32, d: u32| {
        indices.push([a, b, c]);
        indices.push([a, c, d]);
    };
    for i in 0..n - 1 {
        // Front and offset surfaces across the width.
        for c in 0..COLS {
            quad(v(c, 0, i), v(c + 1, 0, i), v(c + 1, 0, i + 1), v(c, 0, i + 1));
            quad(v(c, 1, i), v(c, 1, i + 1), v(c + 1, 1, i + 1), v(c + 1, 1, i));
        }
        // End caps: the band between front and offset at each side.
        quad(v(0, 0, i), v(0, 0, i + 1), v(0, 1, i + 1), v(0, 1, i));
        quad(v(COLS, 0, i), v(COLS, 1, i), v(COLS, 1, i + 1), v(COLS, 0, i + 1));
    }
    // The two open ends of the band (front edge of the floor, top edge of the wall).
    for c in 0..COLS {
        quad(v(c, 0, 0), v(c, 1, 0), v(c + 1, 1, 0), v(c + 1, 0, 0));
        quad(v(c, 0, n - 1), v(c + 1, 0, n - 1), v(c + 1, 1, n - 1), v(c, 1, n - 1));
    }
    if flip {
        for t in &mut indices {
            t.swap(1, 2);
        }
    }
    let mut m = TriMesh::new(positions, indices);
    m.compute_normals(60.0);
    m
}

/// A large square floor (a thin closed slab), top face at `floor_z`, wide enough to reach past the frame, as a
/// uniform grid of near-square cells (long or tiny sliver triangles show as streaks on the GPU at grazing angles).
fn floor_mesh(center: Vec3, floor_z: f64, radius: f64, dist_cam: f64, half_fov: f64) -> TriMesh {
    let r = (dist_cam * (1.0 + 3.0 * half_fov.tan()) * 4.0).max(40.0 * radius);
    let thick = 0.02 * radius;
    let n = 64u32;
    let at = |i: u32| -r + 2.0 * r * i as f64 / n as f64;
    let mut positions = Vec::with_capacity(((n + 1) * (n + 1) + 4) as usize);
    for j in 0..=n {
        for i in 0..=n {
            positions.push([center.x + at(i), center.y + at(j), floor_z]);
        }
    }
    let v = |i: u32, j: u32| j * (n + 1) + i;
    let b0 = positions.len() as u32;
    for (x, y) in [(-r, -r), (r, -r), (r, r), (-r, r)] {
        positions.push([center.x + x, center.y + y, floor_z - thick]);
    }
    let mut indices = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1));
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }
    // Bottom and the four sides, joined to the top's border vertices.
    indices.push([b0, b0 + 2, b0 + 1]);
    indices.push([b0, b0 + 3, b0 + 2]);
    let border: [(Vec<u32>, u32, u32); 4] = [
        ((0..=n).map(|i| v(i, 0)).collect(), b0, b0 + 1),
        ((0..=n).map(|j| v(n, j)).collect(), b0 + 1, b0 + 2),
        ((0..=n).rev().map(|i| v(i, n)).collect(), b0 + 2, b0 + 3),
        ((0..=n).rev().map(|j| v(0, j)).collect(), b0 + 3, b0),
    ];
    for (edge, lo, hi) in border.iter() {
        // Fan each side from its two bottom corners: first half to `lo`, second half to `hi`.
        let m = edge.len() - 1;
        for k in 0..m {
            let corner = if k < m / 2 { *lo } else { *hi };
            indices.push([edge[k], corner, edge[k + 1]]);
        }
        indices.push([edge[m / 2], *lo, *hi]);
    }
    let mut m = TriMesh::new(positions, indices);
    m.compute_normals(30.0);
    m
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
    fn fit_camera_fills_the_limiting_side() {
        // A phone standing up, seen from the front with a 16:9 frame: its height is the limit.
        let b = Aabb {
            min: Vec3::new(-0.036, -0.004, 0.0),
            max: Vec3::new(0.036, 0.004, 0.147),
        };
        let f = ShotFraming {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            lens_mm: 85.0,
            fill: 0.9,
            aspect: 16.0 / 9.0,
            headroom: 0.0,
        };
        let (eye, target) = fit_camera(b, &f);
        let d = (eye - target).length();
        // Half height 0.0735 at the near face (d - 0.004) spans 0.9 of the half frame height.
        let ty = 36.0 / (2.0 * 85.0) / (16.0 / 9.0);
        let got = 0.0735 / ((d - 0.004) * ty);
        assert!((got - 0.9).abs() < 1e-6, "{got}");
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
        let face = |t: usize| {
            let [a, b, c] = m.indices[t].map(|i| Vec3::from_array(m.positions[i as usize]));
            (b - a).cross(c - a).normalized()
        };
        // The first triangle is the front of the floor: up. Each profile segment adds 8 triangles; the front of the
        // last segment is the wall, facing the camera (at -Y).
        assert!(face(0).z > 0.9, "{:?}", face(0));
        // Per profile segment: 2 triangles per column front and back, plus 4 for the end caps.
        let per = 4 * 32 + 4;
        let segments = (m.indices.len() - 4 * 32) / per;
        let wall = face(per * (segments - 1));
        assert!(wall.y < -0.9, "{wall:?}");
        let f = floor_mesh(Vec3::ZERO, 0.0, 1.0, 8.0, 0.2);
        assert!(f.normals[0][2] > 0.99);
        assert!(f.topology_stats().watertight, "floor is closed");
        assert!(m.topology_stats().watertight, "cyc is closed");
    }
}
