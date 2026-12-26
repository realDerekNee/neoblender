use crate::anim::{AnimTrack, Constraint, Rig, Timeline};
use crate::math::{Mat4, Quat, Vec3};
use crate::mesh::TriMesh;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Units {
    Meters,
    Centimeters,
    Millimeters,
    Inches,
    Feet,
}

impl Default for Units {
    fn default() -> Self {
        Self::Meters
    }
}

impl Units {
    pub fn to_meters_scale(self) -> f64 {
        match self {
            Self::Meters => 1.0,
            Self::Centimeters => 0.01,
            Self::Millimeters => 0.001,
            Self::Inches => 0.0254,
            Self::Feet => 0.3048,
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "m" | "meter" | "meters" | "metre" | "metres" => Some(Self::Meters),
            "cm" | "centimeter" | "centimeters" => Some(Self::Centimeters),
            "mm" | "millimeter" | "millimeters" => Some(Self::Millimeters),
            "in" | "inch" | "inches" => Some(Self::Inches),
            "ft" | "foot" | "feet" => Some(Self::Feet),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProceduralTex {
    None,
    Noise {
        scale: f32,
        detail: f32,
        color2: [f32; 3],
    },
    Checker {
        scale: f32,
        color2: [f32; 3],
    },
    WoodGrain {
        scale: f32,
        ring_scale: f32,
        color2: [f32; 3],
    },
    Marble {
        scale: f32,
        color2: [f32; 3],
    },
    BrushedMetal {
        scale: f32,
        strength: f32,
    },
    /// Fine grain (frosted glass, bead-blasted metal): the surface is cut into cells of 1/scale and each cell's
    /// colour is the base times 1 + amount * (2 r - 1), r random per cell, so the mean colour stays the base. No bump.
    Grain {
        scale: f32,
        amount: f32,
    },
}

impl Default for ProceduralTex {
    fn default() -> Self {
        Self::None
    }
}

/// A linear-sampled image and its original UV transform. The path names the
/// lossless source image (not a per-triangle color approximation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageMap {
    pub path: String,
    pub transform: [f32; 9],
    pub wrap_s: u32,
    pub wrap_t: u32,
    pub flip_y: bool,
    pub srgb: bool,
    #[serde(default)]
    pub channel: u32,
    #[serde(default)]
    pub uv_set: u32,
    #[serde(default)]
    pub nearest: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialMaps {
    pub base_color: Option<ImageMap>,
    pub roughness: Option<ImageMap>,
    pub metallic: Option<ImageMap>,
    pub emissive: Option<ImageMap>,
    pub alpha: Option<ImageMap>,
    pub normal: Option<ImageMap>,
    pub ao: Option<ImageMap>,
    #[serde(default = "default_normal_scale")]
    pub normal_scale: [f32; 2],
    #[serde(default = "default_ao_strength")]
    pub ao_strength: f32,
    #[serde(default)]
    pub alpha_test: f32,
    #[serde(default)]
    pub transparent: bool,
    #[serde(default)]
    pub unlit: bool,
    /// glTF occlusion semantics: `ao` only darkens indirect (ambient) light, which a path tracer already
    /// computes, so the map is kept for export but not applied when rendering (Cycles ignores glTF
    /// occlusion the same way). `false` keeps the captured three.js behaviour (albedo modulation).
    #[serde(default, skip_serializing_if = "is_false")]
    pub ao_indirect_only: bool,
}
impl MaterialMaps {
    /// Every bound texture, including occlusion maps used only on export.
    pub fn images(&self) -> impl Iterator<Item = &ImageMap> {
        [
            &self.base_color,
            &self.roughness,
            &self.metallic,
            &self.emissive,
            &self.alpha,
            &self.normal,
            &self.ao,
        ]
        .into_iter()
        .flatten()
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}
fn default_normal_scale() -> [f32; 2] {
    [1., 1.]
}
fn default_ao_strength() -> f32 {
    1.
}
impl Default for MaterialMaps {
    fn default() -> Self {
        Self {
            base_color: None,
            roughness: None,
            metallic: None,
            emissive: None,
            alpha: None,
            normal: None,
            ao: None,
            normal_scale: default_normal_scale(),
            ao_strength: default_ao_strength(),
            alpha_test: 0.,
            transparent: false,
            unlit: false,
            ao_indirect_only: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub ior: f32,
    pub transmission: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub alpha: f32,
    #[serde(default)]
    pub procedural: ProceduralTex,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maps: Option<MaterialMaps>,
    /// Captured physical material thickness in source world units. None is
    /// the original NeoBlender solid-interface semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thickness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attenuation_distance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attenuation_color: Option<[f32; 3]>,
    /// Principled BSDF `Anisotropic` (0..1) with Blender's default tangent (radial about the
    /// object Z axis in generated coordinates); applies to the metallic and specular GGX lobes.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub anisotropic: f32,
    /// Blender node graph driving Principled inputs (captured bpy materials).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<NoiseGraph>,
    /// Ray types that do not see surfaces with this material ([`RayVisibility`] bits). Set by the renderers on a copy
    /// for objects with a restricted [`Scene::ray_visibility`]; scripts leave it 0 (seen by every ray).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub ray_hidden: u32,
    /// Strength of a procedural texture's bump (Blender Bump node `Strength`); None keeps the texture's own, 0 turns
    /// the bump off (a fine grain in the colour only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump_strength: Option<f32>,
}

/// A captured Blender shader-node graph: Texture Coordinate (Object) -> Mapping (Point) ->
/// Noise Texture (3D fBM, normalized) whose `Fac` drives Principled Roughness (optionally
/// through a linear Map Range) and/or a Bump node on the Principled Normal. Evaluated
/// per shading point with the Cycles node math (`cycles_tex`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoiseGraph {
    pub mapping_location: [f32; 3],
    pub mapping_scale: [f32; 3],
    pub noise_scale: f32,
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    /// Fac -> Roughness through Map Range (from_min, from_max, to_min, to_max, clamp).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_map: Option<NoiseMapRange>,
    /// Fac -> Principled Roughness directly (no Map Range).
    #[serde(default)]
    pub roughness_direct: bool,
    /// Fac -> Bump Height; Bump Normal -> Principled Normal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump: Option<NoiseBump>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseMapRange {
    pub from_min: f32,
    pub from_max: f32,
    pub to_min: f32,
    pub to_max: f32,
    pub clamp: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseBump {
    pub strength: f32,
    pub distance: f32,
    pub filter_width: f32,
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

impl Default for Material {
    fn default() -> Self {
        Self::preset("studio_clay")
    }
}

impl Material {
    /// Nominal Beer–Lambert transmittance for a captured Three.js physical slab.
    /// This is the source material's thickness hint, not a measured solid path length.
    pub fn nominal_transmittance(&self) -> [f32; 3] {
        match (self.thickness, self.attenuation_distance, self.attenuation_color) {
            (Some(t), Some(d), Some(c)) if t > 0. && d.is_finite() && d > 0. => c.map(|v| v.clamp(0., 1.).powf(t / d)),
            _ => [1.; 3],
        }
    }
}

#[cfg(test)]
mod capture_material_tests {
    use super::*;

    #[test]
    fn nominal_absorption_preserves_legacy_and_thin_wall() {
        let mut material = Material::default();
        material.attenuation_distance = Some(2.);
        material.attenuation_color = Some([0.25, 0.5, 1.]);
        assert_eq!(material.nominal_transmittance(), [1.; 3]);
        material.thickness = Some(0.);
        assert_eq!(material.nominal_transmittance(), [1.; 3]);
        material.thickness = Some(4.);
        assert_eq!(material.nominal_transmittance(), [0.0625, 0.25, 1.]);
    }
    #[test]
    fn preset_names_are_all_real_presets() {
        let clay = Material::preset("studio_clay");
        for &n in Material::PRESET_NAMES {
            let mut m = Material::preset(n);
            m.name = clay.name.clone();
            let is_clay = matches!(n, "studio_clay" | "clay" | "default");
            assert_eq!(format!("{m:?}") == format!("{clay:?}"), is_clay, "{n}");
        }
        assert!(Material::is_preset("Gold") && !Material::is_preset("gld"));
    }
}

impl Material {
    /// Every name [`Material::preset`] knows (lower case, aliases included); anything else gets the default clay.
    pub const PRESET_NAMES: &'static [&'static str] = &[
        "studio_clay",
        "clay",
        "default",
        "brushed_aluminum",
        "aluminum",
        "brushed_steel",
        "steel",
        "titanium",
        "chrome",
        "mirror",
        "gold",
        "copper",
        "bronze",
        "matte_black",
        "anodized_black",
        "matte_white",
        "plaster",
        "matte_plastic",
        "plastic",
        "glossy_ceramic",
        "ceramic",
        "porcelain",
        "car_paint",
        "lacquer",
        "rubber",
        "tire",
        "oak_wood",
        "oak",
        "wood",
        "walnut",
        "dark_wood",
        "marble",
        "concrete",
        "stone",
        "checker",
        "grid_floor",
        "clear_glass",
        "glass",
        "frosted_glass",
        "emissive_cyan",
        "neon_cyan",
        "emissive_warm",
        "warm_led",
        "emissive_magenta",
        "neon_pink",
        "fabric",
        "velvet",
        // Studio library (measured metal reflectance, physicallybased.info; dielectric values from product
        // photography practice). Made for `shot(...)` but usable anywhere.
        "anodized_aluminum",
        "space_black",
        "space_gray_aluminum",
        "polished_aluminum",
        "stainless_steel",
        "satin_titanium",
        "polished_gold",
        "rose_gold",
        "polished_silver",
        "sapphire",
        "optical_glass",
        "matte_glass",
        "opal_glass",
        "black_glass",
        "white_ceramic",
        "soft_touch",
        "gloss_plastic",
        "silicone",
        "knit_fabric",
        "leather",
    ];

    pub fn is_preset(name: &str) -> bool {
        Self::PRESET_NAMES.contains(&name.to_ascii_lowercase().as_str())
    }

    pub fn preset(name: &str) -> Self {
        let base = Self {
            name: name.to_string(),
            base_color: [0.72, 0.74, 0.78],
            metallic: 0.0,
            roughness: 0.45,
            ior: 1.45,
            transmission: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            emission: [0.0, 0.0, 0.0],
            emission_strength: 0.0,
            alpha: 1.0,
            procedural: ProceduralTex::None,
            maps: None,
            thickness: None,
            attenuation_distance: None,
            attenuation_color: None,
            anisotropic: 0.0,
            graph: None,
            ray_hidden: 0,
            bump_strength: None,
        };
        match name.to_ascii_lowercase().as_str() {
            "studio_clay" | "clay" | "default" => base,
            "brushed_aluminum" | "aluminum" => Self {
                base_color: [0.84, 0.86, 0.89],
                metallic: 0.96,
                roughness: 0.24,
                procedural: ProceduralTex::BrushedMetal {
                    scale: 40.0,
                    strength: 0.12,
                },
                ..base
            },
            "brushed_steel" | "steel" => Self {
                base_color: [0.64, 0.67, 0.72],
                metallic: 0.94,
                roughness: 0.28,
                procedural: ProceduralTex::BrushedMetal {
                    scale: 35.0,
                    strength: 0.15,
                },
                ..base
            },
            "titanium" => Self {
                base_color: [0.54, 0.52, 0.50],
                metallic: 0.92,
                roughness: 0.30,
                ..base
            },
            "chrome" | "mirror" => Self {
                base_color: [0.95, 0.96, 0.98],
                metallic: 1.0,
                roughness: 0.04,
                ..base
            },
            "gold" => Self {
                base_color: [0.94, 0.74, 0.30],
                metallic: 1.0,
                roughness: 0.16,
                ..base
            },
            "copper" | "bronze" => Self {
                base_color: [0.85, 0.46, 0.32],
                metallic: 0.96,
                roughness: 0.22,
                ..base
            },
            "matte_black" | "anodized_black" => Self {
                base_color: [0.07, 0.075, 0.085],
                metallic: 0.75,
                roughness: 0.38,
                ..base
            },
            "matte_white" | "plaster" => Self {
                base_color: [0.91, 0.90, 0.88],
                metallic: 0.0,
                roughness: 0.68,
                ..base
            },
            "matte_plastic" | "plastic" => Self {
                base_color: [0.22, 0.48, 0.85],
                metallic: 0.0,
                roughness: 0.42,
                ..base
            },
            "glossy_ceramic" | "ceramic" | "porcelain" => Self {
                base_color: [0.94, 0.93, 0.90],
                metallic: 0.0,
                roughness: 0.10,
                clearcoat: 0.85,
                clearcoat_roughness: 0.05,
                ..base
            },
            "car_paint" | "lacquer" => Self {
                base_color: [0.78, 0.10, 0.12],
                metallic: 0.35,
                roughness: 0.20,
                clearcoat: 1.0,
                clearcoat_roughness: 0.03,
                ..base
            },
            "rubber" | "tire" => Self {
                base_color: [0.06, 0.06, 0.065],
                metallic: 0.0,
                roughness: 0.82,
                ..base
            },
            "oak_wood" | "oak" | "wood" => Self {
                base_color: [0.64, 0.44, 0.25],
                metallic: 0.0,
                roughness: 0.48,
                procedural: ProceduralTex::WoodGrain {
                    scale: 5.0,
                    ring_scale: 12.0,
                    color2: [0.42, 0.26, 0.13],
                },
                ..base
            },
            "walnut" | "dark_wood" => Self {
                base_color: [0.34, 0.21, 0.13],
                metallic: 0.0,
                roughness: 0.40,
                procedural: ProceduralTex::WoodGrain {
                    scale: 6.0,
                    ring_scale: 14.0,
                    color2: [0.18, 0.10, 0.06],
                },
                ..base
            },
            "marble" => Self {
                base_color: [0.92, 0.91, 0.89],
                metallic: 0.0,
                roughness: 0.15,
                clearcoat: 0.4,
                procedural: ProceduralTex::Marble {
                    scale: 4.0,
                    color2: [0.58, 0.59, 0.62],
                },
                ..base
            },
            "concrete" | "stone" => Self {
                base_color: [0.52, 0.53, 0.54],
                metallic: 0.0,
                roughness: 0.85,
                procedural: ProceduralTex::Noise {
                    scale: 8.0,
                    detail: 4.0,
                    color2: [0.38, 0.39, 0.40],
                },
                ..base
            },
            "checker" | "grid_floor" => Self {
                base_color: [0.78, 0.79, 0.81],
                metallic: 0.0,
                roughness: 0.55,
                procedural: ProceduralTex::Checker {
                    scale: 2.0,
                    color2: [0.32, 0.34, 0.38],
                },
                ..base
            },
            "clear_glass" | "glass" => Self {
                base_color: [0.95, 0.98, 1.0],
                metallic: 0.0,
                roughness: 0.03,
                ior: 1.52,
                transmission: 0.96,
                alpha: 0.25,
                ..base
            },
            "frosted_glass" => Self {
                base_color: [0.92, 0.96, 0.99],
                metallic: 0.0,
                roughness: 0.28,
                ior: 1.50,
                transmission: 0.85,
                alpha: 0.45,
                ..base
            },
            "emissive_cyan" | "neon_cyan" => Self {
                base_color: [0.15, 0.92, 1.0],
                roughness: 0.2,
                emission: [0.15, 0.92, 1.0],
                emission_strength: 6.0,
                ..base
            },
            "emissive_warm" | "warm_led" => Self {
                base_color: [1.0, 0.78, 0.45],
                roughness: 0.2,
                emission: [1.0, 0.78, 0.45],
                emission_strength: 5.0,
                ..base
            },
            "emissive_magenta" | "neon_pink" => Self {
                base_color: [1.0, 0.20, 0.65],
                roughness: 0.2,
                emission: [1.0, 0.20, 0.65],
                emission_strength: 6.0,
                ..base
            },
            "fabric" | "velvet" => Self {
                base_color: [0.24, 0.30, 0.42],
                metallic: 0.0,
                roughness: 0.92,
                ..base
            },
            // --- Studio library ---
            // Bead-blasted anodized aluminum (a colour via color=: the dye shifts the metal's reflectance).
            "anodized_aluminum" => Self {
                base_color: [0.86, 0.87, 0.88],
                metallic: 1.0,
                roughness: 0.34,
                ..base
            },
            // Dark anodized aluminum: a low, slightly cool metallic reflectance.
            "space_black" => Self {
                base_color: [0.055, 0.056, 0.062],
                metallic: 1.0,
                roughness: 0.36,
                ..base
            },
            // Space grey anodized aluminum, bead-blasted (watch and laptop cases): dark metal, soft broad highlights.
            "space_gray_aluminum" => Self {
                base_color: [0.30, 0.31, 0.33],
                metallic: 1.0,
                roughness: 0.48,
                ..base
            },
            // Aluminum F0 (0.913, 0.922, 0.924).
            "polished_aluminum" => Self {
                base_color: [0.913, 0.922, 0.924],
                metallic: 1.0,
                roughness: 0.06,
                ..base
            },
            "stainless_steel" => Self {
                base_color: [0.672, 0.637, 0.585],
                metallic: 1.0,
                roughness: 0.1,
                ..base
            },
            // Titanium F0 (0.616, 0.582, 0.544), satin finish.
            "satin_titanium" => Self {
                base_color: [0.616, 0.582, 0.544],
                metallic: 1.0,
                roughness: 0.26,
                ..base
            },
            // Gold F0 (1.0, 0.766, 0.336).
            "polished_gold" => Self {
                base_color: [1.0, 0.766, 0.336],
                metallic: 1.0,
                roughness: 0.08,
                ..base
            },
            "rose_gold" => Self {
                base_color: [0.96, 0.66, 0.56],
                metallic: 1.0,
                roughness: 0.12,
                ..base
            },
            // Silver F0 (0.972, 0.960, 0.915).
            "polished_silver" => Self {
                base_color: [0.972, 0.96, 0.915],
                metallic: 1.0,
                roughness: 0.05,
                ..base
            },
            // Sapphire crystal (watch glass, camera covers): IOR 1.77, perfectly clear.
            "sapphire" => Self {
                base_color: [1.0, 1.0, 1.0],
                roughness: 0.0,
                ior: 1.77,
                transmission: 1.0,
                ..base
            },
            // Clear optical glass (bottles, lenses): IOR 1.52, fully transmissive and fully opaque to alpha tricks.
            "optical_glass" => Self {
                base_color: [1.0, 1.0, 1.0],
                roughness: 0.0,
                ior: 1.52,
                transmission: 1.0,
                ..base
            },
            // Etched (matte) glass back of a phone: opaque, coloured through color=, soft satin highlight.
            "matte_glass" => Self {
                base_color: [0.62, 0.63, 0.64],
                roughness: 0.34,
                ior: 1.5,
                clearcoat: 0.25,
                clearcoat_roughness: 0.35,
                ..base
            },
            // Frosted (acid-etched) bottle glass, as skincare bottles: all light passes through a rough surface, so
            // the glass reads milky and translucent, edges and thin parts glow. `matte_glass` is the opaque phone back.
            "opal_glass" => Self {
                base_color: [0.88, 0.88, 0.87],
                roughness: 0.32,
                ior: 1.5,
                transmission: 1.0,
                ..base
            },
            // Glossy black glass (a screen that is off, piano black): almost no diffuse, a perfect coat.
            "black_glass" => Self {
                base_color: [0.004, 0.004, 0.005],
                roughness: 0.3,
                ior: 1.5,
                clearcoat: 1.0,
                clearcoat_roughness: 0.01,
                ..base
            },
            "white_ceramic" => Self {
                base_color: [0.86, 0.86, 0.85],
                roughness: 0.3,
                clearcoat: 1.0,
                clearcoat_roughness: 0.04,
                ..base
            },
            // Soft-touch black plastic (matte, no shine at the edges).
            "soft_touch" => Self {
                base_color: [0.028, 0.028, 0.03],
                roughness: 0.68,
                ..base
            },
            // Glossy white plastic (earbuds, cases).
            "gloss_plastic" => Self {
                base_color: [0.84, 0.84, 0.83],
                roughness: 0.22,
                clearcoat: 0.6,
                clearcoat_roughness: 0.06,
                ..base
            },
            "silicone" => Self {
                base_color: [0.42, 0.44, 0.47],
                roughness: 0.55,
                ..base
            },
            "knit_fabric" => Self {
                base_color: [0.30, 0.30, 0.31],
                roughness: 0.96,
                procedural: ProceduralTex::Noise {
                    scale: 1400.0,
                    detail: 1.0,
                    color2: [0.255, 0.255, 0.265],
                },
                ..base
            },
            "leather" => Self {
                base_color: [0.36, 0.18, 0.08],
                roughness: 0.52,
                clearcoat: 0.2,
                clearcoat_roughness: 0.3,
                ..base
            },
            _ => base,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub translation: [f64; 3],
    pub rotation_deg: [f64; 3],
    pub scale: [f64; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        translation: [0.0, 0.0, 0.0],
        rotation_deg: [0.0, 0.0, 0.0],
        scale: [1.0, 1.0, 1.0],
    };

    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_trs(
            Vec3::from_array(self.translation),
            Quat::from_euler_xyz_deg(self.rotation_deg),
            Vec3::from_array(self.scale),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigAttachment {
    pub rig_id: String,
    /// Some(bone_name) => rigid bind to bone; None => smooth distance-based skinning to rig.
    pub bone_name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneObject {
    pub id: String,
    pub mesh_id: String,
    pub material_id: String,
    pub transform: Transform,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub rig_attach: Option<RigAttachment>,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default = "default_collection")]
    pub collection: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

fn default_true() -> bool {
    true
}
fn default_collection() -> String {
    "Scene".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LightKind {
    Sun {
        direction: [f64; 3],
        angle_deg: f64,
    },
    Area {
        position: [f64; 3],
        target: [f64; 3],
        size: [f64; 2],
    },
    Point {
        position: [f64; 3],
        radius: f64,
    },
    Spot {
        position: [f64; 3],
        target: [f64; 3],
        spot_deg: f64,
        blend: f64,
    },
}

/// Which rays see an object or a light: Cycles' Ray Visibility (`visible_camera`, `visible_diffuse`,
/// `visible_glossy`, `visible_transmission`, `visible_shadow`). All on by default. A diffuse/glossy/transmission ray
/// is the one leaving a surface through that kind of lobe; it also decides whether the surface takes an emitter's or
/// a light's direct light through that lobe. `shadow` off: the thing casts no shadow (shadow rays pass through it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RayVisibility {
    #[serde(default = "default_true")]
    pub camera: bool,
    #[serde(default = "default_true")]
    pub diffuse: bool,
    #[serde(default = "default_true")]
    pub glossy: bool,
    #[serde(default = "default_true")]
    pub transmission: bool,
    #[serde(default = "default_true")]
    pub shadow: bool,
}

impl Default for RayVisibility {
    fn default() -> Self {
        Self {
            camera: true,
            diffuse: true,
            glossy: true,
            transmission: true,
            shadow: true,
        }
    }
}

impl RayVisibility {
    pub const CAMERA: u32 = 1;
    pub const DIFFUSE: u32 = 2;
    pub const GLOSSY: u32 = 4;
    pub const TRANSMISSION: u32 = 8;
    pub const SHADOW: u32 = 16;
    pub const ALL: u32 = 31;

    pub fn is_all(&self) -> bool {
        self.bits() == Self::ALL
    }

    /// One bit per ray type that sees the thing (`CAMERA` .. `SHADOW`).
    pub fn bits(&self) -> u32 {
        (self.camera as u32) * Self::CAMERA
            | (self.diffuse as u32) * Self::DIFFUSE
            | (self.glossy as u32) * Self::GLOSSY
            | (self.transmission as u32) * Self::TRANSMISSION
            | (self.shadow as u32) * Self::SHADOW
    }

    pub fn from_bits(b: u32) -> Self {
        Self {
            camera: b & Self::CAMERA != 0,
            diffuse: b & Self::DIFFUSE != 0,
            glossy: b & Self::GLOSSY != 0,
            transmission: b & Self::TRANSMISSION != 0,
            shadow: b & Self::SHADOW != 0,
        }
    }

    /// Ray type names as in the DSL (`camera diffuse glossy transmission shadow`).
    pub const NAMES: [(&'static str, u32); 5] = [
        ("camera", Self::CAMERA),
        ("diffuse", Self::DIFFUSE),
        ("glossy", Self::GLOSSY),
        ("transmission", Self::TRANSMISSION),
        ("shadow", Self::SHADOW),
    ];
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub id: String,
    pub kind: LightKind,
    pub color: [f32; 3],
    pub energy: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvPreset {
    StudioSoftbox,
    Overcast,
    Sunset,
    NightNeon,
    DarkStudio,
    Solid,
    /// Physical clear sky for the scene's sun ([`Environment::sky`]).
    Sky,
}

impl Default for EnvPreset {
    fn default() -> Self {
        Self::StudioSoftbox
    }
}

fn default_fog_color() -> [f32; 3] {
    [0.85, 0.90, 0.96]
}

pub const FOG_GRID: [usize; 3] = [160, 104, 96];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Liquid {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interfaces: Option<Box<crate::Interfaces>>,
    pub center: [f32; 3],
    pub size: [f32; 3],
    pub shell_center: [f32; 3],
    pub shell_size: [f32; 3],
    pub scatter: [f32; 3],
    pub absorb: [f32; 3],
    pub g: f32,
    pub guide: Option<[f32; 3]>,
    pub ior: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FogBox {
    /// X fastest, sampled at cell centers. Empty means analytic density.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub voxels: Vec<u8>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub steps: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub liquid: Option<Liquid>,
    /// World-space, axis-aligned, full extents in scene units.
    pub center: [f32; 3],
    pub size: [f32; 3],
    /// Zero gives constant density. Positive frequencies enable drifting smoke.
    pub smoke_scale: f32,
    pub phase: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    pub preset: EnvPreset,
    pub strength: f32,
    pub bg_color: [f32; 3],
    pub hdri_path: Option<String>,
    /// Rotation of the HDRI about +Z in degrees, as Blender's Mapping node `Rotation Z` on the world vector
    /// (positive turns the image clockwise seen from above).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub hdri_rotation_deg: f32,
    /// Camera-visible background independent of world lighting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_background: Option<[f32; 3]>,
    /// Camera-projected source background (texture/cube/sky).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_background_map: Option<ImageMap>,
    /// Source raster depth fog, not a physical scattering volume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster_fog: Option<RasterFog>,
    /// Optional source-raster lighting replay, independent of physical world radiance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster_lighting: Option<RasterLighting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom: Option<BloomSettings>,
    /// Additional phase-sampled volume continuations, on top of direct single scattering.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub volume_bounces: u32,
    /// Without a box, fog fills the world as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog_box: Option<FogBox>,
    /// Peak scattering density (0.0 disables volumetrics).
    #[serde(default)]
    pub fog_density: f32,
    /// RGB scattering coefficient multiplier (Cycles Volume Scatter `Color`).
    #[serde(default = "default_fog_color")]
    pub fog_color: [f32; 3],
    /// Henyey-Greenstein phase anisotropy in [-0.95, 0.95] (0 = isotropic, >0 = forward god-rays).
    #[serde(default)]
    pub fog_anisotropy: f32,
    /// Physical sky settings for `preset: sky` (`env("sky")`); the renderer bakes them into the world map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky: Option<Sky>,
    /// Aerial perspective of still renders: distant surfaces fade toward the world's horizon colour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub haze: Option<Haze>,
    /// `look(...)`: lens and film stages applied to the finished path-traced picture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<LookSettings>,
    /// The scene's own display grade (view transform and exposure), e.g. from `shot(...)`; render options given
    /// on the command line or in an MCP call win over it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<Grade>,
}

/// Display grade carried by the scene: what a render uses when the caller does not choose a view transform or an
/// exposure itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Grade {
    /// View transform name as the renderer parses it (`agx`, `agx-punchy`, `neutral`, `standard`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<String>,
    /// Exposure in stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f32>,
}

/// A clear sky lit by one sun (see [`crate::sky`]): Rayleigh air, Mie aerosol and ozone, with multiple scattering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sky {
    /// Unit vector toward the sun (Z up): the scene's sun light reversed. Set from that light by the DSL.
    pub sun_dir: [f64; 3],
    /// Turbidity (Preetham's scale through the Angstrom relation): 1 clean air (Rayleigh only), 1.2 very clean (about
    /// Blender's Sky Texture at `aerosol_density=1`), 2 clear, 3 light haze, 6 hazy, 10 very hazy.
    pub turbidity: f32,
    /// Lambert albedo (linear RGB) of the ground below the horizon; it also lights the sky from below.
    pub ground_albedo: [f32; 3],
}

impl Default for Sky {
    fn default() -> Self {
        Self {
            // 45 deg up in the south-east.
            sun_dir: [0.5, -0.5, std::f64::consts::FRAC_1_SQRT_2],
            turbidity: 1.2,
            ground_albedo: [0.3, 0.3, 0.3],
        }
    }
}

/// Exponential haze and ground fog over the ground plane z = 0, in scene units (metres). Optical depth along a
/// camera ray integrates `3.912 / visibility * exp(-z / height)` for each layer; a surface keeps `exp(-depth)` of
/// its light and takes the rest from the world's horizon colour in that direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Haze {
    /// Meteorological visibility of the haze at z = 0 (2 % contrast left at that distance); 0 = no haze.
    pub visibility: f32,
    /// Scale height of the haze.
    pub height: f32,
    /// Visibility inside the ground fog at z = 0; 0 = no ground fog.
    pub fog_visibility: f32,
    /// Scale height of the ground fog.
    pub fog_height: f32,
}

/// `look(...)`: lens (chromatic aberration, vignetting) then film (halation, grain) on the finished picture
/// (`neoblender_render::look`). Every amount is 0..1, 0 = off.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookSettings {
    pub vignette: f32,
    pub chromatic: f32,
    pub halation: f32,
    pub grain: f32,
}

impl LookSettings {
    /// Preset names `look(...)` accepts: `subtle` (also the default of `look()`) and `cinema`.
    pub const PRESET_NAMES: &'static [&'static str] = &["subtle", "cinema"];

    pub fn preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "subtle" | "default" => Some(Self {
                vignette: 0.2,
                chromatic: 0.0,
                halation: 0.15,
                grain: 0.15,
            }),
            "cinema" | "film" | "cinematic" => Some(Self {
                vignette: 0.35,
                chromatic: 0.3,
                halation: 0.5,
                grain: 0.3,
            }),
            _ => None,
        }
    }

    pub fn is_off(&self) -> bool {
        self.vignette <= 0.0 && self.chromatic <= 0.0 && self.halation <= 0.0 && self.grain <= 0.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RasterLighting {
    /// Diffuse-only ambient incoming radiance (source irradiance / pi).
    pub ambient: [f32; 3],
    /// Source material emission contributes to visible pixels rather than lighting other surfaces.
    #[serde(default)]
    pub emission_visible_only: bool,
    /// Rough opaque surfaces receive direct illumination and traced shadows;
    /// ideal specular and dielectric paths still trace. Source-light replay only.
    #[serde(default)]
    pub direct_rough: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BloomSettings {
    pub threshold: f32,
    pub strength: f32,
    pub radius: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RasterFog {
    pub color: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub density: f32,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            preset: EnvPreset::StudioSoftbox,
            strength: 1.0,
            bg_color: [0.09, 0.10, 0.12],
            hdri_path: None,
            hdri_rotation_deg: 0.0,
            camera_background: None,
            camera_background_map: None,
            raster_fog: None,
            raster_lighting: None,
            bloom: None,
            volume_bounces: 0,
            fog_box: None,
            fog_density: 0.0,
            fog_color: default_fog_color(),
            fog_anisotropy: 0.0,
            sky: None,
            haze: None,
            look: None,
            grade: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoFrameSpec {
    pub target_ids: Vec<String>, // empty means all visible objects
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub fill: f64,
}

impl AutoFrameSpec {
    /// `cam(..., frame="all")` with its default angle and fill: every visible object except floors and backdrops,
    /// seen from 38° to the right and 24° up, filling 72% of the frame.
    pub fn all() -> Self {
        Self {
            target_ids: Vec::new(),
            azimuth_deg: 38.0,
            elevation_deg: 24.0,
            fill: 0.72,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub id: String,
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub lens_mm: f64,
    pub sensor_width_mm: f64,
    pub dof_fstop: Option<f64>,
    pub dof_focus_dist: Option<f64>,
    pub auto_frame: Option<AutoFrameSpec>,
    /// Per-frame camera up vectors for rolled / straight-down animated cameras
    /// (linear between keys, renormalised); empty = the constant `up`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub up_keys: Vec<crate::anim::Keyframe>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            id: "main".to_string(),
            position: [4.0, -4.0, 3.0],
            target: [0.0, 0.0, 0.5],
            up: [0.0, 0.0, 1.0],
            lens_mm: 50.0,
            sensor_width_mm: 36.0,
            dof_fstop: None,
            dof_focus_dist: None,
            auto_frame: None,
            up_keys: Vec::new(),
        }
    }
}

impl Camera {
    /// The camera of a scene without `cam(...)`: `cam("main", frame="all")`, framed on the evaluated scene by
    /// `evaluate_frame` (its stored position and target are only placeholders).
    pub fn auto_framed_default() -> Self {
        Self {
            auto_frame: Some(AutoFrameSpec::all()),
            ..Self::default()
        }
    }

    /// Camera up at `frame`: the sampled `up_keys` when present, else `up`.
    pub fn up_at(&self, frame: f64) -> [f64; 3] {
        let k = &self.up_keys;
        let (Some(first), Some(last)) = (k.first(), k.last()) else {
            return self.up;
        };
        let v = if frame <= first.frame {
            first.value
        } else if frame >= last.frame {
            last.value
        } else {
            let i = k.partition_point(|key| key.frame <= frame);
            let (a, b) = (&k[i - 1], &k[i]);
            let t = (frame - a.frame) / (b.frame - a.frame).max(1e-12);
            std::array::from_fn(|j| a.value[j] + (b.value[j] - a.value[j]) * t)
        };
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-12 {
            v.map(|x| x / l)
        } else {
            self.up
        }
    }

    pub fn fov_y_rad(&self, aspect: f64) -> f64 {
        let fov_x = 2.0 * (self.sensor_width_mm / (2.0 * self.lens_mm)).atan();
        2.0 * ((fov_x * 0.5).tan() / aspect).atan()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureDisplay {
    pub look: String,
    pub exposure: f32,
}

/// Optional .blend authoring data. The evaluated mesh in Scene::meshes remains authoritative.
/// Operands are in the same local frame as that mesh. Repeated cuts share one tool, irrespective
/// of the number of positions in `at`. Computed normals are not stored a second time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BooleanStack {
    pub base: TriMesh,
    pub steps: Vec<BooleanStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BooleanStep {
    pub operation: BooleanOperation,
    pub tool: TriMesh,
    pub offsets: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum BooleanOperation {
    Difference,
    Union,
    Intersect,
}

impl BooleanStack {
    pub fn transform(&mut self, matrix: &Mat4) {
        self.base.transform(matrix);
        for step in &mut self.steps {
            step.tool.transform(matrix);
            for offset in &mut step.offsets {
                *offset = matrix.transform_vector(Vec3::from_array(*offset)).to_array();
            }
        }
    }
}

// A scene can enter via render, measurement or export. Reject invalid
// references once at the IR boundary, before even the topology summary.
fn scene_meshes<'de, D: serde::Deserializer<'de>>(input: D) -> Result<BTreeMap<String, TriMesh>, D::Error> {
    let meshes = BTreeMap::<String, TriMesh>::deserialize(input)?;
    for (id, mesh) in &meshes {
        let count = mesh.positions.len();
        for (face, triangle) in mesh.indices.iter().enumerate() {
            if let Some(index) = triangle.iter().find(|&&index| index as usize >= count) {
                return Err(serde::de::Error::custom(format!(
                    "invalid mesh '{id}': triangle {face} references vertex index {index} with only {count} vertices (indices start at 0)"
                )));
            }
        }
    }
    Ok(meshes)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Scene {
    /// Evaluated settings for a Cycles-authored scene.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycles: Option<CyclesSettings>,
    pub units: Units,
    #[serde(deserialize_with = "scene_meshes")]
    pub meshes: BTreeMap<String, TriMesh>,
    pub materials: BTreeMap<String, Material>,
    /// Images provided by this host. Serialized scenes carry the names in their material maps.
    #[serde(skip)]
    pub images: crate::SceneImages,
    pub objects: BTreeMap<String, SceneObject>,
    /// Object id to the original operands, only for objects with editable Booleans.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub editable_booleans: BTreeMap<String, BooleanStack>,
    pub lights: Vec<Light>,
    pub cameras: Vec<Camera>,
    pub environment: Environment,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_display: Option<CaptureDisplay>,
    pub timeline: Timeline,
    pub rigs: BTreeMap<String, Rig>,
    pub animations: Vec<AnimTrack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<Constraint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_blends: Vec<String>,
    /// Ray visibility by object or light id; anything not listed is seen by every ray.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ray_visibility: BTreeMap<String, RayVisibility>,
    /// Integrator settings the scene pins (Cycles' Light Paths > Clamping / Filter Glossy); NeoBlender and the
    /// exported .blend both follow them, so a render does not depend on the renderer's current defaults.
    #[serde(default, skip_serializing_if = "RenderSettings::is_default")]
    pub render_settings: RenderSettings,
}

/// Pinned integrator settings (unset: the renderer's own default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    /// Indirect light clamp (Cycles `sample_clamp_indirect`); 0 = no clamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clamp_indirect: Option<f32>,
    /// Filter Glossy (Cycles `blur_glossy`); 0 = off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_glossy: Option<f32>,
}

impl RenderSettings {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Scene {
    /// The rays that see object or light `id` (all, unless `ray_visibility` lists it).
    pub fn visibility(&self, id: &str) -> RayVisibility {
        self.ray_visibility.get(id).copied().unwrap_or_default()
    }

    pub fn new() -> Self {
        let mut s = Self::default();
        s.materials
            .insert("studio_clay".to_string(), Material::preset("studio_clay"));
        s
    }

    /// Materials assigned to visible, nonempty meshes. Hidden parents can
    /// still carry transforms, but have no drawable surface. Check the
    /// source mesh here: an animated mesh can collapse for a single pose.
    pub fn surface_material_ids(&self) -> std::collections::HashSet<&str> {
        let mut ids = std::collections::HashSet::with_capacity(self.materials.len().min(self.objects.len()));
        for object in self.objects.values() {
            if object.visible
                && !ids.contains(object.material_id.as_str())
                && self
                    .meshes
                    .get(&object.mesh_id)
                    .is_some_and(|m| !m.positions.is_empty() && !m.indices.is_empty())
            {
                ids.insert(object.material_id.as_str());
            }
        }
        ids
    }

    /// Image dependencies of a surface render, including the camera plate.
    /// The complete editable palette is still available via [`Self::image_maps`].
    pub fn surface_image_maps(&self) -> impl Iterator<Item = &ImageMap> {
        let used = self.surface_material_ids();
        self.materials
            .iter()
            .filter(move |(id, _)| used.contains(id.as_str()))
            .filter_map(|(_, m)| m.maps.as_ref())
            .flat_map(MaterialMaps::images)
            .chain(self.environment.camera_background_map.iter())
    }

    /// Material and camera texture references, including maps kept for later edits.
    pub fn image_maps(&self) -> impl Iterator<Item = &ImageMap> {
        self.materials
            .values()
            .filter_map(|m| m.maps.as_ref())
            .flat_map(MaterialMaps::images)
            .chain(self.environment.camera_background_map.iter())
    }

    pub fn ensure_default_lighting(&mut self) {
        if self.lights.is_empty() {
            self.lights.push(Light {
                id: "key_area".into(),
                kind: LightKind::Area {
                    position: [4.5, -3.5, 5.5],
                    target: [0.0, 0.0, 0.5],
                    size: [2.5, 2.5],
                },
                color: [1.0, 0.97, 0.92],
                energy: 180.0,
            });
            self.lights.push(Light {
                id: "fill_area".into(),
                kind: LightKind::Area {
                    position: [-4.5, -2.5, 3.0],
                    target: [0.0, 0.0, 0.5],
                    size: [3.0, 3.0],
                },
                color: [0.80, 0.88, 1.0],
                energy: 70.0,
            });
            self.lights.push(Light {
                id: "rim_area".into(),
                kind: LightKind::Area {
                    position: [-1.5, 4.5, 4.0],
                    target: [0.0, 0.0, 0.5],
                    size: [2.0, 2.0],
                },
                color: [0.95, 0.97, 1.0],
                energy: 110.0,
            });
        }
    }

    /// The first camera, or for a scene without one [`Camera::auto_framed_default`].
    pub fn active_camera(&self) -> Camera {
        self.cameras
            .first()
            .cloned()
            .unwrap_or_else(Camera::auto_framed_default)
    }
}

/// Cycles integrator RNA properties, in UI units. Missing keys inherit
/// Blender's defaults. An explicit zero is meaningful for every limit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CyclesSettings {
    pub max_bounces: u32,
    pub diffuse_bounces: u32,
    pub glossy_bounces: u32,
    pub transmission_bounces: u32,
    pub transparent_max_bounces: u32,
    pub volume_bounces: u32,
    pub sample_clamp_direct: f32,
    pub sample_clamp_indirect: f32,
    pub blur_glossy: f32,
    pub caustics_reflective: bool,
    pub caustics_refractive: bool,
    pub use_light_tree: bool,
}

impl Default for CyclesSettings {
    fn default() -> Self {
        Self {
            max_bounces: 12,
            diffuse_bounces: 4,
            glossy_bounces: 4,
            transmission_bounces: 12,
            transparent_max_bounces: 8,
            volume_bounces: 0,
            sample_clamp_direct: 0.,
            sample_clamp_indirect: 10.,
            blur_glossy: 1.,
            caustics_reflective: true,
            caustics_refractive: true,
            use_light_tree: true,
        }
    }
}
