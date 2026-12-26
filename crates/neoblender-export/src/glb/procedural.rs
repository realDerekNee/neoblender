//! Native GLB material extras carry a bounded procedural recipe, never
//! executable code, texture paths or external references. Other readers
//! continue to see the standard PBR material.
use neoblender_ir::{Mat4, Material, ProceduralTex, TriMesh, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Serialize, Deserialize)]
struct Recipe {
    version: u32,
    meters_per_unit: f64,
    procedural: ProceduralTex,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bump_strength: Option<f32>,
}

impl Recipe {
    fn valid(&self, anisotropic: bool) -> bool {
        use ProceduralTex::*;
        let scalar = |v: f32| v.is_finite() && v.abs() <= 1e7;
        let rgb = |v: [f32; 3]| v.into_iter().all(scalar);
        self.version == 1
            && (1e-9..=1e9).contains(&self.meters_per_unit)
            && self.bump_strength.is_none_or(|v| (0.0..=1.0).contains(&v))
            && match self.procedural {
                None => anisotropic,
                Checker { scale, color2 } | Marble { scale, color2 } => scalar(scale) && rgb(color2),
                Noise { scale, detail, color2 } => scalar(scale) && (0.0..=16.0).contains(&detail) && rgb(color2),
                WoodGrain {
                    scale,
                    ring_scale,
                    color2,
                } => scalar(scale) && scalar(ring_scale) && rgb(color2),
                BrushedMetal { scale, strength } => scalar(scale) && scalar(strength),
                Grain { scale, amount } => scalar(scale) && scalar(amount),
            }
    }
}

pub(super) fn material_extras(m: &Material, meters_per_unit: f64) -> Option<Value> {
    if matches!(m.procedural, ProceduralTex::None) && m.anisotropic <= 0.0 {
        return None;
    }
    let recipe = Recipe {
        version: 1,
        meters_per_unit,
        procedural: m.procedural.clone(),
        bump_strength: m.bump_strength,
    };
    recipe.valid(m.anisotropic > 0.0).then(|| json!({"neoblender":recipe}))
}

/// Leave the standard factors intact for unknown or malformed recipes.
pub(crate) fn restore(source: &Value, material: &mut Material) -> Result<(), ()> {
    let Some(v) = source.get("extras").and_then(|x| x.get("neoblender")) else {
        return Ok(());
    };
    if v.get("procedural").is_none() {
        return Ok(());
    }
    let recipe = Recipe::deserialize(v).map_err(|_| ())?;
    if !recipe.valid(material.anisotropic > 0.0) {
        return Err(());
    }
    material.procedural = recipe.procedural;
    material.bump_strength = recipe.bump_strength;
    Ok(())
}

pub(super) fn mesh_extras(mesh: &TriMesh) -> Option<Value> {
    let frame = mesh.texture_space()?;
    if *frame == Mat4::IDENTITY {
        return None;
    }
    Some(json!({"neoblender":{"version":1,"texture_from_local":frame}}))
}

// Convert the inverse node transform from Y-up to Z-up, keeping geometry
// in meters. Include the unit change once, prior to the source mapping.
pub(crate) fn texture_space(material: &Value, mesh: &Value, world_inverse: Option<Mat4>) -> Option<Box<Mat4>> {
    let source = material.get("extras")?.get("neoblender")?;
    source.get("procedural")?;
    let scale = source.get("meters_per_unit")?.as_f64()?;
    if !(1e-9..=1e9).contains(&scale) {
        return None;
    }
    let y_to_z = Mat4 {
        cols: [[1., 0., 0., 0.], [0., 0., 1., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]],
    };
    let inv = y_to_z.mul(&world_inverse?).mul(&y_to_z.transpose());
    let mut frame = Mat4::from_scale(Vec3::splat(scale.recip())).mul(&inv);
    if let Some(meta) = mesh.get("extras").and_then(|x| x.get("neoblender")) {
        if meta.get("version")?.as_u64()? != 1 {
            return None;
        }
        let persisted = Mat4::deserialize(meta.get("texture_from_local")?).ok()?;
        frame = persisted.mul(&frame);
    }
    let c = &frame.cols;
    (c[0][3] == 0.
        && c[1][3] == 0.
        && c[2][3] == 0.
        && c[3][3] == 1.
        && c.iter().flatten().all(|x| x.is_finite() && x.abs() <= 1e12))
    .then(|| Box::new(frame))
}
