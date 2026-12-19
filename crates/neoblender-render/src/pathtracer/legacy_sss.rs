//! Legacy Principled random walk for the paired Metal still probe. Ported from
//! explore/material-nodes eaef94991310c68083580dbb1e69748fcb676c75,
//! pathtracer/prepared.rs (ScatterProfile::RefractiveWalk).
use super::*;
use std::collections::BTreeMap;

/// Isotropic RANDOM_WALK_LEGACY. The radius includes the Blender scale
/// and is expressed in scene units. Use a closed, outward-wound shell.
#[derive(Clone, Copy, Debug)]
pub struct LegacySubsurface {
    pub radius: [f32; 3],
    pub weight: f32,
}

fn slots(
    scene: &Scene,
    profiles: &BTreeMap<String, LegacySubsurface>,
) -> Result<Vec<(usize, LegacySubsurface)>, String> {
    if profiles.is_empty() {
        return Err("legacy subsurface requires a material profile".into());
    }
    let mut slots = Vec::with_capacity(profiles.len());
    // flatten_scene_tris reserves slot zero, then walks this same ordered map.
    for (i, (id, m)) in scene.materials.iter().enumerate() {
        let Some(&profile) = profiles.get(id) else {
            continue;
        };
        if !(0.0 < profile.weight && profile.weight <= 1.0)
            || profile.radius.iter().any(|r| !r.is_finite() || *r < 1e-6)
        {
            return Err(format!("invalid legacy subsurface radius or weight for {id}"));
        }
        if !matches!(m.procedural, ProceduralTex::None)
            || m.maps.is_some()
            || m.graph.is_some()
            || m.alpha != 1.
            || m.transmission != 0.
            || m.metallic != 0.
            || m.anisotropic != 0.
            || !(1.01..=3.8).contains(&m.ior)
        {
            return Err(format!(
                "legacy subsurface requires a constant opaque dielectric for {id}"
            ));
        }
        let mut used = false;
        for obj in scene.objects.values().filter(|o| o.visible && &o.material_id == id) {
            let mesh = scene
                .meshes
                .get(&obj.mesh_id)
                .ok_or_else(|| format!("missing mesh for {id}"))?;
            if !mesh.is_watertight() || mesh.signed_volume() <= 0.0 {
                return Err(format!("legacy subsurface requires a closed outward mesh for {id}"));
            }
            used = true;
        }
        if !used {
            return Err(format!("no visible mesh uses subsurface material {id}"));
        }
        slots.push((i + 1, profile));
    }
    if slots.len() != profiles.len() {
        return Err("unknown subsurface material id".into());
    }
    Ok(slots)
}

/// Explicit Metal-only entry. Keys identify scene material IDs, including
/// when the Material::name display labels are not unique. No CPU fallback.
pub fn render_pathtrace_legacy_sss(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    profiles: &BTreeMap<String, LegacySubsurface>,
) -> Result<(ImageBuffer, PathTraceStats), String> {
    if !cfg!(target_os = "macos") || opts.device.resolve() == RenderDevice::Cpu {
        return Err("legacy subsurface requires Metal".into());
    }
    let scatter = slots(scene, profiles)?;
    try_trace(scene, frame, opts, true, &scatter).map(|result| apply_still_look(scene, opts, result))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unbound_or_invalid_profiles_before_metal() {
        let mut scene = Scene::new();
        let mut profiles = BTreeMap::new();
        assert!(slots(&scene, &profiles).is_err());
        let p = LegacySubsurface {
            radius: [0.1; 3],
            weight: 0.5,
        };
        profiles.insert("wax".to_string(), p);
        assert!(slots(&scene, &profiles).unwrap_err().contains("unknown"));
        scene.materials.insert("wax".into(), Material::default());
        profiles.insert("wax".to_string(), LegacySubsurface { weight: f32::NAN, ..p });
        assert!(slots(&scene, &profiles).unwrap_err().contains("invalid"));
        profiles.insert("wax".to_string(), p);
        scene.materials.get_mut("wax").unwrap().alpha = 0.8;
        assert!(slots(&scene, &profiles).unwrap_err().contains("opaque"));
    }
}
