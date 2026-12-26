//! Optional portable GLB textures. Material graphs and mesh UVs are
//! replaced only in the temporary scene passed to the GLB writer.
mod atlas;
mod material;
mod raster;
#[cfg(test)]
mod tests;

use neoblender_ir::{ProceduralTex, Scene, SceneImages};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

/// Validate the requested square image size before rendering or writing files.
pub fn validate_size(side: u32) -> Result<(), String> {
    if !(64..=2048).contains(&side) {
        return Err("material bake size must be an integer from 64 to 2048 pixels".into());
    }
    Ok(())
}

/// Bake the six DSL procedure types into ordinary GLB base colour,
/// metallic-roughness and normal maps. Pass the scene after preparing any IK
/// tracks. Instances of one mesh/material pair share the same images.
/// The borrowed case remains allocation-free for scenes without a procedure.
pub fn materials(mut scene: Cow<'_, Scene>, side: u32) -> Result<Cow<'_, Scene>, String> {
    validate_size(side)?;
    let mut groups = BTreeMap::<String, BTreeMap<String, Vec<String>>>::new();
    let mut images = 0;
    let mut faces = 0;
    for (id, obj) in scene.objects.iter().filter(|(_, o)| o.visible) {
        let Some(m) = scene.materials.get(&obj.material_id) else {
            continue;
        };
        if matches!(m.procedural, ProceduralTex::None) {
            continue;
        }
        let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
            continue;
        };
        if mesh.indices.is_empty() {
            continue;
        }
        if m.graph.is_some()
            || m.maps
                .as_ref()
                .is_some_and(|mp| mp.unlit || mp.images().next().is_some())
        {
            return Err(format!(
                "cannot bake '{}': separate the procedure from image maps, unlit shading or a captured graph first",
                m.name
            ));
        }
        let group = groups.entry(obj.mesh_id.clone()).or_default();
        if group.is_empty() {
            faces += mesh.indices.len();
            if faces > 1_048_576 || mesh.positions.len() > 2_097_152 {
                return Err(
                    "too much procedural geometry for one bake. Split the export into parts of at most 1048576 faces"
                        .into(),
                );
            }
        }
        let ids = group.entry(obj.material_id.clone()).or_default();
        if ids.is_empty() {
            images += material::Slots::for_material(m).count();
            if images > SceneImages::MAX_IMAGES
                || images as u64 * u64::from(side).pow(2) * 4 > SceneImages::MAX_BYTES as u64
            {
                return Err(format!("baking {images} maps at {side}px exceeds 128 MiB or 256 images. Reduce the size or split the export"));
            }
        }
        ids.push(id.clone());
    }
    if groups.is_empty() {
        return Ok(scene);
    }
    let scene_mut = scene.to_mut();
    let paths: HashSet<String> = scene_mut.image_maps().map(|m| m.path.clone()).collect();
    let mut serial = 0;
    for (mesh_id, group) in groups {
        let error = |e: String| format!("cannot bake mesh '{mesh_id}': {e}");
        let (geometry, pad) = atlas::unwrap(&scene_mut.meshes[&mesh_id], side).map_err(error)?;
        let hits = raster::coverage(&geometry, side, pad).map_err(error)?;
        let mut mesh_key = None;
        for (material_id, ids) in group {
            let name = loop {
                serial += 1;
                let key = format!("nb-baked-{serial}");
                if !scene_mut.materials.contains_key(&key)
                    && !scene_mut.meshes.contains_key(&key)
                    && ["base", "orm", "normal"].iter().all(|suffix| {
                        let path = format!("{key}-{suffix}.png");
                        !paths.contains(&path) && scene_mut.images.get(&path).is_none()
                    })
                {
                    break key;
                }
            };
            let mut mat = scene_mut.materials[&material_id].clone();
            material::bake(&geometry, side, &hits, &mut mat, &mut scene_mut.images, &name).map_err(error)?;
            scene_mut.materials.insert(name.clone(), mat);
            let key = mesh_key.get_or_insert_with(|| name.clone());
            for id in ids {
                let object = scene_mut.objects.get_mut(&id).unwrap();
                object.mesh_id.clone_from(key);
                object.material_id.clone_from(&name);
            }
        }
        scene_mut.meshes.insert(mesh_key.unwrap(), geometry);
    }
    Ok(scene)
}
