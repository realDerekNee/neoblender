//! Export verification needs world bounds and triangle counts for each
//! node, but does not need a merged copy of the geometry of every instance.
use super::{arr, motion, y_to_z, Doc, MaterialTable, MotionCheck, Traversal};
use neoblender_ir::{Aabb, Mat4, Material, Scene, Vec3};
use serde_json::Value;
use std::{collections::HashMap, path::Path};

/// Per-node data used by the native GLB export checker.
#[derive(Debug)]
pub struct InspectedNode {
    pub name: String,
    pub triangles: usize,
    /// Bounds of vertices referenced by surviving triangles, in Z-up meters.
    /// Empty for cameras, groups and other nodes without geometry.
    pub bounds: Aabb,
    /// Material of the node's first nonempty primitive, if present.
    pub material: Option<usize>,
}

/// The scene's nodes in traversal order and materials in first-use order.
#[derive(Debug)]
pub struct GlbInspection {
    pub nodes: Vec<InspectedNode>,
    pub materials: Vec<Material>,
    pub animation: MotionCheck,
}

/// Reopen a GLB and check the actual animation samples, materials and
/// geometry. For callers needing the full meshes see [`super::read_back_glb`].
pub fn inspect_glb(path: &Path, scene: &Scene) -> Result<GlbInspection, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (doc, animation) = motion::checked_doc(&bytes, path.parent(), scene)?;
    inspect(doc, animation)
}

#[derive(Clone, Copy, Default)]
struct Geometry {
    triangles: usize,
    bounds: Aabb,
    material: Option<usize>,
}

fn inspect(mut doc: Doc<'_>, animation: MotionCheck) -> Result<GlbInspection, String> {
    let mut traversal = doc.traverse();
    let instances = rigid_instances(&doc.json, &mut traversal);
    let mut geometry = vec![Geometry::default(); instances.len()];
    let mut used = Vec::new();
    let mut seen = vec![false; arr(&doc.json, "materials").len()];
    doc.visit_primitives(traversal, |p| {
        let node = &mut geometry[p.node_idx];
        if node.triangles == 0 {
            node.material = p.material;
        }
        if let Some(m) = p.material.filter(|&i| i < seen.len() && !seen[i]) {
            seen[m] = true;
            used.push(m);
        }
        node.triangles += p.tris.len();
        // The importer has checked every index and dropped triangles
        // touching nonfinite positions. Ignore unreferenced vertices.
        for tri in p.tris {
            for i in tri {
                node.bounds.expand_point(Vec3::from_array(p.positions[i as usize]));
            }
        }
    })?;
    let mut materials = MaterialTable::new(doc.take_array("materials"));
    for m in used {
        materials.resolve(&mut doc, Some(m));
    }
    let source = arr(&doc.json, "nodes");
    let nodes = doc
        .visited
        .iter()
        .map(|&i| {
            let (representative, offset) = instances[i];
            let g = geometry[representative];
            InspectedNode {
                name: source[i]["name"]
                    .as_str()
                    .map_or_else(|| format!("node{i}"), str::to_string),
                triangles: g.triangles,
                bounds: Aabb {
                    min: g.bounds.min + offset,
                    max: g.bounds.max + offset,
                },
                material: g.material.and_then(|m| materials.slots.get(&m).copied()),
            }
        })
        .collect();
    Ok(GlbInspection {
        nodes,
        materials: materials.values,
        animation,
    })
}

/// Rigid instances with the same mesh and linear transform have identical
/// triangle membership. Project their actual vertices once. Translation is
/// the final addition in Mat4::transform_point, so it commutes with min/max.
/// Leave joint world matrices untouched for skinned meshes.
fn rigid_instances(json: &Value, traversal: &mut Traversal) -> Vec<(usize, Vec3)> {
    let mut instances: Vec<_> = (0..traversal.worlds.len()).map(|i| (i, Vec3::ZERO)).collect();
    let rigid: Vec<_> = arr(json, "meshes")
        .iter()
        .map(|mesh| arr(mesh, "primitives").iter().all(|p| arr(p, "targets").is_empty()))
        .collect();
    let mut last = HashMap::<usize, (Mat4, usize)>::new();
    traversal.instances.retain_mut(|(node, mesh, skin, world)| {
        let m = &world.cols;
        // Exclude projective transforms and extreme imported matrices
        // where a translation might overflow and invalidate a triangle.
        if skin.is_some()
            || rigid.get(*mesh) != Some(&true)
            || m[0][3] != 0.
            || m[1][3] != 0.
            || m[2][3] != 0.
            || m[3][3] != 1.
            || !m.iter().flatten().all(|v| (*v as f32).is_finite())
        {
            return true;
        }
        let offset = Vec3::from_array(y_to_z([m[3][0], m[3][1], m[3][2]]));
        world.cols[3] = [0., 0., 0., 1.];
        let entry = last.entry(*mesh).or_insert((*world, *node));
        if entry.0 != *world {
            *entry = (*world, *node);
        }
        instances[*node] = (entry.1, offset);
        entry.1 == *node
    });
    instances
}
