//! Export verification needs world bounds and triangle counts for each
//! node, but does not need a merged copy of the geometry of every instance.
use super::{
    arr, idx, motion, y_to_z, AccessorLayout, Doc, MaterialTable, MotionCheck, Prim, PrimitiveVisitor, Traversal,
};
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

struct Measurements {
    geometry: Vec<Geometry>,
    used: Vec<usize>,
    seen: Vec<bool>,
}

impl Measurements {
    fn add(&mut self, index: usize, material: Option<usize>, triangles: usize, bounds: Aabb) {
        if triangles == 0 {
            return;
        }
        let node = &mut self.geometry[index];
        if node.triangles == 0 {
            node.material = material;
        }
        if let Some(m) = material.filter(|&i| i < self.seen.len() && !self.seen[i]) {
            self.seen[m] = true;
            self.used.push(m);
        }
        node.triangles += triangles;
        node.bounds = node.bounds.merge(&bounds);
    }
}

impl<'a> AccessorLayout<'a> {
    /// Native GLB streams have no sparse overrides, normalization or
    /// padding between rows. Layout validation already checked every row
    /// fits inside the declared view, including any accessor byte offset.
    fn packed<const BYTES: usize>(&self, component: u32) -> Option<&'a [[u8; BYTES]]> {
        let (data, stride) = self.base?;
        if self.ct != component
            || self.norm
            || self.sparse.is_some()
            || stride != BYTES
            || self.csize * self.ncomp != BYTES
        {
            return None;
        }
        Some(data.as_chunks::<BYTES>().0)
    }
}

impl PrimitiveVisitor for Measurements {
    fn visit(&mut self, p: Prim) {
        let mut bounds = Aabb::EMPTY;
        let triangles = p.tris.len();
        // The importer has checked every index and dropped triangles
        // touching nonfinite positions. Ignore unreferenced vertices.
        for tri in p.tris {
            for i in tri {
                bounds.expand_point(Vec3::from_array(p.positions[i as usize]));
            }
        }
        self.add(p.node_idx, p.material, triangles, bounds);
    }

    fn rigid(&mut self, doc: &Doc<'_>, node: usize, prim: &Value, world: &Mat4) -> Result<Option<usize>, String> {
        let attrs = &prim["attributes"];
        let (Some(p), Some(i)) = (idx(attrs, "POSITION"), idx(prim, "indices")) else {
            return Ok(None);
        };
        let native = attrs.as_object().is_some_and(|fields| {
            fields
                .keys()
                .all(|name| matches!(name.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0" | "TEXCOORD_1"))
        });
        if !native || !ordinary_transform(world) || prim.get("extensions").is_some() {
            return Ok(None);
        }
        let Some(positions) = doc.accessor_layout(p)?.packed::<12>(5126) else {
            return Ok(None);
        };
        if positions.is_empty() {
            return Ok(Some(0));
        }
        // Validate shading streams in the same order as primitive decoding.
        // Every f32 bit pattern decodes. Only positions affect inspection.
        for name in ["NORMAL", "TEXCOORD_0", "TEXCOORD_1"] {
            if let Some(a) = idx(attrs, name) {
                let layout = doc.accessor_layout(a)?;
                let native = if name == "NORMAL" {
                    layout.packed::<12>(5126).is_some()
                } else {
                    layout.packed::<8>(5126).is_some()
                };
                if !native || layout.count != positions.len() {
                    return Ok(None);
                }
            }
        }
        let indices = doc.accessor_layout(i)?;
        let (triangles, bounds) = if let Some(rows) = indices.packed::<2>(5123) {
            measure(positions, rows, world, |n| u16::from_le_bytes(n) as usize)
        } else if let Some(rows) = indices.packed::<4>(5125) {
            measure(positions, rows, world, |n| u32::from_le_bytes(n) as usize)
        } else {
            return Ok(None);
        };
        self.add(node, idx(prim, "material"), triangles, bounds);
        Ok(Some(indices.count / 3 - triangles))
    }
}

/// Read the file's triangle list without expanding accessors to f64 arrays.
/// A triangle only contributes after all three transformed points pass.
fn measure<const N: usize>(
    positions: &[[u8; 12]],
    indices: &[[u8; N]],
    world: &Mat4,
    index: impl Fn([u8; N]) -> usize,
) -> (usize, Aabb) {
    let mut bounds = Aabb::EMPTY;
    let mut triangles = 0;
    'triangle: for tri in indices.as_chunks::<3>().0 {
        let mut points = [Vec3::ZERO; 3];
        for (dst, &i) in points.iter_mut().zip(tri) {
            let Some(bytes) = positions.get(index(i)) else {
                continue 'triangle;
            };
            let xyz = bytes.as_chunks::<4>().0;
            let p = std::array::from_fn(|k| f64::from(f32::from_le_bytes(xyz[k])));
            let point = world.transform_point(Vec3::from_array(p));
            if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
                continue 'triangle;
            }
            *dst = Vec3::from_array(y_to_z(point.to_array()));
        }
        triangles += 1;
        for p in points {
            bounds.expand_point(p);
        }
    }
    (triangles, bounds)
}

fn inspect(mut doc: Doc<'_>, animation: MotionCheck) -> Result<GlbInspection, String> {
    let mut traversal = doc.traverse();
    let instances = rigid_instances(&doc.json, &mut traversal);
    let mut results = Measurements {
        geometry: vec![Geometry::default(); instances.len()],
        used: Vec::new(),
        seen: vec![false; arr(&doc.json, "materials").len()],
    };
    doc.visit_primitives(traversal, &mut results)?;
    let mut materials = MaterialTable::new(doc.take_array("materials"));
    for m in results.used {
        materials.resolve(&mut doc, Some(m));
    }
    let source = arr(&doc.json, "nodes");
    let nodes = doc
        .visited
        .iter()
        .map(|&i| {
            let (representative, offset) = instances[i];
            let g = results.geometry[representative];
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

fn ordinary_transform(world: &Mat4) -> bool {
    let m = &world.cols;
    m[0][3] == 0.
        && m[1][3] == 0.
        && m[2][3] == 0.
        && m[3][3] == 1.
        && m.iter().flatten().all(|v| (*v as f32).is_finite())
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
        if skin.is_some() || rigid.get(*mesh) != Some(&true) || !ordinary_transform(world) {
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
