//! Pure-Rust 3D asset exporters and importers (`neoblender-export`).
//!
//! Supports glTF 2.0 binary (`.glb`) with PBR extensions, mesh instancing, skeletal skinning,
//! and keyframe animations; OpenUSD ASCII (`.usda`) with `timeSamples`; Wavefront `.obj`/`.mtl`;
//! binary and ASCII `.stl`; and `.3mf` with physical units.

pub mod glb;
pub mod gltf_import;
pub mod obj_stl;
mod text_mesh;
pub mod threemf;
pub mod usda;

pub use glb::{export_glb, export_glb_bytes, import_glb};
pub use gltf_import::{
    gltf_facts, import_gltf_asset, import_gltf_asset_bytes, GltfFacts, GltfImage, GltfInstance, GltfPrimitive,
    ImportedAsset, ImportedNode, ImportedPart,
};
pub use obj_stl::{export_obj, export_stl, import_obj, import_stl};
pub use threemf::export_3mf;
pub use usda::export_usda;

use neoblender_ir::{EvaluatedFrame, Mat4, MeshPose, Scene, SceneObject, TriMesh};
use std::path::Path;

/// Resolve only the current object. Keep the rest mesh shared, even in
/// a large assembly with many instances or several output formats.
fn mesh_pose<'m>(scene: &Scene, frame: Option<&EvaluatedFrame>, obj: &SceneObject, mesh: &'m TriMesh) -> MeshPose<'m> {
    match frame {
        Some(ev) => MeshPose::at_frame(scene, ev, obj, mesh),
        None => MeshPose::rigid(mesh, object_world_matrix(scene, &obj.id)),
    }
}

/// Resolve the full world-space transformation matrix of a `SceneObject`, following its `parent` chain safely.
pub(crate) fn object_world_matrix(scene: &Scene, id: &str) -> Mat4 {
    scene.object_world(id)
}

/// Unified mesh importer dispatching `.glb` / `.gltf`, `.obj`, and `.stl` by file extension (one merged mesh,
/// geometry only).
pub fn import_mesh(path: &Path) -> Result<TriMesh, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "glb" | "gltf" => import_glb(path),
        "obj" => import_obj(path),
        "stl" => import_stl(path),
        other => Err(format!(
            "Unsupported mesh import extension '.{}' for {}",
            other,
            path.display()
        )),
    }
}

/// Unified asset importer: `.glb` / `.gltf` with materials and textures (one part per mesh and material),
/// `.obj` (with its `.mtl` materials) and `.stl` (one part, no material), by file extension.
pub fn import_asset(path: &Path) -> Result<ImportedAsset, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" | "gltf" => import_gltf_asset(path),
        "obj" => obj_stl::import_obj_asset(path),
        "stl" => {
            let mesh = import_stl(path)?;
            let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh").to_string();
            Ok(ImportedAsset {
                nodes: vec![ImportedNode {
                    name: name.clone(),
                    tris: vec![(0, 0..mesh.indices.len())],
                }],
                parts: vec![ImportedPart {
                    name,
                    mesh,
                    material: None,
                }],
                ..Default::default()
            })
        }
        other => Err(format!(
            "Unsupported asset import extension '.{}' for {} (use .glb, .gltf, .obj or .stl)",
            other,
            path.display()
        )),
    }
}

/// Unified scene exporter dispatching `.glb`, `.obj`, `.stl`, `.3mf`, and `.usda` by file extension.
pub fn export_by_extension(scene: &Scene, out_path: &Path) -> Result<String, String> {
    export_by_extension_at(scene, out_path, None)
}

/// Apply a requested frame only to the static mesh formats (OBJ, STL and 3MF).
/// Animated formats keep their full timeline. None preserves the rest-pose export.
pub fn export_by_extension_at(
    scene: &Scene,
    out_path: &Path,
    frame: Option<&EvaluatedFrame>,
) -> Result<String, String> {
    export_with_aspect(scene, out_path, frame, 4. / 3.)
}

/// As [`export_by_extension_at`], with a render aspect for the USD and GLB camera gates.
pub fn export_with_aspect(
    scene: &Scene,
    out_path: &Path,
    frame: Option<&EvaluatedFrame>,
    aspect: f64,
) -> Result<String, String> {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "glb" => {
            let size = glb::export_glb_with_aspect(scene, out_path, aspect)?;
            Ok(format!("Exported GLB ({} bytes) to {}", size, out_path.display()))
        }
        "obj" => {
            obj_stl::export_obj_at(scene, out_path, frame)?;
            Ok(format!("Exported OBJ to {}", out_path.display()))
        }
        "stl" => {
            obj_stl::export_stl_at(scene, out_path, frame)?;
            Ok(format!("Exported STL to {}", out_path.display()))
        }
        "3mf" => {
            threemf::export_3mf_at(scene, out_path, frame)?;
            Ok(format!("Exported 3MF to {}", out_path.display()))
        }
        "usda" | "usd" => {
            usda::export_usda_with_aspect(scene, out_path, aspect)?;
            Ok(format!("Exported USDA to {}", out_path.display()))
        }
        other => Err(format!(
            "Unsupported scene export extension '.{}' for {}",
            other,
            out_path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::DeflateDecoder;
    use neoblender_ir::{
        AnimChannel, AnimTrack, Bone, Camera, Easing, Keyframe, Light, LightKind, Material, Rig, RigAttachment,
        SceneObject, Timeline, Transform, Units, Vec3,
    };
    use serde_json::Value;
    use std::collections::HashMap;
    use std::io::Read;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("neoblender_export_test_{}_{}", std::process::id(), id));
        let _ = std::fs::create_dir_all(&dir);
        dir.join(name)
    }

    /// Watertight unit cube centered at origin: [-0.5, 0.5]^3, 8 vertices, 12 triangles.
    fn make_unit_cube() -> TriMesh {
        let positions = vec![
            [-0.5, -0.5, -0.5], // 0
            [0.5, -0.5, -0.5],  // 1
            [0.5, 0.5, -0.5],   // 2
            [-0.5, 0.5, -0.5],  // 3
            [-0.5, -0.5, 0.5],  // 4
            [0.5, -0.5, 0.5],   // 5
            [0.5, 0.5, 0.5],    // 6
            [-0.5, 0.5, 0.5],   // 7
        ];
        let indices = vec![
            // -Z bottom
            [0, 2, 1],
            [0, 3, 2],
            // +Z top
            [4, 5, 6],
            [4, 6, 7],
            // -Y front
            [0, 1, 5],
            [0, 5, 4],
            // +Y back
            [3, 7, 6],
            [3, 6, 2],
            // -X left
            [0, 4, 7],
            [0, 7, 3],
            // +X right
            [1, 2, 6],
            [1, 6, 5],
        ];
        let mut m = TriMesh::new(positions, indices);
        m.ensure_outward_winding();
        m
    }

    fn parse_glb_json_and_bin(bytes: &[u8]) -> (Value, Vec<u8>) {
        assert!(bytes.len() >= 20);
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        assert_eq!(bytes.len() % 4, 0);

        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(json_len % 4, 0);
        assert_eq!(&bytes[16..20], b"JSON");
        let json_bytes = &bytes[20..20 + json_len];
        let gltf: Value = serde_json::from_slice(json_bytes).expect("valid glTF JSON");

        let bin_start = 20 + json_len;
        let bin = if bin_start < bytes.len() {
            let bin_len = u32::from_le_bytes(bytes[bin_start..bin_start + 4].try_into().unwrap()) as usize;
            assert_eq!(bin_len % 4, 0);
            assert_eq!(&bytes[bin_start + 4..bin_start + 8], b"BIN\0");
            bytes[bin_start + 8..bin_start + 8 + bin_len].to_vec()
        } else {
            Vec::new()
        };
        (gltf, bin)
    }

    fn assert_vec3_close(a: [f64; 3], b: [f64; 3], eps: f64) {
        for i in 0..3 {
            assert!(
                (a[i] - b[i]).abs() <= eps,
                "vec3 mismatch at axis {}: {:?} vs {:?} (eps={})",
                i,
                a,
                b,
                eps
            );
        }
    }

    #[test]
    fn memory_images_pack_identically_in_serial_and_parallel() {
        use neoblender_ir::{ImageMap, MaterialMaps};
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        let image = |path: &str, srgb: bool| ImageMap {
            path: path.into(),
            srgb,
            transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            wrap_s: 33071,
            wrap_t: 33071,
            flip_y: false,
            channel: 0,
            uv_set: 0,
            nearest: false,
        };
        for name in ["color", "orm", "normal"] {
            let data = (0..256 * 128)
                .flat_map(|i| match name {
                    "color" => [i as u8, (i >> 8) as u8, 33, 255],
                    "orm" => [255, (i % 90) as u8, 255, 255],
                    _ => [128, 128, 255, 255],
                })
                .collect();
            scene.images.insert(name, 256, 128, data).unwrap();
        }
        for id in ["first", "second"] {
            let mut mat = Material::preset("gold");
            mat.maps = Some(MaterialMaps {
                base_color: Some(image("color", true)),
                roughness: Some(image("orm", false)),
                metallic: Some(image("orm", false)),
                ao: Some(image("orm", false)),
                normal: Some(image("normal", false)),
                normal_scale: [1., -1.],
                ..Default::default()
            });
            scene.materials.insert(id.into(), mat);
            scene.objects.insert(
                id.into(),
                SceneObject {
                    id: id.into(),
                    mesh_id: "cube".into(),
                    material_id: id.into(),
                    transform: Transform::default(),
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }
        let export = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| export_glb_bytes(&scene).unwrap())
        };
        let serial = export(1);
        assert_eq!(serial, export(4));
        let (doc, bin) = parse_glb_json_and_bin(&serial);
        let images = doc["images"].as_array().unwrap();
        assert_eq!(images.len(), 3);
        for image in images {
            let view = &doc["bufferViews"][image["bufferView"].as_u64().unwrap() as usize];
            let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
            let end = start + view["byteLength"].as_u64().unwrap() as usize;
            let decoded = neoblender_image::decode_image(&bin[start..end]).unwrap();
            assert_eq!(
                decoded.rgba,
                scene.images.get(image["name"].as_str().unwrap()).unwrap().rgba
            );
        }
    }

    #[test]
    fn glb_keeps_drawable_styles_and_transform_parents_only() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.meshes.insert("empty".into(), TriMesh::new(vec![[0.; 3]], vec![]));
        scene.materials.insert("retired".into(), Material::preset("glass"));
        let object = |id: &str, mesh: &str, mat: &str| SceneObject {
            id: id.into(),
            mesh_id: mesh.into(),
            material_id: mat.into(),
            transform: Transform::default(),
            parent: None,
            rig_attach: None,
            visible: true,
            collection: "Scene".into(),
            tags: vec![],
        };
        let mut parent = object("parent", "cube", "retired");
        parent.visible = false;
        scene.objects.insert("parent".into(), parent);
        let mut leaf = object("leaf", "cube", "gold");
        leaf.parent = Some("parent".into());
        leaf.transform.scale = [0.; 3];
        scene.objects.insert("leaf".into(), leaf);
        scene
            .objects
            .insert("helper".into(), object("helper", "empty", "retired"));
        scene
            .objects
            .insert("orphan".into(), object("orphan", "missing", "glass"));
        let (doc, _) = parse_glb_json_and_bin(&export_glb_bytes(&scene).unwrap());
        assert_eq!(doc["materials"].as_array().unwrap().len(), 1);
        assert_eq!(doc["materials"][0]["name"], "gold");
        assert_eq!(doc["meshes"][0]["primitives"][0]["material"], 0);
        let parent = doc["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["name"] == "parent")
            .unwrap();
        assert!(parent.get("mesh").is_none());
        let child = &doc["nodes"][parent["children"][0].as_u64().unwrap() as usize];
        assert_eq!(child["name"], "leaf");
        assert_eq!(child["mesh"], 0);
        assert!(!doc.to_string().contains("KHR_materials_transmission"));
        scene.objects.remove("leaf");
        let (doc, _) = parse_glb_json_and_bin(&export_glb_bytes(&scene).unwrap());
        assert!(doc.get("materials").is_none());
        assert!(scene.materials.contains_key("retired"));
    }

    #[test]
    fn test_glb_roundtrip_transforms_hierarchy_and_instancing() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene
            .materials
            .insert("steel".into(), Material::preset("brushed_steel"));

        // Create 5 instanced objects sharing the exact same mesh & material, including parent-child hierarchy and rotation/scale
        scene.objects.insert(
            "root_box".into(),
            SceneObject {
                id: "root_box".into(),
                mesh_id: "cube".into(),
                material_id: "steel".into(),
                transform: Transform {
                    translation: [1.5, -2.0, 3.0],
                    rotation_deg: [15.0, 30.0, 45.0],
                    scale: [2.0, 1.0, 0.5],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "child_box".into(),
            SceneObject {
                id: "child_box".into(),
                mesh_id: "cube".into(),
                material_id: "steel".into(),
                transform: Transform {
                    translation: [0.0, 1.0, 2.0],
                    rotation_deg: [0.0, 0.0, 90.0],
                    scale: [0.5, 0.5, 0.5],
                },
                parent: Some("root_box".into()),
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        for i in 0..3 {
            let id = format!("inst_{}", i);
            scene.objects.insert(
                id.clone(),
                SceneObject {
                    id,
                    mesh_id: "cube".into(),
                    material_id: "steel".into(),
                    transform: Transform {
                        translation: [5.0 + i as f64 * 2.0, 0.0, 0.5],
                        rotation_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }

        // Compute expected world AABB in NeoBlender Z-up
        let mut expected_aabb = neoblender_ir::Aabb::EMPTY;
        let cube = &scene.meshes["cube"];
        for id in scene.objects.keys() {
            let w = object_world_matrix(&scene, id);
            expected_aabb = expected_aabb.merge(&cube.transformed(&w).aabb());
        }

        let glb_path = temp_path("instanced.glb");
        let byte_size = export_glb(&scene, &glb_path).expect("export_glb");
        let raw = std::fs::read(&glb_path).unwrap();
        assert_eq!(byte_size, raw.len());
        assert_eq!(raw, export_glb_bytes(&scene).unwrap());

        let (gltf, _bin) = parse_glb_json_and_bin(&raw);
        // Verify O(V) instancing: 5 nodes share 1 glTF mesh!
        let gltf_meshes = gltf["meshes"].as_array().unwrap();
        assert_eq!(gltf_meshes.len(), 1, "5 instances must deduplicate to 1 glTF mesh");
        let gltf_nodes = gltf["nodes"].as_array().unwrap();
        assert_eq!(gltf_nodes.len(), 5);
        for n in gltf_nodes {
            assert_eq!(n["mesh"].as_u64(), Some(0));
        }

        // Verify POSITION accessor has min & max
        let pos_acc_idx = gltf_meshes[0]["primitives"][0]["attributes"]["POSITION"]
            .as_u64()
            .unwrap() as usize;
        let pos_acc = &gltf["accessors"][pos_acc_idx];
        assert!(pos_acc.get("min").is_some());
        assert!(pos_acc.get("max").is_some());

        // Re-import via import_glb and verify vertex count, triangle count, and AABB conservation
        let imported = import_glb(&glb_path).expect("import_glb");
        // The cube's 90 degree edges exceed its smoothing angle: 4 corners per face, like Blender.
        assert_eq!(imported.positions.len(), 5 * 24);
        assert_eq!(imported.indices.len(), 5 * 12);
        assert_eq!(imported.normals.len(), imported.positions.len());
        assert_eq!(imported.uvs.len(), imported.positions.len());

        let imp_aabb = imported.aabb();
        assert_vec3_close(imp_aabb.min.to_array(), expected_aabb.min.to_array(), 1e-4);
        assert_vec3_close(imp_aabb.max.to_array(), expected_aabb.max.to_array(), 1e-4);
    }

    #[test]
    fn test_glb_static_pose_is_the_timeline_start_pose() {
        // Rest at the origin, but the first keyframe puts the box at x = -1: a viewer that does not play the
        // animation must show it at x = -1 (glTF is Y-up: z -> y, y -> -z). Unanimated objects keep their rest.
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            fps: 30.0,
            start_frame: 0,
            end_frame: 60,
        };
        scene.meshes.insert("cube".into(), make_unit_cube());
        for id in ["slider", "still"] {
            scene.objects.insert(
                id.into(),
                SceneObject {
                    id: id.into(),
                    mesh_id: "cube".into(),
                    material_id: "studio_clay".into(),
                    transform: Transform {
                        translation: [0.0, 2.0, 0.0],
                        ..Transform::IDENTITY
                    },
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }
        scene.animations.push(AnimTrack {
            target_id: "slider".into(),
            channel: AnimChannel::Translation,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [-1.0, 0.0, 0.5],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 40.0,
                    value: [1.0, 0.0, 0.5],
                    easing: Easing::Linear,
                },
            ],
        });
        let (gltf, _) = parse_glb_json_and_bin(&export_glb_bytes(&scene).expect("export glb"));
        let node = |name: &str| {
            gltf["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .find(|n| n["name"] == name)
                .unwrap()
                .clone()
        };
        let tr = |name: &str| -> Vec<f64> {
            node(name)["translation"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        };
        assert_vec3_close(
            [tr("slider")[0], tr("slider")[1], tr("slider")[2]],
            [-1.0, 0.5, 0.0],
            1e-9,
        );
        assert_vec3_close([tr("still")[0], tr("still")[1], tr("still")[2]], [0.0, 0.0, -2.0], 1e-9);
    }

    #[test]
    fn test_glb_unit_scaling_millimeters() {
        let mut scene = Scene::new();
        scene.units = Units::Millimeters;
        let mut cube = make_unit_cube();
        cube.transform(&Mat4::from_scale(Vec3::splat(1000.0))); // 1000mm = 1m
        scene.meshes.insert("cube_mm".into(), cube);
        scene.objects.insert(
            "part".into(),
            SceneObject {
                id: "part".into(),
                mesh_id: "cube_mm".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 500.0], // +0.5m in Z
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        let bytes = export_glb_bytes(&scene).expect("export mm glb");
        let imported = glb::import_glb_bytes(&bytes).expect("import mm glb");
        let aabb = imported.aabb();
        assert_vec3_close(aabb.min.to_array(), [-0.5, -0.5, 0.0], 1e-4);
        assert_vec3_close(aabb.max.to_array(), [0.5, 0.5, 1.0], 1e-4);
    }

    #[test]
    fn test_glb_pbr_materials_and_all_khr_extensions() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.materials.insert("glass".into(), Material::preset("clear_glass"));
        scene
            .materials
            .insert("car_paint".into(), Material::preset("car_paint"));
        scene.materials.insert("neon".into(), Material::preset("emissive_cyan"));

        for (i, mat_id) in ["glass", "car_paint", "neon"].iter().enumerate() {
            scene.objects.insert(
                format!("obj_{}", i),
                SceneObject {
                    id: format!("obj_{}", i),
                    mesh_id: "cube".into(),
                    material_id: (*mat_id).into(),
                    transform: Transform {
                        translation: [i as f64 * 2.0, 0.0, 0.0],
                        ..Transform::IDENTITY
                    },
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }

        let bytes = export_glb_bytes(&scene).expect("export materials glb");
        let (gltf, _) = parse_glb_json_and_bin(&bytes);

        let exts_used: Vec<&str> = gltf["extensionsUsed"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(exts_used.contains(&"KHR_materials_ior"));
        assert!(exts_used.contains(&"KHR_materials_transmission"));
        assert!(exts_used.contains(&"KHR_materials_clearcoat"));
        assert!(exts_used.contains(&"KHR_materials_emissive_strength"));

        let mats = gltf["materials"].as_array().unwrap();
        let find_mat = |name: &str| mats.iter().find(|m| m["name"].as_str() == Some(name)).unwrap();

        let glass = find_mat("clear_glass");
        assert_eq!(glass["alphaMode"].as_str(), Some("BLEND"));
        assert!(
            glass["extensions"]["KHR_materials_transmission"]["transmissionFactor"]
                .as_f64()
                .unwrap()
                > 0.9
        );
        assert!((glass["extensions"]["KHR_materials_ior"]["ior"].as_f64().unwrap() - 1.52).abs() < 1e-3);

        let paint = find_mat("car_paint");
        assert!(
            paint["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"]
                .as_f64()
                .unwrap()
                > 0.99
        );

        let neon = find_mat("emissive_cyan");
        assert!(neon.get("emissiveFactor").is_some());
        assert!(
            (neon["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
                .as_f64()
                .unwrap()
                - 6.0)
                .abs()
                < 1e-3
        );
    }

    #[test]
    fn captured_volume_and_sheet_survive_glb_in_meters() {
        let mut scene = Scene::new();
        scene.units = Units::Millimeters;
        scene.meshes.insert("cube".into(), make_unit_cube());
        for (name, thickness, distance, alpha) in [
            ("sheet", 0., None, 1.),
            ("tinted", 400., Some(500.), 1.),
            ("clear", 100., None, 0.995),
            ("stored_tint", 50., None, 1.),
            ("stored_slab", 0., Some(200.), 1.),
        ] {
            let mut m = Material::preset("clear_glass");
            m.name = name.into();
            m.alpha = alpha;
            m.thickness = Some(thickness);
            m.attenuation_distance = distance;
            m.attenuation_color = (distance.is_some() || name == "stored_tint").then_some([0.08, 0.68, 0.83]);
            scene.materials.insert(name.into(), m);
            scene.objects.insert(
                name.into(),
                SceneObject {
                    id: name.into(),
                    mesh_id: "cube".into(),
                    material_id: name.into(),
                    transform: Transform::IDENTITY,
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }
        let bytes = export_glb_bytes(&scene).unwrap();
        let (gltf, _) = parse_glb_json_and_bin(&bytes);
        assert!(gltf["extensionsUsed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e == "KHR_materials_volume"));
        let raw = |name: &str| {
            gltf["materials"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["name"] == name)
                .unwrap()
        };
        assert!(raw("sheet")["extensions"]["KHR_materials_volume"].is_null());
        assert!(raw("tinted")["alphaMode"].is_null());
        assert_eq!(raw("clear")["alphaMode"], "BLEND");
        let asset = import_gltf_asset_bytes(&bytes, None).unwrap();
        let material = |name: &str| asset.materials.iter().find(|m| m.name == name).unwrap();
        assert_eq!(material("sheet").thickness, Some(0.));
        assert_eq!(material("clear").thickness, Some(0.1));
        assert_eq!(material("clear").attenuation_distance, None);
        assert_eq!(material("clear").alpha, 0.995);
        assert_eq!(material("clear").attenuation_color, None);
        let stored = material("stored_tint");
        assert_eq!(stored.attenuation_distance, None);
        assert_eq!(stored.attenuation_color, Some([0.08, 0.68, 0.83]));
        assert_eq!(stored.nominal_transmittance(), [1.; 3]);
        let sheet = material("stored_slab");
        assert_eq!(sheet.thickness, Some(0.));
        assert_eq!(sheet.attenuation_distance, Some(0.2));
        assert_eq!(sheet.attenuation_color, Some([0.08, 0.68, 0.83]));
        assert_eq!(sheet.nominal_transmittance(), [1.; 3]);
        let tinted = material("tinted");
        assert_eq!(tinted.thickness, Some(0.4));
        assert_eq!(tinted.attenuation_distance, Some(0.5));
        assert_eq!(tinted.attenuation_color, Some([0.08, 0.68, 0.83]));
        assert_eq!(
            tinted.nominal_transmittance(),
            scene.materials["tinted"].nominal_transmittance()
        );
    }

    #[test]
    fn test_glb_animations_and_skins_and_rigid_bone_attachment() {
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            fps: 24.0,
            start_frame: 0,
            end_frame: 48,
        };
        scene.meshes.insert("cube".into(), make_unit_cube());

        // Add a 2-bone arm rig
        scene.rigs.insert(
            "arm_rig".into(),
            Rig {
                id: "arm_rig".into(),
                origin: Transform {
                    translation: [0.0, 0.0, 0.0],
                    ..Transform::IDENTITY
                },
                bones: vec![
                    Bone {
                        name: "upper".into(),
                        parent: None,
                        head: [0.0, 0.0, 0.0],
                        tail: [0.0, 0.0, 1.0],
                        roll_deg: 0.0,
                    },
                    Bone {
                        name: "lower".into(),
                        parent: Some("upper".into()),
                        head: [0.0, 0.0, 1.0],
                        tail: [0.0, 0.0, 2.0],
                        roll_deg: 0.0,
                    },
                ],
            },
        );

        // Object 1: Smooth-skinned to arm_rig with a non-identity bind transform
        scene.objects.insert(
            "skinned_sleeve".into(),
            SceneObject {
                id: "skinned_sleeve".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 1.0],
                    scale: [0.4, 0.4, 2.0],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: Some(RigAttachment {
                    rig_id: "arm_rig".into(),
                    bone_name: None,
                }),
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        // Object 2: Rigidly attached to "lower" bone
        scene.objects.insert(
            "hand_prop".into(),
            SceneObject {
                id: "hand_prop".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 2.25],
                    scale: [0.5, 0.5, 0.5],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: Some(RigAttachment {
                    rig_id: "arm_rig".into(),
                    bone_name: Some("lower".into()),
                }),
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        // Object 3: Independently animated object (Translation LINEAR, Scale STEP, RotationDeg 360)
        scene.objects.insert(
            "spinner".into(),
            SceneObject {
                id: "spinner".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [3.0, 0.0, 0.5],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        scene.animations.push(AnimTrack {
            target_id: "spinner".into(),
            channel: AnimChannel::Translation,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [3.0, 0.0, 0.5],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 24.0,
                    value: [5.0, 1.0, 2.5],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "spinner".into(),
            channel: AnimChannel::Scale,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [1.0, 1.0, 1.0],
                    easing: Easing::Step,
                },
                Keyframe {
                    frame: 24.0,
                    value: [2.0, 2.0, 2.0],
                    easing: Easing::Step,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "spinner".into(),
            channel: AnimChannel::RotationDeg,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 48.0,
                    value: [0.0, 0.0, 360.0],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "arm_rig".into(),
            channel: AnimChannel::BoneRotDeg { bone: "lower".into() },
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: Easing::CubicInOut,
                },
                Keyframe {
                    frame: 24.0,
                    value: [45.0, 0.0, 0.0],
                    easing: Easing::CubicInOut,
                },
            ],
        });

        let bytes = export_glb_bytes(&scene).expect("export animated+skinned glb");
        let (gltf, _bin) = parse_glb_json_and_bin(&bytes);

        // Verify skins
        let skins = gltf["skins"].as_array().expect("skins present");
        assert_eq!(skins.len(), 1);
        assert_eq!(skins[0]["joints"].as_array().unwrap().len(), 2);
        assert!(skins[0].get("inverseBindMatrices").is_some());

        // Verify skinned node has "skin": 0 and primitive has JOINTS_0 + WEIGHTS_0
        let nodes = gltf["nodes"].as_array().unwrap();
        let sleeve_node = nodes
            .iter()
            .find(|n| n["name"].as_str() == Some("skinned_sleeve"))
            .unwrap();
        assert_eq!(sleeve_node["skin"].as_u64(), Some(0));
        let sleeve_mesh_idx = sleeve_node["mesh"].as_u64().unwrap() as usize;
        let sleeve_attrs = &gltf["meshes"][sleeve_mesh_idx]["primitives"][0]["attributes"];
        assert!(sleeve_attrs.get("JOINTS_0").is_some());
        assert!(sleeve_attrs.get("WEIGHTS_0").is_some());

        // Verify hand_prop is a child of "lower" bone node
        let lower_bone = nodes.iter().find(|n| n["name"].as_str() == Some("lower")).unwrap();
        let hand_idx = nodes
            .iter()
            .position(|n| n["name"].as_str() == Some("hand_prop"))
            .unwrap() as u64;
        assert!(lower_bone["children"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c.as_u64() == Some(hand_idx)));

        // Verify animations (4 channels: translation, scale STEP, rotation, bone rotation)
        let anims = gltf["animations"].as_array().expect("animations present");
        assert_eq!(anims.len(), 1);
        let channels = anims[0]["channels"].as_array().unwrap();
        let samplers = anims[0]["samplers"].as_array().unwrap();
        assert_eq!(channels.len(), 4);
        assert_eq!(samplers.len(), 4);
        assert!(samplers.iter().any(|s| s["interpolation"].as_str() == Some("STEP")));
        assert!(samplers.iter().any(|s| s["interpolation"].as_str() == Some("LINEAR")));

        // Verify bind-pose roundtrip AABB matches NeoBlender bind pose!
        let mut expected_aabb = neoblender_ir::Aabb::EMPTY;
        let cube = &scene.meshes["cube"];
        for id in scene.objects.keys() {
            let w = object_world_matrix(&scene, id);
            expected_aabb = expected_aabb.merge(&cube.transformed(&w).aabb());
        }
        let imported = glb::import_glb_bytes(&bytes).expect("re-import skinned glb");
        assert_eq!(imported.indices.len(), 3 * 12);
        let imp_aabb = imported.aabb();
        assert_vec3_close(imp_aabb.min.to_array(), expected_aabb.min.to_array(), 1e-4);
        assert_vec3_close(imp_aabb.max.to_array(), expected_aabb.max.to_array(), 1e-4);
    }

    #[test]
    fn test_obj_roundtrip_and_parser_edge_cases() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.materials.insert("gold".into(), Material::preset("gold"));
        scene.objects.insert(
            "block_a".into(),
            SceneObject {
                id: "block_a".into(),
                mesh_id: "cube".into(),
                material_id: "gold".into(),
                transform: Transform {
                    translation: [1.0, 2.0, 3.0],
                    rotation_deg: [0.0, 0.0, 45.0],
                    scale: [1.0, 2.0, 1.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "block_b".into(),
            SceneObject {
                id: "block_b".into(),
                mesh_id: "cube".into(),
                material_id: "gold".into(),
                transform: Transform {
                    translation: [-2.0, 0.0, 0.0],
                    ..Transform::IDENTITY
                },
                parent: Some("block_a".into()),
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        let obj_path = temp_path("scene_out.obj");
        export_obj(&scene, &obj_path).expect("export_obj");
        let mtl_path = obj_path.with_extension("mtl");
        assert!(mtl_path.exists(), "companion .mtl file must be written");
        let mtl_txt = std::fs::read_to_string(&mtl_path).unwrap();
        assert!(mtl_txt.contains("newmtl gold"));

        let obj_txt = std::fs::read_to_string(&obj_path).unwrap();
        assert!(obj_txt.contains("mtllib scene_out.mtl"));
        assert!(obj_txt.contains("o block_a"));
        assert!(obj_txt.contains("usemtl gold"));

        let imported = import_obj(&obj_path).expect("import_obj");
        assert_eq!(imported.indices.len(), 2 * 12);
        assert_eq!(imported.normals.len(), imported.positions.len());
        assert_eq!(imported.uvs.len(), imported.positions.len());

        let mut expected_aabb = neoblender_ir::Aabb::EMPTY;
        let cube = &scene.meshes["cube"];
        for id in scene.objects.keys() {
            let w = object_world_matrix(&scene, id);
            expected_aabb = expected_aabb.merge(&cube.transformed(&w).aabb());
        }
        assert_vec3_close(imported.aabb().min.to_array(), expected_aabb.min.to_array(), 1e-4);
        assert_vec3_close(imported.aabb().max.to_array(), expected_aabb.max.to_array(), 1e-4);

        // Test OBJ parser edge cases: negative indices, quads, pentagons, v / v/vt / v//vn / v/vt/vn
        let tricky_obj = r#"
# Test quad + pentagon + negative indices + mixed face formats
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0.5 1.5 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
# Quad using negative indices and v/vt/vn
f -5/-4/-1 -4/-3/-1 -3/-2/-1 -2/-1/-1
# Pentagon using v//vn
f 1//1 2//1 3//1 5//1 4//1
# Triangle using bare v
f 1 2 3
# Triangle using v/vt
f 1/1 2/2 3/3
"#;
        let parsed = obj_stl::import_obj_str(tricky_obj).expect("parse tricky obj");
        // Quad (2 tris) + Pentagon (3 tris) + 2 triangles = 7 triangles
        assert_eq!(parsed.indices.len(), 7);
        assert_eq!(parsed.normals.len(), parsed.positions.len());
        assert_eq!(parsed.uvs.len(), parsed.positions.len());
    }

    #[test]
    fn test_stl_binary_and_ascii_roundtrip() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.objects.insert(
            "cube_obj".into(),
            SceneObject {
                id: "cube_obj".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [2.0, -1.0, 0.5],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [2.0, 4.0, 1.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        let stl_path = temp_path("cube.stl");
        export_stl(&scene, &stl_path).expect("export_stl");
        let raw = std::fs::read(&stl_path).unwrap();
        assert_eq!(raw.len(), 84 + 12 * 50);

        // Verify face normals in binary STL are unit length
        for t in 0..12 {
            let base = 84 + t * 50;
            let nx = f32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let ny = f32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
            let nz = f32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap());
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "STL face normal not unit: {}", len);
        }

        // Re-import binary STL and check welding + watertightness + AABB
        let imported = import_stl(&stl_path).expect("import binary stl");
        assert_eq!(imported.positions.len(), 8, "STL vertices must be cleanly welded");
        assert_eq!(imported.indices.len(), 12);
        assert!(imported.topology_stats().watertight);
        assert_vec3_close(imported.aabb().min.to_array(), [1.0, -3.0, 0.0], 1e-4);
        assert_vec3_close(imported.aabb().max.to_array(), [3.0, 1.0, 1.0], 1e-4);

        // Edge case: binary STL whose 80-byte header starts with "solid " must STILL parse as binary!
        let mut tricky_bin = raw.clone();
        tricky_bin[..12].copy_from_slice(b"solid tricky");
        let imported_tricky = obj_stl::import_stl_bytes(&tricky_bin).expect("binary starting with solid");
        assert_eq!(imported_tricky.positions.len(), 8);
        assert_eq!(imported_tricky.indices.len(), 12);

        // Test ASCII STL import + welding (watertight tetrahedron)
        let ascii_stl = r#"solid tetra
  facet normal 0 0 -1
    outer loop
      vertex 0.0 0.0 0.0
      vertex 0.0 1.0 0.0
      vertex 1.0 0.0 0.0
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0.0 0.0 0.0
      vertex 1.0 0.0 0.0
      vertex 0.0 0.0 1.0
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0.0 0.0 0.0
      vertex 0.0 0.0 1.0
      vertex 0.0 1.0 0.0
    endloop
  endfacet
  facet normal 0.57735 0.57735 0.57735
    outer loop
      vertex 1.0 0.0 0.0
      vertex 0.0 1.0 0.0
      vertex 0.0 0.0 1.0
    endloop
  endfacet
endsolid tetra
"#;
        let ascii_path = temp_path("tetra_ascii.stl");
        std::fs::write(&ascii_path, ascii_stl).unwrap();
        let tetra = import_stl(&ascii_path).expect("import ascii stl");
        assert_eq!(tetra.positions.len(), 4);
        assert_eq!(tetra.indices.len(), 4);
        assert!(tetra.topology_stats().watertight);
    }

    /// Minimal ZIP reader to verify 3MF ZIP archive headers, CRCs, and DEFLATE streams.
    fn extract_zip_entries(zip: &[u8]) -> HashMap<String, Vec<u8>> {
        // Verify EOCD at tail
        assert!(zip.len() >= 22);
        let eocd_off = zip.len() - 22;
        assert_eq!(&zip[eocd_off..eocd_off + 4], b"PK\x05\x06");
        let total_entries = u16::from_le_bytes(zip[eocd_off + 10..eocd_off + 12].try_into().unwrap()) as usize;
        let cd_size = u32::from_le_bytes(zip[eocd_off + 12..eocd_off + 16].try_into().unwrap()) as usize;
        let cd_offset = u32::from_le_bytes(zip[eocd_off + 16..eocd_off + 20].try_into().unwrap()) as usize;
        assert_eq!(cd_offset + cd_size, eocd_off);

        let mut files = HashMap::new();
        let mut cur = cd_offset;
        for _ in 0..total_entries {
            assert_eq!(&zip[cur..cur + 4], b"PK\x01\x02");
            let method = u16::from_le_bytes(zip[cur + 10..cur + 12].try_into().unwrap());
            let crc = u32::from_le_bytes(zip[cur + 16..cur + 20].try_into().unwrap());
            let comp_sz = u32::from_le_bytes(zip[cur + 20..cur + 24].try_into().unwrap()) as usize;
            let uncomp_sz = u32::from_le_bytes(zip[cur + 24..cur + 28].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes(zip[cur + 28..cur + 30].try_into().unwrap()) as usize;
            let extra_len = u16::from_le_bytes(zip[cur + 30..cur + 32].try_into().unwrap()) as usize;
            let comment_len = u16::from_le_bytes(zip[cur + 32..cur + 34].try_into().unwrap()) as usize;
            let lfh_off = u32::from_le_bytes(zip[cur + 42..cur + 46].try_into().unwrap()) as usize;
            let name = std::str::from_utf8(&zip[cur + 46..cur + 46 + name_len])
                .unwrap()
                .to_string();
            cur += 46 + name_len + extra_len + comment_len;

            // Verify Local File Header matches
            assert_eq!(&zip[lfh_off..lfh_off + 4], b"PK\x03\x04");
            let lfh_name_len = u16::from_le_bytes(zip[lfh_off + 26..lfh_off + 28].try_into().unwrap()) as usize;
            let lfh_extra_len = u16::from_le_bytes(zip[lfh_off + 28..lfh_off + 30].try_into().unwrap()) as usize;
            let data_start = lfh_off + 30 + lfh_name_len + lfh_extra_len;
            let comp_data = &zip[data_start..data_start + comp_sz];

            let raw = match method {
                0 => comp_data.to_vec(),
                8 => {
                    let mut dec = DeflateDecoder::new(comp_data);
                    let mut out = Vec::new();
                    dec.read_to_end(&mut out).expect("valid DEFLATE stream");
                    out
                }
                other => panic!("unexpected ZIP method {}", other),
            };
            assert_eq!(raw.len(), uncomp_sz);
            assert_eq!(threemf::crc32_ieee(&raw), crc);
            files.insert(name, raw);
        }
        files
    }

    #[test]
    fn test_3mf_zip_and_xml_validity() {
        // Verify standard IEEE CRC32 test vector
        assert_eq!(threemf::crc32_ieee(b"123456789"), 0xCBF4_3926);

        let mut scene = Scene::new();
        scene.units = Units::Millimeters;
        scene.meshes.insert("bracket".into(), make_unit_cube());
        scene
            .materials
            .insert("pla_blue".into(), Material::preset("matte_plastic"));
        scene.objects.insert(
            "part_1".into(),
            SceneObject {
                id: "part_1".into(),
                mesh_id: "bracket".into(),
                material_id: "pla_blue".into(),
                transform: Transform {
                    translation: [10.0, 20.0, 5.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [20.0, 10.0, 10.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        let path = temp_path("print_part.3mf");
        export_3mf(&scene, &path).expect("export_3mf");
        let zip_bytes = std::fs::read(&path).unwrap();
        let entries = extract_zip_entries(&zip_bytes);

        assert!(entries.contains_key("[Content_Types].xml"));
        assert!(entries.contains_key("_rels/.rels"));
        assert!(entries.contains_key("3D/3dmodel.model"));

        let ct = std::str::from_utf8(&entries["[Content_Types].xml"]).unwrap();
        assert!(ct.contains("application/vnd.ms-package.3dmanufacturing-3dmodel+xml"));
        let rels = std::str::from_utf8(&entries["_rels/.rels"]).unwrap();
        assert!(rels.contains("/3D/3dmodel.model"));

        let model = std::str::from_utf8(&entries["3D/3dmodel.model"]).unwrap();
        assert!(model.contains(r#"unit="millimeter""#));
        assert!(model.contains("<basematerials id=\"1\">"));
        assert!(model.contains(r#"type="model""#));
        assert!(model.contains("<vertices>"));
        assert!(model.contains("<triangles>"));
        assert!(model.contains("<build>"));
        assert!(model.contains("transform=\"20.000000 0.000000 0.000000 0.000000 10.000000 0.000000 0.000000 0.000000 10.000000 10.000000 20.000000 5.000000\""));
        assert!(model.contains("</model>"));
    }

    #[test]
    fn test_usda_structure_materials_hierarchy_and_timesamples() {
        let mut scene = Scene::new();
        scene.units = Units::Centimeters;
        scene.timeline = Timeline {
            fps: 30.0,
            start_frame: 0,
            end_frame: 60,
        };
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.materials.insert("paint".into(), Material::preset("car_paint"));
        scene.objects.insert(
            "parent-node".into(),
            SceneObject {
                id: "parent-node".into(),
                mesh_id: "cube".into(),
                material_id: "paint".into(),
                transform: Transform {
                    translation: [1.0, 2.0, 3.0],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "child-node".into(),
            SceneObject {
                id: "child-node".into(),
                mesh_id: "cube".into(),
                material_id: "paint".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 2.0],
                    ..Transform::IDENTITY
                },
                parent: Some("parent-node".into()),
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.cameras.push(Camera::default());
        scene.lights.push(Light {
            id: "sun".into(),
            kind: LightKind::Sun {
                direction: [0.3, 0.5, -1.0],
                angle_deg: 1.0,
            },
            color: [1.0, 0.98, 0.95],
            energy: 3.0,
        });
        scene.animations.push(AnimTrack {
            target_id: "parent-node".into(),
            channel: AnimChannel::Translation,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [1.0, 2.0, 3.0],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 60.0,
                    value: [10.0, 2.0, 3.0],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "child-node".into(),
            channel: AnimChannel::RotationDeg,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: Easing::EaseInOut,
                },
                Keyframe {
                    frame: 30.0,
                    value: [0.0, 0.0, 90.0],
                    easing: Easing::EaseInOut,
                },
            ],
        });

        let usda_path = temp_path("scene.usda");
        export_usda(&scene, &usda_path).expect("export_usda");
        let text = std::fs::read_to_string(&usda_path).unwrap();

        assert_eq!(text, crate::usda::export_usda_string(&scene).unwrap());
        let mut invalid = scene.clone();
        invalid.cameras[0].target = invalid.cameras[0].position;
        assert!(export_usda(&invalid, &usda_path).unwrap_err().contains("distinct"));
        assert_eq!(std::fs::read_to_string(&usda_path).unwrap(), text);
        invalid.cameras.clear();
        invalid.meshes.get_mut("cube").unwrap().indices[0][0] = u32::MAX;
        assert!(export_usda(&invalid, &usda_path).unwrap_err().contains("index"));
        assert_eq!(std::fs::read_to_string(&usda_path).unwrap(), text);

        assert!(text.starts_with("#usda 1.0"));
        assert!(text.contains(r#"upAxis = "Z""#));
        assert!(text.contains("metersPerUnit = 0.01"));
        assert!(text.contains("startTimeCode = 0"));
        assert!(text.contains("endTimeCode = 60"));
        assert!(text.contains("timeCodesPerSecond = 30"));
        assert!(text.contains(r#"uniform token info:id = "UsdPreviewSurface""#));
        assert!(text.contains(r#"class "_Prototypes""#));
        assert!(text.contains("instanceable = true"));
        assert!(text.contains("prepend references = </Scene/_Prototypes/cube>"));
        assert!(text.contains("double3 xformOp:translate.timeSamples = {"));
        assert!(text.contains("float3 xformOp:rotateXYZ.timeSamples = {"));
        assert!(text.contains(r#"def Xform "parent_node""#));
        assert!(text.contains(r#"def Xform "child_node""#));
        assert!(text.contains(r#"def Camera "main""#));
        assert!(text.contains(r#"def DistantLight "sun""#));

        // Check balanced braces and parentheses
        let open_b = text.chars().filter(|&c| c == '{').count();
        let close_b = text.chars().filter(|&c| c == '}').count();
        assert_eq!(open_b, close_b, "unbalanced curly braces in USDA");
        let open_p = text.chars().filter(|&c| c == '(').count();
        let close_p = text.chars().filter(|&c| c == ')').count();
        assert_eq!(open_p, close_p, "unbalanced parentheses in USDA");
    }

    #[test]
    fn test_unified_dispatchers() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.objects.insert(
            "c".into(),
            SceneObject {
                id: "c".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        for ext in ["glb", "obj", "stl", "3mf", "usda"] {
            let p = temp_path(&format!("dispatch_test.{}", ext));
            let msg = export_by_extension(&scene, &p).expect("dispatch export");
            assert!(!msg.is_empty());
            assert!(p.exists());
            if matches!(ext, "glb" | "obj" | "stl") {
                let m = import_mesh(&p).expect("dispatch import");
                assert_eq!(m.indices.len(), 12);
            }
        }

        assert!(export_by_extension(&scene, &temp_path("bad.xyz")).is_err());
        assert!(import_mesh(&temp_path("bad.xyz")).is_err());
    }

    #[test]
    fn test_glb_import_u8_u32_non_indexed_interleaved_and_matrix_nodes() {
        // Construct a synthetic GLB testing:
        // - interleaved bufferView (byteStride=32: pos@0, norm@12, uv@24)
        // - u8 indices (5121)
        // - u32 indices (5125)
        // - non-indexed primitive
        // - node with explicit 4x4 "matrix" transform
        let mut bin: Vec<u8> = Vec::new();
        // 3 vertices interleaved (32 bytes each = 96 bytes)
        let verts = [
            ([0.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0]),
            ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [1.0f32, 0.0]),
            ([0.0f32, 0.0, -1.0], [0.0f32, 1.0, 0.0], [0.0f32, 1.0]),
        ];
        for (p, n, uv) in verts {
            for x in p {
                bin.extend_from_slice(&x.to_le_bytes());
            }
            for x in n {
                bin.extend_from_slice(&x.to_le_bytes());
            }
            for x in uv {
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
        // u8 indices at offset 96 (3 bytes + 1 pad)
        let idx_u8_off = bin.len();
        bin.extend_from_slice(&[0u8, 1, 2, 0]);
        // u32 indices at offset 100 (12 bytes)
        let idx_u32_off = bin.len();
        for i in [0u32, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }

        let gltf = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [
                { "mesh": 0, "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 10,20,30,1] },
                { "mesh": 1, "translation": [-5.0, 0.0, 0.0] },
                { "mesh": 2 }
            ],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3 }] },
                { "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 4 }] },
                { "primitives": [{ "attributes": { "POSITION": 0 } }] }
            ],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 96, "byteStride": 32 },
                { "buffer": 0, "byteOffset": idx_u8_off, "byteLength": 3 },
                { "buffer": 0, "byteOffset": idx_u32_off, "byteLength": 12 }
            ],
            "accessors": [
                { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 1, "byteOffset": 0, "componentType": 5121, "count": 3, "type": "SCALAR" },
                { "bufferView": 2, "byteOffset": 0, "componentType": 5125, "count": 3, "type": "SCALAR" }
            ]
        });

        let mut json_bytes = serde_json::to_vec(&gltf).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(0x20);
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb_bytes = Vec::with_capacity(total);
        glb_bytes.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb_bytes.extend_from_slice(&2u32.to_le_bytes());
        glb_bytes.extend_from_slice(&(total as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb_bytes.extend_from_slice(&json_bytes);
        glb_bytes.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb_bytes.extend_from_slice(&bin);

        let mesh = glb::import_glb_bytes(&glb_bytes).expect("parse synthetic glb");
        assert_eq!(mesh.positions.len(), 9);
        assert_eq!(mesh.indices.len(), 3);
        assert_eq!(mesh.normals.len(), 9);
        assert_eq!(mesh.uvs.len(), 9);
        // Node 0 translated by (10, 20, 30) in glTF Y-up => (10, -30, 20) in HB Z-up!
        assert_vec3_close(mesh.positions[0], [10.0, -30.0, 20.0], 1e-4);
    }

    #[test]
    fn glb_keeps_the_initial_projection_and_camera_optics_keys() {
        let mut scene = Scene::default();
        scene.units = Units::Centimeters;
        scene.cameras.push(Camera {
            id: "product".into(),
            lens_mm: 24.,
            ..Default::default()
        });
        scene.cameras.push(Camera {
            id: "fixed".into(),
            ..Default::default()
        });
        scene.timeline = Timeline {
            fps: 25.,
            start_frame: 10,
            end_frame: 20,
        };
        for (channel, a, b) in [
            (AnimChannel::CameraLens, 50., 100.),
            (AnimChannel::CameraFocus, 5., 15.),
            (AnimChannel::CameraFstop, 1., 5.),
        ] {
            scene.animations.push(AnimTrack {
                target_id: "product".into(),
                channel,
                keyframes: vec![
                    Keyframe {
                        frame: 0.,
                        value: [a; 3],
                        easing: Easing::Linear,
                    },
                    Keyframe {
                        frame: 20.,
                        value: [b; 3],
                        easing: Easing::Step,
                    },
                ],
            });
        }
        let (gltf, _) = parse_glb_json_and_bin(&export_glb_bytes(&scene).unwrap());
        let cam = &gltf["cameras"][0];
        let mut first = scene.cameras[0].clone();
        first.lens_mm = 75.;
        assert!((cam["perspective"]["yfov"].as_f64().unwrap() - first.fov_y_rad(4. / 3.)).abs() < 1e-12);
        let meta = &cam["extras"]["neoblenderOptics"];
        assert_eq!(meta["lensMm"], 75.);
        assert_eq!(meta["focusDistance"], 10.);
        assert_eq!(meta["fstop"], 3.);
        assert_eq!(meta["metersPerUnit"], 0.01);
        assert_eq!(meta["timeline"], serde_json::json!(scene.timeline));
        assert_eq!(meta["tracks"], serde_json::json!(scene.animations));
        assert!(gltf["cameras"][1].get("extras").is_none());
        let target = &gltf["animations"][0]["channels"][0]["target"];
        assert_eq!(target["path"], "pointer");
        assert_eq!(
            target["extensions"]["KHR_animation_pointer"]["pointer"],
            "/cameras/0/perspective/yfov"
        );
    }

    #[test]
    fn gltf_camera_and_punctual_light_nodes() {
        let mut scene = Scene::default();
        scene.cameras.push(Camera {
            position: [0.0, -5.0, 2.0],
            target: [0.0, 0.0, 2.0],
            ..Camera::default()
        });
        scene.lights.push(Light {
            id: "sun".into(),
            kind: LightKind::Sun {
                direction: [0.0, 1.0, 0.0],
                angle_deg: 0.53,
            },
            color: [1.0, 0.9, 0.8],
            energy: 2.0,
        });
        scene.timeline = Timeline {
            fps: 30.0,
            start_frame: 0,
            end_frame: 1,
        };
        scene.animations.push(AnimTrack {
            target_id: scene.cameras[0].id.clone(),
            channel: AnimChannel::CameraPos,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, -5.0, 2.0],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 1.0,
                    value: [1.0, -5.0, 2.0],
                    easing: Easing::Linear,
                },
            ],
        });
        let (gltf, _) = parse_glb_json_and_bin(&export_glb_bytes(&scene).unwrap());
        assert_eq!(gltf["cameras"][0]["type"], "perspective");
        assert_eq!(gltf["nodes"][0]["camera"], 0);
        assert_eq!(gltf["nodes"][0]["translation"], serde_json::json!([0.0, 2.0, 5.0]));
        assert_eq!(
            gltf["extensions"]["KHR_lights_punctual"]["lights"][0]["type"],
            "directional"
        );
        assert_eq!(gltf["nodes"][1]["extensions"]["KHR_lights_punctual"]["light"], 0);
        assert_eq!(gltf["animations"][0]["channels"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_glb_animation_exact_yup_values_and_quaternions() {
        let mut scene = Scene::new();
        scene.units = Units::Centimeters; // 0.01 scale
        scene.timeline = Timeline {
            fps: 20.0,
            start_frame: 0,
            end_frame: 20,
        };
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.objects.insert(
            "mover".into(),
            SceneObject {
                id: "mover".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.animations.push(AnimTrack {
            target_id: "mover".into(),
            channel: AnimChannel::Translation,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [100.0, 200.0, 300.0],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 20.0,
                    value: [400.0, 500.0, 600.0],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "mover".into(),
            channel: AnimChannel::RotationDeg,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 20.0,
                    value: [0.0, 0.0, 60.0],
                    easing: Easing::Linear,
                },
            ],
        });

        let bytes = export_glb_bytes(&scene).unwrap();
        let (gltf, bin) = parse_glb_json_and_bin(&bytes);
        let anim = &gltf["animations"][0];
        let samplers = anim["samplers"].as_array().unwrap();
        let channels = anim["channels"].as_array().unwrap();
        assert_eq!(channels.len(), 2);

        // Inspect translation sampler output (index 0)
        let t_out_acc = samplers[0]["output"].as_u64().unwrap() as usize;
        let t_bv = gltf["accessors"][t_out_acc]["bufferView"].as_u64().unwrap() as usize;
        let t_off = gltf["bufferViews"][t_bv]["byteOffset"].as_u64().unwrap() as usize;
        let t0 = [
            f32::from_le_bytes(bin[t_off..t_off + 4].try_into().unwrap()) as f64,
            f32::from_le_bytes(bin[t_off + 4..t_off + 8].try_into().unwrap()) as f64,
            f32::from_le_bytes(bin[t_off + 8..t_off + 12].try_into().unwrap()) as f64,
        ];
        // (100, 200, 300) cm -> (1, 2, 3) m Z-up -> (1, 3, -2) m Y-up
        assert_vec3_close(t0, [1.0, 3.0, -2.0], 1e-5);

        // Inspect rotation sampler output (index 1): +60 deg around Z in HB => +60 deg around Y in glTF
        let r_out_acc = samplers[1]["output"].as_u64().unwrap() as usize;
        let r_bv = gltf["accessors"][r_out_acc]["bufferView"].as_u64().unwrap() as usize;
        let r_off = gltf["bufferViews"][r_bv]["byteOffset"].as_u64().unwrap() as usize + 16; // 2nd keyframe
        let qx = f32::from_le_bytes(bin[r_off..r_off + 4].try_into().unwrap()) as f64;
        let qy = f32::from_le_bytes(bin[r_off + 4..r_off + 8].try_into().unwrap()) as f64;
        let qz = f32::from_le_bytes(bin[r_off + 8..r_off + 12].try_into().unwrap()) as f64;
        let qw = f32::from_le_bytes(bin[r_off + 12..r_off + 16].try_into().unwrap()) as f64;
        assert!(qx.abs() < 1e-5);
        assert!((qy - 30.0f64.to_radians().sin()).abs() < 1e-5);
        assert!(qz.abs() < 1e-5);
        assert!((qw - 30.0f64.to_radians().cos()).abs() < 1e-5);
    }

    #[test]
    fn test_mirrored_negative_scale_outward_winding_and_invisible_parent() {
        let mut scene = Scene::new();
        scene.meshes.insert("cube".into(), make_unit_cube());
        scene.objects.insert(
            "empty_parent".into(),
            SceneObject {
                id: "empty_parent".into(),
                mesh_id: "".into(),
                material_id: "".into(),
                transform: Transform {
                    translation: [10.0, 0.0, 0.0],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: false,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "mirrored_child".into(),
            SceneObject {
                id: "mirrored_child".into(),
                mesh_id: "cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [0.0, 2.0, 1.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [-2.0, 1.0, 1.0], // det < 0 mirror!
                },
                parent: Some("empty_parent".into()),
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        // GLB roundtrip preserves positive outward signed volume & exact AABB
        let glb_bytes = export_glb_bytes(&scene).unwrap();
        let glb_imp = glb::import_glb_bytes(&glb_bytes).unwrap();
        assert!(
            glb_imp.signed_volume() > 1.9,
            "GLB mirrored volume must be positive: {}",
            glb_imp.signed_volume()
        );
        assert_vec3_close(glb_imp.aabb().min.to_array(), [9.0, 1.5, 0.5], 1e-4);
        assert_vec3_close(glb_imp.aabb().max.to_array(), [11.0, 2.5, 1.5], 1e-4);

        // OBJ roundtrip preserves positive outward volume & AABB
        let obj_p = temp_path("mirrored.obj");
        export_obj(&scene, &obj_p).unwrap();
        let obj_imp = import_obj(&obj_p).unwrap();
        assert!(obj_imp.signed_volume() > 1.9);
        assert_vec3_close(obj_imp.aabb().min.to_array(), [9.0, 1.5, 0.5], 1e-4);

        // STL roundtrip preserves positive outward volume & AABB
        let stl_p = temp_path("mirrored.stl");
        export_stl(&scene, &stl_p).unwrap();
        let stl_imp = import_stl(&stl_p).unwrap();
        assert!(stl_imp.signed_volume() > 1.9);
        assert_vec3_close(stl_imp.aabb().min.to_array(), [9.0, 1.5, 0.5], 1e-4);

        // 3MF exports cleanly with baked mirror geometry and all Units variants
        for (u, expected) in [
            (Units::Millimeters, r#"unit="millimeter""#),
            (Units::Centimeters, r#"unit="centimeter""#),
            (Units::Meters, r#"unit="meter""#),
            (Units::Inches, r#"unit="inch""#),
            (Units::Feet, r#"unit="foot""#),
        ] {
            scene.units = u;
            let z = threemf::export_3mf_bytes(&scene).unwrap();
            let entries = extract_zip_entries(&z);
            let model = std::str::from_utf8(&entries["3D/3dmodel.model"]).unwrap();
            assert!(model.contains(expected), "3MF missing {}", expected);
        }
    }
}
