use super::*;
use neoblender_ir::{Bone, ProceduralTex, RigAttachment, SceneObject};

fn object(id: &str, mesh: &str) -> SceneObject {
    SceneObject {
        id: id.into(),
        mesh_id: mesh.into(),
        material_id: "studio_clay".into(),
        transform: Transform::IDENTITY,
        parent: None,
        rig_attach: None,
        visible: true,
        collection: "Scene".into(),
        tags: vec![],
    }
}

// Reference implementation of the old, fully materialized export input.
// Use a single lookup table to assign first-use indices independently.
fn expanded(mesh: &TriMesh) -> TriMesh {
    if mesh.source_normals && mesh.normals.len() == mesh.positions.len() {
        return mesh.clone();
    }
    let mut output = TriMesh {
        source_normals: true,
        texture_spaces: mesh.texture_spaces.clone(),
        ..TriMesh::default()
    };
    let mut slots = HashMap::new();
    let count = mesh.positions.len();
    for (&tri, corners) in mesh.indices.iter().zip(mesh.corner_normals()) {
        let mut indices = [0u32; 3];
        for (i, (v, n)) in tri.into_iter().zip(corners).enumerate() {
            let v = v as usize;
            let key = (v, n.map(|x| (x * 1e6).round() as i32));
            indices[i] = *slots.entry(key).or_insert_with(|| {
                let index = output.positions.len() as u32;
                output.positions.push(mesh.positions[v]);
                output.normals.push(n);
                if mesh.uvs.len() == count {
                    output.uvs.push(mesh.uvs[v]);
                }
                if mesh.extra_uvs.len() == count {
                    output.extra_uvs.push(mesh.extra_uvs[v]);
                }
                if mesh.skin_joints.len() == count {
                    output.skin_joints.push(mesh.skin_joints[v]);
                }
                if mesh.skin_weights.len() == count {
                    output.skin_weights.push(mesh.skin_weights[v]);
                }
                index
            });
        }
        output.indices.push(indices);
    }
    output
}

fn scene(skin_first: bool) -> Scene {
    let mut scene = Scene::new();
    let mut material = Material::preset("studio_clay");
    material.procedural = ProceduralTex::Checker {
        scale: 4.,
        color2: [0.25, 0.5, 0.],
    };
    scene.materials.insert("tiles".into(), material);
    let mut mesh = TriMesh::new(
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 1., 0.],
            [99.; 3], // only authored meshes retain unused vertices
        ],
        vec![[1, 2, 0], [2, 1, 4], [0, 2, 3], [0, 3, 1], [1, 1, 2]],
    );
    mesh.extra_uvs = (0..6).map(|i| [1. - i as f64 * 0.125, 0.75]).collect();
    mesh.texture_spaces.push(Some(Mat4::from_scale(Vec3::splat(0.75))));
    scene.meshes.insert("part".into(), mesh);
    scene.meshes.insert("empty".into(), TriMesh::default());
    // This invalid mesh never contributes geometry, even as an ancestor.
    scene.meshes.insert(
        "hidden".into(),
        TriMesh {
            positions: vec![[1.; 3]],
            indices: vec![[42; 3]],
            ..TriMesh::default()
        },
    );
    scene.objects.insert("empty".into(), object("empty", "empty"));
    let mut parent = object("parent", "hidden");
    parent.visible = false;
    scene.objects.insert("parent".into(), parent);
    scene.rigs.insert(
        "rig".into(),
        Rig {
            id: "rig".into(),
            origin: Transform::IDENTITY,
            bones: (0..2)
                .map(|i| Bone {
                    name: format!("joint{i}"),
                    parent: None,
                    head: [i as f64, 0., 0.],
                    tail: [i as f64, 0., 2.],
                    roll_deg: 0.,
                })
                .collect(),
        },
    );
    for (i, name) in ["a", "b", "c", "d", "e"].into_iter().enumerate() {
        let mut obj = object(name, "part");
        obj.transform.translation[0] = i as f64 * 0.25;
        if (i == 0 && skin_first) || i == 2 || i == 3 {
            obj.rig_attach = Some(RigAttachment {
                rig_id: "rig".into(),
                bone_name: None,
            });
        } else {
            obj.parent = Some("parent".into());
        }
        if i != 3 {
            obj.material_id = "tiles".into();
        }
        scene.objects.insert(name.into(), obj);
    }
    scene
}

#[test]
fn split_upload_matches_expanded_bytes_for_rigid_and_skinned_instances() {
    for skin_first in [false, true] {
        for angle in [0., 45., 180.] {
            for (authored, weights, partial) in [
                (false, false, false),
                (false, true, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                let mut scene = scene(skin_first);
                let mesh = scene.meshes.get_mut("part").unwrap();
                mesh.smooth_angle_deg = angle;
                if !skin_first && !weights && !authored {
                    // The split can be smaller than its source. Only the
                    // referenced positions need distance-based weights.
                    mesh.positions.resize(32, [100.; 3]);
                    mesh.uvs.resize(32, [0.; 2]);
                    mesh.extra_uvs.resize(32, [0.; 2]);
                }
                if weights {
                    mesh.skin_joints = (0..6).map(|i| [i % 2, 1, 8, 0]).collect();
                    mesh.skin_weights = (0..6).map(|i| [0., i as f32, -1., 0.]).collect();
                }
                if authored {
                    mesh.source_normals = true;
                    mesh.normals.fill([3., 4., 0.]);
                }
                if partial {
                    // Partial streams trigger calculated normals and weights.
                    mesh.normals.pop();
                    mesh.skin_weights.pop();
                    mesh.uvs.pop();
                }
                let reference = expanded(mesh);
                let vertices = reference.positions.len();
                let actual = export_glb_bytes(&scene).unwrap();
                scene.meshes.insert("part".into(), reference);
                let expected = export_glb_bytes(&scene).unwrap();
                assert!(
                    actual == expected,
                    "skin_first={skin_first}, angle={angle}, authored={authored}, weights={weights}, partial={partial}"
                );

                let n = u32::from_le_bytes(actual[12..16].try_into().unwrap()) as usize;
                let doc: Value = serde_json::from_slice(&actual[20..20 + n]).unwrap();
                let meshes = doc["meshes"].as_array().unwrap();
                // A different bind transform requires new distance-based
                // weights. Author-provided weights can be shared.
                assert_eq!(meshes.len(), if skin_first && (!weights || partial) { 4 } else { 3 });
                assert!(meshes[0]["extras"]["neoblender"]["texture_from_local"].is_object());
                let first = &meshes[0]["primitives"][0]["attributes"];
                for m in meshes {
                    let attrs = &m["primitives"][0]["attributes"];
                    assert_eq!(attrs["POSITION"], first["POSITION"]);
                    assert_eq!(attrs["NORMAL"], first["NORMAL"]);
                    assert_eq!(attrs.get("TEXCOORD_0").is_some(), !partial);
                    assert!(attrs.get("TEXCOORD_1").is_some());
                    for accessor in attrs.as_object().unwrap().values() {
                        assert_eq!(doc["accessors"][accessor.as_u64().unwrap() as usize]["count"], vertices);
                    }
                }
            }
        }
    }
}

#[test]
fn index_width_uses_the_exported_vertex_count() {
    let mut scene = Scene::new();
    scene.objects.insert("a".into(), object("a", "mesh"));
    // Both sources have 65535 vertices. Only the second references them all.
    for (last, component) in [(65533, COMP_U16), (65534, COMP_U32)] {
        let mut mesh = TriMesh {
            positions: vec![[1.; 3]; 65535],
            indices: (0..65532).step_by(3).map(|i| [i, i + 1, i + 2]).collect(),
            ..TriMesh::default()
        };
        mesh.indices.push([65532, 65533, last]);
        scene.meshes.insert("mesh".into(), mesh);
        let bytes = export_glb_bytes(&scene).unwrap();
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
        let primitive = &doc["meshes"][0]["primitives"][0];
        let indices = &doc["accessors"][primitive["indices"].as_u64().unwrap() as usize];
        assert_eq!(indices["componentType"], component);
        assert_eq!(indices["count"], 65535);
        assert!(primitive["attributes"].get("TEXCOORD_0").is_none());
        assert!(primitive["attributes"].get("TEXCOORD_1").is_none());
        assert_eq!(bytes.len() % 4, 0);
    }
}

#[test]
fn large_split_blocks_match_authored_mesh_and_both_delivery_paths() {
    // The first pass through the triangles introduces vertices in order.
    // Reuse each triangle three times so the wide index block is tight
    // while the normal allocation has excess capacity. Skins follow.
    let mut scene = scene(true);
    let mesh = TriMesh {
        positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].repeat(30_000),
        normals: vec![[0., 0., 1.]; 90_000],
        uvs: vec![[0.125, 0.25]; 90_000],
        extra_uvs: vec![[0.5, 0.75]; 90_000],
        indices: (0..90_000u32)
            .step_by(3)
            .map(|i| [i, i + 1, i + 2])
            .collect::<Vec<_>>()
            .repeat(3),
        ..TriMesh::default()
    };
    scene.meshes.insert("flat".into(), mesh);
    scene.objects.insert("0".into(), object("0", "flat"));
    let parts = build_glb(&scene, &BTreeMap::new()).unwrap();
    let mut bytes = Vec::new();
    let size = parts.write_to(&mut bytes).unwrap();
    assert_eq!(size, bytes.len());
    assert!(parts.into_bytes() == bytes);
    scene.meshes.get_mut("flat").unwrap().source_normals = true;
    assert!(export_glb_bytes(&scene).unwrap() == bytes);
}
