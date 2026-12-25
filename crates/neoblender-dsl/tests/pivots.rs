use neoblender_dsl::SceneSession;
use neoblender_ir::{Transform, TriMesh, Vec3};
use neoblender_kernel::evaluate_frame;

#[test]
fn empty_parent_propagates_animation_and_exports_only_a_transform() {
    let mut s = SceneSession::new();
    let (summary, _) = s
        .eval_script(
            r#"
        rig = empty(pos=(1,2,3))
        arm = pivot() | move(2,0,0) | parent(rig)
        pin = cube(1) | ground() | parent(arm)
        cam("front", pos=(5,5,5), target=arm)
        anim(rig, 0..10, rot=(0,0,90))
        "#,
            true,
        )
        .unwrap();
    assert_eq!(summary.object_count, 1);
    assert_eq!(summary.total_tris, 12);
    assert_eq!(summary.objects["pin"].pos, [3., 2., 3.5]);
    assert_eq!(s.scene.cameras[0].target, [3., 2., 3.]);
    let root = &s.scene.objects["rig"];
    assert!(!root.visible);
    assert_eq!(root.mesh_id, s.scene.objects["arm"].mesh_id);
    assert!(s.scene.meshes[&root.mesh_id].positions.is_empty());
    let final_frame = evaluate_frame(&s.scene, 10.);
    let tip = final_frame.object_world["pin"].transform_point(Vec3::ZERO);
    assert!((tip - Vec3::new(1., 4., 3.)).length() < 1e-10);
    let glb = neoblender_export::export_glb_bytes(&s.scene).unwrap();
    let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
    let nodes = doc["nodes"].as_array().unwrap();
    let index = |name: &str| nodes.iter().position(|n| n["name"] == name).unwrap();
    assert!(nodes[index("rig")].get("mesh").is_none());
    assert!(nodes[index("arm")].get("mesh").is_none());
    assert_eq!(nodes[index("rig")]["children"][0], index("arm"));
    assert_eq!(nodes[index("arm")]["children"][0], index("pin"));
    assert!(doc["animations"][0]["channels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["target"]["node"] == index("rig") && c["target"]["path"] == "rotation"));
}

#[test]
fn rotated_bounds_use_vertices_for_placement_and_summaries() {
    let mut s = SceneSession::new();
    let (summary, _) = s
        .eval_script(
            r#"
        base = pivot()
        pivot_a = empty(pos=(3,0,0), rot=(0,0,45), parent=base)
        wheel = cyl(1,2,8) | parent(pivot_a)
        stop = cube(1) | beside(wheel, "+x")
        "#,
            true,
        )
        .unwrap();
    assert!((summary.objects["wheel"].size[0] - 2.).abs() < 1e-10);
    assert!((summary.objects["stop"].pos[0] - 4.5).abs() < 1e-10);
    let mesh = &s.scene.meshes[&s.scene.objects["wheel"].mesh_id];
    for rotation_deg in [[0., 0., 0.], [34., -13., 63.]] {
        let world = Transform {
            translation: [-2., 1., -5.],
            rotation_deg,
            scale: [-1., 2., 0.4],
        }
        .to_mat4();
        let want = mesh.transformed(&world).aabb();
        let got = mesh.transformed_aabb(&world);
        assert_eq!(got.min, want.min);
        assert_eq!(got.max, want.max);
        assert!(!TriMesh::default().transformed_aabb(&world).is_valid());
    }
}

#[test]
fn reverse_named_pivots_survive_evaluation_export_and_import() {
    use std::fmt::Write;
    const N: usize = 1024;
    let mut s = SceneSession::new();
    let mut source = String::from("units(\"m\")\n");
    for i in (1..=N).rev() {
        write!(source, "p{i:04}=pivot()|move(1,0,0)").unwrap();
        if i != N {
            write!(source, "|parent(p{:04})", i + 1).unwrap();
        }
        source.push('\n');
    }
    source.push_str("leaf=cube(1)|ground()|parent(p0001)\nanim(p1024,0..10,move=(10,0,0),ease=\"linear\")");
    let (summary, _) = s.eval_script(&source, true).unwrap();
    let scene = &s.scene;
    assert_eq!(summary.objects["leaf"].pos, [1024., 0., 0.5]);
    for f in [0., 5., 10.] {
        let frame = evaluate_frame(scene, f);
        assert_eq!(frame.object_aabb["leaf"].center().x, 1024. + f);
    }
    let bytes = neoblender_export::export_glb_bytes(scene).unwrap();
    let imported = neoblender_export::import_gltf_asset_bytes(&bytes, None).unwrap();
    let mesh = imported.merged().0;
    assert_eq!(mesh.indices.len(), 12);
    assert_eq!(mesh.aabb().center().to_array(), [1024., 0., 0.5]);
    let usd = neoblender_export::usda::export_usda_string(scene).unwrap();
    assert_eq!(usd.matches("def Xform \"p").count(), N);
    assert!(usd.contains("def Xform \"leaf\""));
    assert_eq!(usd.matches('{').count(), usd.matches('}').count());
    assert!(usd.len() < 2 << 20);
}

#[test]
fn cycles_do_not_repeat_transforms_or_swallow_valid_children() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"a=pivot()|move(1,0,0)
b=pivot()|move(9,0,0)|parent(a)
parent(a,b)
leaf=cube(1)|ground()|parent(a)
other=cube(1)|ground()|parent("absent")"#,
        true,
    )
    .unwrap();
    let scene = &s.scene;
    let frame = evaluate_frame(scene, 0.);
    for (name, x) in [("leaf", 1.), ("other", 0.)] {
        assert_eq!(frame.object_aabb[name].center().x, x);
        assert_eq!(scene.object_world(name), frame.object_world[name]);
    }
    let usd = neoblender_export::usda::export_usda_string(scene).unwrap();
    assert!(usd.contains("def Xform \"other\""));
    assert!(usd.contains("def Xform \"leaf\""));
}
