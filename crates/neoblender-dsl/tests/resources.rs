use neoblender_dsl::SceneSession;
use neoblender_ir::SceneSummary;

#[test]
fn named_primitives_share_buffers_and_detach_on_geometry_edits() {
    let mut s = SceneSession::new();
    let (summary, _) = s
        .eval_script(
            r#"
        a = sphere(0.1, 24, 16) | move(0.1234,2,3) | tag("pin")
        b = sphere(0.1, 24, 16) | translate((1,0,0)) | parent("a") | mat("gold")
        c = sphere(0.10000001, 24, 16)
        anim(a, 0..10, rot=(0,0,90))
        "#,
            true,
        )
        .unwrap();
    assert_eq!(summary.object_count, 3);
    assert_eq!(summary.unique_meshes, 2);
    assert_eq!(summary.objects["a"].mesh, summary.objects["b"].mesh);
    assert_ne!(summary.objects["a"].mesh, summary.objects["c"].mesh);
    assert_eq!(s.scene.objects["a"].tags, ["pin"]);
    assert_eq!(s.scene.objects["b"].parent.as_deref(), Some("a"));
    assert_eq!(s.scene.objects["b"].transform.translation, [1., 0., -0.1]);
    let child = s.scene.objects["b"].mesh_id.clone();
    let old = serde_json::to_value(&s.scene.meshes[&child]).unwrap();
    s.snapshot("shared");
    let (edited, diff) = s.eval_script("a = cube(3)\na = cube(2)", false).unwrap();
    // The child still uses the shared mesh, but follows its moved parent.
    assert_ne!(summary.objects["b"].pos, edited.objects["b"].pos);
    assert_eq!(diff.modified, ["a", "b"]);
    assert_ne!(s.scene.objects["a"].mesh_id, child);
    assert_eq!(serde_json::to_value(&s.scene.meshes[&child]).unwrap(), old);
    s.rollback("shared").unwrap();
    assert_eq!(s.scene.objects["a"].mesh_id, child);
}

#[test]
fn replacement_cannot_poison_the_recipe_cache() {
    let mut s = SceneSession::new();
    let (v, _) = s
        .eval_script(
            r#"
        a = cube(1)
        a = cube(2)
        b = cube(1)
        c = cube(1) | ground()
        d = cube(1) | ground() | move(0,0,3)
        e = cube(1) | rot(0,0,45)
        "#,
            true,
        )
        .unwrap();
    assert_eq!(v.objects["a"].size, [2.; 3]);
    assert_eq!(v.objects["b"].size, [1.; 3]);
    assert_eq!(v.objects["c"].mesh, v.objects["d"].mesh);
    assert_eq!(v.objects["d"].pos, [0., 0., 3.5]);
    assert!(v.objects["e"].size[0] > 1.4);
    assert_ne!(v.objects["b"].mesh, v.objects["e"].mesh);
}

#[test]
fn custom_materials_compare_all_inputs_and_keep_numbered_references() {
    let mut s = SceneSession::new();
    s.eval_script(
        r##"
        a = cube(1) | mat("paint", color=#ff0000)
        b = cube(1) | mat("paint", base_color=#ff0000)
        c = cube(1) | mat("paint", color=#ff0000, coat_weight=0.6)
        d = cube(1) | mat("paint_2")
        e = cube(1) | mat("paint", color=#ff0000)
        expect("material", b, "paint_2")
        "##,
        true,
    )
    .unwrap();
    assert_eq!(s.scene.materials.len(), 3);
    assert_eq!(s.scene.objects["b"].material_id, "paint_1");
    assert_eq!(s.scene.objects["d"].material_id, "paint_1");
    assert_eq!(s.scene.objects["e"].material_id, "paint_1");
    assert_eq!(s.scene.objects["c"].material_id, "paint_3");
    assert!(s.verify_expectations(None).unwrap().all_passed());
    let (summary, diff) = s.eval_script(r#"set_material(b, "steel")"#, false).unwrap();
    assert_eq!(diff.modified, ["b"]);
    assert_eq!(summary.objects["a"].mat, "paint_1");
    assert_eq!(summary.objects["b"].mat, "steel");
    assert_eq!(
        serde_json::to_value(summary).unwrap(),
        serde_json::to_value(SceneSummary::from_scene(&s.scene)).unwrap()
    );
}

#[test]
fn unchanged_restyles_reuse_their_bindings_across_incremental_edits() {
    let mut s = SceneSession::new();
    s.scene.images.insert("ink", 1, 1, vec![255; 4]).unwrap();
    s.eval_script(
        r#"
        a = cube(1)
        restyle("a",base_color_map="ink")
        b = cube(1)
        restyle("b",roughness=0.2)
        restyle("b",roughness=0.7)
        "#,
        true,
    )
    .unwrap();
    let original = s.scene.materials.clone();
    for _ in 0..12 {
        let (_, diff) = s.eval_script("", false).unwrap();
        assert!(diff.modified.is_empty());
        assert_eq!(s.scene.materials, original);
    }

    // An in-place host edit must survive resolution of both layers.
    let id = s.scene.objects["b"].material_id.clone();
    s.scene.materials.get_mut(&id).unwrap().metallic = 0.8;
    let (_, diff) = s.eval_script("", false).unwrap();
    assert_eq!(diff.modified, ["b"]);
    let actual = &s.scene.materials[&s.scene.objects["b"].material_id];
    assert_eq!((actual.metallic, actual.roughness), (0.8, 0.7));

    // Names with numeric suffixes belong to the host, too.
    let mut named = s.scene.materials["studio_clay"].clone();
    named.name = "ink_42".into();
    s.scene.materials.insert(named.name.clone(), named);
    s.eval_script(r#"set_material(a,"ink_42")"#, false).unwrap();
    assert!(s.scene.objects["a"].material_id.starts_with("ink_42_"));
    assert!(s.scene.materials["ink_42"].maps.is_none());
    assert!(s.eval_script("", false).unwrap().1.modified.is_empty());
}

#[test]
fn instance_edits_preserve_animation_visibility_and_are_atomic() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        _p = box(1,2,3)
        inst(_p, at=[(0,0,0),(1,2,3)], rot=[(0,0,45),(0,90,0)], prefix="pin")
        turntable("pin_1_1", 0..20)
        hide("pin_1_1")
        "#,
        true,
    )
    .unwrap();
    let original = serde_json::to_value(&s.scene).unwrap();
    let pos = s.scene.meshes["inst_mesh_pin_1"].positions.as_ptr();
    let edit = r#"set_material("pin_1_1", "gold", roughness=0.1)
        cam("hero", pos=(3,4,2))
        light_point("fill", pos=(4,2,2))"#;
    assert!(s.eval_script_checked(edit, false, |_| Err("reject".into())).is_err());
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), original);
    assert!(s
        .eval_script(&format!("{edit}\nset_material(missing, \"gold\")"), false)
        .is_err());
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), original);
    s.eval_script(edit, false).unwrap();
    assert_eq!(s.scene.meshes["inst_mesh_pin_1"].positions.as_ptr(), pos);
    assert_eq!(s.scene.objects["pin_1_1"].material_id, "gold_1");
    assert!(!s.scene.objects["pin_1_1"].visible);
    let now = serde_json::to_value(&s.scene).unwrap();
    assert_eq!(now["objects"]["pin_1_0"], original["objects"]["pin_1_0"]);
    assert_eq!(
        now["objects"]["pin_1_1"]["transform"],
        original["objects"]["pin_1_1"]["transform"]
    );
    assert_eq!(now["animations"], original["animations"]);
    s.eval_script("test = _p | move(1,1,1)", false).unwrap();
}

#[test]
fn replacing_an_owner_repeatedly_does_not_overwrite_older_generations() {
    let mut s = SceneSession::new();
    let (v, _) = s
        .eval_script(
            r#"
        a = cube(1)
        b = cube(1)
        delete(a)
        a = cube(2)
        c = cube(2)
        a = cube(3)
        "#,
            true,
        )
        .unwrap();
    assert_eq!(v.unique_meshes, 3);
    assert_eq!(v.objects["b"].size, [1.; 3]);
    assert_eq!(v.objects["c"].size, [2.; 3]);
    assert_eq!(v.objects["a"].size, [3.; 3]);
}

#[test]
fn glb_reuses_geometry_across_independent_materials_and_animations() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        left = cube(1) | move(-1,0,0) | mat("gold")
        right = cube(1) | move(1,0,0) | mat("gold")
        turntable(right, 0..20)
        "#,
        true,
    )
    .unwrap();
    s.eval_script(r#"set_material(right, "steel")"#, false).unwrap();
    let glb = neoblender_export::export_glb_bytes(&s.scene).unwrap();
    let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
    let nodes = doc["nodes"].as_array().unwrap();
    let index = |name: &str| nodes.iter().position(|n| n["name"] == name).unwrap();
    let (left, right) = (index("left"), index("right"));
    let primitive = |i: usize| &doc["meshes"][nodes[i]["mesh"].as_u64().unwrap() as usize]["primitives"][0];
    assert_ne!(nodes[left]["translation"], nodes[right]["translation"]);
    assert_ne!(primitive(left)["material"], primitive(right)["material"]);
    assert!(primitive(left)["attributes"]["POSITION"].is_number());
    assert_eq!(primitive(left)["attributes"], primitive(right)["attributes"]);
    assert_eq!(primitive(left)["indices"], primitive(right)["indices"]);
    let channels = doc["animations"][0]["channels"].as_array().unwrap();
    assert!(channels
        .iter()
        .any(|channel| channel["target"]["node"] == right && channel["target"]["path"] == "rotation"));
}

#[test]
fn names_and_pivots_survive_instancing_and_edits() {
    let mut s = SceneSession::new();
    let (v, _) = s
        .eval_script(
            r#"
        _part = box(1,2,3) | move(1,0,0)
        inst(_part, names=["north","south"], pivot="origin", at=[(0,2,0),(0,-2,0)], rot=[(0,0,90),(0,0,-90)])
        inst(_part, names=["middle"], pivot="center", at=[(0,0,0)])
        set_material(north,"gold")
        anim(south,0..8,rot=(0,0,0))
    "#,
            true,
        )
        .unwrap();
    assert_eq!(v.objects["north"].mesh, v.objects["south"].mesh);
    assert_eq!(v.objects["north"].mat, "gold");
    assert_ne!(v.objects["south"].mat, "gold");
    assert_eq!(v.objects["middle"].pos, [0.; 3]);
    for (id, y) in [("north", 3.), ("south", -3.)] {
        let p = v.objects[id].pos;
        assert!(p[0].abs() < 1e-10 && (p[1] - y).abs() < 1e-10 && p[2].abs() < 1e-10);
    }
    for ids in [r#"["a","a"]"#, r#"["x"]"#, r#"["x","north"]"#, r#"["_bad","x"]"#] {
        assert!(s
            .eval_script(&format!("inst(_part, names={ids}, at=[(0,0,0),(0,0,1)])"), false)
            .is_err());
        assert_eq!(s.scene.objects.len(), 3);
    }
}
