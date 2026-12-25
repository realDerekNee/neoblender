use neoblender_dsl::SceneSession;
use neoblender_ir::{AnimChannel, Constraint, TriMesh};

#[test]
fn delete_is_different_from_edits_and_reusing_a_name_starts_clean() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        a = cube(1) | ground()
        b = cube(1) | move(0,3,0) | parent(a)
        c = cube(1)
        anim(a, 0..10, move=(5,0,0))
        turntable(b, 0..10)
        restyle("a", roughness=0.12)
        rays(a, "glossy")
        copy_loc(b, a)
        copy_rot(a, c)
        limit_loc(a, min=(-1,-1,-1), max=(1,1,1))
        look_at(c, b)
    "#,
        true,
    )
    .unwrap();
    s.eval_script("a = cube(2) | ground()", false).unwrap();
    assert_eq!(s.scene.animations.len(), 2);
    assert_eq!(s.scene.constraints.len(), 4);
    assert_eq!(s.scene.objects["b"].parent.as_deref(), Some("a"));
    let old = serde_json::to_value(&s.scene).unwrap();
    s.snapshot("before");
    assert!(s
        .eval_script_checked("delete(a)", false, |t| {
            assert!(!t.scene.objects.contains_key("a"));
            assert_eq!(t.scene.animations.len(), 1);
            assert_eq!(t.scene.meshes.len(), 1);
            Err("reject".into())
        })
        .is_err());
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), old);
    s.eval_script(
        r#"delete(a)
        inst(cube(1), names=["a"], at=[(0,0,0)])"#,
        false,
    )
    .unwrap();
    assert_eq!(s.scene.objects["a"].material_id, "studio_clay");
    assert_eq!(s.scene.objects["b"].parent, None);
    assert_eq!(s.scene.objects["b"].transform.translation, [0., 3., -0.5]);
    assert!(s.scene.ray_visibility.is_empty());
    assert_eq!(s.scene.animations.len(), 1);
    assert_eq!(s.scene.animations[0].target_id, "b");
    assert_eq!(s.scene.constraints.len(), 1);
    assert!(
        matches!(&s.scene.constraints[0], Constraint::LookAt{object_id, target_id, ..} if object_id == "c" && target_id == "b")
    );
    s.rollback("before").unwrap();
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), old);
    s.eval_script("delete(a)\na=cube(1)", false).unwrap();
    assert_eq!(s.scene.animations[0].target_id, "b");
    assert_eq!(s.scene.objects["a"].material_id, "studio_clay");
}

#[test]
fn last_user_releases_only_its_own_mesh_and_reusing_a_recipe_is_safe() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        a=cube(1)
        b=cube(1)
        hide(b)
        delete(a)
        c=cube(1)
    "#,
        true,
    )
    .unwrap();
    let mesh = s.scene.objects["b"].mesh_id.clone();
    assert_eq!(mesh, s.scene.objects["c"].mesh_id);
    s.scene.meshes.insert("standalone".to_owned(), TriMesh::default());
    s.eval_script("delete(c)", false).unwrap();
    assert!(s.scene.meshes.contains_key(&mesh));
    s.eval_script("b=empty()", false).unwrap();
    assert!(!s.scene.meshes.contains_key(&mesh));
    s.eval_script(
        r#"
        delete(b)
        a = sphere(1,12,6)
        delete(a)
        c = sphere(1,12,6)
        d = sphere(1,12,6)
        e = empty()
        f = empty()
        group=[d,e,d]
        delete(id=group)
    "#,
        false,
    )
    .unwrap();
    assert_eq!(s.scene.meshes.len(), 3);
    assert_eq!(s.scene.objects.len(), 2);
    assert!(s.scene.meshes[&s.scene.objects["c"].mesh_id].indices.len() > 12);
    assert!(s.scene.meshes.contains_key(&s.scene.objects["f"].mesh_id));
    let old = serde_json::to_value(&s.scene).unwrap();
    assert!(s.eval_script("delete([c, 3])", false).is_err());
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), old);
    s.eval_script("delete(c)\ndelete(id=f)\ndelete(c)", false).unwrap();
    assert!(s.scene.objects.is_empty());
    assert_eq!(s.scene.meshes.len(), 1);
    assert!(s.scene.meshes.contains_key("standalone"));
}

#[test]
fn camera_rig_and_light_in_separate_namespaces_keep_their_data() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        main=cube(1)
        orbit_cam("main",0..10)
        light_point("main",pos=(1,2,3))
        rays("main",shadow=false)
        anim(main,0..10,rot=(0,0,90))
    "#,
        true,
    )
    .unwrap();
    let mut track = s.scene.animations[0].clone();
    track.channel = AnimChannel::BoneRotDeg {
        bone: "arm".to_string(),
    };
    s.scene.animations.push(track.clone());
    track.channel = AnimChannel::IkTarget {
        tip_bone: "tip".to_string(),
        chain: 0,
    };
    s.scene.animations.push(track);
    s.scene.constraints.push(Constraint::IkPoleTarget {
        rig_id: "main".to_string(),
        tip_bone: "tip".to_string(),
        pole: [0., 0., 0.],
    });
    s.eval_script("delete(main)", false).unwrap();
    assert_eq!(s.scene.animations.len(), 4);
    assert_eq!(s.scene.constraints.len(), 1);
    assert!(s.scene.ray_visibility.contains_key("main"));
    assert!(s.scene.objects.is_empty());
}

#[test]
fn deleting_an_object_does_not_erase_a_later_ordinary_variable() {
    let mut s = SceneSession::new();
    let (summary, _) = s.eval_script("a=cube(1)\na=3\ndelete(\"a\")\nb=cube(a)", true).unwrap();
    assert_eq!(summary.objects["b"].size, [3.; 3]);
}
