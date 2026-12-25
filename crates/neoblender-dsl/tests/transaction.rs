//! Incremental transactions restore the state before the first edit of each key.
use neoblender_dsl::SceneSession;

#[test]
fn rejected_camera_edit_restores_the_old_shot_backdrop() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        body=box(1,0.2,2)|ground()
        cam("main",pos=(3,-5,2),target=(0,0,1))
        shot("hero_dark",subject=body,cam="main",backdrop="cyc")
    "#,
        true,
    )
    .unwrap();
    let before = serde_json::to_vec(&s.scene).unwrap();
    let mesh_data = serde_json::to_vec(&s.scene.meshes).unwrap();
    let edit = r#"cam("main",pos=(6,2,3),target=(0,0,1))"#;
    s.eval_script_checked(edit, false, |candidate| {
        assert_ne!(serde_json::to_vec(&candidate.scene.meshes).unwrap(), mesh_data);
        Err("reject".into())
    })
    .unwrap_err();
    assert_eq!(serde_json::to_vec(&s.scene).unwrap(), before);
    s.eval_script(edit, false).unwrap();
    assert_ne!(serde_json::to_vec(&s.scene.meshes).unwrap(), mesh_data);
}

#[test]
fn retain_original_buffers_through_nested_edits_and_failed_validation() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        _piece = cube(2)
        a = box(1,1,1) | cut(cyl(0.2,2))
        b = sphere(1,32,16)
        test = 7
    "#,
        true,
    )
    .unwrap();
    let before = serde_json::to_vec(&s.scene).unwrap();
    let pos = s.scene.meshes["mesh_a"].positions.as_ptr();
    let heavy = s.scene.meshes["mesh_b"].positions.as_ptr();
    let tool = s.scene.editable_booleans["a"].steps[0].tool.positions.as_ptr();
    let edit = r#"
        _piece = _piece | scale(0.5)
        _piece = sphere(1,12,8)
        test = 2
        a = a | move(1,2,3)
        delete(a)
        a = empty()
        a = cube(0.5)
        c = _piece | ground()
        inst(c, at=[(1,0,0)], names=["d"])
        delete(c)
        c = cube(2)
    "#;
    for late in [false, true] {
        let mut copy = None;
        if late {
            s.eval_script_checked(edit, false, |candidate| {
                assert_eq!(candidate.scene.meshes["mesh_b"].positions.as_ptr(), heavy);
                assert!(candidate.scene.objects.contains_key("d"));
                copy = Some(candidate.clone());
                Err("refused".into())
            })
            .unwrap_err();
        } else {
            s.eval_script(&format!("{edit}\nunknown_call()"), false).unwrap_err();
        }
        assert_eq!(s.scene.meshes["mesh_a"].positions.as_ptr(), pos);
        assert_eq!(s.scene.meshes["mesh_b"].positions.as_ptr(), heavy);
        assert_eq!(s.scene.editable_booleans["a"].steps[0].tool.positions.as_ptr(), tool);
        assert_eq!(serde_json::to_vec(&s.scene).unwrap(), before);
        if let Some(mut other) = copy {
            let state = serde_json::to_vec(&other.scene).unwrap();
            other.eval_script("delete(a)\nunknown_call()", false).unwrap_err();
            assert_eq!(serde_json::to_vec(&other.scene).unwrap(), state);
        }
    }
    let (summary, diff) = s
        .eval_script(
            r#"
        c = _piece | move(test,0,0)
        inst(c, at=[(1,0,0)], names=["d"])
    "#,
            false,
        )
        .unwrap();
    assert_eq!(summary.objects["c"].size, [2.; 3]);
    assert_eq!(summary.objects["c"].pos[0], 7.);
    assert_eq!(diff.added, ["c", "d"]);
    assert!(diff.removed.is_empty());
    assert!(diff.modified.is_empty());
    assert_eq!(s.scene.meshes["mesh_b"].positions.as_ptr(), heavy);
}

#[test]
fn rollback_restores_original_weights_before_rebinding_or_removing_the_mesh() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        rig("arm"){
            bone("pivot",head=(0,0,0),tail=(0,0,1))
        }
        pin=box(0.2,0.2,0.2) | move(0,0,1) | skin("arm")
    "#,
        true,
    )
    .unwrap();
    let previous = serde_json::to_vec(&s.scene).unwrap();
    let ptr = s.scene.meshes["mesh_pin"].skin_joints.as_ptr();
    let bind = r#"rig("arm"){
        bone("far",head=(100,0,0),tail=(100,0,1))
        bone("pivot",head=(0,0,0),tail=(0,0,1))
    }"#;
    for extra in [
        "",
        "delete(pin)",
        "pin = cube(1)",
        "delete(pin)\npin=box(1,1,1)|skin(\"arm\")",
    ] {
        s.eval_script_checked(&format!("{bind}\n{bind}\n{extra}"), false, |_| Err("reject".into()))
            .unwrap_err();
        assert_eq!(s.scene.meshes["mesh_pin"].skin_joints.as_ptr(), ptr);
        assert_eq!(serde_json::to_vec(&s.scene).unwrap(), previous);
    }
}
