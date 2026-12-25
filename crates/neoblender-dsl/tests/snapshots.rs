use neoblender_dsl::{EditorSession, SceneSession};
use serde_json::to_vec;

fn freeze(e: &mut EditorSession, name: &str) -> Vec<u8> {
    let bytes = to_vec(&e.scene).unwrap();
    e.snapshot(name);
    bytes
}

#[test]
fn interleaved_versions_support_first_writes_rejection_reuse_and_reset() {
    let mut e = EditorSession::new();
    e.eval_script(
        r#"
        _p=cube(3)
        a=box(1,1,1)|cut(cyl(0.2,2))
        b=sphere(1,32,16)
        w=4
    "#,
        true,
    )
    .unwrap();
    let base = freeze(&mut e, "v1");
    let live = e.scene.meshes["mesh_b"].positions.as_ptr();
    let tool = e.scene.editable_booleans["a"].steps[0].tool.positions.as_ptr();
    let edit = "delete(a)\na=cube(1)\n_p=cube(5)\nw=6\nc=empty()";
    for reset in [true, false] {
        e.eval_script_checked(edit, reset, |_| Err("reject".into()))
            .unwrap_err();
        e.rollback("v1").unwrap();
        assert_eq!(e.scene.meshes["mesh_b"].positions.as_ptr(), live);
        assert_eq!(e.scene.editable_booleans["a"].steps[0].tool.positions.as_ptr(), tool);
        assert_eq!(to_vec(&e.scene).unwrap(), base);
    }
    e.eval_script(edit, false).unwrap();
    let edited = freeze(&mut e, "v2");
    for (v, data, size, x) in [("v1", &base, 3., 4.), ("v2", &edited, 5., 6.), ("v1", &base, 3., 4.)] {
        e.rollback(v).unwrap();
        assert_eq!(to_vec(&e.scene).unwrap(), *data);
        assert_eq!(e.scene.meshes["mesh_b"].positions.as_ptr(), live);
        let (summary, _) = e.eval_script("check=_p|move(w,0,0)", false).unwrap();
        assert_eq!(summary.objects["check"].size, [size; 3]);
        assert_eq!(summary.objects["check"].pos[0], x);
    }
    e.eval_script("a=box(2,2,2)|cut(cyl(0.1,3))\nw=10", true).unwrap();
    let replaced = freeze(&mut e, "v2");
    assert_eq!(e.list_snapshots(), ["v1", "v2"]);
    e.reset();
    e.rollback("v2").unwrap();
    assert_eq!(to_vec(&e.scene).unwrap(), replaced);
    e.rollback("v1").unwrap();
    assert_eq!(to_vec(&e.scene).unwrap(), base);
    assert!(e.rollback("missing").is_err());
    assert_eq!(to_vec(&e.scene).unwrap(), base);
}

#[test]
fn changing_only_uv_or_skin_attributes_does_not_reuse_the_old_revision() {
    let mut e = EditorSession::new();
    e.scene.images.insert("ink", 1, 1, vec![118; 4]).unwrap();
    e.eval_script(
        r#"
        rig("arm") {
            bone("pivot",head=(0,0,0),tail=(0,0,1))
        }
        pin = box(0.2,0.2,0.2) | skin("arm")
        board=box(2,0.1,3)
    "#,
        true,
    )
    .unwrap();
    let orig = freeze(&mut e, "old");
    let pos = e.scene.meshes["mesh_board"].positions.as_ptr();
    e.eval_script(
        r#"
        set_material(board,"paper",base_color_map="ink",project="flat")
        rig("arm"){
            bone("far",head=(100,0,0),tail=(100,0,1))
            bone("pivot",head=(0,0,0),tail=(0,0,1))
        }
    "#,
        false,
    )
    .unwrap();
    assert_eq!(pos, e.scene.meshes["mesh_board"].positions.as_ptr());
    assert_eq!(e.scene.meshes["mesh_pin"].skin_joints[0][0], 1);
    let edit = freeze(&mut e, "new");
    for _ in 0..3 {
        e.rollback("old").unwrap();
        assert_eq!(to_vec(&e.scene).unwrap(), orig);
        e.rollback("new").unwrap();
        assert_eq!(to_vec(&e.scene).unwrap(), edit);
    }
}

#[test]
fn snapshots_survive_host_writes_cloning_and_transfers_to_and_from_plain_sessions() {
    let mut s = SceneSession::new();
    s.eval_script("h=cube(1)", true).unwrap();
    s.snapshot("public");
    let first = to_vec(&s.scene).unwrap();
    let mut e = EditorSession::from(s);
    e.eval_script("h=cube(2)", false).unwrap();
    let second = freeze(&mut e, "pair");
    e.scene.meshes.get_mut("mesh_h").unwrap().positions[0][0] += 0.000000001;
    let third = freeze(&mut e, "host");
    assert_ne!(second, third);
    let mut copy = e.clone();
    copy.eval_script("h=cube(5)", false).unwrap();
    copy.snapshot("host");
    e.rollback("pair").unwrap();
    assert_eq!(to_vec(&e.scene).unwrap(), second);
    e.rollback("public").unwrap();
    assert_eq!(to_vec(&e.scene).unwrap(), first);
    e.rollback("host").unwrap();
    assert_eq!(to_vec(&e.scene).unwrap(), third);
    let mut s = e.into_inner();
    s.scene.meshes.clear();
    for (v, bytes) in [("pair", second), ("public", first), ("host", third)] {
        s.rollback(v).unwrap();
        assert_eq!(to_vec(&s.scene).unwrap(), bytes);
        s.scene.meshes.get_mut("mesh_h").unwrap().positions.clear();
    }
    copy.rollback("host").unwrap();
    assert_eq!(copy.summary().objects["h"].size, [5.; 3]);
}
