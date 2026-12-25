use neoblender_dsl::{EditorSession, SceneSession};
use neoblender_ir::{SceneDiff, SceneSummary};
use serde_json::to_value;

fn same(a: (SceneSummary, SceneDiff), b: (SceneSummary, SceneDiff)) {
    assert_eq!(to_value(a).unwrap(), to_value(b).unwrap());
}

fn edit(e: &mut EditorSession, s: &mut SceneSession, src: &str, reset: bool) {
    let expected = s.eval_script(src, reset).unwrap();
    let actual = e.eval_script(src, reset).unwrap();
    assert_eq!(
        to_value(&actual.0).unwrap(),
        to_value(SceneSummary::from_scene(&e.scene)).unwrap()
    );
    same(actual, expected);
    same(e.observe_delta(), s.observe_delta());
}

#[test]
fn changing_origins_shared_surfaces_and_names_never_reuses_an_old_shape() {
    let mut e = EditorSession::new();
    let mut s = SceneSession::new();
    for state in [&mut *e, &mut s] {
        state.scene.images.insert("ink", 1, 2, vec![99; 8]).unwrap();
    }
    edit(
        &mut e,
        &mut s,
        r#"
        root=empty()
        a=box(2,0.1,3)|parent(root)
        b=box(2,0.1,3)|move(1,2,3)
        c=sphere(0.2,64,32)|ground()
    "#,
        true,
    );
    e.snapshot("root");
    s.snapshot("root");
    for src in [
        "root=empty(pos=(1,2,3),rot=(0,0,90))",
        "set_material(a,\"paint\",base_color_map=\"ink\",project=\"flat\")",
        "set_material(a,\"paint\",base_color_map=\"ink\",project=\"wrap\")",
        "hide(b)",
        "b=sphere(0.3,64,32)|ground()",
        "anim(c,0..10,move=(2,1,0))",
        "rays(c,shadow=false)",
        "delete(c)\nc=sphere(0.4,64,32)",
        "a=cube(1)\nb=cube(2)\na=cube(3)",
        "delete([a,b])\ninst(cube(1),at=[(1,0,0),(2,0,0)],names=[\"a\",\"b\"])",
    ] {
        edit(&mut e, &mut s, src, false);
    }
    let rejected = "delete([a,b,c])\nc=cube(8)";
    for reset in [false, true] {
        assert!(e
            .eval_script_checked(rejected, reset, |_| Err("reject".into()))
            .is_err());
        assert!(s
            .eval_script_checked(rejected, reset, |_| Err("reject".into()))
            .is_err());
        same(e.observe_delta(), s.observe_delta());
    }
    e.rollback("root").unwrap();
    s.rollback("root").unwrap();
    same(e.observe_delta(), s.observe_delta());
    edit(&mut e, &mut s, "a=cube(2)\nc=sphere(1,64,32)", true);
    edit(&mut e, &mut s, "a=cube(1)\nc=sphere(2,64,32)", true);
    e.reset();
    s.reset();
    same(e.observe_delta(), s.observe_delta());
}

#[test]
fn direct_host_writes_and_switching_to_public_scene_invalidate_cached_measurements() {
    let mut e = EditorSession::new();
    e.eval_script("pin=sphere(1,32,16)", true).unwrap();
    let key = e.scene.objects["pin"].mesh_id.clone();
    e.scene.meshes.get_mut(&key).unwrap().positions[1][0] = 9.;
    let (summary, diff) = e.eval_script("timeline(fps=24,end=100)", false).unwrap();
    assert_eq!(diff.modified, ["pin"]);
    assert_eq!(summary.objects["pin"].pos[0], 4.);
    let mut cloned = e.clone();
    cloned.scene.meshes.get_mut(&key).unwrap().normals[0][1] += 1e-9;
    assert_eq!(cloned.observe_delta().1.modified, ["pin"]);
    assert!(e.observe_delta().1.modified.is_empty());
    let raw: &mut SceneSession = &mut e;
    raw.scene.meshes.get_mut(&key).unwrap().indices.pop();
    assert!(!e.observe_delta().0.objects["pin"].wt);
    let mut inner = e.into_inner();
    inner.scene.meshes.get_mut(&key).unwrap().smooth_angle_deg = 123.;
    assert_eq!(inner.observe_delta().1.modified, ["pin"]);
    let mut e = EditorSession::from(inner);
    assert!(e.observe_delta().1.modified.is_empty());
}

#[test]
fn same_key_skin_refreshes_and_camera_driven_backdrop_updates_match_uncached_evaluation() {
    let mut e = EditorSession::new();
    let mut s = SceneSession::new();
    edit(
        &mut e,
        &mut s,
        r#"
        rig("arm"){
            bone("pivot",head=(0,0,0),tail=(0,0,1))
        }
        body=box(1,0.2,2)|skin("arm")
        cam("main",pos=(3,-5,2),target=(0,0,1))
        shot("hero_dark",subject=body,cam="main",backdrop="cyc")
    "#,
        true,
    );
    edit(&mut e, &mut s, r#"cam("main",pos=(6,2,3),target=(0,0,1))"#, false);
    edit(
        &mut e,
        &mut s,
        r#"
        rig("arm"){
            bone("other",head=(3,0,0),tail=(3,0,1))
            bone("pivot",head=(0,0,0),tail=(0,0,1))
        }"#,
        false,
    );
}

#[test]
fn repeated_partial_edits_with_intermittent_rejection_match_full_observations() {
    let mut e = EditorSession::new();
    let mut s = SceneSession::new();
    let scene = (0..12).map(|i| format!("p{i}=cube(1)\n")).collect::<String>();
    edit(&mut e, &mut s, &scene, true);
    for i in 0..256 {
        let name = format!("p{}", (i * 13 + i / 5) % 12);
        let src = match i % 7 {
            0 => format!("{name}=cube({})", i + 1),
            1 => format!("set_material({name},\"gold\",roughness=0.{})", i % 9),
            2 => format!("delete({name})\n{name}=sphere(1,12,8)"),
            3 => format!("anim({name},0..12,rot=(0,0,{}))", i * 6),
            4 => format!("rays({name},shadow=false)"),
            5 => format!("{name}=box(1,2,3)|move(0,0,{i})"),
            _ => format!("{name}={name}|scale(0.99)"),
        };
        if i % 11 == 0 {
            let broken = format!("{src}\nunknown_call()");
            assert_eq!(
                e.eval_script(&broken, false).unwrap_err(),
                s.eval_script(&broken, false).unwrap_err()
            );
        } else {
            edit(&mut e, &mut s, &src, false);
        }
    }
}

#[test]
fn snapshot_measurements_follow_restored_geometry_while_deltas_follow_the_reader() {
    let mut e = EditorSession::new();
    e.eval_script("block=cube(1)", true).unwrap();
    e.snapshot("one");
    e.eval_script("block=cube(2)", false).unwrap();
    e.snapshot("two");
    e.eval_script("block=cube(3)", true).unwrap();
    e.rollback("one").unwrap();
    assert_eq!(e.summary().objects["block"].size, [1.; 3]);
    assert_eq!(e.observe_delta().1.modified, ["block"]);
    assert!(e.observe_delta().1.modified.is_empty());
    e.rollback("two").unwrap();
    assert_eq!(e.summary().objects["block"].size, [2.; 3]);
    // An edit before the first observation must still detect the restored geometry.
    let (summary, delta) = e.eval_script("units(\"mm\")", false).unwrap();
    assert_eq!(summary.objects["block"].size, [2.; 3]);
    assert_eq!(delta.modified, ["block"]);
    e.rollback("one").unwrap();
    e.rollback("two").unwrap();
    assert!(e.observe_delta().1.modified.is_empty());
    // Mutating public geometry before a snapshot forces a fresh measurement.
    e.scene.meshes.get_mut("mesh_block").unwrap().positions[1][0] = 7.;
    e.snapshot("two");
    e.eval_script("block=cube(4)", true).unwrap();
    e.rollback("two").unwrap();
    assert_eq!(e.summary().objects["block"].size[0], 8.);
    assert_eq!(e.observe_delta().1.modified, ["block"]);
}

fn match_frame_and_lint(e: &EditorSession, f: f64) {
    let plain: &SceneSession = e;
    let expected = neoblender_kernel::evaluate_frame(&e.scene, f);
    let measured = e.evaluate_frame(f);
    assert_eq!(measured.object_world, expected.object_world);
    assert_eq!(measured.object_aabb, expected.object_aabb);
    assert_eq!(measured.scene_aabb, expected.scene_aabb);
    assert_eq!(measured.camera_pos, expected.camera_pos);
    assert_eq!(measured.camera_target, expected.camera_target);
    let report = plain.lint_at(&expected, true, 1.5);
    for _ in 0..2 {
        let cached = e.lint_at(&measured, true, 1.5);
        assert_eq!(to_value(&report).unwrap(), to_value(cached).unwrap());
        for part in &report.parts {
            assert_eq!(
                to_value(e.part_topology(&part.id, &measured).unwrap()).unwrap(),
                to_value(&part.stats).unwrap()
            );
        }
    }
}

#[test]
fn measured_lint_tracks_moving_instances_host_edits_and_restores() {
    let mut e = EditorSession::new();
    e.eval_script(
        r#"
       table = box(4,3,0.1) | ground()
       inst(sphere(0.3,24,12),names=["a","b"],at=[(-1,0,0.1),(1,0,0.1)])
       turntable(a,0..20)
       anim(b,0..20,move=(1,0,-1))
       cam("main",pos=(0,-4,1),frame="all")
    "#,
        true,
    )
    .unwrap();
    for f in [0., 4.25, 20.] {
        match_frame_and_lint(&e, f);
    }
    e.snapshot("start");
    e.eval_script("a=cube(0.5)\ncopy_loc(b,a,offset=(1,0,0))", false)
        .unwrap();
    match_frame_and_lint(&e, 7.);
    e.rollback("start").unwrap();
    match_frame_and_lint(&e, 12.);
    let key = e.scene.objects["a"].mesh_id.clone();
    e.scene.meshes.get_mut(&key).unwrap().indices.pop();
    match_frame_and_lint(&e, 10.);
    e.observe_delta();
    match_frame_and_lint(&e, 10.);
    assert!(!e.part_topology("a", &e.evaluate_frame(10.)).unwrap().watertight);
}

#[test]
fn skinned_topology_stays_pose_specific_when_mesh_data_is_unchanged() {
    let mut e = EditorSession::new();
    e.eval_script(
        r#"
       rig("arm") {
          bone("fixed",head=(0,0,0),tail=(0,0,1))
          bone("free",head=(1,0,0),tail=(1,0,1))
       }
       body = box(1,0.1,1) | move(0.5,0,0.5) | skin("arm")
       pose("arm","free",0..10,from=(0,0,0),to=(0,80,0))
    "#,
        true,
    )
    .unwrap();
    let mut areas = Vec::new();
    for f in [0., 5., 10., 0.] {
        match_frame_and_lint(&e, f);
        areas.push(e.part_topology("body", &e.evaluate_frame(f)).unwrap().surface_area);
    }
    assert!((areas[0] - areas[2]).abs() > 0.001);
    assert_eq!(areas[0], areas[3]);
}
