//! Geometry verification must agree with the pose visible to a camera.
use neoblender_dsl::SceneSession;
use neoblender_ir::{CheckProfile, ContactRelation, Easing, Keyframe, MeshPose, PairRelation, Vec3};
use neoblender_kernel::{
    analyze_camera_framing, check_scene, evaluate_frame, measure_between, measure_ray, world_mesh, CheckOptions,
};

const HINGE: &str = r#"
units("m")
timeline(fps=24,frames=10)
rig("arm") {
  bone("pivot",head=(0,0,0),tail=(0,0,1))
}
pin = box(.2,.2,.2) | move(0,0,1) | skin("arm") | mat("gold")
stop = box(.2,.2,.2) | move(1.2,0,0) | mat("steel")
pose("arm","pivot",0..10,from=(0,0,0),to=(0,90,0),ease="linear")
cam("c",pos=(1,-3,0),target=(1,0,0),lens=120)
expect("apart",pin,stop,frame=0)
expect("touch",pin,stop,frame=10)
expect("in_frame",pin,frame=10)
"#;
fn scene(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    s
}

#[test]
fn posed_bounds_distances_rays_and_expectations_use_the_same_vertices() {
    let s = scene(HINGE);
    let verification = s.verify_expectations(None).unwrap();
    assert_eq!(verification.passed, 3, "{}", verification.to_full_text());
    for (f, expected) in [
        (0., PairRelation::Disjoint),
        (4.5, PairRelation::Disjoint),
        (10., PairRelation::Touching),
    ] {
        let ev = evaluate_frame(&s.scene, f);
        let m = world_mesh(&s.scene, &ev, "pin").unwrap();
        let bb = ev.object_aabb["pin"];
        assert_eq!(m.aabb().min, bb.min);
        assert_eq!(m.aabb().max, bb.max);
        let angle = (f * 9.0).to_radians();
        assert!((bb.center() - Vec3::new(angle.sin(), 0., angle.cos())).length() < 1e-12);
        let pair = measure_between(&s.scene, &ev, "pin", "stop").unwrap();
        assert_eq!(pair.relation, expected);
        let hit = measure_ray(&s.scene, &ev, [1., -3., 0.], [0., 1., 0.]).unwrap().hit;
        if f == 10. {
            let h = hit.unwrap();
            assert_eq!(h.object, "pin");
            assert!((h.distance - 2.9).abs() < 1e-12 && !h.backface);
        } else {
            assert!(hit.is_none());
        }
    }
}

#[test]
fn posed_contact_and_camera_inside_at_the_start_frame() {
    let mut s = scene(HINGE);
    s.scene.timeline.start_frame = 10;
    let lint = s.lint(false, 16. / 9.);
    assert_eq!(lint.contacts.len(), 1);
    assert_eq!(lint.contacts[0].relation, ContactRelation::Contact);
    let cam = s.scene.cameras.first_mut().unwrap();
    cam.position = [1., 0., 0.];
    cam.target = [1., 1., 0.];
    assert!(s
        .lint(false, 16. / 9.)
        .warnings
        .iter()
        .any(|w| w.contains("CAMERA_INSIDE[pin]")));
    s.scene.timeline.start_frame = 0;
    assert!(!s
        .lint(false, 16. / 9.)
        .warnings
        .iter()
        .any(|w| w.contains("CAMERA_INSIDE[pin]")));
}

#[test]
fn skin_blends_multiple_bones_normalizes_and_rejects_invalid_influences() {
    let mut s = scene(
        r#"rig("arm") {
      bone("a",head=(0,0,0),tail=(0,0,1))
      bone("b",head=(0,0,0),tail=(0,0,1))
    }
    piece=box(.25,.5,.25) | move(0,0,1) | skin("arm")
    pose("arm","b",0..10,to=(0,90,0),ease="linear")"#,
    );
    let obj = s.scene.objects.get_mut("piece").unwrap();
    obj.transform.scale = [-2., 1., 1.];
    let id = obj.mesh_id.clone();
    let mesh = s.scene.meshes.get_mut(&id).unwrap();
    for (j, w) in mesh.skin_joints.iter_mut().zip(&mut mesh.skin_weights) {
        *j = [0, 1, u16::MAX, 0];
        *w = [0.125, 0.375, 0.5, 0.];
    }
    let ev = evaluate_frame(&s.scene, 10.);
    let m = world_mesh(&s.scene, &ev, "piece").unwrap();
    assert!(m.signed_volume() > 0.);
    assert_eq!(ev.object_aabb["piece"].min, m.aabb().min);
    assert!((m.aabb().center() - Vec3::new(0.75, 0., 0.25)).length() < 1e-12);
    let check = check_scene(
        &s.scene,
        &CheckOptions {
            frame: Some(10.),
            profile: CheckProfile::Print,
            tri_budget: None,
        },
    );
    let obj = &check.objects[0];
    assert!((obj.volume - m.signed_volume()).abs() < 1e-10);
    assert!((obj.volume - 0.25 * 0.5 * 0.25 * 2.0 * 0.625).abs() < 1e-10);
    let mesh = s.scene.meshes.get_mut(&id).unwrap();
    mesh.skin_weights[0] = [0., 1e-8, 1., 0.];
    let ev = evaluate_frame(&s.scene, 10.);
    let mesh = &s.scene.meshes[&id];
    let pose = MeshPose::at_frame(&s.scene, &ev, &s.scene.objects["piece"], mesh);
    assert!(pose.skinned());
    assert_eq!(
        pose.position(0),
        ev.object_world["piece"].transform_point(Vec3::from_array(mesh.positions[0]))
    );
}

#[test]
fn animated_roll_is_shared_by_framing_and_expectations() {
    let mut s = scene(
        r#"wide=box(1.6,.1,.2)
    cam("c",pos=(0,-3,0),target=(0,0,0),lens=50)
    expect("in_frame",wide,frame=0)
    expect("in_frame",wide,frame=10)"#,
    );
    let key = |frame, value| Keyframe {
        frame,
        value,
        easing: Easing::Linear,
    };
    s.scene.cameras[0].up_keys = vec![key(0., [0., 0., 1.]), key(10., [1., 0., 0.])];
    let report = s.verify_expectations(None).unwrap();
    for (i, f) in [0., 10.].into_iter().enumerate() {
        let ev = evaluate_frame(&s.scene, f);
        let coverage = analyze_camera_framing(&s.scene, &ev, 16. / 9.);
        assert_eq!(report.results[i].pass, i == 0);
        assert_eq!(coverage.clipped_objects.is_empty(), i == 0);
    }
}

#[test]
fn binding_before_a_rig_and_editing_its_rest_pose_refreshes_weights() {
    let before = HINGE
        .replace(
            "rig(\"arm\") {",
            "pin = box(.2,.2,.2) | move(0,0,1) | skin(\"arm\")\nrig(\"arm\") {",
        )
        .replace("pin = box(.2,.2,.2) | move(0,0,1) | skin(\"arm\") | mat(\"gold\")", "");
    let mut s = scene(&before);
    assert_eq!(s.verify_expectations(None).unwrap().passed, 3);
    let id = s.scene.objects["pin"].mesh_id.clone();
    assert!(s.scene.meshes[&id].skin_joints.iter().all(|j| j[0] == 0));
    let edit = r#"rig("arm") {
        bone("far",head=(100,0,0),tail=(100,0,1))
        bone("pivot",head=(0,0,0),tail=(0,0,1))
    }"#;
    s.eval_script(edit, false).unwrap();
    assert!(s.scene.meshes[&id].skin_joints.iter().all(|j| j[0] == 1));
    assert_eq!(s.verify_expectations(None).unwrap().passed, 3);
}

#[test]
fn invalid_hierarchies_and_limits_are_rejected_atomically() {
    let mut s = scene(HINGE);
    for (src, error) in [
        (
            r#"rig("bad") {
            bone("a",parent="b",head=(0,0,0))
            bone("b",parent="a",head=(0,0,1))
        }"#,
            "cycle",
        ),
        (
            r#"rig("bad") {
            bone("a",parent="a",head=(0,0,0))
        }"#,
            "cycle",
        ),
        (
            r#"rig("bad") {
            bone("a",parent="typo",head=(0,0,0))
        }"#,
            "typo",
        ),
        (
            r#"rig("bad") {
            bone("a")
            bone("a")
        }"#,
            "duplicate bone",
        ),
        (r#"bone_limit("arm","pivot",min=(0,1,0),max=(5,-5,1))"#, "y limits"),
        (r#"limit_loc(pin,min=(0,0,2),max=(0,0,0))"#, "z limits"),
    ] {
        for reset in [false, true] {
            let err = s.eval_script(src, reset).unwrap_err();
            assert!(err.contains(error), "{err}");
            assert!(!s.scene.rigs.contains_key("bad"));
            assert_eq!(s.verify_expectations(None).unwrap().passed, 3);
        }
    }
}

#[test]
fn explicit_forward_parent_is_resolved_before_forward_kinematics() {
    let s = scene(
        r#"rig("arm") {
        bone("child",parent="pivot",head=(0,0,1),tail=(0,0,2))
        bone("pivot",head=(0,0,0),tail=(0,0,1))
    }
    pose("arm","pivot",0..10,to=(0,90,0))"#,
    );
    let ev = evaluate_frame(&s.scene, 10.);
    let (_, head, tail) = ev.bone_world[&("arm".into(), "child".into())];
    assert!((Vec3::from_array(head) - Vec3::X).length() < 1e-10);
    assert!((Vec3::from_array(tail) - Vec3::X * 2.).length() < 1e-10);
}

#[test]
fn dangling_rig_references_are_visible_to_lint() {
    let mut s = scene(
        r#"rig("arm") {
        bone("base")
    }
    stuck=box(1,1,1) | attach("arm.wrong")
    loose=box(1,1,1) | move(3,0,0) | skin("typo")
    pose("arm","absent",0..10,to=(0,20,0))"#,
    );
    let lint = s.lint(false, 1.);
    for bad in ["arm.wrong", "typo", "arm.absent"] {
        assert!(lint.warnings.iter().any(|w| w.contains(bad)), "{:?}", lint.warnings);
    }
    s.eval_script(
        r#"rig("arm") {
        bone("base")
        bone("wrong")
        bone("absent")
    }
    rig("typo") {
        bone("base")
    }"#,
        false,
    )
    .unwrap();
    assert!(!s.lint(false, 1.).warnings.iter().any(|w| w.starts_with("RIG[")));
}

#[test]
fn raw_ir_with_invalid_limits_and_cyclic_poles_is_bounded() {
    use neoblender_ir::Constraint;
    let mut s = scene(
        r#"rig("arm") {
        bone("base")
    }
    piece=box(1,1,1) | attach("arm.base")
    ik("arm",tip="base",0..10,target=(1,0,0),pole=(0,1,0))"#,
    );
    s.scene.rigs.get_mut("arm").unwrap().bones[0].parent = Some("base".into());
    s.scene.constraints.push(Constraint::LimitLocation {
        object_id: "piece".into(),
        min: [2., 1., 0.],
        max: [-2., 1., 0.],
    });
    s.scene.constraints.push(Constraint::BoneLimitRotation {
        rig_id: "arm".into(),
        bone: "base".into(),
        min_deg: [0., 0., 2.],
        max_deg: [1., 1., 1.],
    });
    let angles = neoblender_kernel::ik_pole_angles(&s.scene);
    assert!(angles[&("arm".into(), "base".into())].is_finite());
    let ev = evaluate_frame(&s.scene, 10.);
    assert_eq!(ev.object_world["piece"].cols[3][1], 1.);
    assert!(ev.object_aabb["piece"].is_valid());
}
