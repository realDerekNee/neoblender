use neoblender_dsl::{EditorSession, SceneSession};
use neoblender_ir::{AnimChannel, AnimTrack, Easing, Timeline};

fn position(s: &SceneSession) -> &AnimTrack {
    s.scene
        .animations
        .iter()
        .find(|t| t.target_id == "a" && t.channel == AnimChannel::Translation)
        .unwrap()
}

#[test]
fn replaying_a_continuation_keeps_the_previous_motion() {
    let mut s = EditorSession::new();
    s.eval_script(
        r#"a=cube(1)|ground()
           anim(a,0..10,move=(2,0,0),ease="linear")"#,
        true,
    )
    .unwrap();
    let second = r#"anim(a,10..20,move=(8,0,0),ease="linear")"#;
    s.eval_script(second, false).unwrap();
    let before = s.scene.animations.clone();
    let (_, diff) = s.eval_script(second, false).unwrap();
    assert_eq!(position(&s).sample(5.), Some([1., 0., 0.]));
    assert_eq!(position(&s).sample(10.), Some([2., 0., 0.]));
    assert_eq!(position(&s).sample(15.), Some([5., 0., 0.]));
    assert_eq!(s.scene.animations, before);
    assert!(!diff.anim_changed);
}

#[test]
fn appending_explicit_endpoints_matches_replacing_the_same_span() {
    let mut s = EditorSession::new();
    s.eval_script(
        r#"a=cube(1)|ground()
           anim(a,0..10,move=(2,0,0))
           cam("c",lens=30)
           anim_cam("c",0..10,lens=(30,50))"#,
        true,
    )
    .unwrap();
    let second = r#"anim(a,10..20,from_pos=(3,0,0),to_pos=(8,0,0))
                    anim_cam("c",10..20,lens=(60,80),ease="linear")"#;
    s.eval_script(second, false).unwrap();
    assert_eq!(s.evaluate_frame(10.).camera_optics.lens_mm, Some(60.));
    assert_eq!(s.evaluate_frame(15.).camera_optics.lens_mm, Some(70.));
    assert_eq!(position(&s).sample(10.), Some([3., 0., 0.]));
    let before = s.scene.animations.clone();
    s.eval_script(second, false).unwrap();
    assert_eq!(s.scene.animations, before);
}

#[test]
fn repeated_ranges_replace_their_interior_and_keep_the_following_ease() {
    let mut s = EditorSession::new();
    s.eval_script(
        r#"
        a=cube(1)|ground()
        anim(a,0..10,move=(2,0,0),ease="linear")
        anim(a,10..20,move=(8,0,0),ease="cubic_in_out")
        anim(a,20..30,move=(12,0,0),ease="linear")
    "#,
        true,
    )
    .unwrap();
    assert_eq!(position(&s).sample(10.).unwrap(), [2., 0., 0.]);
    let next = position(&s).sample(25.);
    s.eval_script(r#"anim(a,0..10,move=(4,0,0),ease="linear")"#, false)
        .unwrap();
    assert_eq!(position(&s).sample(5.).unwrap(), [2., 0., 0.]);
    assert_eq!(position(&s).sample(10.).unwrap(), [4., 0., 0.]);
    assert_eq!(position(&s).keyframes[1].easing, Easing::from_name("cubic_in_out"));
    s.eval_script(r#"anim(a,0..20,move=(8,0,0),ease="linear")"#, false)
        .unwrap();
    let t = position(&s);
    assert_eq!(t.keyframes.iter().map(|v| v.frame).collect::<Vec<_>>(), [0., 20., 30.]);
    assert_eq!(t.sample(25.), next);
    assert_eq!(t.sample(5.).unwrap(), [2., 0., 0.]);
    assert_eq!(s.scene.animations.len(), 1);
    let bytes = neoblender_export::export_glb_bytes(&s.scene).unwrap();
    assert!(bytes.starts_with(b"glTF"));
}

#[test]
fn single_frame_assignments_apply_the_requested_pose_including_equal_frame_corrections() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        a=cube(1)|ground()
        anim(a,frame=5,to_pos=(3,0,0),scale=(2,1,1))
        anim(a,5..5,to_pos=(7,0,0))
        pose("arm","hand",rot=(20,30,40))
        ik("arm",tip="hand",frame=8,from=(0,0,0),to=(2,3,4))
        dolly_cam("main",frame=2,from=(0,-4,0),to=(1,-3,0))
    "#,
        true,
    )
    .unwrap();
    let tracks = &s.scene.animations;
    assert_eq!(tracks.len(), 6);
    for t in tracks {
        assert_eq!(t.keyframes.len(), 1);
    }
    assert_eq!(position(&s).sample(5.).unwrap(), [7., 0., 0.]);
    let sample = |c| tracks.iter().find(|t| t.channel == c).unwrap().sample(8.).unwrap();
    assert_eq!(sample(AnimChannel::Scale), [2., 1., 1.]);
    assert_eq!(sample(AnimChannel::BoneRotDeg { bone: "hand".into() }), [20., 30., 40.]);
    assert_eq!(
        sample(AnimChannel::IkTarget {
            tip_bone: "hand".into(),
            chain: 0
        }),
        [2., 3., 4.]
    );
    assert_eq!(sample(AnimChannel::CameraPos), [1., -3., 0.]);
}

#[test]
fn paths_orbits_and_oscillation_update_existing_channels() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
        a=cube(1)
        follow_path(a,0..10,points=[(0,0,0),(2,0,0),(10,0,0)])
        oscillate(a,10..20,axis="x",amp=1,freq=1)
        orbit_cam("main",0..10,deg=90)
        orbit_cam("main",10..20,deg=90,start_angle=45)
    "#,
        true,
    )
    .unwrap();
    assert_eq!(s.scene.animations.len(), 3);
    assert_eq!(position(&s).sample(5.).unwrap(), [2., 0., 0.]);
    assert!(s
        .scene
        .animations
        .iter()
        .all(|t| t.keyframes.windows(2).all(|w| w[0].frame < w[1].frame)));
    assert_eq!(s.scene.animations[1].keyframes.len(), 49);
    s.eval_script(
        r#"
        anim(a,0..20,move=(5,0,0))
        dolly_cam("main",0..20,from=(1,-4,3),to=(0,-5,2))
    "#,
        false,
    )
    .unwrap();
    assert!(s.scene.animations.iter().all(|t| t.keyframes.len() == 2));
    s.eval_script("follow_path(a,1..1,points=[(1,2,3),(5,6,7)])", false)
        .unwrap();
    assert_eq!(position(&s).sample(1.).unwrap(), [5., 6., 7.]);
}

#[test]
fn track_index_survives_deletion_chain_edits_and_external_updates() {
    let mut s = SceneSession::new();
    let mut src = (0..40)
        .map(|i| format!("p{i}=cube(1)\nturntable(p{i},0..20)\n"))
        .collect::<String>();
    src += r#"
        ik("r",tip="end",0..5,to=(1,2,3))
        ik("r",tip="end",5..10,to=(1,2,4),chain=2)
        delete(p1)
        anim(p39,0..10,rot=(0,0,90))
        ik("r",tip="end",10..15,to=(1,2,5))
    "#;
    s.eval_script(&src, true).unwrap();
    assert_eq!(s.scene.animations.len(), 40);
    let ik = s.scene.animations.iter().find(|t| t.target_id == "r").unwrap();
    assert!(matches!(ik.channel, AnimChannel::IkTarget { chain: 2, .. }));
    assert_eq!(ik.keyframes.len(), 4);
    s.scene.animations.reverse();
    s.eval_script("turntable(p39,0..20,deg=30)", false).unwrap();
    let last = s.scene.animations.iter().find(|t| t.target_id == "p39").unwrap();
    assert_eq!(last.sample(20.).unwrap()[2], 30.);
    assert_eq!(last.keyframes.len(), 2);
}

#[test]
fn subframes_extend_the_clip_and_invalid_timelines_are_transactional() {
    let mut s = SceneSession::new();
    s.eval_script(
        "a=cube(1)\ntimeline(fps=0.5,end=0)\nanim(a,0.25..4.75,move=(1,0,0))",
        true,
    )
    .unwrap();
    assert_eq!(s.scene.timeline.end_frame, 5);
    assert_eq!(s.scene.timeline.duration_sec(), 10.);
    assert_eq!(position(&s).keyframes.last().unwrap().frame, 4.75);
    let before = serde_json::to_vec(&s.scene).unwrap();
    for bad in [
        "timeline(fps=0)",
        "timeline(fps=-1)",
        "timeline(start=-1,end=4)",
        "timeline(frames=2.5)",
        "timeline(start=2,end=1)",
        "timeline(start=2.5,end=3)",
        "timeline(end=4294967296)",
        "anim(a,10..0,move=(1,1,0))",
        "oscillate(a,0..4294967296)",
        "follow_path(a,0..10,points=[(1,2,3)])",
        "pose(\"arm\",\"hand\",5..4,rot=(0,0,5))",
    ] {
        assert!(s.eval_script(&format!("a=cube(2)\n{bad}"), false).is_err(), "{bad}");
        assert_eq!(serde_json::to_vec(&s.scene).unwrap(), before);
    }
    let longest = Timeline {
        fps: 30.,
        start_frame: 0,
        end_frame: u32::MAX,
    };
    assert_eq!(longest.frame_count_u64(), 1u64 << 32);
    assert_eq!(longest.frame_count(), u32::MAX);
}

#[test]
fn absolute_endpoints_offsets_and_single_keys_agree() {
    let mut s = SceneSession::new();
    s.eval_script(r#"
        a=box(2,1,1)
        anim(a,0..4,from_pos=(1,0,0),move=(3,2,0),from_rot=(0,0,60),to_rot=(0,0,420),from_scale=1,to_scale=(0,2,1),ease="linear")
        anim(target=a,frames=4..8,from_pos=(4,2,0),to_pos=(4,2,2),from_rot=(0,0,420),rot=(0,0,360),from_scale=(0,2,1),scale=(-1,2,1),interpolation="linear")
        anim(a,frame=8,to_rot=(0,0,810),to_scale=(-1,3,1))
    "#,true).unwrap();
    assert_eq!(s.scene.animations.len(), 3);
    let value = |channel, time| {
        s.scene
            .animations
            .iter()
            .find(|t| t.channel == channel)
            .unwrap()
            .sample(time)
            .unwrap()
    };
    assert_eq!(value(AnimChannel::Translation, 2.), [2.5, 1., 0.]);
    assert_eq!(value(AnimChannel::Translation, 6.), [4., 2., 1.]);
    assert_eq!(value(AnimChannel::RotationDeg, 2.), [0., 0., 240.]);
    assert_eq!(value(AnimChannel::RotationDeg, 4.), [0., 0., 420.]);
    assert_eq!(value(AnimChannel::RotationDeg, 8.), [0., 0., 810.]);
    assert_eq!(value(AnimChannel::Scale, 2.), [0.5, 1.5, 1.]);
    assert_eq!(value(AnimChannel::Scale, 4.), [0., 2., 1.]);
    assert_eq!(value(AnimChannel::Scale, 8.), [-1., 3., 1.]);
}

#[test]
fn malformed_motion_reports_the_offending_argument_and_rolls_back() {
    let mut s = SceneSession::new();
    s.eval_script("a=cube(1)\ntimeline(frames=10)\nanim(a,0..5,rot=(1,2,3))", true)
        .unwrap();
    let before = serde_json::to_vec(&s.scene).unwrap();
    for (call, hint) in [
        ("anim(a,0..90)", "to_pos"),
        ("anim(a,0..90,to_pos=(0,0,1),to_scl=1)", "to_scl"),
        ("anim(a,0..90,from_scale=1,rot=(1,2,3))", "from_scale"),
        ("anim(a,0..90,from_pos=1)", "from_pos"),
        ("anim(a,0..90,from_rot=1)", "from_rot"),
        ("anim(a,0..90,move=0,to_pos=1)", "to_pos"),
        ("anim(a,0..90,rot=0,to_rot=1)", "to_rot"),
        ("anim(a,0..90,scale=0,to_scale=1)", "to_scale"),
        ("anim(a,0..90,rot=0,rot=1)", "duplicate"),
        ("anim(a,0..90,frame=5,rot=1)", "frame"),
        ("anim(a,0..90,99,rot=1)", "target"),
        (r#"anim("typo",0..90,rot=1)"#, "typo"),
        (r#"anim(a,0..90,rot=0,ease="linear",interpolation="cubic")"#, "ease"),
        (r#"anim(a,0..90,move=1,to_rot="wrong")"#, "to_rot"),
    ] {
        let err = s.eval_script(call, false).unwrap_err();
        assert!(err.contains(hint), "{call}: {err}");
        assert_eq!(serde_json::to_vec(&s.scene).unwrap(), before);
    }
}

#[test]
fn zephyr_closes_the_camera_and_rotor_after_four_turns() {
    use neoblender_kernel::evaluate_frame;
    let mut s = SceneSession::new();
    s.eval_script(include_str!("../../../examples/07_zephyr.nb"), true)
        .unwrap();
    let scene = &s.scene;
    assert_eq!(scene.timeline.fps, 24.);
    assert_eq!((scene.timeline.start_frame, scene.timeline.end_frame), (0, 60));
    let rotor = scene
        .animations
        .iter()
        .find(|t| t.target_id == "spindle" && t.channel == AnimChannel::RotationDeg)
        .unwrap();
    let first = evaluate_frame(scene, 0.);
    let last = evaluate_frame(scene, 60.);
    for time in [0., 0.5, 15., 30., 45., 59.75, 60.] {
        assert!((rotor.sample(time).unwrap()[1] - (19. + 24. * time)).abs() < 1e-8);
        assert_eq!(
            first.object_world["wire"],
            evaluate_frame(scene, time).object_world["wire"]
        );
    }
    let near = |a: f64, b: f64| (a - b).abs() < 1e-8;
    assert!(first.camera_pos.iter().zip(last.camera_pos).all(|(&a, b)| near(a, b)));
    let blade = |frame: &neoblender_ir::EvaluatedFrame| frame.object_world["vanes"].cols;
    assert!(blade(&first)
        .into_iter()
        .flatten()
        .zip(blade(&last).into_iter().flatten())
        .all(|(a, b)| near(a, b)));
    assert_ne!(blade(&first), blade(&evaluate_frame(scene, 0.5)));
    assert_ne!(first.camera_pos, evaluate_frame(scene, 30.).camera_pos);
}
