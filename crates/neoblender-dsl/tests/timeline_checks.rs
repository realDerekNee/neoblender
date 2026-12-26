//! Evaluation of selected stills must agree with a cold sample of the scene.
use neoblender_dsl::SceneSession;
use neoblender_ir::{AnimChannel, AnimTrack, Easing, Keyframe, Scene};
use neoblender_kernel::{evaluate_frame, verify_expectations, FrameSampler};

fn read(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    s
}

fn compare(scene: &Scene) {
    let mut seq = FrameSampler::new(scene);
    for f in [0., 0., 1., 29.5, 29.25, 11.7, 0., 65., -3., 17., 9.9, 15., 15., 30.] {
        let sample = seq.sample(f);
        let full = evaluate_frame(scene, f);
        assert_eq!(sample.frame, f);
        assert_eq!(sample.object_world, full.object_world);
        assert_eq!(sample.bone_world, full.bone_world);
        assert_eq!(sample.object_aabb, full.object_aabb);
        assert_eq!(sample.scene_aabb, full.scene_aabb);
        assert_eq!(sample.camera_pos, full.camera_pos);
        assert_eq!(sample.camera_target, full.camera_target);
    }
}

#[test]
fn jumps_and_reverse_playback_match_full_evaluation() {
    let mut session = read("a=box(1,1,1)\nb=box(.5,.3,1)|move(1,0,0)\nc=sphere(.4,20,10)\nhide(c)");
    compare(&session.scene);
    let keys = |target: &str, channel, to| AnimTrack {
        target_id: target.into(),
        channel,
        keyframes: vec![
            Keyframe {
                frame: 0.,
                value: [1.; 3],
                easing: Easing::EaseInOut,
            },
            Keyframe {
                frame: 30.,
                value: to,
                easing: Easing::Linear,
            },
        ],
    };
    let s = &mut session.scene;
    s.animations.push(keys("a", AnimChannel::Translation, [-3., 0.7, 9.]));
    s.animations.push(keys("a", AnimChannel::Scale, [-1., 1., 1.]));
    s.animations.push(keys("b", AnimChannel::RotationDeg, [32., 45., 89.]));
    s.animations.push(keys("c", AnimChannel::Translation, [6., 7., 8.]));
    compare(s);
    // The last track for a channel wins, including camera aliases.
    s.animations.push(keys("a", AnimChannel::Translation, [2., 4., 0.]));
    s.animations
        .push(keys("main", AnimChannel::CameraTarget, [-1., 1., 6.]));
    compare(s);
    s.animations.push(keys("main", AnimChannel::CameraPos, [3., -7., 6.]));
    compare(s);
    s.objects.get_mut("b").unwrap().parent = Some("a".into());
    compare(s);
    for src in [
        include_str!("../../../examples/02_studio_product_turntable.nb"),
        include_str!("../../../examples/03_robot_arm_ik.nb"),
        "a=box(1,1,1)\nb=cube(.2)\nanim(a,0..10,move=(2,0,0))\ncopy_location(b,a)",
        "rig(\"r\") { bone(\"k\") }\na=cube(.2)|skin(\"r\")\npose(\"r\",\"k\",0..30,to=(0,80,0))",
    ] {
        compare(&read(src).scene);
    }
}

#[test]
fn round_part_does_not_inflate_measurements_or_push_back_the_camera_on_rotation() {
    let s = read(
        r#"
        wheel=cyl(1,.6,segs=64)
        anim(wheel,0..8,rot=(0,0,360),ease="linear")
        cam("c",frame=wheel,angle=(19,14))
        expect("size",wheel,x=2,y=2,z=.6,tol=.000001)
    "#,
    );
    let rest = evaluate_frame(&s.scene, 0.);
    let mut sampler = FrameSampler::new(&s.scene);
    let mut summary = neoblender_ir::SceneSummary::from_scene(&s.scene);
    for t in [1., 0.5, 2., 5., 7., 0., 3.5] {
        let ev = sampler.sample(t);
        assert_eq!(s.verify_at(ev).unwrap().failed, 0);
        summary.set_frame_bounds(ev);
        let b = neoblender_kernel::measure_bounds(&s.scene, ev, "wheel").unwrap();
        assert_eq!(summary.objects["wheel"].size, b.size);
        assert_eq!(summary.bounds_max, b.max);
        for (got, expected) in ev.camera_pos.iter().zip(rest.camera_pos) {
            assert!((got - expected).abs() < 1e-9, "t={t}");
        }
    }
}

#[test]
fn grouping_interleaved_checks_retains_order_results_and_selected_frame() {
    let s = read(
        r#"timeline(fps=24,frames=30)
        a = box(.4,.4,.4) | ground()
        b = box(.4,.4,.4) | ground() | move(1,0,0)
        anim(a,0..30,move=(1,0,-.5),ease="linear")
        expect("apart",a,b,frame=10.5)
        expect("touch",a,b)
        expect("gap",a,b,min=.02,frame=2.5)
        expect("size",a,x=.4,frame=10.5)
        expect("apart",a,b,frame=2.5)
        expect("in_frame",a)
        expect("check",a,profile="print",frame=27)"#,
    );
    for f in [0., 10.5, 5., 17.75, 30.] {
        let ev = evaluate_frame(&s.scene, f);
        let combined = s.verify_at(&ev).unwrap();
        assert_eq!(combined.total, s.expectations().len());
        for (idx, e) in s.expectations().iter().enumerate() {
            let single = verify_expectations(&s.scene, std::slice::from_ref(e), Some(f));
            assert_eq!(
                serde_json::to_value(&single.results[0]).unwrap(),
                serde_json::to_value(&combined.results[idx]).unwrap()
            );
        }
    }
    let initial = s.lint(true, 1.);
    let last = s.lint_at(&evaluate_frame(&s.scene, 30.), true, 1.);
    assert!(initial.temporal_issues.iter().any(|i| i.kind == "GROUND_PENETRATION"));
    assert_eq!(
        serde_json::to_value(&initial.temporal_issues).unwrap(),
        serde_json::to_value(&last.temporal_issues).unwrap()
    );
    assert_ne!(initial.parts[0].aabb_min, last.parts[0].aabb_min);
}
