use neoblender_dsl::SceneSession;
use neoblender_ir::{AnimChannel, Scene};
use neoblender_kernel::{camera_at, evaluate_frame, FrameSampler};

#[test]
fn optics_are_independent_of_motion_and_support_edits_and_fractional_sampling() {
    let mut session = SceneSession::new();
    session
        .eval_script(
            r#"
        part = cube(1)
        cam("main", pos=(0,-6,2), target=(0,0,0), lens=42)
        cam("hero", pos=(0,-4,1), target=(0,0,0), lens=48, dof_fstop=1.4)
        anim_cam("main",0..20,lens=(20,40),ease="linear")
        anim_cam("hero",0..10,lens=(35,55),focus=(3,5),ease="linear")
        anim_cam("hero",10..20,lens=(55,75),ease="linear")
        anim_cam("hero",4..6,lens=(43,47),ease="step")
        anim_cam(cam="hero",frame=10,fstop=2)
        anim_cam(frame=30.25, fstop=4)
        dolly_cam("hero",0..20,from=(0,-4,1),to=(2,-4,1),target=(0,0,0),ease="linear")
    "#,
            true,
        )
        .unwrap();
    let json = serde_json::to_vec(&session.scene).unwrap();
    let scene: Scene = serde_json::from_slice(&json).unwrap();
    assert_eq!(scene.timeline.end_frame, 31);
    assert_eq!(
        scene
            .animations
            .iter()
            .filter(|t| t.target_id == "hero" && t.channel == AnimChannel::CameraLens)
            .count(),
        1
    );
    let mut sampler = FrameSampler::new(&scene);
    for f in [0., 3.5, 4.5, 5., 6., 8., 20., 9.5, 12., 50., -1., 0.] {
        let ev = sampler.sample(f);
        let full = evaluate_frame(&scene, f);
        assert_eq!(ev.camera_optics, full.camera_optics);
        let a = camera_at(&scene, ev, None).unwrap();
        let b = camera_at(&scene, ev, Some("main")).unwrap();
        assert_eq!(a.id, "hero");
        assert!((a.position[0] - f.clamp(0., 20.) / 10.).abs() < 1e-10);
        assert!((a.dof_focus_dist.unwrap() - (3. + f.clamp(0., 10.) / 5.)).abs() < 1e-10);
        assert_eq!(
            a.lens_mm,
            if (4.0..6.).contains(&f) {
                43.
            } else {
                35. + 2. * f.clamp(0., 20.)
            }
        );
        assert_eq!(b.lens_mm, 20. + f.clamp(0., 20.));
        assert!(b.dof_fstop.is_none() && b.dof_focus_dist.is_none());
        if f <= 10. {
            assert_eq!(a.dof_fstop, Some(2.));
        }
        if f >= 31. {
            assert_eq!(a.dof_fstop, Some(4.));
        }
    }
}

#[test]
fn optics_do_not_move_an_auto_framed_camera() {
    let mut session = SceneSession::new();
    session
        .eval_script(
            r#"part=cube(2)
cam("shot",frame="all",lens=35)
anim_cam("shot",0..12,lens=(35,70),focus=4,fstop=(1.4,5.6))"#,
            true,
        )
        .unwrap();
    let a = evaluate_frame(&session.scene, 0.);
    let b = evaluate_frame(&session.scene, 12.);
    assert_eq!(a.camera_pos, b.camera_pos);
    assert_eq!(a.camera_target, b.camera_target);
    assert_eq!(a.camera_optics.lens_mm, Some(35.));
    assert_eq!(b.camera_optics.lens_mm, Some(70.));
    assert_eq!(b.camera_optics.fstop, Some(5.6));
}

#[test]
fn bad_optics_do_not_extend_the_timeline_or_install_a_partial_track() {
    let mut s = SceneSession::new();
    s.eval_script("cam(\"hero\",lens=55)\nanim_cam(\"hero\",0..9,lens=(55,44))", true)
        .unwrap();
    let old = s.scene.animations.clone();
    let clock = s.scene.timeline;
    for args in [
        r#""missing",0..80,lens=55"#,
        r#""hero",0..80,lens=0"#,
        r#""hero",0..80,focus=(2,3)"#,
        r#""hero",80,lens=(1,2)"#,
        r#""hero",0..80,lens=(42,85),focus=(2,3),fstop=-1"#,
        r#""hero",0..80,lens=(20,40,60)"#,
        r#""hero",0..80,lens=(40,50),ease="slerp""#,
        r#""hero",0..80,lens=35,lens=70"#,
        r#""hero",0..80,focus_dist=35"#,
        r#""hero",0..80,frame=6,fstop=2"#,
        r#""hero",80..10,lens=55"#,
        r#""hero",0..80,lens=70,ease="unknown""#,
    ] {
        let src = format!("anim_cam({args})");
        assert!(s.eval_script(&src, false).is_err(), "{src}");
        assert_eq!(s.scene.animations, old);
        assert_eq!(s.scene.timeline, clock);
    }
}
