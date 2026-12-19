//! Bounded media are opt-in. Replacing an environment clears the old extent.
use neoblender_dsl::SceneSession;

#[test]
fn smoke_is_spatial_and_resettable() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"env("solid",fog=0.2,fog_size=(2,3,4),fog_center=(1,-2,3),smoke_scale=2.1,smoke_phase=0.7)"#,
        true,
    )
    .unwrap();
    let b = s.scene.environment.fog_box.as_ref().unwrap();
    assert_eq!(b.size, [2., 3., 4.]);
    assert_eq!(b.center, [1., -2., 3.]);
    assert_eq!((b.smoke_scale, b.phase), (2.1, 0.7));
    s.eval_script(r#"env("solid",fog=0.0,fog_size=(2,3,4))"#, false)
        .unwrap();
    assert!(s.scene.environment.fog_box.is_none());
    s.eval_script(r#"env("solid",fog=0.1)"#, false).unwrap();
    assert!(s.scene.environment.fog_box.is_none());
}

#[test]
fn invalid_domain_is_not_silently_rendered_as_world_fog() {
    for kw in [
        "smoke_scale=3",
        "fog_center=(0,0,0)",
        "fog_size=(2,0,4)",
        "fog_size=1,smoke_scale=-1",
    ] {
        let script = format!(r#"env("solid",fog=0.2,{kw})"#);
        let e = SceneSession::new().eval_script(&script, true).expect_err(&script);
        assert!(e.contains("local fog"), "{e}");
    }
}

#[test]
fn multi_scattering_is_opt_in_and_bounded() {
    let mut s = SceneSession::new();
    s.eval_script(r#"env("solid",fog=0.1,volume_bounces=2)"#, true).unwrap();
    assert_eq!(s.scene.environment.volume_bounces, 2);
    s.eval_script(r#"env("solid",fog=0.1)"#, false).unwrap();
    assert_eq!(s.scene.environment.volume_bounces, 0);
    for value in ["-1", "1.5", "5"] {
        let input = format!(r#"env("solid",fog=0.1,volume_bounces={value})"#);
        assert!(s.eval_script(&input, true).unwrap_err().contains("volume_bounces"));
    }
}
