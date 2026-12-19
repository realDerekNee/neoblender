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

#[test]
fn nested_liquid_requires_containment_and_valid_extinction() {
    let mut s = SceneSession::new();
    let script = r#"env("solid",fog=0.1,fog_size=6,liquid_size=(1,1,2),liquid_center=(0,0,1),shell_size=(1.2,1.3,2.2),liquid_scatter=(0.6,0.25,0.1),liquid_absorb=(0.3,0.8,2),liquid_guide=(1,2,0))"#;
    s.eval_script(script, true).unwrap();
    let box_ = s.scene.environment.fog_box.as_ref().unwrap();
    let l = box_.liquid.as_ref().unwrap();
    assert_eq!(l.shell_center, [0., 0., 1.]);
    assert_eq!(l.guide, Some([1., 2., 0.]));
    assert_eq!(l.absorb, [0.3, 0.8, 2.]);
    s.eval_script(&script.replace("fog=0.1", "fog=0"), true).unwrap();
    assert!(s.scene.environment.fog_box.unwrap().liquid.is_some());
    for kw in [
        "liquid_size=1",
        "fog_size=6,liquid_g=0.3",
        "fog_size=6,liquid_size=1,shell_center=(0,0,2)",
        "fog_size=6,liquid_size=1,shell_size=7",
        "fog_size=6,liquid_size=1,liquid_scatter=(-1,1,2)",
        "fog_size=6,liquid_size=1,liquid_absorb=(1,-1,2)",
        "fog_size=6,liquid_size=1,liquid_g=1.2",
        "fog_size=6,liquid_size=1,smoke_scale=2",
        "fog_size=6,smoke_scale=2,smoke_style=\"unknown\"",
        "fog_size=6,smoke_style=\"plumes\"",
        "fog_size=6,smoke_steps=200",
        "fog_size=6,smoke_steps=9.5",
    ] {
        let input = format!(r#"env("solid",fog=0.12,{kw})"#);
        SceneSession::new().eval_script(&input, true).expect_err(&input);
    }
}

#[test]
fn rotated_concave_volume_accepts_more_than_one_span_and_survives_ir_roundtrip() {
    let mut s = SceneSession::new();
    let expr = r#"env("dark_studio",fog=0.1,fog_size=(8,8,8),liquid_mesh=extrude(pts=[(-2,-1),(2,-1),(2,1),(1,1),(1,0),(-1,0),(-1,1),(-2,1)],h=1) | rot(0,0,90))"#;
    s.eval_script(expr, true).unwrap();
    let b = s.scene.environment.fog_box.unwrap().liquid.unwrap().interfaces.unwrap();
    let ray = |p, d, end| b.liquid.crossings(p, d, 0., end);
    let a = ray([-0.5, -3., 0.], [0., 1., 0.], 6.);
    assert!((a.distance - 2.).abs() < 1e-5, "{a:?}");
    assert!((a.next - 1.).abs() < 1e-5);
    assert!(!a.inside);
    let r = ray([-0.5, 1.5, 0.], [0., -1., 0.], 0.25);
    assert!(r.inside && (r.distance - 0.25).abs() < 1e-5);
    assert!(!b.liquid.contains([-0.5, 0., 0.]));
    assert!(b.liquid.contains([0.5, 0., 0.]));
    let encoded = serde_json::to_string(&b.liquid).unwrap();
    let loaded: neoblender_ir::Boundary = serde_json::from_str(&encoded).unwrap();
    assert_eq!(loaded, b.liquid);
    assert!((loaded.crossings([-0.5, 3., 0.], [0., -1., 0.], 0., 6.).distance - 2.).abs() < 1e-5);
}

#[test]
fn reject_open_mesh_or_escaping_liquid() {
    let open = neoblender_ir::TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
    assert!(neoblender_ir::Boundary::new(open).is_err());
    for pair in [
        "liquid_mesh=box(2,2,2),shell_mesh=sphere(0.8)",
        "shell_mesh=sphere(1)",
        "liquid_mesh=sphere(1),liquid_size=(1,1,1)",
        "smoke_void=sphere(1)",
    ] {
        let script = format!(r#"env("solid",fog=0.2,fog_size=(5,5,5),{pair})"#);
        assert!(SceneSession::new().eval_script(&script, true).is_err(), "{script}");
    }
}

#[test]
fn named_refracting_surfaces_leave_room_for_volume_transitions() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"body=box(2,1,1) | rot(0,0,90) | move(-1,0,0)
env("dark_studio",fog=0.1,fog_size=6,liquid_mesh=body)"#,
        true,
    )
    .unwrap();
    let pair = s.scene.environment.fog_box.unwrap().liquid.unwrap().interfaces.unwrap();
    let p = [-1., 0.999999, 0.];
    assert!(pair.shell.contains(p));
    assert!(!pair.liquid.contains(p));
    assert!(pair.liquid.contains([-1., 0.99, 0.]));
    assert!(!pair.shell.contains([-1., 1.01, 0.]));
    assert!(!pair.shell.contains([-0.1, 0., 0.]));
}
