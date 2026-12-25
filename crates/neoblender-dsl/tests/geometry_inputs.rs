use neoblender_dsl::SceneSession;

#[test]
fn bad_geometry_does_not_replace_the_scene_or_consume_the_delta() {
    let mut s = SceneSession::new();
    s.eval_script("base=cube(1)", true).unwrap();
    for (input, expected) in [
        ("loft([[(0,0,0),(1,0,0),(0,1,0)],[]])", "same number"),
        ("loft([[(0,0,0),(1,0,0),(0,1,0)],[(0,0,1),(1,0,1)]])", "same number"),
        ("tube([(1,2,3)])", "path points"),
        ("sweep([(0,0,0),(1,0,0)],closed=true)", "path points"),
        ("lathe([(1,2)])", "profile points"),
        ("revolve([(0,1),(0,2)])", "positive radius"),
        ("extrude([(1,2),(3,4)])", "three points"),
        ("box(1e300 * 1e300)", "finite"),
        ("sphere(1, 24.5)", "segs"),
        ("sphere(1, 24, 0)", "rings"),
        ("capsule(.5,2,-8)", "segs"),
        ("torus(1,.5,12,0)", "minor_segs"),
        ("prism(4.5)", "sides"),
        ("cube(1) | array_linear(0)", "count"),
        ("cube(1) | array_radial(-2)", "count"),
        ("cube(1) | bevel(.02,segs=2.5)", "segs"),
        ("sphere(1, 4294967296,1)", "segs"),
        ("torus(1,.5,4294967295,4294967295)", "mesh limit"),
        ("capsule(1,2,4294967295)", "mesh limit"),
        ("sphere(1, 100000, 100000)", "mesh limit"),
        ("cyl(.2, 2, 4294967295)", "mesh limit"),
        ("revolve([(1,0),(1,2)],4294967295)", "mesh limit"),
        ("tube([(0,0,0),(1,2,3)],segs=4294967295)", "mesh limit"),
        ("cube(1) | array(4294967295)", "mesh limit"),
        ("cube(1) | radial(4294967295)", "mesh limit"),
    ] {
        for reset in [false, true] {
            let error = s.eval_script(&format!("base=cube(2)\nbad={input}"), reset).unwrap_err();
            assert!(error.contains(expected), "{input}: {error}");
            let (summary, d) = s.observe_delta();
            assert_eq!(summary.object_count, 1);
            assert_eq!(summary.objects["base"].size, [1.; 3]);
            assert_eq!(d.unchanged_count, 1);
        }
    }
    let (summary, _) = s.eval_script("cap=sphere(.5,6*4,12) | on(base)", false).unwrap();
    assert_eq!(summary.objects["cap"].tris, 24 * 11 * 2);
}

#[test]
fn valid_open_and_closed_profiles_keep_their_caps() {
    let mut s = SceneSession::new();
    let (summary, _) = s
        .eval_script(
            r#"
        a = loft([[(0,0,0),(1,0,0),(0,1,0)],[(0,0,1),(1,0,1),(0,1,1)]])
        b = tube([(0,0,0),(0,0,1)],segs=9)
        c = tube([(2,0,0),(0,2,0),(-2,0,0),(0,-2,0)],r=.05,segs=10,closed=true)
        d = revolve([(0,0),(.5,.1),(.25,1),(0,1.1)],segs=13)
    "#,
            true,
        )
        .unwrap();
    for (id, n) in [("a", 12), ("b", 36), ("c", 80), ("d", 52)] {
        let obj = &summary.objects[id];
        assert!(obj.wt, "{id}");
        assert_eq!(obj.tris, n);
    }
}

#[test]
fn a_closed_revolution_has_a_clear_bore_and_the_expected_volume() {
    use neoblender_kernel::{evaluate_frame, measure_ray};
    let mut s = SceneSession::new();
    for n in [6, 7, 36, 79] {
        for code in [
            "revolve([(.5,0),(1,0),(1,.2),(.5,.2)],segs=N,closed=true)",
            "lathe([(.5,.2),(1,.2),(1,0),(.5,0)],N,true)",
            "revolve([(.5,0),(1,0),(1,.2),(.5,.2),(.5,0)],N)",
        ] {
            let (summary, _) = s
                .eval_script(&format!("w={}", code.replace('N', &n.to_string())), true)
                .unwrap();
            assert!(s.warnings().is_empty());
            let obj = &summary.objects["w"];
            let mesh = &s.scene.meshes[&obj.mesh];
            let (stats, oriented) = mesh.topology_with_orientation();
            assert_eq!(obj.tris, n * 8);
            assert_eq!(stats.genus, 1);
            assert_eq!(stats.degenerate_tris, 0);
            assert!(oriented && obj.wt);
            let expected = 0.5 * n as f64 * (std::f64::consts::TAU / n as f64).sin() * (1. - 0.25) * 0.2;
            assert!((mesh.signed_volume() - expected).abs() < 1e-10);
            let frame = evaluate_frame(&s.scene, 0.);
            let cast = |x| measure_ray(&s.scene, &frame, [x, 0., 2.], [0., 0., -1.]).unwrap().hit;
            assert!(cast(0.).is_none());
            assert!((cast(0.7).unwrap().distance - 1.8).abs() < 1e-10);
        }
    }
    for pts in ["[(1,0),(2,0)]", "[(0,0),(1,0),(1,1)]", "[(1,0),(2,0),(3,0)]"] {
        assert!(s
            .eval_script(&format!("w=revolve({pts},closed=true)"), true)
            .unwrap_err()
            .contains("closed revolve"));
    }
    assert!(s.observe_delta().0.objects["w"].wt);
}

#[test]
fn explicit_seams_and_adjacent_duplicates_do_not_generate_collapsed_faces() {
    let mut s = SceneSession::new();
    let (summary, _) = s
        .eval_script(
            r#"
        a = loft([[(0,0,0),(1,0,0),(0,1,0),(0,0,0)],[(0,0,1),(1,0,1),(0,1,1)]])
        b = tube([(0,0,0),(0,0,0),(0,0,1)],segs=9)
        c = tube([(2,0,0),(0,2,0),(-2,0,0),(0,-2,0),(2,0,0)],segs=10,closed=true)
        d = extrude([(0,0),(1,0),(1,1),(0,1),(0,0)])
    "#,
            true,
        )
        .unwrap();
    for (id, n) in [("a", 12), ("b", 36), ("c", 80), ("d", 12)] {
        let obj = &summary.objects[id];
        assert!(obj.wt, "{id}");
        assert_eq!(obj.tris, n);
        assert_eq!(s.scene.meshes[&obj.mesh].topology_stats().degenerate_tris, 0);
    }
}
