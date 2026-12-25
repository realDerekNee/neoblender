//! Lint's ordinary-scene checks (after Rattle's `ordinary` scene checker, design only): flush same-facing faces
//! with different materials (Z_FIGHT) and a camera inside a closed solid (CAMERA_INSIDE).
use neoblender_dsl::SceneSession;

fn lint_text(src: &str) -> String {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    s.lint(true, 16.0 / 9.0).to_compact_text()
}

#[test]
fn a_label_flush_with_a_table_top_is_a_z_fight() {
    let t = lint_text(
        "units(\"m\")\ntable = box(1, 1, 0.1) | ground() | material(\"walnut\")\n\
         label = box(0.4, 0.4, 0.1) | ground() | material(\"gold\")\ncam(\"c\", frame=\"all\")\n",
    );
    assert!(t.contains("Z_FIGHT[label ~ table]"), "{t}");
    // Lifted by a millimetre it is fine; resting on top (opposite-facing faces) is fine too.
    let t = lint_text(
        "units(\"m\")\ntable = box(1, 1, 0.1) | ground() | material(\"walnut\")\n\
         lid = box(0.4, 0.4, 0.02) | on(table) | material(\"gold\")\ncam(\"c\", frame=\"all\")\n",
    );
    assert!(!t.contains("Z_FIGHT"), "{t}");
    // The same material renders the same whichever face wins.
    let t = lint_text(
        "units(\"m\")\ntable = box(1, 1, 0.1) | ground() | material(\"walnut\")\n\
         inlay = box(0.4, 0.4, 0.1) | ground() | material(\"walnut\")\ncam(\"c\", frame=\"all\")\n",
    );
    assert!(!t.contains("Z_FIGHT"), "{t}");
}

#[test]
fn a_camera_inside_a_closed_box_is_reported_and_one_outside_is_not() {
    let inside = lint_text(
        "units(\"m\")\nroom = box(4, 4, 3) | ground() | material(\"concrete\")\n\
         cam(\"c\", pos=(0, 0, 1.5), target=(1, 0, 1.5))\n",
    );
    assert!(inside.contains("CAMERA_INSIDE[room]"), "{inside}");
    let outside = lint_text(
        "units(\"m\")\nroom = box(4, 4, 3) | ground() | material(\"concrete\")\n\
         cam(\"c\", pos=(9, -9, 4), target=(0, 0, 1.5))\n",
    );
    assert!(!outside.contains("CAMERA_INSIDE"), "{outside}");
}

#[test]
fn a_shot_backdrop_is_a_closed_solid_and_lint_stays_quiet() {
    let t = lint_text(
        "units(\"m\")\nbody = box(0.07, 0.008, 0.15) | bevel(0.004, sel=\"all\", segs=4) | ground() | material(\"satin_titanium\")\n\
         shot(\"hero_light\", subject=body)\n",
    );
    assert!(
        !t.contains("TOPO[") && !t.contains("Z_FIGHT") && !t.contains("CAMERA_INSIDE"),
        "{t}"
    );
}

fn relation(scene: &str) -> Option<neoblender_ir::ContactRelation> {
    let mut s = SceneSession::new();
    s.eval_script(scene, true).unwrap();
    let mut graph = s.lint(false, 16. / 9.);
    assert!(graph.contacts.len() <= 1, "{:?}", graph.contacts);
    graph.contacts.pop().map(|p| p.relation)
}

#[test]
fn buried_parts_are_detected_even_when_no_face_boxes_meet() {
    use neoblender_ir::ContactRelation::*;
    for (outer, inner) in [
        ("box(1,1,1)", "box(.2,.3,.4)"),
        ("sphere(.5,32,16)", "box(.2,.3,.4)"),
        ("box(2,2,2)", "sphere(.5,32,16)"),
        ("torus(.4,.09,48,20)", "sphere(.04,18,10) | move(.4,0,0)"),
    ] {
        for (a, b) in [(outer, inner), (inner, outer)] {
            let scene = format!("units(\"m\")\na={a}\nb={b}");
            assert_eq!(relation(&scene), None, "{scene}");
            let text = lint_text(&scene);
            let pair = if a == outer { "b -> a" } else { "a -> b" };
            assert!(
                text.contains(&format!("INSIDE[{pair}]")) && !text.contains("INTERSECT["),
                "{text}"
            );
        }
    }
    let mm = "units(\"mm\")\na=box(20,20,20)\nb=box(4,4,4)";
    assert!(matches!(relation(mm),Some(NearGap{gap_m}) if (gap_m-0.008).abs()<1e-10));
    let text = lint_text(mm);
    assert!(text.contains("INSIDE[b -> a]") && text.contains("8.0000mm"), "{text}");
    let crossing = lint_text("units(\"m\")\na=sphere(.5,32,16)\nb=box(.2,.3,.4) | move(.5,0,0)");
    assert!(
        crossing.contains("INTERSECT[") && !crossing.contains("INSIDE["),
        "{crossing}"
    );
    // Half a millimeter of inset is below the penetration tolerance.
    assert_eq!(
        relation("units(\"m\")\na=box(.4,.3,.2)\nb=box(.399,.299,.199)"),
        Some(Contact)
    );
}

#[test]
fn the_hole_of_a_ring_is_empty_and_its_gap_matches_measurement() {
    use neoblender_ir::ContactRelation::*;
    use neoblender_kernel::{evaluate_frame, measure_between};
    let script = |r: f64| format!("units(\"m\")\na=torus(.4,.09,32,16)\nb=sphere({r},32,16)");
    assert_eq!(relation(&script(0.1)), None);
    let mut s = SceneSession::new();
    s.eval_script(&script(0.30), true).unwrap();
    let gap = measure_between(&s.scene, &evaluate_frame(&s.scene, 0.), "a", "b")
        .unwrap()
        .distance;
    assert!((0.009..0.011).contains(&gap));
    assert!(matches!(relation(&script(0.30)), Some(NearGap{gap_m}) if (gap_m-gap).abs()<1e-10));
    assert_eq!(relation(&script(0.309)), Some(Contact));
}

#[test]
fn aabb_touch_is_not_sufficient_for_curves_and_rotations() {
    use neoblender_ir::ContactRelation::*;
    let separated = "units(\"m\")\na=sphere(.5,24,12)\nb=sphere(.5,24,12) | move(.95,.95,0)";
    assert_eq!(relation(separated), None);
    let rails = "units(\"m\")\na=box(1,.05,.05) | rot(0,0,45)\nb=box(1,.05,.05) | rot(0,0,45) | move(.1,-.1,0)";
    assert_eq!(relation(rails), None);
    let apart = "units(\"m\")\na=box(1,1,1)\nb=sphere(.5,24,12) | move(1.01,1.01,0)";
    assert_eq!(relation(apart), None);
    let above = "units(\"m\")\na=plane(4,4)\nb=cyl(.5,1,segs=96) | ground() | move(0,0,.01)";
    assert!(matches!(relation(above),Some(NearGap{gap_m}) if (gap_m-0.01).abs()<1e-10));
    let resting = "units(\"m\")\na=plane(4,4)\nb=cyl(.5,1,segs=96) | ground()";
    assert_eq!(relation(resting), Some(Contact));
}
