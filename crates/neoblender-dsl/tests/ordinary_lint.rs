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
