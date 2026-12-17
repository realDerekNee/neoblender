//! Editing a support must move the stack before the next statement and before verification.
use neoblender_dsl::SceneSession;

fn position(s: &SceneSession, id: &str, expected: [f64; 3]) {
    let actual = s.scene.objects[id].transform.translation;
    assert!(
        actual.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-10),
        "{id}: {actual:?}, expected {expected:?}"
    );
}

#[test]
fn plate_resize_moves_knob_before_checks_and_next_statement() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"plate = box(0.16,0.09,0.008) | ground()
           knob = cyl(0.018,0.016) | on(plate) | mat("copper")
           expect("touch", knob, plate)"#,
        true,
    )
    .unwrap();
    position(&s, "knob", [0., 0., 0.008]);
    let (_, delta) = s
        .eval_script("plate = plate | scale(1,1,2)\ncap = cube(0.005) | on(knob)", false)
        .unwrap();
    position(&s, "knob", [0., 0., 0.016]);
    position(&s, "cap", [0., 0., 0.032]);
    assert_eq!(delta.modified, ["knob", "plate"]);
    assert!(s.verify_expectations(None).unwrap().all_passed());
    // A later explicit offset is not silently undone by the binding.
    s.eval_script("knob = knob | move(0,0,0.002)\nplate = plate | move(0,0,1)", false)
        .unwrap();
    position(&s, "knob", [0., 0., 1.018]);
    position(&s, "cap", [0., 0., 1.034]);
    assert_eq!(s.verify_expectations(None).unwrap().failed, 1);
}

#[test]
fn stacked_offsets_gap_and_center_false() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"base = cube(1) | ground()
           pad = cube(0.2) | stack("base",gap=0.1) | move(0.1,0,0)
           pin = cube(0.1) | on(pad,center=false)
           head = cube(0.1) | on(pin)
           free = cube(0.4) | on(base,follow=false)
           pad = pad | mat("gold")
           base = box(2,2,3) | ground() | move(3,2,0)"#,
        true,
    )
    .unwrap();
    position(&s, "pad", [3.1, 2., 3.1]);
    position(&s, "pin", [0., 0., 3.3]);
    position(&s, "head", [0., 0., 3.4]);
    position(&s, "free", [0., 0., 1.]);
}

const STACK: &str = "a = cube(1) | ground()\nb = cube(1) | on(a)\nc = cube(1) | on(b)";

#[test]
fn rollback_reset_and_cycle_rejection_restore_graph_and_poses() {
    let mut s = SceneSession::new();
    s.eval_script(STACK, true).unwrap();
    s.snapshot("stack");
    let error = s.eval_script("a = a | move(1,0,0)\na = a | on(c)", false).unwrap_err();
    assert!(error.contains("L2") && error.contains("cycle"), "{error}");
    position(&s, "c", [0., 0., 2.]);
    assert!(s.eval_script("b = b | on(b)", false).is_err());
    s.eval_script("a = a | move(1,0,0)", false).unwrap();
    position(&s, "c", [1., 0., 2.]);
    s.reset();
    s.eval_script("b = cube(1) | ground()\na = cube(1) | on(b)", false)
        .unwrap();
    s.rollback("stack").unwrap();
    s.eval_script("a = a | move(0,1,0)", false).unwrap();
    position(&s, "c", [0., 1., 2.]);
}

#[test]
fn release_links_on_delete_replacement_and_ground() {
    for action in [
        "delete(a)\na = cube(1) | ground()",
        "b = cube(1) | ground() | move(0,0,1)",
        "b = b | ground() | move(0,0,1)",
        "b = b | on(a,follow=false)",
    ] {
        let mut s = SceneSession::new();
        s.eval_script(STACK, true).unwrap();
        s.eval_script(action, false).unwrap();
        s.eval_script("a = a | move(2,3,4)", false).unwrap();
        position(&s, "b", [0., 0., 1.]);
        position(&s, "c", [0., 0., 2.]);
        s.eval_script("b = b | move(1,0,0)", false).unwrap();
        position(&s, "c", [1., 0., 2.]);
    }
}

#[test]
fn reassign_support_and_move_translation_tracks_as_one() {
    let mut s = SceneSession::new();
    s.eval_script(STACK, true).unwrap();
    s.eval_script(
        "d = cube(1) | ground()\nb = b | on(d)\nanim(c, 0..10, move=(1,0,0))",
        false,
    )
    .unwrap();
    s.eval_script("a = a | move(2,0,0)\nd = d | move(0,0,3)", false)
        .unwrap();
    position(&s, "c", [0., 0., 5.]);
    let track = &s.scene.animations[0];
    assert_eq!(track.sample(0.), Some([0., 0., 5.]));
    assert_eq!(track.sample(10.), Some([1., 0., 5.]));
}

#[test]
fn rejected_edit_restores_dependants_tracks_and_bindings() {
    let mut s = SceneSession::new();
    let scene = format!("{STACK}\nanim(c, 0..10, move=(1,0,0))\nexpect(\"touch\", a, b)");
    s.eval_script(&scene, true).unwrap();
    let before = serde_json::to_value(&s.scene).unwrap();
    let error = s
        .eval_script_checked("a = a | move(0,0,3)\nb = b | ground()", false, |pending| {
            let checks = pending.verify_expectations(None).unwrap();
            if checks.all_passed() {
                return Ok(());
            }
            Err(checks.to_full_text())
        })
        .unwrap_err();
    assert!(error.contains("touch"), "{error}");
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), before);
    s.eval_script("a = a | move(0,0,2)", false).unwrap();
    position(&s, "c", [0., 0., 4.]);
    assert_eq!(s.scene.animations[0].sample(10.), Some([1., 0., 4.]));
    assert!(s.verify_expectations(None).unwrap().all_passed());
}
