//! Authoring regressions that do not require a render device.
use neoblender_dsl::{EditorSession, SceneSession};

#[test]
fn css_colors_and_comments_are_unambiguous() {
    let mut s = SceneSession::new();
    s.eval_script(
        r##"
#abc
a = cube(1) | mat(#3aF) #bad
b = cube(1) | mat("matte_plastic", color="#33aaff")
c = cube(1) | mat("matte_plastic", color=#33aaff)
d = cube(1) | mat("matte_plastic", color="#3af")
"##,
        true,
    )
    .unwrap();
    for id in ["b", "c", "d"] {
        assert_eq!(s.scene.objects["a"].material_id, s.scene.objects[id].material_id);
    }
    for bad in ["#1234", "\"\""] {
        let err = s
            .eval_script(&format!("set_material(a, color={bad})"), false)
            .unwrap_err();
        assert!(err.contains("#rrggbb"), "{err}");
    }
    let bad = s.eval_script(r##"set_material(a, color="#灰灰")"##, false).unwrap_err();
    assert!(bad.contains("#rrggbb"));
    assert_eq!(s.scene.objects["a"].material_id, s.scene.objects["b"].material_id);
}

#[test]
fn misspelled_surface_controls_explain_what_was_dropped() {
    let mut s = SceneSession::new();
    s.eval_script(r#"a = cube(1) | mat("gold", roughnes=0.4, tex="woood")"#, true)
        .unwrap();
    assert!(s
        .warnings()
        .iter()
        .any(|w| w.contains("roughness") && w.contains("roughnes'")));
    assert!(s.warnings().iter().any(|w| w.contains("woood") && w.contains("wood")));
}

#[test]
fn area_light_error_gives_a_working_fix_in_the_right_units() {
    let mut s = SceneSession::new();
    let error = s
        .eval_script(r#"light_area("key",pos=(2,-2,3),target=(0,0,0),irradiance=3)"#, true)
        .unwrap_err();
    let example = error
        .split_once("e.g. ")
        .unwrap()
        .1
        .split_once(". Irradiance")
        .unwrap()
        .0;
    assert!(example.contains("energy="));
    s.eval_script(example, true).unwrap();
}
#[test]
fn shot_uses_the_picture_ratio_and_keeps_explicit_art_direction() {
    let mut s = EditorSession::new();
    let scene = "a=box(0.1,0.1,1)\nshot(\"hero_light\", angle=(0,0)";
    for ratio in [1.0, 4.0 / 5.0, 16.0 / 9.0] {
        s.set_shot_aspect(ratio);
        s.eval_script(&format!("{scene})"), true).unwrap();
        let f = s.lint(false, ratio).framing.unwrap();
        assert!((f.coverage_y - 0.82).abs() < 0.02, "{f:?}");
        assert!(f.clipped_objects.is_empty());
    }
    s.set_shot_aspect(1.0);
    s.eval_script(&format!("{scene},aspect=\"16:9\")"), true).unwrap();
    let f = s.lint(false, 1.0).framing.unwrap();
    assert!(f.coverage_y < 0.5);
    assert!(f.hint.unwrap().contains("1:1"));
    assert!(s.eval_script(&format!("{scene},aspect=0)"), true).is_err());
}

#[test]
fn framing_check_agrees_with_square_picture_but_can_target_another_format() {
    let mut s = SceneSession::new();
    s.set_shot_aspect(1.0);
    s.eval_script(
        r#"
a=box(0.1,0.1,1)
shot("hero_light",angle=(0,0))
expect("in_frame",a)
"#,
        true,
    )
    .unwrap();
    assert!(s.verify_expectations(None).unwrap().all_passed());
    s.eval_script("expect(\"in_frame\",a,aspect=16/9)", false).unwrap();
    assert!(!s.verify_expectations(None).unwrap().all_passed());
    let report = s.lint(false, 0.8);
    assert!(report.feedback_text().contains("FRAMING TIP"));
}
