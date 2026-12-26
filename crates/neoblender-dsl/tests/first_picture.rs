//! Authoring regressions that do not require a render device.
use neoblender_dsl::SceneSession;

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
