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
fn invalid_hash_colors_point_to_the_argument_and_offer_runnable_repairs() {
    let mut s = SceneSession::new();
    for (key, word, preset) in [
        ("color", "copper", "copper"),
        ("base_color", "walnut", "walnut"),
        ("color", "abcdefg", "walnut"),
        ("color", "12345678", "walnut"),
        ("color", "12zz34", "walnut"),
        ("color", "灰灰", "walnut"),
        ("color", "", "walnut"),
    ] {
        let src = format!("a=cube(1) | material(\"matte_plastic\",\n  {key}=#{word}, roughness=0.4)");
        let err = s.eval_script(&src, true).unwrap_err();
        assert!(err.contains(&format!("L2:C{}:", key.len() + 4)), "{err}");
        assert!(err.contains(&format!("{key}=#{word}")), "{err}");
        assert!(err.contains("#rgb or #rrggbb") && err.contains("drop the #"), "{err}");
        let hex = err.split_once("e.g. ").unwrap().1.split(',').next().unwrap();
        s.eval_script(&src.replace(&format!("{key}=#{word}"), hex), true)
            .unwrap();
        let repair = err.split_once("replace the material call with ").unwrap().1;
        assert_eq!(repair, format!("mat(\"{preset}\")"));
        assert!(neoblender_ir::Material::is_preset(preset));
        s.eval_script(&format!("a=cube(1) | {repair}"), true).unwrap();
    }
    let err = s
        .eval_script("a=cube(1) | mat(\"gold\", base_color=\n  #walnut)", true)
        .unwrap_err();
    assert!(err.contains("L2:C3: invalid color base_color=#walnut"), "{err}");
    let err = s
        .eval_script("a=cube(1) | mat(#copper, roughness=0.4)", true)
        .unwrap_err();
    assert!(err.contains("mat(\"copper\")"), "{err}");
}

#[test]
fn hash_comments_survive_around_multiline_material_arguments() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
#walnut
#abcdef
a = cube(1) | mat(#3af) #copper
b = cube(1) | mat( # material
    #walnut
    "matte_plastic", #TODO, tune later
    #copper, an alternative
    #1234
    #abc
    color= #note
        ## choose swatch
        #33aaff
    # keep the closing parenthesis
) #123456
c = cube(1) | mat(
    #3af
    // the value above must survive both kinds of comment
    # wood tone
)
"#,
        true,
    )
    .unwrap();
    for id in ["b", "c"] {
        assert_eq!(s.scene.objects["a"].material_id, s.scene.objects[id].material_id);
    }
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
