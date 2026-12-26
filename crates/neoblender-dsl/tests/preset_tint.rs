//! Check the material bound to each object before lighting and rendering.
use neoblender_dsl::SceneSession;
use neoblender_ir::{Material, ProceduralTex};

fn material<'a>(s: &'a SceneSession, id: &str) -> &'a Material {
    &s.scene.materials[&s.scene.objects[id].material_id]
}

fn second(m: &Material) -> [f32; 3] {
    match m.procedural {
        ProceduralTex::Noise { color2, .. }
        | ProceduralTex::Checker { color2, .. }
        | ProceduralTex::WoodGrain { color2, .. }
        | ProceduralTex::Marble { color2, .. } => color2,
        _ => panic!("missing second color on {}", m.name),
    }
}

fn close(actual: [f32; 3], expected: [f32; 3]) {
    for i in 0..3 {
        assert!((actual[i] - expected[i]).abs() < 1e-6, "{actual:?} vs {expected:?}");
    }
}

#[test]
fn preset_tints_keep_the_texture_contrast_and_leave_peers_unchanged() {
    for name in ["knit_fabric", "stone", "oak", "walnut", "marble", "grid_floor"] {
        let mut s = SceneSession::new();
        s.eval_script(
            &format!(
                r#"a=cube(1)|mat("{name}",tint=#feb)
b=cube(1)|mat("{name}")
c=cube(1)|material("{name}",tint=#ffeebb)"#
            ),
            true,
        )
        .unwrap();
        let orig = Material::preset(name);
        assert_eq!(material(&s, "b"), &orig);
        let tint = material(&s, "a");
        assert_eq!(tint, material(&s, "c"));
        close(
            second(tint),
            std::array::from_fn(|i| tint.base_color[i] * second(&orig)[i] / orig.base_color[i]),
        );
    }
}

#[test]
fn only_tint_updates_the_pair_and_never_compounds_on_repeat() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"a=cube(1)|mat("oak", color=#37a8e1)
b=cube(1)|mat("oak", tint=#37a8e1)"#,
        true,
    )
    .unwrap();
    close(second(material(&s, "a")), second(&Material::preset("oak")));
    let expected = material(&s, "b").clone();
    assert_ne!(second(&expected), second(material(&s, "a")));
    for _ in 0..2 {
        s.eval_script(r#"set_material(a, "oak", tint=#37a8e1)"#, false).unwrap();
        assert_eq!(material(&s, "a"), &expected);
    }
    for bad in [
        r#"set_material(a,"oak",tint=#fff,color=#aaa)"#,
        r#"set_material(a,"oakk",tint=#fff)"#,
    ] {
        assert!(s.eval_script(bad, false).is_err());
        assert_eq!(material(&s, "b"), &expected);
    }
}
