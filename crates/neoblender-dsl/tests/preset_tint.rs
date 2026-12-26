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
                r#"a=cube(1)|mat("{name}",color=#feb)
b=cube(1)|mat("{name}")
c=cube(1)|material("{name}",base_color=#ffeebb)"#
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
fn explicit_overrides_preserve_the_selected_graph() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
a=cube(1)|mat("knit_fabric",color=#fff,amount=.5,scale=900,bump=0)
b=cube(1)|mat("knit_fabric",color=#fff,tex="noise",amount=.5)
c=cube(1)|mat("knit_fabric",color=#fff,tex="grain",amount=.08,scale=400)
d=cube(1)|mat("knit_fabric",color=#fff,tex="none")
e=cube(1)|mat("marble",color2=#f00)
f=cube(1)|mat("marble",amount=0)
"#,
        true,
    )
    .unwrap();
    let a = material(&s, "a");
    let ProceduralTex::Noise { scale, detail, .. } = a.procedural else {
        panic!("lost preset noise")
    };
    assert_eq!((scale, detail, a.bump_strength), (900., 1., Some(0.)));
    close(second(a), [0.925, 0.925, (1. + 0.265 / 0.31) / 2.]);
    close(second(material(&s, "b")), [0.725; 3]);
    assert_eq!(
        material(&s, "c").procedural,
        ProceduralTex::Grain {
            scale: 400.,
            amount: 0.08
        }
    );
    assert_eq!(material(&s, "d").procedural, ProceduralTex::None);
    assert_eq!(second(material(&s, "e")), [1., 0., 0.]);
    assert_eq!(second(material(&s, "f")), material(&s, "f").base_color);
    s.eval_script(r#"set_material(e,"marble",color=#fff,color2=#f00,amount=.25)"#, false)
        .unwrap();
    close(second(material(&s, "e")), [1., 0.75, 0.75]);
    assert!(s
        .eval_script(r#"set_material(e,"stone",amount=2)"#, false)
        .unwrap_err()
        .contains("amount"));
    assert!(s
        .eval_script(r#"set_material(e,"stone",tex="grain",color2=2)"#, false)
        .unwrap_err()
        .contains("color2"));
}

#[test]
fn repeated_edits_do_not_tint_an_authored_palette_or_compound_contrast() {
    let mut s = SceneSession::new();
    let mut custom = Material::preset("stone");
    custom.procedural = ProceduralTex::Checker {
        scale: 8.,
        color2: [0., 0., 1.],
    };
    s.scene.materials.insert("stone".into(), custom);
    s.eval_script(
        r#"
a=cube(1)|mat("knit_fabric")
b=cube(1)|mat("cloth",tex="checker",color2=#0f0)
c=cube(1)|mat("stone",color=#f00)
restyle("a",color=#fff,amount=.5)
restyle("b",color=#f00)
"#,
        false,
    )
    .unwrap();
    for _ in 0..2 {
        close(second(material(&s, "a")), [0.925, 0.925, (1. + 0.265 / 0.31) / 2.]);
        assert_eq!(second(material(&s, "b")), [0., 1., 0.]);
        assert_eq!(second(material(&s, "c")), [0., 0., 1.]);
        s.eval_script("", false).unwrap();
    }
}

#[test]
fn a_lineup_recolors_each_copy_from_the_original_once() {
    let mut s = SceneSession::new();
    s.eval_script(
        r#"
sample=cube(1)|mat("knit_fabric",color=#abc)
shot("lineup",subject=sample,copies=2,colors=[#fff])
"#,
        true,
    )
    .unwrap();
    let copy = material(&s, "sample__shot1");
    close(copy.base_color, [1.; 3]);
    close(second(copy), [0.85, 0.85, 0.265 / 0.31]);
}
