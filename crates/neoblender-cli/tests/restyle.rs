//! `restyle(id, ...)`: one object's own copy of its material, applied after the shots (so a line-up copy can differ).
use neoblender_dsl::SceneSession;

#[test]
fn restyle_changes_one_line_up_copy_only() {
    let src = "units(\"m\")\nbody = box(0.07, 0.008, 0.15) | material(\"matte_glass\", color=#3e4f63, clearcoat=1.0, coat_roughness=0.06)\n\
               shot(\"lineup\", subject=[\"body\"], copies=3, colors=[#1d1d1f, #f2f3f4])\n\
               restyle(\"body__shot1\", coat_roughness=0.03, color=#2a2b2e)\n";
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    let mat = |id: &str| s.scene.materials[&s.scene.objects[id].material_id].clone();
    let (orig, one, two) = (mat("body"), mat("body__shot1"), mat("body__shot2"));
    assert!(
        (one.clearcoat_roughness - 0.03).abs() < 1e-6,
        "{}",
        one.clearcoat_roughness
    );
    assert!((two.clearcoat_roughness - 0.06).abs() < 1e-6 && (orig.clearcoat_roughness - 0.06).abs() < 1e-6);
    assert_ne!(one.base_color, two.base_color);
    assert!(one.clearcoat > 0.99, "the rest of the copy's material is kept");
    let e = s
        .eval_script(
            "units(\"m\")\nb = box(1, 1, 1)\nrestyle(\"b__shot1\", roughness=0.2)\n",
            true,
        )
        .unwrap_err();
    assert!(e.contains("part__shot1"), "{e}");
}
