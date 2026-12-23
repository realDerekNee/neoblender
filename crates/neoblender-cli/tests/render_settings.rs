//! `render_settings(...)` pins the integrator (clamp, glossy filter) for a scene and its .blend.
use neoblender_dsl::SceneSession;

#[test]
fn render_settings_pin_clamp_and_glossy_filter() {
    let mut s = SceneSession::new();
    s.eval_script(
        "units(\"m\")\na = box(1, 1, 1)\nrender_settings(clamp_indirect=30, filter_glossy=1)\n",
        true,
    )
    .unwrap();
    assert_eq!(s.scene.render_settings.clamp_indirect, Some(30.0));
    assert_eq!(s.scene.render_settings.filter_glossy, Some(1.0));
    let json = serde_json::to_value(&s.scene).unwrap();
    assert_eq!(json["render_settings"]["clamp_indirect"], 30.0);
    let e = s
        .eval_script("units(\"m\")\nrender_settings(clamp=3)\n", true)
        .unwrap_err();
    assert!(e.contains("clamp_indirect, filter_glossy"), "{e}");
    let e = s
        .eval_script("units(\"m\")\nrender_settings(clamp_indirect=-1)\n", true)
        .unwrap_err();
    assert!(e.contains("0 (off)"), "{e}");
    // Unset: nothing pinned, nothing serialised.
    let mut t = SceneSession::new();
    t.eval_script("units(\"m\")\na = box(1, 1, 1)\n", true).unwrap();
    assert!(serde_json::to_value(&t.scene).unwrap().get("render_settings").is_none());
}
