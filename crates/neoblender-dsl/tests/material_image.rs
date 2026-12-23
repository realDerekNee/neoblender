//! `material(..., image=...)`: an SVG is rasterised to a PNG and attached as the emission map on an emitting
//! material (a screen) or the base colour otherwise (a label); UVs follow the part's shape.
use neoblender_dsl::SceneSession;

fn svg(dir: &std::path::Path, name: &str) -> String {
    let p = dir.join(name);
    std::fs::write(
        &p,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"><rect width="200" height="100" fill="#000"/><rect x="100" width="100" height="50" fill="#fff"/><text x="10" y="80" font-size="30" fill="#f80">10:09</text></svg>"##,
    )
    .unwrap();
    p.to_string_lossy().into_owned()
}

fn eval(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    s
}

#[test]
fn a_screen_lights_up_and_a_label_is_printed() {
    let dir = std::env::temp_dir().join(format!("nb-img-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let face = svg(&dir, "face.svg");
    let s = eval(&format!(
        "units(\"m\")\nscreen = box(0.04, 0.001, 0.05) | material(\"black_glass\", image=\"{face}\", emission_color=#ffffff, emission_strength=2.5)\n\
         label = box(0.04, 0.001, 0.02) | move(0, 0, 0.1) | material(\"paper\", base_color=#ffffff, image=\"{face}\")\n"
    ));
    let mat = |obj: &str| {
        let id = &s.scene.objects[obj].material_id;
        s.scene.materials[id].clone()
    };
    let screen = mat("screen");
    let maps = screen.maps.as_ref().expect("screen maps");
    let em = maps.emissive.as_ref().expect("emission map on an emitting material");
    assert!(maps.base_color.is_none());
    assert!(
        em.path.ends_with(".png") && std::path::Path::new(&em.path).is_file(),
        "{}",
        em.path
    );
    let label = mat("label");
    assert!(
        label.maps.as_ref().and_then(|m| m.base_color.as_ref()).is_some(),
        "printed on the base colour"
    );

    // Flat projection across the thin (y) axis: u runs with +x, v runs down from the top.
    let mesh = &s.scene.meshes[&s.scene.objects["screen"].mesh_id];
    assert_eq!(mesh.uvs.len(), mesh.positions.len());
    let lo_x = mesh.positions.iter().map(|p| p[0]).fold(f64::MAX, f64::min);
    let hi_z = mesh.positions.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
    for (p, uv) in mesh.positions.iter().zip(&mesh.uvs) {
        assert!((uv[0] - (p[0] - lo_x) / 0.04).abs() < 1e-6, "{p:?} {uv:?}");
        assert!((uv[1] - (hi_z - p[2]) / 0.05).abs() < 1e-6, "{p:?} {uv:?}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_label_wraps_around_z_centred_on_the_front() {
    let dir = std::env::temp_dir().join(format!("nb-img-wrap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let art = svg(&dir, "label.svg");
    let s = eval(&format!(
        "units(\"m\")\nlabel = revolve(profile=[(0.0165,0.01),(0.0167,0.01),(0.0167,0.04),(0.0165,0.04)], segs=64) \
         | material(\"paper\", base_color=#ffffff, image=\"{art}\")\n"
    ));
    let mesh = &s.scene.meshes[&s.scene.objects["label"].mesh_id];
    // The vertex closest to the front (-y) sits in the middle of the image; one to the right (+x) further right.
    let (front, _) = mesh
        .positions
        .iter()
        .zip(&mesh.uvs)
        .min_by(|a, b| a.0[1].total_cmp(&b.0[1]))
        .unwrap();
    let uv_front = mesh.uvs[mesh.positions.iter().position(|p| p == front).unwrap()];
    assert!((uv_front[0] - 0.5).abs() < 0.03, "{uv_front:?}");
    let (_, uv_right) = mesh
        .positions
        .iter()
        .zip(&mesh.uvs)
        .max_by(|a, b| a.0[0].total_cmp(&b.0[0]))
        .unwrap();
    assert!((uv_right[0] - 0.75).abs() < 0.03, "{uv_right:?}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_unknown_picture_format_is_explained() {
    let mut s = SceneSession::new();
    let e = s
        .eval_script(
            "units(\"m\")\na = box(1, 1, 1) | material(\"paper\", base_color=#ffffff, image=\"art.gif\")\n",
            true,
        )
        .unwrap_err();
    assert!(e.contains("image="), "{e}");
}
