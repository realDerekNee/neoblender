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
fn missing_or_truncated_svg_images_fail_without_losing_the_previous_material() {
    let dir = std::env::temp_dir().join(format!("nb-img-broken-link-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let label = dir.join("label.svg");
    let tile = dir.join("side.png");
    std::fs::write(&label, r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="50" height="1"><image xlink:href="side.png" width="50" height="1"/></svg>"#).unwrap();
    let path = label.to_string_lossy().replace('\\', "/");
    let edit = format!(r#"set_material(a,"paper",image="{path}")"#);
    let mut s = eval("a=cube(1)");
    let before = serde_json::to_value(&s.scene).unwrap();
    for bytes in [None, Some(&b"\x89PNG\r\n\x1a\n"[..])] {
        if let Some(bytes) = bytes {
            std::fs::write(&tile, bytes).unwrap();
        }
        let err = s.eval_script(&edit, false).unwrap_err();
        assert!(err.contains("label.svg") && err.contains("side.png"), "{err}");
        assert_eq!(serde_json::to_value(&s.scene).unwrap(), before);
    }
    resvg::tiny_skia::Pixmap::new(1, 1).unwrap().save_png(&tile).unwrap();
    s.eval_script(&edit, false).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn identical_svg_labels_follow_their_own_relative_images_and_replacements() {
    let dir = std::env::temp_dir().join(format!("nb-img-linked-{}", std::process::id()));
    let render = |folder: &str, red: u8| {
        let root = dir.join(folder);
        std::fs::create_dir_all(&root).unwrap();
        let label = root.join("label.svg");
        std::fs::write(&label, r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="50" height="1"><image xlink:href="side.png" width="50" height="1" preserveAspectRatio="none"/></svg>"#).unwrap();
        let mut tile = resvg::tiny_skia::Pixmap::new(1, 1).unwrap();
        tile.data_mut().copy_from_slice(&[red, 0, 0, 255]);
        tile.save_png(root.join("side.png")).unwrap();
        let name = label.to_string_lossy().replace('\\', "/");
        let s = eval(&format!(r#"a=cube(1)|mat("paper",image="{name}")"#));
        let maps = s.scene.materials[&s.scene.objects["a"].material_id]
            .maps
            .as_ref()
            .unwrap();
        let path = &maps.base_color.as_ref().unwrap().path;
        let image = neoblender_image::load_image_file(path).unwrap();
        let center = ((image.height / 2 * image.width + image.width / 2) * 4) as usize;
        assert_eq!(&image.rgba[center..center + 4], &[red, 0, 0, 255]);
        path.clone()
    };
    let first = render("a", 0);
    assert_ne!(render("b", 255), first);
    assert_ne!(render("a", 128), first);
    assert_eq!(render("a", 0), first);
    std::fs::remove_dir_all(dir).unwrap();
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

#[test]
fn repeated_primitives_share_only_matching_picture_projections() {
    let dir = std::env::temp_dir().join(format!("nb-img-share-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let art = svg(&dir, "art.svg");
    let mut s = eval(&format!(
        r#"
        panel = box(2, 0.05, 3)
        paper = box(2, 0.05, 3) | mat("print", image="{art}", project="flat")
        sleeve = box(2, 0.05, 3) | mat("print", image="{art}", project="wrap")
        print2 = box(2, 0.05, 3) | move(4,0,0) | mat("print_1", project="front")
        raw = box(2, 0.05, 3) | mat("print_1", project="uv")
    "#
    ));
    let id = |name: &str| s.scene.objects[name].mesh_id.clone();
    assert_ne!(id("panel"), id("paper"));
    assert_ne!(id("paper"), id("sleeve"));
    assert_eq!(id("paper"), id("print2"));
    assert_eq!(id("raw"), id("panel"));
    let mesh = &s.scene.meshes[&id("paper")];
    for (p, uv) in mesh.positions.iter().zip(&mesh.uvs) {
        assert!((uv[0] - (p[0] + 1.0) / 2.0).abs() < 1e-12 && (uv[1] - (3.0 - p[2]) / 3.0).abs() < 1e-12);
    }
    let old = serde_json::to_value(&s.scene).unwrap();
    let bad = format!("a=box(2,0.05,3)\nb=box(2,0.05,3)|mat(\"paper\",image=\"{art}\",project=\"typo\")");
    assert!(s.eval_script(&bad, true).unwrap_err().contains("typo"));
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), old);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn picture_edit_detaches_one_instance_and_rolls_back_coordinates_and_material() {
    let dir = std::env::temp_dir().join(format!("nb-img-edit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let art = svg(&dir, "art.svg");
    let mut s = eval(
        r#"
        _p = box(2, 0.05, 3)
        inst(_p, at=[(0,0,0),(1,2,3)], names=["left","right"])
        hide("right")
    "#,
    );
    let old = serde_json::to_value(&s.scene).unwrap();
    let edit = format!(r#"set_material("right","paper",image="{art}",project="flat")"#);
    assert!(s.eval_script_checked(&edit, false, |_| Err("reject".into())).is_err());
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), old);
    let (summary, _) = s.eval_script(&edit, false).unwrap();
    let left = &s.scene.objects["left"];
    let right = &s.scene.objects["right"];
    assert!(!right.visible);
    assert_ne!(right.mesh_id, left.mesh_id);
    assert_eq!(
        serde_json::to_value(&s.scene.meshes[&left.mesh_id]).unwrap(),
        old["meshes"][&left.mesh_id]
    );
    let a = &s.scene.meshes[&left.mesh_id];
    let b = &s.scene.meshes[&right.mesh_id];
    assert_eq!(a.positions, b.positions);
    assert_ne!(a.uvs, b.uvs);
    assert_eq!(
        serde_json::to_value(right).unwrap()["transform"],
        old["objects"]["right"]["transform"]
    );
    assert_eq!(
        serde_json::to_value(summary).unwrap(),
        serde_json::to_value(neoblender_ir::SceneSummary::from_scene(&s.scene)).unwrap()
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn rejected_uv_and_mesh_replacements_restore_the_first_projection() {
    let dir = std::env::temp_dir().join(format!("nb-img-rollback-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let art = svg(&dir, "label.svg");
    let mut s = eval("panel = box(2,0.1,3)");
    let old = serde_json::to_vec(&s.scene).unwrap();
    let uvs = s.scene.meshes["mesh_panel"].uvs.as_ptr();
    let positions = s.scene.meshes["mesh_panel"].positions.as_ptr();
    let edit = format!(
        r#"
        set_material(panel,"paper",image="{art}",project="flat")
        set_material(panel,"paper",image="{art}",project="wrap")
    "#
    );
    for finish in ["", "delete(panel)", "panel=cube(1)", "delete(panel)\npanel=cube(0.5)"] {
        s.eval_script_checked(&format!("{edit}\n{finish}"), false, |candidate| {
            if finish.is_empty() {
                let mesh = &candidate.scene.meshes["mesh_panel"];
                assert_eq!(mesh.positions.as_ptr(), positions);
                assert_ne!(mesh.uvs.as_ptr(), uvs);
            }
            Err("reject".into())
        })
        .unwrap_err();
        assert_eq!(serde_json::to_vec(&s.scene).unwrap(), old);
        assert_eq!(s.scene.meshes["mesh_panel"].uvs.as_ptr(), uvs);
        assert_eq!(s.scene.meshes["mesh_panel"].positions.as_ptr(), positions);
    }
    std::fs::remove_dir_all(&dir).ok();
}

// Two RGBA8 texels with distinct channels and nontrivial alpha.
fn map_png(test: &str) -> String {
    let file = std::env::temp_dir().join(format!("nb-map-{test}-{}.png", std::process::id()));
    let bytes: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 1, 8, 6, 0, 0, 0, 244, 34,
        127, 138, 0, 0, 0, 17, 73, 68, 65, 84, 120, 156, 99, 56, 85, 125, 84, 43, 253, 206, 137, 255, 0, 21, 229, 5,
        63, 6, 158, 97, 198, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    std::fs::write(&file, bytes).unwrap();
    file.to_string_lossy().replace('\\', "/")
}

#[test]
fn explicit_maps_use_neutral_factors_linear_data_and_gltf_normals() {
    let p = map_png("roundtrip");
    let mut s = eval(&format!(
        r#"
       a = box(2,0.1,1) | mat("printed",base_color_map="{p}",emission_map="{p}",orm_map="{p}",normal_map="{p}",
           alpha_map="{p}",alpha_cutoff=0.4,normal_scale=0.6,ao_strength=0.75,wrap="repeat",project="flat")
    "#
    ));
    let material = &s.scene.materials[&s.scene.objects["a"].material_id];
    assert_eq!(material.base_color, [1.0; 3]);
    assert_eq!(material.emission, [1.0; 3]);
    assert_eq!(
        (material.roughness, material.metallic, material.emission_strength),
        (1., 1., 1.)
    );
    let maps = material.maps.as_ref().unwrap();
    assert!(maps.base_color.as_ref().unwrap().srgb && maps.emissive.as_ref().unwrap().srgb);
    assert_eq!(maps.ao, maps.roughness);
    assert_eq!(maps.ao, maps.metallic);
    assert!(!maps.roughness.as_ref().unwrap().srgb && !maps.normal.as_ref().unwrap().srgb);
    assert!(!maps.transparent && !maps.alpha.as_ref().unwrap().srgb);
    assert_eq!(maps.normal_scale, [0.6, -0.6]);
    assert!(maps.ao_indirect_only && maps.ao_strength == 0.75);
    let glb = neoblender_export::export_glb_bytes(&s.scene).unwrap();
    let asset = neoblender_export::import_gltf_asset_bytes(&glb, None).unwrap();
    assert!(asset.warnings.is_empty(), "{:?}", asset.warnings);
    let imported = &asset.materials[asset.parts[0].material.unwrap()];
    let im = imported.maps.as_ref().unwrap();
    assert_eq!(im.normal_scale, maps.normal_scale);
    assert_eq!(im.ao_strength, maps.ao_strength);
    assert_eq!(im.alpha_test, 0.4);
    assert_eq!(im.base_color.as_ref().unwrap().wrap_s, 1000);
    assert_eq!(im.emissive.as_ref().unwrap().path, im.metallic.as_ref().unwrap().path);
    assert!(neoblender_export::glb::packed_texture_issues(material, imported).is_empty());
    s.eval_script(r#"restyle("a",normal_scale=0.2,alpha_mode="blend")"#, false)
        .unwrap();
    let changed = s.scene.materials[&s.scene.objects["a"].material_id]
        .maps
        .as_ref()
        .unwrap();
    assert!(changed.transparent && changed.alpha_test == 0.0);
    assert_eq!(changed.normal_scale, [0.2, -0.2]);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn map_factors_can_be_zero_and_appear_without_a_colour_image() {
    let p = map_png("scalar");
    let s = eval(&format!(
        r#"
        a=box(2,0.1,1)
        b=box(2,0.1,1) | mat("paint",roughness_map="{p}",metallic_map="{p}",metallic=0,roughness=0)
        c=box(2,0.1,1) | mat("ghost",normal_map="{p}",flip_y=true,alpha_map="{p}",emission_map="{p}",emission_strength=0)
    "#
    ));
    let mat = |id: &str| &s.scene.materials[&s.scene.objects[id].material_id];
    assert_ne!(s.scene.objects["a"].mesh_id, s.scene.objects["b"].mesh_id);
    assert_eq!(s.scene.objects["b"].mesh_id, s.scene.objects["c"].mesh_id);
    assert_eq!(
        (mat("b").metallic, mat("b").roughness, mat("c").emission_strength),
        (0., 0., 0.)
    );
    let maps = mat("c").maps.as_ref().unwrap();
    assert!(maps.transparent);
    assert_eq!(maps.normal_scale, [1., 1.]);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn truncated_textures_with_valid_signatures_do_not_commit_an_edit() {
    let path = map_png("truncated");
    let bytes = std::fs::read(&path).unwrap();
    let mut session = eval("a=cube(1)");
    let before = serde_json::to_value(&session.scene).unwrap();
    let edit = format!(r#"set_material(a,"paper",base_color_map="{path}")"#);
    for broken in [&bytes[..8], &bytes[..41], &[0xff, 0xd8, 0xff][..]] {
        std::fs::write(&path, broken).unwrap();
        let err = session.eval_script(&edit, false).unwrap_err();
        assert!(
            err.contains("base_color_map") && err.contains("decode") && err.contains(&path),
            "{err}"
        );
        assert_eq!(serde_json::to_value(&session.scene).unwrap(), before);
    }
    std::fs::write(&path, bytes).unwrap();
    session.eval_script(&edit, false).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn invalid_map_edits_roll_back_and_a_path_is_rechecked_between_calls() {
    let p = map_png("bad");
    let mut s = eval(&format!("a=cube(1)|mat(\"finish\",base_color_map=\"{p}\")"));
    let saved = serde_json::to_value(&s.scene).unwrap();
    for arg in [
        "orm_map=@,roughness_map=@",
        "image=@,base_color_map=@",
        "base_color_map=@,alpha_mode=\"oops\"",
        "metal_map=@",
        "normal_scale=1",
        "normal_map=@,normal_scale=-1",
        "ao_map=@,ao_strength=1.5",
        "roughness_map=@,wrap=\"outside\"",
        "alpha_map=@,alpha_cutoff=0",
        "alpha_map=@,alpha_mode=\"opaque\"",
        "alpha_map=@,alpha_mode=\"blend\",alpha_cutoff=0.2",
    ] {
        let edit = format!(r#"set_material(a,"gold",{})"#, arg.replace('@', &format!("\"{p}\"")));
        assert!(s.eval_script(&edit, false).is_err(), "accepted {arg}");
        assert_eq!(serde_json::to_value(&s.scene).unwrap(), saved);
    }
    std::fs::write(&p, b"corrupt").unwrap();
    let err = s
        .eval_script(&format!("set_material(a,normal_map=\"{p}\")"), false)
        .unwrap_err();
    assert!(err.contains("normal_map"), "{err}");
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), saved);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn batched_projections_keep_the_last_owner_and_retire_the_original_recipe() {
    let dir = std::env::temp_dir().join(format!("nb-img-shared-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let art = svg(&dir, "art.svg");
    let mut s = eval("anchor=empty()");
    let before = serde_json::to_value(&s.scene).unwrap();
    let script = format!(
        r#"
        a=box(2,0.05,3)
        b=box(2,0.05,3)
        c=box(2,0.05,3)
        d=box(2,0.05,3)
        set_material(a,"paper",image="{art}",project="flat")
        set_material(b,"paper",image="{art}",project="flat")
        delete(c)
        set_material(d,"paper",image="{art}",project="flat")
        plain=box(2,0.05,3)
        other=box(2,0.05,3)
    "#
    );
    assert!(s.eval_script_checked(&script, false, |_| Err("reject".into())).is_err());
    assert_eq!(before, serde_json::to_value(&s.scene).unwrap());
    s.eval_script(&script, false).unwrap();
    let key = |id: &str| s.scene.objects[id].mesh_id.clone();
    assert_eq!(key("d"), "mesh_a");
    assert_ne!(key("a"), key("d"));
    assert_ne!(key("b"), key("d"));
    assert_eq!(key("plain"), key("other"));
    let projected = &s.scene.meshes[&key("a")].uvs;
    assert_eq!(projected, &s.scene.meshes[&key("b")].uvs);
    assert_eq!(projected, &s.scene.meshes[&key("d")].uvs);
    assert_ne!(projected, &s.scene.meshes[&key("plain")].uvs);
    std::fs::remove_dir_all(dir).ok();
}
