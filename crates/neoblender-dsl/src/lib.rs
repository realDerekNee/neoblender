//! Declarative pipe-based 3D modeling, material, animation, and constraint DSL (`neoblender-dsl`).
//!
//! Implements the lexer, parser, AST, and transactional `SceneSession` evaluator with O(1)
//! snapshot/rollback support and nearest-match error diagnostics.

pub mod ast;
mod editable;
pub mod eval;
pub mod lexer;
pub mod parser;

pub use eval::SceneSession;
pub use parser::parse;

/// Require a nonempty, successful set of scene checks before committing an edit or writing a file.
pub fn require_expect(report: Option<&neoblender_ir::ExpectReport>) -> Result<(), String> {
    match report {
        Some(r) if r.all_passed() => Ok(()),
        Some(r) => Err(r.to_compact_text()),
        None => Err("EXPECT: no expect(...) checks declared".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_kernel::{analyze_scene_lint, evaluate_frame};

    #[test]
    fn blender_word_aliases_preserve_scene_geometry_and_materials() {
        let mut old = SceneSession::new();
        let mut new = SceneSession::new();
        old.eval_script("a = box(1,1,1) | shell(0.05, open=\"top\") | mat(\"clear_glass\", color=#eef8ff, transmission=0.7, clearcoat=0.3)",true).unwrap();
        new.eval_script("a = box(1,1,1) | solidify(0.05, open=\"top\") | material(\"clear_glass\", base_color=#eef8ff, transmission_weight=0.7, coat_weight=0.3)",true).unwrap();
        assert_eq!(
            serde_json::to_value(&old.scene).unwrap(),
            serde_json::to_value(&new.scene).unwrap()
        );
    }

    #[test]
    fn look_presets_overrides_and_errors() {
        let look = |src: &str| {
            let mut s = SceneSession::new();
            s.eval_script(src, true).map(|_| s.scene.environment.look)
        };
        let subtle = neoblender_ir::LookSettings::preset("subtle").unwrap();
        assert_eq!(look("look()").unwrap(), Some(subtle));
        let c = look("look(\"cinema\", grain=0.1)").unwrap().unwrap();
        assert_eq!(c.grain, 0.1);
        assert_eq!(
            c.halation,
            neoblender_ir::LookSettings::preset("cinema").unwrap().halation
        );
        assert_eq!(look("look(\"cinema\")\nlook(\"none\")").unwrap(), None);
        // env() and look() are independent, in either order.
        assert_eq!(look("look()\nenv(\"overcast\")").unwrap(), Some(subtle));
        assert!(look("look(\"cinma\")").unwrap_err().contains("did you mean 'cinema'"));
        assert!(look("look(grain=2)").unwrap_err().contains("out of range"));
        assert!(look("look(grian=0.2)").unwrap_err().contains("did you mean 'grain'"));
        // No look: nothing in the scene file.
        let mut s = SceneSession::new();
        s.eval_script("b = box(1, 1, 1)", true).unwrap();
        assert!(!serde_json::to_string(&s.scene).unwrap().contains("\"look\""));
    }

    #[test]
    fn unknown_material_preset_is_an_error_with_a_suggestion() {
        let mut s = SceneSession::new();
        let e = s.eval_script("a = box(1,1,1) | mat(\"gld\")", true).unwrap_err();
        assert!(
            e.contains("unknown material preset 'gld' (did you mean 'gold'?)"),
            "{e}"
        );
        // Presets, aliases, custom materials and materials already in the scene still work.
        s.eval_script("a = box(1,1,1) | mat(\"Gold\")\nb = cube(1) | mat(\"steel\")", true)
            .unwrap();
        s.eval_script("c = cube(1) | mat(\"my_red\", base_color=#ff0000)", false)
            .unwrap();
        s.eval_script("d = cube(1) | mat(\"gold\")", false).unwrap();
    }

    #[test]
    fn failing_eval_leaves_the_session_unchanged() {
        let scene = |s: &SceneSession| serde_json::to_value(&s.scene).unwrap();
        let mut s = SceneSession::new();
        s.eval_script("a = box(1,1,1)", true).unwrap();
        let before = scene(&s);
        // The first statement would add `b`; the second fails, so neither is applied.
        assert!(s
            .eval_script("b = sphere(0.5) | move(2,0,0)\nc = nosuch(1)", false)
            .is_err());
        assert_eq!(scene(&s), before);
        assert!(
            s.eval_script("d = b | move(1,0,0)", false).is_err(),
            "b must not exist after the rollback"
        );
        // A failing reset keeps the old scene as well.
        assert!(s.eval_script("x = box(2,2,2)\ny = nosuch(1)", true).is_err());
        assert_eq!(scene(&s), before);
        // Named snapshots restore everything, and survive the restore.
        s.snapshot("one");
        s.eval_script("e = cube(1) | move(0,3,0)", false).unwrap();
        assert_ne!(scene(&s), before);
        s.rollback("one").unwrap();
        assert_eq!(scene(&s), before);
        assert_eq!(s.list_snapshots(), vec!["one".to_string()]);
        // Variables come back with the scene: `e` is gone, `a` still resolves.
        assert!(s.eval_script("f = e | move(1,0,0)", false).is_err());
        s.eval_script("g = a | move(0,0,2)", false).unwrap();
    }

    #[test]
    fn eval_all_showcase_scripts_cleanly() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        for name in [
            "01_precision_flange.nb",
            "02_studio_product_turntable.nb",
            "03_robot_arm_ik.nb",
            "04_architectural_pavilion.nb",
        ] {
            let src = std::fs::read_to_string(dir.join(name)).expect(name);
            let mut session = SceneSession::new();
            let (summary, _) = session
                .eval_script(&src, true)
                .unwrap_or_else(|e| panic!("{}: {}", name, e));
            assert!(summary.object_count >= 4, "{}: expected >=4 objs", name);
            assert!(summary.total_tris > 100, "{}: expected >100 tris", name);
            let lint = analyze_scene_lint(&session.scene, true, 16.0 / 9.0);
            for p in &lint.parts {
                assert!(
                    p.stats.watertight,
                    "{} part '{}' not watertight: {:?}",
                    name, p.id, p.stats
                );
                assert_eq!(p.stats.non_manifold_edges, 0, "{} part '{}' non-manifold", name, p.id);
            }
        }
    }

    #[test]
    fn lint_warns_about_visible_boolean_tools_only() {
        let helpers = |src: &str| -> Vec<String> {
            let mut s = SceneSession::new();
            s.eval_script(src, true).unwrap();
            s.lint(false, 16.0 / 9.0)
                .warnings
                .into_iter()
                .filter(|w| w.starts_with("HELPER["))
                .collect()
        };
        let named = helpers(
            "p = box(1,1,0.1) | ground()\nh = cyl(0.1, 0.3)\np = p | cut(h)\nt = box(0.1,0.1,0.1)\np = p | merge(t)",
        );
        assert_eq!(named.len(), 2, "{named:?}");
        assert!(
            named[0].starts_with("HELPER[h]: cut()") && named[1].starts_with("HELPER[t]: merge()"),
            "{named:?}"
        );
        assert!(helpers("p = box(1,1,0.1) | cut(cyl(0.1, 0.3), at=[(0.2,0,0)])").is_empty());
        assert!(helpers("p = box(1,1,0.1)\n_h = cyl(0.1, 0.3)\np = p | cut(_h)").is_empty());
        assert!(helpers("p = box(1,1,0.1)\nh = cyl(0.1, 0.3)\np = p | cut(h)\nhide(h)").is_empty());
        assert!(helpers("p = box(1,1,0.1)\nh = cyl(0.1, 0.3)\np = p | cut(h)\ndelete(h)").is_empty());
        // The base of a consuming pipe assigned to a new name, while it still overlaps the result.
        let base = helpers("bar = box(1,0.3,0.2)\n_post = cyl(0.1,0.4) | move(0.4,0,0.3)\npiece = bar | merge(_post)");
        assert_eq!(base.len(), 1, "{base:?}");
        assert!(
            base[0].starts_with("HELPER[bar]: still visible after merge() into piece"),
            "{base:?}"
        );
        assert!(
            helpers("t = box(0.1,0.1,0.1) | move(0.5,0,0)\nteeth = t | array_radial(4)")[0].starts_with("HELPER[t]")
        );
        // Deliberate copies: moved away, plain transforms, or a hidden result.
        assert!(helpers("a = box(1,1,1)\nb = a | cut(cyl(0.1,2)) | move(3,0,0)").is_empty());
        assert!(helpers("a = box(1,1,1)\nb = a | move(0.2,0,0)").is_empty());
        assert!(helpers("a = box(1,1,1)\n_b = a | merge(box(0.2,0.2,2))").is_empty());
    }

    #[test]
    fn bare_mesh_statements_become_objects_or_explain() {
        let mut s = SceneSession::new();
        let (sum, _) = s
            .eval_script("cube(0.5) | ground()\ncube(0.2) | move(1,0,0)\nbox(1,1,1)", true)
            .unwrap();
        assert_eq!(sum.object_count, 3);
        for id in ["cube", "cube_2", "box"] {
            assert!(s.scene.objects.contains_key(id), "missing {id}");
        }
        let err = s
            .eval_script("plate = box(1,1,0.1)\nplate | cut(cyl(0.1, 1))", true)
            .unwrap_err();
        assert!(err.starts_with("L2:") && err.contains("plate = plate | ..."), "{err}");
    }

    #[test]
    fn lint_flags_a_thin_part_piercing_a_slab() {
        // No triangle centroid of either part lies inside the other one.
        let mut s = SceneSession::new();
        s.eval_script(
            "top = box(1.2, 0.8, 0.05) | move(0, 0, 0.725)\nleg = box(0.06, 0.06, 0.7) | move(0.5, 0.3, 0.7)",
            true,
        )
        .unwrap();
        let text = s.lint(false, 16.0 / 9.0).to_compact_text();
        assert!(text.contains("INTERSECT[leg <-> top]"), "{text}");
        // Resting on / touching is not an intersection.
        s.eval_script(
            "top = box(1.2, 0.8, 0.05) | move(0, 0, 0.725)\nleg = box(0.06, 0.06, 0.7) | move(0.5, 0.3, 0.35)",
            true,
        )
        .unwrap();
        assert!(!s.lint(false, 16.0 / 9.0).to_compact_text().contains("INTERSECT"));
    }

    #[test]
    fn camera_targets_accept_objects_and_meshes() {
        let mut s = SceneSession::new();
        s.eval_script(
            "c = cube(0.5) | ground()\n_p = sphere(0.01) | move(0,0,1)\ncam(\"a\", pos=(4,0,1), target=c)\n\
             orbit_cam(\"a\", target=_p, 0..24)\nlight_area(\"k\", pos=(2,2,3), target=c)",
            true,
        )
        .unwrap();
        let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
        assert!(near(
            s.scene.cameras.iter().find(|c| c.id == "a").unwrap().target,
            [0.0, 0.0, 0.25]
        ));
        let t = s
            .scene
            .animations
            .iter()
            .find(|t| t.channel == neoblender_ir::AnimChannel::CameraTarget)
            .unwrap();
        assert!(near(t.keyframes[0].value, [0.0, 0.0, 1.0]));
        assert!(
            matches!(s.scene.lights[0].kind, neoblender_ir::LightKind::Area { target, .. } if near(target, [0.0, 0.0, 0.25]))
        );
    }

    #[test]
    fn transactional_snapshot_rollback_and_delta_observe() {
        let mut s = SceneSession::new();
        let (sum1, _) = s
            .eval_script(r#"a = box(1,1,1) | ground() | mat("gold")"#, true)
            .unwrap();
        assert_eq!(sum1.object_count, 1);
        s.snapshot("v1");

        let (sum2, diff2) = s
            .eval_script(r#"b = sphere(0.5) | on(a) | mat("clear_glass")"#, false)
            .unwrap();
        assert_eq!(sum2.object_count, 2);
        assert_eq!(diff2.added, vec!["b".to_string()]);
        assert_eq!(diff2.unchanged_count, 1);

        s.rollback("v1").unwrap();
        let (sum3, _) = s.observe_delta();
        assert_eq!(sum3.object_count, 1);
    }

    #[test]
    fn error_scent_suggests_nearest_operator() {
        let mut s = SceneSession::new();
        let err = s.eval_script("a = box(1,1,1) | bevl(0.1)", true).unwrap_err();
        assert!(err.contains("bevel"), "expected suggestion for 'bevel', got: {}", err);
    }

    /// `ik(..., chain=N)` (an05): the base bone stays upright with chain=2; `chain` belongs to the tip's whole IK
    /// track, so a later ik() without it keeps the value; bad values are errors.
    #[test]
    fn ik_chain_argument() {
        let rig = r#"timeline(fps=30, frames=60)
rig("arm") {
  bone("base", head=(0, 0, 0), tail=(0, 0, 0.4))
  bone("upper", parent="base", tail=(0, 0, 1.2))
  bone("forearm", parent="upper", tail=(0, 0.7, 1.2))
}
"#;
        let base_tilt = |src: &str, frame: f64| {
            let mut s = SceneSession::new();
            s.eval_script(&format!("{rig}{src}"), true).unwrap();
            let ev = evaluate_frame(&s.scene, frame);
            let (_, h, t) = ev.bone_world[&("arm".into(), "base".into())];
            let d = neoblender_ir::Vec3::from_array(t) - neoblender_ir::Vec3::from_array(h);
            (d.x * d.x + d.y * d.y).sqrt()
        };
        let reach = r#"ik("arm", tip="forearm", 0..40, from=(0, 0.7, 1.2), to=(0.5, 0.5, 0.6), ease="linear""#;
        assert!(
            base_tilt(&format!("{reach})"), 40.0) > 0.01,
            "default chain=0 moves the base"
        );
        assert!(base_tilt(&format!("{reach}, chain=2)"), 40.0) < 1e-12);
        let two_legs = format!(
            "{reach}, chain=2)\nik(\"arm\", tip=\"forearm\", 40..60, from=(0.5, 0.5, 0.6), to=(-0.4, 0.5, 0.8))"
        );
        assert!(base_tilt(&two_legs, 50.0) < 1e-12, "second ik() keeps chain=2");
        let mut s = SceneSession::new();
        let err = s.eval_script(&format!("{rig}{reach}, chain=-1)"), true).unwrap_err();
        assert!(err.contains("chain"), "{err}");
    }

    #[test]
    fn robot_arm_ik_evaluates_along_timeline() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/03_robot_arm_ik.nb"),
        )
        .unwrap();
        let mut s = SceneSession::new();
        s.eval_script(&src, true).unwrap();
        let f0 = evaluate_frame(&s.scene, 0.0);
        let f30 = evaluate_frame(&s.scene, 30.0);
        let (_, _, tip0) = f0.bone_world[&("robot_arm".into(), "forearm".into())];
        let (_, _, tip30) = f30.bone_world[&("robot_arm".into(), "forearm".into())];
        let d0 = (neoblender_ir::Vec3::from_array(tip0) - neoblender_ir::Vec3::new(0.0, 0.65, 1.25)).length();
        let d30 = (neoblender_ir::Vec3::from_array(tip30) - neoblender_ir::Vec3::new(0.55, 0.65, 0.42)).length();
        assert!(d0 < 1e-2, "f0 tip err={}", d0);
        assert!(d30 < 1e-2, "f30 tip err={}", d30);
    }

    #[test]
    fn unknown_env_preset_is_an_error_with_a_hint() {
        let mut s = SceneSession::new();
        let e = s.eval_script("env(\"studo_softbox\")", true).unwrap_err();
        assert!(
            e.contains("unknown env preset 'studo_softbox'") && e.contains("studio_softbox"),
            "{e}"
        );
        for name in ["studio", "Overcast", "golden", "neon", "dark", "solid", "night_neon"] {
            s.eval_script(&format!("env(\"{name}\")"), true).unwrap();
        }
        s.eval_script("env(\"sunset\", strength=0.5)", true).unwrap();
        assert_eq!(s.scene.environment.preset, neoblender_ir::EnvPreset::Sunset);
        assert!(s.eval_script("env(preset=\"moonlight\")", true).is_err());
    }

    /// A `.gltf` + `.bin` with one mesh of two primitives (materials "paint", textured with a JPEG, and "glass").
    fn write_two_material_gltf(dir: &std::path::Path) -> std::path::PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../neoblender-export/testdata/solid_8x8.jpg"
            ),
            dir.join("paint.jpg"),
        )
        .unwrap();
        let mut bin: Vec<u8> = Vec::new();
        let mut views = Vec::new();
        let mut push = |bytes: Vec<u8>, bin: &mut Vec<u8>| {
            views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
            bin.extend_from_slice(&bytes);
            views.len() - 1
        };
        let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut acc = Vec::new();
        for x0 in [0.0f32, 1.0] {
            let p = push(f(&[x0, 0., 0., x0 + 1., 0., 0., x0 + 1., 1., 0., x0, 1., 0.]), &mut bin);
            let n = push(f(&[0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1.]), &mut bin);
            let t = push(f(&[0., 1., 1., 1., 1., 0., 0., 0.]), &mut bin);
            let i = push(
                [0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect(),
                &mut bin,
            );
            for (bv, ct, ty, n) in [
                (p, 5126, "VEC3", 4),
                (n, 5126, "VEC3", 4),
                (t, 5126, "VEC2", 4),
                (i, 5123, "SCALAR", 6),
            ] {
                acc.push(serde_json::json!({"bufferView": bv, "componentType": ct, "type": ty, "count": n}));
            }
        }
        std::fs::write(dir.join("car.bin"), &bin).unwrap();
        let prim = |k: usize, mat: usize| {
            serde_json::json!({"attributes": {"POSITION": 4 * k, "NORMAL": 4 * k + 1, "TEXCOORD_0": 4 * k + 2},
                "indices": 4 * k + 3, "material": mat})
        };
        let gltf = serde_json::json!({
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"name": "body", "primitives": [prim(0, 0), prim(1, 1)]}],
            "materials": [
                {"name": "paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.5}},
                {"name": "glass", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.3, 0.4, 0.5]}, "alphaMode": "BLEND"}
            ],
            "textures": [{"source": 0}],
            "images": [{"uri": "paint.jpg"}],
            "accessors": acc,
            "bufferViews": views,
            "buffers": [{"byteLength": bin.len(), "uri": "car.bin"}]
        });
        let path = dir.join("car.gltf");
        std::fs::write(&path, serde_json::to_vec(&gltf).unwrap()).unwrap();
        path
    }

    #[test]
    fn copy_modifiers_keep_imported_layers_materials_and_triangle_assignments() {
        let dir = std::env::temp_dir().join(format!("nb_dsl_copies_{}", std::process::id()));
        let path = write_two_material_gltf(&dir);
        let mut gltf: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        for prim in gltf["meshes"][0]["primitives"].as_array_mut().unwrap() {
            prim["attributes"]["TEXCOORD_1"] = prim["attributes"]["TEXCOORD_0"].clone();
        }
        gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 1.into();
        std::fs::write(&path, serde_json::to_vec(&gltf).unwrap()).unwrap();
        let p = path.to_string_lossy().replace('\\', "/");
        let mut s = SceneSession::new();
        for (op, n) in [
            ("array(1)", 1),
            ("array_linear(3)", 3),
            ("mirror(merge=false)", 1),
            ("array_radial(6)", 6),
            ("mirror() | array(3) | radial(4)", 24),
        ] {
            for expr in [
                format!(r#"car=load("{p}") | {op}"#),
                format!("car=load(\"{p}\")\ncar=car | {op}"),
            ] {
                s.eval_script(&expr, true).unwrap();
                assert!(s.warnings().is_empty(), "{expr}: {:?}", s.warnings());
                assert_eq!(s.scene.objects.len(), 2);
                for (id, mat) in [("car", "car/paint"), ("car_body_glass", "car/glass")] {
                    let obj = &s.scene.objects[id];
                    assert_eq!(obj.material_id, mat);
                    let mesh = &s.scene.meshes[&obj.mesh_id];
                    assert_eq!(mesh.indices.len(), 2 * n);
                    assert_eq!(mesh.positions.len(), 4 * n);
                    assert!(mesh.source_normals);
                    assert_eq!(mesh.extra_uvs, mesh.uvs);
                }
            }
        }
        s.eval_script(&format!(r#"car=load("{p}") | array(3) | mat("gold")"#), true)
            .unwrap();
        assert_eq!(s.scene.objects.len(), 1);
        assert_eq!(s.scene.objects["car"].material_id, "gold");
    }

    #[test]
    fn disappearing_subparts_release_only_their_own_bindings() {
        let dir = std::env::temp_dir().join(format!("nb_dsl_lifetime_{}", std::process::id()));
        let p = write_two_material_gltf(&dir).to_string_lossy().replace('\\', "/");
        let mut s = SceneSession::new();
        s.eval_script(
            &format!(
                r#"
            _proto = load("{p}")
            inst(_proto, names=["a","b"], at=[(0,0,0),(3,0,0)])
            rays(a,shadow=false)
            turntable(a,0..10)
            turntable(a_body_glass,0..10)
            copy_loc(b,a_body_glass)
            restyle("a_body_glass",roughness=0.1)
        "#
            ),
            true,
        )
        .unwrap();
        s.eval_script("a = _proto", false).unwrap();
        assert_eq!(s.scene.animations.len(), 2);
        assert_eq!(s.scene.ray_visibility.len(), 2);
        assert_eq!(s.scene.meshes.len(), 4);
        s.snapshot("parts");
        s.eval_script("a = cube(1)", false).unwrap();
        assert_eq!(s.scene.animations.len(), 1);
        assert_eq!(s.scene.animations[0].target_id, "a");
        assert!(s.scene.constraints.is_empty());
        assert_eq!(s.scene.meshes.len(), 3);
        assert_eq!(s.scene.ray_visibility.len(), 1);
        assert!(s.scene.ray_visibility.contains_key("a"));
        s.rollback("parts").unwrap();
        s.eval_script("delete(a)", false).unwrap();
        assert!(s.scene.animations.is_empty());
        assert!(s.scene.constraints.is_empty());
        assert!(s.scene.ray_visibility.is_empty());
        assert_eq!(s.scene.meshes.len(), 2);
        assert!(s.scene.objects.contains_key("b_body_glass"));
        assert!(!s.scene.objects.contains_key("a_body_glass"));
        s.eval_script("delete(b)", false).unwrap();
        assert!(s.scene.meshes.is_empty());
    }

    #[test]
    fn instanced_assemblies_share_meshes_but_detach_per_edit() {
        let dir = std::env::temp_dir().join(format!("nb_dsl_assembly_{}", std::process::id()));
        let p = write_two_material_gltf(&dir).to_string_lossy().replace('\\', "/");
        let mut s = SceneSession::new();
        let src = format!(
            r#"
            _proto=load("{p}") | tag("vehicle") | collection("cars")
            inst(_proto, names=["a","a_body_glass","b"], at=[(0,0,0),(3,0,0),(6,0,0)],
                rot=[(0,0,90)], scale=[(2,1,1)], pivot="center")
        "#
        );
        let (summary, _) = s.eval_script(&src, true).unwrap();
        assert_eq!((summary.object_count, summary.unique_meshes), (6, 2));
        assert!(s.warnings().is_empty());
        for (owner, child) in [
            ("a", "a_body_glass_2"),
            ("a_body_glass", "a_body_glass_body_glass"),
            ("b", "b_body_glass"),
        ] {
            let root = &s.scene.objects[owner];
            let part = &s.scene.objects[child];
            assert_eq!(root.mesh_id, s.scene.objects["b"].mesh_id);
            assert_eq!(part.mesh_id, s.scene.objects["b_body_glass"].mesh_id);
            assert_eq!(part.parent.as_deref(), Some(owner));
            assert_eq!(part.material_id, "car/glass");
            assert_eq!(root.material_id, "car/paint");
            assert_eq!(part.collection, "cars");
            assert!(part.tags.contains(&format!("part_of:{owner}")));
            assert!(part.tags.contains(&"vehicle".to_string()));
            assert_eq!(part.transform.translation, [0.; 3]);
            assert_eq!(s.scene.object_world(child).cols, s.scene.object_world(owner).cols);
        }
        let frame = evaluate_frame(&s.scene, 0.);
        let glass = frame.object_aabb["a_body_glass_2"];
        assert!((glass.min.y - 0.).abs() < 1e-9 && (glass.max.y - 2.).abs() < 1e-9);
        s.snapshot("cars");
        let (_, diff) = s.eval_script("b=b | mirror()\nhide(a)", false).unwrap();
        assert!(diff.removed.contains(&"a_body_glass_2".to_string()));
        assert!(!s.scene.objects["a_body_glass_2"].visible);
        assert!(s.scene.objects["a_body_glass"].visible);
        for (car, n) in [("b", 4), ("b_body_glass", 4), ("a", 2), ("a_body_glass_2", 2)] {
            assert_eq!(s.scene.meshes[&s.scene.objects[car].mesh_id].indices.len(), n);
        }
        s.rollback("cars").unwrap();
        s.eval_script("delete(a)", false).unwrap();
        assert_eq!(s.scene.objects.len(), 4);
        assert!(!s.scene.objects.contains_key("a_body_glass_2"));
        s.eval_script(r#"instance(proto=b, at=(0,0,0), mat="gold", prefix="paint")"#, false)
            .unwrap();
        assert_eq!(s.scene.objects.len(), 5);
        assert_eq!(s.scene.objects["paint_2_0"].material_id, "gold");
    }

    #[test]
    fn generated_instance_names_never_replace_earlier_objects_or_variables() {
        let mut s = SceneSession::new();
        for def in ["pin_1_1 = cube(1)", "pin_1_1 = 42"] {
            s.eval_script(def, true).unwrap();
            let error = s
                .eval_script(r#"inst(cube(2), at=[(1,0,0),(2,0,0)], prefix="pin")"#, false)
                .unwrap_err();
            assert!(error.contains("pin_1_1"), "{error}");
            assert!(!s.scene.objects.contains_key("pin_1_0"));
            s.eval_script("inst(cube(2), at=(0,0,0))", false).unwrap();
            assert!(s.scene.objects.contains_key("inst_1_0"));
        }
    }

    #[test]
    fn binding_a_multi_material_asset_preserves_both_parts_through_edits_and_glb() {
        let dir = std::env::temp_dir().join(format!("nb_dsl_rig_{}", std::process::id()));
        let path = write_two_material_gltf(&dir);
        let p = path.to_string_lossy().replace('\\', "/");
        for binding in [r#"skin("arm")"#, r#"attach("arm.pivot")"#] {
            let mut s = SceneSession::new();
            let src = format!(
                r#"rig("arm") {{
                bone("pivot",head=(0,0,0),tail=(0,0,1))
            }}
            car=load("{p}") | move(1,0,0) | {binding}
            pose("arm","pivot",0..10,to=(0,90,0),ease="linear")"#
            );
            s.eval_script(&src, true).unwrap();
            for edit in ["", "car = car | move(0.3, 0, 0)"] {
                if !edit.is_empty() {
                    s.eval_script(edit, false).unwrap();
                }
                assert!(s.warnings().is_empty(), "{:?}", s.warnings());
                let scene = &s.scene;
                assert_eq!(scene.objects.len(), 2);
                let ev = evaluate_frame(scene, 10.);
                let delta = ev.bone_world[&("arm".into(), "pivot".into())].0;
                for (id, mat) in [("car", "car/paint"), ("car_body_glass", "car/glass")] {
                    let obj = &scene.objects[id];
                    assert_eq!(obj.material_id, mat);
                    let mesh = &scene.meshes[&obj.mesh_id];
                    let world = neoblender_kernel::world_mesh(scene, &ev, id).unwrap();
                    assert_eq!(world.positions, mesh.transformed(&delta).positions);
                    assert_eq!(ev.object_aabb[id].min, world.aabb().min);
                }
                let glb = neoblender_export::export_glb_bytes(scene).unwrap();
                let end = 20 + u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
                let data: serde_json::Value = serde_json::from_slice(&glb[20..end]).unwrap();
                let meshes = data["meshes"].as_array().unwrap();
                assert_eq!(meshes.len(), 2);
                assert_ne!(
                    meshes[0]["primitives"][0]["material"],
                    meshes[1]["primitives"][0]["material"]
                );
                let smooth = binding.starts_with("skin");
                for m in meshes {
                    assert_eq!(m["primitives"][0]["attributes"]["WEIGHTS_0"].is_number(), smooth);
                }
                let skins = data["nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|n| n["skin"].is_number())
                    .count();
                assert_eq!(skins, if smooth { 2 } else { 0 });
            }
        }
    }

    #[test]
    fn load_keeps_gltf_materials_parts_and_mat_override() {
        let dir = std::env::temp_dir().join(format!("nb_dsl_load_{}", std::process::id()));
        let path = write_two_material_gltf(&dir);
        let p = path.to_string_lossy().replace('\\', "/");
        let mut s = SceneSession::new();
        s.eval_script(&format!("car = load(\"{p}\") | scale(2) | ground()"), true)
            .unwrap();
        let sc = &s.scene;
        assert_eq!(sc.objects.len(), 2, "{:?}", sc.objects.keys().collect::<Vec<_>>());
        let main = &sc.objects["car"];
        let child = &sc.objects["car_body_glass"];
        assert_eq!(main.material_id, "car/paint");
        assert_eq!(child.material_id, "car/glass");
        assert_eq!(child.parent.as_deref(), Some("car"));
        assert!(child.tags.iter().any(|t| t == "part_of:car"));
        let paint = &sc.materials["car/paint"];
        assert_eq!(paint.metallic, 0.5);
        assert!(paint
            .maps
            .as_ref()
            .unwrap()
            .base_color
            .as_ref()
            .unwrap()
            .path
            .ends_with("paint.jpg"));
        assert!((sc.materials["car/glass"].alpha - 0.5).abs() < 1e-6);
        assert!(sc.meshes[&main.mesh_id].source_normals);
        // Scaled x2 as one asset: the two parts span x in [0, 4] (pivot at the asset's bottom center).
        let bb = |id: &str| {
            let o = &sc.objects[id];
            let mut w = o.transform.to_mat4();
            if let Some(pid) = &o.parent {
                w = sc.objects[pid].transform.to_mat4().mul(&w);
            }
            sc.meshes[&o.mesh_id].aabb().transform(&w)
        };
        assert!((bb("car").min.x - 0.0).abs() < 1e-9 && (bb("car_body_glass").max.x - 4.0).abs() < 1e-9);
        assert!(s.warnings().is_empty(), "{:?}", s.warnings());

        // Re-assignment replaces the part children; hide() covers them.
        s.eval_script("car = car | move(1, 0, 0)\nhide(car)", false).unwrap();
        assert_eq!(s.scene.objects.len(), 2);
        assert!(s.scene.objects.values().all(|o| !o.visible));

        // An explicit material overrides every part: one object.
        s.eval_script(&format!("gold_car = load(\"{p}\") | mat(\"gold\")"), true)
            .unwrap();
        assert_eq!(s.scene.objects.len(), 1);
        assert_eq!(s.scene.objects["gold_car"].material_id, "gold");

        // Rebuilding the mesh leaves one material and says so.
        s.eval_script(&format!("soft = load(\"{p}\") | subsurf(1)"), true)
            .unwrap();
        assert_eq!(s.scene.objects.len(), 1);
        assert!(
            s.warnings().iter().any(|w| w.contains("subsurf()")),
            "{:?}",
            s.warnings()
        );

        // Errors: missing asset, unreadable / non-.hdr HDRI.
        assert!(s.eval_script("x = load(\"/nonexistent/a.glb\")", true).is_err());
        let e = s
            .eval_script("env(\"studio\", hdri=\"/nonexistent/sky.hdr\")", true)
            .unwrap_err();
        assert!(e.contains("cannot read"), "{e}");
        let e = s
            .eval_script(&format!("env(\"studio\", hdri=\"{p}\")"), true)
            .unwrap_err();
        assert!(e.contains("not a Radiance .hdr"), "{e}");
    }

    #[test]
    fn lint_tolerances_follow_units() {
        use neoblender_ir::ContactRelation;
        // The same assembly written in meters and in millimeters: a 1 mm gap is contact (within 2.5 mm), a 10 mm
        // gap is a near gap, and a part 10 mm above the ground floats. Lengths in the report are in meters.
        let lint = |unit: &str, k: f64| {
            let src = format!(
                "units(\"{unit}\")\na = box({s}, {s}, {s}) | ground()\nb = box({s}, {s}, {s}) | move({b}, 0, {h})\n\
                 c = box({s}, {s}, {s}) | move({c}, 0, {h})\nd = box({s}, {s}, {s}) | move(0, {d}, {f})",
                s = 0.1 * k,
                b = 0.101 * k,
                c = -0.11 * k,
                d = 0.5 * k,
                h = 0.05 * k,
                f = 0.06 * k,
            );
            let mut s = SceneSession::new();
            s.eval_script(&src, true).unwrap();
            analyze_scene_lint(&s.scene, false, 16.0 / 9.0)
        };
        for (unit, k) in [("m", 1.0), ("mm", 1000.0), ("cm", 100.0)] {
            let mut r = lint(unit, k);
            let rel = |x: &str, y: &str| {
                r.contacts
                    .iter()
                    .find(|c| (c.a == x && c.b == y) || (c.a == y && c.b == x))
                    .map(|c| c.relation.clone())
            };
            assert_eq!(
                rel("a", "b"),
                Some(ContactRelation::Contact),
                "{unit}: {:?}",
                r.contacts
            );
            match rel("a", "c") {
                Some(ContactRelation::NearGap { gap_m }) => assert!((gap_m - 0.01).abs() < 1e-9, "{unit}: {gap_m}"),
                other => panic!("{unit}: a-c {other:?}"),
            }
            let d = r.parts.iter().find(|p| p.id == "d").unwrap();
            assert!(
                (d.floating_gap_m.unwrap() - 0.01).abs() < 1e-9,
                "{unit}: {:?}",
                d.floating_gap_m
            );
            r.warnings.push("near gaps alone print nothing".into());
            let text = r.to_compact_text();
            let want = format!("NEAR_GAP[a <-> c]: gap={:.4}{unit}", 0.01 * k);
            assert!(text.contains(&want), "{unit}: {text}");
        }
        // Meter scenes keep their JSON as it was (no `units` field).
        assert!(!serde_json::to_string(&lint("m", 1.0)).unwrap().contains("\"units\""));
    }

    #[test]
    fn lint_frame_check_uses_vertices_not_box_corners() {
        // A wide drum just inside a 16:9 frame: the corners of its bounding box (nearer the camera than its rim)
        // project outside, the drum itself does not. The box beside it really is cut off at the right edge.
        let mut s = SceneSession::new();
        s.eval_script(
            "drum = cyl(1.6, 0.4, segs=48) | move(0, 0, 0.3)\ncam(\"c\", pos=(0, -5, 0.5), target=(0, 0, 0.5), lens=50)",
            true,
        )
        .unwrap();
        let f = analyze_scene_lint(&s.scene, false, 16.0 / 9.0).framing.unwrap();
        assert!(f.clipped_objects.is_empty() && f.behind_camera.is_empty(), "{f:?}");
        s.eval_script("crate = box(1, 1, 1) | move(2.2, 0, 0)", false).unwrap();
        let f = analyze_scene_lint(&s.scene, false, 16.0 / 9.0).framing.unwrap();
        assert_eq!(f.clipped_objects, vec!["crate".to_string()], "{f:?}");
    }

    #[test]
    fn a_scene_without_a_camera_is_framed_like_cam_frame_all() {
        let ev_of = |src: &str| {
            let mut s = SceneSession::new();
            s.eval_script(src, true).unwrap();
            let ev = evaluate_frame(&s.scene, 0.0);
            (ev.camera_pos, ev.camera_target, s)
        };
        let parts = "units(\"mm\")\nbase = box(120, 80, 20) | ground()\npin = cyl(6, 40) | move(30, 0, 40)\n";
        let (pos, target, s) = ev_of(parts);
        let (pos_all, target_all, _) = ev_of(&format!("{parts}cam(\"main\", frame=\"all\")"));
        assert_eq!((pos, target), (pos_all, target_all));
        // The old fixed default sat at (4, -4, 3) scene units: 4 mm away, inside the part.
        let f = analyze_scene_lint(&s.scene, false, 16.0 / 9.0).framing.unwrap();
        assert!(f.behind_camera.is_empty() && f.clipped_objects.is_empty(), "{f:?}");
        assert!(s.scene.cameras.is_empty(), "nothing is added to the scene itself");
    }

    #[test]
    fn lint_frames_for_the_output_aspect() {
        // Tall enough to leave a 16:9 frame at the top and bottom, but inside 4:3 (same horizontal field).
        let mut s = SceneSession::new();
        s.eval_script(
            "post = box(0.4, 0.4, 2.2) | move(0, 0, 0.5)\ncam(\"c\", pos=(0, -5, 0.5), target=(0, 0, 0.5), lens=50)",
            true,
        )
        .unwrap();
        let wide = s.lint(false, 1280.0 / 720.0);
        assert_eq!(wide.framing.as_ref().unwrap().clipped_objects, vec!["post".to_string()]);
        assert!(
            wide.to_compact_text().starts_with("FRAME[c, 16:9]:"),
            "{}",
            wide.to_compact_text()
        );
        let classic = s.lint(false, 800.0 / 600.0);
        assert!(classic.is_clean(), "{}", classic.to_compact_text());
        assert_eq!(classic.framing.unwrap().aspect, 800.0 / 600.0);
        for (a, label) in [
            (16.0 / 9.0, "16:9"),
            (4.0 / 3.0, "4:3"),
            (1.0, "1:1"),
            (1080.0 / 1920.0, "9:16"),
            (2.39, "43:18"),
        ] {
            assert_eq!(neoblender_ir::aspect_label(a), label);
        }
    }

    #[test]
    fn revolve_ring_profile_warns_it_is_capped_solid() {
        // A bezel-like cross-section whose ends sit on the inner wall: capped into a disc, so say so.
        let mut s = SceneSession::new();
        s.eval_script(
            "bezel = revolve(profile=[(0.0166,0.0225),(0.0194,0.0225),(0.0194,0.0241),(0.0189,0.0246),(0.0172,0.0246),(0.0166,0.0240)], segs=64)",
            true,
        )
        .unwrap();
        assert!(
            s.warnings()
                .iter()
                .any(|w| w.contains("revolve()") && w.contains("solid disc")),
            "{:?}",
            s.warnings()
        );

        // A can (a straight wall, capped on purpose) and a profile from the axis stay quiet.
        let mut s = SceneSession::new();
        s.eval_script("can = revolve(profile=[(0.02,0),(0.02,0.01)], segs=32)\nknob = revolve(profile=[(0,0),(0.01,0),(0.012,0.005),(0,0.006)], segs=32)", true)
            .unwrap();
        assert!(s.warnings().is_empty(), "{:?}", s.warnings());
    }
}
