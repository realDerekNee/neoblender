//! Native procedural materials and the coordinates used to evaluate them.
use neoblender_dsl::SceneSession;
use neoblender_export::{export_glb_bytes, gltf_import::import_gltf_asset_bytes};
use neoblender_ir::{Mat4, ProceduralTex, Scene, TriMesh, Vec3};

fn eval(code: &str) -> Scene {
    let mut session = SceneSession::new();
    session.eval_script(code, true).unwrap();
    session.scene
}

fn bounds(mesh: &TriMesh) -> (Vec3, Vec3) {
    let frame = mesh.texture_space().copied().unwrap_or(Mat4::IDENTITY);
    let point = |p| frame.transform_point(Vec3::from_array(p));
    let first = point(mesh.positions[0]);
    mesh.positions.iter().fold((first, first), |(min, max), &p| {
        let v = point(p);
        (min.min(v), max.max(v))
    })
}

fn reload(scene: &Scene, key: &str) -> Scene {
    let path = std::env::temp_dir().join(format!("nb-{key}-{}.glb", std::process::id()));
    std::fs::write(&path, export_glb_bytes(scene).unwrap()).unwrap();
    let code = format!(
        r#"units("m")
asset=load({}) | move(0.4,0.3,0.2) | rot(11,12,13)"#,
        serde_json::to_string(&path).unwrap()
    );
    let next = eval(&code);
    std::fs::remove_file(path).unwrap();
    next
}

#[test]
fn texture_coordinates_survive_units_pivot_instances_and_two_exports() {
    let src = eval(
        r#"units("mm")
_proto=box(75, 40, 200) | mat("chrome", tex="wood", scale=.052, color2=#a4125c, bump=.37, anisotropy=.46)
inst(_proto,at=[(0,0,0),(110,0,15),(250,20,0)],rot=[(13,15,-17),(15,0,0),(0,-7,25)],scale=[(1,1,1),(0.8,1.1,1.12),(.85,1,.8)])
plate=box(500,200,2)|mat("gold")"#,
    );
    let sample = src
        .objects
        .values()
        .find(|o| {
            o.visible
                && matches!(
                    src.materials[&o.material_id].procedural,
                    ProceduralTex::WoodGrain { .. }
                )
        })
        .unwrap();
    let expected = bounds(&src.meshes[&sample.mesh_id]);
    let recipe = &src.materials[&sample.material_id];
    let mid = reload(&src, "coords-1");
    let result = reload(&mid, "coords-2");
    for loaded in [mid, result] {
        let mut got = [0, 0];
        for obj in loaded.objects.values().filter(|o| o.visible) {
            let mesh = &loaded.meshes[&obj.mesh_id];
            let m = &loaded.materials[&obj.material_id];
            if matches!(m.procedural, ProceduralTex::None) {
                assert!(mesh.texture_space().is_none());
                got[0] += 1;
                continue;
            }
            assert_eq!(m.procedural, recipe.procedural);
            assert_eq!(m.anisotropic, 0.46);
            assert_eq!(m.bump_strength, Some(0.37));
            assert!(mesh.texture_space().is_some());
            let b = bounds(mesh);
            assert!(
                (b.0 - expected.0).length() < 1e-3 && (b.1 - expected.1).length() < 1e-3,
                "{b:?} vs {expected:?}"
            );
            got[1] += 1;
        }
        assert_eq!(got, [1, 3]);
    }
}

#[test]
fn large_assemblies_keep_one_texture_frame_per_instance() {
    let at = (0..72).map(|n| format!("({n},0,0)")).collect::<Vec<_>>().join(",");
    let source = eval(&format!(
        r#"_x=box(.5,.5,1) | mat("studio_clay",tex="marble")
inst(_x,at=[{at}])"#
    ));
    let bytes = export_glb_bytes(&source).unwrap();
    let asset = import_gltf_asset_bytes(&bytes, None).unwrap();
    let (mesh, ids, slots) = asset.merged_by_material();
    assert_eq!(slots.len(), 72);
    assert!(slots.iter().all(|s| *s == Some(0)));
    let parts = mesh.split_by_part(&ids, slots.len());
    for part in &parts {
        assert!(part.texture_space().is_some());
        assert_eq!(bounds(part), bounds(&parts[0]));
    }
    let scene = reload(&source, "many-frames");
    assert_eq!(
        scene
            .objects
            .values()
            .filter(|o| o.visible && scene.meshes[&o.mesh_id].texture_space().is_some())
            .count(),
        72
    );
}

#[test]
fn ordinary_mesh_json_stays_backward_compatible() {
    let mesh = TriMesh::default();
    let json = serde_json::to_value(&mesh).unwrap();
    assert!(json.get("texture_spaces").is_none());
    let loaded: TriMesh = serde_json::from_value(json).unwrap();
    assert!(loaded.texture_space().is_none());
}
