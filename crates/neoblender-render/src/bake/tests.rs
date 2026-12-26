use super::*;
use neoblender_dsl::SceneSession;
use neoblender_ir::{Mat4, TriMesh, Vec3};

fn scene(src: &str) -> Scene {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    s.scene
}

#[test]
fn bake_is_opt_in_bounded_and_does_not_mutate_the_session() {
    let solid = scene("a=cube(1)");
    assert!(matches!(
        materials(Cow::Borrowed(&solid), 256).unwrap(),
        Cow::Borrowed(_)
    ));
    for bad in [0, 63, 2049, u32::MAX] {
        assert!(materials(Cow::Borrowed(&solid), bad)
            .unwrap_err()
            .contains("64 to 2048"));
    }
    let mut src = scene(
        r#"_p=box(.6,.5,1)|mat("oak",tex="wood")
inst(_p,at=[(-1,0,0),(0,0,0),(1,0,0)])
plate=box(.6,.5,1)|mat("gold")"#,
    );
    src.images.insert("nb-baked-1-base.png", 1, 1, vec![1; 4]).unwrap();
    let before = serde_json::to_vec(&src).unwrap();
    let baked = materials(Cow::Borrowed(&src), 128).unwrap();
    assert_eq!(serde_json::to_vec(&src).unwrap(), before);
    assert_eq!(baked.images.get("nb-baked-1-base.png").unwrap().rgba, vec![1; 4]);
    let mut pairs = HashSet::new();
    for o in baked.objects.values().filter(|o| o.visible && o.id != "plate") {
        let m = &baked.materials[&o.material_id];
        assert_eq!(m.procedural, ProceduralTex::None);
        let maps = m.maps.as_ref().unwrap();
        assert_eq!(maps.metallic, maps.roughness);
        assert!(maps.base_color.as_ref().unwrap().srgb);
        assert_eq!(maps.normal_scale[0], -maps.normal_scale[1]);
        assert_eq!(maps.images().map(|map| &map.path).collect::<HashSet<_>>().len(), 3);
        for map in maps.images() {
            assert_eq!(baked.images.get(&map.path).unwrap().width, 128);
        }
        pairs.insert((&o.mesh_id, &o.material_id));
    }
    assert_eq!(pairs.len(), 1);
    assert_eq!(baked.objects["plate"].mesh_id, src.objects["plate"].mesh_id);
    let k = &src
        .objects
        .values()
        .find(|o| o.visible && o.id != "plate")
        .unwrap()
        .material_id;
    assert!(matches!(src.materials[k].procedural, ProceduralTex::WoodGrain { .. }));
}

#[test]
fn split_seams_keep_geometry_corner_normals_and_skin_bindings() {
    let mut mesh = neoblender_kernel::make_box(1., 2., 3.);
    let n = mesh.positions.len();
    mesh.extra_uvs = (0..n).map(|i| [0., i as f64]).collect();
    mesh.skin_weights = vec![[0.25, 0.75, 0., 0.]; n];
    mesh.skin_joints = (0..n).map(|i| [i as u16, 1, 0, 0]).collect();
    let (out, pad) = atlas::unwrap(&mesh, 128).unwrap();
    assert!(out.source_normals);
    assert_eq!(out.indices.len(), mesh.indices.len());
    let normals = mesh.corner_normals();
    for (f, tri) in out.indices.iter().enumerate() {
        for (k, &i) in tri.iter().enumerate() {
            let o = i as usize;
            let v = mesh.indices[f][k] as usize;
            assert_eq!(mesh.positions[v], out.positions[o]);
            assert_eq!(mesh.skin_joints[v], out.skin_joints[o]);
            assert_eq!(mesh.skin_weights[v], out.skin_weights[o]);
            assert_eq!(mesh.extra_uvs[v], out.extra_uvs[o]);
            assert_eq!(normals[f][k], out.normals[o]);
            assert!(out.uvs[o].iter().all(|x| (0.0..1.).contains(x)));
        }
    }
    let hits = raster::coverage(&out, 128, pad).unwrap();
    assert_eq!(
        hits.iter()
            .filter(|h| !h.empty())
            .map(|h| h.face)
            .collect::<HashSet<_>>()
            .len(),
        12
    );
}

#[test]
fn disconnected_layers_and_curved_surfaces_have_separate_uvs() {
    let mut stacked = neoblender_kernel::make_box(2., 1., 0.2);
    let mut second = stacked.clone();
    second.transform(&Mat4::from_translation(Vec3::new(0., 0., 1.)));
    stacked.merge(&second);
    for mesh in [
        stacked,
        neoblender_kernel::make_sphere(1., 36, 24),
        neoblender_kernel::make_cylinder(0.5, 2., 60),
        neoblender_kernel::make_torus(0.4, 0.15, 32, 20),
    ] {
        let (atlas, pad) = atlas::unwrap(&mesh, 256).unwrap();
        assert_eq!(mesh.indices.len(), atlas.indices.len());
        let hits = raster::coverage(&atlas, 256, pad).unwrap();
        assert!(hits.iter().filter(|p| !p.empty()).count() > 10000);
    }
}

#[test]
fn rejects_invalid_faces_overlaps_and_excessive_image_budgets() {
    let mut mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]; 2]);
    let (overlap, pad) = atlas::unwrap(&mesh, 64).unwrap();
    assert!(raster::coverage(&overlap, 64, pad)
        .err()
        .unwrap()
        .contains("overlapping"));
    mesh.indices[0][0] = 100;
    assert!(atlas::unwrap(&mesh, 64).is_err());
    let mut src = scene(
        r#"a=box(1,2,3)|mat("a",tex="wood")
b=box(2,3,4)|mat("b",tex="wood")
c=box(3,4,5)|mat("c",tex="wood")"#,
    );
    assert!(materials(Cow::Borrowed(&src), 2048).unwrap_err().contains("128 MiB"));
    let k = src.objects["a"].material_id.clone();
    src.materials.get_mut(&k).unwrap().maps = Some(neoblender_ir::MaterialMaps {
        unlit: true,
        ..Default::default()
    });
    assert!(materials(Cow::Borrowed(&src), 64).unwrap_err().contains("unlit"));
}

#[test]
fn embedded_texels_follow_the_authored_space_and_gltf_channel_conventions() {
    let mut src = scene(r#"a=cube(1)|mat("test",color=#dfaa5b,color2=#431910,tex="wood",bump=0)"#);
    let o = &src.objects["a"];
    let frame = Mat4::from_translation(Vec3::new(8.25, 0.3, -2.4));
    src.meshes.get_mut(&o.mesh_id).unwrap().texture_spaces = vec![Some(frame)];
    let source = &src.materials[&o.material_id];
    let baked = materials(Cow::Borrowed(&src), 128).unwrap();
    let result = &baked.objects["a"];
    let maps = baked.materials[&result.material_id].maps.as_ref().unwrap();
    let mesh = &baked.meshes[&result.mesh_id];
    let base = baked.images.get(&maps.base_color.as_ref().unwrap().path).unwrap();
    let orm = baked.images.get(&maps.roughness.as_ref().unwrap().path).unwrap();
    assert!(maps.normal.is_none());
    let samples = raster::coverage(mesh, 128, 2).unwrap();
    let mut checked = 0;
    for (i, s) in samples.iter().enumerate().step_by(31).filter(|(_, s)| !s.empty()) {
        let [a, b, c] = mesh.indices[s.face as usize].map(|j| Vec3::from_array(mesh.positions[j as usize]));
        let p = a + (b - a) * f64::from(s.u) + (c - a) * f64::from(s.v);
        let co = frame.transform_point(p).to_array().map(|x| x as f32);
        let sample = crate::cycles_tex::eval_graph(&source.procedural, source.base_color, source.roughness, co);
        assert_eq!(
            &base.rgba[4 * i..4 * i + 3],
            &sample.albedo.map(crate::image::linear_to_srgb_u8)
        );
        assert_eq!(
            &orm.rgba[4 * i..4 * i + 4],
            &[255, (sample.roughness * 255.).round() as u8, 255, 255]
        );
        checked += 1;
    }
    assert!(checked > 250);
}
