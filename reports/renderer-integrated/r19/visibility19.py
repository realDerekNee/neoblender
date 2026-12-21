"""Per-object visibility must survive the initial build and all subsequent vertex refits."""
from edit19 import *
def change(s):
    start=s.index("    // Objects with restricted ray visibility")
    end=s.index("    let mut total_tris",start)
    before=s[start:end]
    assert before.count('scene.visibility(id).bits()')==1
    helper='''// Material slots are shared between objects only when both the source
// material and the set of excluded ray types match. Indices stay stable
// for the entire life of a refittable acceleration structure.
fn visible_material(
    scene: &Scene,
    id: &str,
    base: u32,
    materials: &mut Vec<Material>,
    copies: &mut HashMap<(u32, u32), u32>,
) -> u32 {
    let hidden = !scene.visibility(id).bits() & neoblender_ir::RayVisibility::ALL;
    if hidden == 0 {
        return base;
    }
    *copies.entry((base, hidden)).or_insert_with(|| {
        let mut m = materials[base as usize].clone();
        m.ray_hidden = hidden;
        materials.push(m);
        materials.len() as u32 - 1
    })
}

'''
    s=s[:start]+'''    let mut copies = HashMap::new();
    let mut material_of = |id: &str, material_id: &str, materials: &mut Vec<Material>| -> u32 {
        let base = mat_map.get(material_id).copied().unwrap_or(0);
        visible_material(scene, id, base, materials, &mut copies)
    };

'''+s[end:]
    anchor="fn flatten_still(scene: &Scene, frame: &EvaluatedFrame, core: bool)"
    s=rep(s,anchor,helper+anchor)
    anchor='        let mut slots = Vec::new();\n\n        for (id, obj) in &scene.objects {'
    s=rep(s,anchor,'        let mut copies = HashMap::new();\n'+anchor)
    s=rep(s,'            let mat_idx = mat_map.get(obj.material_id.as_str()).copied().unwrap_or(0);','''            let base = mat_map.get(obj.material_id.as_str()).copied().unwrap_or(0);
            let mat_idx = visible_material(scene, id, base, &mut materials, &mut copies);''')
    anchor="    #[test]\n    fn metal_resolves_exact_opaque_ties_before_rigid_updates()"
    test='''    #[test]
    fn animated_visibility_matches_still_for_shared_materials_after_refit() {
        use neoblender_ir::RayVisibility as V;
        let mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
        let mut scene = scene_with(mesh, 0.);
        scene.materials.insert("studio_clay".into(), Material::default());
        scene.materials.insert("other".into(), Material { emission_strength: 7., ..Default::default() });
        let mut frame = EvaluatedFrame::default();
        for mask in 0..=V::ALL {
            for tag in ["first", "again", "second"] {
                let mut obj = scene.objects["o"].clone();
                obj.id = format!("{tag}_{mask}");
                if tag == "second" {
                    obj.material_id = "other".into();
                }
                scene.ray_visibility.insert(obj.id.clone(), V {
                    camera: mask & V::CAMERA != 0,
                    diffuse: mask & V::DIFFUSE != 0,
                    glossy: mask & V::GLOSSY != 0,
                    transmission: mask & V::TRANSMISSION != 0,
                    shadow: mask & V::SHADOW != 0,
                });
                scene.objects.insert(obj.id.clone(), obj);
            }
        }
        let mut cpu = IncrementalSceneTris::new(&scene, &frame);
        let mut metal = IncrementalSceneTris::for_metal(&scene, &frame);
        for step in [0., 0.5, 1.] {
            for (i, id) in scene.objects.keys().enumerate() {
                frame.object_world.insert(id.clone(), Mat4::from_translation(Vec3::new(i as f64, step, 1.)));
            }
            let (tris, mats, ids) = flatten_still(&scene, &frame, false);
            let mut expected = HashMap::new();
            for t in &tris {
                let id = ids[t.obj_idx as usize].clone();
                let hidden = mats[t.mat_idx as usize].ray_hidden;
                assert_eq!(hidden, V::ALL & !scene.visibility(&id).bits());
                expected.insert(id, hidden);
            }
            assert_eq!(expected.len(), scene.objects.len());
            for active in [&mut cpu, &mut metal] {
                active.update_frame(&scene, &frame);
                assert_eq!(active.tris.len(), expected.len());
                let mut slots = HashMap::new();
                for t in &active.tris {
                    let id = &active.obj_ids[t.obj_idx as usize];
                    let m = &active.materials[t.mat_idx as usize];
                    assert_eq!(m.ray_hidden, expected[id]);
                    assert_eq!(m.emission_strength, scene.materials[&scene.objects[id].material_id].emission_strength);
                    let key = (&scene.objects[id].material_id, m.ray_hidden);
                    assert_eq!(*slots.entry(key).or_insert(t.mat_idx), t.mat_idx);
                }
                assert_eq!(slots.len(), 64);
                assert_eq!(active.materials.len(), scene.materials.len() + 62);
            }
        }
    }

    #[test]
    fn animated_visibility_default_material_cannot_leak_between_objects() {
        let mesh = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
        let mut scene = scene_with(mesh, 0.);
        scene.materials.clear();
        let mut obj = scene.objects["o"].clone();
        obj.id = "hidden".into();
        scene.objects.insert(obj.id.clone(), obj);
        scene.ray_visibility.insert(
            "hidden".into(),
            neoblender_ir::RayVisibility { camera: false, shadow: false, ..Default::default() },
        );
        let gpu = IncrementalSceneTris::for_metal(&scene, &EvaluatedFrame::default());
        assert_eq!(gpu.materials.len(), 2);
        for t in &gpu.tris {
            let id = &gpu.obj_ids[t.obj_idx as usize];
            assert_eq!(gpu.materials[t.mat_idx as usize].ray_hidden, if id == "hidden" { 17 } else { 0 });
        }
    }

'''
    return rep(s,anchor,test+anchor)
edit('sensor','visibleSerial',{'crates/neoblender-render/src/bvh.rs':change})
