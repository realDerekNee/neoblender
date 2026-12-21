//! CPU diagnostic only. Link the exact release libraries whose video CLI is measured.
use neoblender_ir::{RayVisibility, Scene};
use neoblender_kernel::evaluate_frame;
use neoblender_render::bvh::{flatten_scene_tris, IncrementalSceneTris};
use serde_json::json;
use std::collections::BTreeMap;

fn main() {
    let scene: Scene = serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let first = evaluate_frame(&scene, 0.);
    let mut inc = IncrementalSceneTris::new(&scene, &first);
    let (tris, mats, ids) = flatten_scene_tris(&scene, &first);
    let mut masks = BTreeMap::new();
    for (id, vis) in &scene.ray_visibility {
        if !scene.objects.contains_key(id) {
            continue;
        }
        let mask = RayVisibility::ALL & !vis.bits();
        let static_slot = tris.iter().find(|x| &ids[x.obj_idx as usize] == id).unwrap();
        assert_eq!(mats[static_slot.mat_idx as usize].ray_hidden, mask);
        let slots = inc.tris.iter().filter(|x| &inc.obj_ids[x.obj_idx as usize] == id).collect::<Vec<_>>();
        let actual = inc.materials[slots[0].mat_idx as usize].ray_hidden;
        assert!(slots.iter().all(|t| inc.materials[t.mat_idx as usize].ray_hidden == actual));
        masks.insert(id.clone(), json!({"authored":mask,"still":mask,"animation":actual,"triangles":slots.len()}));
    }
    let mut poses = Vec::new();
    for i in 0..=180 {
        let e = evaluate_frame(&scene, i as f64);
        inc.update_frame(&scene, &e);
        let mut positions = BTreeMap::new();
        for (id, info) in &masks {
            positions.insert(id.clone(), e.object_world[id].cols[3][..3].to_vec());
            for t in inc.tris.iter().filter(|x| &inc.obj_ids[x.obj_idx as usize] == id) {
                assert_eq!(inc.materials[t.mat_idx as usize].ray_hidden as u64, info["animation"].as_u64().unwrap());
            }
        }
        poses.push(json!({"frame":i,"eye":e.camera_pos,"target":e.camera_target,"objects":positions}));
    }
    println!("{}", json!({"visibility":masks,"poses":poses}));
}
