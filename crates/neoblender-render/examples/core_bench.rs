//! Compare geometry rebuild and refit on a series of single-object edits.
//! NB_RENDER_CORE=1 toggles the optional backend. No daemon or asset downloads.
use neoblender_render::{render_pathtrace_with_stats, PathTraceOptions, RenderDevice};
use std::{path::Path, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mut session = neoblender_dsl::SceneSession::new();
    let src = std::fs::read_to_string(&args[1]).unwrap();
    session.eval_script(&src, true).unwrap();
    let scene = &mut session.scene;
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).unwrap();
    let opts = PathTraceOptions {
        width: 480,
        height: 270,
        samples: 2,
        device: RenderDevice::Gpu,
        denoise: false,
        seed: 312,
        ..Default::default()
    };
    let mut moved = Vec::new();
    let mut edit = Vec::new();
    let mut n = 0;
    for i in 0..14 {
        let t = Instant::now();
        scene.objects.get_mut(&args[3]).unwrap().transform.translation[0] += 0.035;
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        let (im, st) = render_pathtrace_with_stats(scene, &frame, &opts);
        assert_eq!(st.device, "metal");
        moved.push(t.elapsed().as_secs_f64() * 1e3);
        if i == 0 {
            n = neoblender_render::bvh::flatten_scene_tris(scene, &frame).0.len();
        }
        if [0, 1, 8, 9, 13].contains(&i) {
            im.save_png(&out.join(format!("move_{i}.png"))).unwrap();
        }
        let t = Instant::now();
        scene.lights[0].energy *= 1.05;
        let id = &scene.objects[&args[3]].material_id;
        scene.materials.get_mut(id).unwrap().roughness = 0.12 + 0.02 * i as f32;
        let (im, st) = render_pathtrace_with_stats(scene, &frame, &opts);
        assert_eq!(st.device, "metal");
        edit.push(t.elapsed().as_secs_f64() * 1e3);
        if [0, 1, 8, 9, 13].contains(&i) {
            im.save_png(&out.join(format!("edit_{i}.png"))).unwrap();
        }
    }
    println!(
        "{}",
        serde_json::json!({"scene":args[1],"tris":n,"core":neoblender_render::renderer_core_enabled(),"moved_ms":moved,"edit_ms":edit})
    );
}
