//! Reproduce the translating blocker from physics-audit R1, P8.
//! Use the same transforms, seeds and unencoded still controls as the audit.
use neoblender_ir::*;
use serde_json::{from_value, json, Value};

fn setup(v: &Value) -> (Scene, EvaluatedFrame) {
    macro_rules! patch {
        ($base:expr, $fields:expr) => {{
            let mut j = json!($base);
            j.as_object_mut().unwrap().extend($fields.as_object().unwrap().clone());
            from_value(j).unwrap()
        }};
    }
    let mut scene = Scene::default();
    let cam: Camera = patch!(Camera::default(), &v["camera"]);
    let mut frame = EvaluatedFrame {
        camera_pos: cam.position,
        camera_target: cam.target,
        ..Default::default()
    };
    scene.cameras.push(cam);
    scene.environment = patch!(Environment::default(), &v["world"]);
    scene.lights = from_value(v["lights"].clone()).unwrap();
    scene.units = from_value(v["units"].clone()).unwrap();
    for (id, obj) in v["objects"].as_object().unwrap() {
        let mesh = TriMesh::new(
            from_value(obj["vertices"].clone()).unwrap(),
            from_value(obj["faces"].clone()).unwrap(),
        );
        scene
            .materials
            .insert(id.clone(), patch!(Material::default(), &obj["material"]));
        frame.object_world.insert(id.clone(), Mat4::IDENTITY);
        frame.object_aabb.insert(id.clone(), mesh.aabb());
        scene.meshes.insert(id.clone(), mesh);
        scene.objects.insert(
            id.clone(),
            from_value(json!({"id":id,"mesh_id":id,"material_id":id,"transform":Transform::default()})).unwrap(),
        );
    }
    (scene, frame)
}
// A translating coloured blocker throws a moving shadow. Same transform in every control.
fn motion(input: &Value, out: &str) {
    use neoblender_render::*;
    use std::io::Write;
    let (scene, frame) = setup(input);
    let (w, h) = (192, 128);
    let frames: Vec<_> = (0..17)
        .map(|i| {
            let mut f = frame.clone();
            f.frame = i as f64;
            let t = Vec3::new((i as f64 - 8.) * 0.068, 0., 0.);
            f.object_world.insert("slider".into(), Mat4::from_translation(t));
            let a = f.object_aabb.get_mut("slider").unwrap();
            a.min = a.min + t;
            a.max = a.max + t;
            f.scene_aabb = f.object_aabb.values().fold(Aabb::EMPTY, |a, b| a.merge(b));
            f
        })
        .collect();
    if std::env::args().nth(2).as_deref() != Some("--candidate-only") {
        for (tag, spp, denoise) in [("reference", 256, false), ("still", 64, true)] {
            let mut file = std::fs::File::create(format!("{out}/{tag}.rgba")).unwrap();
            for f in &frames {
                let (image, stats) = render_pathtrace_with_stats(
                    &scene,
                    f,
                    &PathTraceOptions {
                        width: w,
                        height: h,
                        samples: spp,
                        seed: if denoise { 42 } else { 79103 },
                        denoise,
                        device: RenderDevice::Gpu,
                        ..Default::default()
                    },
                );
                assert_eq!(stats.device, "metal");
                file.write_all(&image.rgba).unwrap();
            }
        }
    }
    let start = std::time::Instant::now();
    let s = render_video_mp4_on_device(
        &scene,
        &frames,
        None,
        w,
        h,
        VideoMode::PathTrace {
            samples: 64,
            denoise: true,
        },
        VideoOptions::default(),
        RenderDevice::Gpu,
        std::path::Path::new(&format!("{out}/candidate.mp4")),
    )
    .unwrap();
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let data = json!({"artifacts":[{"details":{
        "gpu":s.used_gpu,"frames":s.frames_rendered,"single_frame_gpu_frames":s.single_frame_gpu_frames,
        "cpu_frames":s.cpu_frames,"width":w,"height":h,"ms":ms,"requested_spp":64,
        "temporal_keys":s.temporal_keys,"temporal_interiors":s.temporal_interiors,"denoiser":s.denoiser,
        "temporal_observation_paths": s.temporal_observation_paths,
        "temporal_guide_paths": s.temporal_guide_paths,
        "temporal_repair_paths": s.temporal_repair_paths,
        "temporal_motion_frames":s.temporal_motion_frames,"static_reuse_frames":s.static_reuse_frames,
        "temporal_history_pixels":s.temporal_history_pixels,"temporal_min_history_pixels":s.temporal_min_history_pixels,
        "temporal_focus_pixels":s.temporal_focus_pixels,"temporal_base_spp":s.temporal_base_spp,
        "temporal_detail_spp":s.temporal_detail_spp,"temporal_guide_spp":s.temporal_guide_spp,
        "temporal_guide_divisor":s.temporal_guide_divisor
    }}]});
    println!("{data}");
    std::fs::write(format!("{out}/p8.json"), serde_json::to_vec_pretty(&data).unwrap()).unwrap();
}
fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("video_motion OUTPUT_DIR [--candidate-only]");
    std::fs::create_dir_all(&out).unwrap();
    motion(
        &serde_json::from_str(include_str!("../../../bench/video_denoise/slider.json")).unwrap(),
        &out,
    );
}
