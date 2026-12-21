use neoblender_ir::*;
use serde_json::{from_value, json, Value};
fn patch<T>(base: T, v: &Value) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let mut j = json!(base);
    j.as_object_mut()
        .unwrap()
        .extend(v.as_object().unwrap().clone());
    from_value(j).unwrap()
}
fn setup(v: &Value) -> (Scene, EvaluatedFrame) {
    let mut scene = Scene::default();
    let cam = patch(Camera::default(), &v["camera"]);
    let mut frame = EvaluatedFrame {
        camera_pos: cam.position,
        camera_target: cam.target,
        ..Default::default()
    };
    scene.cameras.push(cam);
    scene.environment = patch(Environment::default(), &v["world"]);
    scene.lights = from_value(v["lights"].clone()).unwrap();
    scene.units = from_value(v["units"].clone()).unwrap();
    for (id, obj) in v["objects"].as_object().unwrap() {
        let mesh = TriMesh::new(
            from_value(obj["vertices"].clone()).unwrap(),
            from_value(obj["faces"].clone()).unwrap(),
        );
        scene
            .materials
            .insert(id.clone(), patch(Material::default(), &obj["material"]));
        frame.object_world.insert(id.clone(), Mat4::IDENTITY);
        frame.object_aabb.insert(id.clone(), mesh.aabb());
        scene.meshes.insert(id.clone(), mesh);
        scene.objects.insert(
            id.clone(),
            from_value(
                json!({"id":id,"mesh_id":id,"material_id":id,"transform":Transform::default()}),
            )
            .unwrap(),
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
            f.object_world
                .insert("slider".into(), Mat4::from_translation(t));
            let a = f.object_aabb.get_mut("slider").unwrap();
            a.min = a.min + t;
            a.max = a.max + t;
            f.scene_aabb = f.object_aabb.values().fold(Aabb::EMPTY, |a, b| a.merge(b));
            f
        })
        .collect();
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
    let stats = match std::env::var("MOTION_RENDER").unwrap().as_str() {
        "transport" => {
            let mut stats = AnimRenderStats::default();
            let mut file = std::fs::File::create(format!("{out}/candidate.rgba")).unwrap();
            video::render_transport_rgba(
                &scene,
                &frames,
                [w, h],
                4,
                &std::env::var("PHYS_SPEC").unwrap_or_else(|_| "16,queue1".into()),
                &mut file,
                &mut stats,
            )
            .unwrap();
            stats
        }
        "denoise" => {
            let stats = render_video_mp4_on_device(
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
            stats
        }
        _ => unreachable!(),
    };
    println!("{stats:?}");
    assert_eq!(stats.cpu_frames, 0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    motion(
        &serde_json::from_reader(std::fs::File::open(&args[1]).unwrap()).unwrap(),
        &args[2],
    );
}
