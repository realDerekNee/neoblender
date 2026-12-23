//! Small, linear-light regressions. Fixture adapter based on bench/physics/probe.rs at 23e3a59.
use neoblender_ir::*;
use neoblender_render::{
    pathtracer::{PreparedMetalStill, StillLimits},
    render_pathtrace_with_stats, PathTraceOptions, RenderDevice,
};
use serde_json::{from_value, json, Value};
use std::path::Path;
fn patch(mut j: Value, v: &Value) -> Value {
    j.as_object_mut().unwrap().extend(v.as_object().unwrap().clone());
    j
}
fn setup(v: &Value) -> (Scene, EvaluatedFrame) {
    let mut scene = Scene::default();
    let cam: Camera = from_value(patch(json!(Camera::default()), &v["camera"])).unwrap();
    let mut frame = EvaluatedFrame {
        camera_pos: cam.position,
        camera_target: cam.target,
        ..Default::default()
    };
    scene.cameras.push(cam);
    scene.environment = from_value(patch(json!(Environment::default()), &v["world"])).unwrap();
    scene.lights = from_value(v["lights"].clone()).unwrap();
    scene.units = from_value(v["units"].clone()).unwrap();
    for (id, obj) in v["objects"].as_object().unwrap() {
        let mesh = TriMesh::new(
            from_value(obj["vertices"].clone()).unwrap(),
            from_value(obj["faces"].clone()).unwrap(),
        );
        scene.materials.insert(
            id.clone(),
            from_value(patch(json!(Material::default()), &obj["material"])).unwrap(),
        );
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

pub fn run() {
    let args: Vec<_> = std::env::args().collect();
    let inputs: Value = serde_json::from_reader(std::fs::File::open(&args[2]).unwrap()).unwrap();
    let out = Path::new(&args[3]);
    let backend = args[4].as_str();
    let profile = args[5].as_str();
    assert!(matches!(backend, "metal" | "cpu" | "prepared"));
    assert_eq!(backend == "prepared", profile != "native");
    let dump = out.join("frame");
    std::env::set_var("NB_DUMP_AOV", &dump);
    for (name, v) in inputs["cases"].as_object().unwrap() {
        assert!(name.chars().all(|x| x.is_ascii_alphanumeric() || x == '_'));
        let (scene, frame) = setup(v);
        let opts = PathTraceOptions {
            width: v["w"].as_u64().unwrap() as u32,
            height: v["h"].as_u64().unwrap() as u32,
            samples: v["spp"].as_u64().unwrap() as u32,
            seed: v["seed"].as_u64().unwrap(),
            denoise: false,
            device: if backend == "cpu" {
                RenderDevice::Cpu
            } else {
                RenderDevice::Gpu
            },
            ..Default::default()
        };
        assert!(opts.width <= 128 && opts.height <= 64 && opts.samples <= 512);
        let (_, stats) = if backend == "prepared" {
            let (limit, blur) = match profile {
                "scene" => (10., 1.),
                "physical" => (0., 0.),
                "no-indirect" => (0., 1.),
                "no-glossy" => (10., 0.),
                _ => panic!("invalid profile"),
            };
            let mut still = PreparedMetalStill::new(&scene, &frame, &opts, [0.; 2], 0., &[])
                .unwrap()
                .with_limits(
                    StillLimits {
                        bounces: [4, 4, 12],
                        clamp: [0., limit],
                        blur_glossy: blur,
                        filter_scale: 1.,
                        ao_bounces: 0,
                        ao_distance: 1.,
                    },
                    &Default::default(),
                )
                .unwrap();
            still.render(opts.samples, opts.seed, false).unwrap()
        } else {
            render_pathtrace_with_stats(&scene, &frame, &opts)
        };
        assert_eq!(stats.device, if backend == "cpu" { "cpu" } else { "metal" });
        let target = out.join(format!("{name}.aov"));
        assert!(!target.exists());
        std::fs::rename(dump.with_extension("aov"), &target).unwrap();
        assert_eq!(
            std::fs::metadata(target).unwrap().len(),
            8 + u64::from(opts.width * opts.height) * 36
        );
        println!("{backend} {profile} {name} {}", stats.device);
    }
}
