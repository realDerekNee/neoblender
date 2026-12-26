//! Fixed R1/R6 audit probes. Never part of a timed scene.
use neoblender_ir::*;
use neoblender_render::{pathtracer::physics_brdf, render_pathtrace_with_stats, PathTraceOptions, RenderDevice};
use serde_json::{from_value, json, Value};
fn patch<T>(base: T, v: &Value) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let mut j = json!(base);
    j.as_object_mut().unwrap().extend(v.as_object().unwrap().clone());
    from_value(j).unwrap()
}
fn setup(v: &Value) -> (Scene, EvaluatedFrame) {
    let mut scene = Scene::default();
    scene.cycles = v.get("cycles").map(|value| from_value(value.clone()).unwrap());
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
            from_value(json!({"id":id,"mesh_id":id,"material_id":id,"transform":Transform::default()})).unwrap(),
        );
    }
    (scene, frame)
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let inputs: Value = serde_json::from_reader(std::fs::File::open(&args[1]).unwrap()).unwrap();
    let gpu = args[3] == "metal";
    for (name, m) in inputs["reciprocity"].as_object().unwrap() {
        for (a, b) in [(0., 45.), (15., -65.), (75., -35.), (80., -20.)] {
            let f = |a: f32, b: f32| physics_brdf(patch(Material::default(), m), a.to_radians(), b.to_radians());
            println!("{}", json!({"brdf":name,"a":a,"b":b,"f":f(a,b),"rev":f(b,a)}));
        }
    }
    for (name, v) in inputs["cases"].as_object().unwrap() {
        let (scene, frame) = setup(v);
        let opts = PathTraceOptions {
            width: v["w"].as_u64().unwrap() as u32,
            height: v["h"].as_u64().unwrap() as u32,
            samples: v["spp"].as_u64().unwrap() as u32,
            seed: v["seed"].as_u64().unwrap(),
            denoise: v["denoise"] == true,
            device: if gpu { RenderDevice::Gpu } else { RenderDevice::Cpu },
            ..Default::default()
        };
        let path = format!("{}/{}.f32", args[2], name);
        neoblender_render::pathtracer::arm_linear_capture();
        let (_, stats) = if gpu {
            neoblender_render::render_pathtrace_gpu_only(&scene, &frame, &opts).unwrap()
        } else {
            render_pathtrace_with_stats(&scene, &frame, &opts)
        };
        let film = neoblender_render::pathtracer::take_linear_capture().expect("missing linear probe");
        let bytes: Vec<_> = film.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(stats.device, args[3]);
        assert_eq!(
            std::fs::metadata(path).unwrap().len(),
            (opts.width * opts.height * 12) as u64
        );
        println!(
            "{}",
            json!({"name":name,"device":stats.device,"denoiser":stats.denoiser,"spp":opts.samples,"seed":opts.seed})
        );
    }
}
