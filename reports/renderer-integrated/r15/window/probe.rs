// Appended to a byte-for-byte copy of the original four fixture functions by build.sh.
// Uses only public rendering entry points in the unmodified R15 library.
fn main() {
    use neoblender_render::{pathtracer, PathTraceOptions, PixelRect, RenderDevice};
    let out = std::path::PathBuf::from(std::env::args_os().nth(1).unwrap());
    let variants = [
        "base", "depth1", "depth2", "depth3", "depth4", "depth5", "depth6", "depth8",
        "source", "diffuse-glass", "no-glass", "diffuse-gold", "no-gold", "no-wood",
        "flat-floor", "flat-all", "no-neon", "no-env", "no-sun", "no-area", "no-point",
        "fixed64", "fixed256",
    ];
    for key in variants {
        let mut scene = build_rich_test_scene();
        let mut opt = PathTraceOptions {
            width: 160, height: 120, samples: 16, denoise: false, seed: 9,
            window: Some(PixelRect {x:37,y:29,w:61,h:45}),
            ..Default::default()
        };
        match key {
            "base" => {}
            x if x.starts_with("depth") => opt.max_bounces = x[5..].parse().unwrap(),
            x if x.starts_with("fixed") => opt.samples = x[5..].parse().unwrap(),
            "source" => scene.cycles = Some(Default::default()),
            "no-glass" => { scene.objects.remove("glass_sphere").unwrap(); }
            "no-gold" => { scene.objects.remove("gold_sphere").unwrap(); }
            "no-wood" => { scene.objects.remove("wood_cube").unwrap(); }
            "no-neon" => { scene.objects.remove("neon_pillar").unwrap(); }
            "diffuse-glass" => { scene.materials.get_mut("glass_mat").unwrap().transmission = 0.; }
            "diffuse-gold" => { scene.materials.get_mut("gold_mat").unwrap().metallic = 0.; }
            "flat-floor" => { scene.materials.get_mut("floor_mat").unwrap().procedural = ProceduralTex::None; }
            "flat-all" => { for m in scene.materials.values_mut() {m.procedural = ProceduralTex::None;} }
            "no-env" => scene.environment.strength = 0.,
            "no-sun" => { scene.lights.retain(|l| l.id != "sun"); }
            "no-area" => { scene.lights.retain(|l| l.id != "key"); }
            "no-point" => { scene.lights.retain(|l| l.id != "fill"); }
            _ => unreachable!()
        }
        let frame = evaluate_static(&scene,0.,&BTreeMap::new());
        for (device, tag) in [(RenderDevice::Cpu,"cpu"),(RenderDevice::Gpu,"metal")] {
            opt.device=device;
            pathtracer::arm_linear_capture();
            let (image,stats) = if tag=="metal" {
                neoblender_render::render_pathtrace_gpu_only(&scene,&frame,&opt).unwrap()
            } else {
                neoblender_render::render_pathtrace_with_stats(&scene,&frame,&opt)
            };
            assert_eq!(stats.device,tag);
            let raw=pathtracer::take_linear_capture().unwrap();
            assert_eq!(raw.len(),61*45);
            assert_eq!(image.rgba.len(),61*45*4);
            let bytes: Vec<_>=raw.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(out.join(format!("{key}-{tag}.f32")),bytes).unwrap();
            std::fs::write(out.join(format!("{key}-{tag}.rgba")),image.rgba).unwrap();
            println!("WINDOW {} {} {} {}",key,stats.device,opt.samples,opt.max_bounces);
        }
    }
}
