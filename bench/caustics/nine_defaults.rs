// Same public Metal entry point for evaluated Blender snapshots and Studio stills.
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let (name,src,out) = (a[1].as_str(),Path::new(&a[2]),Path::new(&a[3]));
    let spp = a[4].parse::<u32>().unwrap();
    let runs = a[5].parse::<usize>().unwrap();
    assert!(runs>0 && spp>0 && std::env::vars().all(|(k,_)| !k.starts_with("NB_CAUSTICS_")));
    let (scene,frame,width,height,depth,exp) = match name {
        "phone" | "speaker" => {
            let mut session = neoblender_dsl::SceneSession::new();
            session.eval_script(&fs::read_to_string(src).unwrap(), true).unwrap();
            let scene = session.scene;
            let frame = neoblender_kernel::evaluate_frame(&scene,scene.timeline.start_frame as f64);
            (scene,frame,1920,1080,PathTraceOptions::default().max_bounces,PathTraceOptions::default().exposure)
        },
        "monster" | "classroom" => {
            let mut spec = read_json(&src.join("scene.json"));
            assert!(spec["cycles"].is_object() && spec["use_light_tree"].is_boolean());
            spec["cycles"]["use_light_tree"] = spec["use_light_tree"].clone();
            let scene = load(src,&spec);
            (scene,EvaluatedFrame::default(),spec["width"].as_u64().unwrap() as u32,
             spec["height"].as_u64().unwrap() as u32,spec["bounces"].as_u64().unwrap() as u32,
             spec["exposure"].as_f64().unwrap() as f32)
        },
        _ => panic!("not in four-scene control"),
    };
    if a.get(6).map(String::as_str)==Some("verify-input") {
        println!("{} {} objects {} lights {}x{}",name,scene.objects.len(),scene.lights.len(),width,height);
        return;
    }
    assert_eq!(std::env::var("BENCH_REQUIRE_GPU").as_deref(),Ok("1"));
    let opts = PathTraceOptions{ width, height, samples:spp, seed:42, exposure:exp, max_bounces:depth,
                                  denoise:true, device:RenderDevice::Gpu, ..Default::default() };
    neoblender_render::prepare_persistent();
    let mut ms=vec![];
    let mut trace=vec![];
    let mut denoise=vec![];
    let mut img = None;
    for _ in 0..runs {
        let t=Instant::now();
        let (im,stat)=neoblender_render::render_pathtrace_gpu_only(&scene,&frame,&opts).unwrap();
        ms.push(t.elapsed().as_secs_f64()*1e3);
        assert_eq!(stat.device,"metal");
        trace.push(stat.trace_ms);
        denoise.push(stat.denoise_ms);
        img=Some(im);
    }
    img.unwrap().save_png(out).unwrap();
    println!("{}",json!({"name":name,"spp":spp,"seed":42,"w":width,"h":height,"ms":ms,"trace":trace,
             "denoise":denoise,"core":neoblender_render::renderer_core_enabled(),"output":out,
             "objects":scene.objects.len(),"lights":scene.lights.len(),"cycles":scene.cycles}));
}
