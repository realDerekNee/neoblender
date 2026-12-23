//! Bounded sequence of independent stills. Keep the Metal pipeline and OIDN
//! device warm, but evaluate new geometry, lighting and medium for every frame.
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use neoblender_render::{PathTraceOptions, RenderDevice};
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    // Motion-only sidecars for the editable Blender editions. Geometry and
    // material definitions come from the reference scene evaluated at frame 36.
    if args.first().is_some_and(|v| v == "--motion") {
        if !(2..=61).contains(&args.len()) {
            return Err("volume_frames --motion FRAME.nb ... (one to sixty frames)".into());
        }
        for name in &args[1..] {
            let mut session = neoblender_dsl::SceneSession::new();
            session.eval_script(&std::fs::read_to_string(name).map_err(|e| e.to_string())?, true)?;
            let scene = &session.scene;
            let base = std::path::Path::new(name);
            let motion =
                serde_json::to_vec(&(&scene.objects, &scene.lights, &scene.cameras)).map_err(|e| e.to_string())?;
            std::fs::write(base.with_extension("motion.json"), motion).map_err(|e| e.to_string())?;
            if let Some(b) = scene.environment.fog_box.as_ref().filter(|b| !b.voxels.is_empty()) {
                std::fs::write(base.with_extension("density"), &b.voxels).map_err(|e| e.to_string())?;
            }
        }
        return Ok(());
    }
    // Read evaluated Cycles RNA exported by the bridge. Leave legacy
    // DSL-only fixtures untouched when the caller supplies no fragment.
    let transport = if args.first().is_some_and(|v| v == "--cycles") {
        let path = args.get(1).ok_or("missing Cycles settings path")?;
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        let fragment: serde_json::Value = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        let settings: neoblender_ir::CyclesSettings =
            serde_json::from_value(fragment["cycles"].clone()).map_err(|e| e.to_string())?;
        eprintln!("volume_frames authored transport: {settings:?}");
        args.drain(..2);
        Some(settings)
    } else {
        None
    };
    if !(3..=10).contains(&args.len()) {
        return Err("volume_frames [--cycles SETTINGS.json] WIDTH SPP FRAME.nb ... (one to eight frames)".into());
    }
    let width: u32 = args[0].parse().map_err(|_| "invalid width")?;
    let samples = args[1].parse().map_err(|_| "invalid spp")?;
    let opts = PathTraceOptions {
        width,
        height: width * 9 / 16,
        samples,
        seed: 42,
        denoise: true,
        device: RenderDevice::Gpu,
        ..Default::default()
    };
    neoblender_render::prepare_persistent();
    for name in &args[2..] {
        let start = std::time::Instant::now();
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(&std::fs::read_to_string(name).map_err(|e| e.to_string())?, true)?;
        if let Some(settings) = transport {
            session.scene.cycles = Some(settings);
        }
        let scene = &session.scene;
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let preprocess = start.elapsed();
        let (im, st) = neoblender_render::render_pathtrace_gpu_only(scene, &ev, &opts)?;
        let rendered = start.elapsed();
        let out = std::path::Path::new(name).with_extension("png");
        im.save_png(&out).map_err(|e| e.to_string())?;
        println!(
            "{} {} {} {} {} {} {} {}",
            out.display(),
            st.device,
            st.denoiser,
            st.trace_ms,
            st.denoise_ms,
            preprocess.as_secs_f64() * 1e3,
            rendered.as_secs_f64() * 1e3,
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This batch example needs Metal.");
    std::process::exit(1);
}
