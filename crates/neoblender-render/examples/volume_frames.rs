//! Bounded sequence of independent stills. Keep the Metal pipeline and OIDN
//! device warm, but evaluate new geometry, lighting and medium for every frame.
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use neoblender_render::{PathTraceOptions, RenderDevice};
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=10).contains(&args.len()) {
        return Err("volume_frames WIDTH SPP FRAME.nb ... (one to eight frames)".into());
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
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(&std::fs::read_to_string(name).map_err(|e| e.to_string())?, true)?;
        let scene = &session.scene;
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let (im, st) = neoblender_render::render_pathtrace_gpu_only(scene, &ev, &opts)?;
        let out = std::path::Path::new(name).with_extension("png");
        im.save_png(&out).map_err(|e| e.to_string())?;
        println!(
            "{} {} {} {} {}",
            out.display(),
            st.device,
            st.denoiser,
            st.trace_ms,
            st.denoise_ms
        );
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This batch example needs Metal.");
    std::process::exit(1);
}
