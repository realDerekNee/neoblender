//! Export the segment to every forward rectangle hit, before and after
//! the local survival approximation. Test-only, no draws from the sampler.
use super::*;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

static EVENTS: OnceLock<Mutex<BufWriter<std::fs::File>>> = OnceLock::new();

pub(super) fn record(data: [f32; 24]) {
    if let Some(f) = EVENTS.get() {
        let mut out = f.lock().unwrap();
        out.write_all(data.map(f32::to_le_bytes).as_flattened()).unwrap();
    }
}

#[test]
#[ignore = "instrumented CPU collector, bench/volume/v5/events.py"]
fn forward_boundaries() {
    let prefix = std::env::var("NB_DUMP_AOV").unwrap();
    let src = std::env::var("NB_EVENT_SCENE").unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(&std::fs::read_to_string(&src).unwrap(), true)
        .unwrap();
    let scene = &session.scene;
    let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
    let file = std::fs::File::create(format!("{prefix}.rays")).unwrap();
    EVENTS.set(Mutex::new(BufWriter::new(file))).unwrap();
    let opts = PathTraceOptions {
        width: 256,
        height: 144,
        samples: 16,
        denoise: false,
        seed: 1789,
        device: RenderDevice::Cpu,
        ..Default::default()
    };
    let (_, st) = render_pathtrace_with_stats(scene, &ev, &opts);
    assert_eq!(st.device, "cpu");
    EVENTS.get().unwrap().lock().unwrap().flush().unwrap();
    let n = std::fs::metadata(format!("{prefix}.rays")).unwrap().len();
    assert!(n > 0 && n % 96 == 0);
    println!("FORWARD {} {} {}", src, n / 96, opts.width * opts.height * opts.samples);
}

/// Replay a frozen stream from the previous commit, without resampling
/// geometry or paths. Compare the per-ray results to replay.py separately.
#[test]
#[ignore = "requires CPU rays from the pre-change capture"]
fn consume_forward_rays() {
    let root = std::path::PathBuf::from(std::env::var("NB_EVENT_FOLDER").unwrap());
    for file in std::fs::read_dir(&root).unwrap() {
        let path = file.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("rays") {
            continue;
        }
        let name = path.file_stem().unwrap();
        let mut session = neoblender_dsl::SceneSession::new();
        let src = std::path::Path::new("target/vol2/hero")
            .join(name)
            .join(name)
            .with_extension("nb");
        session
            .eval_script(&std::fs::read_to_string(src).unwrap(), true)
            .unwrap();
        let transport = Transport::resolve(&session.scene);
        let max_bounce = Transport::depth(&session.scene, 12);
        let env = &session.scene.environment;
        let volume_limit = session
            .scene
            .cycles
            .map_or(env.volume_bounces.min(4), |c| c.volume_bounces);
        let b = env.fog_box.as_ref().unwrap();
        let mut writer = BufWriter::new(std::fs::File::create(path.with_extension("new")).unwrap());
        let data = std::fs::read(&path).unwrap();
        for row in data.chunks_exact(96) {
            let vals: [f32; 24] =
                std::array::from_fn(|j| f32::from_le_bytes(row[j * 4..j * 4 + 4].try_into().unwrap()));
            let v = |j: usize| [vals[j], vals[j + 1], vals[j + 2]];
            let bounce = vals[19] as u32;
            let mut c = v(13);
            if bounce > 1 && volume::roulette_depth(vals[20] > 0., bounce, vals[21] as u32) {
                let sample = vals[23] == 0. && vals[22] < volume_limit as f32 && bounce < max_bounce;
                c = volume::forward_emitter_with_limit(
                    transport.indirect,
                    b,
                    v(0),
                    v(3),
                    vals[6],
                    v(7),
                    c,
                    scale(env.fog_color, env.fog_density),
                    sample,
                );
            }
            let mut rgb = [0.; 3];
            add_clamped(transport, &mut rgb, c, bounce as i32 - 1);
            writer.write_all(rgb.map(f32::to_le_bytes).as_flattened()).unwrap();
        }
        println!("FROZEN {name:?} {}", data.len() / 96);
    }
}

/// Reference-only convergence study. Use a true film window, original
/// pixel coordinates and independent streams. Never feed a reference to
/// the renderer. Larger windows include the whole guide neighbourhood.
#[test]
#[ignore = "small GPU windows under bench/volume/v5/convergence.py"]
fn volume_window_series() {
    let prefix = std::env::var("NB_DUMP_AOV").unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(
            &std::fs::read_to_string(std::env::var("NB_EVENT_SCENE").unwrap()).unwrap(),
            true,
        )
        .unwrap();
    let scene = &session.scene;
    let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
    let pair = std::env::var("NB_CROP_XY").unwrap();
    let (x, y) = pair.split_once(',').unwrap();
    let window = PixelRect {
        x: x.parse().unwrap(),
        y: y.parse().unwrap(),
        w: 128,
        h: 128,
    };
    let stratified = std::env::var("NB_SMOKE_SERIES").ok();
    let (samples, repeats, initial) = match stratified.as_deref() {
        Some("deep") => (512, 32, 1237),
        Some("film") => (112, 16, 42),
        None => (512, 4, 1237),
        _ => panic!("unexpected convergence mode"),
    };
    for k in 0..repeats {
        let opts = PathTraceOptions {
            width: 1920,
            height: 1080,
            window: Some(window),
            samples,
            seed: initial + k * 3343,
            denoise: false,
            device: RenderDevice::Gpu,
            ..Default::default()
        };
        let (_, st) = render_pathtrace_gpu_only(scene, &ev, &opts).unwrap();
        assert_eq!(st.device, "metal");
        let file = format!("{prefix}.aov");
        assert_eq!(std::fs::metadata(&file).unwrap().len(), 8 + 128 * 128 * 36);
        std::fs::rename(file, format!("{prefix}-{k}.aov")).unwrap();
    }
}
