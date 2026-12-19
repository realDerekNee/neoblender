//! Export the segment to every forward rectangle hit, before and after
//! the local survival approximation. Test-only, no draws from the sampler.
use super::*;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

static EVENTS: OnceLock<Mutex<BufWriter<std::fs::File>>> = OnceLock::new();

pub(super) fn record(data: [f32; 24]) {
    if let Some(f) = EVENTS.get() {
        let mut out = f.lock().unwrap();
        out.write_all(&data.map(f32::to_le_bytes).as_flattened()).unwrap();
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
