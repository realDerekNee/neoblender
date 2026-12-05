// Repeated in-process studio previews + PNG encode (profiling / steady-state timing of the agent preview path).
//   cargo run --release -p hb-cli --example studio_loop -- <scene.hb> [runs] [quad|iso|front|top|cam] [W] [H]
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&args[1]).unwrap();
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
    let mode = args.get(3).map(|s| s.as_str()).unwrap_or("quad");
    let w: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(800);
    let h: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(600);
    let mut session = hb_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    let ev = hb_kernel::evaluate_frame(&session.scene, session.scene.timeline.start_frame as f64);
    let view = match mode {
        "iso" => hb_render::StudioView::Iso,
        "front" => hb_render::StudioView::Front,
        "top" => hb_render::StudioView::Top,
        "cam" => hb_render::StudioView::Camera,
        _ => hb_render::StudioView::Quad,
    };
    let (mut tr, mut tp) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let t = Instant::now();
        let img = hb_render::render_studio(
            &session.scene,
            &ev,
            &hb_render::StudioOptions {
                width: w,
                height: h,
                view,
                ..Default::default()
            },
        );
        let r = t.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(img.encode_png());
        tr.push(r);
        tp.push(t.elapsed().as_secs_f64() * 1e3 - r);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    println!(
        "{mode} {w}x{h}: render median {:.2} ms, png median {:.2} ms over {n}",
        med(&mut tr),
        med(&mut tp)
    );
}
