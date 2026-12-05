// Repeated in-process exports (steady-state timing of every exporter, file write included, as the CLI does).
//   cargo run --release -p neoblender-cli --example export_loop -- <scene.nb> [runs] [out dir]
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&args[1]).unwrap();
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let dir = std::path::PathBuf::from(args.get(3).map(|s| s.as_str()).unwrap_or("/tmp"));
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut line = Vec::new();
    for ext in ["glb", "obj", "stl", "3mf", "usda"] {
        let path = dir.join(format!("export_loop.{ext}"));
        let mut t = Vec::with_capacity(n);
        for _ in 0..n {
            let t0 = Instant::now();
            neoblender_export::export_by_extension(&session.scene, &path).unwrap();
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        line.push(format!("{ext} {:.2} ms ({bytes} B)", med(&mut t)));
    }
    println!(
        "{}: {} (medians over {n})",
        args[1].rsplit('/').next().unwrap(),
        line.join(", ")
    );
}
