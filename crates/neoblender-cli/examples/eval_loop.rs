// Repeated in-process DSL evaluation from scratch (modeling cost: primitives, CSG, bevels, ...).
//   cargo run --release -p neoblender-cli --example eval_loop -- <scene.nb> [runs]
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&args[1]).unwrap();
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let mut t = Vec::with_capacity(n);
    let mut tris = 0;
    for _ in 0..n {
        let t0 = Instant::now();
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(&src, true).unwrap();
        t.push(t0.elapsed().as_secs_f64() * 1e3);
        tris = session.scene.meshes.values().map(|m| m.indices.len()).sum::<usize>();
        std::hint::black_box(&session);
    }
    let first = t[0];
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{}: eval median {:.2} ms (min {:.2}, first {:.2}) over {n}, {tris} unique-mesh tris",
        args[1].rsplit('/').next().unwrap(),
        t[n / 2],
        t[0],
        first
    );
}
