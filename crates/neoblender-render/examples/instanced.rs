#[cfg(target_os = "macos")]
fn main() {
    let mut args = std::env::args().skip(1);
    let first = args.next().expect("snapshot or --precompile");
    if first == "--precompile" {
        let dir = args.next().expect("snapshot");
        let spp = args.next().expect("samples").parse().unwrap();
        assert!(args.next().is_none(), "unexpected precompile argument");
        let stats = neoblender_render::huge::instanced::precompile(std::path::Path::new(&dir), spp).unwrap();
        println!("RESULT {stats}");
        return;
    }
    let dir = first;
    let samples = args.next().expect("samples").parse().unwrap();
    let seed = args.next().expect("seed").parse().unwrap();
    let runs = args.next().expect("runs").parse().unwrap();
    let tag = args.next().expect("output");
    let res =
        neoblender_render::huge::instanced::render(std::path::Path::new(&dir), samples, seed, runs, &tag).unwrap();
    println!("RESULT {res}");
}
#[cfg(not(target_os = "macos"))]
fn main() {
    panic!("Metal required")
}
