#[cfg(target_os = "macos")]
fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("snapshot");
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
