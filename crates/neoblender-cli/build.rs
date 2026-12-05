fn main() {
    // Drop dylibs nothing references at link time. The Metal backend loads Metal / Foundation itself on first GPU
    // use (neoblender-render metal_pt::system_default_device), so CLI calls that never touch the GPU skip loading them.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-Wl,-dead_strip_dylibs");
    }
}
