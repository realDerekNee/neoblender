use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_metallib(src_rel: &str, name: &str, fast_math: bool) {
    println!("cargo:rerun-if-changed={src_rel}");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = out_dir.join(format!("{name}.metallib"));

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        let _ = std::fs::write(&lib_path, []);
        return;
    }

    let air_path = out_dir.join(format!("{name}.air"));
    let mut args = vec!["-sdk", "macosx", "metal", "-c", "-O2"];
    if fast_math {
        args.push("-ffast-math");
    } else {
        args.push("-fno-fast-math");
    }
    args.extend([src_rel, "-o"]);
    let compile_ok = Command::new("xcrun")
        .args(&args)
        .arg(&air_path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    let link_ok = compile_ok
        && Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air_path)
            .arg("-o")
            .arg(&lib_path)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

    if !link_ok {
        // Fallback to runtime Metal source compilation when Metal CLI tools are unavailable.
        let _ = std::fs::write(&lib_path, []);
    }
}

fn main() {
    compile_metallib("src/metal_pt.metal", "metal_pt", true);
    compile_metallib("src/metal_post.metal", "metal_post", false);
}
