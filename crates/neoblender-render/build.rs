use std::env;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

fn compile_metallib(src_rel: &str, name: &str, fast_math: bool) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = out_dir.join(format!("{name}.metallib"));

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        let _ = std::fs::write(&lib_path, []);
        return;
    }

    let air_path = out_dir.join(format!("{name}.air"));
    let embedded = name.starts_with("still_");
    // Xcode can retain the placeholder metal driver after its toolchain is installed.
    let mut args = Vec::new();
    if embedded {
        args.push("--no-cache");
    }
    args.extend(["-sdk", "macosx", "metal", "-c", "-O2"]);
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
            .args(embedded.then_some("--no-cache"))
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air_path)
            .arg("-o")
            .arg(&lib_path)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

    if !link_ok {
        // Fallback to runtime Metal source compilation when Metal CLI tools are unavailable.
        std::fs::write(&lib_path, []).expect("invalidate unavailable metallib");
        if embedded {
            println!("cargo:warning={name} unavailable, using the runtime Metal compiler");
        }
    }
}

#[cfg(feature = "still-metallib")]
fn still_libraries(plain: &std::path::Path) {
    const FLAGS: &str = include_str!("src/metal_pt/still.defines");
    println!("cargo:rerun-if-changed=src/metal_pt/still.defines");
    for (name, extra, src) in [
        ("still_base", "", plain),
        (
            "still_packed",
            "#define NB_STILL_EXTRAS 1\n#define NB_PACKED_LOBES 1\n",
            std::path::Path::new("src/metal_pt.metal"),
        ),
        (
            "still_simple",
            "#define NB_STILL_EXTRAS 1\n#define NB_PACKED_LOBES 1\n#define NB_STILL_SIMPLE_DIFFUSE 1\n",
            std::path::Path::new("src/metal_pt.metal"),
        ),
    ] {
        let path = plain.with_file_name(format!("{name}.metal"));
        let body = std::fs::read_to_string(src).expect("read still shader");
        if name == "still_simple" && !body.contains("#ifdef NB_STILL_SIMPLE_DIFFUSE") {
            // Some builds compile the short diffuse path into the packed shader.
            std::fs::write(&path, []).expect("clear unused source");
            std::fs::write(path.with_extension("metallib"), []).expect("clear unused library");
            continue;
        }
        std::fs::write(&path, format!("{FLAGS}{extra}{body}")).expect("write still shader");
        compile_metallib(path.to_str().expect("Metal source path"), name, true);
    }
}

// Metal may cache the original source, including inactive #ifdef blocks.
// Resolve just our two optional, non-nested switches before either compiler
// sees a generic still. Emit byte ranges so the runtime fallback can reuse
// the embedded optional shader without shipping a second copy of its body.
fn generic_still_source() -> PathBuf {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let src = std::fs::read_to_string("src/metal_pt.metal").expect("read Metal tracer");
    let mut ranges = Vec::new();
    let mut offset = 0;
    let mut start = 0;
    let mut optional = false;
    let mut keep = true;
    for line in src.split_inclusive('\n') {
        let next = offset + line.len();
        match line.trim() {
            "#ifdef NB_STILL_EXTRAS" | "#ifdef NB_PACKED_LOBES" | "#ifdef NB_STILL_SIMPLE_DIFFUSE" => {
                assert!(!optional, "nested optional still block");
                ranges.push((start, offset));
                optional = true;
                keep = false;
            }
            "#else" if optional => {
                assert!(!keep, "duplicate #else in optional still block");
                start = next;
                keep = true;
            }
            "#endif" if optional => {
                if keep {
                    ranges.push((start, offset));
                }
                optional = false;
                keep = true;
                start = next;
            }
            mark if optional && mark.starts_with('#') => panic!("unexpected directive in optional still block: {mark}"),
            _ => {}
        }
        offset = next;
    }
    assert!(!optional, "unterminated optional still block");
    ranges.push((start, src.len()));
    let body: String = ranges.iter().map(|&(a, b)| &src[a..b]).collect();
    let path = out.join("metal_pt.metal");
    std::fs::write(&path, body).expect("write generic Metal tracer");
    std::fs::write(out.join("still_ranges.rs"), format!("&{ranges:?}")).expect("write Metal source ranges");
    path
}

fn main() {
    #[cfg(feature = "bench-oidn-commands")]
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/oidn_commands.m");
        cc::Build::new()
            .file("src/oidn_commands.m")
            .flags(["-fblocks", "-fobjc-arc"])
            .compile("nb_oidn_commands");
    }

    // `nb_cuda_built`: the CUDA / OptiX backend was compiled for real (feature `cuda` plus toolkit found).
    println!("cargo::rustc-check-cfg=cfg(nb_cuda_built)");
    for key in [
        "NB_STILL_BUILD_KEY",
        "DEVELOPER_DIR",
        "SDKROOT",
        "MACOSX_DEPLOYMENT_TARGET",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-changed=src/metal_pt.metal");
    println!("cargo:rerun-if-changed=src/metal_post.metal");
    let plain = generic_still_source();
    #[cfg(feature = "still-metallib")]
    still_libraries(&plain);
    // General-purpose builds retain their runtime source fallback. A Studio
    // score build must instead produce fresh, real libraries on this host.
    if let Ok(key) = env::var("NB_STILL_BUILD_KEY") {
        assert!(cfg!(feature = "still-metallib"), "missing still-metallib feature");
        assert_eq!(
            env::var("HOST").unwrap(),
            env::var("TARGET").unwrap(),
            "native Metal build required"
        );
        assert_eq!(env::var("TARGET").unwrap(), "aarch64-apple-darwin");
        assert!(
            key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit()),
            "bad build key"
        );
        let sizes: Vec<_> = ["base", "packed", "simple"]
            .iter()
            .map(|variant| {
                let name = format!("still_{variant}.metallib");
                let bytes = std::fs::read(plain.with_file_name(&name)).expect("read local Metal library");
                assert!(
                    bytes.len() > 4 && bytes.starts_with(b"MTLB"),
                    "{name} not built locally. Check the active Xcode Metal Toolchain"
                );
                bytes.len().to_string()
            })
            .collect();
        println!("cargo:rustc-env=NEOBLENDER_STILL_LOCAL={key}:{}", sizes.join(":"));
    }
    compile_metallib(plain.to_str().expect("Metal source path"), "metal_pt", true);
    compile_metallib("src/metal_post.metal", "metal_post", false);
    #[cfg(feature = "cuda")]
    build_cuda();
}

// -------------------------------------------------------------------------------------------------------------------
// NVIDIA backend (feature `cuda`)
// -------------------------------------------------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn exe(name: &str) -> String {
    if env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() == "windows" {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

#[cfg(feature = "cuda")]
/// CUDA toolkit root: `CUDA_PATH` / `CUDA_HOME` / `CUDA_ROOT`, else the default install location.
fn cuda_root() -> Option<PathBuf> {
    for v in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Some(p) = env::var_os(v) {
            let p = PathBuf::from(p);
            if p.join("include/cuda.h").is_file() {
                return Some(p);
            }
        }
    }
    for p in ["/usr/local/cuda", "/opt/cuda"] {
        let p = PathBuf::from(p);
        if p.join("include/cuda.h").is_file() {
            return Some(p);
        }
    }
    // Windows: the installer sets CUDA_PATH, but fall back to the newest default install.
    newest_subdir(Path::new("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"), "v")
        .filter(|p| p.join("include/cuda.h").is_file())
}

#[cfg(feature = "cuda")]
/// The lexically newest directory under `dir` whose name starts with `prefix` (e.g. `v13.4`, `OptiX SDK 9.0.0`).
fn newest_subdir(dir: &Path, prefix: &str) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(prefix))
        })
        .collect();
    v.sort_by_key(|p| version_key(p.file_name().and_then(|n| n.to_str()).unwrap_or_default()));
    v.pop()
}

#[cfg(feature = "cuda")]
/// Numeric sort key for names like `v13.4` / `OptiX SDK 9.0.0` (so 13.10 sorts after 13.9).
fn version_key(name: &str) -> Vec<u32> {
    name.split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect()
}

#[cfg(feature = "cuda")]
/// OptiX headers: `OPTIX_INCLUDE`, `OPTIX_ROOT/include`, else a few conventional locations.
fn optix_include() -> Option<PathBuf> {
    if let Some(p) = env::var_os("OPTIX_INCLUDE") {
        let p = PathBuf::from(p);
        if p.join("optix.h").is_file() {
            return Some(p);
        }
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(p) = env::var_os("OPTIX_ROOT") {
        roots.push(PathBuf::from(p));
    }
    for v in ["HOME", "USERPROFILE"] {
        if let Some(home) = env::var_os(v) {
            roots.push(Path::new(&home).join("optix-dev"));
            roots.push(Path::new(&home).join("optix"));
        }
    }
    roots.push(PathBuf::from("/opt/optix"));
    roots.push(PathBuf::from("/usr/local/optix"));
    // Windows: the OptiX SDK installer's default location.
    roots.extend(newest_subdir(
        Path::new("C:/ProgramData/NVIDIA Corporation"),
        "OptiX SDK",
    ));
    roots
        .into_iter()
        .map(|r| r.join("include"))
        .find(|p| p.join("optix.h").is_file())
}

#[cfg(feature = "cuda")]
fn stub_cuda(out_dir: &Path, why: &str) {
    println!("cargo:warning=neoblender-render: feature `cuda` without {why}; the NVIDIA backend reports itself unavailable at run time");
    let _ = std::fs::write(out_dir.join("nb_pt.ptx"), []);
    let _ = std::fs::write(out_dir.join("nb_pt_g.ptx"), []);
    let _ = std::fs::write(out_dir.join("nb_pt_mk.ptx"), []);
    for v in 0..9 {
        let _ = std::fs::write(out_dir.join(format!("nb_wf_{v}.fatbin")), []);
    }
}

#[cfg(feature = "cuda")]
fn build_cuda() {
    for f in [
        "nb_pt.cu",
        "nb_wf.cu",
        "nb_device.h",
        "nb_host.cpp",
        "nb_host.h",
        "nb_shared.h",
        "nb_math.h",
    ] {
        println!("cargo:rerun-if-changed=src/cuda/{f}");
    }
    for v in [
        "CUDA_PATH",
        "CUDA_HOME",
        "CUDA_ROOT",
        "OPTIX_ROOT",
        "OPTIX_INCLUDE",
        "NVCC",
        "HB_CUDA_ARCH",
        "NB_CUDA_SASS",
        "NB_CUDA_STUB",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    if env::var("NB_CUDA_STUB").is_ok_and(|v| v == "1") {
        return stub_cuda(&out_dir, "a real build (NB_CUDA_STUB=1)");
    }
    let Some(cuda) = cuda_root() else {
        return stub_cuda(&out_dir, "the CUDA toolkit (set CUDA_PATH)");
    };
    let Some(optix) = optix_include() else {
        return stub_cuda(&out_dir, "the OptiX headers (set OPTIX_ROOT)");
    };
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda.join("bin").join(exe("nvcc")));
    if !nvcc.is_file() {
        return stub_cuda(&out_dir, "nvcc");
    }
    // PTX for the oldest RT-core generation (Turing); the driver JIT-compiles it for the GPU it runs on
    // (Ada, Blackwell: RTX 5090 / RTX PRO 6000) and caches the result.
    let arch = env::var("HB_CUDA_ARCH").unwrap_or_else(|_| "compute_75".into());
    let inc_optix = format!("-I{}", optix.display());
    let inc_local = "-Isrc/cuda".to_string();
    let msvc = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default() == "msvc";
    // nvcc runs the host compiler even for PTX. On Windows that is cl.exe, which is usually not on PATH outside a
    // Developer Prompt: hand nvcc the compiler (and its INCLUDE / LIB / PATH environment) the cc crate found.
    let host_cc = msvc.then(|| cc::Build::new().cpp(true).get_compiler());
    // The wavefront kernels ship as a fatbin with machine code for the common GPU generations (no driver JIT on the
    // first render: an agent's first call is not a multi-second stall), plus the PTX for newer ones.
    // NB_CUDA_SASS: comma-separated SM versions, default Turing, Ampere (RTX 30, A10), Ada (RTX 40, L4, L40S),
    // Blackwell (RTX 50, RTX PRO 6000); empty = PTX only (faster development builds).
    let sass: Vec<String> = env::var("NB_CUDA_SASS")
        .unwrap_or_else(|_| "75,86,89,120".into())
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
        .map(String::from)
        .collect();
    // Machine code is generated from the same compute_75 PTX the driver would JIT (code generated from a newer
    // virtual architecture was ~23% slower in the glass kernels on an RTX PRO 6000), plus that PTX itself.
    let virt = arch.trim_start_matches("compute_").to_string();
    let mut codes: Vec<String> = sass.iter().map(|sm| format!("sm_{sm}")).collect();
    codes.push(format!("compute_{virt}"));
    let fatbin_targets = vec![format!("-gencode=arch=compute_{virt},code=[{}]", codes.join(","))];
    let nvcc_ptx = |src: &str, out: PathBuf, defs: Vec<String>| {
        let fatbin = out.extension().is_some_and(|e| e == "fatbin");
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-O3", "--use_fast_math", "-std=c++17", "-lineinfo"]);
        if fatbin {
            cmd.arg("-fatbin").args(&fatbin_targets);
        } else {
            cmd.arg("-ptx").arg(format!("-arch={arch}"));
        }
        cmd.arg(&inc_optix).arg(&inc_local).args(&defs);
        if let Some(t) = &host_cc {
            if let Some(dir) = t.path().parent() {
                cmd.arg("-ccbin").arg(dir);
            }
            cmd.envs(t.get_envs());
        }
        let st = cmd.arg(src).arg("-o").arg(&out).status();
        match st {
            Ok(s) if s.success() => {}
            Ok(s) => panic!("nvcc failed on {src} ({s})"),
            Err(e) => panic!("could not run {}: {e}", nvcc.display()),
        }
    };
    // The OptiX module plus the wavefront kernels once per feature combination (alpha transparency, volume,
    // transmission: bits 0..2) and once more as the extended kernels for captured three.js scenes (variant 8:
    // image maps, camera background, source-light replay, depth fog; every switch read at run time), compiled in
    // parallel.
    std::thread::scope(|sc| {
        sc.spawn(|| nvcc_ptx("src/cuda/nb_pt.cu", out_dir.join("nb_pt.ptx"), Vec::new()));
        // OptiX compiles each module at run time (disk-cached), so the wavefront trace programs, the ideal-specular
        // guides and the diagnostic megakernel are separate modules, each compiled only when used.
        sc.spawn(|| {
            nvcc_ptx(
                "src/cuda/nb_pt.cu",
                out_dir.join("nb_pt_g.ptx"),
                vec!["-DNB_GUIDES".into()],
            )
        });
        sc.spawn(|| {
            nvcc_ptx(
                "src/cuda/nb_pt.cu",
                out_dir.join("nb_pt_mk.ptx"),
                vec!["-DNB_MEGAKERNEL".into(), "-DNB_GUIDES".into()],
            )
        });
        for v in 0..9u32 {
            let nvcc_ptx = &nvcc_ptx;
            let out_dir = &out_dir;
            sc.spawn(move || {
                let defs = if v == 8 {
                    vec!["-DNB_FC_X=1".to_string()]
                } else {
                    vec![
                        format!("-DNB_FC_T={}", v & 1),
                        format!("-DNB_FC_V={}", (v >> 1) & 1),
                        format!("-DNB_FC_S={}", (v >> 2) & 1),
                    ]
                };
                nvcc_ptx("src/cuda/nb_wf.cu", out_dir.join(format!("nb_wf_{v}.fatbin")), defs);
            });
        }
    });
    let mut b = cc::Build::new();
    b.cpp(true)
        .file("src/cuda/nb_host.cpp")
        .include(cuda.join("include"))
        .include(&optix)
        .include("src/cuda")
        .warnings(false);
    if msvc {
        b.flag("/std:c++17").flag("/EHsc");
    } else {
        b.flag("-std=c++17");
    }
    b.compile("nb_cuda_host");
    match env::var("CARGO_CFG_TARGET_OS").unwrap_or_default().as_str() {
        "linux" => println!("cargo:rustc-link-lib=dl"),
        // optix_stubs.h finds nvoptix.dll through the device registry (CM_* in cfgmgr32, Reg* in advapi32).
        "windows" => {
            println!("cargo:rustc-link-lib=cfgmgr32");
            println!("cargo:rustc-link-lib=advapi32");
        }
        _ => {}
    }
    println!("cargo:rustc-cfg=nb_cuda_built");
}
