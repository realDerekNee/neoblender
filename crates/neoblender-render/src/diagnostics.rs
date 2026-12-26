//! Environment report for agents and setup scripts (`neoblender doctor`, MCP `nb_doctor`): which device the path
//! tracer will use and why, which denoisers loaded, what falls back to the CPU, and optionally compiling the GPU
//! kernels ahead of the first render.

use serde_json::{json, Value};

/// Machine-readable state of the renderer on this machine. `warm` compiles every GPU kernel variant now (the first
/// render that needs a variant otherwise pays for it once; the result stays in the driver / OptiX disk caches).
pub fn diagnostics(warm: bool) -> Value {
    let mut notes: Vec<String> = Vec::new();
    let forced_cpu = crate::RenderDevice::Auto.resolve() == crate::RenderDevice::Cpu;
    if forced_cpu {
        notes.push("NB_DEVICE/HB_DEVICE=cpu: the GPU tracer is disabled by the environment".into());
    }

    // Only the Metal / NVIDIA blocks below fill it in.
    #[cfg_attr(not(any(target_os = "macos", feature = "cuda")), allow(unused_mut))]
    let mut gpu = json!({ "backend": Value::Null, "name": Value::Null });
    #[cfg(target_os = "macos")]
    if crate::metal_pt::disabled() {
        notes.push("NB_DISABLE_METAL=1 disables the Metal tracer and denoisers for this process".into());
    } else if let Some(name) = crate::metal_pt::device_name() {
        gpu = json!({ "backend": "metal", "name": name });
        if warm {
            let t = std::time::Instant::now();
            match crate::metal_nn::prewarm() {
                Ok(_) => gpu["warm_ms"] = json!((t.elapsed().as_secs_f64() * 1e4).round() / 10.0),
                Err(e) => gpu["warm_error"] = json!(e.to_string()),
            }
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    let _ = warm;
    #[cfg(feature = "cuda")]
    if gpu["backend"].is_null() {
        match crate::cuda_pt::status() {
            Ok(name) => {
                gpu = json!({ "backend": "optix", "name": name });
                if warm {
                    match crate::cuda_pt::prewarm_all() {
                        Ok(ms) => gpu["warm_ms"] = json!((ms * 10.0).round() / 10.0),
                        Err(e) => gpu["warm_error"] = json!(e),
                    }
                }
            }
            Err(e) => {
                gpu["nvidia_error"] = json!(e);
                notes.push(format!("NVIDIA backend unavailable: {e}"));
            }
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    notes.push("this build has no GPU tracer (macOS Metal, or `--features cuda` for NVIDIA)".into());
    if gpu["backend"].is_null() && !forced_cpu {
        notes.push("path tracing runs on the CPU".into());
    }

    let gpu_denoiser = match gpu["backend"].as_str() {
        Some("metal") => Some("metal-nn"),
        Some("optix") => Some("optix"),
        _ => None,
    };
    #[cfg(feature = "cuda")]
    let oidn_gpu = gpu["backend"] == "optix" && crate::cuda_pt::oidn_cuda_ready();
    #[cfg(not(feature = "cuda"))]
    let oidn_gpu = false;
    let oidn_cpu = crate::oidn::device_kind();
    if oidn_cpu.is_none() {
        notes.push(
            "Intel OIDN not found: CPU renders use the A-Trous denoiser (set NEOBLENDER_BLENDER to a Blender install, \
             which ships OIDN)"
                .into(),
        );
    }
    let agx = crate::tonemap::agx_lut().is_some();
    if !agx {
        notes.push(
            "Using analytic AgX. For a table, unset NB_AGX_ANALYTIC and point NB_AGX_LUT to AgX_Base_sRGB.cube.".into(),
        );
    }
    let adaptive = crate::adaptive::Adaptive::new(1024, crate::adaptive::DEFAULT_THRESHOLD, 0).map(|a| {
        json!({ "noise_threshold": (crate::adaptive::DEFAULT_THRESHOLD as f64 * 1e6).round() / 1e6,
                          "min_samples": a.min_samples,
                          "first_check_spp": a.first_check(), "step": a.step })
    });
    json!({
        "engine": "neoblender",
        "version": env!("CARGO_PKG_VERSION"),
        "platform": { "os": std::env::consts::OS, "arch": std::env::consts::ARCH },
        "gpu": gpu,
        "denoisers": { "gpu": gpu_denoiser, "oidn_gpu": oidn_gpu, "oidn_cpu": oidn_cpu },
        "agx_lut": agx,
        "agx_profile": crate::tonemap::agx_profile(crate::ViewTransform::AgX),
        "cache_dir": crate::cache_dir::neoblender_cache_dir().to_string_lossy(),
        "adaptive_sampling": {
            "default": "on for denoised stills, off for --no-denoise (NB_ADAPTIVE=off|<threshold>|auto)",
            "cycles_criterion": adaptive,
        },
        // Scene features the GPU tracer hands to the CPU tracer on this machine.
        "cpu_only_features": if gpu["backend"] == "metal" {
            json!(["anisotropic GGX", "native procedural node graphs"])
        } else {
            json!([])
        },
        "notes": notes,
    })
}
