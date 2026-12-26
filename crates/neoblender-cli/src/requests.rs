//! Shared request validation for the stateful JSON frontends.
use neoblender_dsl::EditorSession;
use neoblender_ir::{ExpectReport, SceneDiff, SceneSummary};
use serde_json::Value;

pub(crate) fn flag(args: &Value, key: &str, default: bool) -> Result<bool, String> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("{key} must be a boolean")),
    }
}

pub(crate) fn contact_arg(args: &[String]) -> Result<Option<neoblender_render::ContactShadow>, String> {
    let mut positions = args
        .iter()
        .enumerate()
        .filter(|(_, a)| a.as_str() == "--contact-shadow");
    let Some((i, _)) = positions.next() else {
        return Ok(None);
    };
    let expected = "--contact-shadow expects one z,radius,opacity triple";
    if positions.next().is_some() {
        return Err(expected.into());
    }
    let mut values = args.get(i + 1).ok_or(expected)?.split(',');
    let mut number = || {
        values
            .next()
            .ok_or(expected)?
            .trim()
            .parse::<f64>()
            .map_err(|_| expected)
    };
    let (z, radius, opacity) = (number()?, number()?, number()?);
    if values.next().is_some() {
        return Err(expected.into());
    }
    contact_settings(z, radius, opacity)
        .map(Some)
        .map_err(|e| format!("--contact-shadow: {e}"))
}

fn contact_settings(z: f64, radius: f64, opacity: f64) -> Result<neoblender_render::ContactShadow, String> {
    // Reject out-of-range input before narrowing, including values that
    // round to exactly one or negative zero in single precision.
    if !(0.0..=1.0).contains(&opacity) {
        return Err("opacity must be in 0..=1".into());
    }
    neoblender_render::ContactShadow::new(z as f32, radius as f32, opacity as f32)
}

fn contact_option(value: &Value) -> Result<neoblender_render::ContactShadow, String> {
    let fields = value
        .as_object()
        .filter(|obj| obj.len() == 3)
        .ok_or("contact_shadow expects an object with z, radius and opacity")?;
    let number = |key: &str| {
        fields
            .get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("contact_shadow.{key} must be a number"))
    };
    contact_settings(number("z")?, number("radius")?, number("opacity")?).map_err(|e| format!("contact_shadow: {e}"))
}

/// Transparent coverage is sampled by the native CPU still renderer.
pub(crate) fn film_background(
    transparent: bool,
    contact: Option<neoblender_render::ContactShadow>,
    pathtrace: bool,
    device: &mut neoblender_render::RenderDevice,
) -> Result<neoblender_render::FilmBackground, String> {
    use neoblender_render::{FilmBackground, RenderDevice};
    if !transparent {
        if contact.is_some() {
            return Err("contact_shadow (--contact-shadow) requires transparent film (--transparent)".into());
        }
        return Ok(FilmBackground::Scene);
    }
    if !pathtrace {
        return Err(
            "transparent film requires a path-traced still (--pathtrace) without --lightmix or --revert".into(),
        );
    }
    if *device == RenderDevice::Gpu {
        return Err("transparent film requires CPU tracing with --device cpu or auto".into());
    }
    *device = RenderDevice::Cpu;
    Ok(contact.map_or(FilmBackground::Transparent, FilmBackground::Contact))
}

/// Shared by the stateful JSON frontends. Validate before any render,
/// file write or capture, including a conflicting explicit GPU request.
pub(crate) fn render_options(
    scene: &neoblender_ir::Scene,
    args: &Value,
    mode: &str,
    (w, h): (u32, u32),
) -> Result<(neoblender_render::FilmBackground, neoblender_render::PathTraceOptions), String> {
    use neoblender_render::PathTraceOptions;
    let quality = args
        .get("quality")
        .map(|v| v.as_str().ok_or("quality must be a string"))
        .transpose()?;
    let quality_spp = match quality {
        Some(q) => Some(
            neoblender_render::quality_samples(q)
                .ok_or_else(|| format!("quality '{q}': use draft, preview or final"))?,
        ),
        None => None,
    };
    let samples_arg = number(args, "samples")?.or(quality_spp);
    let samples = samples_arg.unwrap_or(if matches!(mode, "pathtrace" | "relight") {
        neoblender_render::PREVIEW_SPP
    } else if mode == "shots" {
        neoblender_render::quality_samples("draft").unwrap_or(4)
    } else {
        neoblender_render::BLENDER_SPP
    });
    // The scene's grade (from shot(...)) unless the call names a view transform or an exposure.
    let look = args
        .get("look")
        .map(|v| v.as_str().ok_or("look must be a view transform name"))
        .transpose()?;
    let exposure = args
        .get("exposure")
        .map(|v| {
            v.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite())
                .ok_or("exposure must be finite")
        })
        .transpose()?;
    let (view, exposure) = crate::studio_shots::display_settings(scene, look, exposure)?;
    let denoise = flag(args, "denoise", true)?;
    let mut device = args
        .get("device")
        .map(|v| {
            v.as_str()
                .and_then(neoblender_render::RenderDevice::parse)
                .ok_or("device must be auto, cpu or gpu")
        })
        .transpose()?
        .unwrap_or_default();
    let transparent = flag(args, "transparent", false)?;
    if transparent && mode != "pathtrace" {
        return Err("transparent requires pathtrace mode".into());
    }
    let contact = args.get("contact_shadow").map(contact_option).transpose()?;
    let background = film_background(transparent, contact, mode == "pathtrace", &mut device)?;
    let seed = request_seed(args, mode, &mut device)?;
    let requested_glass = number(args, "glass_samples")?;
    if requested_glass.is_some() && !matches!(mode, "pathtrace" | "relight") {
        return Err("glass_samples requires pathtrace or relight mode".into());
    }
    let glass_samples = glass_budget(requested_glass, samples, "glass_samples", &mut device)?;
    let opts = PathTraceOptions {
        width: w,
        height: h,
        samples,
        glass_samples,
        seed,
        denoise,
        view,
        exposure,
        device,
        ..PathTraceOptions::default()
    };
    Ok((background, opts))
}

pub(crate) fn frame(args: &Value) -> Result<Option<f64>, String> {
    args.get("frame")
        .map(|v| {
            v.as_f64()
                .filter(|f| f.is_finite())
                .ok_or_else(|| "frame must be a finite number".to_owned())
        })
        .transpose()
}

pub(crate) fn number(args: &Value, key: &str) -> Result<Option<u32>, String> {
    args.get(key)
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n != 0)
                .ok_or_else(|| format!("{key} must be a positive 32-bit integer"))
        })
        .transpose()
}

/// Unlike sample counts, zero is a valid seed. Parse the JSON value
/// before converting so negative and out-of-range seeds cannot wrap.
pub(crate) fn request_seed(
    args: &Value,
    mode: &str,
    device: &mut neoblender_render::RenderDevice,
) -> Result<u64, String> {
    let explicit = args
        .get("seed")
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("seed must be an unsigned 32-bit integer")
        })
        .transpose()?;
    if explicit.is_some() && !matches!(mode, "pathtrace" | "relight") {
        return Err("seed requires path tracing".into());
    }
    sampling_seed(explicit, device, mode == "pathtrace")
}

/// Auto preserves the CPU sample pattern. An explicitly selected GPU
/// receives the native path tracing seed directly, including zero.
pub(crate) fn sampling_seed(
    explicit: Option<u32>,
    device: &mut neoblender_render::RenderDevice,
    gpu_native: bool,
) -> Result<u64, String> {
    let Some(seed) = explicit else {
        return Ok(neoblender_render::PathTraceOptions::default().seed);
    };
    if *device == neoblender_render::RenderDevice::Gpu {
        if gpu_native {
            return Ok(u64::from(seed));
        }
        return Err("seed requires CPU tracing for LightMix, light groups and imported Three.js movies".into());
    }
    *device = neoblender_render::RenderDevice::Cpu;
    Ok(u64::from(seed))
}

pub(crate) fn glass_budget(
    requested: Option<u32>,
    samples: u32,
    name: &str,
    device: &mut neoblender_render::RenderDevice,
) -> Result<u32, String> {
    let Some(n) = requested else { return Ok(0) };
    if n < samples {
        return Err(format!(
            "invalid value for {name} ({n}), expected at least the regular sample count ({samples})"
        ));
    }
    if n == samples {
        return Ok(0);
    }
    if *device == neoblender_render::RenderDevice::Gpu {
        return Err(format!(
            "{name} requires CPU tracing and cannot be combined with an explicit GPU device"
        ));
    }
    *device = neoblender_render::RenderDevice::Cpu;
    Ok(n)
}

/// Reject unavailable explicit devices before any companion output. Keep the
/// automatic device lazy so it can still fall back to the CPU.
pub(crate) fn check_still_device(device: neoblender_render::RenderDevice) -> Result<(), String> {
    if device == neoblender_render::RenderDevice::Gpu && neoblender_render::gpu_device_name().is_none() {
        return Err("no GPU backend available for path-traced still".into());
    }
    Ok(())
}

/// Called only after validating an explicit GPU movie. Automatic devices
/// retain the renderer's fallback, and CUDA has no Metal network limit.
pub(crate) fn check_gpu_movie_size(
    size: (u32, u32),
    mode: neoblender_render::VideoMode,
    options: neoblender_render::VideoOptions,
    scene: &neoblender_ir::Scene,
    range: &neoblender_render::video::VideoRange,
    out: &std::path::Path,
) -> Result<(), String> {
    check_movie_filter_size(
        size,
        mode,
        options,
        MovieClip {
            range,
            has_visibility: !scene.ray_visibility.is_empty(),
            gif: out.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gif")),
        },
        || {
            // The device was probed by validate_filter. Only a dual-backend
            // build needs to disambiguate the selected GPU.
            cfg!(target_os = "macos")
                && (!cfg!(feature = "cuda") || neoblender_render::diagnostics(false)["gpu"]["backend"] == "metal")
        },
        |key| neoblender_ir::envvar::var(key).ok(),
        || {
            neoblender_render::video::validate_metal_shot(
                scene,
                range,
                size.0,
                size.1,
                options.shutter,
                neoblender_render::RenderDevice::Gpu,
            )
        },
    )
}

struct MovieClip<'a> {
    range: &'a neoblender_render::video::VideoRange,
    has_visibility: bool,
    gif: bool,
}

fn check_movie_filter_size(
    (width, height): (u32, u32),
    mode: neoblender_render::VideoMode,
    options: neoblender_render::VideoOptions,
    clip: MovieClip<'_>,
    metal: impl FnOnce() -> bool,
    env: impl Fn(&str) -> Option<String>,
    validate_shot: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let neoblender_render::VideoMode::PathTrace { samples, denoise } = mode else {
        return Ok(());
    };
    // Keep in sync with render::pathtracer::NN_MAX_PIXELS. The bound is
    // area, so e.g. a 3840x1200 panorama still fits in a single pass.
    const NN_MAX_PIXELS: u64 = 2160 * 2160;
    let pixels = u64::from(width) * u64::from(height);
    let shot = denoise && !clip.gif && options.temporal_stability && env("ANIM_SHOT").is_some_and(|s| s != "0");
    let transport = env("ANIM_TRANSPORT").is_some();
    let oversized = denoise && width >= 4 && height >= 4 && pixels > NN_MAX_PIXELS;
    if !(shot || transport || oversized) || !metal() {
        return Ok(());
    }
    // These conditions mirror video::render_clip, including routes that
    // bypass the resident filter or cannot be combined with one another.
    let filter = env("DENOISER").unwrap_or_default().to_ascii_lowercase();
    let disabled = matches!(filter.as_str(), "none" | "off" | "0");
    let video = env("VIDEO_DENOISE");
    let stills = options.shutter <= 1e-4 && (video.as_deref() == Some("still") || clip.has_visibility);
    let temporal = options.shutter <= 1e-4
        && options.temporal_stability
        && samples >= 8
        && denoise
        && !disabled
        && video.as_deref() == Some("temporal");
    if transport && (clip.gif || shot || !denoise || options.shutter != 0.) {
        return Err("transport requires an isolated, denoised Metal video with zero shutter".into());
    }
    if (shot || transport) && (stills || temporal) {
        return Err("select only one of NB_VIDEO_DENOISE, NB_ANIM_SHOT or NB_ANIM_TRANSPORT".into());
    }
    if shot {
        // The atlas can exceed the film by a camera-dependent amount.
        // Run the renderer's layout even for a small output frame.
        return validate_shot();
    }
    if transport {
        if width < 4 || height < 4 || pixels > 4_194_304 {
            return Err("Metal transport needs 4x4 to 4M pixels".into());
        }
        return Ok(());
    }
    // Match denoise_disabled_by_env and explicit_video_filter. The resident
    // animation network is used at every spp unless a separate filter is requested.
    if disabled || matches!(filter.as_str(), "oidn" | "quality" | "atrous" | "a-trous" | "guided") {
        return Ok(());
    }
    if temporal {
        // video_temporal::render delegates cuts shorter than three frames
        // to render_stills, even if a longer source timeline is available.
        if clip.range.frames().clone().nth(2).is_none()
            || !matches!(filter.as_str(), "metal-nn" | "metal_nn" | "metalnn" | "nn" | "metal")
        {
            return Ok(());
        }
    } else if stills {
        return Ok(());
    }
    Err(format!(
        "Metal NN animation denoising at {width}x{height} exceeds the single-pass limit of {NN_MAX_PIXELS} pixels (2160x2160). Reduce the frame size, set NB_DENOISER=oidn or use --no-denoise."
    ))
}

pub(crate) fn studio_samples(args: &Value, studio: bool) -> Result<neoblender_render::StudioSamples, String> {
    let Some(samples) = number(args, "studio_samples")? else {
        return Ok(neoblender_render::StudioSamples::One);
    };
    if !studio {
        return Err("studio_samples requires a Studio preview or filmstrip".into());
    }
    neoblender_render::StudioSamples::try_from(samples).map_err(String::from)
}

/// Packed RGBA offsets and several per-frame kernels use 32-bit indices.
pub(crate) fn check_image(width: u32, height: u32) -> Result<(), String> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > u64::from(u32::MAX) / 4 {
        return Err(format!("invalid value for image dimensions {width} by {height}"));
    }
    Ok(())
}

pub(crate) fn size(args: &Value, defaults: (u32, u32)) -> Result<(u32, u32), String> {
    let w = number(args, "width")?.unwrap_or(defaults.0);
    let h = number(args, "height")?.unwrap_or(defaults.1);
    check_image(w, h)?;
    Ok((w, h))
}

pub(crate) struct Edit {
    pub reset: bool,
    pub pose: Option<neoblender_ir::EvaluatedFrame>,
    pub summary: SceneSummary,
    pub diff: SceneDiff,
    pub expectation: Option<ExpectReport>,
}

/// A rejected edit must leave both the scene and its DSL variables intact.
/// HTTP defaults to replacing a scene, while MCP defaults to incremental edits.
pub(crate) fn evaluate(session: &mut EditorSession, args: &Value, reset_default: bool) -> Result<Edit, String> {
    let code = args
        .get("code")
        .and_then(Value::as_str)
        .ok_or("missing 'code' string")?;
    let reset = flag(args, "reset", reset_default)?;
    let guard = flag(args, "require_expect", false)?;
    let requested = frame(args)?;
    let mut pose = None;
    let mut expectation = None;
    let (mut summary, diff) = session.eval_script_checked(code, reset, |candidate| {
        pose = requested.map(|f| neoblender_kernel::evaluate_frame(&candidate.scene, f));
        expectation = match &pose {
            Some(ev) => candidate.verify_at(ev),
            None => candidate.verify_expectations(None),
        };
        if guard {
            neoblender_dsl::require_expect(expectation.as_ref())?;
        }
        Ok(())
    })?;
    if let Some(ev) = &pose {
        summary.set_frame_bounds(ev);
    }
    Ok(Edit {
        pose,
        reset,
        summary,
        diff,
        expectation,
    })
}

#[test]
fn movie_filter_size_checks_metal_area_without_allocating_frames_or_probing_devices() {
    use neoblender_render::{VideoMode, VideoOptions};

    let opts = VideoOptions::default();
    let mode = VideoMode::PathTrace {
        samples: 128,
        denoise: true,
    };
    let check = |size, mode, metal, filter: &str| {
        check_movie_filter_size(
            size,
            mode,
            opts,
            MovieClip {
                range: &(0u32..=2).into(),
                has_visibility: false,
                gif: false,
            },
            || metal,
            |key| (key == "DENOISER").then(|| filter.to_owned()),
            || panic!("unexpected shot planning"),
        )
    };
    let large = (3840, 2160);
    for size in [(2160, 2160), (4320, 1080), (2_000_000, 3)] {
        check(size, mode, true, "").unwrap();
    }
    check(large, mode, false, "").unwrap(); // CUDA
    check(large, VideoMode::Studio, true, "").unwrap();
    check(
        large,
        VideoMode::PathTrace {
            samples: 8,
            denoise: false,
        },
        true,
        "nn",
    )
    .unwrap();
    for filter in ["none", "OFF", "0", "OIDN", "quality", "atrous", "a-trous", "Guided"] {
        check(large, mode, true, filter).unwrap();
    }
    for filter in ["", "METAL-NN", "nn", "unknown"] {
        let err = check((2161, 2160), mode, true, filter).unwrap_err();
        assert!(
            err.contains("Metal NN") && err.contains("2161x2160") && err.contains("4665600"),
            "{err}"
        );
    }
}

#[test]
fn movie_filter_size_follows_the_selected_video_path() {
    use neoblender_render::{VideoMode, VideoOptions};

    let check = |options, visibility, samples, settings: &[(&str, &str)]| {
        check_movie_filter_size(
            (3840, 2160),
            VideoMode::PathTrace { samples, denoise: true },
            options,
            MovieClip {
                range: &(0u32..=2).into(),
                has_visibility: visibility,
                gif: false,
            },
            || true,
            |key| {
                settings
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, value)| value.to_string())
            },
            || panic!("unexpected shot planning"),
        )
    };
    let opts = VideoOptions {
        shutter: 0.,
        temporal_stability: true,
        ..Default::default()
    };
    let blur = VideoOptions { shutter: 0.5, ..opts };
    let still = [("VIDEO_DENOISE", "still")];
    let temporal = [("VIDEO_DENOISE", "temporal")];
    check(opts, true, 4, &[]).unwrap();
    check(opts, false, 4, &still).unwrap();
    check(opts, false, 8, &temporal).unwrap();
    assert!(check(blur, true, 4, &still).is_err());
    assert!(check(opts, false, 7, &temporal).is_err());
    assert!(check(opts, false, 8, &[temporal[0], ("DENOISER", "metal")]).is_err());
    for route in ["still", "temporal"] {
        let conflict = [("ANIM_SHOT", "1"), ("VIDEO_DENOISE", route)];
        assert!(check(opts, false, 8, &conflict)
            .unwrap_err()
            .contains("NB_VIDEO_DENOISE"));
    }
    assert!(check(opts, false, 4, &[("ANIM_TRANSPORT", "1")])
        .unwrap_err()
        .contains("transport"));
}

#[test]
fn shot_preflight_propagates_planner_errors_even_for_small_films() {
    use neoblender_render::{VideoMode, VideoOptions};

    // The renderer owns the geometry tests. Every active shot must reach it,
    // including undersized outputs and films whose expanded atlas might not fit.
    let check = |size, result| {
        check_movie_filter_size(
            size,
            VideoMode::PathTrace {
                samples: 8,
                denoise: true,
            },
            VideoOptions::default(),
            MovieClip {
                range: &(0u32..=2).into(),
                has_visibility: false,
                gif: false,
            },
            || true,
            |key| (key == "ANIM_SHOT").then(|| "1".to_owned()),
            || result,
        )
    };
    for size in [(2, 8), (96, 64), (2560, 1440), (3840, 2160)] {
        assert_eq!(
            check(size, Err("planner rejected shot".into())).unwrap_err(),
            "planner rejected shot"
        );
    }
    check((96, 64), Ok(())).unwrap();
}

#[test]
fn forced_temporal_nn_uses_the_selected_cut_length() {
    use neoblender_render::{VideoMode, VideoOptions};

    let timeline = neoblender_ir::Timeline {
        end_frame: 24,
        ..Default::default()
    };
    let check = |cut, video: &str| {
        let range = crate::movie_interval(&timeline, cut).unwrap();
        check_movie_filter_size(
            (2162, 2160),
            VideoMode::PathTrace {
                samples: 8,
                denoise: true,
            },
            VideoOptions::default(),
            MovieClip {
                range: &range,
                has_visibility: false,
                gif: false,
            },
            || true,
            |key| match key {
                "VIDEO_DENOISE" => Some(video.to_owned()),
                "DENOISER" => Some("metal".to_owned()),
                _ => None,
            },
            || panic!("unexpected shot planning"),
        )
    };
    for cut in ["0:0", "12:13"] {
        check(cut, "temporal").unwrap();
        check(cut, "still").unwrap();
    }
    assert!(check("12:14", "temporal").unwrap_err().contains("Metal NN"));
}

#[test]
fn explicit_gpu_seed_is_preserved_on_json_pathtraces() {
    use neoblender_render::RenderDevice;
    for seed in [0, 1, u32::MAX] {
        let args = serde_json::json!({"seed":seed});
        let mut device = RenderDevice::Gpu;
        assert_eq!(request_seed(&args, "pathtrace", &mut device).unwrap(), u64::from(seed));
        assert_eq!(device, RenderDevice::Gpu);
        assert!(request_seed(&args, "relight", &mut device).is_err());
        assert!(sampling_seed(Some(seed), &mut device, false).is_err());
        assert!(glass_budget(Some(8), 4, "--glass-samples", &mut device).is_err());
        assert!(film_background(true, None, true, &mut device).is_err());
        let mut auto = RenderDevice::Auto;
        assert_eq!(request_seed(&args, "pathtrace", &mut auto).unwrap(), u64::from(seed));
        assert_eq!(auto, RenderDevice::Cpu);
    }
}
