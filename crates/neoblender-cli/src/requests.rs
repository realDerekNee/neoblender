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

/// Transparent coverage is sampled by the native CPU still renderer.
pub(crate) fn film_background(
    transparent: bool,
    pathtrace: bool,
    device: &mut neoblender_render::RenderDevice,
) -> Result<neoblender_render::FilmBackground, String> {
    use neoblender_render::{FilmBackground, RenderDevice};
    if !transparent {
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
    Ok(FilmBackground::Transparent)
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
    tracing: bool,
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
    if explicit.is_some() && !tracing {
        return Err("seed requires CPU path tracing".into());
    }
    sampling_seed(explicit, device)
}

/// Explicit CPU sample patterns apply to stills, captures and video.
pub(crate) fn sampling_seed(
    explicit: Option<u32>,
    device: &mut neoblender_render::RenderDevice,
) -> Result<u64, String> {
    let Some(seed) = explicit else {
        return Ok(neoblender_render::PathTraceOptions::default().seed);
    };
    if *device == neoblender_render::RenderDevice::Gpu {
        return Err("seed requires CPU tracing and cannot be combined with an explicit GPU device".into());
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
