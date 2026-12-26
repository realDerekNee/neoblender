//! Strict per-invocation AgX selection. The environment remains the
//! permissive fallback for existing render scripts.
use crate::destinations::Files;
use neoblender_render::ViewTransform;
use std::path::{Path, PathBuf};

pub(super) fn source(args: &[String]) -> Result<Option<&Path>, String> {
    let mut paths = args.iter().enumerate().filter(|(_, a)| *a == "--agx-lut");
    let Some((i, _)) = paths.next() else { return Ok(None) };
    if paths.next().is_some() {
        return Err("--agx-lut expects one file".into());
    }
    let path = args
        .get(i + 1)
        .filter(|arg| !arg.is_empty() && !arg.starts_with("--"))
        .ok_or("--agx-lut requires a value")?;
    Ok(Some(Path::new(path)))
}

pub(super) fn applies(view: ViewTransform) -> bool {
    matches!(view, ViewTransform::AgX | ViewTransform::AgXPunchy)
}

pub(super) fn load(path: &Path) -> Result<(), String> {
    neoblender_render::tonemap::init_agx_file(path)
        .map_err(|e| format!("invalid value for --agx-lut {}: {e}", path.display()))
}

/// A display table is an input too. Avoid clobbering it via an output
/// alias, also for existing scripts that set an environment override.
pub(super) fn protect(files: &mut Files, explicit: Option<&Path>) -> Result<(), String> {
    if let Some(path) = explicit {
        files.add("--agx-lut", path)?;
    } else if neoblender_ir::envvar::var_os("AGX_ANALYTIC").is_none() {
        if let Some(path) = neoblender_ir::envvar::var_os("AGX_LUT")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
        {
            files.add("NB_AGX_LUT", &path)?;
        }
    }
    Ok(())
}
