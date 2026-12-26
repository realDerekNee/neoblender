//! Make the scene handed to the Blender bridge render the same image as NeoBlender's own path tracer.
//!
//! * Auto-framed cameras are resolved here (exactly the camera the path tracer uses) instead of being
//!   re-derived by the bridge with a different bounding box / FOV formula.
//! * Analytic world presets are baked into an equirectangular `.hdr` (the same pixels the path tracer
//!   importance-samples) and passed as `hdri_path`; the bridge loads and packs it into the `.blend`.

use crate::bvh::resolve_camera;
use crate::envmap::EnvMap;
use neoblender_ir::{EnvPreset, EvaluatedFrame, Scene};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

fn cache_dir() -> PathBuf {
    crate::cache_dir::neoblender_cache_dir()
}

/// Path of the baked world map for `scene.environment` (baking it on first use). `None` for solid colours
/// or user-provided HDRIs.
pub fn baked_world_hdr(scene: &Scene) -> Option<PathBuf> {
    let env = &scene.environment;
    if env.hdri_path.is_some() || env.preset == EnvPreset::Solid {
        return None;
    }
    let mut unit = env.clone();
    unit.strength = 1.0;
    let key = serde_json::to_string(&unit).ok()?;
    let mut h = DefaultHasher::new();
    key.hash(&mut h);
    "envmap-v1-1024x512".hash(&mut h);
    crate::cache_dir::math_profile().hash(&mut h);
    if env.preset == EnvPreset::Sky {
        neoblender_ir::sky::SKY_MODEL_VERSION.hash(&mut h);
    }
    let name = format!("{:016x}.hdr", h.finish());
    // The cache, else the temp directory: a cache the user cannot write (e.g. created by another account) must not
    // silently leave the bridge with its approximate gradient world, which lights the .blend differently.
    let mut map = None;
    let mut failed = Vec::new();
    for dir in [cache_dir().join("env"), std::env::temp_dir().join("neoblender-env")] {
        let path = dir.join(&name);
        if path.is_file() {
            return Some(path);
        }
        match map
            .get_or_insert_with(|| EnvMap::from_environment(&unit))
            .write_hdr(&path)
        {
            Ok(()) => return Some(path),
            Err(e) => failed.push(format!("{}: {e}", path.display())),
        }
    }
    eprintln!(
        "neoblender: could not bake the world map ({}); the .blend uses an approximate gradient world instead",
        failed.join("; ")
    );
    None
}

/// Clone of `scene` with auto-framed cameras resolved (a scene without a camera gets the auto-framed default) and
/// the world baked, ready for the bridge.
pub fn prepare_scene_for_blender(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> Scene {
    let mut out = scene.clone();
    if out.cameras.is_empty() {
        // No `cam(...)`: Blender gets the auto-framed default camera the path tracer renders from.
        out.cameras.push(scene.active_camera());
    }
    if let Some(cam) = out.cameras.first_mut() {
        if cam.auto_frame.is_some() {
            let (eye, target, _up, _) = resolve_camera(scene, frame, aspect, None);
            cam.position = eye.to_array();
            cam.target = target.to_array();
            cam.auto_frame = None;
        }
    }
    if let Some(p) = baked_world_hdr(scene) {
        out.environment.hdri_path = Some(p.to_string_lossy().to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scene_without_a_camera_gets_the_auto_framed_default() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script("part = box(1, 1, 1) | ground()", true).unwrap();
        let ev = neoblender_kernel::evaluate_frame(&s.scene, 0.0);
        let out = prepare_scene_for_blender(&s.scene, &ev, 16.0 / 9.0);
        assert_eq!(out.cameras.len(), 1);
        let c = &out.cameras[0];
        assert!(c.auto_frame.is_none(), "resolved, not re-derived by the bridge");
        assert_eq!((c.position, c.target), (ev.camera_pos, ev.camera_target));
    }
}
