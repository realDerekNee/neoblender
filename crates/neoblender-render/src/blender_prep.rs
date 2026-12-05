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
    if let Ok(d) = neoblender_ir::envvar::var("CACHE_DIR") {
        return PathBuf::from(d);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home).join(".cache/neoblender")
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
    let path = cache_dir().join("env").join(format!("{:016x}.hdr", h.finish()));
    if !path.is_file() {
        let map = EnvMap::from_environment(&unit);
        map.write_hdr(&path).ok()?;
    }
    Some(path)
}

/// Clone of `scene` with auto-framed cameras resolved and the world baked, ready for the bridge.
pub fn prepare_scene_for_blender(scene: &Scene, frame: &EvaluatedFrame, aspect: f64) -> Scene {
    let mut out = scene.clone();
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
