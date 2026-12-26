//! wasm32 stand-in for `oidn.rs`: there is no `dlopen` on `wasm32-unknown-unknown`, so OIDN is never
//! available and callers take their existing A-Trous fallback. Same public signatures as `oidn.rs`.

/// Which OIDN device is in use (always `None` on wasm32).
pub fn device_kind() -> Option<&'static str> {
    None
}

/// Always `None` on wasm32 (callers fall back to A-Trous).
pub fn denoise(
    _w: usize,
    _h: usize,
    _color: &[[f32; 3]],
    _albedo: Option<&[[f32; 3]]>,
    _normal: Option<&[[f32; 3]]>,
    _spp: u32,
) -> Option<Vec<[f32; 3]>> {
    None
}

/// Always `None` on wasm32.
pub fn denoise_on(
    _w: usize,
    _h: usize,
    _color: &[[f32; 3]],
    _albedo: Option<&[[f32; 3]]>,
    _normal: Option<&[[f32; 3]]>,
    _spp: u32,
    _gpu_ok: bool,
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    None
}

/// No-op on wasm32.
pub fn enable_gpu_assist() {}

/// No-op on wasm32.
pub fn disable_gpu_assist() {}

/// Always `None` on wasm32 (callers fall back to A-Trous).
#[allow(clippy::too_many_arguments)]
pub fn denoise_on_profile(
    _w: usize,
    _h: usize,
    _color: &[[f32; 3]],
    _albedo: Option<&[[f32; 3]]>,
    _normal: Option<&[[f32; 3]]>,
    _spp: u32,
    _gpu_ok: bool,
    _quality: bool,
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    None
}

/// Always `None` on wasm32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_scaled(
    _w: usize,
    _h: usize,
    _color: &[[f32; 3]],
    _albedo: Option<&[[f32; 3]]>,
    _normal: Option<&[[f32; 3]]>,
    _spp: u32,
    _policy: crate::pathtracer::OidnDevice,
    _quality: bool,
    _input_scale: Option<f32>,
    _still_seed: Option<u64>,
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    None
}
