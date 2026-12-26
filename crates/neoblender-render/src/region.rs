//! Region renders: path-trace one rectangle of the frame again and lay it into the last render.
//!
//! The design follows angelo's "Render a region over the last render" (call-me-sensei-app/angelo, GPL-3.0; only
//! the idea was borrowed, no angelo code was looked at or copied, see THIRD_PARTY_NOTICES.md): only the region is
//! traced again, outside it the image stays bit-identical, the last render is left as it was when the region
//! render fails, and the replaced pixels are kept so the region can be reverted.
//!
//! What makes the region match a full render of the same scene:
//!
//! * every backend traces a pixel window ([`PathTraceOptions::window`]): camera rays and per-pixel samplers use
//!   frame coordinates and sample batches follow the whole frame, so each pixel's raw samples are the full render's;
//! * the window is the region plus a margin, cropped away before compositing: the denoiser is not local (OIDN's
//!   UNet sees about 100 px around a pixel; A-Trous 31 px) and adaptive sampling's neighbour rule moves one pixel
//!   per convergence check. Window edges are aligned to the UNet's 16-pixel pooling grid;
//! * the denoiser runs at the full frame's input scale (its autoexposure, which is measured over the whole
//!   frame), taken from the record kept of the last render ([`remember`]);
//! * the display transform is per pixel. The subsequent look gets its own margin for chromatic
//!   aberration, halation and grain. Bloom and the optional full-frame guided chroma correction are
//!   refused because a cropped render cannot reproduce them.
//!
//! Records: after every still path-trace the CLI and MCP call [`remember`], which keeps a small JSON file
//! (`<cache>/renders/<pixel hash>.json`: size, samples, view, camera, device, denoiser and its input scale). A region
//! render looks the last render up by its pixels, refuses when settings differ and denoises with the recorded
//! scale. Without a record (a picture from elsewhere) only the size is checked and the scale is measured on the
//! window, which can leave a faint seam.

use crate::bvh::resolve_camera;
use crate::image::{ImageBuffer, PngBands};
use crate::pathtracer::{FilmBackground, PathTraceOptions, PathTraceStats, PixelRect, RenderDevice};
use neoblender_ir::{EvaluatedFrame, Scene};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Margin (pixels) around the region for OIDN's UNet (the Metal network and OIDN itself): an output pixel depends
/// on input pixels up to 94 px away (3x3 convolutions on five levels, four 2x2 poolings and upsamplings), so 96 px
/// leaves the region's denoised pixels exactly as in the full frame.
pub const UNET_MARGIN: u32 = 96;
/// OIDN's accurate mode ("oidn-quality") first denoises albedo and normal with the same network: twice the reach.
pub const UNET_PREFILTER_MARGIN: u32 = 192;
/// Margin for the A-Trous fallback: 4 passes of a 5-tap kernel at steps 1, 2, 4, 8 (30 px) plus the 3x3 despike.
pub const ATROUS_MARGIN: u32 = 32;
/// Window edges inside the frame snap to this grid (the UNet pools four times by 2).
const ALIGN: u32 = 16;
/// Records kept in the cache (oldest removed first).
const MAX_RECORDS: usize = 256;
/// PNG text keyword of the revert file.
const PREV_KEY: &str = "neoblender-region";

fn guided_chroma_requested() -> bool {
    neoblender_ir::envvar::var("STILL_GUIDED_CHROMA").as_deref() == Ok("1")
}

/// Check full-frame effects before a caller starts writing companion outputs.
pub fn validate_region_effects() -> Result<(), String> {
    if guided_chroma_requested() {
        return Err("NB_STILL_GUIDED_CHROMA=1 requires a full frame and cannot be combined with --region".into());
    }
    Ok(())
}

/// What a region render did.
#[derive(Debug, Clone)]
pub struct RegionReport {
    /// The region laid into the image.
    pub region: PixelRect,
    /// The pixels traced: the region, its margin, aligned and clamped to the frame.
    pub window: PixelRect,
    pub margin: u32,
    pub stats: PathTraceStats,
    /// Pixels of the region that changed.
    pub changed: usize,
    /// The image the region was laid into.
    pub base: PathBuf,
    /// Where the replaced pixels were kept (`--revert` puts them back).
    pub prev: PathBuf,
    /// Whether the last render's record held its denoiser scale (reused for the region).
    pub recorded: bool,
    pub warnings: Vec<String>,
}

/// Parse `x,y,w,h`: pixels, or fractions of the frame when any value has a decimal point (`0.25,0.25,0.5,0.5`).
/// The rectangle is clamped to the frame; an empty one is an error.
pub fn parse_region(s: &str, width: u32, height: u32) -> Result<PixelRect, String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    let bad = || {
        format!("--region expects x,y,w,h in pixels or fractions (e.g. 120,80,320,200 or 0.25,0.2,0.5,0.4), got `{s}`")
    };
    if parts.len() != 4 {
        return Err(bad());
    }
    let v: Vec<f64> = parts
        .iter()
        .map(|p| p.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0))
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    let (x, y, w, h) = if parts.iter().any(|p| p.contains('.')) {
        if v.iter().any(|&f| f > 1.0) {
            return Err(format!("{}: fractions must be between 0 and 1", bad()));
        }
        let (fw, fh) = (width as f64, height as f64);
        let x0 = (v[0] * fw).floor();
        let y0 = (v[1] * fh).floor();
        let x1 = ((v[0] + v[2]) * fw).ceil().min(fw);
        let y1 = ((v[1] + v[3]) * fh).ceil().min(fh);
        (x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
    } else {
        if v.iter().any(|f| f.fract() != 0.0) {
            return Err(bad());
        }
        (v[0], v[1], v[2], v[3])
    };
    clamp_rect(x, y, w, h, width, height)
        .ok_or_else(|| format!("--region {s} has no pixels inside the {width}x{height} frame"))
}

fn clamp_rect(x: f64, y: f64, w: f64, h: f64, width: u32, height: u32) -> Option<PixelRect> {
    let x0 = x.min(width as f64) as u32;
    let y0 = y.min(height as f64) as u32;
    let x1 = (x + w).min(width as f64) as u32;
    let y1 = (y + h).min(height as f64) as u32;
    (x1 > x0 && y1 > y0).then_some(PixelRect {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    })
}

/// Margin for a denoiser ("metal-nn", "oidn*", "optix", "atrous", "guided", "none") and the number of adaptive-sampling
/// convergence checks. `NB_REGION_MARGIN=<px>` replaces the denoiser part (measurements).
pub fn margin_for(denoiser: &str, adaptive_checks: u32) -> u32 {
    let base = neoblender_ir::envvar::var("REGION_MARGIN")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(match denoiser {
            "none" => 0,
            "atrous" | "guided" => ATROUS_MARGIN,
            "oidn-quality" | "oidn-quality-metal" => UNET_PREFILTER_MARGIN,
            _ => UNET_MARGIN,
        });
    base.saturating_add(adaptive_checks)
}

/// Convergence checks adaptive sampling makes in a still of `spp` samples (each lets the neighbour rule reach one
/// pixel further).
pub(crate) fn adaptive_checks(spp: u32, denoise: bool) -> u32 {
    crate::adaptive::Adaptive::for_still(spp, denoise).map_or(0, |a| a.checks_before(spp))
}

/// The traced window: `region` grown by `margin`, edges inside the frame snapped outward to the 16-pixel grid.
pub fn window_for(region: PixelRect, margin: u32, width: u32, height: u32) -> PixelRect {
    let lo = |v: u32| (v.saturating_sub(margin) / ALIGN) * ALIGN;
    let hi = |v: u32, max: u32| v.saturating_add(margin).div_ceil(ALIGN).saturating_mul(ALIGN).min(max);
    let (x0, y0) = (lo(region.x).min(width), lo(region.y).min(height));
    let (x1, y1) = (
        hi(region.x.saturating_add(region.w), width),
        hi(region.y.saturating_add(region.h), height),
    );
    PixelRect {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    }
}

/// The `rect` part of `img`.
pub fn crop(img: &ImageBuffer, rect: PixelRect) -> ImageBuffer {
    let mut out = ImageBuffer::new(rect.w, rect.h, [0; 4]);
    let (sw, row) = (img.width as usize * 4, rect.w as usize * 4);
    for y in 0..rect.h as usize {
        let s = (rect.y as usize + y) * sw + rect.x as usize * 4;
        out.rgba[y * row..(y + 1) * row].copy_from_slice(&img.rgba[s..s + row]);
    }
    out
}

/// Copy `patch` into `base` at (`at.x`, `at.y`); every other pixel is left as it was. Returns how many pixels of
/// the patch differ from what they replace.
pub fn composite(base: &mut ImageBuffer, patch: &ImageBuffer, at: PixelRect) -> usize {
    assert!(patch.width == at.w && patch.height == at.h && at.x + at.w <= base.width && at.y + at.h <= base.height);
    let (bw, row) = (base.width as usize * 4, at.w as usize * 4);
    let mut changed = 0;
    for y in 0..at.h as usize {
        let d = (at.y as usize + y) * bw + at.x as usize * 4;
        let (dst, src) = (&mut base.rgba[d..d + row], &patch.rgba[y * row..(y + 1) * row]);
        changed += dst
            .chunks_exact(4)
            .zip(src.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        dst.copy_from_slice(src);
    }
    changed
}

/// 64-bit hash of an image's size and pixels (FNV-1a over 8-byte words): the key of its render record.
pub fn pixel_hash(img: &ImageBuffer) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((img.width as u64) << 32 | img.height as u64);
    let words = img.rgba.chunks_exact(8);
    let tail = words.remainder();
    for c in words {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in tail {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// How a picture was rendered, as far as a region render must reproduce it.
fn settings(scene: &Scene, frame: &EvaluatedFrame, opts: &PathTraceOptions, background: FilmBackground) -> Value {
    let (w, h) = (opts.width.max(1), opts.height.max(1));
    let aspect = w as f64 / h as f64;
    let (eye, target, up, cam) = resolve_camera(scene, frame, aspect, None);
    let denoise = opts.denoise && w >= 4 && h >= 4 && !crate::pathtracer::denoise_disabled_by_env();
    let spp = opts.samples.max(1);
    json!({
        "width": w,
        "height": h,
        "samples": spp,
        "glass_samples": (opts.glass_samples > spp).then_some(opts.glass_samples),
        "transparent": background.is_transparent().then_some(true),
        "contact_shadow": background.contact_shadow().map(|s| s.parameters()),
        "max_bounces": opts.max_bounces.max(1),
        // Explicit scene settings affect transport across the entire
        // frame. Imported Cycles values take precedence over DSL pins.
        "cycles": scene.cycles,
        "render_settings": (scene.cycles.is_none() && !scene.render_settings.is_default())
            .then_some(scene.render_settings),
        "denoise": denoise,
        // A later process may have unset the flag when it opens this still.
        "guided_chroma": guided_chroma_requested().then_some(true),
        "view": format!("{:?}", opts.view),
        "agx_profile": crate::tonemap::agx_profile(opts.view),
        "exposure": opts.exposure,
        "seed": opts.seed,
        "contour_revision": crate::denoiser::CONTOUR_REVISION,
        "adaptive": crate::adaptive::Adaptive::for_still(spp, denoise).map(|a| [a.threshold, a.min_samples as f32]),
        "defocus_revision": (denoise && !background.is_transparent()
            && cam.dof_fstop.is_some_and(|s| s > 0.)).then_some(crate::pathtracer::defocus::REVISION),
        "camera": [eye.x, eye.y, eye.z, target.x, target.y, target.z, up.x, up.y, up.z,
                   cam.fov_y_rad(aspect), cam.dof_fstop.unwrap_or(0.0), cam.dof_focus_dist.unwrap_or(0.0)],
        // Equal fields of view need not have the same aperture in scene
        // units. An absent focus distance uses the target, not zero.
        "thin_lens": cam.dof_fstop.filter(|fs| *fs > 0.0)
            .map(|_| (cam.lens_mm, scene.units.to_meters_scale(), cam.dof_focus_dist)),
        // Frame-wide looks: a region with another look, haze or sky than its surroundings would show a seam.
        "look": scene.environment.look,
        "haze": scene.environment.haze,
        "sky": scene.environment.sky,
    })
}

fn records_dir() -> PathBuf {
    crate::cache_dir::neoblender_cache_dir().join("renders")
}

fn record_path(hash: u64) -> PathBuf {
    records_dir().join(format!("{hash:016x}.json"))
}

fn save_record(hash: u64, rec: &Value) {
    let dir = records_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let _ = write_atomic(&record_path(hash), rec.to_string().as_bytes());
    // Keep the cache small: drop the oldest records.
    if let Ok(rd) = std::fs::read_dir(&dir) {
        let mut files: Vec<_> = rd
            .flatten()
            .filter_map(|e| {
                let path = e.path();
                let name = path.file_name()?.to_str()?.strip_suffix(".json")?;
                if name.len() != 16 || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                Some((e.metadata().ok()?.modified().ok()?, path))
            })
            .collect();
        if files.len() > MAX_RECORDS {
            files.sort();
            for (_, p) in &files[..files.len() - MAX_RECORDS] {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}

fn load_record(hash: u64) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(record_path(hash)).ok()?).ok()
}

/// Keep a record of a finished still render (keyed by its pixels) so a later region render over it can check its
/// settings and reuse its denoiser scale. Errors are ignored: the record is a cache.
pub fn remember(
    img: &ImageBuffer,
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    st: &PathTraceStats,
) {
    remember_with_background(img, scene, frame, opts, st, FilmBackground::Scene);
}

/// Record the film mode along with the pixel and denoiser settings.
pub fn remember_with_background(
    img: &ImageBuffer,
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    st: &PathTraceStats,
    background: FilmBackground,
) {
    let mut rec = settings(scene, frame, opts, background);
    rec["device"] = json!(st.device);
    rec["denoiser"] = json!(st.denoiser);
    rec["denoise_scale"] = json!(st.denoise_scale);
    save_record(pixel_hash(img), &rec);
}

/// Settings values equal up to the last digits a JSON round trip may change.
fn same_value(a: Option<&Value>, b: Option<&Value>) -> bool {
    // A key an older record does not have reads as unset.
    let unset = |v: Option<&Value>| v.is_none() || v == Some(&Value::Null);
    if unset(a) && unset(b) {
        return true;
    }
    match (a, b) {
        // Integer settings survive JSON round trips exactly. Relative
        // tolerance could accept several different seeds near u32::MAX.
        (Some(Value::Number(x)), Some(Value::Number(y))) if !x.is_f64() && !y.is_f64() => x == y,
        (Some(Value::Number(x)), Some(Value::Number(y))) => {
            let (x, y) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
            x == y || (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0)
        }
        (Some(Value::Array(x)), Some(Value::Array(y))) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_value(Some(a), Some(b)))
        }
        (Some(Value::Object(x)), Some(Value::Object(y))) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|b| same_value(Some(v), Some(b))))
        }
        (a, b) => a == b,
    }
}

/// Differences between the last render's settings and this render's (empty when they agree).
fn setting_mismatches(last: &Value, now: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if last["device"] == "cpu"
        && matches!(last["denoiser"].as_str(), Some("atrous" | "guided"))
        && last["defocus_revision"] != now["defocus_revision"]
    {
        out.push("depth-of-field filter".to_string());
    }
    for (key, what) in [
        ("width", "width"),
        ("height", "height"),
        ("samples", "samples (-s)"),
        ("glass_samples", "glass samples (--glass-samples)"),
        ("transparent", "film background (--transparent)"),
        ("contact_shadow", "contact shadow (--contact-shadow)"),
        ("max_bounces", "bounce limit"),
        ("cycles", "Cycles integrator settings"),
        ("render_settings", "render_settings(...)"),
        ("denoise", "denoising (--no-denoise)"),
        ("guided_chroma", "full-frame chroma correction (NB_STILL_GUIDED_CHROMA)"),
        ("view", "view transform (--look)"),
        ("agx_profile", "AgX display table (NB_AGX_LUT)"),
        ("exposure", "exposure"),
        ("seed", "seed"),
        ("adaptive", "adaptive sampling (NB_ADAPTIVE)"),
        ("camera", "camera"),
        ("thin_lens", "depth of field (lens, units or focus)"),
        ("look", "look(...)"),
        ("haze", "haze / ground fog"),
        ("sky", "sky (its sun or turbidity)"),
    ] {
        if key == "agx_profile" && last.get(key).is_none() {
            continue; // Pre-profile records can only be checked by view name.
        }
        if !same_value(last.get(key), now.get(key)) {
            let show = |v: Option<&Value>| match (key, v) {
                ("camera", _) => String::new(),
                (_, Some(v)) => format!(" {v}"),
                (_, None) => " ?".into(),
            };
            out.push(if key == "camera" {
                "the camera changed".to_string()
            } else {
                format!(
                    "{what}:{} now,{} in the last render",
                    show(now.get(key)),
                    show(last.get(key))
                )
            });
        }
    }
    if last["device"] == "cpu" && last["denoiser"] == "guided" && last["contour_revision"] != now["contour_revision"] {
        out.push("guided contour filter".to_string());
    }
    out
}

mod files;
pub use files::write_atomic;

/// Where a region render keeps the pixels it replaced: `<out>.region-prev.png`.
pub fn prev_path(out: &Path) -> PathBuf {
    let mut name = out.file_name().unwrap_or_default().to_os_string();
    name.push(".region-prev.png");
    out.with_file_name(name)
}

fn read_image(path: &Path, area: PixelRect) -> Result<(ImageBuffer, Option<PngBands>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    match PngBands::decode(bytes) {
        Ok((image, bands)) => Ok((image, bands.untouched(area.y, area.h))),
        Err(bytes) => Ok((decode_image(&bytes, path)?, None)),
    }
}

// Use exactly the same pixel swap and PNG writer for an edit, undo and
// redo. Release large patches before encoding the completed frame.
fn swap_region(
    out: &Path,
    mut image: ImageBuffer,
    bands: Option<PngBands>,
    original_hash: u64,
    region: PixelRect,
    patch: ImageBuffer,
) -> Result<(u64, usize), String> {
    let previous = crop(&image, region);
    let changed = composite(&mut image, &patch, region);
    drop(patch);
    let (hash, rows) = if changed == 0 {
        (original_hash, 0..0)
    } else {
        (pixel_hash(&image), region.y as usize..(region.y + region.h) as usize)
    };
    let text = format!("{} {} {} {} {hash:016x}", region.x, region.y, region.w, region.h);
    let undo = png_with_text(&previous, PREV_KEY, &text);
    drop(previous);
    files::write_pair(out, undo, || image.encode_with_bands(bands, rows))?;
    Ok((hash, changed))
}

fn decode_image(bytes: &[u8], path: &Path) -> Result<ImageBuffer, String> {
    let img = crate::textures::decode_image(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(ImageBuffer {
        width: img.width,
        height: img.height,
        rgba: img.rgba,
    })
}

/// PNG bytes of `img` with a `tEXt` chunk (`key`, `text`) after the header.
fn png_with_text(img: &ImageBuffer, key: &str, text: &str) -> Vec<u8> {
    let mut png = img.encode_png();
    let mut data = key.as_bytes().to_vec();
    data.push(0);
    data.extend_from_slice(text.as_bytes());
    let mut chunk = (data.len() as u32).to_be_bytes().to_vec();
    chunk.extend_from_slice(b"tEXt");
    chunk.extend_from_slice(&data);
    let mut crc = crc32fast::Hasher::new();
    crc.update(b"tEXt");
    crc.update(&data);
    chunk.extend_from_slice(&crc.finalize().to_be_bytes());
    // signature (8) + IHDR (4 + 4 + 13 + 4)
    let at = 33;
    let len = png.len();
    png.reserve_exact(chunk.len());
    png.resize(len + chunk.len(), 0);
    png.copy_within(at..len, at + chunk.len());
    png[at..at + chunk.len()].copy_from_slice(&chunk);
    png
}

/// The `tEXt` value of `key` in PNG bytes.
fn png_text(bytes: &[u8], key: &str) -> Option<String> {
    let mut rest = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n")?;
    while rest.len() >= 12 {
        let len = u32::from_be_bytes(rest[..4].try_into().ok()?) as usize;
        let end = 8usize.checked_add(len)?;
        let chunk = rest.get(4..end)?;
        rest = rest.get(end..)?;
        let crc = u32::from_be_bytes(rest.get(..4)?.try_into().ok()?);
        rest = &rest[4..];
        if let Some(text) = chunk.strip_prefix(b"tEXt") {
            if let Some(value) = text.strip_prefix(key.as_bytes()).and_then(|v| v.strip_prefix(&[0])) {
                if crc32fast::hash(chunk) != crc {
                    return None;
                }
                return std::str::from_utf8(value).ok().map(str::to_owned);
            }
        }
    }
    None
}

/// Render `region` of the frame `opts` describes and lay it into the last render: `over` (default: the image at
/// `out`), written to `out` (angelo's "render a region over the last render", see the module docs). Refuses when the last render's size or settings differ, when the scene has bloom, or
/// when there is no last render. The output is written through a temporary file and renamed, so on any failure
/// `out` is left as it was. The pixels replaced are kept in [`prev_path`] for [`revert`].
pub fn render_over(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    region: PixelRect,
    out: &Path,
    over: Option<&Path>,
) -> Result<RegionReport, String> {
    render_over_with_background(scene, frame, opts, region, out, over, FilmBackground::Scene)
}

/// Like [`render_over`], also matching a transparent or opaque film.
pub fn render_over_with_background(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    region: PixelRect,
    out: &Path,
    over: Option<&Path>,
    background: FilmBackground,
) -> Result<RegionReport, String> {
    validate_region_effects()?;
    let dev = opts.trace_device()?;
    let (w, h) = (opts.width.max(1), opts.height.max(1));
    if region.w == 0 || region.h == 0 || region.w > w.saturating_sub(region.x) || region.h > h.saturating_sub(region.y)
    {
        return Err(format!("the region {region:?} is not inside the {w}x{h} frame"));
    }
    if scene.environment.bloom.as_ref().is_some_and(|b| b.strength > 0.0) {
        return Err(
            "this scene has bloom, which spreads light across the whole frame; a region cannot be \
                    rendered on its own: render the full frame"
                .into(),
        );
    }
    let base_path = over.unwrap_or(out);
    if !base_path.exists() {
        return Err(format!(
            "no last render at {}: render the full frame first (or name it with --over)",
            base_path.display()
        ));
    }
    let (base, bands) = read_image(base_path, region)?;
    if (base.width, base.height) != (w, h) {
        return Err(format!(
            "{} is {}x{} but this render is {w}x{h}: use the same -W/-H as the last render, or render the full frame",
            base_path.display(),
            base.width,
            base.height
        ));
    }
    let mut warnings = Vec::new();
    let now = settings(scene, frame, opts, background);
    let original_hash = pixel_hash(&base);
    let record = load_record(original_hash);
    let recorded = record.as_ref().is_some_and(|r| !r["denoise_scale"].is_null());
    if let Some(rec) = &record {
        let diff = setting_mismatches(rec, &now);
        if !diff.is_empty() {
            return Err(format!(
                "{} was rendered with other settings ({}); render the full frame, or repeat the last render's settings",
                base_path.display(),
                diff.join("; ")
            ));
        }
        if rec.get("agx_profile").is_none() && !now["agx_profile"].is_null() {
            warnings
                .push("the last render predates AgX table checks; a different table may leave a visible seam".into());
        }
        let last_dev = rec["device"].as_str().unwrap_or("");
        if (last_dev == "cpu" && dev == RenderDevice::Gpu) || (last_dev != "cpu" && dev == RenderDevice::Cpu) {
            return Err(format!(
                "{} was path-traced on {last_dev}: render the region on the same device (--device {})",
                base_path.display(),
                if last_dev == "cpu" { "cpu" } else { "gpu" }
            ));
        }
    } else {
        warnings.push(format!(
            "no record of how {} was rendered (another build or machine, or edited): only its size was checked, \
             and the denoiser's exposure is measured on the region, which can leave a faint seam",
            base_path.display()
        ));
    }
    let denoise = now["denoise"].as_bool().unwrap_or(false);
    let denoiser = match &record {
        Some(r) => r["denoiser"].as_str().unwrap_or("metal-nn").to_string(),
        None if denoise => "metal-nn".into(),
        None => "none".into(),
    };
    let look = scene
        .environment
        .look
        .as_ref()
        .map_or(0, |l| crate::look::region_margin(l, w, h));
    let border = background.border(scene, denoise).saturating_add(look);
    let checks = adaptive_checks(opts.samples.max(1), denoise);
    let defocus = if !now["defocus_revision"].is_null() && matches!(denoiser.as_str(), "atrous" | "guided") {
        crate::pathtracer::defocus::SUPPORT
    } else {
        0
    };
    let margin = margin_for(&denoiser, checks)
        .saturating_add(defocus)
        .saturating_add(border);
    let window = window_for(region, margin, w, h);
    let ropts = PathTraceOptions {
        window: Some(window),
        denoise_scale: record
            .as_ref()
            .and_then(|r| r["denoise_scale"].as_f64())
            .map(|s| s as f32),
        ..opts.clone()
    };
    let (img, stats) = background.render(scene, frame, &ropts)?;
    if let Some(rec) = &record {
        let (last_dev, last_dn) = (
            rec["device"].as_str().unwrap_or(""),
            rec["denoiser"].as_str().unwrap_or(""),
        );
        if stats.device != last_dev {
            return Err(format!(
                "the region was path-traced on {} but {} on {last_dev} (a material the GPU tracer does not support \
                 makes it fall back to the CPU); {} is unchanged: render the full frame",
                stats.device,
                base_path.display(),
                out.display()
            ));
        }
        if stats.denoiser != last_dn {
            let msg = format!(
                "the region was denoised by {} but {} by {last_dn}",
                stats.denoiser,
                base_path.display()
            );
            if !(stats.denoiser.starts_with("oidn") && last_dn.starts_with("oidn")) {
                return Err(format!("{msg}; {} is unchanged: render the full frame", out.display()));
            }
            warnings.push(format!("{msg}: a faint seam is possible"));
        }
    }
    if margin < margin_for(stats.denoiser, checks).saturating_add(border) {
        // Only without a record: the denoiser was guessed and turned out to see further.
        warnings.push(format!(
            "the region was denoised by {}, which sees further than the {margin} px margin used: a faint seam is possible",
            stats.denoiser
        ));
    } else if record.is_some() && !recorded && stats.denoise_scale.is_some() {
        warnings.push(
            "the last render's denoiser exposure is unknown (its region chain began without a record): measured on \
             the region, which can leave a faint seam"
                .into(),
        );
    }
    let inner = PixelRect {
        x: region.x - window.x,
        y: region.y - window.y,
        ..region
    };
    let patch = crop(&img, inner);
    drop(img);
    let (composite_hash, changed) = swap_region(out, base, bands, original_hash, region, patch)?;
    let prev = prev_path(out);
    // The composite is a render with the same settings and frame-wide denoiser scale as the last one.
    let rec = record.unwrap_or_else(|| {
        let mut r = now.clone();
        r["device"] = json!(stats.device);
        r["denoiser"] = json!(stats.denoiser);
        r["denoise_scale"] = Value::Null;
        r
    });
    save_record(composite_hash, &rec);
    Ok(RegionReport {
        region,
        window,
        margin,
        stats,
        changed,
        base: base_path.to_path_buf(),
        prev,
        recorded,
        warnings,
    })
}

/// Put back the pixels the last region render at `out` replaced (kept in [`prev_path`]); the pixels taken out are
/// kept there in turn, so a second revert lays the region in again. Refuses when `out` changed since.
pub fn revert(out: &Path) -> Result<PixelRect, String> {
    let prev = prev_path(out);
    let bytes = std::fs::read(&prev)
        .map_err(|_| format!("nothing to revert: no {} (written by --region renders)", prev.display()))?;
    let text = png_text(&bytes, PREV_KEY).ok_or_else(|| format!("{} has no region information", prev.display()))?;
    let f: Vec<&str> = text.split_whitespace().collect();
    let nums: Option<Vec<u32>> = f.iter().take(4).map(|v| v.parse().ok()).collect();
    let (Some(n), Some(hash)) = (
        nums.filter(|n| n.len() == 4),
        f.get(4).and_then(|v| u64::from_str_radix(v, 16).ok()),
    ) else {
        return Err(format!("{} has unreadable region information", prev.display()));
    };
    let region = PixelRect {
        x: n[0],
        y: n[1],
        w: n[2],
        h: n[3],
    };
    let (cur, bands) = read_image(out, region)?;
    if pixel_hash(&cur) != hash {
        return Err(format!(
            "{} changed since the region render (rendered again or edited): nothing to revert",
            out.display()
        ));
    }
    let old = decode_image(&bytes, &prev)?;
    drop(bytes);
    if (old.width, old.height) != (region.w, region.h)
        || region.w > cur.width.saturating_sub(region.x)
        || region.h > cur.height.saturating_sub(region.y)
    {
        return Err(format!("{} does not fit {}", prev.display(), out.display()));
    }
    let (new_hash, _) = swap_region(out, cur, bands, hash, region, old)?;
    // Region renders can continue from the reverted image: it carries the record of the image it was.
    if let Some(rec) = load_record(hash) {
        save_record(new_hash, &rec);
    }
    Ok(region)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: u32, h: u32, seed: u8) -> ImageBuffer {
        let mut i = ImageBuffer::new(w, h, [0, 0, 0, 255]);
        for (k, v) in i.rgba.iter_mut().enumerate() {
            *v = (k as u32).wrapping_mul(2654435761).rotate_left(seed as u32) as u8;
        }
        i
    }

    #[test]
    fn only_cpu_guided_records_depend_on_the_contour_filter() {
        let now = json!({"contour_revision": crate::denoiser::CONTOUR_REVISION});
        let mut old = json!({"device":"cpu","denoiser":"guided"});
        assert_eq!(setting_mismatches(&old, &now), ["guided contour filter"]);
        old["contour_revision"] = now["contour_revision"].clone();
        assert!(setting_mismatches(&old, &now).is_empty());
        for filter in ["atrous", "oidn", "none"] {
            let untouched = json!({"device":"cpu","denoiser":filter});
            assert!(setting_mismatches(&untouched, &now).is_empty());
        }
    }

    #[test]
    fn old_guided_lens_records_cannot_be_patched_across_filters() {
        let old = json!({"device":"cpu","denoiser":"guided"});
        let now = json!({"defocus_revision":crate::pathtracer::defocus::REVISION});
        let previous = json!({"device":"cpu","denoiser":"atrous","defocus_revision":1});
        assert_eq!(setting_mismatches(&previous, &now), ["depth-of-field filter"]);
        assert_eq!(setting_mismatches(&old, &now), ["depth-of-field filter"]);
        assert!(setting_mismatches(&old, &json!({"defocus_revision":null})).is_empty());
        assert!(setting_mismatches(&json!({"device":"cpu","denoiser":"oidn"}), &now).is_empty());
        assert!(setting_mismatches(&json!({"device":"metal","denoiser":"guided"}), &now).is_empty());
    }

    #[test]
    fn regions_parse_as_pixels_or_fractions() {
        let r = |x, y, w, h| PixelRect { x, y, w, h };
        assert_eq!(parse_region("120,80,320,200", 800, 600).unwrap(), r(120, 80, 320, 200));
        assert_eq!(
            parse_region(" 0.25, 0.5 ,0.5,0.25", 800, 600).unwrap(),
            r(200, 300, 400, 150)
        );
        // Clamped to the frame.
        assert_eq!(
            parse_region("700,500,300,300", 800, 600).unwrap(),
            r(700, 500, 100, 100)
        );
        for bad in [
            "1,2,3",
            "a,b,c,d",
            "-1,0,10,10",
            "10,10,0,5",
            "900,0,10,10",
            "0.5,0.5,1.5,0.1",
            "1.5,2,3,4",
        ] {
            assert!(parse_region(bad, 800, 600).is_err(), "{bad}");
        }
    }

    #[test]
    fn windows_cover_the_margin_on_the_unet_grid() {
        let region = PixelRect {
            x: 301,
            y: 203,
            w: 77,
            h: 41,
        };
        assert_eq!(
            window_for(region, u32::MAX, 800, 600),
            PixelRect {
                x: 0,
                y: 0,
                w: 800,
                h: 600
            }
        );
        let w = window_for(region, 96, 800, 600);
        assert!(w.x % 16 == 0 && w.y % 16 == 0);
        assert!((w.x + w.w) % 16 == 0 || w.x + w.w == 800);
        assert!(w.x + 96 <= region.x && w.y + 96 <= region.y);
        assert!(w.x + w.w >= region.x + region.w + 96 && w.y + w.h >= region.y + region.h + 96);
        // Clamped at the frame edges (which need no grid).
        let w = window_for(
            PixelRect {
                x: 10,
                y: 590,
                w: 790,
                h: 10,
            },
            96,
            803,
            600,
        );
        assert_eq!((w.x, w.y, w.x + w.w, w.y + w.h), (0, 480, 803, 600));
        assert_eq!(margin_for("none", 3), 3);
        assert_eq!(margin_for("atrous", 0), ATROUS_MARGIN);
        assert_eq!(margin_for("guided", 2), ATROUS_MARGIN + 2);
        assert_eq!(margin_for("oidn-quality-metal", 1), UNET_PREFILTER_MARGIN + 1);
        assert_eq!(margin_for("oidn-quality", 1), UNET_PREFILTER_MARGIN + 1);
        assert_eq!(margin_for("metal-nn", 0), UNET_MARGIN);
    }

    #[test]
    fn composite_changes_only_the_region() {
        let mut base = img(64, 48, 3);
        let before = base.clone();
        let at = PixelRect {
            x: 9,
            y: 7,
            w: 20,
            h: 11,
        };
        let patch = crop(&img(64, 48, 11), PixelRect { x: 0, y: 0, ..at });
        let changed = composite(&mut base, &patch, at);
        assert!(changed > 0 && changed <= 220);
        assert_eq!(crop(&base, at).rgba, patch.rgba);
        for y in 0..48 {
            for x in 0..64 {
                if !(x >= at.x && x < at.x + at.w && y >= at.y && y < at.y + at.h) {
                    assert_eq!(base.get_pixel(x, y), before.get_pixel(x, y), "({x}, {y})");
                }
            }
        }
        // Laying in the same pixels changes nothing.
        assert_eq!(composite(&mut base, &patch, at), 0);
    }

    #[test]
    fn aligned_region_without_denoising_keeps_the_full_frames_grain() {
        let mut scene = Scene::new();
        scene.environment.camera_background = Some([0.18; 3]);
        scene.environment.look = Some(neoblender_ir::LookSettings {
            vignette: 0.,
            chromatic: 0.,
            halation: 0.,
            grain: 1.,
        });
        let opts = PathTraceOptions {
            width: 96,
            height: 96,
            samples: 1,
            denoise: false,
            view: crate::tonemap::ViewTransform::Standard,
            device: RenderDevice::Cpu,
            ..Default::default()
        };
        let frame = neoblender_kernel::evaluate_frame(&scene, 0.);
        let (full, stats) = FilmBackground::Scene.render(&scene, &frame, &opts).unwrap();
        let out = std::env::temp_dir().join(format!("nb-region-grain-{}.png", std::process::id()));
        full.save_png(&out).unwrap();
        remember(&full, &scene, &frame, &opts, &stats);
        // No accidental margin from alignment or adaptive sampling.
        let patch = PixelRect {
            x: 32,
            y: 32,
            w: 16,
            h: 16,
        };
        let result = render_over(&scene, &frame, &opts, patch, &out, None).unwrap();
        std::fs::remove_file(prev_path(&out)).unwrap();
        std::fs::remove_file(out).unwrap();
        assert_eq!(result.changed, 0);
        assert!(result.window.w < opts.width && result.window.h < opts.height);
    }

    #[test]
    fn region_requires_the_same_physical_lens_even_at_equal_fov() {
        let opts = PathTraceOptions {
            view: crate::tonemap::ViewTransform::Standard,
            ..Default::default()
        };
        let frame = EvaluatedFrame::default();
        let record = |scene: &Scene| settings(scene, &frame, &opts, FilmBackground::Scene);
        let mut scene = Scene::new();
        scene.cameras.push(neoblender_ir::Camera {
            dof_fstop: Some(2.),
            ..Default::default()
        });
        let full = record(&scene);
        scene.units = neoblender_ir::Units::Millimeters;
        let patch = record(&scene);
        assert_eq!(full["camera"], patch["camera"]);
        assert_eq!(setting_mismatches(&full, &patch).len(), 1);

        scene.units = neoblender_ir::Units::Meters;
        scene.cameras[0].lens_mm *= 2.;
        scene.cameras[0].sensor_width_mm *= 2.;
        assert_eq!(setting_mismatches(&full, &record(&scene)).len(), 1);

        // The aperture is irrelevant for a pinhole.
        scene.cameras[0].dof_fstop = None;
        let pinhole = record(&scene);
        scene.units = neoblender_ir::Units::Millimeters;
        assert!(setting_mismatches(&pinhole, &record(&scene)).is_empty());
    }

    #[test]
    fn region_matches_scene_transport_without_freezing_local_materials() {
        let opts = PathTraceOptions {
            view: crate::tonemap::ViewTransform::Standard,
            ..Default::default()
        };
        let frame = EvaluatedFrame::default();
        let record = |scene: &Scene| settings(scene, &frame, &opts, FilmBackground::Scene);
        let mut scene = Scene::new();
        let mut legacy = record(&scene);
        legacy.as_object_mut().unwrap().remove("render_settings");
        legacy.as_object_mut().unwrap().remove("cycles");
        assert!(setting_mismatches(&legacy, &record(&scene)).is_empty());

        scene.render_settings.clamp_indirect = Some(0.1);
        let full = serde_json::from_str(&record(&scene).to_string()).unwrap();
        scene.materials.get_mut("studio_clay").unwrap().roughness = 0.9;
        assert!(setting_mismatches(&full, &record(&scene)).is_empty());
        scene.render_settings.clamp_indirect = Some(10.);
        assert_eq!(setting_mismatches(&full, &record(&scene)).len(), 1);

        scene.cycles = Some(Default::default());
        let full = record(&scene);
        scene.render_settings.filter_glossy = Some(0.);
        assert!(setting_mismatches(&full, &record(&scene)).is_empty());
        scene.cycles.as_mut().unwrap().max_bounces = 1;
        assert_eq!(setting_mismatches(&full, &record(&scene)).len(), 1);
    }

    #[test]
    fn guided_chroma_record_prevents_editing_after_unsetting_the_flag() {
        let ordinary = json!({"guided_chroma": null});
        assert!(setting_mismatches(&json!({}), &ordinary).is_empty());
        let diff = setting_mismatches(&json!({"guided_chroma": true}), &ordinary);
        assert_eq!(diff.len(), 1);
        assert!(diff[0].contains("NB_STILL_GUIDED_CHROMA"));
    }

    #[test]
    fn integer_settings_do_not_inherit_camera_tolerance() {
        for key in ["seed", "samples", "glass_samples"] {
            for v in [1_000_000_000, u64::from(u32::MAX), u64::MAX] {
                let last = json!({(key):v});
                let now = json!({(key):v-1});
                assert_eq!(setting_mismatches(&last, &now).len(), 1);
            }
        }
        let old = json!({"camera":[1.0, 1.2345678912345], "seed":u64::MAX});
        let new = json!({"camera":[1.0, 1.2345678912346], "seed":u64::MAX});
        assert!(setting_mismatches(&old, &new).is_empty());
    }

    #[test]
    fn oversized_window_and_broken_undo_records_never_wrap() {
        let rect = PixelRect {
            x: u32::MAX - 7,
            y: 7,
            w: 20,
            h: u32::MAX,
        };
        assert_eq!(
            window_for(rect, u32::MAX, 32, 48),
            PixelRect {
                x: 0,
                y: 0,
                w: 32,
                h: 48
            }
        );
        assert_eq!(window_for(rect, 0, 32, 48).w, 0);

        let dir = std::env::temp_dir().join(format!("nb-undo-data-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("image.png");
        let prev = prev_path(&out);
        let current = img(11, 13, 2);
        let original = current.encode_png();
        write_atomic(&out, &original).unwrap();
        let text = format!("4294967295 0 2 2 {:016x}", pixel_hash(&current));
        let mut undo = png_with_text(&img(2, 2, 4), PREV_KEY, &text);
        write_atomic(&prev, &undo).unwrap();
        assert!(revert(&out).unwrap_err().contains("does not fit"));
        let source = undo.windows(text.len()).position(|s| s == text.as_bytes()).unwrap();
        undo[source] = b'0';
        write_atomic(&prev, &undo).unwrap();
        assert!(revert(&out).unwrap_err().contains("no region information"));
        undo[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(png_text(&undo, PREV_KEY).is_none());
        assert_eq!(std::fs::read(&out).unwrap(), original);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_last_rename_preserves_previous_undo_and_never_leaves_new_one() {
        let dir = std::env::temp_dir().join(format!("nb-undo-staging-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("image.png");
        let prev = prev_path(&out);
        // Staging succeeds, but a directory cannot be replaced by an image.
        std::fs::create_dir(&out).unwrap();
        let save = || files::write_pair(&out, b"replacement".to_vec(), || b"new".to_vec());
        assert!(save().is_err());
        assert!(!prev.exists());
        std::fs::write(&prev, b"original").unwrap();
        assert!(save().is_err());
        assert_eq!(std::fs::read(&prev).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir(&out).unwrap();
        save().unwrap();
        assert_eq!(std::fs::read(&prev).unwrap(), b"replacement");
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_writers_publish_complete_pairs() {
        let dir = std::env::temp_dir().join(format!("nb-undo-concurrent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("image.png");
        let prev = prev_path(&out);
        std::thread::scope(|s| {
            for i in 0..8u8 {
                let out = &out;
                s.spawn(move || {
                    for k in 0..4 {
                        let id = i * 4 + k;
                        files::write_pair(out, vec![id; 32], || vec![id; 2048]).unwrap();
                    }
                });
            }
        });
        let value = std::fs::read(&prev).unwrap();
        assert_eq!(value, vec![value[0]; 32]);
        assert_eq!(std::fs::read(&out).unwrap(), vec![value[0]; 2048]);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn revert_file_carries_its_region() {
        let i = img(5, 4, 1);
        let png = png_with_text(&i, PREV_KEY, "1 2 5 4 00ff");
        assert_eq!(png_text(&png, PREV_KEY).as_deref(), Some("1 2 5 4 00ff"));
        let back = crate::textures::decode_image(&png).unwrap();
        assert_eq!(back.rgba, i.rgba);
        assert_ne!(pixel_hash(&i), pixel_hash(&img(5, 4, 2)));
        assert_ne!(pixel_hash(&img(4, 5, 1)), pixel_hash(&img(5, 4, 1)));
    }
}
