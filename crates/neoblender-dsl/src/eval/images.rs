//! `material(..., image="art.svg")`: a picture on a part (a watch face that lights up, a printed label). The image
//! drives the emission when the material emits, else the base colour. SVG is rasterised here (text, shapes; system
//! fonts), PNG and JPEG are used as they are. UVs come from the part's shape when the material is applied: a thin
//! part (a screen) is projected flat across its face, a round part (a label wrapped on a bottle) around z.
use super::EvalArgs;
use neoblender_ir::{ImageMap, Material, MaterialMaps, TriMesh};
use std::collections::HashMap;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::path::{Path, PathBuf};

/// Longest side of a rasterised SVG, in pixels.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const SVG_PIXELS: u32 = 2048;

/// A script often uses one image on hundreds of instances, or for several packed channels.
/// Resolve once per evaluation. File-backed images are checked again on the next evaluation.
#[derive(Debug, Clone, Default)]
pub(super) struct Pictures(HashMap<String, String>);

const SLOTS: &[&str] = &[
    "image",
    "base_color_map",
    "emission_map",
    "roughness_map",
    "metallic_map",
    "alpha_map",
    "normal_map",
    "ao_map",
    "orm_map",
];

impl Pictures {
    pub(super) fn finish(&mut self) {
        self.0.clear();
    }

    /// Set the image slots after all scalar overrides have been applied. Keep the
    /// legacy image= routing and tint. Explicit PBR maps have neutral multipliers
    /// unless the user supplies factors (including a deliberate zero).
    pub(super) fn bind(
        &mut self,
        mat: &mut Material,
        a: &EvalArgs,
        images: &neoblender_ir::SceneImages,
    ) -> Result<bool, String> {
        let mut supplied = false;
        let mut control = false;
        for key in a.kw.keys() {
            match key.as_str() {
                "normal_scale" | "ao_strength" | "alpha_cutoff" | "alpha_mode" => control = true,
                "image" => supplied = true,
                s if s.ends_with("_map") => {
                    if !SLOTS.contains(&s) {
                        return Err(format!(
                            "material: unknown map '{s}', use one of {}",
                            SLOTS[1..].join(", ")
                        ));
                    }
                    supplied = true;
                }
                _ => {}
            }
        }
        if !supplied && !control {
            return Ok(false);
        }
        let has = |key: &str| a.kw.contains_key(key);
        if has("image") && (has("base_color_map") || has("emission_map")) {
            return Err("material: choose image= or the explicit base_color_map= and emission_map= slots".into());
        }
        if has("orm_map") && (has("roughness_map") || has("metallic_map") || has("ao_map")) {
            return Err("material: orm_map already supplies AO, roughness and metallic".into());
        }
        let wrap = match a.str_or(99, "wrap", "clamp")?.as_str() {
            "clamp" => 1001,
            "repeat" => 1000,
            "mirror" => 1002,
            other => return Err(format!("material(wrap=\"{other}\"): use clamp, repeat or mirror")),
        };
        let flip_y = a.bool_or(99, "flip_y", false)?;
        let maps = mat.maps.get_or_insert_with(MaterialMaps::default);
        for &key in SLOTS {
            let Some(v) = a.kw.get(key) else { continue };
            let name = v.as_str(key)?;
            let path = if images.get(&name).is_some() {
                name
            } else if let Some(resolved) = self.0.get(&name) {
                resolved.clone()
            } else {
                let resolved = image_file(&name).map_err(|e| format!("material({key}=\"{name}\"): {e}"))?;
                self.0.insert(name, resolved.clone());
                resolved
            };
            let map = ImageMap {
                path,
                transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                wrap_s: wrap,
                wrap_t: wrap,
                flip_y,
                srgb: matches!(key, "image" | "base_color_map" | "emission_map"),
                channel: 0,
                uv_set: 0,
                nearest: false,
            };
            match key {
                "image" if mat.emission_strength > 0.0 && mat.emission.iter().any(|c| *c > 0.0) => {
                    maps.emissive = Some(map)
                }
                "image" | "base_color_map" => maps.base_color = Some(map),
                "emission_map" => maps.emissive = Some(map),
                "alpha_map" => maps.alpha = Some(map),
                "normal_map" => maps.normal = Some(map),
                "roughness_map" => maps.roughness = Some(map),
                "metallic_map" => maps.metallic = Some(map),
                "ao_map" => maps.ao = Some(map),
                "orm_map" => {
                    maps.roughness = Some(map.clone());
                    maps.metallic = Some(map.clone());
                    maps.ao = Some(map);
                }
                _ => unreachable!(),
            }
        }

        if has("base_color_map") && !has("base_color") && !has("color") {
            mat.base_color = [1.0; 3];
        }
        if has("emission_map") {
            if !has("emission") && !has("emission_color") {
                mat.emission = [1.0; 3];
            }
            if !has("emission_strength") {
                mat.emission_strength = 1.0;
            }
        }
        if (has("roughness_map") || has("orm_map")) && !has("roughness") {
            mat.roughness = 1.0;
        }
        if (has("metallic_map") || has("orm_map")) && !has("metallic") {
            mat.metallic = 1.0;
        }
        if has("normal_map") || has("normal_scale") {
            let n = maps
                .normal
                .as_ref()
                .ok_or("material: normal_scale requires a normal map")?;
            let s = a.f64_or(99, "normal_scale", 1.0)? as f32;
            if !s.is_finite() || s < 0.0 {
                return Err("material: normal_scale must be finite and non-negative".into());
            }
            // OpenGL normals point up the image. The generated UVs run down it.
            maps.normal_scale = [s, if n.flip_y { s } else { -s }];
        }
        if has("ao_map") || has("orm_map") || has("ao_strength") {
            if maps.ao.is_none() {
                return Err("material: ao_strength requires an occlusion map".into());
            }
            let s = a.f64_or(99, "ao_strength", 1.0)?;
            if !(0.0..=1.0).contains(&s) {
                return Err("material: ao_strength must be in 0..1".into());
            }
            // glTF occlusion is a raster approximation. Avoid baking it into traced albedo.
            maps.ao_indirect_only = true;
            maps.ao_strength = s as f32;
        }
        if has("alpha_map") || has("alpha_mode") || has("alpha_cutoff") {
            if maps.alpha.is_none() && maps.base_color.is_none() {
                return Err("material: alpha_mode and alpha_cutoff need a base colour or alpha map".into());
            }
            let default = if has("alpha_cutoff") { "mask" } else { "blend" };
            let mode = a.str_or(99, "alpha_mode", default)?;
            if mode != "mask" && has("alpha_cutoff") {
                return Err("material: alpha_cutoff requires alpha_mode=\"mask\"".into());
            }
            maps.transparent = mode == "blend";
            maps.alpha_test = match mode.as_str() {
                "mask" => {
                    let cutoff = a.f64_or(99, "alpha_cutoff", 0.5)?;
                    if !(cutoff > 0.0 && cutoff <= 1.0 && cutoff as f32 > 0.0) {
                        return Err("material: alpha_cutoff must be in (0, 1]".into());
                    }
                    cutoff as f32
                }
                "blend" => 0.0,
                "opaque" if !has("alpha_map") && mat.alpha == 1.0 => 0.0,
                "opaque" => return Err("material: opaque mode conflicts with alpha_map or alpha below 1".into()),
                _ => return Err("material: alpha_mode must be blend, mask or opaque".into()),
            };
        }
        Ok(true)
    }
}

// Browser and Node builds have no filesystem or system font database.
// Avoid linking the native SVG rasterizer into the WebAssembly module.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn image_file(_path: &str) -> Result<String, String> {
    Err("no local file in WebAssembly. Register decoded pixels with Scene.addImage before eval".into())
}

/// The image as an absolute PNG/JPEG path (an SVG is rasterised once into the temp folder, keyed by its content).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn image_file(path: &str) -> Result<String, String> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" => {
            let abs = neoblender_export::gltf_import::checked_image_path(p.to_owned())?;
            let name = abs.to_string_lossy().into_owned();
            // The format signature alone does not guarantee usable pixels.
            // Fail before publishing the edit or exporting the encoded bytes.
            neoblender_image::load_image_file(&name).map_err(|e| format!("cannot decode texture: {e}"))?;
            Ok(name)
        }
        "svg" => {
            let bytes = std::fs::read(p).map_err(|e| format!("cannot read the file ({e})"))?;
            rasterize_svg(path, &bytes)
        }
        _ => Err("use an .svg (text and shapes, drawn here), .png or .jpg".into()),
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn rasterize_svg(path: &str, bytes: &[u8]) -> Result<String, String> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    SVG_PIXELS.hash(&mut hasher);
    let dir = std::env::temp_dir().join("neoblender-svg");
    // The same SVG bytes may resolve a different image in another
    // directory or after an in-place edit. Keep the pre-parse fast path
    // for standalone shapes and text. Include actual raster pixels when
    // a reference is possible (also for gzip-compressed SVG data).
    let referenced = bytes.starts_with(&[0x1f, 0x8b]) || bytes.windows(4).any(|s| s == b"href");
    let mut out: PathBuf = dir.join(format!("{:016x}.png", hasher.finish()));
    if !referenced && out.is_file() {
        return Ok(out.to_string_lossy().into_owned());
    }
    let mut opt = resvg::usvg::Options::default();
    if let Some(parent) = Path::new(path).parent() {
        opt.resources_dir = Some(parent.to_path_buf());
    }
    // System fonts, loaded once per process when text first needs them.
    static FONTS: std::sync::OnceLock<resvg::usvg::FontdbResolver> = std::sync::OnceLock::new();
    // usvg skips unresolved images and resvg can skip broken raster data.
    // An incomplete label must not become a successful cached material.
    use resvg::usvg::{ImageHrefResolver, ImageKind};
    let failure = std::sync::OnceLock::new();
    let check = |source: &str, image: Option<ImageKind>| {
        let result = match &image {
            Some(ImageKind::PNG(data) | ImageKind::JPEG(data)) => neoblender_image::decode_image(data).map(|_| ()),
            None => Err("missing or unsupported image".into()),
            Some(_) => Ok(()),
        };
        if let Err(reason) = result {
            failure.get_or_init(|| format!("cannot load SVG image '{source}': {reason}"));
            return None;
        }
        image
    };
    let string = ImageHrefResolver::default_string_resolver();
    let data = ImageHrefResolver::default_data_resolver();
    let resolvers = resvg::usvg::Resolvers {
        font: FONTS.get_or_init(resvg::usvg::FontdbResolver::system),
        image_href: ImageHrefResolver {
            resolve_string: Box::new(|href, opt, res| check(href, string(href, opt, res))),
            resolve_data: Box::new(|mime, bytes, opt, res| check(mime, data(mime, bytes, opt, res))),
        },
    };
    let tree = resvg::usvg::Tree::from_data(bytes, &opt, &resolvers)
        .map_err(|e| format!("material(image=\"{path}\"): not a valid SVG ({e})"))?;
    if let Some(err) = failure.get() {
        return Err(err.clone());
    }
    let size = tree.size();
    let scale = SVG_PIXELS as f32 / size.width().max(size.height()).max(1.0);
    let (w, h) = (
        ((size.width() * scale).round() as u32).max(1),
        ((size.height() * scale).round() as u32).max(1),
    );
    let mut pixmap =
        resvg::tiny_skia::Pixmap::new(w, h).ok_or_else(|| format!("material(image=\"{path}\"): empty SVG"))?;
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(scale, scale),
        &mut pixmap.as_mut(),
    );
    if referenced {
        pixmap.data().hash(&mut hasher);
        out = dir.join(format!("{:016x}.png", hasher.finish()));
        if out.is_file() {
            return Ok(out.to_string_lossy().into_owned());
        }
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("material(image=): {e}"))?;
    // A private temp name, then a rename: two evaluations rasterising the same SVG never see half a file.
    let tmp = out.with_extension(format!(
        "{}.{:?}.tmp.png",
        std::process::id(),
        std::thread::current().id()
    ));
    pixmap
        .save_png(&tmp)
        .map_err(|e| format!("material(image=\"{path}\"): cannot write the rasterised PNG ({e})"))?;
    if let Err(e) = std::fs::rename(&tmp, &out) {
        let _ = std::fs::remove_file(&tmp);
        if !out.is_file() {
            return Err(format!("material(image=\"{path}\"): {e}"));
        }
    }
    Ok(out.to_string_lossy().into_owned())
}

/// `project="uv"` retains the mesh's current coordinates. A projection changes geometry,
/// so it must participate in both the primitive cache key and the edit rollback decision.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Projection {
    Flat,
    Wrap,
    Auto,
}

pub(super) fn changes_uvs(key: &str) -> bool {
    key == "project" || SLOTS.contains(&key)
}

pub(super) fn projection(mat: &Material, args: &EvalArgs, has_uvs: bool) -> Result<Option<Projection>, String> {
    if mat.maps.is_none() || (has_uvs && !args.kw.keys().any(|k| changes_uvs(k))) {
        return Ok(None);
    }
    match args.str_or(99, "project", "auto")?.as_str() {
        "auto" => Ok(Some(Projection::Auto)),
        "flat" | "front" | "planar" => Ok(Some(Projection::Flat)),
        "wrap" | "cylinder" | "around" => Ok(Some(Projection::Wrap)),
        "uv" if has_uvs => Ok(None),
        "uv" => Err("material(project=\"uv\"): the mesh has no complete UV coordinates".into()),
        other => Err(format!(
            "material(project=\"{other}\"): use \"flat\", \"wrap\", \"auto\" or \"uv\""
        )),
    }
}

/// UVs for a picture on `mesh` (world space): `"flat"` projects across the part's thinnest axis (a screen facing -y
/// shows the image upright, left to right as seen from the front); `"wrap"` goes around z, centred on the -y side
/// (a label: the image's middle faces the camera, its width spread over the label's arc, or the full turn).
/// `"auto"` picks flat for a part much thinner one way than the others, else wrap.
pub(super) fn projected_uvs(mesh: &TriMesh, mode: Projection) -> Vec<[f64; 2]> {
    if mesh.positions.is_empty() {
        return Vec::new();
    }
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in &mesh.positions {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let thin = (0..3).min_by(|&a, &b| ext[a].total_cmp(&ext[b])).unwrap_or(1);
    let others = (0..3).filter(|&i| i != thin).map(|i| ext[i]).fold(f64::MAX, f64::min);
    let flat = match mode {
        Projection::Auto => ext[thin] < 0.25 * others,
        Projection::Flat => true,
        Projection::Wrap => false,
    };
    let span = |i: usize| ext[i].max(1e-12);
    if flat {
        // (u axis, v axis): v runs down from the top of the part, so the image stands upright.
        let (ua, va) = match thin {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        mesh.positions
            .iter()
            .map(|p| [(p[ua] - lo[ua]) / span(ua), (hi[va] - p[va]) / span(va)])
            .collect()
    } else {
        let (cx, cy) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
        // Angle from the front (-y), positive toward +x (to the right as the camera at -y sees it).
        let (mut pmin, mut pmax) = (f64::MAX, f64::MIN);
        let mut uvs: Vec<_> = mesh
            .positions
            .iter()
            .map(|p| {
                let phi = (p[0] - cx).atan2(-(p[1] - cy));
                pmin = pmin.min(phi);
                pmax = pmax.max(phi);
                [phi, (hi[2] - p[2]) / span(2)]
            })
            .collect();
        let full = pmax - pmin > 340f64.to_radians();
        for [u, _] in &mut uvs {
            *u = if full {
                0.5 + *u / std::f64::consts::TAU
            } else {
                (*u - pmin) / (pmax - pmin).max(1e-9)
            };
        }
        uvs
    }
}
