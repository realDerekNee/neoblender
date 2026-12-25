//! `material(..., image="art.svg")`: a picture on a part (a watch face that lights up, a printed label). The image
//! drives the emission when the material emits, else the base colour. SVG is rasterised here (text, shapes; system
//! fonts), PNG and JPEG are used as they are. UVs come from the part's shape when the material is applied: a thin
//! part (a screen) is projected flat across its face, a round part (a label wrapped on a bottle) around z.
use super::EvalArgs;
use neoblender_ir::{ImageMap, Material, MaterialMaps, TriMesh};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::path::{Path, PathBuf};

/// Longest side of a rasterised SVG, in pixels.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const SVG_PIXELS: u32 = 2048;

/// Attach `path` to `mat`: emission when the material emits, else base colour. Returns the image file used.
pub(super) fn attach_image(mat: &mut Material, path: &str) -> Result<String, String> {
    let file = image_file(path)?;
    let map = ImageMap {
        path: file.clone(),
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        // Clamp: a label or a screen shows the picture once.
        wrap_s: 1001,
        wrap_t: 1001,
        flip_y: false,
        srgb: true,
        channel: 0,
        uv_set: 0,
        nearest: false,
    };
    let maps = mat.maps.get_or_insert_with(MaterialMaps::default);
    if mat.emission_strength > 0.0 && mat.emission.iter().any(|c| *c > 0.0) {
        maps.emissive = Some(map);
    } else {
        maps.base_color = Some(map);
    }
    Ok(file)
}

// Browser and Node builds have no filesystem or system font database.
// Avoid linking the native SVG rasterizer into the WebAssembly module.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn image_file(path: &str) -> Result<String, String> {
    Err(format!(
        "material(image=\"{path}\") needs a local file. Register decoded pixels with Tracer.addImage in WebAssembly"
    ))
}

/// The image as an absolute PNG/JPEG path (an SVG is rasterised once into the temp folder, keyed by its content).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn image_file(path: &str) -> Result<String, String> {
    let p = Path::new(path);
    let bytes = std::fs::read(p).map_err(|e| format!("material(image=\"{path}\"): cannot read the file ({e})"))?;
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" => Ok(std::fs::canonicalize(p)
            .unwrap_or_else(|_| p.to_path_buf())
            .to_string_lossy()
            .into_owned()),
        "svg" => rasterize_svg(path, &bytes),
        _ => Err(format!(
            "material(image=\"{path}\"): use an .svg (text and shapes, drawn here), .png or .jpg"
        )),
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn rasterize_svg(path: &str, bytes: &[u8]) -> Result<String, String> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    SVG_PIXELS.hash(&mut h);
    let dir = std::env::temp_dir().join("neoblender-svg");
    let out: PathBuf = dir.join(format!("{:016x}.png", h.finish()));
    if out.is_file() {
        return Ok(out.to_string_lossy().into_owned());
    }
    let mut opt = resvg::usvg::Options::default();
    if let Some(parent) = Path::new(path).parent() {
        opt.resources_dir = Some(parent.to_path_buf());
    }
    // System fonts, loaded once per process when text first needs them.
    static FONTS: std::sync::OnceLock<resvg::usvg::FontdbResolver> = std::sync::OnceLock::new();
    let resolvers = resvg::usvg::Resolvers {
        font: FONTS.get_or_init(resvg::usvg::FontdbResolver::system),
        ..Default::default()
    };
    let tree = resvg::usvg::Tree::from_data(bytes, &opt, &resolvers)
        .map_err(|e| format!("material(image=\"{path}\"): not a valid SVG ({e})"))?;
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
    matches!(key, "project" | "image")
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
