//! glTF reads one texture for base color and opacity, and another for
//! roughness and metallic. Imported OBJ and three.js materials often have
//! independent maps, or only one of the two scalar channels.
use super::{BinBuilder, TextureWriter};
use neoblender_image::{decode_limited, Image, ImageExt};
use neoblender_ir::{ImageMap, Material, SceneImages};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::io::Read;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Packing {
    BaseAlpha,
    RoughMetal,
}

// We apply the shared UV transform when writing the texture info, not
// when baking pixels. Only the relative row orientation affects the PNG.
#[derive(Eq, Hash, PartialEq)]
pub(super) struct Key {
    kind: Packing,
    first: Option<(String, bool)>,
    second: Option<(String, bool)>,
    flip: bool,
    sampler: (u32, u32, bool),
}

fn compatible(a: &ImageMap, b: &ImageMap) -> bool {
    a.uv_set == b.uv_set
        && a.transform == b.transform
        && a.wrap_s == b.wrap_s
        && a.wrap_t == b.wrap_t
        && a.nearest == b.nearest
}

fn direct(kind: Packing, first: Option<&ImageMap>, second: Option<&ImageMap>) -> bool {
    match (kind, first, second) {
        (Packing::BaseAlpha, Some(a), None) => a.srgb,
        (Packing::RoughMetal, Some(a), Some(b)) => !a.srgb && !b.srgb && a.path == b.path && a.flip_y == b.flip_y,
        _ => false,
    }
}

impl TextureWriter {
    // Encode independent atlas layers together, then append them to the
    // GLB in the same deterministic order as the serial path. One material
    // at a time, with at most 32 MiB of input in flight. Packed pairs and
    // external files still go through their ordinary paths.
    pub(super) fn prepare_images(&mut self, maps: &neoblender_ir::MaterialMaps) {
        use rayon::prelude::*;
        if cfg!(target_arch = "wasm32") {
            return;
        }
        let base = maps
            .base_color
            .as_ref()
            .filter(|m| direct(Packing::BaseAlpha, Some(m), maps.alpha.as_ref()));
        let orm = maps
            .roughness
            .as_ref()
            .filter(|m| direct(Packing::RoughMetal, Some(m), maps.metallic.as_ref()));
        let mut inputs: Vec<(&str, &Image)> = Vec::new();
        let mut bytes = 0;
        for map in [
            base,
            orm,
            maps.normal.as_ref(),
            maps.ao.as_ref(),
            maps.emissive.as_ref().filter(|_| !maps.unlit),
        ]
        .into_iter()
        .flatten()
        {
            let Some(image) = self.sources.get(&map.path) else {
                continue;
            };
            let n = image.rgba.len();
            if n < 65536
                || bytes + n > 32 << 20
                || self.image_of.contains_key(&map.path)
                || inputs.iter().any(|(path, _)| *path == map.path)
            {
                continue;
            }
            bytes += n;
            inputs.push((&map.path, image));
        }
        if inputs.len() > 1 && rayon::current_num_threads() > 1 {
            let encoded = inputs
                .into_par_iter()
                .map(|(path, image)| (path.to_owned(), image.encode_png()))
                .collect::<Vec<_>>();
            self.ready.extend(encoded);
        }
    }

    pub(super) fn combined(
        &mut self,
        bin: &mut BinBuilder,
        kind: Packing,
        first: Option<&ImageMap>,
        mut second: Option<&ImageMap>,
        extensions: &mut BTreeSet<String>,
    ) -> Option<Map<String, Value>> {
        let map = first.or(second)?;
        let strict = cfg!(all(target_arch = "wasm32", target_os = "unknown"))
            || first
                .into_iter()
                .chain(second)
                .any(|m| self.sources.get(&m.path).is_some());
        if let (Some(a), Some(b)) = (first, second) {
            if !compatible(a, b) {
                if strict {
                    self.error.get_or_insert_with(|| {
                        format!(
                            "incompatible UVs or samplers for {kind:?} maps '{}' and '{}'",
                            a.path, b.path
                        )
                    });
                    return None;
                }
                eprintln!(
                    "neoblender glb export: '{}' and '{}' require different UVs or samplers; keeping '{}' for {kind:?}",
                    a.path, b.path, a.path
                );
                second = None;
            }
        }
        // Preserve both the bytes and cross-slot deduplication of ordinary
        // glTF assets, including a JPEG used for occlusion as well.
        if direct(kind, first, second) {
            return self.info(bin, map, extensions);
        }

        let source = |m: &ImageMap| (m.path.clone(), m.srgb);
        let key = Key {
            kind,
            first: first.map(source),
            second: second.map(source),
            flip: second.is_some_and(|s| s.flip_y != map.flip_y),
            sampler: (map.wrap_s, map.wrap_t, map.nearest),
        };
        let image = if let Some(idx) = self.packed_of.get(&key) {
            (*idx)?
        } else {
            let packed = pack(kind, first, second, strict, &self.sources)
                .and_then(|im| im.encode_png())
                .map_err(|e| {
                    if strict {
                        self.error
                            .get_or_insert_with(|| format!("cannot pack {kind:?} for '{}': {e}", map.path));
                    } else {
                        eprintln!("neoblender glb export: {kind:?} for '{}' skipped: {e}", map.path);
                    }
                })
                .ok();
            let idx = packed.map(|bytes| {
                let bv = bin.push_view(&bytes, None);
                self.images.push(json!({
                    "name": format!("{kind:?}"), "bufferView": bv, "mimeType": "image/png"
                }));
                self.images.len() - 1
            });
            self.packed_of.insert(key, idx);
            idx?
        };
        Some(self.info_for_image(map, image, extensions))
    }
}

// At most two sources and one output are resident while packing. Bound the
// encoded input as well as the decoded area, including the joint dimensions
// of a tall image and a wide one.
const MAX_PIXELS: u64 = 8192 * 8192;
fn load(map: &ImageMap) -> Option<Image> {
    fn read(path: &str) -> Result<Image, String> {
        let mut bytes = Vec::new();
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let limit = 4 * MAX_PIXELS + (1 << 20);
        file.take(limit + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > limit {
            return Err("encoded image too large for channel packing".into());
        }
        decode_limited(&bytes, MAX_PIXELS)
    }
    read(&map.path)
        .map_err(|e| eprintln!("neoblender glb export: texture '{}' omitted: {e}", map.path))
        .ok()
}

fn byte(x: f32) -> u8 {
    (255. * x + 0.5) as u8
}

fn srgb(x: f32) -> u8 {
    byte(if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    })
}

// Most MTL and three.js sets have matching dimensions and conventional
// color spaces. Reuse the first pixel buffer and keep its RGB bytes exact.
fn aligned(kind: Packing, mut out: Image, second: Option<&Image>, flip: bool) -> Image {
    let stride = out.width as usize * 4;
    let rows = out.height as usize;
    for (y, row) in out.rgba.chunks_exact_mut(stride).enumerate() {
        let begin = (if flip { rows - 1 - y } else { y }) * stride;
        let other = second.map(|im| &im.rgba[begin..begin + stride]);
        for (i, pixel) in row.chunks_exact_mut(4).enumerate() {
            match kind {
                Packing::RoughMetal => {
                    let metal = other.map_or(255, |src| src[4 * i + 2]);
                    pixel.copy_from_slice(&[255, pixel[1], metal, 255]);
                }
                Packing::BaseAlpha => {
                    let alpha = other.map_or(255, |src| src[4 * i + 1]);
                    pixel[3] = ((u16::from(pixel[3]) * u16::from(alpha) + 127) / 255) as u8;
                }
            }
        }
    }
    out
}

fn pack(
    kind: Packing,
    first: Option<&ImageMap>,
    second: Option<&ImageMap>,
    require_all: bool,
    sources: &SceneImages,
) -> Result<Image, String> {
    let source = |m: &ImageMap| {
        if let Some(pixels) = sources.get(&m.path) {
            Some(Cow::Borrowed(pixels.as_ref()))
        } else if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
            None
        } else {
            load(m).map(Cow::Owned)
        }
    };
    let shared = first.zip(second).is_some_and(|(a, b)| a.path == b.path);
    let a = first.and_then(source);
    let aux = second.filter(|_| !shared).and_then(source);
    let b = if shared { a.as_ref() } else { aux.as_ref() };
    if require_all && (first.is_some() != a.is_some() || second.is_some() != b.is_some()) {
        return Err("missing source map".into());
    }
    let mut width = 0;
    let mut height = 0;
    for image in a.iter().chain(b) {
        width = width.max(image.width);
        height = height.max(image.height);
    }
    let limit = if a.iter().chain(b).any(|im| matches!(im, Cow::Borrowed(_))) {
        SceneImages::MAX_TEXELS
    } else {
        MAX_PIXELS
    };
    if width == 0 || u64::from(width) * u64::from(height) > limit {
        return Err(format!("invalid combined size {width}x{height}"));
    }
    let flip = first.zip(second).is_some_and(|(a, b)| a.flip_y != b.flip_y);
    let conventional = first.is_none_or(|m| m.srgb == (kind == Packing::BaseAlpha)) && second.is_none_or(|m| !m.srgb);
    if !shared && conventional && a.iter().chain(b).all(|im| (im.width, im.height) == (width, height)) {
        let out = a.map(Cow::into_owned).unwrap_or_else(|| Image {
            width,
            height,
            rgba: vec![255; width as usize * height as usize * 4],
        });
        return Ok(aligned(kind, out, aux.as_deref(), flip));
    }
    let a = first.zip(a.as_deref());
    let b = second.zip(b.map(|im| im.as_ref()));
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        let y2 = if flip { height - 1 - y } else { y };
        for x in 0..width {
            let sample = |source: Option<(&ImageMap, &Image)>, row: u32| {
                let Some((map, image)) = source else { return [1.; 4] };
                let coord = |p: u32, src: u32, dst: u32| {
                    if src == dst {
                        p as f32
                    } else {
                        (p as f32 + 0.5) * (src as f32 / dst as f32) - 0.5
                    }
                };
                image.sample_xy(map, coord(x, image.width, width), coord(row, image.height, height))
            };
            // Match LoadedMaps::shade and ::transparency. Missing inputs
            // multiply their material factors by one, regardless of the
            // value in that channel of the other texture.
            let l = sample(a, y);
            let r = sample(b, y2);
            let pixel = match kind {
                Packing::RoughMetal => [255, byte(l[1]), byte(r[2]), 255],
                Packing::BaseAlpha => [srgb(l[0]), srgb(l[1]), srgb(l[2]), byte(l[3] * r[1])],
            };
            rgba.extend_from_slice(&pixel);
        }
    }
    Ok(Image { width, height, rgba })
}

/// Compare channels that were combined for GLB with the read-back pixels.
/// The caller already checks absent texture slots. Direct PNG and JPEG
/// references need no repacking. Run once per material pair, not per node.
pub fn packed_texture_issues(expected: &Material, actual: &Material) -> Vec<&'static str> {
    let mut issues = Vec::new();
    let (Some(src), Some(dst)) = (&expected.maps, &actual.maps) else {
        return issues;
    };
    if (src.base_color.is_some() || src.alpha.is_some()) && dst.base_color.is_some() {
        if src.alpha_test > 0. {
            if (src.alpha_test - dst.alpha_test).abs() > 1e-5 || dst.alpha_test <= 0. {
                issues.push("alpha cutoff changed");
            }
        } else if src.transparent && !dst.transparent {
            issues.push("alpha blending disabled");
        }
        if (src.alpha_test > 0. || src.transparent) && (expected.alpha.clamp(0., 1.) - actual.alpha).abs() > 1e-5 {
            issues.push("opacity factor changed");
        }
    }
    for (kind, first, second, written) in [
        (Packing::BaseAlpha, &src.base_color, &src.alpha, &dst.base_color),
        (Packing::RoughMetal, &src.roughness, &src.metallic, &dst.roughness),
    ] {
        let (first, second) = (first.as_ref(), second.as_ref());
        let Some(written) = written else { continue };
        if first.is_none() && second.is_none() {
            continue;
        }
        if first.zip(second).is_some_and(|(a, b)| !compatible(a, b)) {
            issues.push(match kind {
                Packing::BaseAlpha => "alpha map omitted due to incompatible UVs or sampler",
                Packing::RoughMetal => "metallic map omitted due to incompatible UVs or sampler",
            });
            continue;
        }
        if direct(kind, first, second) {
            continue;
        }
        let matches = pack(kind, first, second, true, &SceneImages::default()).is_ok_and(|packed| {
            load(written).is_some_and(|file| {
                (packed.width, packed.height) == (file.width, file.height) && packed.rgba == file.rgba
            })
        });
        if !matches {
            issues.push(match kind {
                Packing::BaseAlpha => "packed base color or alpha pixels differ or could not be verified",
                Packing::RoughMetal => "packed roughness or metallic pixels differ or could not be verified",
            });
        }
    }
    issues
}
