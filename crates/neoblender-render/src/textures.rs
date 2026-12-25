//! CPU texture sampling for captured image materials. Pixels are immutable;
//! color texels are linearized before interpolation, while data maps remain
//! linear. The IR preserves the source UV transform and wrap/filter metadata.
use crate::bvh::PackedTri;
use neoblender_ir::{ImageMap, Material, MaterialMaps};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Debug)]
pub(crate) struct Image {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgba: Vec<u8>,
}

// A render owns immutable pixels. A different render may reference the same
// path after an in-place edit, even with unchanged size and timestamp. Retain
// the encoded bytes for an exact check and charge both buffers to the budget.
const IMAGE_CACHE_BYTES: usize = 96 << 20;
const IMAGE_CACHE_ENTRIES: usize = 64;

struct FileImage {
    path: String,
    source: Vec<u8>,
    image: Arc<Image>,
}

impl FileImage {
    fn size(&self) -> usize {
        self.path.capacity() + self.source.capacity() + self.image.rgba.capacity()
    }
}

#[derive(Default)]
struct FileCache(VecDeque<Arc<FileImage>>);

impl FileCache {
    fn recent(&mut self, path: &str) -> Option<Arc<FileImage>> {
        let i = self.0.iter().position(|e| e.path == path)?;
        let entry = self.0.remove(i)?;
        self.0.push_back(entry.clone());
        Some(entry)
    }

    fn insert(&mut self, entry: FileImage, budget: usize) {
        self.0.retain(|e| e.path != entry.path);
        if entry.size() > budget {
            return;
        }
        let mut size = self.0.iter().map(|e| e.size()).sum::<usize>() + entry.size();
        while self.0.len() >= IMAGE_CACHE_ENTRIES || size > budget {
            size -= self.0.pop_front().unwrap().size();
        }
        self.0.push_back(Arc::new(entry));
    }
}

static IMAGES: Mutex<FileCache> = Mutex::new(FileCache(VecDeque::new()));

/// Images handed over in memory (decoded RGBA8, rows top to bottom), looked up by the `ImageMap::path`
/// they were registered under before any file is read. Browsers (WebAssembly) have no file system: a
/// viewer decodes its textures itself and registers them here, e.g. as `mem:<key>`.
static REGISTERED: OnceLock<Mutex<HashMap<String, Arc<Image>>>> = OnceLock::new();

/// Register an in-memory texture under `path` (replacing an earlier one). `rgba` must hold
/// `width * height * 4` bytes; returns an error otherwise.
pub fn register_image(path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
    let image = rgba_image(path, width, height, rgba)?;
    REGISTERED
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "texture registry lock")?
        .insert(path.to_owned(), image);
    Ok(())
}

fn rgba_image(path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<Arc<Image>, String> {
    if width == 0 || height == 0 || width as u64 * height as u64 > MAX_TEXELS {
        return Err(format!("{path}: invalid texture size {width}x{height}"));
    }
    if rgba.len() as u64 != width as u64 * height as u64 * 4 {
        return Err(format!(
            "{path}: expected {} RGBA bytes, got {}",
            width as u64 * height as u64 * 4,
            rgba.len()
        ));
    }
    Ok(Arc::new(Image { width, height, rgba }))
}

/// Drop every registered in-memory texture.
pub fn clear_registered_images() {
    if let Some(m) = REGISTERED.get() {
        if let Ok(mut m) = m.lock() {
            m.clear();
        }
    }
}

fn load_image(path: &str) -> Result<Arc<Image>, String> {
    if let Some(image) = REGISTERED
        .get()
        .and_then(|m| m.lock().ok().and_then(|m| m.get(path).cloned()))
    {
        return Ok(image);
    }
    if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        return Err(format!("no registered pixels for {path}"));
    }
    let enabled = neoblender_ir::envvar::var("TEXTURE_CACHE").as_deref() != Ok("0");
    load_file(path, enabled.then_some(&IMAGES))
}

fn load_file(path: &str, cache: Option<&Mutex<FileCache>>) -> Result<Arc<Image>, String> {
    // Never serialize file I/O, byte comparison or decoding behind the global lock.
    let source = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let cached = cache.and_then(|c| c.lock().ok()?.recent(path));
    if let Some(hit) = cached {
        if hit.source == source {
            return Ok(hit.image.clone());
        }
    }
    let image = Arc::new(decode_image(&source).map_err(|e| format!("{path}: {e}"))?);
    if let Some(mut cache) = cache.and_then(|c| c.lock().ok()) {
        cache.insert(
            FileImage {
                path: path.to_owned(),
                source,
                image: image.clone(),
            },
            IMAGE_CACHE_BYTES,
        );
    }
    Ok(image)
}

/// Share one snapshot per path while preparing a scene, including missing
/// maps. Several materials and the camera can use different samplers on it.
#[derive(Clone, Default)]
pub(crate) struct TextureLoader {
    images: HashMap<String, Option<Arc<Image>>>,
}

impl TextureLoader {
    pub(crate) fn add_image(&mut self, path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
        let image = rgba_image(path, width, height, rgba)?;
        self.images.insert(path.to_owned(), Some(image));
        Ok(())
    }

    pub(crate) fn load(&mut self, spec: &ImageMap) -> Option<LoadedMap> {
        let image = self.images.entry(spec.path.clone()).or_insert_with(|| {
            load_image(&spec.path)
                .map_err(|e| eprintln!("neoblender texture: {e}"))
                .ok()
        });
        Some(LoadedMap {
            spec: spec.clone(),
            image: image.clone()?,
        })
    }

    pub(crate) fn maps(&mut self, s: &MaterialMaps) -> LoadedMaps {
        let mut l = |o: &Option<ImageMap>| o.as_ref().and_then(|spec| self.load(spec));
        let rough = l(&s.roughness);
        let metallic = l(&s.metallic);
        // glTF occlusion only scales indirect light, which the path tracer computes itself.
        let ao = if s.ao_indirect_only { None } else { l(&s.ao) };
        // Channel selection happens after interpolation. A single ORM texture
        // can supply all three factors even if its channel metadata differs.
        let packed = |other: &Option<LoadedMap>| {
            rough
                .as_ref()
                .zip(other.as_ref())
                .is_some_and(|(r, m)| r.same_sampler(m))
        };
        LoadedMaps {
            metal_from_rough: packed(&metallic),
            ao_from_rough: packed(&ao),
            base: l(&s.base_color),
            rough,
            metallic,
            emission: l(&s.emissive),
            alpha: l(&s.alpha),
            normal: l(&s.normal),
            ao,
            scale: s.normal_scale,
            ao_strength: s.ao_strength,
            alpha_test: s.alpha_test,
            transparent: s.transparent,
            unlit: s.unlit,
        }
    }
}

/// Largest decoded texture accepted (16384 x 16384 RGBA8 = 1 GiB): imported assets are untrusted input.
const MAX_TEXELS: u64 = 1 << 28;

/// Decode a PNG or JPEG (sniffed from the bytes, not the file name) into 8-bit RGBA, rows top to bottom.
pub(crate) fn decode_image(bytes: &[u8]) -> Result<Image, String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(bytes)
    } else {
        let kind = if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            "WebP"
        } else if bytes.starts_with(b"\xABKTX 20\xBB") {
            "KTX2"
        } else if bytes.starts_with(b"\x76\x2f\x31\x01") {
            "OpenEXR"
        } else {
            "unknown"
        };
        Err(format!(
            "unsupported image format ({kind}); textures must be PNG or JPEG"
        ))
    }
}

fn decode_png(bytes: &[u8]) -> Result<Image, String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    {
        let info = reader.info();
        if info.width as u64 * info.height as u64 > MAX_TEXELS {
            return Err(format!("PNG too large ({}x{})", info.width, info.height));
        }
    }
    let mut bytes = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut bytes).map_err(|e| e.to_string())?;
    let n = info.width as usize * info.height as usize;
    // In the common RGBA case the decoder has already filled the final buffer.
    let mut rgba = Vec::with_capacity(if info.color_type == png::ColorType::Rgba {
        0
    } else {
        n * 4
    });
    let data = &bytes[..info.buffer_size()];
    match info.color_type {
        png::ColorType::Rgba => {
            bytes.truncate(info.buffer_size());
            rgba = bytes;
        }
        png::ColorType::Rgb => {
            for p in data.chunks_exact(3) {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255])
            }
        }
        png::ColorType::Grayscale => {
            for &v in data {
                rgba.extend_from_slice(&[v, v, v, 255])
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for p in data.chunks_exact(2) {
                rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]])
            }
        }
        _ => return Err("unsupported PNG color type".into()),
    }
    if rgba.len() != n * 4 {
        return Err("invalid image size".into());
    }
    Ok(Image {
        width: info.width,
        height: info.height,
        rgba,
    })
}

fn decode_jpeg(bytes: &[u8]) -> Result<Image, String> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    decoder.read_info().map_err(|e| format!("JPEG: {e}"))?;
    let info = decoder.info().ok_or("JPEG: missing header")?;
    let (w, h) = (info.width as u32, info.height as u32);
    if w as u64 * h as u64 > MAX_TEXELS {
        return Err(format!("JPEG too large ({w}x{h})"));
    }
    decoder.set_max_decoding_buffer_size(usize::MAX);
    let data = decoder.decode().map_err(|e| format!("JPEG: {e}"))?;
    let n = w as usize * h as usize;
    let mut rgba = Vec::with_capacity(n * 4);
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            for p in data.chunks_exact(3) {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255])
            }
        }
        jpeg_decoder::PixelFormat::L8 => {
            for &v in &data {
                rgba.extend_from_slice(&[v, v, v, 255])
            }
        }
        // 16-bit grayscale (lossless JPEG), big-endian: keep the high byte like PNG STRIP_16.
        jpeg_decoder::PixelFormat::L16 => {
            for p in data.chunks_exact(2) {
                rgba.extend_from_slice(&[p[0], p[0], p[0], 255])
            }
        }
        // Adobe CMYK JPEGs store inverted ink values; jpeg-decoder returns them as decoded.
        jpeg_decoder::PixelFormat::CMYK32 => {
            for p in data.chunks_exact(4) {
                let k = p[3] as u32;
                let c = |x: u8| (x as u32 * k / 255) as u8;
                rgba.extend_from_slice(&[c(p[0]), c(p[1]), c(p[2]), 255])
            }
        }
    }
    if rgba.len() != n * 4 {
        return Err("JPEG: invalid image size".into());
    }
    Ok(Image {
        width: w,
        height: h,
        rgba,
    })
}
#[inline]
fn linear_table(srgb: bool) -> &'static [f32; 256] {
    static RAW: OnceLock<[f32; 256]> = OnceLock::new();
    static SRGB: OnceLock<[f32; 256]> = OnceLock::new();
    if !srgb {
        return RAW.get_or_init(|| std::array::from_fn(|i| i as f32 / 255.));
    }
    SRGB.get_or_init(|| {
        std::array::from_fn(|i| {
            let x = i as f32 / 255.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        })
    })
}
#[derive(Debug, Clone)]
pub(crate) struct LoadedMap {
    pub(crate) spec: ImageMap,
    pub(crate) image: Arc<Image>,
}
impl LoadedMap {
    pub(crate) fn at_hit(&self, t: &PackedTri, u: f32, v: f32) -> [f32; 4] {
        self.sample(uv(t, u, v, self.spec.uv_set))
    }

    /// First moment of a tangent-space normal chart before normalization.
    /// For unresolved, isotropic bump only. Length encodes cancellation.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn normal_moment(&self) -> [f32; 3] {
        let mut sum = [0f64; 3];
        let table = linear_table(self.spec.srgb);
        for p in self.image.rgba.chunks_exact(4) {
            for i in 0..3 {
                sum[i] += 2. * table[p[i] as usize] as f64 - 1.;
            }
        }
        sum.map(|v| (v / (self.image.rgba.len() / 4).max(1) as f64) as f32)
    }

    fn same_sampler(&self, other: &Self) -> bool {
        let (a, b) = (&self.spec, &other.spec);
        Arc::ptr_eq(&self.image, &other.image)
            && a.transform == b.transform
            && a.uv_set == b.uv_set
            && a.srgb == b.srgb
            && a.wrap_s == b.wrap_s
            && a.wrap_t == b.wrap_t
            && a.nearest == b.nearest
            && a.flip_y == b.flip_y
    }

    fn transform(&self, uv: [f32; 2]) -> [f32; 2] {
        let m = self.spec.transform;
        [m[0] * uv[0] + m[3] * uv[1] + m[6], m[1] * uv[0] + m[4] * uv[1] + m[7]]
    }
    #[inline]
    fn index(i: i64, n: u32, wrap: u32) -> usize {
        if (i as u64) < n as u64 {
            return i as usize;
        }
        let n = n as i64;
        match wrap {
            1000 => i.rem_euclid(n) as usize,
            1002 => {
                let x = i.rem_euclid(n * 2);
                if x >= n {
                    (n * 2 - 1 - x) as usize
                } else {
                    x as usize
                }
            }
            _ => i.clamp(0, n - 1) as usize,
        }
    }
    #[inline]
    fn texel(&self, x: usize, y: usize, table: &[f32; 256]) -> [f32; 4] {
        let i = (y * self.image.width as usize + x) * 4;
        let p = &self.image.rgba[i..i + 4];
        [
            table[p[0] as usize],
            table[p[1] as usize],
            table[p[2] as usize],
            p[3] as f32 / 255.,
        ]
    }

    pub(crate) fn sample(&self, uv: [f32; 2]) -> [f32; 4] {
        let [u, mut v] = self.transform(uv);
        if self.spec.flip_y {
            v = 1. - v;
        }
        let x = u * self.image.width as f32 - 0.5;
        let y = v * self.image.height as f32 - 0.5;
        if !x.is_finite() || !y.is_finite() {
            return [1.; 4];
        }
        let table = linear_table(self.spec.srgb);
        let col = |i| Self::index(i, self.image.width, self.spec.wrap_s);
        let row = |i| Self::index(i, self.image.height, self.spec.wrap_t);
        if self.spec.nearest {
            return self.texel(col((x + 0.5).floor() as i64), row((y + 0.5).floor() as i64), table);
        }
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (left, right) = (col(x0), col(x0.saturating_add(1)));
        let (top, bottom) = (row(y0), row(y0.saturating_add(1)));
        let a = self.texel(left, top, table);
        let b = self.texel(right, top, table);
        let c = self.texel(left, bottom, table);
        let d = self.texel(right, bottom, table);
        std::array::from_fn(|i| (a[i] * (1. - fx) + b[i] * fx) * (1. - fy) + (c[i] * (1. - fx) + d[i] * fx) * fy)
    }
}
#[derive(Debug, Clone)]
pub(crate) struct LoadedMaps {
    pub(crate) base: Option<LoadedMap>,
    pub(crate) rough: Option<LoadedMap>,
    pub(crate) metallic: Option<LoadedMap>,
    pub(crate) emission: Option<LoadedMap>,
    pub(crate) alpha: Option<LoadedMap>,
    pub(crate) normal: Option<LoadedMap>,
    pub(crate) ao: Option<LoadedMap>,
    metal_from_rough: bool,
    ao_from_rough: bool,
    pub(crate) scale: [f32; 2],
    pub(crate) ao_strength: f32,
    pub(crate) alpha_test: f32,
    pub(crate) transparent: bool,
    pub(crate) unlit: bool,
}
#[derive(Clone, Copy)]
pub(crate) struct Surface {
    pub(crate) base: [f32; 3],
    pub(crate) rough: f32,
    pub(crate) metallic: f32,
    pub(crate) emission: [f32; 3],
    pub(crate) normal: [f32; 3],
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    if l > 1e-12 {
        a.map(|x| x / l)
    } else {
        [0.; 3]
    }
}
fn sample(map: &Option<LoadedMap>, t: &PackedTri, u: f32, v: f32) -> [f32; 4] {
    map.as_ref().map_or([1.; 4], |m| m.at_hit(t, u, v))
}
fn tri_uvs(t: &PackedTri, set: u32) -> [[f32; 2]; 3] {
    if set == 1 {
        t.extra_uv
    } else {
        [t.uv0, t.uv1, t.uv2]
    }
}
fn uv(t: &PackedTri, u: f32, v: f32, set: u32) -> [f32; 2] {
    let w = 1. - u - v;
    let [a, b, c] = tri_uvs(t, set);
    std::array::from_fn(|i| w * a[i] + u * b[i] + v * c[i])
}
impl LoadedMaps {
    pub(crate) fn has_alpha(&self) -> bool {
        self.transparent || self.alpha_test > 0.
    }
    pub(crate) fn spatial_emission(&self) -> bool {
        self.emission.is_some() || self.unlit
    }
    pub(crate) fn transparency(&self, m: &Material, t: &PackedTri, u: f32, v: f32) -> f32 {
        let a = (m.alpha * sample(&self.base, t, u, v)[3] * sample(&self.alpha, t, u, v)[1]).clamp(0., 1.);
        if self.alpha_test > 0. && a < self.alpha_test {
            1.
        } else if self.transparent {
            1. - a
        } else {
            0.
        }
    }
    pub(crate) fn shade(&self, m: &Material, t: &PackedTri, u: f32, v: f32, mut surf: Surface) -> Surface {
        let b = sample(&self.base, t, u, v);
        let e = sample(&self.emission, t, u, v);
        // AO is a raster approximation to indirect occlusion, not a second
        // physical occluder. Preserve it as an albedo modulation for now.
        let rough = sample(&self.rough, t, u, v);
        let metal = if self.metal_from_rough {
            rough
        } else {
            sample(&self.metallic, t, u, v)
        };
        let occlusion = if self.ao_from_rough {
            rough
        } else {
            sample(&self.ao, t, u, v)
        };
        let ao = 1. + (occlusion[0] - 1.) * self.ao_strength.clamp(0., 1.);
        surf.base = std::array::from_fn(|i| surf.base[i] * b[i] * ao);
        surf.rough *= rough[1];
        surf.metallic *= metal[2];
        surf.emission = std::array::from_fn(|i| surf.emission[i] * if self.unlit { b[i] } else { e[i] });
        if let Some(map) = &self.normal {
            let n = surf.normal;
            let [p0, p1, p2] = tri_uvs(t, map.spec.uv_set).map(|uv| map.transform(uv));
            let du = [p1[0] - p0[0], p1[1] - p0[1]];
            let dv = [p2[0] - p0[0], p2[1] - p0[1]];
            let det = du[0] * dv[1] - du[1] * dv[0];
            if det.abs() > 1e-10 {
                let tr: [f32; 3] = std::array::from_fn(|i| (t.e1[i] * dv[1] - t.e2[i] * du[1]) / det);
                let br: [f32; 3] = std::array::from_fn(|i| (t.e2[i] * du[0] - t.e1[i] * dv[0]) / det);
                let dt = dot(tr, n);
                let tangent = norm(std::array::from_fn(|i| tr[i] - n[i] * dt));
                let mut bitangent = cross(n, tangent);
                if dot(bitangent, br) < 0. {
                    bitangent = bitangent.map(|x| -x);
                }
                let c = map.sample(uv(t, u, v, map.spec.uv_set));
                let local = [
                    (2. * c[0] - 1.) * self.scale[0],
                    (2. * c[1] - 1.) * self.scale[1],
                    2. * c[2] - 1.,
                ];
                let bumped = norm(std::array::from_fn(|i| {
                    tangent[i] * local[0] + bitangent[i] * local[1] + n[i] * local[2]
                }));
                if dot(bumped, bumped) > 0. {
                    surf.normal = bumped;
                }
            }
        }
        let _ = m;
        surf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(srgb: bool, flip_y: bool, nearest: bool) -> LoadedMap {
        LoadedMap {
            spec: ImageMap {
                path: String::new(),
                transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                wrap_s: 1000,
                wrap_t: 1001,
                flip_y,
                srgb,
                channel: 0,
                uv_set: 0,
                nearest,
            },
            image: Arc::new(Image {
                width: 2,
                height: 2,
                rgba: vec![0, 0, 0, 255, 255, 255, 255, 255, 128, 64, 32, 128, 64, 128, 255, 64],
            }),
        }
    }
    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/../neoblender-export/testdata/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    }

    #[test]
    fn decodes_png_and_jpeg_by_content_not_name() {
        let near = |img: &Image, c: [u8; 3]| {
            img.rgba
                .chunks_exact(4)
                .all(|p| (0..3).all(|k| (p[k] as i32 - c[k] as i32).abs() <= 3) && p[3] == 255)
        };
        let img = decode_image(&fixture("solid_8x8.jpg")).unwrap();
        assert_eq!((img.width, img.height), (8, 8));
        assert!(near(&img, [200, 100, 50]));
        assert!(near(&decode_image(&fixture("gray_8x8.jpg")).unwrap(), [128, 128, 128]));
        let prog = decode_image(&fixture("progressive_16x16.jpg")).unwrap();
        assert!(prog.width == 16 && near(&prog, [10, 220, 90]));
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 2, 1);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header()
                .unwrap()
                .write_image_data(&[1, 2, 3, 4, 5, 6])
                .unwrap();
        }
        assert_eq!(decode_image(&png_bytes).unwrap().rgba, [1, 2, 3, 255, 4, 5, 6, 255]);
        let webp = decode_image(b"RIFF\x10\0\0\0WEBPVP8 ").unwrap_err();
        assert!(webp.contains("WebP"), "{webp}");
        assert!(decode_image(b"\xABKTX 20\xBB\r\n").unwrap_err().contains("KTX2"));
        // The file name does not matter: a JPEG saved as .png still decodes.
        let dir = std::env::temp_dir().join(format!("nb_tex_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("really_a_jpeg.png");
        std::fs::write(&p, fixture("solid_8x8.jpg")).unwrap();
        assert!(near(&load_image(p.to_str().unwrap()).unwrap(), [200, 100, 50]));
    }

    #[test]
    fn file_edits_are_visible_while_an_old_preview_is_alive() {
        // Simulate an asset tool replacing pixels in place and preserving the timestamp.
        let mut a = fixture("solid_8x8.jpg");
        let mut b = fixture("gray_8x8.jpg");
        let size = a.len().max(b.len());
        a.resize(size, 0);
        b.resize(size, 0);
        let path = std::env::temp_dir().join(format!("nb_tex_edit_{}.jpg", std::process::id()));
        let key = path.to_str().unwrap();
        std::fs::write(&path, &a).unwrap();
        let time = path.metadata().unwrap().modified().unwrap();
        let old = load_image(key).unwrap();
        std::fs::write(&path, &b).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(time)
            .unwrap();
        let edited = load_image(key).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(&old.rgba[..4], &decode_image(&a).unwrap().rgba[..4]);
        assert_eq!(&edited.rgba[..4], &decode_image(&b).unwrap().rgba[..4]);
        assert!(!Arc::ptr_eq(&old, &edited));
        assert!(load_image(key).is_err());
    }

    #[test]
    fn unchanged_files_reuse_decoded_pixels_between_renders() {
        let path = std::env::temp_dir().join(format!("nb_tex_reuse_{}.jpg", std::process::id()));
        let key = path.to_str().unwrap();
        std::fs::write(&path, fixture("solid_8x8.jpg")).unwrap();
        let cache = Mutex::new(FileCache::default());
        let previous = Arc::downgrade(&load_file(key, Some(&cache)).unwrap());
        let next = load_file(key, Some(&cache)).unwrap();
        let uncached = load_file(key, None).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(!Arc::ptr_eq(&next, &uncached));
        assert_eq!(next.rgba, uncached.rgba);
        assert!(std::sync::Weak::ptr_eq(&previous, &Arc::downgrade(&next)));
    }

    #[test]
    fn image_cache_accounts_for_both_buffers_and_evicts_the_least_recent() {
        let entry = |key: &str| FileImage {
            path: key.to_owned(),
            source: vec![0; 16],
            image: map(false, false, false).image,
        };
        let mut cache = FileCache::default();
        let budget = entry("a").size() * 2;
        cache.insert(entry("a"), budget);
        cache.insert(entry("b"), budget);
        let held = cache.recent("a").unwrap();
        cache.insert(entry("c"), budget);
        assert!(cache.recent("b").is_none());
        assert!(cache.recent("a").is_some());
        cache.insert(
            FileImage {
                source: vec![0; budget],
                ..entry("a")
            },
            budget,
        );
        assert!(cache.recent("a").is_none());
        assert!(cache.recent("c").is_some());
        assert_eq!(held.image.rgba.len(), 16);
        for i in 0..IMAGE_CACHE_ENTRIES + 3 {
            cache.insert(entry(&i.to_string()), IMAGE_CACHE_BYTES);
        }
        assert_eq!(cache.0.len(), IMAGE_CACHE_ENTRIES);
        assert!(cache.recent("0").is_none());
    }

    #[test]
    fn a_scene_shares_a_snapshot_even_across_different_samplers() {
        let path = std::env::temp_dir().join(format!("nb_tex_snapshot_{}.jpg", std::process::id()));
        std::fs::write(&path, fixture("solid_8x8.jpg")).unwrap();
        let mut spec = map(false, false, false).spec;
        spec.path = path.to_str().unwrap().into();
        let mut scene = TextureLoader::default();
        let a = scene.load(&spec).unwrap();
        std::fs::remove_file(&path).unwrap();
        spec.srgb = true;
        let b = scene.load(&spec).unwrap();
        assert!(Arc::ptr_eq(&a.image, &b.image));
        assert_ne!(a.sample([0.; 2]), b.sample([0.; 2]));
        assert!(TextureLoader::default().load(&spec).is_none());
    }

    #[test]
    fn gltf_occlusion_is_kept_but_not_applied() {
        let dir = std::env::temp_dir().join(format!("nb_ao_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("ao.jpg");
        std::fs::write(&p, fixture("gray_8x8.jpg")).unwrap();
        let mut spec = map(false, false, false).spec;
        spec.path = p.to_string_lossy().into_owned();
        let mut maps = MaterialMaps {
            ao: Some(spec),
            ..MaterialMaps::default()
        };
        assert!(TextureLoader::default().maps(&maps).ao.is_some());
        maps.ao_indirect_only = true;
        assert!(TextureLoader::default().maps(&maps).ao.is_none());
    }

    #[test]
    fn packed_maps_require_identical_pixels_and_sampling_parameters() {
        let a = map(false, false, false);
        let mut loader = TextureLoader::default();
        loader.images.insert(a.spec.path.clone(), Some(a.image.clone()));
        loader
            .images
            .insert("different".into(), Some(map(false, false, false).image));
        let maps = |metallic| MaterialMaps {
            roughness: Some(ImageMap {
                channel: 1,
                ..a.spec.clone()
            }),
            metallic: Some(metallic),
            ao: Some(a.spec.clone()),
            ..MaterialMaps::default()
        };
        let mut b = a.spec.clone();
        b.channel = 2;
        let packed = loader.maps(&maps(b.clone()));
        assert!(packed.metal_from_rough && packed.ao_from_rough);
        for i in 0..8 {
            let mut distinct = b.clone();
            match i {
                0 => distinct.path = "different".into(),
                1 => distinct.transform[6] = 0.25,
                2 => distinct.wrap_s = 1001,
                3 => distinct.wrap_t = 1000,
                4 => distinct.nearest = true,
                5 => distinct.flip_y = true,
                6 => distinct.uv_set = 1,
                _ => distinct.srgb = true,
            }
            let m = loader.maps(&maps(distinct));
            assert!(!m.metal_from_rough && m.ao_from_rough);
        }
        let mut indirect = maps(b);
        indirect.ao_indirect_only = true;
        let m = loader.maps(&indirect);
        assert!(m.metal_from_rough && !m.ao_from_rough);
        assert!(m.ao.is_none());
    }

    #[test]
    fn sampler_matches_four_independent_taps_including_seams() {
        let index = |x: i64, mode| match mode {
            1000 => x.rem_euclid(2) as usize,
            1002 => [0, 1, 1, 0][x.rem_euclid(4) as usize],
            _ => x.clamp(0, 1) as usize,
        };
        for wrap in [1000, 1001, 1002] {
            for srgb in [false, true] {
                let mut m = map(srgb, true, false);
                m.spec.wrap_s = wrap;
                m.spec.wrap_t = wrap;
                let tap = |x, y| {
                    let offset = 4 * (index(y, wrap) * 2 + index(x, wrap));
                    let table = linear_table(srgb);
                    let p = &m.image.rgba[offset..];
                    [
                        table[p[0] as usize],
                        table[p[1] as usize],
                        table[p[2] as usize],
                        p[3] as f32 / 255.,
                    ]
                };
                for i in -26..=26 {
                    for j in -18..=18 {
                        let (u, v) = (i as f32 / 12., j as f32 / 8.);
                        let (x, y) = (u * 2. - 0.5, (1. - v) * 2. - 0.5);
                        let (fx, fy) = (x - x.floor(), y - y.floor());
                        let (x, y) = (x.floor() as i64, y.floor() as i64);
                        let (a, b, c, d) = (tap(x, y), tap(x + 1, y), tap(x, y + 1), tap(x + 1, y + 1));
                        let expected = std::array::from_fn(|k| {
                            (a[k] * (1. - fx) + b[k] * fx) * (1. - fy) + (c[k] * (1. - fx) + d[k] * fx) * fy
                        });
                        assert_eq!(m.sample([u, v]), expected);
                    }
                }
                for x in [f32::MAX, f32::MIN, f32::NAN, f32::INFINITY, 1e30, -1e30] {
                    assert!(m.sample([x, x]).iter().all(|v| v.is_finite()));
                }
            }
        }
    }

    #[test]
    fn uv_wrap_orientation_and_color_space() {
        let a = map(true, false, true);
        assert_eq!(a.sample([0.25, 0.25]), [0., 0., 0., 1.]);
        assert_eq!(a.sample([1.75, 0.25]), [1., 1., 1., 1.]);
        let b = map(true, true, true);
        let c = b.sample([0.25, 0.25]);
        assert!((c[0] - 0.21586).abs() < 0.0001);
        assert!((c[3] - 128. / 255.).abs() < 1e-6);
        let c = map(false, true, true).sample([0.25, 0.25]);
        assert!((c[0] - 128. / 255.).abs() < 1e-6);
        let c = map(true, false, false).sample([0.5, 0.25]);
        assert!((c[0] - 0.5).abs() < 1e-6);
    }
}
