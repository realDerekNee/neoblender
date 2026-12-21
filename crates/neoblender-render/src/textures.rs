//! CPU texture sampling for captured image materials. Pixels are immutable;
//! color texels are linearized before interpolation, while data maps remain
//! linear. The IR preserves the source UV transform and wrap/filter metadata.
use crate::bvh::PackedTri;
use neoblender_ir::{ImageMap, Material, MaterialMaps};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock, Weak},
};

#[derive(Debug)]
pub(crate) struct Image {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgba: Vec<u8>,
}
type ImageCache = Mutex<HashMap<String, Weak<Image>>>;
static IMAGES: OnceLock<ImageCache> = OnceLock::new();
/// Images handed over in memory (decoded RGBA8, rows top to bottom), looked up by the `ImageMap::path`
/// they were registered under before any file is read. Browsers (WebAssembly) have no file system: a
/// viewer decodes its textures itself and registers them here, e.g. as `mem:<key>`.
static REGISTERED: OnceLock<Mutex<HashMap<String, Arc<Image>>>> = OnceLock::new();

/// Register an in-memory texture under `path` (replacing an earlier one). `rgba` must hold
/// `width * height * 4` bytes; returns an error otherwise.
pub fn register_image(path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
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
    let image = Arc::new(Image { width, height, rgba });
    REGISTERED
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "texture registry lock")?
        .insert(path.to_owned(), image);
    Ok(())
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
    let mut cache = IMAGES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "texture cache lock")?;
    if let Some(image) = cache.get(path).and_then(Weak::upgrade) {
        return Ok(image);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let img = Arc::new(decode_image(&bytes).map_err(|e| format!("{path}: {e}"))?);
    cache.insert(path.to_owned(), Arc::downgrade(&img));
    Ok(img)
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
    let mut rgba = Vec::with_capacity(n * 4);
    let data = &bytes[..info.buffer_size()];
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(data),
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
fn linear(v: u8, srgb: bool) -> f32 {
    if !srgb {
        return v as f32 / 255.0;
    }
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let x = i as f32 / 255.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        })
    })[v as usize]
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
        for p in self.image.rgba.chunks_exact(4) {
            for i in 0..3 {
                sum[i] += 2. * linear(p[i], self.spec.srgb) as f64 - 1.;
            }
        }
        sum.map(|v| (v / (self.image.rgba.len() / 4).max(1) as f64) as f32)
    }

    pub(crate) fn load(spec: &ImageMap) -> Option<Self> {
        match load_image(&spec.path) {
            Ok(image) => Some(Self {
                spec: spec.clone(),
                image,
            }),
            Err(e) => {
                eprintln!("neoblender texture: {e}");
                None
            }
        }
    }
    fn transform(&self, uv: [f32; 2]) -> [f32; 2] {
        let m = self.spec.transform;
        [m[0] * uv[0] + m[3] * uv[1] + m[6], m[1] * uv[0] + m[4] * uv[1] + m[7]]
    }
    fn index(i: i64, n: u32, wrap: u32) -> usize {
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
    fn texel(&self, x: i64, y: i64) -> [f32; 4] {
        let i = (Self::index(y, self.image.height, self.spec.wrap_t) * self.image.width as usize
            + Self::index(x, self.image.width, self.spec.wrap_s))
            * 4;
        let p = &self.image.rgba[i..i + 4];
        [
            linear(p[0], self.spec.srgb),
            linear(p[1], self.spec.srgb),
            linear(p[2], self.spec.srgb),
            p[3] as f32 / 255.,
        ]
    }
    pub(crate) fn sample(&self, uv: [f32; 2]) -> [f32; 4] {
        let [u, mut v] = self.transform(uv);
        if self.spec.flip_y {
            v = 1. - v;
        }
        if !u.is_finite() || !v.is_finite() {
            return [1.; 4];
        }
        let x = u * self.image.width as f32 - 0.5;
        let y = v * self.image.height as f32 - 0.5;
        if self.spec.nearest {
            return self.texel((x + 0.5).floor() as i64, (y + 0.5).floor() as i64);
        }
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let a = self.texel(x0 as i64, y0 as i64);
        let b = self.texel(x0 as i64 + 1, y0 as i64);
        let c = self.texel(x0 as i64, y0 as i64 + 1);
        let d = self.texel(x0 as i64 + 1, y0 as i64 + 1);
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
    pub(crate) fn load(s: &MaterialMaps) -> Self {
        let l = |o: &Option<ImageMap>| o.as_ref().and_then(LoadedMap::load);
        Self {
            base: l(&s.base_color),
            rough: l(&s.roughness),
            metallic: l(&s.metallic),
            emission: l(&s.emissive),
            alpha: l(&s.alpha),
            normal: l(&s.normal),
            // glTF occlusion only scales indirect light, which the path tracer computes itself.
            ao: if s.ao_indirect_only { None } else { l(&s.ao) },
            scale: s.normal_scale,
            ao_strength: s.ao_strength,
            alpha_test: s.alpha_test,
            transparent: s.transparent,
            unlit: s.unlit,
        }
    }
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
        let ao = 1. + (sample(&self.ao, t, u, v)[0] - 1.) * self.ao_strength.clamp(0., 1.);
        surf.base = std::array::from_fn(|i| surf.base[i] * b[i] * ao);
        surf.rough *= sample(&self.rough, t, u, v)[1];
        surf.metallic *= sample(&self.metallic, t, u, v)[2];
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
        assert!(LoadedMaps::load(&maps).ao.is_some());
        maps.ao_indirect_only = true;
        assert!(LoadedMaps::load(&maps).ao.is_none());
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
