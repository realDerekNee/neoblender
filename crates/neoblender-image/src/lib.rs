//! Shared PNG/JPEG decoding and texture filtering. Renderers and exporters
//! must agree on channel order, wrap modes and linearizing before interpolation.
mod file;
mod texture_png;
pub use file::load_image_file;
use neoblender_ir::ImageMap;
use std::sync::OnceLock;

pub use neoblender_ir::TexturePixels as Image;

/// Largest decoded texture accepted (16384 x 16384 RGBA8 = 1 GiB): imported assets are untrusted input.
pub const MAX_TEXELS: u64 = 1 << 28;

/// Decode a PNG or JPEG (sniffed from the bytes, not the file name) into 8-bit RGBA, rows top to bottom.
pub fn decode_image(bytes: &[u8]) -> Result<Image, String> {
    decode_limited(bytes, MAX_TEXELS)
}

/// A consumer retaining multiple decoded sources can set a tighter bound.
pub fn decode_limited(bytes: &[u8], max_texels: u64) -> Result<Image, String> {
    let max_texels = max_texels.min(MAX_TEXELS);
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes, max_texels)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(bytes, max_texels)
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

fn decode_png(bytes: &[u8], max_texels: u64) -> Result<Image, String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    {
        let info = reader.info();
        if info.width as u64 * info.height as u64 > max_texels {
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

fn decode_jpeg(bytes: &[u8], max_texels: u64) -> Result<Image, String> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    decoder.read_info().map_err(|e| format!("JPEG: {e}"))?;
    let info = decoder.info().ok_or("JPEG: missing header")?;
    let (w, h) = (info.width as u32, info.height as u32);
    if w as u64 * h as u64 > max_texels {
        return Err(format!("JPEG too large ({w}x{h})"));
    }
    let precision = if info.coding_process == jpeg_decoder::CodingProcess::Lossless {
        let (bits, shift) = lossless_parameters(bytes).ok_or("JPEG: invalid lossless scan header")?;
        // jpeg-decoder 0.3.2 predicts from already shifted neighbors for
        // nonzero point transforms. Refuse the scan before decoding it.
        if shift != 0 {
            return Err(format!(
                "JPEG: unsupported lossless point transform {shift}. Export the texture as PNG or JPEG with point transform 0"
            ));
        }
        Some(bits)
    } else {
        None
    };
    decoder.set_max_decoding_buffer_size(max_texels as usize * 4);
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
        // jpeg-decoder returns right-aligned native-endian samples for
        // lossless grayscale at any precision between 9 and 16 bits.
        jpeg_decoder::PixelFormat::L16 => {
            let bits = precision
                .filter(|n| (9..=16).contains(n))
                .ok_or("JPEG: invalid lossless sample precision")?;
            for p in data.chunks_exact(2) {
                let v = (u16::from_ne_bytes([p[0], p[1]]) >> (bits - 8)) as u8;
                rgba.extend_from_slice(&[v, v, v, 255])
            }
        }
        // jpeg-decoder has already undone Adobe's inverted storage.
        // CMYK32 contains ink coverage, so zero black means full light.
        jpeg_decoder::PixelFormat::CMYK32 => {
            for p in data.chunks_exact(4) {
                let light = u32::from(255 - p[3]);
                let c = |ink: u8| (u32::from(255 - ink) * light / 255) as u8;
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

// Read precision and point transform from SOF3 and the first SOS,
// skipping length-delimited segments (including nested thumbnails).
fn lossless_parameters(bytes: &[u8]) -> Option<(u8, u8)> {
    let mut data = bytes.strip_prefix(&[0xff, 0xd8])?;
    let mut precision = None;
    loop {
        data = data.strip_prefix(&[0xff])?;
        while data.first() == Some(&0xff) {
            data = data.get(1..)?;
        }
        let (&marker, rest) = data.split_first()?;
        match marker {
            0xd9 => return None,
            0x01 | 0xd0..=0xd7 => data = rest,
            _ => {
                let len = u16::from_be_bytes(rest.get(..2)?.try_into().ok()?) as usize;
                let payload = rest.get(2..len)?;
                if marker == 0xc3 {
                    precision = payload.first().copied();
                } else if marker == 0xda {
                    return Some((precision?, *payload.last()? & 15));
                }
                data = rest.get(len..)?;
            }
        }
    }
}

/// Map color bytes to linear values before filtering. Alpha is always linear.
#[inline]
pub fn linear_table(srgb: bool) -> &'static [f32; 256] {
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
fn texel(image: &Image, x: usize, y: usize, table: &[f32; 256]) -> [f32; 4] {
    let i = (y * image.width as usize + x) * 4;
    let p = &image.rgba[i..i + 4];
    [
        table[p[0] as usize],
        table[p[1] as usize],
        table[p[2] as usize],
        p[3] as f32 / 255.,
    ]
}

/// Shared operations on a scene's immutable RGBA8 pixels.
pub trait ImageExt {
    /// Sample in texel coordinates with the specified wrapping and filtering.
    fn sample_xy(&self, spec: &ImageMap, x: f32, y: f32) -> [f32; 4];
    /// Lossless PNG encoding without a color transform.
    fn encode_png(&self) -> Result<Vec<u8>, String>;
}

impl ImageExt for Image {
    /// Sample in texel coordinates. The upper-left texel center is (0, 0).
    /// The caller has already applied the UV transform and vertical flip.
    #[inline]
    fn sample_xy(&self, spec: &ImageMap, x: f32, y: f32) -> [f32; 4] {
        if !x.is_finite() || !y.is_finite() {
            return [1.; 4];
        }
        let table = linear_table(spec.srgb);
        let col = |i| index(i, self.width, spec.wrap_s);
        let row = |i| index(i, self.height, spec.wrap_t);
        if spec.nearest {
            return texel(
                self,
                col((x + 0.5).floor() as i64),
                row((y + 0.5).floor() as i64),
                table,
            );
        }
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (left, right) = (col(x0), col(x0.saturating_add(1)));
        let (top, bottom) = (row(y0), row(y0.saturating_add(1)));
        let a = texel(self, left, top, table);
        let b = texel(self, right, top, table);
        let c = texel(self, left, bottom, table);
        let d = texel(self, right, bottom, table);
        std::array::from_fn(|i| (a[i] * (1. - fx) + b[i] * fx) * (1. - fy) + (c[i] * (1. - fx) + d[i] * fx) * fy)
    }

    /// Encode the complete RGBA8 image without applying a color transform.
    fn encode_png(&self) -> Result<Vec<u8>, String> {
        if self.width == 0
            || self.height == 0
            || u64::from(self.width) * u64::from(self.height) > MAX_TEXELS
            || self.rgba.len() != self.width as usize * self.height as usize * 4
        {
            return Err("invalid RGBA8 dimensions".into());
        }
        texture_png::encode(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adobe_cmyk_red_with_no_black_ink_stays_red() {
        // One 1x1 Adobe CMYK JPEG. Quantization by 8 and DC differences
        // +127, -127, -127, +127 give inverted samples 255, 1, 1, 255.
        let mut jpg = b"\xff\xd8\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00".to_vec();
        jpg.extend_from_slice(b"\xff\xdb\x00\x43\x00");
        jpg.extend([8; 64]);
        jpg.extend_from_slice(b"\xff\xc0\x00\x14\x08\x00\x01\x00\x01\x04C\x11\x00M\x11\x00Y\x11\x00K\x11\x00");
        jpg.extend_from_slice(b"\xff\xc4\x00\x26");
        for (table, symbol) in [(0, 7), (16, 0)] {
            jpg.extend([table, 1]);
            jpg.extend([0; 15]);
            jpg.push(symbol);
        }
        jpg.extend_from_slice(b"\xff\xda\x00\x0e\x04C\x00M\x00Y\x00K\x00\x00\x3f\x00\x7f\x00\x00\x0f\xef\xff\xd9");
        assert_eq!(decode_image(&jpg).unwrap().rgba, [255, 1, 1, 255]);
    }

    #[test]
    fn nonzero_lossless_point_transform_cannot_silently_change_a_uniform_texture() {
        // Two identical 8-bit grey samples encoded as zero differences.
        // With Pt=1 the decoder used to return [128, 0] instead of [128, 128].
        let mut jpg = b"\xff\xd8\xff\xc3\x00\x0b\x08\x00\x01\x00\x02\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01".to_vec();
        jpg.extend([0; 16]);
        jpg.extend_from_slice(b"\xff\xda\x00\x08\x01\x01\x00\x01\x00\x01\x3f\xff\xd9");
        let err = decode_image(&jpg).err().unwrap();
        assert!(err.contains("point transform 1") && err.contains("PNG"), "{err}");
        let pt = jpg.len() - 4;
        jpg[pt] = 0;
        assert_eq!(decode_image(&jpg).unwrap().rgba, [128, 128, 128, 255].repeat(2));
    }

    #[test]
    fn lossless_grayscale_jpegs_keep_the_most_significant_bits() {
        // A 1x1 SOF3 image with a zero difference from the initial mid-grey
        // predictor. Skip a fake frame marker inside an APP segment.
        for bits in [9, 12, 16] {
            let mut jpg = b"\xff\xd8\xff\xe1\x00\x07\xff\xc3\x00\x0b\x0a\xff\xc3\x00\x0b".to_vec();
            jpg.push(bits);
            jpg.extend_from_slice(b"\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01");
            jpg.extend([0; 16]);
            jpg.extend_from_slice(b"\xff\xda\x00\x08\x01\x01\x00\x01\x00\x00\x7f\xff\xd9");
            assert_eq!(decode_image(&jpg).unwrap().rgba, [128, 128, 128, 255]);
        }
    }

    #[test]
    fn rgba_png_round_trip_and_size_budget() {
        let mut image = Image {
            width: 2,
            height: 1,
            rgba: vec![17, 51, 117, 0, 6, 0, 255, 128],
        };
        let encoded = image.encode_png().unwrap();
        assert!(decode_limited(&encoded, 1).unwrap_err().contains("too large"));
        let decoded = decode_limited(&encoded, 2).unwrap();
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!(decoded.rgba, image.rgba);
        assert!(decode_image(&encoded[..40]).is_err());
        for size in [(0, 1), (1, 1), (4, 1), (u32::MAX, u32::MAX)] {
            (image.width, image.height) = size;
            assert!(image.encode_png().is_err());
        }
    }
}
