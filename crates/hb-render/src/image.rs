use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;
use std::path::Path;

/// RGBA8 image buffer with row-major pixel storage (top-left origin).
#[derive(Debug, Clone)]
pub struct ImageBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl ImageBuffer {
    pub fn new(width: u32, height: u32, bg: [u8; 4]) -> Self {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        let mut rgba = Vec::with_capacity(pixel_count * 4);
        for _ in 0..pixel_count {
            rgba.extend_from_slice(&bg);
        }
        Self { width, height, rgba }
    }

    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            self.rgba[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> [u8; 4] {
        if x < self.width && y < self.height {
            let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            [
                self.rgba[idx],
                self.rgba[idx + 1],
                self.rgba[idx + 2],
                self.rgba[idx + 3],
            ]
        } else {
            [0, 0, 0, 0]
        }
    }

    #[inline]
    pub fn blend_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let a = rgba[3] as u32;
        if a == 0 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        if a == 255 {
            self.rgba[idx..idx + 4].copy_from_slice(&rgba);
            return;
        }
        let inv_a = 255 - a;
        let dr = self.rgba[idx] as u32;
        let dg = self.rgba[idx + 1] as u32;
        let db = self.rgba[idx + 2] as u32;
        let da = self.rgba[idx + 3] as u32;

        self.rgba[idx] = ((rgba[0] as u32 * a + dr * inv_a + 127) / 255) as u8;
        self.rgba[idx + 1] = ((rgba[1] as u32 * a + dg * inv_a + 127) / 255) as u8;
        self.rgba[idx + 2] = ((rgba[2] as u32 * a + db * inv_a + 127) / 255) as u8;
        self.rgba[idx + 3] = (a + (da * inv_a + 127) / 255).min(255) as u8;
    }

    #[inline]
    fn blend_pixel_i32(&mut self, x: i32, y: i32, rgba: [u8; 4]) {
        if x >= 0 && y >= 0 {
            self.blend_pixel(x as u32, y as u32, rgba);
        }
    }

    /// Copy `src` into `self` at `(dst_x, dst_y)`, clipping safely to destination bounds.
    pub fn blit(&mut self, src: &ImageBuffer, dst_x: u32, dst_y: u32) {
        if dst_x >= self.width || dst_y >= self.height || src.width == 0 || src.height == 0 {
            return;
        }
        let copy_w = src.width.min(self.width - dst_x) as usize;
        let copy_h = src.height.min(self.height - dst_y) as usize;
        let src_stride = (src.width as usize) * 4;
        let dst_stride = (self.width as usize) * 4;
        let row_bytes = copy_w * 4;

        for row in 0..copy_h {
            let s_off = row * src_stride;
            let d_off = (dst_y as usize + row) * dst_stride + (dst_x as usize) * 4;
            self.rgba[d_off..d_off + row_bytes]
                .copy_from_slice(&src.rgba[s_off..s_off + row_bytes]);
        }
    }

    /// Draw an anti-aliased line segment (Xiaolin Wu algorithm) with alpha blending.
    pub fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 4]) {
        if color[3] == 0 {
            return;
        }
        if x0 == x1 && y0 == y1 {
            self.blend_pixel_i32(x0, y0, color);
            return;
        }
        let mut x0 = x0 as f32;
        let mut y0 = y0 as f32;
        let mut x1 = x1 as f32;
        let mut y1 = y1 as f32;

        let steep = (y1 - y0).abs() > (x1 - x0).abs();
        if steep {
            std::mem::swap(&mut x0, &mut y0);
            std::mem::swap(&mut x1, &mut y1);
        }
        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
        }

        let dx = x1 - x0;
        let dy = y1 - y0;
        let gradient = if dx.abs() < 1e-6 { 1.0 } else { dy / dx };
        let base_a = color[3] as f32;

        let mut plot = |px: i32, py: i32, cov: f32| {
            let a = (base_a * cov.clamp(0.0, 1.0)).round() as u8;
            if a > 0 {
                let c = [color[0], color[1], color[2], a];
                if steep {
                    self.blend_pixel_i32(py, px, c);
                } else {
                    self.blend_pixel_i32(px, py, c);
                }
            }
        };

        let xpxl1 = x0.round() as i32;
        let xpxl2 = x1.round() as i32;
        let mut intery = y0 + gradient * (xpxl1 as f32 - x0);

        for x in xpxl1..=xpxl2 {
            let iy = intery.floor() as i32;
            let frac = intery - iy as f32;
            plot(x, iy, 1.0 - frac);
            plot(x, iy + 1, frac);
            intery += gradient;
        }
    }

    /// Draw a thicker anti-aliased line segment (for trajectories and axis gizmos).
    pub fn draw_thick_line(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: f32,
        color: [u8; 4],
    ) {
        if color[3] == 0 {
            return;
        }
        let r = radius.max(0.5);
        let pad = (r + 1.5).ceil() as i32;
        let min_x = (x0.min(x1).floor() as i32 - pad).max(0);
        let max_x = (x0.max(x1).ceil() as i32 + pad).min(self.width as i32 - 1);
        let min_y = (y0.min(y1).floor() as i32 - pad).max(0);
        let max_y = (y0.max(y1).ceil() as i32 + pad).min(self.height as i32 - 1);
        if min_x > max_x || min_y > max_y {
            return;
        }

        let vx = x1 - x0;
        let vy = y1 - y0;
        let len_sq = vx * vx + vy * vy;
        let base_a = color[3] as f32;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let cy = py as f32 + 0.5;
                let t = if len_sq > 1e-6 {
                    (((cx - x0) * vx + (cy - y0) * vy) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = cx - (x0 + t * vx);
                let dy = cy - (y0 + t * vy);
                let dist = (dx * dx + dy * dy).sqrt();
                let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let a = (base_a * cov).round() as u8;
                    self.blend_pixel(px as u32, py as u32, [color[0], color[1], color[2], a]);
                }
            }
        }
    }

    /// Draw a filled disc with anti-aliased edges.
    pub fn draw_circle(&mut self, cx: f32, cy: f32, radius: f32, color: [u8; 4]) {
        self.draw_thick_line(cx, cy, cx, cy, radius, color);
    }

    /// Draw a rectangle (filled or 1px outline) with alpha blending.
    pub fn draw_rect(&mut self, x: i32, y: i32, w: u32, h: u32, color: [u8; 4], filled: bool) {
        if w == 0 || h == 0 || color[3] == 0 {
            return;
        }
        let x0 = x;
        let y0 = y;
        let x1 = x.saturating_add(w as i32 - 1);
        let y1 = y.saturating_add(h as i32 - 1);

        if filled {
            let sx = x0.max(0);
            let sy = y0.max(0);
            let ex = x1.min(self.width as i32 - 1);
            let ey = y1.min(self.height as i32 - 1);
            for py in sy..=ey {
                for px in sx..=ex {
                    self.blend_pixel(px as u32, py as u32, color);
                }
            }
        } else {
            for px in x0..=x1 {
                self.blend_pixel_i32(px, y0, color);
                self.blend_pixel_i32(px, y1, color);
            }
            for py in (y0 + 1)..y1 {
                self.blend_pixel_i32(x0, py, color);
                self.blend_pixel_i32(x1, py, color);
            }
        }
    }

    /// Draw crisp built-in 5x7 ASCII bitmap text at `(x, y)` with integer scale factor.
    pub fn draw_text_5x7(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        color: [u8; 4],
        scale: u32,
    ) {
        let s = scale.max(1) as i32;
        let advance = 6 * s;
        let line_height = 8 * s;
        let mut cx = x;
        let mut cy = y;

        for ch in text.chars() {
            if ch == '\n' {
                cx = x;
                cy += line_height;
                continue;
            }
            let glyph = glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        let px = cx + (col as i32) * s;
                        let py = cy + (row as i32) * s;
                        for dy in 0..s {
                            for dx in 0..s {
                                self.blend_pixel_i32(px + dx, py + dy, color);
                            }
                        }
                    }
                }
            }
            cx += advance;
        }
    }

    /// Draw a sleek translucent badge containing 5x7 text (used for viewport & frame labels).
    pub fn draw_badge(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        fg: [u8; 4],
        bg: [u8; 4],
        border: [u8; 4],
        scale: u32,
    ) {
        let s = scale.max(1);
        let chars = text.chars().count() as u32;
        if chars == 0 {
            return;
        }
        let pad_x = 5 * s;
        let pad_y = 3 * s;
        let text_w = chars * 6 * s - s;
        let text_h = 7 * s;
        let box_w = text_w + pad_x * 2;
        let box_h = text_h + pad_y * 2;

        self.draw_rect(x, y, box_w, box_h, bg, true);
        self.draw_rect(x, y, box_w, box_h, border, false);
        self.draw_text_5x7(x + pad_x as i32, y + pad_y as i32, text, fg, s);
    }

    /// Encode this RGBA8 buffer into a valid PNG byte stream (pure Rust + flate2 + CRC32).
    pub fn encode_png(&self) -> Vec<u8> {
        let row_bytes = (self.width as usize) * 4;
        let raw_capacity = (self.height as usize) * (row_bytes + 1);
        let mut raw = Vec::with_capacity(raw_capacity);

        // Use PNG Sub filter (type 1, bpp = 4) for fast encoding and strong compression
        for y in 0..self.height as usize {
            raw.push(1u8);
            let row_start = y * row_bytes;
            let row = &self.rgba[row_start..row_start + row_bytes];
            for i in 0..row_bytes {
                let left = if i >= 4 { row[i - 4] } else { 0 };
                raw.push(row[i].wrapping_sub(left));
            }
        }

        let mut encoder = ZlibEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
        let _ = encoder.write_all(&raw);
        let compressed = encoder.finish().unwrap_or_default();

        let mut out = Vec::with_capacity(compressed.len() + 128);
        // PNG Signature
        out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

        // IHDR
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&self.width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&self.height.to_be_bytes());
        ihdr[8] = 8; // bit depth
        ihdr[9] = 6; // color type: RGBA
        ihdr[10] = 0; // compression: deflate
        ihdr[11] = 0; // filter: adaptive
        ihdr[12] = 0; // interlace: none
        write_png_chunk(&mut out, b"IHDR", &ihdr);

        // IDAT
        write_png_chunk(&mut out, b"IDAT", &compressed);

        // IEND
        write_png_chunk(&mut out, b"IEND", &[]);

        out
    }

    /// Encode and write PNG to `path`, creating missing parent directories if needed.
    pub fn save_png(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create directory {:?}: {}", parent, e))?;
            }
        }
        let bytes = self.encode_png();
        std::fs::write(path, &bytes)
            .map_err(|e| format!("Failed to write PNG {:?}: {}", path, e))
    }
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, chunk_type);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

#[inline]
fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// ACES Filmic tone mapping curve (Narkowicz fit), safe against NaN/Inf/negative inputs.
#[inline]
pub fn aces_tonemap(c: [f32; 3]) -> [f32; 3] {
    [
        aces_channel(c[0]),
        aces_channel(c[1]),
        aces_channel(c[2]),
    ]
}

#[inline]
fn aces_channel(x: f32) -> f32 {
    let x = if x.is_finite() && x > 0.0 { x } else { 0.0 };
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;
    ((x * (A * x + B)) / (x * (C * x + D) + E)).clamp(0.0, 1.0)
}

/// IEC 61966-2-1 linear -> sRGB transfer function.
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    (linear_to_srgb(v) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Convert linear HDR RGB to display RGBA8 using exposure, ACES filmic tone mapping, and sRGB encoding.
#[inline]
pub fn hdr_to_rgba8(hdr: [f32; 3], exposure: f32) -> [u8; 4] {
    let mapped = aces_tonemap([hdr[0] * exposure, hdr[1] * exposure, hdr[2] * exposure]);
    [
        linear_to_srgb_u8(mapped[0]),
        linear_to_srgb_u8(mapped[1]),
        linear_to_srgb_u8(mapped[2]),
        255,
    ]
}

/// Clean built-in 5x7 ASCII bitmap font (MSB bit 4 = left column, LSB bit 0 = right column).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}
