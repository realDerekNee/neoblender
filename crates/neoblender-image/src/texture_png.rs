//! Lossless PNG layouts for in-memory GLB textures. Small pictures keep
//! the simple RGBA path. Large opaque images can drop their alpha byte.
//! If there are <= 256 *exact* colours a sorted palette retains every
//! channel (including hidden colours below transparent pixels).
use super::Image;
use png::{ColorType, FilterType};

const MIN_PIXELS: usize = 4096;

struct Indexed {
    indices: Vec<u8>,
    palette: Vec<u8>,
    alpha: Vec<u8>,
}

impl Indexed {
    fn try_new(rgba: &[u8]) -> Option<Self> {
        // A small colour table handles repeated colours without hashing
        // every texel into a general dictionary. Bound probe work even on
        // noisy or adversarial input. On overflow fall back to RGB(A).
        let mut keys = [0u32; 256];
        let mut slots = [u16::MAX; 2048];
        let mut used = 0usize;
        let mut indices = Vec::with_capacity((rgba.len() / 4).min(4096));
        for pixel in rgba.chunks_exact(4) {
            let key = u32::from_le_bytes(pixel.try_into().unwrap());
            let start = (key.wrapping_mul(0x9e3779b1) >> 21) as usize;
            let mut pos = start;
            let ix = loop {
                let tag = slots[pos % slots.len()] as usize;
                if tag == u16::MAX as usize {
                    if used == 256 {
                        return None;
                    }
                    keys[used] = key;
                    slots[pos % slots.len()] = used as u16;
                    used += 1;
                    break used - 1;
                }
                if keys[tag] == key {
                    break tag;
                }
                pos += 1;
                if pos == start + 16 {
                    return None;
                }
            };
            indices.push(ix as u8);
        }
        // Correlated ramps compress better if neighbours have close indices.
        let mut order: Vec<_> = (0..used).collect();
        order.sort_unstable_by_key(|&i| keys[i].to_le_bytes());
        let mut rank = [0u8; 256];
        let mut palette = Vec::with_capacity(3 * used);
        let mut alpha = Vec::with_capacity(used);
        for (i, k) in order.into_iter().enumerate() {
            rank[k] = i as u8;
            let rgba = keys[k].to_le_bytes();
            palette.extend_from_slice(&rgba[..3]);
            alpha.push(rgba[3]);
        }
        while alpha.last() == Some(&255) {
            alpha.pop();
        }
        for i in &mut indices {
            *i = rank[*i as usize]
        }
        Some(Self {
            indices,
            palette,
            alpha,
        })
    }
}

pub(super) fn encode(img: &Image) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    {
        let mut e = png::Encoder::new(&mut bytes, img.width, img.height);
        e.set_depth(png::BitDepth::Eight);
        let rgba = &img.rgba;
        let pixels = rgba.len() / 4;
        let buffer;
        let data = if (MIN_PIXELS..=neoblender_ir::SceneImages::MAX_TEXELS as usize).contains(&pixels) {
            e.set_filter(FilterType::Paeth);
            if let Some(indexed) = Indexed::try_new(rgba) {
                e.set_color(ColorType::Indexed);
                e.set_palette(indexed.palette);
                if !indexed.alpha.is_empty() {
                    e.set_trns(indexed.alpha)
                }
                buffer = indexed.indices;
                &buffer
            } else if rgba.chunks_exact(4).all(|p| p[3] == 255) {
                e.set_color(ColorType::Rgb);
                let mut packed = Vec::with_capacity(3 * pixels);
                for p in rgba.chunks_exact(4) {
                    packed.extend_from_slice(&p[..3]);
                }
                buffer = packed;
                &buffer
            } else {
                e.set_color(ColorType::Rgba);
                rgba
            }
        } else {
            e.set_color(ColorType::Rgba);
            rgba
        };
        let mut w = e.write_header().map_err(|e| e.to_string())?;
        w.write_image_data(data).map_err(|e| e.to_string())?;
        w.finish().map_err(|e| e.to_string())?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode_image, ImageExt};
    fn check(width: u32, height: u32, make: impl Fn(u32) -> [u8; 4]) -> u8 {
        let image = Image {
            width,
            height,
            rgba: (0..width * height).flat_map(make).collect(),
        };
        let bytes = image.encode_png().unwrap();
        assert_eq!(bytes, image.encode_png().unwrap());
        let decoded = decode_image(&bytes).unwrap();
        assert_eq!((decoded.width, decoded.height), (width, height));
        assert_eq!(decoded.rgba, image.rgba);
        bytes[25]
    }

    #[test]
    fn palette_retains_every_channel_including_transparent_rgb() {
        for count in [1, 2, 79, 255, 256] {
            assert_eq!(
                check(97, 69, |i| {
                    let c = (i % count) as u8;
                    [
                        c,
                        22,
                        85,
                        if c % 4 == 0 {
                            0
                        } else if c % 3 == 0 {
                            47
                        } else {
                            255
                        },
                    ]
                }),
                ColorType::Indexed as u8
            );
        }
        assert_eq!(check(64, 64, |i| [80, 19, 20, i as u8]), ColorType::Indexed as u8);
        assert_eq!(
            check(64, 64, |i| [255, (i % 53) as u8, 255, 255]),
            ColorType::Indexed as u8
        );
    }

    #[test]
    fn switches_to_truecolour_without_reduction_or_lost_alpha() {
        assert_eq!(check(63, 64, |_| [1, 2, 3, 4]), ColorType::Rgba as u8);
        assert_eq!(
            check(67, 72, |i| {
                let v = i % 257;
                [v as u8, (v >> 8) as u8, 77, 255]
            }),
            ColorType::Rgb as u8
        );
        assert_eq!(
            check(67, 72, |i| [
                i as u8,
                (i >> 8) as u8,
                77,
                if i == 4544 { 253 } else { 255 }
            ]),
            ColorType::Rgba as u8
        );
        // A late colour that doesn't fit the palette must retain its original value too.
        assert_eq!(
            check(256, 256, |i| [i as u8, 0, 0, if i == 65535 { 254 } else { 255 }]),
            ColorType::Rgba as u8
        );
    }
}
