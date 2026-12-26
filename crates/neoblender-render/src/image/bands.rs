//! Reuse unmodified, independently deflated row bands in a region edit.
//! Accept just the RGBA8 layout produced by ImageBuffer. Fall back to the
//! regular image decoder if anything about the boundaries is uncertain.
use super::{adler32_combine, ImageBuffer, ROWS_PER_CHUNK};
use miniz_oxide::inflate::{
    core::{decompress, inflate_flags::*, DecompressorOxide},
    TINFLStatus,
};
use rayon::prelude::*;
use std::ops::Range;

pub(crate) struct PngBands {
    png: Vec<u8>,
    parts: Vec<Part>,
}

struct Part {
    compressed: Range<usize>,
    adler: u32,
    len: usize,
}

impl PngBands {
    pub(crate) fn decode(png: Vec<u8>) -> Result<(ImageBuffer, Self), Vec<u8>> {
        match decode(&png) {
            Some((image, parts)) => Ok((image, Self { png, parts })),
            None => Err(png),
        }
    }

    /// Release the source before rendering if no block can be retained.
    pub(crate) fn untouched(self, top: u32, rows: u32) -> Option<Self> {
        (top as usize >= ROWS_PER_CHUNK || top.saturating_add(rows) as usize <= (self.parts.len() - 1) * ROWS_PER_CHUNK)
            .then_some(self)
    }
}

impl ImageBuffer {
    pub(crate) fn encode_with_bands(&self, source: Option<PngBands>, rows: Range<usize>) -> Vec<u8> {
        let Some(PngBands { mut png, mut parts }) = source else {
            return self.encode_png();
        };
        if rows.is_empty() {
            return png;
        }
        let first = rows.start / ROWS_PER_CHUNK;
        let stop = rows.end.div_ceil(ROWS_PER_CHUNK);
        let replacement = self.deflate_rows(first..stop);
        let offset = parts[first].compressed.start;
        let tail = parts[stop - 1].compressed.end;
        let length: usize = replacement.iter().map(|b| b.0.len()).sum();
        let original = png.len();

        // Retain the header and unmodified deflate streams. Move the
        // suffix once, including the IDAT trailer and the IEND chunk.
        let size = original - (tail - offset) + length;
        if size > original {
            png.reserve_exact(size - original);
            png.resize(size, 0);
        }
        png.copy_within(tail..original, offset + length);
        png.truncate(size);
        let mut p = offset;
        for (part, (bytes, adler, len)) in parts[first..stop].iter_mut().zip(replacement) {
            debug_assert_eq!(part.len, len);
            png[p..p + bytes.len()].copy_from_slice(&bytes);
            p += bytes.len();
            part.adler = adler;
        }
        let end = size - 20;
        let checksum = parts.iter().fold(1, |a, p| adler32_combine(a, p.adler, p.len));
        png[33..37].copy_from_slice(&((size - 57) as u32).to_be_bytes());
        png[end..end + 4].copy_from_slice(&checksum.to_be_bytes());
        let crc = crc32fast::hash(&png[37..end + 4]);
        png[end + 4..end + 8].copy_from_slice(&crc.to_be_bytes());
        png
    }
}

fn decode(png: &[u8]) -> Option<(ImageBuffer, Vec<Part>)> {
    // Signature + IHDR + one IDAT with the fast zlib header + IEND.
    // The last 20 bytes are the Adler sum, IDAT CRC and complete IEND.
    if png.len() < 64
        || !png.starts_with(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        || png[24..29] != [8, 6, 0, 0, 0]
        || &png[37..43] != b"IDAT\x78\x01"
        || !png.ends_with(b"\0\0\0\0IEND\xaeB\x60\x82")
    {
        return None;
    }
    let word = |i| u32::from_be_bytes(png[i..i + 4].try_into().unwrap());
    let (width, height) = (word(16), word(20));
    let n = (height as usize).div_ceil(ROWS_PER_CHUNK);
    let end = png.len() - 20;
    if width == 0
        || n < 2
        || width > 65536
        || height > 65536
        || u64::from(width) * u64::from(height) > neoblender_image::MAX_TEXELS
        || word(33) as usize != png.len() - 57
        || crc32fast::hash(&png[12..29]) != word(29)
        || crc32fast::hash(&png[37..end + 4]) != word(end + 4)
    {
        return None;
    }

    // The empty stored block marker can also occur inside compressed
    // data. Treat matches only as candidates. Insist on the right count
    // and then validate every band from an empty deflate dictionary.
    let mut ranges = Vec::with_capacity(n);
    let mut start = 43;
    for pos in memchr::memmem::find_iter(&png[43..end], &[0, 0, 255, 255]) {
        let stop = 43 + pos + 4;
        ranges.push(start..stop);
        start = stop;
        if ranges.len() >= n {
            return None;
        }
    }
    if ranges.len() + 1 != n || start == end {
        return None;
    }
    ranges.push(start..end);

    let stride = width as usize * 4;
    let mut rgba = vec![0; stride * height as usize];
    let parts: Vec<Part> = rgba
        .par_chunks_mut(stride * ROWS_PER_CHUNK)
        .zip(ranges.into_par_iter())
        .map(|(dst, compressed)| {
            let len = dst.len() + dst.len() / stride;
            let mut raw = vec![0; len + 1];
            inflate(&png[compressed.clone()], &mut raw, compressed.end == end)?;
            let scanlines = &raw[..len];
            for (src, dst) in scanlines.chunks_exact(stride + 1).zip(dst.chunks_exact_mut(stride)) {
                if src[0] != 1 {
                    return None;
                }
                undo_sub(&src[1..], dst);
            }
            Some(Part {
                compressed,
                len,
                adler: adler2::adler32_slice(scanlines),
            })
        })
        .collect::<Option<_>>()?;
    let sum = parts.iter().fold(1, |a, p| adler32_combine(a, p.adler, p.len));
    (sum == word(end)).then_some((ImageBuffer { width, height, rgba }, parts))
}

fn inflate(input: &[u8], raw: &mut [u8], last: bool) -> Option<()> {
    let mut decoder = DecompressorOxide::new();
    let (mut read, mut written) = (0, 0);
    let flags = TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF | TINFL_FLAG_STOP_ON_BLOCK_BOUNDARY;
    loop {
        let (status, consumed, produced) = decompress(&mut decoder, &input[read..], raw, written, flags);
        read += consumed;
        written += produced;
        if written >= raw.len() || (consumed == 0 && produced == 0) {
            return None;
        }
        match status {
            TINFLStatus::Done if last && read == input.len() => break,
            TINFLStatus::BlockBoundary if read < input.len() => continue,
            TINFLStatus::BlockBoundary if !last && decoder.block_boundary_state()?.num_bits == 0 => break,
            _ => return None,
        }
    }
    // One extra byte lets the decoder read a trailing empty block
    // without accepting any pixels from the following band.
    (written == raw.len() - 1).then_some(())
}

fn undo_sub(src: &[u8], dst: &mut [u8]) {
    let mut prev = [0u8; 4];
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        for c in 0..4 {
            prev[c] = prev[c].wrapping_add(s[c]);
        }
        d.copy_from_slice(&prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: u32, h: u32, seed: u32) -> ImageBuffer {
        let mut img = ImageBuffer::new(w, h, [0; 4]);
        let mut state = seed;
        for (i, b) in img.rgba.iter_mut().enumerate() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = if seed == 0 {
                ((i / 7) % 251) as u8
            } else {
                (state >> 24) as u8
            };
        }
        img
    }

    #[test]
    fn patch_matches_a_complete_encode_across_bands_and_short_final_rows() {
        for (w, h) in [(1, 65), (37, 128), (257, 129), (173, 193), (1025, 225), (319, 640)] {
            for seed in [0, 413] {
                let img = picture(w, h, seed);
                let png = img.encode_png();
                let (mut got, saved) =
                    PngBands::decode(png.clone()).unwrap_or_else(|_| panic!("decode {w} {h} {seed}"));
                assert!(got.rgba == img.rgba);
                assert!(got.encode_with_bands(Some(saved), 0..0) == png);
                let h = h as usize;
                for rows in [0..1, 63..65, 64..65, h - 1..h, h / 3..h - 1, 0..h] {
                    got.rgba.copy_from_slice(&img.rgba);
                    let stride = w as usize * 4;
                    for x in &mut got.rgba[rows.start * stride..rows.end * stride] {
                        *x = x.wrapping_add(77);
                    }
                    let (_, saved) = PngBands::decode(png.clone()).unwrap_or_else(|_| panic!("decode"));
                    let changed = got.encode_with_bands(Some(saved), rows.clone());
                    assert!(changed == got.encode_png(), "patch {rows:?} on {w} x {h}");
                    assert!(crate::textures::decode_image(&changed).unwrap().rgba == got.rgba);
                }
            }
        }
    }

    #[test]
    fn a_middle_band_can_grow_then_shrink_without_moving_any_pixels() {
        let mut img = ImageBuffer::new(359, 289, [1, 2, 3, 4]);
        let clean = img.encode_png();
        let (_, bands) = PngBands::decode(clean.clone()).unwrap_or_else(|_| panic!("solid"));
        let noise = picture(img.width, 64, 42);
        let region = 128..192;
        let bytes = 128 * 359 * 4..192 * 359 * 4;
        img.rgba[bytes.clone()].copy_from_slice(&noise.rgba);
        let large = img.encode_with_bands(Some(bands), region.clone());
        assert!(large.len() > clean.len() + 40_000);
        assert!(large == img.encode_png());
        let (_, bands) = PngBands::decode(large).unwrap_or_else(|_| panic!("mixed"));
        for px in img.rgba[bytes].chunks_exact_mut(4) {
            px.copy_from_slice(&[1, 2, 3, 4]);
        }
        let back = img.encode_with_bands(Some(bands), region);
        assert!(back == clean);
        let (_, bands) = PngBands::decode(back).unwrap_or_else(|_| panic!("restored"));
        assert!(bands.untouched(0, 289).is_none());
    }

    #[test]
    fn malformed_headers_markers_counts_and_checksums_do_not_select_reuse() {
        let png = picture(127, 192, 11).encode_png();
        let end = png.len() - 20;
        let crc = |v: &mut [u8]| {
            let value = crc32fast::hash(&v[37..end + 4]);
            v[end + 4..end + 8].copy_from_slice(&value.to_be_bytes());
        };
        assert!(decode(&png).is_some());
        for n in (0..66).chain(png.len() - 20..png.len()) {
            assert!(decode(&png[..n]).is_none());
        }
        for i in [0, 12, 16, 28, 31, 33, 37, 41, 55, end, end + 5, png.len() - 1] {
            let mut copy = png.clone();
            copy[i] ^= 1;
            assert!(decode(&copy).is_none(), "byte {i}");
        }
        let mut forged = png.clone();
        forged[end] ^= 1;
        crc(&mut forged);
        assert!(decode(&forged).is_none());
        let marker = [0, 0, 255, 255];
        let mut fake = png.clone();
        fake[76..80].copy_from_slice(&marker);
        crc(&mut fake);
        assert!(decode(&fake).is_none());
        let i = memchr::memmem::find(&png[43..end], &marker).unwrap() + 43;
        fake[i] = 2;
        crc(&mut fake);
        assert!(decode(&fake).is_none());
        assert!(decode(&picture(128, 64, 0).encode_png()).is_none());
    }

    #[test]
    fn external_non_sub_png_keeps_the_fallback_bytes() {
        let img = picture(37, 177, 12);
        let mut png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png, img.width, img.height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_filter(png::FilterType::Up);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&img.rgba).unwrap();
        }
        let Err(original) = PngBands::decode(png.clone()) else {
            panic!("unexpected fast path")
        };
        assert!(original == png);
        assert!(crate::textures::decode_image(&original).unwrap().rgba == img.rgba);
    }

    #[test]
    fn only_complete_byte_aligned_streams_can_be_spliced() {
        // A non-final empty stored block. A boundary inside a block, or
        // one with unread bits after a fixed Huffman EOB, is ineligible.
        let mut raw = [0; 1];
        assert_eq!(inflate(&[0, 0, 0, 255, 255], &mut raw, false), Some(()));
        assert_eq!(inflate(&[0, 0, 0, 255], &mut raw, false), None);
        assert_eq!(inflate(&[2, 0], &mut raw, false), None);
        assert_eq!(inflate(&[1, 0, 0, 255, 255], &mut raw, false), None);
        assert_eq!(inflate(&[1, 0, 0, 255, 255], &mut raw, true), Some(()));
        assert_eq!(inflate(&[1, 0, 0, 255, 255, 0], &mut raw, true), None);
    }
}
