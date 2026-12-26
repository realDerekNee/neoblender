//! Single-part raw or ZIP-compressed OpenEXR 2 scanlines. All samples are FLOAT, so
//! negative normals, HDR values and distances survive losslessly. Specification:
//! <https://openexr.com/en/latest/OpenEXRFileLayout.html>
use crate::HdrFrame;
use std::{
    collections::BTreeMap,
    io::{self, ErrorKind, Write},
};

mod read;
mod zip;

const MAX_HEADER: usize = 1024 * 1024;

/// Optional for reading captures from before settings were embedded.
#[derive(serde::Serialize, serde::Deserialize)]
struct Settings {
    version: u8,
    samples: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    glass_samples: Option<u32>,
    seed: u64,
    max_bounces: u32,
    denoise: bool,
    denoise_scale: Option<f32>,
    transmissive: bool,
    look: Option<neoblender_ir::LookSettings>,
    bloom: Option<neoblender_ir::BloomSettings>,
    view: String,
    exposure: f32,
}

impl From<&HdrFrame> for Settings {
    fn from(frame: &HdrFrame) -> Self {
        let opts = &frame.opts;
        Self {
            version: 1,
            samples: opts.samples.max(1),
            glass_samples: (opts.glass_samples > opts.samples.max(1)).then_some(opts.glass_samples),
            seed: opts.seed,
            max_bounces: opts.max_bounces,
            denoise: opts.denoise,
            denoise_scale: opts.denoise_scale,
            transmissive: frame.transmissive,
            look: frame.look,
            bloom: frame.bloom.clone(),
            view: opts.view.name().into(),
            exposure: opts.exposure,
        }
    }
}

enum Channel<'a> {
    Rgb(&'a [[f32; 3]], usize),
    Scalar(&'a [f32]),
}

fn invalid(s: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, s)
}

fn attr(dst: &mut Vec<u8>, name: &str, kind: &str, value: &[u8]) -> io::Result<()> {
    let size = i32::try_from(value.len()).map_err(|_| invalid("EXR attribute too large"))?;
    for part in [name, kind] {
        dst.extend_from_slice(part.as_bytes());
        dst.push(0);
    }
    dst.extend_from_slice(&size.to_le_bytes());
    dst.extend_from_slice(value);
    Ok(())
}

struct Layout<'a> {
    width: usize,
    height: usize,
    row_size: usize,
    header: Vec<u8>,
    channels: Vec<Channel<'a>>,
}

impl Layout<'_> {
    fn append_row(&self, y: usize, row: &mut Vec<u8>) {
        let w = self.width;
        let begin = y * w;
        for channel in &self.channels {
            match channel {
                Channel::Rgb(buf, k) => row.extend(buf[begin..begin + w].iter().flat_map(|p| p[*k].to_le_bytes())),
                Channel::Scalar(buf) => row.extend(buf[begin..begin + w].iter().flat_map(|v| v.to_le_bytes())),
            }
        }
    }
}

impl HdrFrame {
    /// Stream a complete, standalone multilayer OpenEXR file in scene-linear
    /// Rec.709. Main RGB is the beauty pass. Raw and GroupNN are before denoising.
    /// The JSON string attribute neoblenderLightGroups maps layer names to
    /// original UTF-8 group ids, including world and emissive.
    pub fn write_exr(&self, mut output: impl Write) -> io::Result<()> {
        let layout = self.exr_layout(false)?;
        let first = layout.header.len() as u64 + layout.height as u64 * 8;
        output.write_all(&layout.header)?;
        for y in 0..layout.height {
            let offset = first + y as u64 * (layout.row_size as u64 + 8);
            output.write_all(&offset.to_le_bytes())?;
        }
        let mut row = Vec::with_capacity(layout.row_size + 8);
        for y in 0..layout.height {
            row.clear();
            row.extend_from_slice(&(y as u32).to_le_bytes());
            row.extend_from_slice(&(layout.row_size as u32).to_le_bytes());
            layout.append_row(y, &mut row);
            output.write_all(&row)?;
        }
        output.flush()
    }

    /// Write the same channels, samples and metadata as [Self::write_exr]
    /// using lossless OpenEXR ZIP (up to 16 rows per block). The destination
    /// must be empty and seekable so the block offset table can be filled in.
    pub fn write_exr_zip(&self, output: impl Write + io::Seek) -> io::Result<()> {
        zip::write(&self.exr_layout(true)?, output)
    }

    fn exr_layout<'a>(&'a self, zip: bool) -> io::Result<Layout<'a>> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || w > i32::MAX as u32 || h > i32::MAX as u32 || self.groups.len() > 10 {
            return Err(invalid("invalid EXR size or group count"));
        }
        let pixels = (w as usize)
            .checked_mul(h as usize)
            .ok_or_else(|| invalid("EXR size overflow"))?;
        let mut channels = BTreeMap::new();
        let mut groups = BTreeMap::new();
        let mut rgb = |layer: &str, pass: &'a [[f32; 3]], keys: &str| -> io::Result<()> {
            if pass.len() != pixels {
                return Err(invalid("invalid RGB pass size"));
            }
            for (c, letter) in keys.chars().enumerate() {
                channels.insert(format!("{layer}{letter}"), Channel::Rgb(pass, c));
            }
            Ok(())
        };
        rgb("", &self.beauty, "RGB")?;
        rgb("Raw.", &self.raw, "RGB")?;
        rgb("Albedo.", &self.albedo, "RGB")?;
        rgb("Normal.", &self.normal, "XYZ")?;
        for (i, (name, data)) in self.groups.iter().enumerate() {
            let layer = format!("Group{i:02}");
            rgb(&format!("{layer}."), data, "RGB")?;
            groups.insert(layer, name);
        }
        if self.depth.len() != pixels {
            return Err(invalid("invalid depth pass size"));
        }
        channels.insert("Depth.Z".into(), Channel::Scalar(&self.depth));

        let row_size =
            i32::try_from(u64::from(w) * 4 * channels.len() as u64).map_err(|_| invalid("EXR row too large"))?;
        let mut header = Vec::new();
        header.extend_from_slice(&20000630u32.to_le_bytes());
        header.extend_from_slice(&2u32.to_le_bytes());
        let mut names = Vec::new();
        for name in channels.keys() {
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            for word in [2i32, 0, 1, 1] {
                // FLOAT, flags + reserved, x/y sampling
                names.extend_from_slice(&word.to_le_bytes());
            }
        }
        names.push(0);
        attr(&mut header, "channels", "chlist", &names)?;
        attr(&mut header, "compression", "compression", &[if zip { 3 } else { 0 }])?;
        let window: Vec<_> = [0, 0, w - 1, h - 1].into_iter().flat_map(u32::to_le_bytes).collect();
        for key in ["dataWindow", "displayWindow"] {
            attr(&mut header, key, "box2i", &window)?;
        }
        attr(&mut header, "lineOrder", "lineOrder", &[0])?;
        attr(&mut header, "pixelAspectRatio", "float", &1f32.to_le_bytes())?;
        attr(&mut header, "screenWindowCenter", "v2f", &[0; 8])?;
        attr(&mut header, "screenWindowWidth", "float", &1f32.to_le_bytes())?;
        let chroma: Vec<_> = [0.64f32, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        attr(&mut header, "chromaticities", "chromaticities", &chroma)?;
        attr(
            &mut header,
            "neoblenderLightGroups",
            "string",
            &serde_json::to_vec(&groups)?,
        )?;
        attr(
            &mut header,
            "neoblenderCapture",
            "string",
            &serde_json::to_vec(&Settings::from(self))?,
        )?;
        header.push(0);
        if header.len() > MAX_HEADER {
            return Err(invalid("EXR header exceeds 1 MiB"));
        }
        Ok(Layout {
            width: w as usize,
            height: h as usize,
            row_size: row_size as usize,
            header,
            channels: channels.into_values().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> HdrFrame {
        fixture_size(21, 13)
    }

    fn fixture_size(width: u32, height: u32) -> HdrFrame {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(include_str!("../../../bench/core/dial.nb"), true)
            .unwrap();
        let scene = &mut session.scene;
        scene.environment.look = neoblender_ir::LookSettings::preset("cinema");
        scene.environment.bloom = Some(neoblender_ir::BloomSettings {
            threshold: 0.2,
            strength: 0.7,
            radius: 0.9,
        });
        let opts = crate::PathTraceOptions {
            width,
            height,
            samples: 3,
            denoise: false,
            seed: u64::MAX - 1,
            max_bounces: 7,
            device: crate::RenderDevice::Cpu,
            view: crate::ViewTransform::AgXPunchy,
            exposure: -0.65,
            ..Default::default()
        };
        let ev = neoblender_kernel::evaluate_frame(scene, 0.);
        crate::render_hdr_grouped(scene, &ev, &opts, &BTreeMap::from([("key".into(), "主灯".into())])).unwrap()
    }

    #[test]
    fn reopened_lightmix_preserves_every_plane_and_the_display_chain() {
        let frame = fixture();
        let mut bytes = Vec::new();
        frame.write_exr(&mut bytes).unwrap();
        let other = HdrFrame::read_exr(io::Cursor::new(&bytes)).unwrap();
        let mut roundtrip = Vec::new();
        other.write_exr(&mut roundtrip).unwrap();
        assert_eq!(bytes, roundtrip);
        assert_eq!(frame.raw, other.raw);
        assert_eq!(frame.beauty, other.beauty);
        assert_eq!(frame.albedo, other.albedo);
        assert_eq!(frame.normal, other.normal);
        assert_eq!(frame.depth, other.depth);
        assert_eq!(frame.groups, other.groups);
        assert_eq!(other.options().seed, u64::MAX - 1);
        assert_eq!(other.options().glass_samples, 0);
        assert_eq!(other.options().view, crate::ViewTransform::AgXPunchy);
        let mut a = crate::LightMixer::new(frame);
        let mut b = crate::LightMixer::new(other);
        for gains in [BTreeMap::new(), BTreeMap::from([("主灯".into(), [0.1, 0.4, 1.4])])] {
            let v = a.frame().options().view;
            let e = a.frame().options().exposure;
            assert_eq!(a.image(&gains, v, e).unwrap().rgba, b.image(&gains, v, e).unwrap().rgba);
        }
        // Earlier files had the group map and no recognized settings attribute.
        let pos = bytes.windows(17).position(|v| v == b"neoblenderCapture").unwrap();
        bytes[pos] = b'x';
        let legacy = HdrFrame::read_exr(io::Cursor::new(&bytes)).unwrap();
        assert_eq!(legacy.groups, a.frame().groups);
        assert_eq!(legacy.opts.width, 21);
        assert!(legacy.bloom.is_none() && legacy.look.is_none());
    }

    #[test]
    fn zip_roundtrip_preserves_floats_settings_and_every_partial_block() {
        use std::io::Cursor;
        let pools = [1, 4].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
        for h in [1, 15, 16, 17, 33, 65] {
            let mut frame = fixture_size(21, h);
            frame.opts.glass_samples = 11;
            frame.beauty[0] = [0., -0., f32::from_bits(1)];
            frame.normal.last_mut().unwrap()[1] = -1.;
            frame.groups.values_mut().next().unwrap()[0][2] = 4096.125;
            let mut raw = Vec::new();
            frame.write_exr(&mut raw).unwrap();
            let [single, parallel] = pools.each_ref().map(|pool| {
                pool.install(|| {
                    let mut output = Cursor::new(Vec::new());
                    frame.write_exr_zip(&mut output).unwrap();
                    assert_eq!(output.position(), output.get_ref().len() as u64);
                    let bytes = output.into_inner();
                    let decoded = HdrFrame::read_exr_with_limit(Cursor::new(&bytes), raw.len() as u64).unwrap();
                    assert_eq!(decoded.options().glass_samples, 11);
                    let mut again = Vec::new();
                    decoded.write_exr(&mut again).unwrap();
                    assert_eq!(raw, again);
                    bytes
                })
            });
            assert_eq!(single, parallel);
            assert!(single.len() < raw.len());
            assert!(HdrFrame::read_exr_with_limit(Cursor::new(&single), raw.len() as u64 - 1).is_err());
        }
    }

    #[test]
    fn zip_rejects_bad_offsets_short_blocks_extra_bytes_and_wrong_stream_lengths() {
        let frame = fixture_size(13, 17);
        let table = frame.exr_layout(true).unwrap().header.len();
        let mut buf = io::Cursor::new(Vec::new());
        frame.write_exr_zip(&mut buf).unwrap();
        let packed = buf.into_inner();
        let first = table + 16;
        let last = u64::from_le_bytes(packed[table + 8..first].try_into().unwrap()) as usize;
        let corrupt = |b: &[u8]| assert!(HdrFrame::read_exr(io::Cursor::new(b)).is_err());
        corrupt(&packed[..last]);
        corrupt(&packed[..packed.len() - 1]);
        for at in [
            table,
            table + 8,
            first,
            first + 4,
            first + 8,
            last - 1,
            last,
            last + 4,
            last + 8,
        ] {
            let mut b = packed.clone();
            b[at] ^= 1;
            corrupt(&b);
        }
        let mut b = packed.clone();
        b.push(0);
        let len = (b.len() - last - 8) as u32;
        b[last + 4..last + 8].copy_from_slice(&len.to_le_bytes());
        corrupt(&b);
        // Valid zlib streams expanding to fewer or more bytes than the
        // last scanline must not be accepted, even with a correct checksum.
        let size = frame.exr_layout(true).unwrap().row_size;
        for n in [size - 2, size + 2] {
            use flate2::{write::ZlibEncoder, Compression};
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&vec![0; n]).unwrap();
            let compressed = enc.finish().unwrap();
            let mut b = packed[..last + 4].to_vec();
            b.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            b.extend_from_slice(&compressed);
            corrupt(&b);
        }
    }

    #[test]
    fn zips_accepts_verbatim_rows_and_zip_requires_a_destination_at_zero() {
        let frame = fixture_size(5, 3);
        let mut raw = Vec::new();
        frame.write_exr(&mut raw).unwrap();
        let mut single = raw.clone();
        let label = b"compression\0compression\0";
        let i = single.windows(label.len()).position(|s| s == label).unwrap() + label.len() + 4;
        single[i] = 2;
        let restored = HdrFrame::read_exr(io::Cursor::new(&single)).unwrap();
        let mut result = Vec::new();
        restored.write_exr(&mut result).unwrap();
        assert_eq!(result, raw);
        let mut file = io::Cursor::new(raw.clone());
        file.set_position(1);
        assert!(frame.write_exr_zip(&mut file).is_err());
        assert_eq!(file.into_inner(), raw);
    }

    #[test]
    fn reject_invalid_exr_headers_offsets_rows_and_values() {
        let frame = fixture();
        let mut bytes = Vec::new();
        frame.write_exr(&mut bytes).unwrap();
        let bad = |b: &[u8]| assert!(HdrFrame::read_exr(io::Cursor::new(b)).is_err());
        for len in [0, 1, 7, 8, 64, 160, bytes.len() / 2, bytes.len() - 1] {
            bad(&bytes[..len]);
        }
        assert!(HdrFrame::read_exr_with_limit(io::Cursor::new(&bytes), (bytes.len() - 1) as u64).is_err());
        let row_size = frame.width as usize * (13 + frame.groups.len() * 3) * 4;
        let first = bytes.len() - frame.height as usize * (row_size + 8);
        let corrupt = |needle: &[u8], skip: usize, replacement: &[u8]| {
            let mut b = bytes.clone();
            let pos = b.windows(needle.len()).position(|v| v == needle).unwrap() + skip;
            b[pos..pos + replacement.len()].copy_from_slice(replacement);
            bad(&b);
        };
        corrupt(b"Group00.R", 8, b"G");
        corrupt(b"channels\0chlist\0", 16, &u32::MAX.to_le_bytes());
        corrupt(b"compression\0compression\0", 24 + 4, &[3]);
        corrupt(b"\"version\":1", 10, b"2");
        for pos in [0, 4, first - 8, first, first + 4, first + 8, bytes.len() - 4] {
            let mut b = bytes.clone();
            b[pos..pos + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            bad(&b);
        }
    }

    #[test]
    fn exr_lossless_signed_hdr_and_invalid_layout() {
        let mut frame = HdrFrame {
            width: 2,
            height: 1,
            beauty: vec![[0.0, 12.75, 0.5]; 2],
            raw: vec![[0.0, 12.75, 0.5]; 2],
            albedo: vec![[0.1, 0.2, 0.3]; 2],
            normal: vec![[-1.0, 0.0, 0.0]; 2],
            depth: vec![1.0, 65000.0],
            groups: BTreeMap::from([("灯.左".to_owned(), vec![[0.0, 12.75, 0.5]; 2])]),
            stats: Default::default(),
            opts: Default::default(),
            transmissive: false,
            look: None,
            bloom: None,
        };
        let mut bytes = Vec::new();
        frame.write_exr(&mut bytes).unwrap();
        assert_eq!(&bytes[0..4], &20000630u32.to_le_bytes());
        assert!(bytes.windows("灯.左".len()).any(|s| s == "灯.左".as_bytes()));
        let row = bytes.len() - (8 + 16 * 2 * 4);
        assert_eq!(u64::from_le_bytes(bytes[row - 8..row].try_into().unwrap()), row as u64);
        assert_eq!(&bytes[row + 4..row + 8], &128i32.to_le_bytes());
        let values: Vec<_> = bytes[row + 8..]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(values.iter().filter(|&&v| v == -1.0).count(), 2);
        assert_eq!(values.iter().filter(|&&v| v == 12.75).count(), 6);
        assert!(values.contains(&65000.0));
        frame.groups.get_mut("灯.左").unwrap().pop();
        assert_eq!(frame.write_exr(io::sink()).unwrap_err().kind(), ErrorKind::InvalidInput);
        frame.groups.clear();
        frame.depth.clear();
        assert!(frame.write_exr(io::sink()).is_err());
        frame.width = 0;
        assert!(frame.write_exr(io::sink()).is_err());
    }
}
