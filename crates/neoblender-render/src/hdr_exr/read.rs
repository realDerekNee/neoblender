//! Reader for our own full-float LightMix files. This deliberately accepts
//! only the single-part, uncompressed, zero-origin layout written above.
use super::{HdrFrame, Settings, MAX_HEADER};
use crate::{PathTraceOptions, PathTraceStats, RenderDevice, ViewTransform};
use std::{
    collections::BTreeMap,
    io::{self, ErrorKind, Read, Seek, SeekFrom},
};

fn invalid(reason: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, format!("LightMix EXR: {reason}"))
}

fn take<'a>(input: &mut &'a [u8], n: usize) -> io::Result<&'a [u8]> {
    let (head, tail) = input
        .split_at_checked(n)
        .ok_or_else(|| invalid("incomplete header or row"))?;
    *input = tail;
    Ok(head)
}

fn word(input: &mut &[u8]) -> io::Result<u32> {
    Ok(u32::from_le_bytes(take(input, 4)?.try_into().unwrap()))
}

fn string<'a>(input: &mut &'a [u8]) -> io::Result<&'a str> {
    let len = input
        .iter()
        .take(32)
        .position(|&v| v == 0)
        .ok_or_else(|| invalid("invalid attribute or channel name"))?;
    let s = take(input, len + 1)?;
    std::str::from_utf8(&s[..len]).map_err(|_| invalid("invalid UTF-8"))
}

fn allocate<T: Default + Clone>(n: usize) -> io::Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| invalid("buffer exceeds available memory"))?;
    data.resize(n, T::default());
    Ok(data)
}

impl HdrFrame {
    /// Reopen a NeoBlender LightMix EXR with the original beauty and groups.
    /// The 2 GiB file limit is adjustable with [Self::read_exr_with_limit].
    /// Older captures without render settings use the default display settings.
    /// Rebalancing uses the host CPU denoiser. No original scene is required.
    pub fn read_exr(input: impl Read + Seek) -> io::Result<Self> {
        Self::read_exr_with_limit(input, 2 << 30)
    }

    /// Like [Self::read_exr], with an explicit upper bound on input bytes.
    pub fn read_exr_with_limit(mut input: impl Read + Seek, limit: u64) -> io::Result<Self> {
        let len = input.seek(SeekFrom::End(0))?;
        if len > limit || len > isize::MAX as u64 {
            return Err(invalid("file exceeds the byte limit"));
        }
        input.rewind()?;
        let mut head = vec![0; (len as usize).min(MAX_HEADER)];
        input.read_exact(&mut head)?;
        let mut src = &head[..];
        if word(&mut src)? != 20000630 || word(&mut src)? != 2 {
            return Err(invalid("expected a single-part OpenEXR 2 file"));
        }
        let mut attributes = BTreeMap::new();
        loop {
            let name = string(&mut src)?;
            if name.is_empty() {
                break;
            }
            let ty = string(&mut src)?;
            let n = word(&mut src)? as usize;
            if attributes.len() >= 64 || attributes.insert(name, (ty, take(&mut src, n)?)).is_some() {
                return Err(invalid("too many or duplicate header attributes"));
            }
        }
        let header_len = (head.len() - src.len()) as u64;
        let get = |name: &str, ty: &str| {
            attributes
                .get(name)
                .filter(|(t, _)| *t == ty)
                .map(|(_, value)| *value)
                .ok_or_else(|| invalid(&format!("missing or invalid {name}")))
        };
        if get("compression", "compression")? != [0] || get("lineOrder", "lineOrder")? != [0] {
            return Err(invalid("expected uncompressed increasing scanlines"));
        }
        let mut window = get("dataWindow", "box2i")?;
        if window.len() != 16 || window != get("displayWindow", "box2i")? || take(&mut window, 8)? != [0; 8] {
            return Err(invalid("expected a full frame at (0, 0)"));
        }
        let dimension = |v: u32| {
            v.checked_add(1)
                .filter(|&x| x <= i32::MAX as u32)
                .ok_or_else(|| invalid("invalid dimensions"))
        };
        let (width, height) = (dimension(word(&mut window)?)?, dimension(word(&mut window)?)?);
        let groups: BTreeMap<String, String> = serde_json::from_slice(get("neoblenderLightGroups", "string")?)
            .map_err(|_| invalid("invalid group map"))?;
        if groups.is_empty() || groups.len() > 10 {
            return Err(invalid("invalid group count"));
        }
        // Validate the declared layout against the actual file size before
        // reserving ANY storage proportional to image dimensions.
        let channels = 13 + 3 * groups.len();
        let row_size = u64::from(width) * 4 * channels as u64;
        if row_size > i32::MAX as u64
            || header_len + (row_size + 16) * u64::from(height) != len
            || u64::from(width) * u64::from(height) > u64::from(u32::MAX) / 4
        {
            return Err(invalid("inconsistent frame size"));
        }

        let mut opts = PathTraceOptions {
            width,
            height,
            device: RenderDevice::Cpu,
            ..Default::default()
        };
        let (mut look, mut bloom, mut transmissive) = (None, None, false);
        if attributes.contains_key("neoblenderCapture") {
            let s: Settings = serde_json::from_slice(get("neoblenderCapture", "string")?)
                .map_err(|_| invalid("invalid capture settings"))?;
            if s.version != 1
                || s.samples == 0
                || !s.exposure.is_finite()
                || s.denoise_scale.is_some_and(|v| !v.is_finite())
                || s.look.is_some_and(|v| {
                    [v.chromatic, v.vignette, v.halation, v.grain]
                        .iter()
                        .any(|&x| !x.is_finite())
                })
                || s.bloom
                    .as_ref()
                    .is_some_and(|v| [v.strength, v.radius, v.threshold].iter().any(|&x| !x.is_finite()))
            {
                return Err(invalid("unsupported capture settings"));
            }
            opts.samples = s.samples;
            opts.seed = s.seed;
            opts.max_bounces = s.max_bounces;
            opts.denoise = s.denoise;
            opts.denoise_scale = s.denoise_scale;
            opts.view = ViewTransform::from_str_loose(&s.view).ok_or_else(|| invalid("unknown display transform"))?;
            opts.exposure = s.exposure;
            look = s.look;
            bloom = s.bloom;
            transmissive = s.transmissive;
        }

        // Map channels by name, even when a producer orders RGB as BGR.
        let mut layout = BTreeMap::new();
        let mut rgb = |prefix: &str, letters: &str, layer| {
            for (k, letter) in letters.chars().enumerate() {
                layout.insert(format!("{prefix}{letter}"), (layer, k));
            }
        };
        rgb("", "RGB", 0);
        rgb("Raw.", "RGB", 1);
        rgb("Albedo.", "RGB", 2);
        rgb("Normal.", "XYZ", 3);
        let mut names = Vec::new();
        for (i, (key, id)) in groups.into_iter().enumerate() {
            if key != format!("Group{i:02}") || id.trim().is_empty() || names.contains(&id) {
                return Err(invalid("inconsistent or duplicate light group"));
            }
            names.push(id);
            rgb(&format!("{key}."), "RGB", 4 + i);
        }
        let depth_idx = 4 + names.len();
        layout.insert("Depth.Z".into(), (depth_idx, 0));
        let mut list = get("channels", "chlist")?;
        let mut targets = Vec::with_capacity(channels);
        loop {
            let name = string(&mut list)?;
            if name.is_empty() {
                break;
            }
            let target = layout
                .remove(name)
                .ok_or_else(|| invalid("unexpected or duplicate channel"))?;
            if [word(&mut list)?, word(&mut list)?, word(&mut list)?, word(&mut list)?] != [2, 0, 1, 1] {
                return Err(invalid("expected full-resolution FLOAT channels"));
            }
            targets.push(target);
        }
        if !layout.is_empty() || !list.is_empty() {
            return Err(invalid("incomplete channel list"));
        }

        input.seek(SeekFrom::Start(header_len))?;
        let start = header_len + u64::from(height) * 8;
        let mut offset = [0; 8];
        for y in 0..height {
            input.read_exact(&mut offset)?;
            if u64::from_le_bytes(offset) != start + u64::from(y) * (row_size + 8) {
                return Err(invalid("unexpected scanline offset"));
            }
        }
        let (w, h) = (width as usize, height as usize);
        let mut layers: Vec<Vec<[f32; 3]>> = (0..depth_idx).map(|_| allocate(w * h)).collect::<io::Result<_>>()?;
        let mut depth = allocate(w * h)?;
        let mut row: Vec<u8> = allocate(row_size as usize + 8)?;
        for y in 0..h {
            input.read_exact(&mut row)?;
            let mut bytes = &row[..];
            if word(&mut bytes)? != y as u32 || word(&mut bytes)? != row_size as u32 {
                return Err(invalid("unexpected scanline or byte count"));
            }
            let range = (y * w)..((y + 1) * w);
            for &(index, k) in &targets {
                let values = take(&mut bytes, w * 4)?.chunks_exact(4).map(|v| {
                    let x = f32::from_le_bytes(v.try_into().unwrap());
                    if x.is_finite() {
                        Ok(x)
                    } else {
                        Err(invalid("non-finite channel value"))
                    }
                });
                if index == depth_idx {
                    for (p, x) in depth[range.clone()].iter_mut().zip(values) {
                        *p = x?;
                    }
                } else {
                    for (p, x) in layers[index][range.clone()].iter_mut().zip(values) {
                        p[k] = x?;
                    }
                }
            }
        }
        let mut layers = layers.into_iter();
        Ok(Self {
            width,
            height,
            beauty: layers.next().unwrap(),
            raw: layers.next().unwrap(),
            albedo: layers.next().unwrap(),
            normal: layers.next().unwrap(),
            depth,
            groups: names.into_iter().zip(layers).collect(),
            opts,
            look,
            bloom,
            transmissive,
            stats: PathTraceStats {
                device: "cpu",
                denoiser: "cached",
                ..Default::default()
            },
        })
    }
}
