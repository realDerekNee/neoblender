//! Single-part uncompressed OpenEXR 2 scanlines. All samples are FLOAT, so
//! negative normals, HDR values and distances survive losslessly. Specification:
//! <https://openexr.com/en/latest/OpenEXRFileLayout.html>
use crate::HdrFrame;
use std::{
    collections::BTreeMap,
    io::{self, ErrorKind, Write},
};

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

impl HdrFrame {
    /// Stream a complete, standalone multilayer OpenEXR file in scene-linear
    /// Rec.709. Main RGB is the beauty pass. Raw and GroupNN are before denoising.
    /// The JSON string attribute neoblenderLightGroups maps layer names to
    /// original UTF-8 group ids, including world and emissive.
    pub fn write_exr<'a>(&'a self, mut output: impl Write) -> io::Result<()> {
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
        attr(&mut header, "compression", "compression", &[0])?;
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
        header.push(0);
        let first = header.len() as u64 + u64::from(h) * 8;
        output.write_all(&header)?;
        for y in 0..h {
            let offset = first + u64::from(y) * (row_size as u64 + 8);
            output.write_all(&offset.to_le_bytes())?;
        }
        let mut row = Vec::with_capacity(row_size as usize + 8);
        for y in 0..h {
            row.clear();
            row.extend_from_slice(&y.to_le_bytes());
            row.extend_from_slice(&row_size.to_le_bytes());
            let begin = y as usize * w as usize;
            for channel in channels.values() {
                match channel {
                    Channel::Rgb(buf, k) => {
                        row.extend(buf[begin..begin + w as usize].iter().flat_map(|p| p[*k].to_le_bytes()))
                    }
                    Channel::Scalar(buf) => {
                        row.extend(buf[begin..begin + w as usize].iter().flat_map(|v| v.to_le_bytes()))
                    }
                }
            }
            output.write_all(&row)?;
        }
        output.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
