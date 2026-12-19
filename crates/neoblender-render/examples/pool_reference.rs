//! Combine equally sized independent raw passes in linear light before the
//! renderer's default display transform. Restricted to ungraded test scenes
//! without bloom or camera postprocessing. The inputs come from NB_DUMP_AOV.
use neoblender_render::{tonemap::display_rgba8, ImageBuffer, PathTraceOptions};
use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: pool_reference destination.aov destination.png pass1.aov [pass2.aov ...]".into());
    }
    let mut dims = [0u8; 8];
    let mut total = Vec::new();
    for (i, input) in args[3..].iter().enumerate() {
        let bytes = fs::read(input)?;
        if bytes.len() < 8 {
            return Err("short AOV".into());
        }
        if i == 0 {
            dims.copy_from_slice(&bytes[..8]);
            let w = u32::from_le_bytes(dims[..4].try_into()?);
            let h = u32::from_le_bytes(dims[4..].try_into()?);
            if w != 640 || h != 360 || bytes.len() != 8 + 36 * w as usize * h as usize {
                return Err("expected 640x360 RGB, albedo and normal AOVs".into());
            }
            total = vec![0f64; (bytes.len() - 8) / 4];
        }
        if bytes[..8] != dims || bytes.len() != 8 + 4 * total.len() {
            return Err("inconsistent AOVs".into());
        }
        for (sum, ch) in total.iter_mut().zip(bytes[8..].chunks_exact(4)) {
            let v = f32::from_le_bytes(ch.try_into()?);
            if !v.is_finite() {
                return Err("non-finite AOV".into());
            }
            *sum += f64::from(v);
        }
    }
    let mut bytes = Vec::with_capacity(8 + 4 * total.len());
    bytes.extend_from_slice(&dims);
    let samples = (args.len() - 3) as f64;
    let means: Vec<_> = total.into_iter().map(|v| (v / samples) as f32).collect();
    for sample in &means {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(&args[1], bytes)?;
    let opts = PathTraceOptions::default();
    let mut image = ImageBuffer::new(640, 360, [0, 0, 0, 255]);
    for (rgba, rgb) in image.rgba.chunks_exact_mut(4).zip(means.chunks_exact(3)) {
        rgba.copy_from_slice(&display_rgba8(rgb.try_into()?, opts.view, opts.exposure));
    }
    image.save_png(Path::new(&args[2]))?;
    Ok(())
}
