//! Develop both engines' raw RGB on the same OIDN device. A guide always
//! comes from the same engine, seed and sample budget as its corresponding RGB.
use neoblender_render::{oidn, tonemap, ImageBuffer, PathTraceOptions};
use serde_json::Value;
use std::{fs, path::Path, time::Duration};

pub fn run(job: &Value) {
    let path = Path::new(job["out"].as_str().unwrap());
    let spp = job["spp"].as_u64().unwrap() as u32;
    let index = job["index"].as_u64().unwrap();
    let exposure = job["exposure"].as_f64().unwrap() as f32;
    let engine = job["engine"].as_str().unwrap();
    assert!(matches!(engine, "neo" | "cycles") && index <= 1);
    let reference = job["rgb_reference"] == true;
    let stem = if reference {
        format!("{engine}_{spp}r")
    } else {
        format!("{engine}_probe{spp}-{index}")
    };
    let data = fs::read(path.join(format!("{stem}.aov"))).unwrap();
    let u = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
    let (w, h) = (u(0), u(4));
    assert!(h <= 1080 && w <= 4096 && h > 0 && w > 0);
    let len = w as usize * h as usize;
    assert_eq!(data.len(), 8 + (if reference { 12 } else { 36 }) * len);
    let planes: Vec<[f32; 3]> = data[8..]
        .chunks_exact(12)
        .map(|v| std::array::from_fn(|i| f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())))
        .collect();
    let (color, guides) = planes.split_at(len);
    let (albedo, normal) = guides.split_at(if reference { 0 } else { len });
    let view = PathTraceOptions::default().view;
    let save = |label: &str, pixels: &[[f32; 3]]| {
        assert!(pixels.iter().flatten().all(|x| x.is_finite()));
        let rgba = pixels
            .iter()
            .flat_map(|v| tonemap::display_rgba8(*v, view, exposure))
            .collect();
        ImageBuffer {
            width: w,
            height: h,
            rgba,
        }
        .save_png(&path.join(format!("{stem}-{label}.png")))
        .unwrap();
    };
    if !reference {
        save("raw", color);
    }
    for (label, a, n) in [
        ("rgb", None, None),
        ("albedo", Some(albedo), None),
        ("both", Some(albedo), Some(normal)),
    ] {
        if reference && a.is_some() {
            continue;
        }
        let (pixels, device) =
            oidn::denoise_on_profile(w as usize, h as usize, color, a, n, spp, true, true).expect("OIDN quality");
        println!("{stem} {label} {device}");
        save(label, &pixels);
        std::thread::sleep(Duration::from_millis(180));
    }
    assert!(tonemap::agx_is_exact());
}
