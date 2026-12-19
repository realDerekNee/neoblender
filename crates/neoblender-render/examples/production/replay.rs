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
    let stem = format!("{engine}_probe{spp}-{index}");
    let data = fs::read(path.join(format!("{stem}.aov"))).unwrap();
    let u = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
    let (w, h) = (u(0), u(4));
    assert!(h <= 1080 && w <= 4096 && h > 0 && w > 0);
    let len = w as usize * h as usize;
    assert_eq!(data.len(), 8 + 36 * len);
    let planes: Vec<[f32; 3]> = data[8..]
        .chunks_exact(12)
        .map(|v| std::array::from_fn(|i| f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())))
        .collect();
    let (color, guides) = planes.split_at(len);
    let (albedo, normal) = guides.split_at(len);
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
    save("raw", color);
    for (label, a, n) in [
        ("rgb", None, None),
        ("albedo", Some(albedo), None),
        ("both", Some(albedo), Some(normal)),
    ] {
        let (pixels, device) =
            oidn::denoise_on_profile(w as usize, h as usize, color, a, n, spp, true, true).expect("OIDN quality");
        println!("{stem} {label} {device}");
        save(label, &pixels);
        std::thread::sleep(Duration::from_millis(180));
    }
    assert!(tonemap::agx_is_exact());
}

/// Write all linear planes atomically. The header records dimensions, sample
/// count and plane count. No display conversion, fallback, or external pixels.
pub fn layer(
    still: &mut neoblender_render::pathtracer::PreparedMetalStill<'_>,
    opts: &PathTraceOptions,
    spec: &Value,
    out: &Path,
) {
    use neoblender_render::pathtracer::LayerObject;
    use std::io::{BufWriter, Write};
    let mut objects = vec![];
    let blocks = spec["blocks"].as_array().unwrap();
    let data = spec["layer_blocks"].as_array().unwrap();
    assert_eq!(data.len(), blocks.len());
    for (block, row) in blocks.iter().zip(data) {
        let flags = row["flags"].as_u64().unwrap();
        let object = LayerObject {
            ids: serde_json::from_value(row["ids"].clone()).unwrap(),
            indices: serde_json::from_value(row["indices"].clone()).unwrap(),
            holdout: flags & 1 != 0,
            indirect_only: flags & 2 != 0,
            catcher: flags & 4 != 0,
            excluded_lights: serde_json::from_value(row["deny"].clone()).unwrap(),
        };
        let count = block[1].as_u64().unwrap().div_ceil(65536);
        objects.extend(std::iter::repeat_n(object, count as usize));
    }
    let links: Vec<u32> = serde_json::from_value(spec["link_bits"].clone()).unwrap();
    let film = still
        .render_layer(
            opts.samples,
            opts.seed,
            &objects,
            &links,
            spec["crypto_depth"].as_u64().unwrap_or(0) as usize,
            spec["film_transparent"] == true,
        )
        .unwrap();
    let tmp = out.join("layer.part");
    let mut f = BufWriter::new(fs::File::create(&tmp).unwrap());
    f.write_all(b"NBF1").unwrap();
    for v in [opts.width, opts.height, opts.samples, film.passes.len() as u32 + 3] {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    for plane in [&film.raw, &film.denoising_albedo, &film.denoising_normal]
        .into_iter()
        .chain(&film.passes)
    {
        assert_eq!(plane.len(), (opts.width * opts.height) as usize);
        for &value in plane.iter().flatten() {
            assert!(value.is_finite(), "non-finite film");
            f.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    fs::rename(tmp, out.join("layer.nbf")).unwrap();
    println!(
        "RESULT {}",
        serde_json::json!({"device":"metal","view_layer": spec["view_layer"], "samples":opts.samples})
    );
}
