//! Develop both engines' raw RGB on the same OIDN device. A guide always
//! comes from the same engine, seed and sample budget as its corresponding RGB.
use neoblender_render::{ImageBuffer, PathTraceOptions, oidn, tonemap};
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
    use neoblender_render::pathtracer::{EmissionField, LayerInstance, LayerObject, LayerSettings};
    use std::io::{BufReader, Read};
    use std::io::{BufWriter, Write};
    let start = std::time::Instant::now();
    let mut objects = vec![];
    let blocks = spec["blocks"].as_array().unwrap();
    let data = spec["layer_blocks"].as_array().unwrap();
    assert_eq!(data.len(), blocks.len());
    let mut offsets = vec![0u32];
    let mut motion_count = 0u32;
    let mut triangles = 0u32;
    for (block, row) in blocks.iter().zip(data) {
        let flags = row["flags"].as_u64().unwrap();
        let size = u32::try_from(block[1].as_u64().unwrap()).unwrap();
        let projection = row.get("projection").map(|_| {
            let count = if row["deform"].is_u64() {
                assert_eq!(row["first_triangle"].as_u64(), Some(u64::from(triangles)));
                size
            } else {
                0
            };
            let span = [motion_count, if count > 0 { triangles } else { 0 }, count];
            motion_count = motion_count.checked_add(count.max(1)).unwrap();
            span
        });
        triangles = triangles.checked_add(size).unwrap();
        let object = LayerObject {
            ids: serde_json::from_value(row["ids"].clone()).unwrap(),
            indices: serde_json::from_value(row["indices"].clone()).unwrap(),
            holdout: flags & 1 != 0,
            indirect_only: flags & 2 != 0,
            catcher: flags & 4 != 0,
            camera_only: flags & 8 != 0,
            excluded_lights: serde_json::from_value(row["deny"].clone()).unwrap(),
            excluded_shadows: row["skip_shadow"].as_u64().unwrap_or(0).try_into().unwrap(),
            deformation: row["deform"].is_u64(),
            projection,
        };
        let count = block[1].as_u64().unwrap().div_ceil(65536);
        objects.extend(std::iter::repeat_n(object, count as usize));
        offsets.push(objects.len() as u32);
    }
    let mut motion = Vec::new();
    if motion_count > 0 {
        assert!(motion_count <= (1 << 24) / 9, "motion table too large");
        let file = fs::File::open(out.join("motion.bin")).unwrap();
        assert_eq!(file.metadata().unwrap().len(), u64::from(motion_count) * 144);
        let mut reader = BufReader::new(file);
        motion.reserve(motion_count as usize);
        for _ in 0..motion_count {
            let mut bytes = [0; 144];
            reader.read_exact(&mut bytes).unwrap();
            let mut span = [[0.; 4]; 9];
            for (v, chunk) in span.iter_mut().flatten().zip(bytes.chunks_exact(4)) {
                *v = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            motion.push(span);
        }
    }
    let links: Vec<u32> = serde_json::from_value(spec["link_bits"].clone()).unwrap();
    let mut emissive_fields = Vec::new();
    if let Some(fields) = spec["emissive_fields"].as_array() {
        assert!(fields.len() <= 64);
        for (i, field) in fields.iter().enumerate() {
            let side = field["side"].as_u64().unwrap() as usize;
            assert!(side <= 512);
            let mut strength = Vec::new();
            if side != 0 {
                let data = fs::read(out.join(format!("emission{i}.bin"))).unwrap();
                assert_eq!(data.len(), side * side * 4);
                strength.extend(data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
            }
            emissive_fields.push(EmissionField {
                planes: serde_json::from_value(field["planes"].clone()).unwrap(),
                uv: serde_json::from_value(field["uv"].clone()).unwrap(),
                rgb: serde_json::from_value(field["rgb"].clone()).unwrap(),
                mask: serde_json::from_value(field["mask"].clone()).unwrap(),
                side,
                strength,
            });
        }
    }
    let mut assets = Vec::new();
    let mut instances = Vec::new();
    let mut instance_info = Vec::new();
    let n = spec["extra_instances"].as_u64().unwrap_or(0);
    if n != 0 {
        assert!(n <= 8_000_000);
        for range in spec["instance_assets"].as_array().unwrap() {
            let [a, b]: [usize; 2] = serde_json::from_value(range.clone()).unwrap();
            assets.push([offsets[a], offsets[b]]);
        }
        let file = fs::File::open(out.join("instances.bin")).unwrap();
        let exact = spec["instance_info"] == true;
        let meta = file.metadata().unwrap();
        if meta.is_file() {
            assert_eq!(meta.len(), n * if exact { 68 } else { 52 });
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileTypeExt;
                assert!(meta.file_type().is_fifo(), "expected a private placement pipe");
            }
            #[cfg(not(unix))]
            panic!("expected a regular placement file");
        }
        if exact {
            instance_info.reserve(n as usize);
        }
        let mut reader = BufReader::with_capacity(1 << 20, file);
        instances.reserve(n as usize);
        for _ in 0..n {
            let mut bytes = [0; 52];
            reader.read_exact(&mut bytes).unwrap();
            let asset = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            let mut transform = [[0.; 4]; 3];
            for (v, chunk) in transform.iter_mut().flatten().zip(bytes[4..].chunks_exact(4)) {
                *v = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            instances.push(LayerInstance { asset, transform });
            if exact {
                let mut info = [0; 16];
                reader.read_exact(&mut info).unwrap();
                instance_info.push(std::array::from_fn(|i| {
                    f32::from_le_bytes(info[4 * i..4 * i + 4].try_into().unwrap())
                }));
            }
        }
        assert_eq!(reader.read(&mut [0]).unwrap(), 0, "trailing placement data");
    }
    let field_count = emissive_fields.len();
    let render_start = std::time::Instant::now();
    let film = still
        .render_layer(
            opts.samples,
            opts.seed,
            &objects,
            &links,
            LayerSettings {
                crypto_depth: spec["crypto_depth"].as_u64().unwrap_or(0) as usize,
                transparent: spec["film_transparent"] == true,
                transparent_bounces: spec["transparent_bounces"].as_u64().map(|n| n.try_into().unwrap()),
                min_transparent_bounces: spec["min_transparent_bounces"].as_u64().map(|n| n.try_into().unwrap()),
                pass_alpha_threshold: spec["pass_alpha_threshold"].as_f64().map(|x| x as f32),
                motion,
                volume_bounces: spec["volume_bounces"].as_u64().unwrap_or(0).min(8) as u32,
                emissive_fields,
                assets,
                instances,
                instance_info,
                ao_distance: spec["ao_distance"].as_f64().unwrap_or(0.) as f32,
            },
        )
        .unwrap();
    let write_start = std::time::Instant::now();
    let tmp = out.join("layer.part");
    let mut f = BufWriter::new(fs::File::create(&tmp).unwrap());
    f.write_all(if motion_count > 0 { b"NBF4" } else { b"NBF3" }).unwrap();
    for v in [opts.width, opts.height, opts.samples, film.passes.len() as u32 + 3] {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    // A single contiguous write per plane also avoids an 8 KiB FIFO
    // flush loop. The clock includes any downstream compressor backpressure.
    let mut planes = Vec::with_capacity(3 + film.passes.len());
    for plane in [&film.raw, &film.denoising_albedo, &film.denoising_normal]
        .into_iter()
        .chain(&film.passes)
    {
        assert_eq!(plane.len(), (opts.width * opts.height) as usize);
        let at = std::time::Instant::now();
        assert!(plane.iter().flatten().all(|x| x.is_finite()), "non-finite film");
        #[cfg(target_endian = "little")]
        {
            // SAFETY: a slice of [f32; 3] contains no padding, its bytes
            // are initialized, and the plane is borrowed until write_all returns.
            let bytes = unsafe {
                std::slice::from_raw_parts(plane.as_ptr().cast::<u8>(), std::mem::size_of_val(&plane[..]))
            };
            f.write_all(bytes).unwrap();
        }
        #[cfg(target_endian = "big")]
        for &value in plane.iter().flatten() {
            f.write_all(&value.to_le_bytes()).unwrap();
        }
        planes.push(at.elapsed().as_secs_f64());
    }
    f.flush().unwrap();
    fs::rename(tmp, out.join("layer.nbf")).unwrap();
    let clocks = serde_json::json!({
        "layer_inputs": (render_start - start).as_secs_f64(),
        "render_wall": (write_start - render_start).as_secs_f64(),
        "film_write": write_start.elapsed().as_secs_f64(),
        "plane_seconds": planes,
    });
    eprintln!("NB_LAYER_SECONDS {clocks}");
    let mut result = serde_json::json!({"device":"metal","view_layer": spec["view_layer"], "samples":opts.samples});
    if field_count != 0 {
        result["emissive_fields"] = serde_json::json!(field_count);
    }
    println!("RESULT {result}");
}
