//! Optional direct reader and line-oriented resident renderer for Blender captures.
use super::*;
use neoblender_render::{bvh::PackedTri, pathtracer::PreparedMetalStill};
use rayon::prelude::*;
use std::io::{BufRead, Write};

fn word(data: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap())
}

// Same f32 edge/area test and f64 normalization as the authored-normal
// path of flatten_single_object. Never reconstruct vertices from edges
// when applying a translation: Blender has already rounded each corner.
fn triangle(b: &[u8], overlay: &[u8], mat_idx: u32, obj_idx: u32) -> Option<PackedTri> {
    let at = |i| [word(b, i), word(b, i + 1), word(b, i + 2)];
    let v0 = at(0);
    let edge = |i: usize| [0, 1, 2].map(|k| word(b, i + k) - v0[k]);
    let e1 = edge(8);
    let e2 = edge(16);
    let [x, y, z] = [0, 1, 2].map(|k| e1[(k + 1) % 3] * e2[(k + 2) % 3] - e1[(k + 2) % 3] * e2[(k + 1) % 3]);
    let len = (x * x + y * y + z * z).sqrt();
    if len < 1e-12 {
        return None;
    }
    let geo_n = [x / len, y / len, z / len];
    let normal = |i| {
        let [a, b, c] = at(i).map(f64::from);
        let d = (a * a + b * b + c * c).sqrt();
        if d.is_finite() && d > 1e-12 {
            [a, b, c].map(|v| (v / d) as f32)
        } else {
            geo_n
        }
    };
    let uv = |i| [word(b, i), word(b, i + 1)];
    Some(PackedTri {
        v0,
        e1,
        e2,
        geo_n,
        n0: normal(3),
        n1: normal(11),
        n2: normal(19),
        uv0: uv(6),
        uv1: uv(14),
        uv2: uv(22),
        mat_idx,
        obj_idx,
        extra_uv: if overlay.is_empty() {
            [[0.; 2]; 3]
        } else {
            [0, 1, 2].map(|i| [word(overlay, i), 0.])
        },
    })
}

pub fn read(out: &Path, scene: &Scene, blocks: &[Value], first: usize, patch: bool) -> (Vec<PackedTri>, usize) {
    let file = out.join(if patch { "patch.bin" } else { "geometry.bin" });
    assert!(fs::metadata(&file).unwrap().len() <= 6_000_000 * 96);
    let data = fs::read(file).unwrap();
    let attr = if blocks.iter().any(|b| b[2] == true) {
        fs::read(out.join(if patch { "patch-overlay.bin" } else { "overlay.bin" })).unwrap()
    } else {
        Vec::new()
    };
    let mut jobs = vec![];
    let (mut pos, mut offset, mut slot) = (0, 0, first);
    for block in blocks {
        let material = block[0].as_str().unwrap();
        let mat = scene.materials.keys().position(|m| m == material).unwrap() + 1;
        let mut n = block[1].as_u64().unwrap() as usize;
        assert!(n <= 6_000_000);
        while n > 0 {
            let size = n.min(65536);
            let bytes = if block[2] == true { size * 12 } else { 0 };
            jobs.push((pos, offset, size, bytes != 0, mat as u32, slot as u32));
            slot += 1;
            pos += size * 96;
            offset += bytes;
            n -= size;
        }
    }
    assert_eq!((data.len(), attr.len()), (pos, offset));
    let groups: Vec<_> = jobs
        .par_iter()
        .map(|&(base, start, count, over, m, o)| {
            let mut tris = Vec::with_capacity(count);
            for i in 0..count {
                let p = base + 96 * i;
                let j = start + 12 * i;
                let w = if over { &attr[j..j + 12] } else { &[] };
                if let Some(t) = triangle(&data[p..p + 96], w, m, o) {
                    tris.push(t)
                }
            }
            tris
        })
        .collect();
    let mut tris = Vec::with_capacity(groups.iter().map(Vec::len).sum());
    for mut part in groups {
        tris.append(&mut part)
    }
    (tris, slot)
}

/// Read Blender's lossless TARGA_RAW directly. Preserve the exact RGB8
/// charts, their original UV orientation and the ordinary sRGB decode.
pub fn register(out: &Path, side: usize, count: usize, size: usize) {
    assert!(matches!(side, 4 | 6) && count <= 16384);
    let prefix = if size == 384 { "tiles" } else { "mip" };
    (0..count.div_ceil(side * side)).into_par_iter().for_each(|index| {
        register_page(out, side, count, size, prefix, index, None);
    });
}

fn register_page(
    out: &Path,
    side: usize,
    count: usize,
    size: usize,
    prefix: &str,
    index: usize,
    only: Option<usize>,
) -> std::collections::BTreeSet<String> {
    assert!(matches!(size, 48 | 96 | 192 | 384));
    let w = side * size;
    let tga = fs::read(out.join(format!("{prefix}{index}.tga"))).unwrap();
    assert_eq!((tga[1], tga[2], tga[16], tga[17] & 0x10), (0, 2, 24, 0));
    for i in [12, 14] {
        assert_eq!(u16::from_le_bytes([tga[i], tga[i + 1]]) as usize, w);
    }
    let image = &tga[18 + tga[0] as usize..];
    let mut paths = std::collections::BTreeSet::new();
    for k in 0..side * side {
        let id = index * side * side + k;
        if id >= count {
            break;
        }
        if only.is_some_and(|wanted| wanted != id) {
            continue;
        }
        let mut rgba = Vec::with_capacity(size * size * 4);
        for row in 0..size {
            let y = k / side * size + (size - 1 - row);
            let y = if tga[17] & 32 != 0 { w - 1 - y } else { y };
            let start = (y * w + k % side * size) * 3;
            for p in image[start..start + size * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[p[2], p[1], p[0], 255]);
            }
        }
        let path = out.join(format!("map{id}.png")).to_str().unwrap().to_owned();
        neoblender_render::register_image(&path, size as u32, size as u32, rgba).unwrap();
        paths.insert(path);
    }
    paths
}

/// Multi-request processes cannot use a process-wide launch time.
pub fn launch_ns(job: &Value) -> Option<u128> {
    job["request_ns"]
        .as_u64()
        .map(u128::from)
        .or_else(|| std::env::var("NB_BENCH_LAUNCH_NS").ok().map(|v| v.parse().unwrap()))
}

pub fn refine(
    still: &mut PreparedMetalStill<'_>,
    out: &Path,
    job: &Value,
    spec: &Value,
    opts: &PathTraceOptions,
    filtered: &std::collections::BTreeSet<String>,
    elapsed: Option<f64>,
) -> Value {
    let side = job["atlas"].as_u64().unwrap() as usize;
    let count = spec["tiles"].as_u64().unwrap() as usize;
    println!(
        "PREVIEW {}",
        json!({"file_to_png_ms":elapsed,"mip_size":job["mip_size"]})
    );
    std::io::stdout().flush().unwrap();
    let begin = Instant::now();
    let mut pages = vec![];
    for n in 0..count.div_ceil(side * side) {
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).unwrap();
        assert_eq!(line.trim().parse::<usize>().unwrap(), n);
        let paths = register_page(out, side, count, 384, "tiles", n, None);
        still.refresh_charts(&paths, filtered).unwrap();
        pages.push(begin.elapsed().as_secs_f64() * 1000.);
    }
    let (image, st) = still.render(opts.samples, opts.seed, opts.denoise).unwrap();
    image
        .save_png(&out.join(format!("{}-full.png", job["tag"].as_str().unwrap())))
        .unwrap();
    let ns = launch_ns(job).unwrap();
    let finish = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    json!({"file_to_full_ms":(finish-ns) as f64/1e6, "page_ms":pages,"device":st.device,"trace_ms":st.trace_ms,
           "denoiser":st.denoiser,"denoise_ms":st.denoise_ms})
}

fn patch(
    still: &mut PreparedMetalStill<'_>,
    out: &Path,
    scene: &Scene,
    spec: &Value,
    v: &Value,
    filtered: &std::collections::BTreeSet<String>,
) -> Result<usize, String> {
    let kind = v["kind"].as_str().ok_or("missing edit kind")?;
    match kind {
        "material" => still.edit_surface(
            v["name"].as_str().ok_or("material")?,
            serde_json::from_value(v["color"].clone()).map_err(|_| "color")?,
            serde_json::from_value(v["roughness"].clone()).map_err(|_| "roughness")?,
        )?,
        "camera" => still.edit_camera(
            serde_json::from_value(v["camera"].clone()).map_err(|_| "camera")?,
            serde_json::from_value(v["shift"].clone()).map_err(|_| "shift")?,
            v["near"].as_f64().ok_or("near")? as f32,
        )?,
        "light" => still.move_lamp(
            v["index"].as_u64().ok_or("index")? as usize,
            serde_json::from_value(v["light"].clone()).map_err(|_| "light")?,
            serde_json::from_value(v["axis"].clone()).map_err(|_| "axis")?,
        )?,
        "node" => {
            let id = v["tile"].as_u64().ok_or("missing chart")? as usize;
            let count = spec["tiles"].as_u64().ok_or("missing chart count")? as usize;
            if id >= count {
                return Err("invalid chart".into());
            }
            let paths = if v["restore"] == true {
                register_page(out, 4, count, 384, "tiles", id / 16, Some(id))
            } else {
                register_page(out, 1, count, 384, "patch", id, None)
            };
            still.refresh_charts(&paths, filtered)?;
        }
        "object" | "topology" => {
            let blocks = spec["blocks"].as_array().unwrap();
            let first = v["first"].as_u64().ok_or("first block")? as usize;
            let end = v["end"].as_u64().ok_or("end block")? as usize;
            let batch = blocks.get(first..end).ok_or("invalid block range")?;
            let slot = blocks[..first]
                .iter()
                .map(|b| (b[1].as_u64().unwrap() as usize).div_ceil(65536))
                .sum();
            if kind == "topology" {
                let updated = v["blocks"].as_array().ok_or("missing patch blocks")?;
                if batch.len() != 1
                    || updated.len() != 1
                    || batch[0][0] != updated[0][0]
                    || batch[0][1].as_u64().unwrap() > 65536
                    || updated[0][1].as_u64().unwrap() > 65536
                {
                    return Err("requires single-slot replacement".into());
                }
                let (tris, _) = read(out, scene, updated, slot, true);
                let n = tris.len();
                still.replace_world_block(slot as u32, tris)?;
                return Ok(n);
            }
            let (tris, last) = read(out, scene, batch, slot, true);
            still.edit_world_blocks(slot..last, &tris)?;
            return Ok(tris.len());
        }
        _ => return Err("unsupported edit".into()),
    }
    Ok(0)
}

pub fn serve(
    still: &mut PreparedMetalStill<'_>,
    out: &Path,
    scene: &Scene,
    spec: &Value,
    opts: &PathTraceOptions,
    filtered: &std::collections::BTreeSet<String>,
) {
    println!("READY");
    std::io::stdout().flush().unwrap();
    for (id, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let t = Instant::now();
        let change: Value = serde_json::from_str(&line).unwrap();
        let changed = patch(still, out, scene, spec, &change, filtered).unwrap();
        let patch_ms = t.elapsed().as_secs_f64() * 1000.;
        let (image, stats) = still.render(opts.samples, opts.seed, opts.denoise).unwrap();
        let png = out.join(format!("edit{id}.png"));
        image.save_png(&png).unwrap();
        println!(
            "FRAME {}",
            json!({"index":id,"dirty":changed,"patch_ms":patch_ms,
            "render_to_png_ms":t.elapsed().as_secs_f64()*1000.,"trace_ms":stats.trace_ms,
            "denoise_ms":stats.denoise_ms,"device":stats.device,"denoiser":stats.denoiser})
        );
        std::io::stdout().flush().unwrap();
    }
}

/// One stream owns at most one borrowed Scene and one set of GPU buffers.
/// Returning to the outer loop drops both before loading the next capture.
/// The device, compiled pipeline states and denoiser live across opens.
pub fn resident() {
    neoblender_render::prepare_persistent();
    loop {
        println!("READY");
        std::io::stdout().flush().unwrap();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap() == 0 {
            return;
        }
        let job: Value = serde_json::from_str(&line).unwrap();
        assert!(job["keep_open"] == true && job["direct"] == true && job["runs"] == 1);
        assert!(job["ref"] == false && job["chunks"] == 1 && job["live"].is_null());
        if job["await_capture"] == true {
            assert!(job["stream_charts"] == true && job["mip_size"].is_u64() && job["request_ns"].is_u64());
        } else {
            assert!(job["atlas"].is_number() && job["mip_size"].is_null());
        }
        super::run_job(job);
        neoblender_render::clear_registered_images();
    }
}

/// A repeat always starts tracing at sample zero. Inputs can only be
/// replaced at a scene boundary after the host revalidates the manifest.
pub fn redraw(still: &mut PreparedMetalStill<'_>, out: &Path, opts: &PathTraceOptions) {
    std::io::stdout().flush().unwrap();
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if request["op"] == "close" {
            break;
        }
        assert_eq!(request["op"], "render");
        let seed = request["seed"].as_u64().unwrap();
        let spp = request["spp"].as_u64().unwrap();
        let tag = request["tag"].as_str().unwrap();
        assert!((1..=32).contains(&spp));
        assert!(!tag.is_empty() && tag.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'));
        let start = Instant::now();
        let (image, stats) = still.render(spp as u32, seed, true).unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        image.save_png(&out.join(format!("{tag}.png"))).unwrap();
        println!(
            "RESULT {}",
            json!({"refinement":null,"seeds":[seed],"load_ms":0.,"ms":[elapsed],
                   "trace_ms":[stats.trace_ms],"denoise_ms":[stats.denoise_ms],
                   "device":stats.device,"denoiser":stats.denoiser,"width":opts.width,
                   "exposure":opts.exposure,"agx_exact":neoblender_render::tonemap::agx_is_exact()})
        );
        std::io::stdout().flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_reader_matches_authored_normals_and_rejects_degenerate_faces() {
        let mut scene = Scene::default();
        scene.materials.clear();
        scene.materials.insert("paint".into(), Material::default());
        let mut mesh = TriMesh {
            source_normals: true,
            ..Default::default()
        };
        let mut corners = Vec::new();
        for i in 0..3 {
            let v = [[0.032, 0.7, 0.8], [0.26, -0.91, -1.0], [-0.42, 0.43, 0.37]][i];
            let n = [[0.2f32, 0.6, -1.0], [0., 0., 0.], [0.3, 0.4, 0.5]][i];
            let uv = [0.6, 0.4];
            mesh.positions.push(v.map(f64::from));
            mesh.normals.push(n.map(f64::from));
            mesh.uvs.push(uv.map(f64::from));
            mesh.extra_uvs.push([i as f64, 0.]);
            corners.extend(v.into_iter().chain(n).chain(uv).flat_map(f32::to_le_bytes));
        }
        mesh.indices.push([0, 1, 2]);
        let id = "test".to_string();
        scene.meshes.insert(id.clone(), mesh);
        scene.objects.insert(
            id.clone(),
            SceneObject {
                id: id.clone(),
                mesh_id: id,
                material_id: "paint".into(),
                visible: true,
                parent: None,
                rig_attach: None,
                collection: "test".into(),
                tags: vec![],
                transform: Default::default(),
            },
        );
        let (tris, _, _) = neoblender_render::bvh::flatten_scene_tris(&scene, &EvaluatedFrame::default());
        assert_eq!(tris.len(), 1);
        let overlay: Vec<_> = [0f32, 1., 2.].into_iter().flat_map(f32::to_le_bytes).collect();
        let actual = triangle(&corners, &overlay, 1, 0).unwrap();
        assert_eq!(format!("{actual:?}"), format!("{:?}", tris[0]));
        assert!(triangle(&[0; 96], &[], 1, 0).is_none());
    }
}
