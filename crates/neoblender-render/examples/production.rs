//! Read bench/production's evaluated snapshot. Binary blocks are f32 xyz, normal, uv per corner.
use neoblender_ir::{Camera, EnvPreset, EvaluatedFrame, ImageMap, Material, MaterialMaps, Scene, SceneObject, TriMesh};
use neoblender_render::{PathTraceOptions, RenderDevice};
use serde_json::{json, Value};
use std::{fs, io::Read, path::Path, time::Instant};

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn load(out: &Path, spec: &Value) -> Scene {
    let mut scene = Scene::default();
    let cam: Camera = serde_json::from_value(spec["camera"].clone()).unwrap();
    scene.cameras = vec![cam];
    scene.lights = serde_json::from_value(spec["lights"].clone()).unwrap();
    let env = &spec["environment"];
    scene.environment.preset = EnvPreset::Solid;
    scene.environment.bg_color = serde_json::from_value(env["bg_color"].clone()).unwrap();
    scene.environment.strength = env["strength"].as_f64().unwrap() as f32;
    scene.environment.hdri_path = env["hdri_path"]
        .as_str()
        .map(|_| out.join("world.hdr").to_str().unwrap().into());
    let tile = |v: &Value| {
        v.as_u64().map(|i| {
            let path = out.join(format!("map{i}.png"));
            assert!(path.is_file());
            ImageMap {
                path: path.to_str().unwrap().into(),
                transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                wrap_s: 1000,
                wrap_t: 1000,
                flip_y: true,
                srgb: true,
                channel: 0,
                uv_set: 0,
                nearest: false,
            }
        })
    };
    for (id, desc) in spec["materials"].as_object().unwrap() {
        let mut value = serde_json::to_value(Material::default()).unwrap();
        value.as_object_mut().unwrap().extend(desc.as_object().unwrap().clone());
        let mut mat: Material = serde_json::from_value(value).unwrap();
        mat.name = id.clone();
        let maps = MaterialMaps {
            base_color: tile(&desc["base_tile"]),
            roughness: tile(&desc["roughness_tile"]),
            metallic: tile(&desc["metallic_tile"]),
            normal: tile(&desc["normal_tile"]),
            normal_scale: [desc["normal_strength"].as_f64().unwrap_or(1.) as f32; 2],
            ..Default::default()
        };
        if maps != MaterialMaps::default() {
            mat.maps = Some(maps);
        }
        scene.materials.insert(id.clone(), mat);
    }
    let mut file = fs::File::open(out.join("geometry.bin")).unwrap();
    assert!(file.metadata().unwrap().len() <= 6_000_000 * 96);
    let mut buf = vec![0; 96 * 65536];
    for block in spec["blocks"].as_array().unwrap() {
        let mat = block[0].as_str().unwrap();
        assert!(scene.materials.contains_key(mat));
        let mut left = block[1].as_u64().unwrap();
        while left > 0 {
            let n = left.min(65536) as usize;
            left -= n as u64;
            let bytes = &mut buf[..n * 96];
            file.read_exact(bytes).unwrap();
            let mut mesh = TriMesh {
                positions: Vec::with_capacity(3 * n),
                normals: Vec::with_capacity(3 * n),
                uvs: Vec::with_capacity(3 * n),
                source_normals: true,
                indices: (0..n as u32).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
                ..Default::default()
            };
            for v in bytes.chunks_exact(32) {
                let f = |i: usize| f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap()) as f64;
                mesh.positions.push([f(0), f(1), f(2)]);
                mesh.normals.push([f(3), f(4), f(5)]);
                mesh.uvs.push([f(6), f(7)]);
            }
            let id = format!("block{:06}", scene.objects.len());
            scene.meshes.insert(id.clone(), mesh);
            scene.objects.insert(
                id.clone(),
                SceneObject {
                    mesh_id: id.clone(),
                    id,
                    material_id: mat.into(),
                    transform: Default::default(),
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "scene".into(),
                    tags: vec![],
                },
            );
        }
    }
    assert_eq!(file.read(&mut [0]).unwrap(), 0);
    scene
}

#[cfg(not(target_os = "macos"))]
fn main() {
    panic!("production benchmark requires Metal");
}
#[cfg(target_os = "macos")]
fn main() {
    let job: Value = serde_json::from_str(&std::env::args().nth(1).unwrap()).unwrap();
    let out = Path::new(job["out"].as_str().unwrap());
    let spec = read_json(&out.join("scene.json"));
    let start = Instant::now();
    let scene = load(out, &spec);
    let frame = EvaluatedFrame::default();
    let opts = PathTraceOptions {
        width: spec["width"].as_u64().unwrap() as u32,
        height: spec["height"].as_u64().unwrap() as u32,
        max_bounces: spec["bounces"].as_u64().unwrap() as u32,
        exposure: spec["exposure"].as_f64().unwrap() as f32,
        samples: job["spp"].as_u64().unwrap() as u32,
        seed: job["seed"].as_u64().unwrap(),
        denoise: !job["ref"].as_bool().unwrap(),
        device: RenderDevice::Gpu,
        ..Default::default()
    };
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    neoblender_render::prepare_persistent();
    use neoblender_render::pathtracer::{AreaProfile, PreparedMetalStill};
    let profiles: Vec<_> = spec["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| AreaProfile {
            axis: Some(serde_json::from_value(v["axis"].clone()).unwrap()),
            reach: v["reach"].as_f64().unwrap() as f32,
        })
        .collect();
    let shift = serde_json::from_value(spec["shift"].clone()).unwrap();
    use neoblender_render::pathtracer::ScatterProfile;
    let mut scattering = std::collections::BTreeMap::new();
    for (name, mat) in spec["materials"].as_object().unwrap() {
        if let Some(weight) = mat["chord_weight"].as_f64() {
            scattering.insert(
                name.clone(),
                ScatterProfile::Chord {
                    weight: weight as f32,
                    radius: serde_json::from_value(mat["chord_radius"].clone()).unwrap(),
                },
            );
        } else if mat["fiber"].as_bool() == Some(true) {
            scattering.insert(name.clone(), ScatterProfile::Fiber);
        }
    }
    let pane_names = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["camera_glossy"] == true)
        .map(|(k, _)| k.clone())
        .collect();
    let limits = spec["limits"]
        .as_object()
        .map(|l| neoblender_render::pathtracer::StillLimits {
            bounces: serde_json::from_value(l["bounces"].clone()).unwrap(),
            clamp: serde_json::from_value(l["clamp"].clone()).unwrap(),
            blur_glossy: l["blur"].as_f64().unwrap() as f32,
            filter_scale: l["width"].as_f64().unwrap() as f32 / 1.5,
        });
    assert_eq!(opts.height as u64, job["height"].as_u64().unwrap());
    let mut prepared = None;
    let mut ms = Vec::new();
    let mut seeds = Vec::new();
    let mut trace = Vec::new();
    let mut den = Vec::new();
    let runs = job["runs"].as_u64().unwrap();
    let chunks = job["chunks"].as_u64().unwrap_or(1);
    assert!(chunks == 1 || (!opts.denoise && runs == 1 && chunks > 1));
    let mut seen = std::collections::HashSet::new();
    let mut sum = vec![[0f64; 3]; (opts.width * opts.height) as usize];
    for i in 0..runs * chunks {
        let opts = PathTraceOptions {
            seed: opts.seed + if chunks > 1 { i } else { 0 },
            ..opts.clone()
        };
        seeds.push(opts.seed);
        let begin = Instant::now();
        let (mut im, st) = if std::env::var_os("NB_PRODUCTION_ONESHOT").is_some() {
            neoblender_render::render_pathtrace_gpu_only(&scene, &frame, &opts).unwrap()
        } else {
            let still = prepared.get_or_insert_with(|| {
                let configured = PreparedMetalStill::new(
                    &scene,
                    &frame,
                    &opts,
                    shift,
                    spec["near"].as_f64().unwrap_or(0.) as f32,
                    &profiles,
                )
                .unwrap()
                .with_scattering(&scattering)
                .unwrap();
                if let Some(settings) = limits {
                    configured.with_limits(settings, &pane_names).unwrap()
                } else {
                    configured
                }
            });
            still.render(opts.samples, opts.seed, opts.denoise).unwrap()
        };
        ms.push(begin.elapsed().as_secs_f64() * 1000.);
        trace.push(st.trace_ms);
        den.push(st.denoise_ms);
        assert_eq!(st.device, "metal");
        if chunks > 1 {
            let path = out.join("sample.aov");
            let bytes = fs::read(&path).unwrap();
            fs::remove_file(path).unwrap();
            assert_eq!(bytes.len(), 8 + 36 * sum.len());
            assert!(
                seen.insert(bytes[8..8 + 12 * sum.len()].to_vec()),
                "duplicate linear sample chunk"
            );
            for (px, rgb) in sum.iter_mut().zip(bytes[8..].chunks_exact(12)) {
                for (c, f) in px.iter_mut().zip(rgb.chunks_exact(4)) {
                    *c += f32::from_le_bytes(f.try_into().unwrap()) as f64;
                    assert!(c.is_finite());
                }
            }
            // Yield the desktop between raw chunks, including on slower devices.
            std::thread::sleep(std::time::Duration::from_secs_f64(
                (st.trace_ms / 1000.).clamp(0.42, 2.),
            ));
        }
        if i + 1 == runs * chunks {
            if chunks > 1 {
                for (px, v) in im.rgba.chunks_exact_mut(4).zip(&sum) {
                    let rgb = v.map(|x| (x / chunks as f64) as f32);
                    px.copy_from_slice(&neoblender_render::tonemap::display_rgba8(
                        rgb,
                        opts.view,
                        opts.exposure,
                    ));
                }
            }
            im.save_png(&out.join(format!("{}.png", job["tag"].as_str().unwrap())))
                .unwrap();
            println!(
                "RESULT {}",
                json!({"seeds":seeds,"load_ms":load_ms,"ms":ms,"trace_ms":trace,"denoise_ms":den,"device":st.device,
                     "denoiser":st.denoiser,"width":opts.width,"exposure":opts.exposure,"agx_exact":neoblender_render::tonemap::agx_is_exact()})
            );
        }
    }
}
