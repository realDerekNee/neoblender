//! Read bench/production's evaluated snapshot. Binary blocks are f32 xyz, normal, uv per corner.
#[cfg(target_os = "macos")]
#[path = "production/first_frame.rs"]
mod first_frame;
#[cfg(target_os = "macos")]
#[path = "production/replay.rs"]
mod replay;
use neoblender_ir::{Camera, EnvPreset, EvaluatedFrame, ImageMap, Material, MaterialMaps, Scene, SceneObject, TriMesh};
use neoblender_render::{PathTraceOptions, RenderDevice};
use serde_json::{json, Value};
use std::{fs, io::Read, path::Path, time::Instant};

#[cfg(any(test, target_os = "macos"))]
#[path = "production/film.rs"]
mod film;

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn tile(out: &Path, v: &Value) -> Option<ImageMap> {
    v.as_u64().map(|i| {
        let path = out.join(format!("map{i}.png"));
        assert!(path.is_file() || out.join("tiles0.tga").is_file() || out.join("mip0.tga").is_file());
        color_map(path.to_str().unwrap())
    })
}

fn color_map(path: &str) -> ImageMap {
    ImageMap {
        path: path.into(),
        transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        wrap_s: 1000,
        wrap_t: 1000,
        flip_y: true,
        srgb: true,
        channel: 0,
        uv_set: 0,
        nearest: false,
    }
}

fn apply_world(out: &Path, scene: &mut Scene, env: &Value) {
    scene.environment.preset = EnvPreset::Solid;
    scene.environment.bg_color = serde_json::from_value(env["bg_color"].clone()).unwrap();
    scene.environment.strength = env["strength"].as_f64().unwrap() as f32;
    scene.environment.hdri_path = env["hdri_path"]
        .as_str()
        .map(|_| out.join("world.hdr").to_str().unwrap().into());
    if env["camera_color"].is_array() && std::env::var_os("NB_NO_CAMERA_BG").is_none() {
        scene.environment.camera_background = Some(serde_json::from_value(env["camera_color"].clone()).unwrap());
    }
}

fn load(out: &Path, spec: &Value, direct: bool) -> Scene {
    let mut scene = Scene::default();
    // Prefer the evaluated scene. Older captures store only a subset in limits.
    scene.cycles = Some(if let Some(v) = spec.get("cycles") {
        serde_json::from_value(v.clone()).expect("invalid Cycles transport")
    } else {
        let l = &spec["limits"];
        let mut c = neoblender_ir::CyclesSettings::default();
        let read = |v: &Value, default: u32| v.as_u64().map_or(default, |n| u32::try_from(n).unwrap());
        c.max_bounces = read(&spec["bounces"], c.max_bounces);
        c.diffuse_bounces = read(&l["bounces"][0], c.diffuse_bounces);
        c.glossy_bounces = read(&l["bounces"][1], c.glossy_bounces);
        c.transmission_bounces = read(&l["bounces"][2], c.transmission_bounces);
        c.transparent_max_bounces = read(&l["transparent_bounces"], c.transparent_max_bounces);
        c.volume_bounces = read(&l["volume_bounces"], c.volume_bounces);
        c.sample_clamp_direct = l["clamp"][0].as_f64().unwrap_or(0.) as f32;
        c.sample_clamp_indirect = l["clamp"][1].as_f64().unwrap_or(10.) as f32;
        c.blur_glossy = l["blur"].as_f64().unwrap_or(1.) as f32;
        c
    });
    let cam: Camera = serde_json::from_value(spec["camera"].clone()).unwrap();
    scene.cameras = vec![cam];
    scene.lights = serde_json::from_value(spec["lights"].clone()).unwrap();
    let env = &spec["environment"];
    apply_world(out, &mut scene, env);
    for (id, desc) in spec["materials"].as_object().unwrap() {
        let mut value = serde_json::to_value(Material::default()).unwrap();
        value.as_object_mut().unwrap().extend(desc.as_object().unwrap().clone());
        let mut mat: Material = serde_json::from_value(value).unwrap();
        mat.name = id.clone();
        let maps = MaterialMaps {
            base_color: desc["base_png"].as_str().map(color_map).or_else(|| tile(out, &desc["base_tile"])),
            emissive: tile(out, &desc["emission_tile"]),
            roughness: tile(out, &desc["roughness_tile"]),
            metallic: tile(out, &desc["metallic_tile"]),
            normal: tile(out, &desc["normal_tile"]),
            normal_scale: [desc["normal_strength"].as_f64().unwrap_or(1.) as f32; 2],
            ..Default::default()
        };
        if maps != MaterialMaps::default() {
            mat.maps = Some(maps);
        }
        scene.materials.insert(id.clone(), mat);
    }
    if direct {
        return scene;
    }
    let mut file = fs::File::open(out.join("geometry.bin")).unwrap();
    assert!(file.metadata().unwrap().len() <= 6_000_000 * 96);
    let mut buf = vec![0; 96 * 65536];
    let mut corner_data = None;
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
            if block.get(2).and_then(Value::as_bool).unwrap_or(false) {
                let data = corner_data.get_or_insert_with(|| fs::File::open(out.join("overlay.bin")).unwrap());
                let values = &mut buf[..n * 3 * 4];
                data.read_exact(values).unwrap();
                mesh.extra_uvs = values
                    .chunks_exact(4)
                    .map(|x| [f32::from_le_bytes(x.try_into().unwrap()) as f64, 0.])
                    .collect();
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
    if let Some(mut attr) = corner_data {
        assert_eq!(attr.read(&mut [0]).unwrap(), 0, "trailing overlay data");
    }
    scene
}

#[cfg(not(target_os = "macos"))]
fn main() {
    panic!("production benchmark requires Metal");
}
#[cfg(target_os = "macos")]
fn main() {
    let job: Value = serde_json::from_str(&std::env::args().nth(1).unwrap()).unwrap();
    if job["resident"] == true {
        return first_frame::resident();
    }
    if job["bake_pipelines"] == true || job["install_on_start"] == true {
        if job["install_on_start"] == true {
            assert!(std::env::var_os("NB_FIRST_FRAME_BUNDLE").is_some());
            neoblender_render::prepare_persistent();
        }
        // Package the two opaque-AS, textured specializations without a
        // .blend, a scene export, or a warm-up image. Each consumer still
        // derives its flags from the scene it actually receives.
        for glass in [false, true] {
            neoblender_render::pathtracer::PreparedMetalStill::prewarm_tiled(false, glass, false)
                .expect("building the first-frame pipeline");
        }
        if job["bake_pipelines"] == true && job["extended"] == true {
            // Cover large-coordinate traversal and alpha without opening a
            // scene. The runtime still chooses variants from its actual data.
            for (alpha, large) in [(false, true), (true, false), (true, true)] {
                for glass in [false, true] {
                    neoblender_render::pathtracer::PreparedMetalStill::prewarm_tiled(alpha, glass, large)
                        .expect("building extended first-frame pipelines");
                }
            }
        }
        if job["install_on_start"] == true {
            // The parent does not wait for device readiness before giving
            // Blender the .blend. Any overrun stays on the critical path.
            milestone(&job, "pack_loaded");
            let mut line = String::new();
            if std::io::stdin().read_line(&mut line).unwrap() == 0 {
                return;
            }
            let request: Value = serde_json::from_str(&line).unwrap();
            assert!(request["install_on_start"] == true && request["request_ns"].is_u64());
            assert!(request["direct"] == true && request["await_capture"] == true);
            assert!(request["runs"] == 1 && request["keep_open"].is_null());
            run_job(request);
        }
        return;
    }
    run_job(job);
}

#[cfg(target_os = "macos")]
fn milestone(job: &Value, label: &str) {
    if let Some(ns) = first_frame::launch_ns(job) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        eprintln!("NB_STAGE t_{label} {:.6}", now.saturating_sub(ns) as f64 / 1e6);
    }
}

#[cfg(target_os = "macos")]
fn run_job(mut job: Value) {
    if job["replay"] == true {
        return replay::run(&job);
    }
    let direct = job["direct"] == true;
    let mut early = None;
    let mut staged = None;
    let mut colors = None;
    if direct {
        neoblender_render::prepare_persistent();
        if job["await_capture"] == true {
            // The loader can give us a cheap guess before Blender opens.
            // Avoid compiling two large variants on a correct prediction.
            let single = std::env::var_os("NB_FIRST_FRAME_SINGLE_AS").is_some();
            if let Some(glass) = job["predicted_glass"].as_bool() {
                std::thread::spawn(move || {
                    // A glass scene may contain shadow-only exclusions in the secondary AS.
                    let _ = neoblender_render::pathtracer::PreparedMetalStill::prewarm_tiled(
                        glass && !single,
                        glass,
                        false,
                    );
                });
            }
            let mut ready = String::new();
            if std::io::stdin().read_line(&mut ready).unwrap() == 0 {
                return;
            }
            if job["stream_charts"] == true {
                let alpha = !single && ready.trim().starts_with("alpha-");
                let glass = match ready.trim().trim_start_matches("alpha-") {
                    "glass" => true,
                    "solid" => false,
                    _ => panic!("missing shader hint"),
                };
                // The input material graph can suggest a likely variant
                // before evaluated corner data resolves all feature bits.
                std::thread::spawn(move || {
                    let _ = neoblender_render::pathtracer::PreparedMetalStill::prewarm_tiled(alpha, glass, false);
                });
                if job["source_colors"] == true {
                    let list = read_json(&Path::new(job["out"].as_str().unwrap()).join("colors.json"));
                    colors = Some(std::thread::spawn(move || first_frame::register_colors(&list)));
                }
                ready.clear();
                if std::io::stdin().read_line(&mut ready).unwrap() == 0 {
                    return;
                }
            }
            let root = Path::new(job["out"].as_str().unwrap());
            let mut prefix = first_frame::Prefix::default();
            let mut world = first_frame::WorldHint::default();
            while let Some(n) = ready.trim().strip_prefix("prefix ") {
                assert!(job["native_stream"] == true && job["stream_mesh"] == true);
                assert!(!job["split_collection"].is_string());
                world.try_start(&job, root);
                prefix.advance(root, n.parse().unwrap());
                ready.clear();
                if std::io::stdin().read_line(&mut ready).unwrap() == 0 {
                    return;
                }
            }
            let (mut cached, count) = prefix.split_positions();
            if count > 0 {
                eprintln!("NB_STAGE prefix_triangles {count}");
            }
            let read_corners = || {
                milestone(&job, "geometry");
                let begin = Instant::now();
                let preview = read_json(&root.join("blocks.json"));
                let palette = preview["materials"].as_object().unwrap();
                let mut minimal = Scene::default();
                minimal.materials.clear();
                for key in palette.keys() {
                    minimal.materials.insert(key.clone(), Material::default());
                }
                let range = preview.get("collection_range").map(|v| {
                    assert!(job["split_collection"].is_string());
                    serde_json::from_value::<[usize; 2]>(v.clone()).unwrap()
                });
                let parts: Vec<[usize; 3]> = preview.get("static_blocks")
                    .map(|v| serde_json::from_value(v.clone()).unwrap()).unwrap_or_default();
                assert_eq!(!parts.is_empty(), job["static_mesh"] == true);
                let blocks = preview["blocks"].as_array().unwrap();
                let geometry = if count != 0 {
                    assert!(parts.is_empty() && range.is_none());
                    prefix.finish(root, &minimal, blocks)
                } else {
                    first_frame::read_parts(root, &minimal, blocks, 0, false, range, &parts)
                };
                eprintln!("NB_STAGE corners {:.6}", begin.elapsed().as_secs_f64() * 1000.);
                milestone(&job, "corners_read");
                (preview, geometry)
            };
            let mut position_scale = None;
            let (positions, (preview, geometry)) = if job["stream_mesh"] == true {
                use rayon::prelude::*;
                assert_eq!(ready.trim(), "positions");
                assert_eq!(job["overlap_geometry"], true);
                milestone(&job, "positions");
                // The immutable corner file can arrive before the AS is
                // submitted. A scoped reader owns just the geometry line.
                // It must exit before the atlas line is read, even on EOF.
                let (token, corners) = std::thread::scope(|scope| {
                    let reader = scope.spawn(|| {
                        let mut line = String::new();
                        if std::io::stdin().read_line(&mut line).unwrap() == 0 {
                            return None;
                        }
                        assert_eq!(line.trim(), "geometry");
                        Some(read_corners())
                    });
                    // Some readers have no prefix or publish the HDR late.
                    world.try_start(&job, root);
                    let path = root.join("positions.raw");
                    let points = if count == 0 {
                        first_frame::positions(&path)
                    } else {
                        cached.extend(first_frame::position_range(&path, count, None));
                        cached
                    };
                    let token = PreparedMetalStill::stage_positions(&points).unwrap();
                    milestone(&job, "as_started");
                    // Reconstructed endpoints are exactly the inputs to PackedTri::aabb.
                    // Check the shader prediction on the narrow stream during the build.
                    position_scale = Some(points.par_iter().with_min_len(8192)
                        .any(|p| p.iter().flatten().any(|v| v.abs() >= 16.)));
                    drop(points);
                    let corners = reader.join().unwrap();
                    world.finish();
                    (token, corners)
                });
                let Some(geometry) = corners else { return };
                (Some(token), geometry)
            } else {
                assert_eq!(ready.trim(), "geometry");
                (None, read_corners())
            };
            let palette = preview["materials"].as_object().unwrap();
            let alpha = palette
                .values()
                .any(|m| (!single && m["no_shadow"] == true) || m["alpha"].as_f64().unwrap_or(1.) < 1.);
            let glass = palette
                .values()
                .any(|m| m["transmission"].as_f64().unwrap_or(0.) > 1e-5);
            let eye: [f32; 3] = serde_json::from_value(preview["camera"]["position"].clone()).unwrap();
            let large = eye.iter().any(|x| x.abs() >= 16.)
                || position_scale.unwrap_or_else(|| {
                    geometry.0.iter().any(|t| {
                        let (lo, hi) = t.aabb();
                        lo.into_iter().chain(hi).any(|v| v.abs() >= 16.)
                    })
                });
            milestone(&job, "corners");
            let geometry = if job["overlap_geometry"] == true {
                let input = PreparedMetalStill::stage_with_positions(
                    geometry.0, geometry.1, palette.len(), positions,
                ).unwrap();
                milestone(&job, "submitted");
                let hints: Vec<_> = std::iter::once(false)
                    .chain(
                        palette
                            .values()
                            .map(|m| m["transmission"].as_f64().unwrap_or(0.) > 1e-5),
                    )
                    .collect();
                staged = Some(input.upload(hints));
                None
            } else {
                Some(geometry)
            };
            early = Some((preview, geometry));
            // Never serialize chart decode, geometry packing or AS build
            // behind compilation. The real dispatch waits on the same PSO.
            std::thread::spawn(move || {
                let _ = neoblender_render::pathtracer::PreparedMetalStill::prewarm_tiled(alpha, glass, large);
            });
            ready.clear();
            milestone(&job, "wait");
            if std::io::stdin().read_line(&mut ready).unwrap() == 0 {
                return;
            }
            job["atlas"] = json!(ready.trim().parse::<usize>().unwrap());
            milestone(&job, "atlas");
        }
    }
    let out = Path::new(job["out"].as_str().unwrap());
    let mut spec = read_json(&out.join("scene.json"));
    let film = film::Exposure::read(&spec);
    let probe = job["probe"] == true;
    if probe && job["no_walk"] == true {
        for mat in spec["materials"].as_object_mut().unwrap().values_mut() {
            for key in ["subsurface_weight", "chord_weight"] {
                mat.as_object_mut().unwrap().remove(key);
            }
        }
    }
    if probe && job["diffuse"].is_number() {
        spec["limits"]["bounces"][0] = job["diffuse"].clone();
    }
    let start = Instant::now();
    if let Some(reader) = colors {
        let before = Instant::now();
        reader.join().unwrap();
        eprintln!("NB_STAGE color_wait {:.6}", before.elapsed().as_secs_f64() * 1000.);
    }
    let scene = load(out, &spec, direct);
    let mut packed = if direct {
        let (geo, ()) = rayon::join(
            || {
                if let Some((preview, geometry)) = early {
                    assert_eq!(preview["blocks"], spec["blocks"]);
                    assert_eq!(preview["collection_range"], spec["collection_range"]);
                    assert_eq!(preview["static_blocks"], spec["static_blocks"]);
                    assert!(preview["materials"]
                        .as_object()
                        .unwrap()
                        .keys()
                        .eq(scene.materials.keys()));
                    geometry
                } else {
                    Some(first_frame::read(
                        out,
                        &scene,
                        spec["blocks"].as_array().unwrap(),
                        0,
                        false,
                    ))
                }
            },
            || {
                if let Some(side) = job["atlas"].as_u64() {
                    first_frame::register(
                        out,
                        side as usize,
                        spec["tiles"].as_u64().unwrap() as usize,
                        job["mip_size"].as_u64().unwrap_or(384) as usize,
                        job["preview_pages"].as_array().map(Vec::as_slice),
                    );
                }
            },
        );
        geo
    } else {
        None
    };
    let frame = EvaluatedFrame::default();
    let opts = PathTraceOptions {
        width: spec["width"].as_u64().unwrap() as u32,
        height: spec["height"].as_u64().unwrap() as u32,
        max_bounces: spec["bounces"].as_u64().unwrap() as u32,
        exposure: film.display_ev(),
        samples: job["spp"].as_u64().unwrap() as u32,
        seed: job["seed"].as_u64().unwrap(),
        denoise: !job["ref"].as_bool().unwrap(),
        device: RenderDevice::Gpu,
        ..Default::default()
    };

    if !direct {
        neoblender_render::prepare_persistent();
    }
    use neoblender_render::pathtracer::{AreaProfile, PreparedMetalStill};
    let profiles: Vec<_> = spec["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| AreaProfile {
            axis: Some(serde_json::from_value(v["axis"].clone()).unwrap()),
            no_shadow: v["cast_shadow"] == false,
            no_mis: v["mis"] == false,
            reach: v["reach"].as_f64().unwrap() as f32,
            smootherstep: v["smooth"] == true,
            // Retain the previous baseline until the sky-card conversion
            // and room irradiance agree with the evaluated source scene.
            falloff_smooth: if job["smooth_falloff"] == true {
                v["falloff_smooth"].as_f64().unwrap_or_default() as f32
            } else {
                0.
            },
        })
        .collect();
    let shift = serde_json::from_value(spec["shift"].clone()).unwrap();
    use neoblender_render::pathtracer::ScatterProfile;
    let mut no_shadow = std::collections::BTreeSet::new();
    let mut gloss_mix = std::collections::BTreeMap::new();
    let mut beckmann = std::collections::BTreeSet::new();
    let mut translucent = std::collections::BTreeMap::new();
    let mut overlay = std::collections::BTreeSet::new();
    let mut scattering = std::collections::BTreeMap::new();
    let mut layers = std::collections::BTreeMap::new();
    let mut levels = std::collections::BTreeMap::new();
    let mut fields = std::collections::BTreeMap::new();
    for (name, mat) in spec["materials"].as_object().unwrap() {
        if mat["no_shadow"] == true {
            no_shadow.insert(name.clone());
        }
        if let Some(mix) = mat.get("fixed_gloss") {
            gloss_mix.insert(name.clone(), serde_json::from_value(mix.clone()).unwrap());
        }
        if mat["beckmann"] == true {
            beckmann.insert(name.clone());
        }
        if let Some(mix) = mat.get("incoming_translucent") {
            translucent.insert(name.clone(), serde_json::from_value(mix.clone()).unwrap());
        }
        if mat["overlay"] == true {
            overlay.insert(name.clone());
        }
        if let Some(layer) = mat.get("sheen") {
            layers.insert(name.clone(), serde_json::from_value(layer.clone()).unwrap());
        }
        if let Some(map) = tile(out, &mat["specular_tile"]) {
            levels.insert(name.clone(), map);
        }
        if let Some(v) = mat.get("voronoi") {
            let [params, roughness, layer]: [[f32; 4]; 3] = serde_json::from_value(v.clone()).unwrap();
            fields.insert(
                name.clone(),
                neoblender_render::pathtracer::VoronoiSurface {
                    world_to_local: serde_json::from_value(mat["world_to_local"].clone()).unwrap(),
                    scale: params[0],
                    bump_strength: params[1],
                    signed_distance: params[2],
                    roughness: [roughness[0], roughness[1]],
                    coat_roughness: [roughness[2], roughness[3]],
                    fresnel: [params[3], layer[0]],
                },
            );
        }
        if let Some(weight) = mat["subsurface_weight"]
            .as_f64()
            .or_else(|| mat["chord_weight"].as_f64())
        {
            let radius =
                serde_json::from_value(mat.get("subsurface_radius").unwrap_or(&mat["chord_radius"]).clone()).unwrap();
            let weight = weight as f32;
            scattering.insert(
                name.clone(),
                if mat["refract_entry"] == true {
                    ScatterProfile::RefractiveWalk { radius, weight }
                } else {
                    ScatterProfile::RandomWalk { radius, weight }
                },
            );
        }
    }
    let filtered = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, m)| m["displacement_bump"] == true && std::env::var_os("NB_RAW_BUMP").is_none())
        .map(|(k, _)| k.clone())
        .collect();
    let glossy = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["glossy"] == true)
        .map(|(k, _)| k.clone())
        .collect();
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
            ao_bounces: l.get("ao_bounces").and_then(Value::as_u64).unwrap_or(0) as u32,
            ao_distance: l.get("ao_distance").and_then(Value::as_f64).unwrap_or(0.) as f32,
            blur_glossy: l["blur"].as_f64().unwrap() as f32,
            filter_scale: l["width"].as_f64().unwrap() as f32 / 1.5,
        });
    assert_eq!(opts.height as u64, job["height"].as_u64().unwrap());
    let visibility: Vec<u32> = spec
        .get("sky_visibility")
        .map(|v| serde_json::from_value(v.clone()).unwrap())
        .unwrap_or_default();
    let windows: Vec<[[f32; 3]; 3]> = if spec["portals"].is_array() && std::env::var_os("NB_NO_WINDOWS").is_none() {
        serde_json::from_value(spec["portals"].clone()).unwrap()
    } else {
        vec![]
    };
    let camera_hdr = if spec["environment"]["camera_panorama"] == true && std::env::var_os("NB_NO_CAMERA_BG").is_none()
    {
        Some(out.join("camera.hdr"))
    } else {
        None
    };
    assert!(
        spec["curves"].as_u64().unwrap_or(0) == 0 || spec["curve_material"].is_string(),
        "recapture legacy ribbon snapshots with the native curve exporter"
    );
    let mut curves = spec["curve_material"].as_str().map(|name| {
        let n = spec["curves"].as_u64().unwrap() as usize;
        let size = spec["points_per_strand"].as_u64().unwrap() as usize;
        assert!(size >= 2 && n > 0 && n.checked_mul(size).unwrap() <= 8_000_000);
        let mut file = fs::File::open(out.join("curves.bin")).unwrap();
        assert_eq!(file.metadata().unwrap().len() as usize, n * (size * 16 + 8));
        fn floats<const N: usize>(file: &mut fs::File, n: usize) -> Vec<[f32; N]> {
            let mut bytes = vec![0u8; n * N * 4];
            file.read_exact(&mut bytes).unwrap();
            bytes
                .chunks_exact(N * 4)
                .map(|v| std::array::from_fn(|i| f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())))
                .collect()
        }
        (name, floats::<4>(&mut file, n * size), floats::<2>(&mut file, n))
    });
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut prepared = None;
    let mut ms = Vec::new();
    let mut seeds = Vec::new();
    let mut trace = Vec::new();
    let mut den = Vec::new();
    let runs = job["runs"].as_u64().unwrap();
    let chunks = job["chunks"].as_u64().unwrap_or(1);
    assert!(chunks == 1 || (!opts.denoise && runs == 1 && chunks > 1));
    let mut seen = std::collections::HashSet::new();
    let part = job["part"].as_u64().unwrap_or(0);
    let parts = job["parts"].as_u64().unwrap_or(1);
    let mut launch_to_png_ms = None;
    let png = out.join(format!("{}.png", job["tag"].as_str().unwrap()));
    let mut sum = vec![[0f64; 3]; (opts.width * opts.height) as usize];
    for i in 0..runs * chunks {
        let opts = PathTraceOptions {
            seed: opts.seed
                + if probe {
                    41 * i
                } else if chunks > 1 {
                    i
                } else {
                    0
                },
            ..opts.clone()
        };
        seeds.push(opts.seed);
        if i == 0 {
            milestone(&job, "prepare");
        }
        let begin = Instant::now();
        let (mut im, st) = if std::env::var_os("NB_PRODUCTION_ONESHOT").is_some() {
            neoblender_render::render_pathtrace_gpu_only(&scene, &frame, &opts).unwrap()
        } else {
            let still = prepared.get_or_insert_with(|| {
                let near = spec["near"].as_f64().unwrap_or(0.) as f32;
                let configured = if let Some(world) = staged.take() {
                    PreparedMetalStill::from_staged_world(&scene, &opts, shift, near, &profiles, world)
                } else if let Some((tris, n)) = packed.take() {
                    PreparedMetalStill::from_world_triangles(&scene, &opts, shift, near, &profiles, tris, n)
                } else {
                    PreparedMetalStill::new(&scene, &frame, &opts, shift, near, &profiles)
                }
                .unwrap()
                .with_pixel_filter(match spec["limits"]["source_filter"].as_str() {
                    Some("GAUSSIAN") => neoblender_render::pathtracer::StillFilter::Gaussian,
                    Some("BOX") => neoblender_render::pathtracer::StillFilter::Box,
                    _ => neoblender_render::pathtracer::StillFilter::BlackmanHarris,
                })
                .with_glossy(&glossy)
                .with_beckmann(&beckmann)
                .without_shadows(&no_shadow)
                .with_fixed_gloss(&gloss_mix)
                .unwrap()
                .with_filtered_bump(&filtered)
                .with_voronoi(&fields)
                .unwrap()
                .with_scattering(&scattering)
                .unwrap()
                .with_surface_inputs(&translucent, &overlay)
                .unwrap()
                .with_fabric(&layers, &levels)
                .unwrap();
                let configured = if job["live"] == true {
                    configured.with_edit_capacity(4096)
                } else {
                    configured
                };
                let configured = if let Some((name, points, roots)) = curves.take() {
                    let m = &spec["materials"][name];
                    let radial = m["radial_roughness"].as_f64().unwrap_or(0.4) as f32;
                    let random = m["random_roughness"].as_f64().unwrap_or(0.) as f32;
                    let ribbons = spec["curve_shape"].as_str() == Some("RIBBONS");
                    configured
                        .with_curve_shape(name, [radial, random], points, roots, ribbons)
                        .unwrap()
                } else {
                    configured
                };
                if let Some(settings) = limits {
                    configured
                        .with_transparent_limit(
                            spec["limits"]["transparent_bounces"]
                                .as_u64()
                                .map(|n| u32::try_from(n).expect("transparent bounces"))
                                .unwrap_or(8),
                        )
                        .with_limits(settings, &pane_names)
                        .unwrap()
                        .with_windows(&windows, camera_hdr.as_ref().and_then(|p| p.to_str()))
                        .unwrap()
                        .with_sky_cards(if windows.is_empty() { &[] } else { &visibility })
                        .unwrap()
                } else {
                    configured
                }
            });
            if i == 0 {
                milestone(&job, "render");
            }
            still.render(opts.samples, opts.seed, opts.denoise).unwrap()
        };
        ms.push(begin.elapsed().as_secs_f64() * 1000.);
        trace.push(st.trace_ms);
        den.push(st.denoise_ms);
        assert_eq!(st.device, "metal");
        if probe {
            let name = format!("{}-{i}.aov", job["tag"].as_str().unwrap());
            let probe = out.join("probe.aov");
            if film.gain != 1. {
                let mut bytes = fs::read(&probe).unwrap();
                film.develop(&mut bytes);
                fs::write(&probe, bytes).unwrap();
            }
            fs::rename(probe, out.join(name)).unwrap();
        }
        if chunks > 1 {
            let path = out.join("sample.aov");
            let mut bytes = fs::read(&path).unwrap();
            fs::remove_file(path).unwrap();
            film.develop(&mut bytes);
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
            std::thread::sleep(std::time::Duration::from_secs_f64(if i == 0 {
                0.5
            } else {
                (st.trace_ms / 1000.).max(0.42)
            }));
        }
        if i == 0 && chunks == 1 && !probe {
            first_frame::residual(&mut im, &job);
            milestone(&job, "encode");
            let encode = Instant::now();
            let bytes = im.encode_png();
            let writing = Instant::now();
            fs::write(&png, bytes).unwrap();
            if let Some(ns) = first_frame::launch_ns(&job) {
                let finish = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                launch_to_png_ms = Some((finish - ns) as f64 / 1.0e6);
                let write_ms = writing.elapsed().as_secs_f64() * 1000.;
                eprintln!("NB_STAGE png_encode {:.6}", (writing - encode).as_secs_f64() * 1000.);
                eprintln!("NB_STAGE png_write {write_ms:.6}");
            }
        }
        let refinement = if job["mip_size"].is_number() {
            assert!(direct && runs == 1 && chunks == 1 && !probe);
            first_frame::refine(
                prepared.as_mut().unwrap(),
                out,
                &job,
                &spec,
                &opts,
                &filtered,
                launch_to_png_ms,
            )
        } else {
            Value::Null
        };
        if job["live"] == true {
            assert!(direct && runs == 1 && chunks == 1 && !probe);
            first_frame::serve(prepared.as_mut().unwrap(), out, &scene, &spec, &opts, &filtered);
        }
        if chunks == 1 && opts.height > 540 && i + 1 < runs {
            std::thread::sleep(std::time::Duration::from_secs_f64(
                (st.trace_ms / 1000.).clamp(0.4, 5.0),
            ));
        }
        if i + 1 == runs * chunks {
            if parts > 1 {
                let name = |k| out.join(format!("{}.{k}.linear", job["tag"].as_str().unwrap()));
                let bytes: Vec<u8> = sum.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
                fs::write(name(part), &bytes).unwrap();
                if part + 1 == parts {
                    for k in 0..part {
                        let data = fs::read(name(k)).unwrap();
                        assert_eq!(bytes.len(), data.len());
                        for (f, x) in sum.iter_mut().flatten().zip(data.chunks_exact(8)) {
                            *f += f64::from_le_bytes(x.try_into().unwrap());
                        }
                    }
                }
            }
            if chunks > 1 && part + 1 == parts {
                for (px, v) in im.rgba.chunks_exact_mut(4).zip(&sum) {
                    let rgb = v.map(|x| (x / (chunks * parts) as f64) as f32);
                    px.copy_from_slice(&neoblender_render::tonemap::display_rgba8(
                        rgb,
                        opts.view,
                        film.view,
                    ));
                }
            }
            if chunks > 1 && part + 1 == parts {
                im.save_png(&png).unwrap();
            }
            println!(
                "RESULT {}",
                json!({"refinement":refinement, "launch_to_png_ms":launch_to_png_ms,"seeds":seeds,"load_ms":load_ms,"ms":ms,"trace_ms":trace,"denoise_ms":den,"device":st.device,
                     "denoiser":st.denoiser,"width":opts.width,"exposure":film.view,"film_exposure":film.gain,"agx_exact":neoblender_render::tonemap::agx_is_exact()})
            );
            if job["keep_open"] == true {
                first_frame::redraw(prepared.as_mut().unwrap(), out, &opts, film);
            }
        }
    }
}
