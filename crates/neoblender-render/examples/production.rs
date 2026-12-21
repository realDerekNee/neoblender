//! Read bench/production's evaluated snapshot. Binary blocks are f32 xyz, normal, uv per corner.
#[cfg(target_os = "macos")]
#[path = "production/audit.rs"]
mod audit;
#[cfg(target_os = "macos")]
#[path = "production/replay.rs"]
mod replay;
use neoblender_ir::{Camera, EnvPreset, EvaluatedFrame, ImageMap, Material, MaterialMaps, Scene, SceneObject, TriMesh};
use neoblender_render::{PathTraceOptions, RenderDevice};
use serde_json::{json, Value};
use std::{fs, io::Read, path::Path, time::Instant};

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn tile(out: &Path, v: &Value) -> Option<ImageMap> {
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
}

fn load(out: &Path, spec: &Value) -> Scene {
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
    if let Some(volume) = spec["limits"]["volume_bounces"].as_u64() {
        assert!(volume <= 4, "volume limit would be truncated");
        scene.environment.volume_bounces = volume as u32;
    }
    scene.environment.preset = EnvPreset::Solid;
    scene.environment.bg_color = serde_json::from_value(env["bg_color"].clone()).unwrap();
    scene.environment.strength = env["strength"].as_f64().unwrap() as f32;
    scene.environment.hdri_path = env["hdri_path"]
        .as_str()
        .map(|_| out.join("world.hdr").to_str().unwrap().into());
    if env["camera_color"].is_array() && std::env::var_os("NB_NO_CAMERA_BG").is_none() {
        scene.environment.camera_background = Some(serde_json::from_value(env["camera_color"].clone()).unwrap());
    }
    for (id, desc) in spec["materials"].as_object().unwrap() {
        let mut value = serde_json::to_value(Material::default()).unwrap();
        value.as_object_mut().unwrap().extend(desc.as_object().unwrap().clone());
        let mut mat: Material = serde_json::from_value(value).unwrap();
        mat.name = id.clone();
        let mut maps = MaterialMaps {
            transparent: desc["alpha_gloss"] == true,
            base_color: tile(out, &desc["base_tile"]).map(|mut map| {
                map.srgb = desc["encoded_base"] != true;
                if let Some(repeat) = desc["base_repeat"].as_u64() {
                    map.transform[0] = repeat as f32;
                    map.transform[4] = repeat as f32;
                }
                map
            }),
            // The AO slot has exactly the scalar multiplier needed here:
            // base * mix(1, gray, factor). Never substitute colored layers.
            ao: tile(out, &desc["multiplier_tile"]).map(|mut map| {
                map.srgb = false;
                map
            }),
            ao_strength: desc["multiplier_strength"].as_f64().unwrap_or(1.) as f32,
            emissive: tile(out, &desc["emission_tile"]),
            roughness: tile(out, &desc["roughness_tile"]).map(|mut map| {
                if desc["data_roughness"] == true {
                    map.srgb = false;
                }
                if let Some(repeat) = desc["roughness_repeat"].as_u64() {
                    map.transform[0] = repeat as f32;
                    map.transform[4] = repeat as f32;
                }
                map
            }),
            metallic: tile(out, &desc["metallic_tile"]).map(|mut map| {
                if desc["data_metallic"] == true {
                    map.srgb = false;
                }
                map
            }),
            normal: tile(out, &desc["normal_tile"]).map(|mut map| {
                if desc["height_field"].is_array() || desc["data_normal"] == true {
                    map.srgb = false;
                    if let Some(repeat) = desc["normal_repeat"].as_u64() {
                        map.transform[0] = repeat as f32;
                        map.transform[4] = repeat as f32;
                    }
                }
                map
            }),
            normal_scale: [desc["normal_strength"].as_f64().unwrap_or(1.) as f32; 2],
            ..Default::default()
        };
        if let Some(detail) = desc["detail_mix"].as_object() {
            // Mode 4 shares the three existing color, AO and normal
            // bindings. Its two scalar controls replace AO and XY gain.
            assert!(maps.ao.is_none());
            assert_eq!(desc["height_field"][3].as_f64(), Some(4.));
            maps.ao = tile(out, &detail["tile"]).map(|mut t| {
                t.srgb = false;
                t
            });
            maps.ao_strength = detail["factor"].as_f64().unwrap() as f32;
            maps.normal_scale = [detail["saturation"].as_f64().unwrap() as f32; 2];
        }
        if maps != MaterialMaps::default() {
            mat.maps = Some(maps);
        }
        scene.materials.insert(id.clone(), mat);
    }
    let mut file = fs::File::open(out.join("geometry.bin")).unwrap();
    assert!(file.metadata().unwrap().len() <= 6_000_000 * 96);
    let mut buf = vec![0; 96 * 65536];
    let mut corner_data = None;
    for block in spec["blocks"].as_array().unwrap() {
        let mat = block[0].as_str().unwrap();
        assert!(scene.materials.contains_key(mat));
        let mut left = block[1].as_u64().unwrap();
        // Attribute records follow triangle corners, even across upload chunks.
        let attribute = spec["materials"][mat]["node_attr"].is_u64();
        let mut attr_start = 0u32;
        if attribute {
            assert!(left < (1 << 24) / 3, "inexact node corner index");
            assert_ne!(block.get(2).and_then(Value::as_bool), Some(true), "overlay and node corner conflict");
        }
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
            if attribute {
                let end = attr_start + 3 * n as u32;
                mesh.extra_uvs = (attr_start..end).map(|i| [i as f64, 0.]).collect();
                attr_start = end;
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
    if std::env::args().nth(1).as_deref() == Some("--audit") {
        return audit::run();
    }
    let job: Value = serde_json::from_str(&std::env::args().nth(1).unwrap()).unwrap();
    if job["replay"] == true {
        return replay::run(&job);
    }
    let out = Path::new(job["out"].as_str().unwrap());
    let mut spec = read_json(&out.join("scene.json"));
    let profile = job["profile"].as_str().unwrap_or("scene");
    let controls = |s: &Value| json!([s["limits"]["clamp"][0], s["limits"]["clamp"][1], s["limits"]["blur"]]);
    let original = controls(&spec);
    assert!(original.as_array().unwrap().iter().all(Value::is_number));
    assert!(matches!(
        profile,
        "scene" | "physical" | "audit" | "no-indirect" | "no-glossy"
    ));
    if profile == "audit" {
        assert_eq!(std::env::var("NB_PHYSICS_REFERENCE").as_deref(), Ok("1"));
        spec["limits"]["clamp"] = json!([0., 0.]);
        spec["limits"]["blur"] = json!(0.);
        spec["limits"]["bounces"][1] = spec["bounces"].clone();
    }
    let depth = json!([spec["bounces"], spec["limits"]["bounces"][1]]);
    if matches!(profile, "physical" | "no-indirect") {
        spec["limits"]["clamp"][1] = json!(0.);
    }
    if matches!(profile, "physical" | "no-glossy") {
        spec["limits"]["blur"] = json!(0.);
    }
    let effective = controls(&spec);
    if std::env::var_os("NB_PRODUCTION_ONESHOT").is_some() {
        assert!(
            !spec["materials"]
                .as_object()
                .unwrap()
                .values()
                .any(|m| m.get("node_graph").is_some() || m.get("hair_component").is_some()),
            "Material nodes require prepared stills. Unset NB_PRODUCTION_ONESHOT or recapture with NB_MATERIAL_NODES=0"
        );
    }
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
    let scene = load(out, &spec);
    let path_limits = json!([
        spec["bounces"], spec["limits"]["bounces"][1], spec["limits"]["bounces"][0],
        spec["limits"]["bounces"][2], scene.environment.volume_bounces, spec["limits"]["transparent_bounces"]
    ]);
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

    neoblender_render::prepare_persistent();
    use neoblender_render::pathtracer::{AreaProfile, PreparedMetalStill};
    let area_ellipses: Vec<_> = scene
        .lights
        .iter()
        .zip(spec["profiles"].as_array().unwrap())
        .filter(|(light, _)| light.energy > 0.)
        .map(|(_, profile)| profile["ellipse"] == true)
        .collect();
    let profiles: Vec<_> = spec["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| AreaProfile {
            axis: Some(serde_json::from_value(v["axis"].clone()).unwrap()),
            reach: v["reach"].as_f64().unwrap() as f32,
            smootherstep: v["smooth"] == true,
            no_shadow: v["cast_shadow"] == false,
            no_mis: v["mis"] == false,
            max_bounces: v["max_bounces"].as_u64().map(|n| u32::try_from(n).unwrap()),
            // Only populated for a constant Smooth input on the Quadratic socket.
            falloff_smooth: if job["smooth_falloff"] != false {
                v["falloff_smooth"].as_f64().unwrap_or_default() as f32
            } else {
                0.
            },
        })
        .collect();
    let shift = serde_json::from_value(spec["shift"].clone()).unwrap();
    use neoblender_render::pathtracer::ScatterProfile;
    let mut facing = std::collections::BTreeMap::new();
    let mut glass = std::collections::BTreeMap::new();
    let mut pairs = std::collections::BTreeMap::new();
    let mut gloss_mix = std::collections::BTreeMap::new();
    let mut smooth_gloss = std::collections::BTreeSet::new();
    let mut tinted_gloss = std::collections::BTreeSet::new();
    let mut alpha_gloss = std::collections::BTreeSet::new();
    let mut translucent = std::collections::BTreeMap::new();
    let mut overlay = std::collections::BTreeSet::new();
    let mut scattering = std::collections::BTreeMap::new();
    let mut slopes = std::collections::BTreeMap::new();
    let mut layers = std::collections::BTreeMap::new();
    let mut levels = std::collections::BTreeMap::new();
    let mut fresnel = std::collections::BTreeMap::new();
    let mut fields = std::collections::BTreeMap::new();
    let mut hard_normal_boundaries = std::collections::BTreeSet::new();
    let mut noise = std::collections::BTreeMap::new();
    let mut metal_frames = std::collections::BTreeMap::new();
    for (name, mat) in spec["materials"].as_object().unwrap() {
        if let Some(frame) = mat.get("metal_frame") {
            metal_frames.insert(name.clone(), serde_json::from_value(frame.clone()).unwrap());
        }
        if mat["use_bump_map_correction"] == false {
            hard_normal_boundaries.insert(name.clone());
        }
        if let Some(curve) = mat.get("facing_table") {
            facing.insert(name.clone(), serde_json::from_value(curve.clone()).unwrap());
        }
        if let Some(params) = mat.get("ray_glass") {
            glass.insert(name.clone(), serde_json::from_value(params.clone()).unwrap());
        }
        if let Some(mix) = mat.get("dielectric_pair") {
            let dielectric: [f32; 14] = serde_json::from_value(mix.clone()).unwrap();
            let mut params = [0.; 15];
            params[..14].copy_from_slice(&dielectric);
            pairs.insert(name.clone(), params);
        } else if let Some(mix) = mat.get("principled_pair") {
            pairs.insert(name.clone(), serde_json::from_value(mix.clone()).unwrap());
        }
        if mat["alpha_gloss"] == true {
            alpha_gloss.insert(name.clone());
        }
        if let Some(mix) = mat.get("fixed_gloss") {
            gloss_mix.insert(name.clone(), serde_json::from_value(mix.clone()).unwrap());
            if mat["tinted_gloss"] == true {
                tinted_gloss.insert(name.clone());
            }
            if mat["smooth_gloss"] == true {
                smooth_gloss.insert(name.clone());
            }
        }
        if let Some(mix) = mat.get("incoming_translucent") {
            translucent.insert(name.clone(), serde_json::from_value(mix.clone()).unwrap());
        }
        if mat["overlay"] == true {
            overlay.insert(name.clone());
        }
        if let Some(map) = tile(out, &mat["slope_tile"]) {
            slopes.insert(name.clone(), map);
        }
        if let Some(layer) = mat.get("sheen") {
            layers.insert(name.clone(), serde_json::from_value(layer.clone()).unwrap());
        }
        if let Some(map) = tile(out, &mat["specular_tile"]) {
            levels.insert(name.clone(), map);
        }
        if let Some(v) = mat.get("layer_fresnel") {
            fresnel.insert(name.clone(), serde_json::from_value(v.clone()).unwrap());
        }
        if let Some(v) = mat.get("noise_bump") {
            let [a, b, c]: [[f32; 4]; 3] = serde_json::from_value(mat["world_to_local"].clone()).unwrap();
            let [params, bump]: [[f32; 4]; 2] = serde_json::from_value(v.clone()).unwrap();
            noise.insert(name.clone(), [a, b, c, params, bump]);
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
    let heights = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, m)| m["height_field"].is_array())
        .map(|(name, m)| (name.clone(), serde_json::from_value(m["height_field"].clone()).unwrap()))
        .collect();
    let filtered = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, m)| {
            m["displacement_bump"] == true && m["height_field"].is_null() && std::env::var_os("NB_RAW_BUMP").is_none()
        })
        .map(|(k, _)| k.clone())
        .collect();
    let glossy = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["glossy"] == true)
        .map(|(k, _)| k.clone())
        .collect();
    let beckmann = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["beckmann"] == true)
        .map(|(k, _)| k.clone())
        .collect();
    let no_shadow = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["no_shadow"] == true)
        .map(|(k, _)| k.clone())
        .collect();
    let two_scales = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["two_scales"].is_array())
        .map(|(name, m)| (name.clone(), serde_json::from_value(m["two_scales"].clone()).unwrap()))
        .collect();
    let box_frames = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["box_frame"].is_array())
        .map(|(name, m)| (name.clone(), serde_json::from_value(m["box_frame"].clone()).unwrap()))
        .collect();
    let encoded_bases = spec["materials"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, d)| d["encoded_base"] == true)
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
    let region = job["region"].as_array().map(|_| {
        let [x, y, w, h]: [u32; 4] = serde_json::from_value(job["region"].clone()).unwrap();
        assert!(w > 0 && h > 0 && w <= opts.width && h <= opts.height);
        assert!(x <= opts.width - w && y <= opts.height - h);
        assert!(std::env::var_os("NB_PRODUCTION_ONESHOT").is_none());
        neoblender_render::pathtracer::PixelRect { x, y, w, h }
    });
    let (width, height) = region.map_or((opts.width, opts.height), |r| (r.w, r.h));
    let mut sum = vec![[0f64; 3]; (width * height) as usize];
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
        #[cfg(feature = "bench-linear")]
        let capture = job["capture_linear"] == true && i + 1 == runs;
        #[cfg(feature = "bench-linear")]
        if capture {
            assert!(chunks == 1 && !probe && region.is_none());
            neoblender_render::pathtracer::arm_linear_capture();
        }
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
                .with_area_ellipses(&area_ellipses)
                .unwrap()
                .with_pixel_filter(match spec["limits"]["source_filter"].as_str() {
                    Some("GAUSSIAN") => neoblender_render::pathtracer::StillFilter::Gaussian,
                    Some("BOX") => neoblender_render::pathtracer::StillFilter::Box,
                    _ => neoblender_render::pathtracer::StillFilter::BlackmanHarris,
                })
                .with_facing_ramps(&facing, &glass)
                .unwrap()
                .with_principled_pairs(&pairs)
                .unwrap()
                .with_box_frames(&box_frames)
                .unwrap()
                .with_glossy(&glossy)
                .with_beckmann(&beckmann)
                .without_shadows(&no_shadow)
                .with_hard_normal_boundaries(&hard_normal_boundaries)
                .with_filtered_bump(&filtered)
                .with_height_fields(&heights)
                .unwrap()
                .with_encoded_bases(&encoded_bases)
                .unwrap()
                .with_two_scale_maps(&two_scales)
                .unwrap()
                .with_noise_bumps(&noise)
                .unwrap()
                .with_generated_metals(&metal_frames)
                .unwrap()
                .with_sheen_slopes(&slopes)
                .unwrap()
                .with_layer_fresnel(&fresnel)
                .unwrap()
                .with_voronoi(&fields)
                .unwrap()
                .with_scattering(&scattering)
                .unwrap()
                .with_fixed_gloss(&gloss_mix)
                .unwrap()
                .with_smooth_gloss(&smooth_gloss)
                .with_textured_gloss(&tinted_gloss, &alpha_gloss)
                .with_surface_inputs(&translucent, &overlay)
                .unwrap()
                .with_fabric(&layers, &levels)
                .unwrap()
                .with_material_nodes(out, &spec)
                .unwrap();
                let configured = if let Some((name, points, roots)) = curves.take() {
                    let m = &spec["materials"][name];
                    let radial = m["radial_roughness"].as_f64().unwrap_or(0.4) as f32;
                    let random = m["random_roughness"].as_f64().unwrap_or(0.) as f32;
                    let ribbons = spec["curve_shape"].as_str() == Some("RIBBONS");
                    let fibers = configured
                        .with_curve_shape(name, [radial, random], points, roots, ribbons)
                        .unwrap();
                    let fibers = match m["hair_component"].as_str() {
                        Some(mode @ ("Reflection" | "Transmission" | "REFLECTION" | "TRANSMISSION")) => fibers
                            .with_legacy_hair(
                                mode.eq_ignore_ascii_case("transmission"),
                                m["offset"].as_f64().unwrap_or(0.) as f32,
                            )
                            .unwrap(),
                        None => fibers,
                        Some(mode) => panic!("unsupported hair component {mode}"),
                    };
                    let fibers = if let Some(colors) = m.get("strand_colors") {
                        fibers
                            .with_strand_colors(
                                serde_json::from_value(colors["noise"].clone()).unwrap(),
                                serde_json::from_value(colors["gradient"].clone()).unwrap(),
                                serde_json::from_value(colors["factors"].clone()).unwrap(),
                                serde_json::from_value(colors["ramps"].clone()).unwrap(),
                            )
                            .unwrap()
                    } else {
                        fibers
                    };
                    if ribbons && job["cubic_ribbons"] == true {
                        fibers.with_cubic_ribbons().unwrap()
                    } else {
                        fibers
                    }
                } else {
                    configured
                };
                if let Some(settings) = limits {
                    configured
                        .with_limits(settings, &pane_names)
                        .unwrap()
                        .with_ao_factor(spec["limits"]["ao_factor"].as_f64().unwrap_or(1.) as f32)
                        .unwrap()
                        .with_transparent_bounces(
                            spec["limits"]["transparent_bounces"]
                                .as_u64()
                                .map(|v| u32::try_from(v).expect("invalid transparent bounce limit")),
                        )
                        .with_windows(&windows, camera_hdr.as_ref().and_then(|p| p.to_str()))
                        .unwrap()
                        .with_sky_cards(if windows.is_empty() { &[] } else { &visibility })
                        .unwrap()
                } else {
                    configured
                }
            });
            if let Some(pixels) = job["trace_pixels"].as_array() {
                assert!(std::env::var_os("NB_STILL_PATHS").is_some());
                assert!(!opts.denoise && !probe && chunks == 1 && runs == 1 && (1..=128).contains(&pixels.len()));
                for xy in pixels {
                    let [x, y]: [u32; 2] = serde_json::from_value(xy.clone()).unwrap();
                    assert!(x < opts.width && y < opts.height);
                    let pixel = neoblender_render::pathtracer::PixelRect { x, y, w: 1, h: 1 };
                    still
                        .render_region(opts.samples, opts.seed, false, Some(pixel))
                        .unwrap();
                }
                return;
            }
            still
                .render_region(opts.samples, opts.seed, opts.denoise, region)
                .unwrap()
        };
        ms.push(begin.elapsed().as_secs_f64() * 1000.);
        #[cfg(feature = "bench-linear")]
        if capture {
            let rgb = neoblender_render::pathtracer::take_linear_capture().expect("missing timed frame");
            assert_eq!(rgb.len(), opts.width as usize * opts.height as usize);
            let bytes: Vec<_> = rgb.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            fs::write(png.with_extension("f32"), bytes).unwrap();
        }
        trace.push(st.trace_ms);
        den.push(st.denoise_ms);
        assert_eq!(st.device, "metal");
        if probe {
            let name = format!("{}-{i}.aov", job["tag"].as_str().unwrap());
            fs::rename(out.join("probe.aov"), out.join(name)).unwrap();
        }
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
            std::thread::sleep(std::time::Duration::from_secs_f64(if i == 0 {
                0.5
            } else {
                (st.trace_ms / 1000.).max(0.42)
            }));
        }
        if i == 0 && chunks == 1 && !probe {
            im.save_png(&png).unwrap();
            if let Ok(ns) = std::env::var("NB_BENCH_LAUNCH_NS") {
                let finish = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                launch_to_png_ms = Some((finish - ns.parse::<u128>().unwrap()) as f64 / 1.0e6);
            }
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
                        opts.exposure,
                    ));
                }
            }
            if chunks > 1 && part + 1 == parts {
                im.save_png(&png).unwrap();
            }
            println!(
                "RESULT {}",
                json!({"applied_profile":profile,"source_controls":original,"controls":effective,"transport_depth":depth,"path_limits":path_limits,"launch_to_png_ms":launch_to_png_ms,"seeds":seeds,"load_ms":load_ms,"ms":ms,"trace_ms":trace,"denoise_ms":den,"device":st.device,
                     "denoiser":st.denoiser,"width":width,"height":height,"film_width":opts.width,"film_height":opts.height,"exposure":opts.exposure,"agx_exact":neoblender_render::tonemap::agx_is_exact()})
            );
        }
    }
}
