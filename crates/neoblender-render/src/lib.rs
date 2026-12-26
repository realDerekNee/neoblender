//! Headless rendering engine (`neoblender-render`) for NeoBlender.
//!
//! Includes a fast CPU studio rasterizer (4-view quads and 3x3 animation filmstrips), a
//! Cycles-matched physically-based path tracer (Metal GPU wavefront/megakernel and CPU BVH4),
//! a hand-written Metal 4 compute UNet denoiser using OIDN 2.5 fast-RT weights, incremental
//! per-frame animation rendering with motion blur and temporal reprojection stability filtering,
//! hidden-line SVG blueprints, and FFmpeg MP4/GIF export.

mod adaptive;

mod renderer_core;
pub use renderer_core::{renderer_core_enabled, studio_render_scope};
pub mod bake;
pub mod blender_prep;
mod bloom;
pub mod bvh;
mod bvh4;
#[cfg(feature = "bench-traversal")]
pub use bvh4::walk::take_bvh4_counts;
mod cache_dir;
#[doc(hidden)]
pub use cache_dir::use_portable_math_cache;
mod clock;
mod contact_pair;
#[cfg(feature = "cuda")]
mod cuda_pt;
pub mod cycles_tex;
pub mod denoiser;
mod diagnostics;
pub mod envmap;
mod haze;
mod hdr_exr;
pub mod image;
mod lazy_table;
#[cfg(any(test, target_os = "macos"))]
mod light_grid;
mod lightmix;
pub use lightmix::{light_group_names, parse_light_gains, render_hdr, render_hdr_grouped, HdrFrame, LightMixer};
#[cfg(target_os = "macos")]
mod camera_sampling;
pub mod look;
#[cfg(any(test, target_os = "macos"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
mod metal_budget;
#[cfg(target_os = "macos")]
mod metal_nn;
#[cfg(target_os = "macos")]
mod metal_post;
#[cfg(target_os = "macos")]
mod metal_pt;
#[cfg(target_os = "macos")]
mod metal_still;
pub mod microfacet;
pub mod sampler;
mod schedule;
pub use schedule::ScheduleStats;
pub mod tonemap;
// No dlopen on wasm32: the stub always reports OIDN unavailable, so the A-Trous fallback is used.
#[cfg(all(feature = "huge-scenes", target_os = "macos"))]
pub mod huge;
#[cfg(target_os = "macos")]
mod material_nodes;
#[cfg_attr(target_arch = "wasm32", path = "oidn_wasm.rs")]
pub mod oidn;
pub mod outline;
pub mod pathtracer;
pub mod procedural;
pub mod region;
pub mod studio;
pub mod svg;
pub mod temporal;
mod textures;
pub use textures::{clear_registered_images, register_image};
pub mod video;

pub use blender_prep::{baked_world_hdr, prepare_scene_for_blender};
pub use bvh::{Bvh, BvhNode, PackedTri, RayHit};
pub use denoiser::{denoise_atrous, denoise_guided, DenoiseBuffers};
pub use diagnostics::diagnostics;
pub use image::{aces_tonemap, hdr_to_rgba8, linear_to_srgb, linear_to_srgb_u8, ImageBuffer};
pub use look::{apply_look, apply_look_in_frame};
pub use outline::{compare_reference, decode_reference, Align, CompareOptions, CompareReport, ReferenceImage};
pub use pathtracer::apply_render_settings;
pub use pathtracer::render_pathtrace_gpu_only;
pub use pathtracer::{
    denoise_metal_nn, gpu_device_name, leave_persistent, prepare_persistent, prepare_resident, prewarm_gpu,
    quality_samples, render_pathtrace, render_pathtrace_with_stats, AnimRenderStats, AnimSequenceRenderer,
    ContactShadow, CpuPreview, FilmBackground, PathTraceOptions, PathTraceStats, PixelRect, PreviewCamera,
    PreviewFilter, Progressive, ProgressiveCamera, RenderDevice, BLENDER_SPP, FINAL_SPP, PREVIEW_SPP,
};
pub use procedural::{eval_environment, eval_material_albedo, eval_material_roughness};
pub use studio::{
    render_filmstrip, render_filmstrip_sampled, render_studio, render_studio_sampled, render_timeline_filmstrip,
    StudioOptions, StudioSamples, StudioView,
};
pub use svg::render_blueprint_svg;
pub use tonemap::ViewTransform;
pub use video::{
    render_video_mp4, render_video_mp4_on_device, render_video_mp4_with_display, render_video_mp4_with_options,
    VideoMode, VideoOptions,
};

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::{
        Aabb, Camera, EnvPreset, EvaluatedFrame, Light, LightKind, Material, ProceduralTex, Scene, SceneObject,
        Transform, TriMesh, Vec3,
    };
    use std::collections::BTreeMap;
    use std::time::Instant;

    fn make_box_mesh(sx: f64, sy: f64, sz: f64) -> TriMesh {
        let hx = sx * 0.5;
        let hy = sy * 0.5;
        let hz = sz * 0.5;
        // 24 vertices with crisp per-face normals
        let mut pos = Vec::with_capacity(24);
        let mut idx = Vec::with_capacity(12);
        let faces: [[[f64; 3]; 4]; 6] = [
            // +Z top
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
            // -Z bottom
            [[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]],
            // +X right
            [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]],
            // -X left
            [[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]],
            // +Y back
            [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]],
            // -Y front
            [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
        ];
        for f in &faces {
            let base = pos.len() as u32;
            pos.extend_from_slice(f);
            idx.push([base, base + 1, base + 2]);
            idx.push([base, base + 2, base + 3]);
        }
        TriMesh::new(pos, idx)
    }

    fn make_uv_sphere(radius: f64, rings: usize, segs: usize) -> TriMesh {
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        for r in 0..=rings {
            let v = r as f64 / rings as f64;
            let theta = v * std::f64::consts::PI;
            let st = theta.sin();
            let ct = theta.cos();
            for s in 0..=segs {
                let u = s as f64 / segs as f64;
                let phi = u * std::f64::consts::TAU;
                pos.push([radius * st * phi.cos(), radius * st * phi.sin(), radius * ct]);
            }
        }
        let stride = (segs + 1) as u32;
        for r in 0..rings as u32 {
            for s in 0..segs as u32 {
                let i0 = r * stride + s;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                if r > 0 {
                    idx.push([i0, i2, i1]);
                }
                if r + 1 < rings as u32 {
                    idx.push([i1, i2, i3]);
                }
            }
        }
        let mut m = TriMesh::new(pos, idx);
        m.ensure_outward_winding();
        m
    }

    fn evaluate_static(scene: &Scene, frame_num: f64, offsets: &BTreeMap<String, Vec3>) -> EvaluatedFrame {
        let mut object_world = BTreeMap::new();
        let mut object_aabb = BTreeMap::new();
        let mut scene_aabb = Aabb::EMPTY;

        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            let mut tr = obj.transform;
            if let Some(off) = offsets.get(id) {
                tr.translation[0] += off.x;
                tr.translation[1] += off.y;
                tr.translation[2] += off.z;
            }
            let mat = tr.to_mat4();
            object_world.insert(id.clone(), mat);
            if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
                let ab = mesh.aabb().transform(&mat);
                scene_aabb = scene_aabb.merge(&ab);
                object_aabb.insert(id.clone(), ab);
            }
        }

        let cam = scene.active_camera();
        EvaluatedFrame {
            frame: frame_num,
            object_world,
            object_aabb,
            bone_world: BTreeMap::new(),
            camera_pos: cam.position,
            camera_target: cam.target,
            camera_optics: Default::default(),
            scene_aabb,
        }
    }

    fn build_rich_test_scene() -> Scene {
        let mut scene = Scene::new();
        scene.environment.preset = EnvPreset::StudioSoftbox;
        scene.environment.strength = 1.0;

        // Materials: checker floor, brushed gold metal, clear glass, emissive cyan, marble
        scene.materials.insert("floor_mat".into(), Material::preset("checker"));
        scene.materials.insert("gold_mat".into(), Material::preset("gold"));
        scene
            .materials
            .insert("glass_mat".into(), Material::preset("clear_glass"));
        scene
            .materials
            .insert("neon_mat".into(), Material::preset("emissive_cyan"));
        scene.materials.insert("wood_mat".into(), Material::preset("oak_wood"));
        scene.materials.insert("marble_mat".into(), Material::preset("marble"));
        scene
            .materials
            .insert("alum_mat".into(), Material::preset("brushed_aluminum"));

        scene.meshes.insert("floor".into(), make_box_mesh(8.0, 8.0, 0.08));
        scene.meshes.insert("sphere".into(), make_uv_sphere(0.55, 16, 24));
        scene.meshes.insert("cube".into(), make_box_mesh(0.85, 0.85, 0.85));
        scene.meshes.insert("pillar".into(), make_box_mesh(0.28, 0.28, 1.4));

        scene.objects.insert(
            "ground".into(),
            SceneObject {
                id: "ground".into(),
                mesh_id: "floor".into(),
                material_id: "floor_mat".into(),
                transform: Transform {
                    translation: [0.0, 0.0, -0.04],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "gold_sphere".into(),
            SceneObject {
                id: "gold_sphere".into(),
                mesh_id: "sphere".into(),
                material_id: "gold_mat".into(),
                transform: Transform {
                    translation: [-0.95, 0.15, 0.55],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "glass_sphere".into(),
            SceneObject {
                id: "glass_sphere".into(),
                mesh_id: "sphere".into(),
                material_id: "glass_mat".into(),
                transform: Transform {
                    translation: [0.25, -0.35, 0.55],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "wood_cube".into(),
            SceneObject {
                id: "wood_cube".into(),
                mesh_id: "cube".into(),
                material_id: "wood_mat".into(),
                transform: Transform {
                    translation: [1.25, 0.55, 0.425],
                    rotation_deg: [0.0, 0.0, 28.0],
                    scale: [1.0, 1.0, 1.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
        scene.objects.insert(
            "neon_pillar".into(),
            SceneObject {
                id: "neon_pillar".into(),
                mesh_id: "pillar".into(),
                material_id: "neon_mat".into(),
                transform: Transform {
                    translation: [0.25, 1.15, 0.70],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );

        scene.lights.push(Light {
            id: "key".into(),
            kind: LightKind::Area {
                position: [3.8, -3.2, 4.5],
                target: [0.0, 0.0, 0.5],
                size: [2.2, 2.2],
            },
            color: [1.0, 0.96, 0.90],
            energy: 160.0,
        });
        scene.lights.push(Light {
            id: "fill".into(),
            kind: LightKind::Point {
                position: [-3.5, -2.0, 2.8],
                radius: 0.4,
            },
            color: [0.80, 0.88, 1.0],
            energy: 65.0,
        });
        scene.lights.push(Light {
            id: "sun".into(),
            kind: LightKind::Sun {
                direction: [-0.4, 0.5, -1.0],
                angle_deg: 2.0,
            },
            color: [1.0, 0.98, 0.94],
            energy: 0.7,
        });

        scene.cameras.push(Camera {
            id: "main".into(),
            position: [3.2, -3.6, 2.2],
            target: [0.1, 0.1, 0.55],
            up: [0.0, 0.0, 1.0],
            lens_mm: 45.0,
            sensor_width_mm: 36.0,
            dof_fstop: None,
            dof_focus_dist: None,
            auto_frame: None,
            up_keys: Vec::new(),
        });

        scene
    }

    #[test]
    fn test_png_encoding_and_drawing() {
        let mut img = ImageBuffer::new(128, 64, [20, 24, 32, 255]);
        img.draw_rect(4, 4, 120, 56, [80, 120, 200, 180], false);
        img.draw_line(10, 10, 118, 54, [255, 180, 40, 255]);
        img.draw_text_5x7(12, 16, "NEOBLENDER 123!", [245, 248, 255, 255], 1);

        let png = img.encode_png();
        // Valid PNG 8-byte signature
        assert!(png.len() > 64);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Walk chunks and verify IHDR, IDAT, IEND exist with valid lengths
        let mut pos = 8usize;
        let mut saw_ihdr = false;
        let mut saw_idat = false;
        let mut saw_iend = false;
        while pos + 12 <= png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype = &png[pos + 4..pos + 8];
            match ctype {
                b"IHDR" => {
                    assert_eq!(len, 13);
                    let w = u32::from_be_bytes(png[pos + 8..pos + 12].try_into().unwrap());
                    let h = u32::from_be_bytes(png[pos + 12..pos + 16].try_into().unwrap());
                    assert_eq!((w, h), (128, 64));
                    saw_ihdr = true;
                }
                b"IDAT" => {
                    assert!(len > 0);
                    saw_idat = true;
                }
                b"IEND" => {
                    assert_eq!(len, 0);
                    saw_iend = true;
                }
                _ => {}
            }
            pos += 12 + len;
        }
        assert_eq!(pos, png.len(), "PNG chunk framing mismatch");
        assert!(saw_ihdr && saw_idat && saw_iend);
    }

    #[test]
    fn test_procedural_and_environments() {
        let p = Vec3::new(0.42, -0.73, 0.19);
        let uv = [0.25, 0.75];
        for preset in [
            "studio_clay",
            "concrete",
            "checker",
            "oak_wood",
            "marble",
            "brushed_aluminum",
        ] {
            let m = Material::preset(preset);
            let c = eval_material_albedo(&m, p, uv);
            for ch in c {
                assert!(ch.is_finite() && ch >= 0.0 && ch <= 1.0);
            }
        }
        // Explicitly test Noise variant with high detail
        let noise_mat = Material {
            procedural: ProceduralTex::Noise {
                scale: 4.0,
                detail: 5.0,
                color2: [0.1, 0.2, 0.3],
            },
            ..Material::default()
        };
        let nc = eval_material_albedo(&noise_mat, p, uv);
        assert!(nc.iter().all(|v| v.is_finite()));

        for ep in [
            EnvPreset::StudioSoftbox,
            EnvPreset::Overcast,
            EnvPreset::Sunset,
            EnvPreset::NightNeon,
            EnvPreset::DarkStudio,
            EnvPreset::Solid,
            EnvPreset::Sky,
        ] {
            let env = neoblender_ir::Environment {
                preset: ep,
                strength: 1.0,
                bg_color: [0.2, 0.3, 0.4],
                hdri_path: None,
                camera_background: None,
                camera_background_map: None,
                raster_fog: None,
                bloom: None,
                ..neoblender_ir::Environment::default()
            };
            let up_c = eval_environment(&env, Vec3::new(0.1, -0.2, 0.95));
            let dn_c = eval_environment(&env, Vec3::new(0.1, -0.2, -0.8));
            assert!(up_c.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(dn_c.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
    }

    #[test]
    fn test_studio_quad_speed_and_output() {
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        let opts = StudioOptions {
            width: 512,
            height: 512,
            view: StudioView::Quad,
            wireframe: false,
            show_axes: true,
            show_labels: true,
            ssao: true,
        };

        // Warmup rayon thread pool
        let _ = render_studio(&scene, &frame, &opts);

        let t0 = Instant::now();
        let img = render_studio(&scene, &frame, &opts);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("Studio 512x512 Quad render time: {:.2} ms", elapsed_ms);

        assert_eq!((img.width, img.height), (512, 512));
        assert_eq!(img.rgba.len(), 512 * 512 * 4);

        // Verify visible lighting variation across the quad render
        let mut min_lum = 255u32;
        let mut max_lum = 0u32;
        for px in img.rgba.chunks_exact(4) {
            let lum = (px[0] as u32 + px[1] as u32 + px[2] as u32) / 3;
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
        }
        assert!(
            max_lum > min_lum + 80,
            "Studio quad lacks contrast: min={} max={}",
            min_lum,
            max_lum
        );

        // Also test wireframe mode
        let mut wire_opts = opts.clone();
        wire_opts.view = StudioView::Iso;
        wire_opts.wireframe = true;
        let wire_img = render_studio(&scene, &frame, &wire_opts);
        assert_eq!(wire_img.rgba.len(), 512 * 512 * 4);
    }

    #[test]
    fn test_filmstrip_matches_separate_cells_on_holds_and_camera_roll() {
        let mut scene = build_rich_test_scene();
        let (w, h) = (121, 87);
        let frames = [
            evaluate_static(&scene, 1., &BTreeMap::new()),
            evaluate_static(&scene, 9., &BTreeMap::new()),
        ];
        for roll in [false, true] {
            if roll {
                scene.cameras[0].up_keys = [(1., [0., 0., 1.]), (9., [1., 0., 0.])]
                    .map(|(frame, value)| neoblender_ir::Keyframe {
                        frame,
                        value,
                        easing: Default::default(),
                    })
                    .to_vec();
            }
            let sheet = render_filmstrip(&scene, &frames, 2, 1, w, h, true);
            let mut changed = false;
            for (i, fr) in frames.iter().enumerate() {
                let single = render_filmstrip(&scene, std::slice::from_ref(fr), 1, 1, w, h, true);
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let pixel = sheet.get_pixel(i as u32 * w + x, y);
                        assert_eq!(pixel, single.get_pixel(x, y), "cell={i} at ({x},{y})");
                        if y > 24 && pixel != sheet.get_pixel(x, y) {
                            changed = true;
                        }
                    }
                }
            }
            assert_eq!(changed, roll);
        }
    }

    #[test]
    fn test_filmstrip_3x3_with_motion_trails() {
        let scene = build_rich_test_scene();
        let mut frames = Vec::new();
        for i in 0..9 {
            let t = i as f64 / 8.0;
            let mut offsets = BTreeMap::new();
            let angle = t * std::f64::consts::PI;
            offsets.insert(
                "gold_sphere".into(),
                Vec3::new(t * 1.4, (angle).sin() * 0.6, (angle).sin().abs() * 0.8),
            );
            offsets.insert("wood_cube".into(), Vec3::new(-t * 0.9, -t * 0.5, 0.0));
            frames.push(evaluate_static(&scene, (i * 5) as f64, &offsets));
        }

        let t0 = Instant::now();
        let strip = render_filmstrip(&scene, &frames, 3, 3, 192, 144, true);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("Filmstrip 3x3 (576x432) with motion trails: {:.2} ms", elapsed_ms);

        assert_eq!((strip.width, strip.height), (576, 432));
        let png = strip.encode_png();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Compare first cell vs last cell: animation should produce distinct pixels
        let mut diff_count = 0usize;
        for y in 20..120 {
            for x in 20..170 {
                let p0 = strip.get_pixel(x, y);
                let p8 = strip.get_pixel(x + 2 * 192, y + 2 * 144);
                let d = (p0[0] as i32 - p8[0] as i32).abs()
                    + (p0[1] as i32 - p8[1] as i32).abs()
                    + (p0[2] as i32 - p8[2] as i32).abs();
                if d > 25 {
                    diff_count += 1;
                }
            }
        }
        assert!(
            diff_count > 500,
            "Filmstrip cells barely changed across animation: diff={}",
            diff_count
        );
    }

    /// The Metal and NVIDIA kernels are ports of the CPU tracer with the same sampler, so they must give the same
    /// image up to float rounding (glass, alpha, emission, procedural bump, DoF all exercised).
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn gpu_matches_cpu() {
        if crate::gpu_device_name().is_none() {
            eprintln!("no GPU path tracer (Metal ray tracing / NVIDIA OptiX); skipping");
            return;
        }
        let mut scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        for dof in [false, true] {
            if dof {
                scene.cameras[0].dof_fstop = Some(2.0);
                scene.cameras[0].dof_focus_dist = Some(4.8);
            }
            let mut opts = PathTraceOptions {
                width: 160,
                height: 120,
                samples: 64,
                denoise: false,
                seed: 9,
                ..PathTraceOptions::default()
            };
            opts.device = crate::RenderDevice::Cpu;
            let (cpu, sc) = render_pathtrace_with_stats(&scene, &frame, &opts);
            opts.device = crate::RenderDevice::Gpu;
            let (gpu, sg) = render_pathtrace_with_stats(&scene, &frame, &opts);
            assert_eq!(sc.device, "cpu");
            assert!(matches!(sg.device, "metal" | "optix"), "GPU device {}", sg.device);
            let mse: f64 = cpu
                .rgba
                .iter()
                .zip(&gpu.rgba)
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum::<f64>()
                / cpu.rgba.len() as f64;
            let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10();
            eprintln!(
                "GPU vs CPU (dof={dof}): PSNR {psnr:.1} dB, trace cpu {:.1} ms / gpu {:.1} ms",
                sc.trace_ms, sg.trace_ms
            );
            assert!(psnr > 40.0, "GPU image diverges from CPU: {psnr:.1} dB");
        }
    }

    /// The part of `img` at `r` (region renders compare windows with crops of the full frame).
    fn crop_of(img: &ImageBuffer, r: PixelRect) -> Vec<u8> {
        region::crop(img, r).rgba
    }

    /// A pixel window traces exactly the full frame's pixels (same camera rays and per-pixel samples), on the CPU
    /// and on the GPU, also with adaptive sampling given a margin of one pixel per convergence check; and the GPU
    /// window still agrees with the CPU one.
    #[test]
    fn gpu_matches_cpu_in_a_window() {
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        let win = PixelRect {
            x: 37,
            y: 29,
            w: 61,
            h: 45,
        };
        let mut devices = vec![crate::RenderDevice::Cpu];
        if crate::gpu_device_name().is_some() {
            devices.push(crate::RenderDevice::Gpu);
        }
        let mut windows = Vec::new();
        for device in devices {
            for adaptive in [false, true] {
                let opts = PathTraceOptions {
                    width: 160,
                    height: 120,
                    samples: if adaptive { 112 } else { 16 },
                    denoise: false,
                    seed: 9,
                    device,
                    ..PathTraceOptions::default()
                };
                crate::adaptive::TEST_THRESHOLD.with(|c| c.set(adaptive.then_some(0.02)));
                let (full, st) = render_pathtrace_with_stats(&scene, &frame, &opts);
                // Adaptive sampling's neighbour rule reaches one pixel further per convergence check.
                let m = region::adaptive_checks(opts.samples, false);
                assert_eq!(m, if adaptive { 3 } else { 0 });
                let traced = PixelRect {
                    x: win.x - m,
                    y: win.y - m,
                    w: win.w + 2 * m,
                    h: win.h + 2 * m,
                };
                let (part, sw) = render_pathtrace_with_stats(
                    &scene,
                    &frame,
                    &PathTraceOptions {
                        window: Some(traced),
                        ..opts.clone()
                    },
                );
                crate::adaptive::TEST_THRESHOLD.with(|c| c.set(None));
                assert_eq!((part.width, part.height), (traced.w, traced.h));
                assert_eq!(st.device, sw.device);
                let inner = PixelRect { x: m, y: m, ..win };
                assert!(
                    crop_of(&part, inner) == crop_of(&full, win),
                    "{} window (adaptive {adaptive}) differs from the full frame",
                    sw.device
                );
                if !adaptive {
                    windows.push(part);
                }
            }
        }
        // A frame large enough to take several GPU wavefront passes: its window traces them in fewer, larger passes
        // whose samples are still added pass by pass, so the pixels stay the same.
        if crate::gpu_device_name().is_some() {
            let opts = PathTraceOptions {
                width: 1280,
                height: 960,
                samples: 32,
                denoise: false,
                seed: 9,
                device: crate::RenderDevice::Gpu,
                ..PathTraceOptions::default()
            };
            let full = render_pathtrace(&scene, &frame, &opts);
            let win = PixelRect {
                x: 600,
                y: 410,
                w: 96,
                h: 64,
            };
            let part = render_pathtrace(
                &scene,
                &frame,
                &PathTraceOptions {
                    window: Some(win),
                    ..opts.clone()
                },
            );
            assert!(
                crop_of(&full, win) == part.rgba,
                "GPU window of a multi-pass frame differs"
            );
        }
        if let [cpu, gpu] = &windows[..] {
            let mse = cpu
                .rgba
                .iter()
                .zip(&gpu.rgba)
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum::<f64>()
                / cpu.rgba.len() as f64;
            let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10();
            assert!(psnr > 38.0, "GPU window diverges from the CPU window: {psnr:.1} dB");
        }
    }

    /// Denoised region renders: with the margin `region::margin_for` gives and the full frame's denoiser scale the
    /// region is bit-identical to the full frame; without a margin the denoiser sees less and the region differs.
    #[test]
    fn region_margin_makes_the_denoised_region_exact() {
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        let opts = PathTraceOptions {
            width: 384,
            height: 288,
            samples: 8,
            denoise: true,
            seed: 3,
            device: crate::RenderDevice::Cpu,
            ..PathTraceOptions::default()
        };
        let (full, st) = render_pathtrace_with_stats(&scene, &frame, &opts);
        let region = PixelRect {
            x: 171,
            y: 131,
            w: 40,
            h: 30,
        };
        let crop_with = |margin: u32| {
            let traced = region::window_for(region, margin, 384, 288);
            let (part, sw) = render_pathtrace_with_stats(
                &scene,
                &frame,
                &PathTraceOptions {
                    window: Some(traced),
                    denoise_scale: st.denoise_scale,
                    ..opts.clone()
                },
            );
            assert_eq!(sw.denoiser, st.denoiser);
            crop_of(
                &part,
                PixelRect {
                    x: region.x - traced.x,
                    y: region.y - traced.y,
                    ..region
                },
            )
        };
        let margin = region::margin_for(st.denoiser, 0);
        assert!(margin >= 32, "{} margin {margin}", st.denoiser);
        let want = crop_of(&full, region);
        let diff = |got: &[u8]| {
            let n = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            let max = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
            (n, max)
        };
        let (n, max) = diff(&crop_with(margin));
        if st.denoiser.starts_with("oidn") {
            // OIDN applies its autoexposure without reporting it; the region gets the same measurement made here
            // (denoiser::oidn_autoexposure), equal up to float summation order: at most 1/255 in rare pixels.
            assert!(
                max <= 1 && n * 200 < want.len(),
                "{} region: {n} values differ, by up to {max}",
                st.denoiser
            );
        } else {
            assert_eq!((n, max), (0, 0), "{} region differs", st.denoiser);
        }
        let (n0, max0) = diff(&crop_with(0));
        assert!(
            n0 > 10 * n.max(1) && max0 > 1,
            "{} without a margin: {n0} values differ by up to {max0}",
            st.denoiser
        );
    }

    /// A region of a scene with `look(...)` gets the frame's vignette, chromatic aberration and grain: laid over the
    /// full render it matches it (halation's running sums may round a glow pixel differently by 1/255), and a
    /// region with another look than the last render is refused.
    #[test]
    fn region_render_with_a_look_matches_the_frame() {
        let dir = std::env::temp_dir().join(format!("nb-region-look-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("out.png");
        let mut scene = build_rich_test_scene();
        scene.environment.look = neoblender_ir::LookSettings::preset("cinema");
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        let opts = PathTraceOptions {
            width: 256,
            height: 192,
            samples: 4,
            seed: 7,
            device: crate::RenderDevice::Cpu,
            ..PathTraceOptions::default()
        };
        let (full, st) = render_pathtrace_with_stats(&scene, &frame, &opts);
        full.save_png(&out).unwrap();
        region::remember(&full, &scene, &frame, &opts, &st);
        let full_px = decode_reference(&std::fs::read(&out).unwrap()).unwrap().rgba;
        // Near a corner, where vignetting and fringes differ most from a window-centred look.
        let region = PixelRect {
            x: 10,
            y: 12,
            w: 60,
            h: 40,
        };
        let r = region::render_over(&scene, &frame, &opts, region, &out, None).unwrap();
        let px = decode_reference(&std::fs::read(&out).unwrap()).unwrap().rgba;
        let max = px.iter().zip(&full_px).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(
            max <= 1 && r.changed * 50 < (region.w * region.h) as usize,
            "max {max}, {r:?}"
        );
        // Another look than the last render: refused, the file untouched.
        let mut plain = scene.clone();
        plain.environment.look = None;
        let e = region::render_over(&plain, &frame, &opts, region, &out, None).unwrap_err();
        assert!(e.contains("look(...)"), "{e}");
        assert_eq!(decode_reference(&std::fs::read(&out).unwrap()).unwrap().rgba, px);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `neoblender eval --pathtrace out.png --region ...` end to end on the CPU: an unchanged scene lays in the same
    /// pixels, a changed one changes only the region, mismatched settings are refused, a failed write leaves the
    /// last render as it was, and revert swaps the region back and forth.
    #[test]
    fn region_render_over_the_last_render() {
        let dir = std::env::temp_dir().join(format!("nb-region-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("out.png");
        let read = |p: &std::path::Path| {
            let b = std::fs::read(p).unwrap();
            let r = decode_reference(&b).unwrap();
            (b, r.rgba)
        };
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        let opts = PathTraceOptions {
            width: 256,
            height: 192,
            samples: 4,
            seed: 5,
            device: crate::RenderDevice::Cpu,
            ..PathTraceOptions::default()
        };
        let (full, st) = render_pathtrace_with_stats(&scene, &frame, &opts);
        full.save_png(&out).unwrap();
        region::remember(&full, &scene, &frame, &opts, &st);
        let (full_bytes, full_px) = read(&out);
        let region = PixelRect {
            x: 150,
            y: 60,
            w: 50,
            h: 40,
        };

        // Unchanged scene: the same image (OIDN: up to 1/255 in rare pixels, see region_margin_makes_...).
        let r = region::render_over(&scene, &frame, &opts, region, &out, None).unwrap();
        assert_eq!(r.recorded, st.denoise_scale.is_some(), "{r:?}");
        let again = read(&out).1;
        let max = again.iter().zip(&full_px).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        if st.denoiser.starts_with("oidn") {
            assert!(max <= 1 && r.changed * 100 < (region.w * region.h) as usize, "{r:?}");
        } else {
            assert_eq!((r.changed, max), (0, 0), "{r:?}");
        }
        // From here on the last render is the full frame again.
        std::fs::write(&out, &full_bytes).unwrap();
        let prev = region::prev_path(&out);
        assert!(prev.exists());

        // Changed material: only the region changes.
        let mut changed = scene.clone();
        changed.materials.get_mut("wood_mat").unwrap().base_color = [0.1, 0.6, 0.9];
        let r = region::render_over(&changed, &frame, &opts, region, &out, None).unwrap();
        assert!(r.changed > 0);
        let comp_px = read(&out).1;
        let inside = |i: usize| {
            let (x, y) = ((i / 4) as u32 % 256, (i / 4) as u32 / 256);
            x >= region.x && x < region.x + region.w && y >= region.y && y < region.y + region.h
        };
        let outside_same = comp_px
            .iter()
            .zip(&full_px)
            .enumerate()
            .all(|(i, (a, b))| inside(i) || a == b);
        assert!(outside_same, "pixels outside the region changed");

        // Revert swaps the region back, a second revert lays it in again.
        assert_eq!(region::revert(&out).unwrap(), region);
        assert_eq!(read(&out).1, full_px);
        region::revert(&out).unwrap();
        assert_eq!(read(&out).1, comp_px);
        std::fs::write(&out, &full_bytes).unwrap();
        let e = region::revert(&out).unwrap_err();
        assert!(e.contains("changed since"), "{e}");

        // Refusals leave the file alone.
        let refuse = |s: &Scene, o: &PathTraceOptions, over: Option<&std::path::Path>, want: &str| {
            let frame = evaluate_static(s, 0.0, &BTreeMap::new());
            let e = match region::render_over(s, &frame, o, region, &out, over) {
                Ok(r) => panic!("expected a refusal ('{want}'), got {r:?}"),
                Err(e) => e,
            };
            assert!(e.contains(want), "expected '{want}' in: {e}");
            assert_eq!(std::fs::read(&out).unwrap(), full_bytes);
        };
        refuse(
            &scene,
            &PathTraceOptions {
                samples: 8,
                ..opts.clone()
            },
            None,
            "samples",
        );
        refuse(
            &scene,
            &PathTraceOptions {
                exposure: 1.0,
                ..opts.clone()
            },
            None,
            "exposure",
        );
        refuse(
            &scene,
            &PathTraceOptions {
                width: 300,
                ..opts.clone()
            },
            None,
            "is 256x192",
        );
        let mut moved = scene.clone();
        moved.cameras[0].position[0] += 0.5;
        refuse(&moved, &opts, None, "camera");
        let mut bloom = scene.clone();
        bloom.environment.bloom = Some(neoblender_ir::BloomSettings {
            threshold: 0.8,
            strength: 0.5,
            radius: 0.4,
        });
        refuse(&bloom, &opts, None, "bloom");
        refuse(&scene, &opts, Some(&dir.join("missing.png")), "no last render");

        // A write that fails (here: the revert file's name is taken by a directory) leaves out.png as it was.
        let _ = std::fs::remove_file(&prev);
        std::fs::create_dir_all(prev.join("blocker")).unwrap();
        refuse(&changed, &opts, None, "write");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temporary files left: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A shading-only edit must agree with a fresh acceleration structure,
    /// even when a previous session used a different transparency class.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_scene_edits_keep_only_compatible_buffers() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let opts = PathTraceOptions {
            width: 113,
            height: 73,
            samples: 8,
            seed: 62,
            denoise: false,
            device: RenderDevice::Gpu,
            ..Default::default()
        };
        let render = |scene: &Scene| {
            let frame = evaluate_static(scene, 0., &BTreeMap::new());
            let (image, stats) = crate::render_pathtrace_gpu_only(scene, &frame, &opts).unwrap();
            assert_eq!(stats.device, "metal");
            image.rgba
        };
        let scene = build_rich_test_scene();
        let original = render(&scene);
        let mut lit = scene.clone();
        lit.lights[0].energy *= 0.15;
        let mut painted = lit.clone();
        let gold = painted.materials.get_mut("gold_mat").unwrap();
        gold.base_color = [0.1, 0.33, 0.79];
        gold.roughness = 0.46;
        let mut masked = painted.clone();
        masked.materials.get_mut("glass_mat").unwrap().alpha = 1.;
        let mut moved = scene.clone();
        moved.objects.get_mut("wood_cube").unwrap().transform.translation[1] += 1.;
        let mut previous = original.clone();
        for next in [&lit, &painted, &masked, &scene] {
            let edited = render(next);
            assert!(edited != previous);
            // Force a geometry miss, then compare the same edit with a cold build.
            render(&moved);
            assert!(edited == render(next));
            previous = edited;
        }
        assert!(previous == original);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_strip_and_whole_film_sample_order() {
        use crate::metal_still::TEST_BUDGET;
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        for glass in [false, true] {
            let mut scene = build_rich_test_scene();
            if !glass {
                for m in scene.materials.values_mut() {
                    m.transmission = 0.;
                    m.alpha = 1.;
                }
            }
            let frame = evaluate_static(&scene, 0., &BTreeMap::new());
            for adaptive in [false, true] {
                let opts = PathTraceOptions {
                    width: 83,
                    height: 53,
                    samples: if adaptive { 77 } else { 7 },
                    seed: 39,
                    denoise: false,
                    device: crate::RenderDevice::Gpu,
                    ..Default::default()
                };
                let draw = |limit| {
                    TEST_BUDGET.set(Some(limit));
                    crate::adaptive::TEST_THRESHOLD.set(adaptive.then_some(0.04));
                    if adaptive {
                        assert!(crate::adaptive::Adaptive::for_still(opts.samples, false).is_some());
                    }
                    let result = crate::render_pathtrace_gpu_only(&scene, &frame, &opts);
                    TEST_BUDGET.set(None);
                    crate::adaptive::TEST_THRESHOLD.set(None);
                    let (img, stats) = result.unwrap();
                    assert_eq!(stats.device, "metal");
                    img.rgba
                };
                let full = draw(0);
                // Odd width, sub-8-row commands and a partial last strip.
                let banded = draw(83 * opts.samples * 3);
                assert!(full == banded, "strip mismatch, glass={glass}, adaptive={adaptive}");
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_ordered_shutter_covers_every_row() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let mut scene = build_rich_test_scene();
        for m in scene.materials.values_mut() {
            m.transmission = 0.;
            m.alpha = 1.;
        }
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        let (w, h) = (83, 53);
        let mut renderer = crate::pathtracer::AnimSequenceRenderer::new(&scene, &frame, w, h, 7, false, false);
        let gpu = renderer.gpu.as_mut().unwrap();
        let (c, aperture, focus) = crate::pathtracer::resolve_gpu_camera(&scene, &frame, w as f64 / h as f64);
        let cam = crate::metal_pt::Camera {
            eye: c.eye,
            fwd: c.fwd,
            right: c.right,
            up: c.up,
            half_w: c.half_w,
            half_h: c.half_h,
            aperture,
            focus,
        };
        let zoom = crate::metal_pt::Camera {
            half_w: cam.half_w * 0.5,
            half_h: cam.half_h * 0.5,
            ..cam
        };
        let mut sample = |start, count, ordered, end| {
            gpu.trace_substep(
                &cam,
                end,
                crate::pathtracer::Window::full(w, h),
                start,
                count,
                7,
                0.,
                41,
                false,
                false,
                None,
                start + count == 7,
                true,
                false,
                ordered,
                None,
            )
            .unwrap_or_else(|err| panic!("shutter at {start}: {err}"))
            .map(|f| f.finish().unwrap().hdr_color)
        };
        assert!(sample(0, 3, true, None).is_none());
        assert!(sample(3, 3, true, None).is_none());
        let grouped = sample(6, 1, true, None).unwrap();
        for start in 0..6 {
            assert!(sample(start, 1, false, None).is_none());
        }
        let individual = sample(6, 1, false, None).unwrap();
        assert_eq!(grouped.len(), (w * h) as usize);
        assert!(grouped == individual, "ordered shutter changed the running sum");
        let fixed = sample(0, 7, false, Some(&cam)).unwrap();
        let changed = sample(0, 7, false, Some(&zoom)).unwrap();
        assert!(fixed != changed, "shutter ignored a lens-only zoom");
    }

    /// Exercise both adaptive Metal kernels beyond the first convergence
    /// checkpoint, and make sure that real Metal (not CPU fallback) agrees
    /// with the shared CPU rule.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_adaptive() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        for transmissive in [false, true] {
            let mut scene = build_rich_test_scene();
            if !transmissive {
                for m in scene.materials.values_mut() {
                    m.transmission = 0.;
                    m.alpha = 1.;
                }
            }
            let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
            let mut opts = PathTraceOptions {
                width: 96,
                height: 72,
                samples: 128,
                denoise: false,
                seed: 9,
                device: crate::RenderDevice::Cpu,
                ..PathTraceOptions::default()
            };
            crate::adaptive::TEST_THRESHOLD.with(|c| c.set(Some(0.01)));
            let (cpu, sc) = render_pathtrace_with_stats(&scene, &frame, &opts);
            opts.device = crate::RenderDevice::Gpu;
            let (gpu, sg) = render_pathtrace_with_stats(&scene, &frame, &opts);
            crate::adaptive::TEST_THRESHOLD.with(|c| c.set(None));
            assert_eq!((sc.device, sg.device), ("cpu", "metal"));
            let mse = cpu
                .rgba
                .iter()
                .zip(&gpu.rgba)
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum::<f64>()
                / cpu.rgba.len() as f64;
            let psnr = 10. * (255.0_f64.powi(2) / mse.max(1e-12)).log10();
            assert!(
                psnr > 35.,
                "adaptive GPU/CPU parity: {psnr:.2} dB, transmission={transmissive}"
            );
        }
    }

    /// A cutout in the only light must leave the receiver dark. Put the
    /// lamp outside the camera frustum so direct hits cannot fake a pass.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn gpu_mesh_light_uses_coverage_at_the_sampled_uv() {
        use neoblender_ir::{ImageMap, MaterialMaps};
        if gpu_device_name().is_none() {
            return;
        }
        let mut scene = Scene::new();
        scene.environment.preset = EnvPreset::Solid;
        scene.environment.strength = 0.;
        scene.cameras.push(Camera {
            position: [0., -4., 0.],
            target: [0.; 3],
            lens_mm: 45.,
            ..Default::default()
        });
        for (id, mesh, translation, material) in [
            ("wall", make_box_mesh(10., 0.1, 10.), [0.; 3], "matte_white"),
            ("lamp", make_box_mesh(1., 0.02, 1.), [2., -1., 0.], "emissive_cyan"),
        ] {
            scene.meshes.insert(id.into(), mesh);
            scene.materials.insert(id.into(), Material::preset(material));
            scene.objects.insert(
                id.into(),
                SceneObject {
                    id: id.into(),
                    mesh_id: id.into(),
                    material_id: id.into(),
                    transform: Transform {
                        translation,
                        ..Transform::IDENTITY
                    },
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }
        // Alpha maps use green. Select either texel through the UV transform,
        // keeping the same texture, material emission, triangle area and seed.
        scene
            .images
            .insert("mask", 2, 1, vec![255, 0, 255, 255, 0, 255, 0, 255])
            .unwrap();
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        let opts = PathTraceOptions {
            width: 64,
            height: 48,
            samples: 8,
            seed: 3,
            view: ViewTransform::Standard,
            denoise: false,
            device: RenderDevice::Gpu,
            ..Default::default()
        };
        for (u, threshold, blend) in [(0.25, 0.5, false), (0.25, 0., true), (0.75, 0.5, false)] {
            scene.materials.get_mut("lamp").unwrap().maps = Some(MaterialMaps {
                alpha: Some(ImageMap {
                    path: "mask".into(),
                    transform: [0., 0., 0., 0., 0., 0., u, 0.5, 1.],
                    wrap_s: 1001,
                    wrap_t: 1001,
                    flip_y: false,
                    srgb: false,
                    channel: 0,
                    uv_set: 0,
                    nearest: true,
                }),
                alpha_test: threshold,
                transparent: blend,
                ..Default::default()
            });
            let (image, stats) = render_pathtrace_gpu_only(&scene, &frame, &opts).unwrap();
            assert!(matches!(stats.device, "metal" | "optix"));
            let lit = image.rgba.chunks_exact(4).filter(|px| px[..3] != [0; 3]).count();
            if u < 0.5 {
                assert_eq!(lit, 0, "masked lamp lit {lit} pixels, blend={blend}");
            } else {
                assert!(lit > 0, "unmasked lamp must illuminate the wall");
            }
        }
    }

    /// Source image-map sampling (shared PNG, separate color/data roles, UV
    /// transform, wrap, cutout, alpha, fog and background) must actually use
    /// the GPU (Metal or NVIDIA), not silently fall back to CPU. No bundled third-party asset.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn gpu_matches_cpu_image_maps() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        use neoblender_ir::{ImageMap, MaterialMaps, RasterFog};
        let path = std::env::temp_dir().join(format!("neoblender-map-parity-{}.png", std::process::id()));
        let mut tex = ImageBuffer::new(4, 4, [128, 128, 255, 255]);
        for y in 0..4 {
            for x in 0..4 {
                tex.set_pixel(
                    x,
                    y,
                    [
                        (40 + x * 55) as u8,
                        (70 + y * 43) as u8,
                        (240 - x * 18) as u8,
                        if (x + y) % 3 == 0 { 0 } else { 255 },
                    ],
                );
            }
        }
        std::fs::write(&path, tex.encode_png()).unwrap();
        let map = ImageMap {
            path: path.to_string_lossy().into_owned(),
            transform: [1.3, 0.1, 0., -0.1, 0.9, 0., 0.2, -0.15, 1.],
            wrap_s: 1000,
            wrap_t: 1002,
            flip_y: true,
            srgb: true,
            channel: 0,
            uv_set: 0,
            nearest: false,
        };
        let data = ImageMap {
            srgb: false,
            ..map.clone()
        };
        let mut scene = build_rich_test_scene();
        scene.materials.get_mut("gold_mat").unwrap().maps = Some(MaterialMaps {
            base_color: Some(map.clone()),
            roughness: Some(data.clone()),
            metallic: Some(data.clone()),
            normal: Some(data.clone()),
            ao: Some(data.clone()),
            ..Default::default()
        });
        scene.materials.get_mut("wood_mat").unwrap().maps = Some(MaterialMaps {
            base_color: Some(map.clone()),
            alpha_test: 0.4,
            ..Default::default()
        });
        scene.materials.get_mut("neon_mat").unwrap().maps = Some(MaterialMaps {
            emissive: Some(map.clone()),
            ..Default::default()
        });
        scene.environment.camera_background_map = Some(map);
        scene.environment.raster_fog = Some(RasterFog {
            color: [0.1, 0.2, 0.3],
            near: 4.,
            far: 12.,
            density: 0.,
        });
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        let mut opts = PathTraceOptions {
            width: 160,
            height: 120,
            samples: 64,
            denoise: false,
            seed: 9,
            device: crate::RenderDevice::Cpu,
            ..Default::default()
        };
        let (cpu, sc) = render_pathtrace_with_stats(&scene, &frame, &opts);
        opts.device = crate::RenderDevice::Gpu;
        let (gpu, sg) = render_pathtrace_with_stats(&scene, &frame, &opts);
        assert_eq!(sc.device, "cpu");
        assert!(matches!(sg.device, "metal" | "optix"), "GPU device {}", sg.device);
        let mse = cpu
            .rgba
            .iter()
            .zip(&gpu.rgba)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / cpu.rgba.len() as f64;
        let psnr = 10. * (255f64 * 255. / mse.max(1e-12)).log10();
        eprintln!("image maps {}/CPU PSNR {psnr:.2} dB", sg.device);
        assert!(psnr > 34., "image maps diverge: {psnr:.2} dB");
        let mut anim = crate::pathtracer::AnimSequenceRenderer::new(&scene, &frame, 96, 64, 4, true, true);
        #[cfg(target_os = "macos")]
        assert!(anim.stats.gpu_pipeline_slots > 0);
        let out = anim.render_frame(&scene, &frame, None, &[], 0);
        assert_eq!((out.width, out.height), (96, 64));
        let _ = std::fs::remove_file(path);
    }

    /// three.js source-light replay (ambient on the camera hit, camera-only emission, direct-only rough surfaces)
    /// and a solid camera background on the NVIDIA kernels against the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_cpu_source_lighting() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        let mut scene = build_rich_test_scene();
        scene.environment.raster_lighting = Some(neoblender_ir::RasterLighting {
            ambient: [0.08, 0.07, 0.06],
            emission_visible_only: true,
            direct_rough: true,
        });
        scene.environment.camera_background = Some([0.2, 0.3, 0.45]);
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        let mut opts = PathTraceOptions {
            width: 160,
            height: 120,
            samples: 64,
            denoise: false,
            seed: 9,
            device: crate::RenderDevice::Cpu,
            ..Default::default()
        };
        let (cpu, sc) = render_pathtrace_with_stats(&scene, &frame, &opts);
        opts.device = crate::RenderDevice::Gpu;
        let (gpu, sg) = render_pathtrace_with_stats(&scene, &frame, &opts);
        assert_eq!((sc.device, sg.device), ("cpu", "optix"));
        let mse = cpu
            .rgba
            .iter()
            .zip(&gpu.rgba)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / cpu.rgba.len() as f64;
        let psnr = 10. * (255f64 * 255. / mse.max(1e-12)).log10();
        eprintln!("source lighting optix/CPU PSNR {psnr:.2} dB");
        assert!(psnr > 38., "source lighting diverges: {psnr:.2} dB");
    }

    /// A smooth sheet (Fresnel reflection or straight-through) and a thick
    /// surface with Beer-Lambert tint on entry must both stay on the GPU.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn gpu_matches_cpu_thickness() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        let mut scene = build_rich_test_scene();
        {
            let g = scene.materials.get_mut("glass_mat").unwrap();
            g.transmission = 1.0;
            g.roughness = 0.0;
            g.metallic = 0.0;
            g.clearcoat = 0.0;
            g.thickness = Some(0.0);
        }
        {
            let m = scene.materials.get_mut("marble_mat").unwrap();
            m.transmission = 1.0;
            m.roughness = 0.1;
            m.thickness = Some(0.4);
            m.attenuation_distance = Some(0.5);
            m.attenuation_color = Some([0.9, 0.5, 0.3]);
        }
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        let mut opts = PathTraceOptions {
            width: 160,
            height: 120,
            samples: 64,
            denoise: false,
            seed: 9,
            device: crate::RenderDevice::Cpu,
            ..Default::default()
        };
        let (cpu, sc) = render_pathtrace_with_stats(&scene, &frame, &opts);
        opts.device = crate::RenderDevice::Gpu;
        let (gpu, sg) = render_pathtrace_with_stats(&scene, &frame, &opts);
        assert_eq!(sc.device, "cpu");
        assert!(matches!(sg.device, "metal" | "optix"), "GPU device {}", sg.device);
        let mse = cpu
            .rgba
            .iter()
            .zip(&gpu.rgba)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / cpu.rgba.len() as f64;
        let psnr = 10. * (255f64 * 255. / mse.max(1e-12)).log10();
        eprintln!("thickness {}/CPU PSNR {psnr:.2} dB", sg.device);
        assert!(psnr > 40., "thickness diverges: {psnr:.2} dB");
    }

    // A closed cube gives two oppositely oriented interfaces. A sheet
    // keeps the camera background through both. A solid with unit IOR
    // must attenuate the lighting environment exactly once, on entry.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_sheet_background_and_solid_entry() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let mut scene = build_rich_test_scene();
        scene.objects.retain(|id, _| id == "glass_sphere");
        let glass = scene.objects.get_mut("glass_sphere").unwrap();
        glass.transform = Transform::IDENTITY;
        glass.mesh_id = "cube".into();
        scene.cameras[0].position = [0., -3., 0.];
        scene.cameras[0].target = [0.; 3];
        scene.lights.clear();
        scene.environment.camera_background = Some([0.8, 0.4, 0.3]);
        scene.environment.strength = 0.;
        let g = scene.materials.get_mut("glass_mat").unwrap();
        g.alpha = 1.;
        g.ior = 1.;
        g.transmission = 1.;
        g.roughness = 0.;
        g.base_color = [0.5, 0.8, 1.];
        g.thickness = Some(0.);
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        let opts = PathTraceOptions {
            width: 64,
            height: 48,
            samples: 8,
            denoise: false,
            device: crate::RenderDevice::Gpu,
            ..Default::default()
        };
        let center = |scene: &Scene| {
            let hdr = crate::render_hdr(scene, &frame, &opts).unwrap();
            assert_eq!(hdr.stats.device, "metal");
            let i = 24 * 64 + 32;
            assert_eq!(hdr.raw[i], hdr.groups["world"][i]);
            hdr.raw[i]
        };
        let sheet = center(&scene);
        for (v, expected) in sheet.into_iter().zip([0.2, 0.256, 0.3]) {
            assert!((v - expected).abs() < 0.001, "sheet: {sheet:?}");
        }
        scene.environment.strength = 1.;
        scene.environment.camera_background = None;
        scene.materials.get_mut("glass_mat").unwrap().thickness = Some(0.5);
        let clear = center(&scene);
        let tint = [0.25, 0.5, 0.9];
        let g = scene.materials.get_mut("glass_mat").unwrap();
        g.attenuation_distance = Some(0.5);
        g.attenuation_color = Some(tint);
        let colored = center(&scene);
        for k in 0..3 {
            assert!(clear[k] > 0.01);
            assert!(
                (colored[k] / clear[k] - tint[k]).abs() < 0.001,
                "{colored:?} / {clear:?}"
            );
        }
        let mut prepared = crate::pathtracer::PreparedMetalStill::new(&scene, &frame, &opts, [0.; 2], 0., &[]).unwrap();
        let (prepared_image, stats) = prepared.render(opts.samples, opts.seed, false).unwrap();
        assert_eq!(stats.device, "metal");
        let reference = render_pathtrace(&scene, &frame, &opts);
        assert!(prepared_image.rgba == reference.rgba, "prepared glass changed");
        let mut anim = crate::pathtracer::AnimSequenceRenderer::new(&scene, &frame, 64, 48, 8, false, false);
        assert!(anim.stats.gpu_pipeline_slots > 0);
        let still = anim.render_frame(&scene, &frame, None, &[], 0);
        let offsets = BTreeMap::from([("glass_sphere".to_owned(), Vec3::new(0.25, 0., 0.))]);
        let shifted = evaluate_static(&scene, 1., &offsets);
        let moved = anim.render_frame(&scene, &shifted, None, &[], 1);
        assert!(still.rgba != moved.rgba, "glass stayed still on a geometry refit");
        assert_eq!(anim.stats.cpu_frames + anim.stats.single_frame_gpu_frames, 0);
        assert!(anim.stats.total_moved_tris > 0);
    }

    /// Adaptive sampling (crate::adaptive) on the NVIDIA wavefront against the CPU: same criterion, so nearly the
    /// same pixels stop; the images must still agree.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_cpu_adaptive() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0., &BTreeMap::new());
        crate::adaptive::TEST_THRESHOLD.with(|c| c.set(Some(0.05)));
        let mut opts = PathTraceOptions {
            width: 160,
            height: 120,
            samples: 160,
            denoise: false,
            seed: 9,
            device: crate::RenderDevice::Cpu,
            ..Default::default()
        };
        let (cpu, _) = render_pathtrace_with_stats(&scene, &frame, &opts);
        opts.device = crate::RenderDevice::Gpu;
        let (gpu, sg) = render_pathtrace_with_stats(&scene, &frame, &opts);
        crate::adaptive::TEST_THRESHOLD.with(|c| c.set(None));
        assert_eq!(sg.device, "optix");
        let mse = cpu
            .rgba
            .iter()
            .zip(&gpu.rgba)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / cpu.rgba.len() as f64;
        let psnr = 10. * (255f64 * 255. / mse.max(1e-12)).log10();
        eprintln!("adaptive optix/CPU PSNR {psnr:.2} dB");
        assert!(psnr > 40., "adaptive diverges: {psnr:.2} dB");
    }

    #[test]
    fn opaque_calibration_requires_motion_and_stable_topology() {
        use crate::video::can_probe_geometry;
        let mut scene = build_rich_test_scene();
        scene.objects.retain(|id, _| id == "gold_sphere" || id == "ground");
        for mat in scene.materials.values_mut() {
            mat.transmission = 0.;
        }
        let moving: Vec<_> = (0..4)
            .map(|i| {
                let offsets = BTreeMap::from([("gold_sphere".into(), Vec3::new(i as f64, 0., 0.))]);
                evaluate_static(&scene, i as f64, &offsets)
            })
            .collect();
        assert!(can_probe_geometry(&scene, &moving));
        assert!(!can_probe_geometry(&scene, &[]));
        assert!(!can_probe_geometry(&scene, &vec![moving[0].clone(); 4]));
        scene.objects.get_mut("gold_sphere").unwrap().rig_attach = Some(neoblender_ir::RigAttachment {
            rig_id: "rig".into(),
            bone_name: None,
        });
        assert!(!can_probe_geometry(&scene, &moving));
    }

    #[test]
    fn refractor_must_move_between_both_geometry_slots() {
        let mut scene = build_rich_test_scene();
        let frames = |name: &str, positions: &[f64]| {
            positions
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let offsets = BTreeMap::from([(name.to_owned(), Vec3::new(x, 0., 0.))]);
                    evaluate_static(&scene, i as f64, &offsets)
                })
                .collect::<Vec<_>>()
        };
        use crate::video::continuous_refraction;
        let mut moving = frames("glass_sphere", &[0., 0.1, 0.2, 0.3]);
        assert!(continuous_refraction(&scene, &moving));
        assert!(!continuous_refraction(&scene, &moving[..2]));
        assert!(!continuous_refraction(&scene, &frames("gold_sphere", &[0., 0.1, 0.2])));
        assert!(!continuous_refraction(
            &scene,
            &frames("glass_sphere", &[0., 0.1, 0., 0.1])
        ));
        assert!(!continuous_refraction(
            &scene,
            &frames("glass_sphere", &[0., 0.1, 0.1, 0.2])
        ));
        scene.objects.get_mut("glass_sphere").unwrap().visible = false;
        assert!(!continuous_refraction(&scene, &moving));
        scene.objects.get_mut("glass_sphere").unwrap().visible = true;
        moving[1].object_world.remove("glass_sphere");
        assert!(!continuous_refraction(&scene, &moving));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_guarded_glass_animation() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let mut scene = build_rich_test_scene();
        scene
            .objects
            .retain(|id, _| matches!(id.as_str(), "ground" | "glass_sphere"));
        scene.materials.insert("floor_mat".into(), Material::default());
        // Solid dielectric only. The glass preset also has alpha cutout, which
        // deliberately disables guarded sampling.
        scene.materials.get_mut("glass_mat").unwrap().alpha = 1.;
        scene.meshes.insert("sphere".into(), make_uv_sphere(0.09, 12, 16));
        scene.objects.get_mut("glass_sphere").unwrap().transform.translation = [0., 0., 1.];
        scene.cameras[0].position = [0., -5., 1.];
        scene.cameras[0].target = [0., 0., 1.];

        // Warm up, move twice by ~2 pixels, stop (static history writeback),
        // then sweep across ~25 pixels, forcing a full trace while still in view.
        let frames: Vec<_> = [0., 0.06, 0.12, 0.12, 0.9]
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                let offsets = BTreeMap::from([("glass_sphere".to_owned(), Vec3::new(x, 0., 0.))]);
                evaluate_static(&scene, i as f64, &offsets)
            })
            .collect();
        let (w, h, spp) = (128, 96, 16);
        let mut renderer = AnimSequenceRenderer::new_for_video(
            &scene,
            &frames[0],
            w,
            h,
            spp,
            true,
            true,
            false,
            true,
            RenderDevice::Gpu,
        );
        assert_eq!(renderer.stats.gpu_pipeline_slots, 1);
        for (i, frame) in frames.iter().enumerate() {
            let image = renderer.render_frame(&scene, frame, None, &[], i);
            assert_eq!((image.width, image.height), (w, h));
            let lit = image
                .rgba
                .chunks_exact(4)
                .filter(|p| p[..3].iter().any(|&v| v > 16))
                .count();
            assert!(lit > (w * h / 4) as usize, "dark Metal frame {i}");
            if i == 2 {
                assert_eq!(renderer.stats.moving_glass_adaptive_frames, 2);
                let cpu = render_pathtrace(
                    &scene,
                    frame,
                    &PathTraceOptions {
                        width: w,
                        height: h,
                        samples: spp,
                        seed: 76, // same four-frame seed cycle as the animation
                        denoise: false,
                        device: RenderDevice::Cpu,
                        ..PathTraceOptions::default()
                    },
                );
                // Compare display RGB without letting the constant alpha channel
                // hide a broken sample normalization or an empty refinement pass.
                let error: u64 = image
                    .rgba
                    .chunks_exact(4)
                    .zip(cpu.rgba.chunks_exact(4))
                    .flat_map(|(a, b)| (0..3).map(move |k| u64::from(a[k].abs_diff(b[k]))))
                    .sum();
                let mae = error as f64 / f64::from(w * h * 3);
                assert!(mae < 20., "guarded Metal vs. raw CPU RGB error {mae:.2}");
            }
        }
        assert_eq!(renderer.stats.moving_glass_adaptive_frames, 2);
        assert_eq!(renderer.stats.moving_glass_full_frames, 1);
        assert_eq!(renderer.stats.cpu_frames + renderer.stats.single_frame_gpu_frames, 0);
    }

    // Exercise real sample history (>=8 SPP), stale slots, A-B-A motion,
    // and the non-multiple-of-64 tail of the compact refinement grid.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_switching_slots_preserves_history() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        for glass in [false, true] {
            let mut scene = build_rich_test_scene();
            let name = if glass { "glass_sphere" } else { "gold_sphere" };
            scene.objects.retain(|id, _| id == "ground" || id == name);
            scene.materials.insert("floor_mat".into(), Material::default());
            if glass {
                scene.materials.get_mut("glass_mat").unwrap().alpha = 1.;
                scene.meshes.insert("sphere".into(), make_uv_sphere(0.09, 12, 16));
            } else {
                scene.materials.remove("glass_mat");
            }
            scene.objects.get_mut(name).unwrap().transform.translation = [0., 0., 1.];
            scene.cameras[0].position = [0., -5., 1.];
            scene.cameras[0].target = [0., 0., 1.];
            let frames: Vec<_> = [0., 0.03, 0., 0.06, 0.1, 0.13, 0.13, 0.1, 0.13, 0.16]
                .into_iter()
                .enumerate()
                .map(|(i, x)| {
                    evaluate_static(
                        &scene,
                        i as f64,
                        &BTreeMap::from([(name.to_owned(), Vec3::new(x, 0., 0.))]),
                    )
                })
                .collect();
            let make = |dual| {
                AnimSequenceRenderer::new_for_video(
                    &scene,
                    &frames[0],
                    131,
                    97,
                    16,
                    true,
                    true,
                    dual,
                    true,
                    RenderDevice::Gpu,
                )
            };
            let mut single = make(false);
            let reference: Vec<_> = frames
                .iter()
                .enumerate()
                .map(|(i, f)| single.render_frame(&scene, f, None, &[], i))
                .collect();
            let mut switching = make(true);
            assert_eq!(switching.stats.gpu_pipeline_slots, 2);
            let mut post = switching.take_postprocess();
            let mut queue = std::collections::VecDeque::new();
            let mut images = Vec::new();
            for (i, fr) in frames.iter().enumerate() {
                switching.set_interleaving(matches!(i, 1 | 2 | 6 | 7 | 8));
                queue.push_back(switching.trace_frame(&scene, fr, None, &[], i));
                if queue.len() == 2 {
                    images.push(post.finish(queue.pop_front().unwrap()).unwrap());
                }
            }
            for p in queue {
                images.push(post.finish(p).unwrap());
            }
            switching.sync_gpu_stats();
            assert_eq!(switching.stats.cpu_frames + switching.stats.single_frame_gpu_frames, 0);
            assert_eq!(switching.stats.moving_glass_adaptive_frames, if glass { 8 } else { 0 });
            assert_eq!(switching.stats.moving_glass_full_frames, 0);
            assert_eq!(reference.len(), images.len());
            for (i, (a, b)) in reference.iter().zip(&images).enumerate() {
                let mse = a
                    .rgba
                    .chunks_exact(4)
                    .zip(b.rgba.chunks_exact(4))
                    .flat_map(|(a, b)| (0..3).map(move |k| (f64::from(a[k]) - f64::from(b[k])).powi(2)))
                    .sum::<f64>()
                    / (131. * 97. * 3.);
                let psnr = 10. * (255.0f64.powi(2) / mse.max(1e-12)).log10();
                assert!(
                    psnr > 55.,
                    "slot switch disagrees with single slot at {i} (glass={glass}, {psnr} dB)"
                );
            }
        }
    }

    /// Two in-flight geometry/accumulation slots must not render an earlier
    /// mutable scene state into a later frame, nor change ordered history.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matches_cpu_batched_animation() {
        if crate::gpu_device_name().is_none() {
            return;
        }
        let scene = build_rich_test_scene();
        let frames: Vec<_> = (0..4)
            .map(|i| {
                let mut offsets = BTreeMap::new();
                offsets.insert("gold_sphere".into(), Vec3::new(i as f64 * 0.12, 0.0, 0.0));
                evaluate_static(&scene, i as f64, &offsets)
            })
            .collect();
        for zero_copy in [false, true] {
            let mut sync = crate::pathtracer::AnimSequenceRenderer::new_for_video(
                &scene,
                &frames[0],
                96,
                64,
                4,
                true,
                true,
                false,
                zero_copy,
                RenderDevice::Auto,
            );
            let expected: Vec<_> = frames
                .iter()
                .enumerate()
                .map(|(i, fr)| sync.render_frame(&scene, fr, None, &[], i))
                .collect();
            let mut batch = crate::pathtracer::AnimSequenceRenderer::new_for_video(
                &scene,
                &frames[0],
                96,
                64,
                4,
                true,
                true,
                true,
                zero_copy,
                RenderDevice::Auto,
            );
            assert_eq!(batch.stats.gpu_pipeline_slots, 2);
            let mut post = batch.take_postprocess();
            let mut pending = std::collections::VecDeque::new();
            let mut actual = Vec::new();
            for (i, fr) in frames.iter().enumerate() {
                pending.push_back(batch.trace_frame(&scene, fr, None, &[], i));
                if pending.len() >= 2 {
                    actual.push(post.finish(pending.pop_front().unwrap()).unwrap());
                }
            }
            while let Some(frame) = pending.pop_front() {
                actual.push(post.finish(frame).unwrap());
            }
            for (a, b) in actual.iter().zip(&expected) {
                let mse = a
                    .rgba
                    .iter()
                    .zip(&b.rgba)
                    .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
                    .sum::<f64>()
                    / a.rgba.len() as f64;
                let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10();
                assert!(
                    psnr > 55.0,
                    "batched animation changed frame (zero_copy={zero_copy}): {psnr:.1} dB"
                );
            }
        }
    }

    // Exercise the same camera and light transport at different dimensions
    // in one process. Returning A -> B -> A separates display history from
    // the scene snapshot resident in each of the two slots.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU"]
    fn core_animation_audit() {
        use crate::pathtracer::{AnimSequenceRenderer, PendingAnimFrame};
        use std::collections::VecDeque;
        let dest = std::env::var_os("NB_CORE_AUDIT_DIR").map(std::path::PathBuf::from);
        if let Some(dir) = &dest {
            std::fs::create_dir_all(dir).unwrap();
        }
        let scene = build_rich_test_scene();
        let motion = [0., 0.03, 0., 0.06, 0.1, 0.13, 0.13, 0.1, 0.13, 0.16, 0.06, 0.];
        for (case, w, h, spp, object) in [
            ("original", 96, 64, 4, "gold_sphere"),
            ("motion", 321, 181, 4, "gold_sphere"),
            ("history", 321, 181, 8, "gold_sphere"),
            ("glass", 321, 181, 16, "glass_sphere"),
            ("reuse", 96, 64, 4, "gold_sphere"),
        ] {
            let frames: Vec<_> = motion
                .into_iter()
                .enumerate()
                .map(|(i, x)| {
                    let x = if case == "original" || case == "reuse" {
                        (i % 4) as f64 * 0.12
                    } else {
                        x
                    };
                    evaluate_static(
                        &scene,
                        i as f64,
                        &BTreeMap::from([(object.to_owned(), Vec3::new(x, 0., 0.))]),
                    )
                })
                .collect();
            for direct in [false, true] {
                let run = |batch: bool| {
                    let mut renderer = AnimSequenceRenderer::new_for_video(
                        &scene,
                        &frames[0],
                        w,
                        h,
                        spp,
                        true,
                        true,
                        batch,
                        direct,
                        RenderDevice::Gpu,
                    );
                    assert_eq!(renderer.stats.gpu_pipeline_slots, if batch { 2 } else { 1 });
                    let mut post = renderer.take_postprocess();
                    let mut pending = VecDeque::new();
                    let mut images = Vec::new();
                    let start = Instant::now();
                    for (i, fr) in frames.iter().enumerate() {
                        let f = renderer.trace_frame(&scene, fr, None, &[], i);
                        assert!(matches!(f, PendingAnimFrame::GpuRgba(_)) == direct);
                        pending.push_back(f);
                        if !batch || pending.len() == 2 {
                            images.push(post.finish(pending.pop_front().unwrap()).unwrap());
                        }
                    }
                    for f in pending {
                        images.push(post.finish(f).unwrap());
                    }
                    let elapsed = start.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(renderer.stats.cpu_frames + renderer.stats.single_frame_gpu_frames, 0);
                    (images, elapsed)
                };
                let (reference, sync_ms) = run(false);
                let (paired, batch_ms) = run(true);
                let mut max = 0;
                let mut count = 0;
                let mut worst = 160.0f64;
                for (i, (a, b)) in reference.iter().zip(&paired).enumerate() {
                    assert_eq!(a.rgba.len(), b.rgba.len());
                    let mut sum = 0u64;
                    for (x, y) in a.rgba.iter().zip(&b.rgba) {
                        let d = x.abs_diff(*y);
                        max = max.max(d);
                        sum += d as u64 * d as u64;
                    }
                    if sum > 0 {
                        count += 1;
                    }
                    let psnr = -10. * (sum as f64 / (a.rgba.len() as f64 * 255. * 255.)).max(1e-16).log10();
                    worst = worst.min(psnr);
                    if let Some(dir) = &dest {
                        if (i == 7 && w == 321)
                            || (case == "glass" && i == 11)
                            || (case == "reuse" && i == 4)
                            || sum > 0
                        {
                            for (mode, image) in [("serial", a), ("batch", b)] {
                                image
                                    .save_png(&dir.join(format!("{case}_{direct}_{i}_{mode}.png")))
                                    .unwrap();
                            }
                        }
                    }
                    assert!(psnr > 55., "{case} frame {i} direct={direct} {psnr} dB");
                }
                println!(
                    "AUDIT,{case},{w},{h},{spp},{direct},{},{sync_ms:.3},{batch_ms:.3},{count},{max},{worst:.4}",
                    frames.len()
                );
            }
        }
    }

    #[test]
    fn test_pathtracer_and_denoiser() {
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());
        let opts = PathTraceOptions {
            width: 256,
            height: 256,
            samples: 24,
            max_bounces: 6,
            denoise: true,
            seed: 1337,
            ..PathTraceOptions::default()
        };

        let t0 = Instant::now();
        let img = render_pathtrace(&scene, &frame, &opts);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "PathTracer 256x256 @ 24 spp + 4-pass A-Trous denoiser: {:.2} ms",
            elapsed_ms
        );

        assert_eq!((img.width, img.height), (256, 256));
        let mut non_black = 0usize;
        let mut bright_pixels = 0usize;
        let mut min_lum = 255u32;
        let mut max_lum = 0u32;
        for px in img.rgba.chunks_exact(4) {
            assert_eq!(px[3], 255);
            let lum = (px[0] as u32 + px[1] as u32 + px[2] as u32) / 3;
            if lum > 5 {
                non_black += 1;
            }
            if lum > 150 {
                bright_pixels += 1;
            }
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
        }
        assert!(non_black > 256 * 256 / 2, "Too many black pixels: {}", non_black);
        assert!(
            bright_pixels > 100,
            "Missing bright lit/emissive highlights: {}",
            bright_pixels
        );
        assert!(
            max_lum > min_lum + 120,
            "Low lighting contrast: min={} max={}",
            min_lum,
            max_lum
        );

        // Also test thin-lens DoF path
        let mut dof_scene = scene.clone();
        dof_scene.cameras[0].dof_fstop = Some(2.0);
        dof_scene.cameras[0].dof_focus_dist = Some(4.8);
        let dof_opts = PathTraceOptions {
            width: 128,
            height: 128,
            samples: 8,
            max_bounces: 4,
            denoise: true,
            seed: 7,
            ..PathTraceOptions::default()
        };
        let dof_img = render_pathtrace(&dof_scene, &frame, &dof_opts);
        assert_eq!(dof_img.rgba.len(), 128 * 128 * 4);
    }

    #[test]
    fn test_blueprint_svg() {
        let scene = build_rich_test_scene();
        let frame = evaluate_static(&scene, 0.0, &BTreeMap::new());

        let t0 = Instant::now();
        let svg = render_blueprint_svg(&scene, &frame, 1200, 900);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Blueprint SVG 1200x900 render time: {:.2} ms (len={} bytes)",
            elapsed_ms,
            svg.len()
        );

        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("FRONT"));
        assert!(svg.contains("RIGHT"));
        assert!(svg.contains("TOP"));
        assert!(svg.contains("ISOMETRIC"));
        assert!(svg.contains("<line "));
        assert!(svg.contains("<path "));
        assert!(svg.contains("NEOBLENDER TECHNICAL BLUEPRINT"));
        assert!(svg.contains("OVERALL"));
    }

    #[test]
    fn test_video_mp4_and_gif() {
        let scene = build_rich_test_scene();
        let mut frames = Vec::new();
        for i in 0..6 {
            let t = i as f64 / 5.0;
            let mut offsets = BTreeMap::new();
            offsets.insert("gold_sphere".into(), Vec3::new(t * 0.8, 0.0, t * 0.4));
            frames.push(evaluate_static(&scene, i as f64, &offsets));
        }

        let tmp_mp4 = std::env::temp_dir().join("neoblender_render_test_out.mp4");
        let tmp_gif = std::env::temp_dir().join("neoblender_render_test_out.gif");

        render_video_mp4(&scene, &frames, 160, 120, VideoMode::Studio, &tmp_mp4)
            .expect("MP4 rendering should succeed with ffmpeg");
        let mp4_meta = std::fs::metadata(&tmp_mp4).expect("MP4 file should exist");
        assert!(mp4_meta.len() > 500, "MP4 too small: {}", mp4_meta.len());

        render_video_mp4(&scene, &frames, 160, 120, VideoMode::Studio, &tmp_gif)
            .expect("GIF rendering should succeed with ffmpeg");
        let gif_bytes = std::fs::read(&tmp_gif).expect("GIF file should exist");
        assert!(gif_bytes.starts_with(b"GIF89a"), "Invalid GIF header");

        let _ = std::fs::remove_file(&tmp_mp4);
        let _ = std::fs::remove_file(&tmp_gif);
    }
}
