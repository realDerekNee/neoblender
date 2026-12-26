//! CLI contract consumed by Agents: no stdout chatter, meaningful failures,
//! and actual artifact metadata rather than an optimistic success flag.
use serde_json::Value;
use std::{path::Path, process::Command};

const CLI: &str = env!("CARGO_BIN_EXE_neoblender");
fn run(args: &[&str], should_succeed: bool) -> Value {
    run_cli(&mut Command::new(CLI), args, should_succeed)
}
fn run_cli(cli: &mut Command, args: &[&str], should_succeed: bool) -> Value {
    let out = cli.args(args).output().expect("launch CLI");
    assert_eq!(
        out.status.success(),
        should_succeed,
        "{:?}: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|err| panic!("{err}: {}", String::from_utf8_lossy(&out.stdout)));
    assert_eq!(v["schema"], "neoblender-cli-v1");
    assert_eq!(v["ok"], should_succeed);
    v
}
#[cfg(target_os = "macos")]
#[test]
fn doctor_respects_process_metal_opt_out_even_during_warmup() {
    let mut cmd = Command::new(CLI);
    cmd.env("NEOBLENDER_DAEMON", "0")
        .env("NB_DISABLE_METAL", "1")
        .env("NB_OIDN_DEVICE", "metal");
    let result = run_cli(&mut cmd, &["doctor", "--warm", "--json"], true);
    let env = &result["environment"];
    assert_ne!(env["gpu"]["backend"], "metal");
    assert_ne!(env["denoisers"]["gpu"], "metal-nn");
    assert!(env["denoisers"]["oidn_cpu"].is_null() || env["denoisers"]["oidn_cpu"] == "cpu");
    assert!(env["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v.as_str().unwrap().contains("NB_DISABLE_METAL=1")));
}

#[test]
fn invalid_scene_indices_fail_before_summary_or_output() {
    let path = std::env::temp_dir().join(format!("nb-bad-indices-{}.json", std::process::id()));
    let mut scene = serde_json::to_value(neoblender_ir::Scene::new()).unwrap();
    scene["objects"]["box"] = serde_json::json!({
        "id":"box", "mesh_id":"panel", "material_id":"studio_clay",
        "transform":neoblender_ir::Transform::IDENTITY
    });
    for triangles in [vec![[0, 1, 3], [0, 1, 2]], vec![[0, 1, 3]]] {
        scene["meshes"]["panel"] = serde_json::json!({
            "positions":[[0,0,0],[1,0,0],[0,1,0]], "indices":triangles, "normals":[], "uvs":[]
        });
        std::fs::write(&path, serde_json::to_vec(&scene).unwrap()).unwrap();
        for command in ["render", "check"] {
            let result = run(&[command, path.to_str().unwrap(), "--json"], false);
            let error = result["error"]["message"].as_str().unwrap();
            assert!(
                error.contains("invalid mesh panel: face 0 references vertex 3, expected 0..3"),
                "{error}"
            );
            assert!(result["artifacts"].as_array().unwrap().is_empty());
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn invalid_arguments_are_actionable_and_machine_readable() {
    let issue = run(
        &[
            "eval",
            "-W",
            "65536",
            "-H",
            "65536",
            "--render",
            "invalid.png",
            "--json",
        ],
        false,
    );
    assert_eq!(issue["error"]["code"], "ARGUMENT");
    assert!(issue["error"]["message"].as_str().unwrap().contains("dimensions"));
    let issue = run(&["eval", "--sampls", "4", "--json"], false);
    assert_eq!(issue["error"]["code"], "ARGUMENT");
    assert!(issue["error"]["message"].as_str().unwrap().contains("--samples"));
    assert!(issue["error"]["hint"].as_str().unwrap().contains("--help"));
    assert!(run(&["eval", "--out", "--lint", "--json"], false)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("requires"));
    assert_eq!(
        run(&["eval", "--samples", "zero", "--json"], false)["error"]["code"],
        "ARGUMENT"
    );
    assert!(run(&["eval", "--help", "--json"], true)["help"]
        .as_str()
        .unwrap()
        .contains("--pathtrace"));
}
#[test]
fn dsl_errors_are_distinct_from_cli_flags() {
    let p = std::env::temp_dir().join(format!("nb-dsl-error-{}.nb", std::process::id()));
    for script in ["plate = boxx(1,1,1)", "plate = box("] {
        std::fs::write(&p, script).unwrap();
        let issue = run(&["eval", p.to_str().unwrap(), "--json"], false);
        assert_eq!(issue["error"]["code"], "DSL");
        assert!(issue["error"]["hint"].as_str().unwrap().contains("SKILL.md"));
    }
}
#[test]
fn portable_glb_bakes_are_validated_and_checked_on_disk() {
    let d = std::env::temp_dir().join(format!("nb-material-bake-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("model.nb");
    let dst = d.join("delivery.glb");
    let obj = d.join("model.obj");
    std::fs::write(&src, r#"a=cube(1)|mat("wood",tex="wood",bump=.25)"#).unwrap();
    std::fs::write(&dst, b"keep").unwrap();
    let (input, glb) = (src.to_str().unwrap(), dst.to_str().unwrap());
    for bad in ["0", "63", "2049", "64.2", "128px"] {
        let issue = run(&["eval", input, "--out", glb, "--bake-materials", bad, "--json"], false);
        assert_eq!(issue["error"]["code"], "ARGUMENT");
        assert_eq!(std::fs::read(&dst).unwrap(), b"keep");
    }
    let bad = run(
        &[
            "eval",
            input,
            "--bake-materials",
            "128",
            "--out",
            obj.to_str().unwrap(),
            "--json",
        ],
        false,
    );
    assert_eq!(bad["error"]["code"], "ARGUMENT");
    assert!(!obj.exists());
    let output = run(
        &["eval", input, "--bake-materials", "128", "--out", glb, "--json"],
        true,
    );
    let file = &output["artifacts"][0];
    assert_eq!(file["details"]["bake_materials"], 128);
    assert_eq!(file["readback"]["clean"], true, "{file}");
    let bytes = std::fs::read(&dst).unwrap();
    let gltf = neoblender_export::gltf_import::gltf_facts(&bytes, None).unwrap();
    assert_eq!(gltf.images.len(), 3);
    assert!(gltf.images.iter().all(|i| i.size == Some((128, 128))));
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn studio_samples_are_independent_and_validated_before_any_export() {
    let d = std::env::temp_dir().join(format!("nb-studio-samples-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("model.nb");
    let dst = d.join("camera.png");
    let sheet = d.join("sheet.png");
    std::fs::write(&src, "part=cube(1)").unwrap();
    std::fs::write(&dst, b"keep").unwrap();
    let file = src.to_str().unwrap();
    let png = dst.to_str().unwrap();
    for bad in ["0", "2", "4.2", "16px", "32"] {
        let issue = run(
            &["eval", file, "--render", png, "--studio-samples", bad, "--json"],
            false,
        );
        assert_eq!(issue["error"]["code"], "ARGUMENT");
        assert_eq!(std::fs::read(&dst).unwrap(), b"keep");
    }
    let issue = run(&["eval", file, "--studio-samples", "4", "--json"], false);
    assert!(issue["error"]["message"].as_str().unwrap().contains("--render"));
    let args = [
        "eval", file, "--render", png, "--view", "iso", "-W", "95", "-H", "63", "--json",
    ];
    let default = run(&args, true);
    assert_eq!(default["artifacts"][0]["details"]["studio_samples"], 1);
    let one = std::fs::read(&dst).unwrap();
    let mut options = args.to_vec();
    options.extend([
        "--studio-samples",
        "4",
        "--filmstrip",
        sheet.to_str().unwrap(),
        "-s",
        "5",
    ]);
    let four = run(&options, true);
    assert_ne!(std::fs::read(&dst).unwrap(), one);
    for i in 0..2 {
        assert_eq!(four["artifacts"][i]["details"]["studio_samples"], 4);
    }
    assert_eq!(four["artifacts"][1]["details"]["width"], 600);
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn json_reports_real_geometry_and_artifacts() {
    let d = std::env::temp_dir().join(format!("nb-agent-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("model.nb");
    let dst = d.join("model.glb");
    std::fs::write(
        &src,
        "plate = box(1.2,0.8,0.12) | cut(cyl(0.08,0.4), at=[(-0.3,0,0),(0.3,0,0)]) | bevel(0.01)\n",
    )
    .unwrap();
    let r = run(
        &[
            "eval",
            src.to_str().unwrap(),
            "--lint",
            "--out",
            dst.to_str().unwrap(),
            "--json",
        ],
        true,
    );
    assert_eq!(r["summary"]["objects"]["plate"]["wt"], true);
    assert!(r["lint"]["clean"].is_boolean());
    assert_eq!(r["lint"]["report"]["parts"][0]["stats"]["genus"], 2);
    let a = &r["artifacts"][0];
    assert_eq!(a["kind"], "glb");
    assert_eq!(a["bytes"].as_u64().unwrap(), std::fs::metadata(&dst).unwrap().len());
    assert!(Path::new(a["path"].as_str().unwrap()).is_file());
    let r = run(
        &[
            "eval",
            src.to_str().unwrap(),
            "--out",
            dst.to_str().unwrap(),
            "--out",
            d.join("bad.unsupported").to_str().unwrap(),
            "--json",
        ],
        false,
    );
    assert_eq!(r["artifacts"].as_array().unwrap().len(), 1);
    assert!(
        run(&["inspect", d.join("missing.blend").to_str().unwrap(), "--json"], false)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("does not exist")
    );
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn cpu_table_cache_follows_the_cli_math_library() {
    let dir = std::env::temp_dir().join(format!("nb-cache-math-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let root = dir.join("cache");
    let tables = root.join("tables");
    let profile = if cfg!(feature = "portable-math") {
        "libm"
    } else {
        "system"
    };
    let path = tables.join(format!(
        "{}-{}-{profile}-v1",
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
    let render = |preset: &str| {
        std::fs::write(
            dir.join("scene.nb"),
            format!("env(\"{preset}\")\np=sphere(.7,12,8) | mat(\"gold\")"),
        )
        .unwrap();
        let mut cmd = Command::new(CLI);
        cmd.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_CACHE_DIR", &root)
            .env("NB_DISABLE_METAL", "1")
            .env("NB_OIDN_DEVICE", "cpu");
        run_cli(
            &mut cmd,
            &[
                "eval",
                "scene.nb",
                "--pathtrace",
                "out.png",
                "-W",
                "44",
                "-H",
                "35",
                "-s",
                "2",
                "--no-denoise",
                "--device",
                "cpu",
                "--look",
                "standard",
                "--json",
            ],
            true,
        );
        std::fs::read(dir.join("out.png")).unwrap()
    };
    let dark = render("dark_studio");
    let names: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.iter().any(|f| f.starts_with("ggx_")), "{names:?}");
    let source = names.iter().find(|f| f.starts_with("env_DarkStudio_")).unwrap();
    // Seed a valid, checksummed world under the legacy flat name. A
    // misplaced read would light the softbox scene with the dark studio.
    let target = source.replace("DarkStudio", "StudioSoftbox");
    let flat = root.join(&target);
    std::fs::copy(path.join(source), &flat).unwrap();
    let soft = render("studio_softbox");
    assert!(path.join(&target).is_file());
    assert!(soft != dark);
    assert_eq!(render("studio_softbox"), soft);
    assert_eq!(std::fs::read_dir(&tables).unwrap().count(), 1);
    assert!(std::fs::read(&flat).unwrap() == std::fs::read(path.join(source)).unwrap());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_glass_samples_follow_the_capture_region_and_movie() {
    let dir = std::env::temp_dir().join(format!("nb-glass-samples-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("glass.nb"),
        r#"
timeline(fps=24,frames=2)
pane = sphere(.72, 16, 10) | mat("clear_glass", transmission=.98)
target = cube(.6) | move(.2, 1.1, 0) | mat("gold")
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=40)
anim(target,0..2,to_pos=(.7,1.1,0),ease="linear")
"#,
    )
    .unwrap();
    let run = |args: &[&str], success| {
        let mut cli = Command::new(CLI);
        cli.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_CACHE_DIR", &dir)
            .env("NB_DISABLE_METAL", "1")
            .env("NB_OIDN_DEVICE", "cpu");
        let mut all = vec![
            "eval",
            "glass.nb",
            "-W",
            "64",
            "-H",
            "48",
            "-s",
            "2",
            "--no-denoise",
            "--json",
        ];
        all.extend_from_slice(args);
        run_cli(&mut cli, &all, success)
    };
    let png = dir.join("still.png");
    std::fs::write(&png, b"keep").unwrap();
    for args in [
        vec!["--glass-samples", "1", "--pathtrace", "still.png"],
        vec!["--glass-samples", "7", "--pathtrace", "still.png", "--device", "gpu"],
        vec!["--glass-samples", "7", "--render", "still.png"],
        vec!["--glass-samples", "7", "--mp4", "unused.mp4"],
        vec!["--glass-samples", "7", "--pathtrace", "still.png", "--revert"],
    ] {
        let v = run(&args, false);
        assert_eq!(v["error"]["code"], "ARGUMENT", "{v}");
        assert_eq!(std::fs::read(&png).unwrap(), b"keep");
    }
    let full = run(&["--glass-samples", "7", "--pathtrace", "still.png"], true);
    let first = std::fs::read(&png).unwrap();
    let details = &full["artifacts"][0]["details"];
    assert_eq!(details["requested_glass_spp"], 7);
    assert_eq!(details["device"], "cpu");
    let bad = run(
        &[
            "--glass-samples",
            "9",
            "--pathtrace",
            "still.png",
            "--region",
            "12,14,16,18",
        ],
        false,
    );
    assert!(
        bad["error"]["message"].as_str().unwrap().contains("glass samples"),
        "{bad}"
    );
    assert_eq!(std::fs::read(&png).unwrap(), first);
    let region = run(
        &[
            "--glass-samples",
            "7",
            "--pathtrace",
            "still.png",
            "--region",
            "12,14,16,18",
        ],
        true,
    );
    assert_eq!(region["artifacts"][0]["details"]["requested_glass_spp"], 7);
    let mix = run(
        &[
            "--glass-samples",
            "7",
            "--lightmix",
            "studio.exr",
            "--pathtrace",
            "mix.png",
        ],
        true,
    );
    assert_eq!(mix["artifacts"][0]["details"]["requested_glass_spp"], 7);
    assert_eq!(std::fs::read(dir.join("mix.png")).unwrap(), first);
    let mut read = Command::new(CLI);
    read.current_dir(&dir)
        .env("NEOBLENDER_DAEMON", "0")
        .env("NB_CACHE_DIR", &dir)
        .env("NB_DISABLE_METAL", "1")
        .env("NB_OIDN_DEVICE", "cpu");
    let info = run_cli(
        &mut read,
        &["relight", "studio.exr", "--out", "reload.png", "--json"],
        true,
    );
    assert_eq!(info["capture"]["samples"], 2);
    assert_eq!(info["capture"]["glass_samples"], 7);
    assert_eq!(std::fs::read(dir.join("reload.png")).unwrap(), first);
    let movie = run(
        &[
            "--mp4",
            "cut.mp4",
            "--mp4-pathtrace",
            "--shutter",
            ".5",
            "--motion-steps",
            "2",
            "--glass-samples",
            "7",
        ],
        true,
    );
    let lights = run(&["--glass-samples", "7", "--lights", "sheet.png"], true);
    assert_eq!(lights["artifacts"][0]["details"]["requested_glass_spp"], 7);
    let report = &movie["artifacts"][0]["details"];
    assert_eq!(report["requested_glass_spp"], 7);
    assert_eq!(report["requested_spp"], 2);
    assert!(report["uniform_spp"].is_null());
    assert_eq!(report["cpu_frames"], 3);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_glass_samples_follow_both_three_movie_paths() {
    let dir = std::env::temp_dir().join(format!("nb-glass-three-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("view.cube"), format!("LUT_3D_SIZE 2\n{}", "1 0 0\n".repeat(8))).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(
            r#"p = sphere(.7,12,8) | mat("clear_glass",transmission=.98)
cam("c",pos=(0,-3,0),target=(0,0,0),lens=38)"#,
            true,
        )
        .unwrap();
    let s = &session.scene;
    let frame = |exposure| {
        serde_json::json!({
            "objects":s.objects,"cameras":s.cameras,"lights":s.lights,"environment":s.environment,
            "render":{"look":"agx","exposure":exposure}
        })
    };
    for exposure in [0., 0.5] {
        // A changing display grade forces the frame-by-frame capture path.
        let capture = serde_json::json!({
            "format":"neoblender-three-capture-v1","fps":30,"width":64,"height":48,
            "meshes":s.meshes,"materials":s.materials,"frames":[frame(0.),frame(exposure)]
        });
        std::fs::write(dir.join("clip.json"), capture.to_string()).unwrap();
        assert_gpu_movie_rejected(&dir, &["render", "clip.json"], None, NO_VIDEO_GPU);
        assert_still_preflight_rejected(&dir, &["render", "clip.json", "--mp4", "x.mp4"], true);
        for (budget, ok) in [("1", false), ("7", true)] {
            let path = dir.join("movie.mp4");
            std::fs::write(&path, b"keep").unwrap();
            let mut cli = Command::new(CLI);
            cli.current_dir(&dir)
                .env("NEOBLENDER_DAEMON", "0")
                .env("NB_CACHE_DIR", &dir)
                .env("NB_DISABLE_METAL", "1")
                .env("NB_OIDN_DEVICE", "cpu");
            let v = run_cli(
                &mut cli,
                &[
                    "render",
                    "clip.json",
                    "--mp4",
                    "movie.mp4",
                    "--seed",
                    "19",
                    "--agx-lut",
                    "view.cube",
                    "--look",
                    "agx",
                    "--glass-samples",
                    budget,
                    "--quality",
                    "draft",
                    "--no-denoise",
                    "--json",
                ],
                ok,
            );
            if !ok {
                assert_eq!(v["error"]["code"], "ARGUMENT", "{v}");
                assert_eq!(std::fs::read(&path).unwrap(), b"keep");
                continue;
            }
            let details = &v["artifacts"][0]["details"];
            assert_eq!(details["requested_glass_spp"], 7, "{v}");
            assert!(details["agx_profile"].as_str().unwrap().starts_with("cube-2-"));
            assert_eq!(details["seed"], 19);
            assert_eq!(
                details["requested_spp"],
                neoblender_render::quality_samples("draft").unwrap()
            );
            assert_eq!(details["frames"], 2);
        }
        for (flag, kind) in [
            ("--temporal-filter", "cpu-reproject"),
            ("--temporal-filter=centered", "cpu-centered"),
        ] {
            let mut cli = Command::new(CLI);
            cli.current_dir(&dir)
                .env("NEOBLENDER_DAEMON", "0")
                .env("NB_DEVICE", "cpu")
                .env("NB_DISABLE_METAL", "1")
                .env("NB_DENOISER", "atrous");
            let saved = std::fs::read(dir.join("movie.mp4")).unwrap();
            let filtered = run_cli(
                &mut cli,
                &[
                    "render",
                    "clip.json",
                    "--mp4",
                    "movie.mp4",
                    flag,
                    "--device",
                    "cpu",
                    "-s",
                    "2",
                    "--json",
                ],
                exposure == 0.,
            );
            if exposure == 0. {
                assert_eq!(filtered["artifacts"][0]["details"]["temporal_filter"], kind);
            } else {
                assert!(filtered["error"]["message"].as_str().unwrap().contains("rigid"));
                assert_eq!(saved, std::fs::read(dir.join("movie.mp4")).unwrap());
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

const NO_VIDEO_GPU: &str = "no GPU backend available for path-traced video";

#[test]
fn cuda_visibility_checks_precede_still_and_movie_exports() {
    let dir = std::env::temp_dir().join(format!("nb-cuda-visibility-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let command = || {
        let mut cli = Command::new(CLI);
        cli.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_DISABLE_METAL", "1")
            .env("CUDA_VISIBLE_DEVICES", "-1")
            .env("NB_CACHE_DIR", dir.join("cache"))
            .env_remove("NB_DEVICE")
            .env_remove("HB_DEVICE");
        cli
    };
    // No physical GPU. A CUDA stub that acknowledges initialization must
    // reject the scene itself. Ordinary builds must keep the no-device error.
    let doctor = run_cli(&mut command(), &["doctor", "--json"], true);
    let cuda = doctor["environment"]["gpu"]["backend"] == "optix";
    for mask in [
        r#"ray_visibility("cover",camera=false)"#,
        r#"ray_visibility("cover",shadow=false)"#,
        r#"ray_visibility("key",glossy=false)"#,
    ] {
        let script = format!(
            r#"timeline(fps=24,frames=2)
cover=box(1,1,1)
light_area("key",pos=(0,-3,3),target=(0,0,0),size=(1,1),energy=50)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
{mask}
"#
        );
        std::fs::write(dir.join("scene.nb"), script).unwrap();
        for movie in [false, true] {
            let mut cli = command();
            cli.args(["eval", "scene.nb", "--out", "kept.glb", "--device", "gpu"])
                .args(["-s", "2", "-W", "32", "-H", "24", "--no-denoise"]);
            let missing = if movie {
                cli.args([
                    "--mp4-pathtrace",
                    "--mp4",
                    "x.gif",
                    "--mp4-range",
                    "0:0",
                    "--shutter",
                    "0.5",
                ]);
                NO_VIDEO_GPU
            } else {
                cli.args(["--pathtrace", "x.png"]);
                "no GPU backend available for path-traced still"
            };
            let files = ["kept.glb", "x.png", "x.gif"];
            for name in files {
                std::fs::write(dir.join(name), name.as_bytes()).unwrap();
            }
            let result = run_cli(&mut cli, &["--json"], false);
            let expected = if cuda {
                "CUDA does not support ray_visibility"
            } else {
                missing
            };
            assert!(
                result["error"]["message"].as_str().unwrap().contains(expected),
                "{result}"
            );
            assert_eq!(result["artifacts"], serde_json::json!([]), "{result}");
            for name in files {
                assert_eq!(std::fs::read(dir.join(name)).unwrap(), name.as_bytes(), "{result}");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn assert_still_preflight_rejected(dir: &Path, args: &[&str], chroma_region: bool) {
    let files = [
        "kept.glb",
        "scene.json",
        "x.png",
        "x.png.region-prev.png",
        "x.mp4",
        "x.exr",
    ];
    for file in files {
        std::fs::write(dir.join(file), file.as_bytes()).unwrap();
    }
    let mut cli = Command::new(CLI);
    cli.current_dir(dir)
        .env("NEOBLENDER_DAEMON", "0")
        .env("NB_DISABLE_METAL", "1")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env("NB_CACHE_DIR", dir.join("cache"))
        .env("NB_STILL_GUIDED_CHROMA", if chroma_region { "1" } else { "0" })
        .args(args)
        .args(["--out", "kept.glb", "--device", "gpu", "-W", "32", "-H", "24"]);
    if !args.contains(&"--lightmix") && !args.contains(&"--lights") {
        cli.args(["--pathtrace", "x.png"]);
    }
    let expected = if chroma_region {
        cli.args(["--region", "4,4,8,8"]);
        "NB_STILL_GUIDED_CHROMA=1 requires a full frame"
    } else {
        "no GPU backend available for path-traced still"
    };
    let result = run_cli(&mut cli, &["--json"], false);
    assert!(
        result["error"]["message"].as_str().unwrap().contains(expected),
        "{result}"
    );
    assert_eq!(result["artifacts"], serde_json::json!([]), "{result}");
    for file in files {
        assert_eq!(
            std::fs::read(dir.join(file)).unwrap(),
            file.as_bytes(),
            "{file}: {result}"
        );
    }
}

#[test]
fn still_preflight_preserves_companion_exports_and_region_backup() {
    let dir = std::env::temp_dir().join(format!("nb-still-preflight-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("scene.nb"), "part=cube(1)\n").unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/05_bpy_compat.py");
    let bpy = [
        "bpy",
        src.to_str().unwrap(),
        "--native-only",
        "--ir",
        "scene.json",
        "--seed",
        "3",
    ];
    assert_still_preflight_rejected(&dir, &["eval", "scene.nb"], false);
    assert_still_preflight_rejected(&dir, &["eval", "scene.nb", "--lightmix", "x.exr"], false);
    assert_still_preflight_rejected(&dir, &["eval", "scene.nb", "--lights", "x.png"], false);
    for chroma_region in [false, true] {
        assert_still_preflight_rejected(&dir, &["eval", "scene.nb", "--seed", "3"], chroma_region);
        assert_still_preflight_rejected(&dir, &bpy, chroma_region);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn assert_gpu_movie_rejected(dir: &Path, args: &[&str], history: Option<(&str, &str)>, expected: &str) {
    let glb = dir.join("kept.glb");
    let movie = dir.join("x.mp4");
    std::fs::write(&glb, b"keep mesh").unwrap();
    std::fs::write(&movie, b"keep movie").unwrap();
    let mut cli = Command::new(CLI);
    cli.current_dir(dir)
        .env("NEOBLENDER_DAEMON", "0")
        .env("NB_DISABLE_METAL", "1")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env("NB_CACHE_DIR", dir.join("cache"));
    for key in [
        "DEVICE",
        "VIDEO_DENOISE",
        "ANIM_TRANSPORT",
        "ANIM_SHOT",
        "ANIM_STABLE_SPP",
        "MP4_FRAME_RANGE",
    ] {
        cli.env_remove(format!("NB_{key}")).env_remove(format!("HB_{key}"));
    }
    if let Some((key, value)) = history {
        cli.env(key, value);
    }
    cli.args(args).args([
        "--out",
        "kept.glb",
        "--mp4",
        "x.mp4",
        "--mp4-pathtrace",
        "--device",
        "gpu",
        "-W",
        "32",
        "-H",
        "24",
    ]);
    let result = run_cli(&mut cli, &["--json"], false);
    assert_eq!(std::fs::read(glb).unwrap(), b"keep mesh", "{result}");
    assert_eq!(std::fs::read(movie).unwrap(), b"keep movie", "{result}");
    assert_eq!(result["artifacts"], serde_json::json!([]), "{result}");
    assert!(
        result["error"]["message"].as_str().unwrap().contains(expected),
        "{result}"
    );
}

#[test]
fn gpu_movie_checks_the_selected_sampler_before_exporting() {
    let dir = std::env::temp_dir().join(format!("nb-gpu-movie-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("scene.nb"), "timeline(fps=24,frames=2)\npart=cube(1)\n").unwrap();
    let seeded = ["eval", "scene.nb", "-s", "2", "--seed", "3"];
    for history in [
        ("NB_VIDEO_DENOISE", "temporal"),
        ("NB_ANIM_TRANSPORT", "1"),
        ("NB_ANIM_SHOT", "1"),
        ("NB_ANIM_STABLE_SPP", "1"),
    ] {
        // The incompatible seed must be reported even on machines without a GPU.
        assert_gpu_movie_rejected(&dir, &seeded, Some(history), "--seed requires the native video sampler");
    }
    assert_gpu_movie_rejected(&dir, &seeded, None, NO_VIDEO_GPU);
    assert_gpu_movie_rejected(&dir, &["eval", "scene.nb", "-s", "2"], None, NO_VIDEO_GPU);
    assert_gpu_movie_rejected(&dir, &["eval", "scene.nb"], None, NO_VIDEO_GPU);
    // Scene incompatibility must be reported even on a host without a GPU.
    std::fs::write(
        dir.join("scene.nb"),
        "timeline(fps=24,frames=2)\npart=cube(1)\nshot(\"hero_dark\",subject=part,bloom=.2)\n",
    )
    .unwrap();
    for args in [&seeded[..], &["eval", "scene.nb"]] {
        assert_gpu_movie_rejected(&dir, args, None, "GPU animation does not support bloom");
    }
    std::fs::write(
        dir.join("scene.nb"),
        "timeline(fps=24,frames=2)\npart=cube(1)\ncam(\"hero\",pos=(0,-5,0),target=(0,0,0),lens=24)\nanim_cam(\"hero\",0..0.5,lens=(24,96),ease=\"step\")\n",
    )
    .unwrap();
    for (spp, error) in [("1", "cannot align camera cuts"), ("16", NO_VIDEO_GPU)] {
        let args = [
            "eval",
            "scene.nb",
            "--shutter",
            "1",
            "--motion-steps",
            "1",
            "-s",
            spp,
            "--mp4-range",
            "0:0",
        ];
        assert_gpu_movie_rejected(&dir, &args, None, error);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bpy_ir_waits_for_gpu_movie_preflight() {
    let dir = std::env::temp_dir().join(format!("nb-bpy-gpu-movie-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/05_bpy_compat.py");
    let args = ["bpy", src.to_str().unwrap(), "--native-only", "--ir", "scene.json"];
    let ir = dir.join("scene.json");
    std::fs::write(&ir, b"keep ir").unwrap();
    assert_gpu_movie_rejected(&dir, &args, None, NO_VIDEO_GPU);
    assert_eq!(std::fs::read(&ir).unwrap(), b"keep ir");

    let mut cli = Command::new(CLI);
    cli.current_dir(&dir).env("NEOBLENDER_DAEMON", "0").args(args);
    let result = run_cli(&mut cli, &["--json"], true);
    assert_eq!(result["artifacts"][0]["kind"], "ir", "{result}");
    let scene: neoblender_ir::Scene = serde_json::from_slice(&std::fs::read(ir).unwrap()).unwrap();
    assert_eq!(scene.objects.len(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn three_zoom_preserves_rigid_exports_and_checks_motion_before_writing() {
    let dir = std::env::temp_dir().join(format!("nb-three-zoom-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(
            r#"p = cube(1)
cam("c",pos=(0,-3,0),target=(0,0,0),lens=38,dof_focus=3,dof_fstop=2)"#,
            true,
        )
        .unwrap();
    let s = &session.scene;
    let frame = |lens, focus, stop| {
        let mut camera = s.cameras[0].clone();
        camera.lens_mm = lens;
        camera.dof_focus_dist = Some(focus);
        camera.dof_fstop = Some(stop);
        serde_json::json!({
            "objects":s.objects,"cameras":[camera],"lights":s.lights,"environment":s.environment,
            "render":{"look":"agx","exposure":0.}
        })
    };
    let mut capture = serde_json::json!({
        "format":"neoblender-three-capture-v1","fps":24,"width":80,"height":48,
        "meshes":s.meshes,"materials":s.materials,"frames":[frame(38.,3.,2.),frame(56.,4.,4.)]
    });
    let path = dir.join("clip.json");
    std::fs::write(&path, capture.to_string()).unwrap();
    let run = |args: &[&str], success| {
        let mut cli = Command::new(CLI);
        cli.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_DEVICE", "cpu")
            .env("NB_DISABLE_METAL", "1")
            .env("NB_DENOISER", "atrous")
            .args(["render", "clip.json", "--json", "--device", "cpu", "-s", "2"]);
        run_cli(&mut cli, args, success)
    };
    run(&["--out", "shot.glb", "--out", "shot.usda", "--frame", "1"], true);
    let glb = std::fs::read(dir.join("shot.glb")).unwrap();
    let size = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&glb[20..20 + size]).unwrap();
    assert!(header.contains("/cameras/0/perspective/yfov"));
    let usd = std::fs::read_to_string(dir.join("shot.usda")).unwrap();
    for prop in ["focalLength", "focusDistance", "fStop"] {
        assert!(usd.contains(&format!("{prop}.timeSamples")));
    }
    // A movie, two timeline exports and a selected-frame preview all share
    // the asset pool. Running them together must not change any of them.
    let verify_outputs = |animated: bool| {
        run(&["--frame", "1", "--render", "only.png", "--view", "camera"], true);
        run(&["--frame", "1", "--out", "only.glb", "--out", "only.usda"], true);
        run(&["--mp4", "only.mp4", "--no-denoise", "--seed", "73"], true);
        run(
            &[
                "--mp4",
                "all.mp4",
                "--no-denoise",
                "--seed",
                "73",
                "--frame",
                "1",
                "--out",
                "all.glb",
                "--out",
                "all.usda",
                "--render",
                "all.png",
                "--view",
                "camera",
            ],
            true,
        );
        for ext in ["png", "glb", "usda"] {
            assert_eq!(
                std::fs::read(dir.join(format!("all.{ext}"))).unwrap(),
                std::fs::read(dir.join(format!("only.{ext}"))).unwrap(),
                "{ext} changed when sharing assets"
            );
        }
        let usd = std::fs::read_to_string(dir.join("all.usda")).unwrap();
        assert_eq!(usd.contains("focalLength.timeSamples"), animated);
        assert_eq!(
            decode_rgb_movie(&dir.join("all.mp4")),
            decode_rgb_movie(&dir.join("only.mp4"))
        );
    };
    verify_outputs(true);
    // A standalone contact sheet covers the same animation as one bundled
    // with an export, even when a particular still was also selected.
    let verify_sheet = |sampled| {
        let pixels = |path: &str| {
            let mut reader = png::Decoder::new(std::fs::File::open(dir.join(path)).unwrap())
                .read_info()
                .unwrap();
            let mut bytes = vec![0; reader.output_buffer_size()];
            let info = reader.next_frame(&mut bytes).unwrap();
            assert_eq!(info.color_type, png::ColorType::Rgba);
            (bytes, info.width as usize)
        };
        let crop = |path: &str, column: usize, row: usize| {
            let (data, width) = pixels(path);
            let mut region = Vec::new();
            for y in 32..109 {
                let offset = ((row * 150 + y) * width + column * 200 + 50) * 4;
                region.extend_from_slice(&data[offset..offset + 400]);
            }
            region
        };
        for (f, path) in [("0", "first.png"), ("1", "last.png")] {
            run(
                &[
                    "--frame",
                    f,
                    "--render",
                    path,
                    "--view",
                    "camera",
                    "-W",
                    "200",
                    "-H",
                    "150",
                    "--studio-samples",
                    "4",
                ],
                true,
            );
        }
        run(&["--filmstrip", "sheet.png", "--studio-samples", "4"], true);
        run(
            &[
                "--frame",
                "1",
                "--render",
                "single.png",
                "--view",
                "camera",
                "-W",
                "200",
                "-H",
                "150",
                "--filmstrip",
                "combo.png",
                "--studio-samples",
                "4",
                "--out",
                "bundle.glb",
                "--mp4",
                "clip.mp4",
                "--mp4-range",
                "0:0",
                "--no-denoise",
            ],
            true,
        );
        let first = crop("first.png", 0, 0);
        let last = crop("last.png", 0, 0);
        assert_ne!(first, last);
        assert_eq!(crop("sheet.png", 0, 0), first);
        assert_eq!(crop("sheet.png", 2, 2), last);
        if sampled {
            for slot in 0..9 {
                let reference = if slot < 4 { &first } else { &last };
                assert_eq!(&crop("sheet.png", slot % 3, slot / 3), reference);
            }
        }
        assert_eq!(
            std::fs::read(dir.join("combo.png")).unwrap(),
            std::fs::read(dir.join("sheet.png")).unwrap()
        );
        assert_eq!(
            std::fs::read(dir.join("single.png")).unwrap(),
            std::fs::read(dir.join("last.png")).unwrap()
        );
    };
    verify_sheet(false);
    let filtered = run(&["--mp4", "out.mp4", "--temporal-filter"], true);
    assert_eq!(filtered["artifacts"][0]["details"]["temporal_filter"], "cpu-reproject");
    let dest = dir.join("out.mp4");
    let original = std::fs::read(&dest).unwrap();
    for args in [
        vec!["--mp4", "out.mp4", "--temporal-filter", "--shutter", ".5"],
        vec!["--mp4", "out.mp4", "--motion-steps", "0"],
        vec!["--mp4", "out.mp4", "--shutter"],
    ] {
        run(&args, false);
        assert_eq!(std::fs::read(&dest).unwrap(), original);
    }
    capture["frames"][1]["cameras"][0]["dof_fstop"] = Value::Null;
    std::fs::write(path, capture.to_string()).unwrap();
    verify_outputs(false);
    // Sampled geometry can refer to an asset missing from the selected pose.
    let id = s.objects.keys().next().unwrap();
    let mesh = capture["meshes"][&s.objects[id].mesh_id].take();
    capture["meshes"].as_object_mut().unwrap().clear();
    let mut wider = mesh.clone();
    for vertex in wider["positions"].as_array_mut().unwrap() {
        vertex[0] = Value::from(vertex[0].as_f64().unwrap() * 1.35);
    }
    capture["meshes"]["early"] = wider;
    capture["meshes"]["late"] = mesh;
    capture["frames"][0]["objects"][id]["mesh_id"] = Value::from("early");
    capture["frames"][1]["objects"][id]["mesh_id"] = Value::from("late");
    std::fs::write(dir.join("clip.json"), capture.to_string()).unwrap();
    verify_sheet(true);
    let invalid = run(&["--mp4", "out.mp4", "--shutter", ".5"], false);
    assert!(invalid["error"]["message"].as_str().unwrap().contains("rigid"));
    assert_eq!(std::fs::read(dest).unwrap(), original);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn video_timings_cover_studio_and_explicit_cpu() {
    let dir = std::env::temp_dir().join(format!("nb-video-timing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("shot.nb");
    std::fs::write(&src, "timeline(fps=24,frames=2)\npart = cube(1)\n").unwrap();
    for trace in [false, true] {
        let dst = dir.join(if trace { "cpu.mp4" } else { "studio.mp4" });
        let mut args = vec![
            "eval",
            src.to_str().unwrap(),
            "--mp4",
            dst.to_str().unwrap(),
            "--device",
            "cpu",
            "-W",
            "64",
            "-H",
            "48",
            "-s",
            "1",
            "--json",
        ];
        if trace {
            args.extend(["--mp4-pathtrace", "--no-denoise"]);
        }
        let mut cli = Command::new(CLI);
        cli.env("NEOBLENDER_DAEMON", "0").env("NB_DEVICE", "gpu");
        let r = run_cli(&mut cli, &args, true);
        let d = &r["artifacts"][0]["details"];
        let t = &d["timing"];
        assert_eq!(d["frames"], 3);
        assert_eq!(d["cpu_frames"], 3);
        if trace {
            assert!(d["studio_rasterized_frames"].is_null());
        } else {
            assert_eq!(d["static_reuse_frames"], 2);
            assert_eq!(d["studio_rasterized_frames"], 1);
        }
        assert_eq!(d["gpu"], false);
        assert_eq!(d["gpu_pipeline_slots"], 0);
        assert_eq!(d["requested_spp"].as_u64(), trace.then_some(1));
        assert_eq!(d["ms"], t["wall_ms"]);
        assert!(t["trace_gpu_ms"].is_null());
        assert!(t["slot_wait_ms"].is_null());
        assert!(t["render_cpu_ms"].as_f64().unwrap() > 0.0);
        assert!(t["ffmpeg_pipe_ms"].as_f64().unwrap() >= 0.0);
        assert!(t["ffmpeg_flush_ms"].as_f64().unwrap() > 0.0);
        assert!(std::fs::metadata(&dst).unwrap().len() > 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
fn decode_rgb_movie(dst: &Path) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-threads", "1", "-hwaccel", "none", "-i"])
        .arg(dst)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

#[test]
fn sampled_camera_batches_match_independent_stills_across_scene_changes() {
    let dir = std::env::temp_dir().join(format!("nb-sampled-views-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(
            r#"
part = cube(1) | mat("gold")
other = box(.8,.6,1.1) | mat("matte_black") | move(1.1,0,0)
bulb = cube(.2) | mat("emissive_cyan", emission_strength=1) | move(-1,0,.5)
light_area("key",pos=(2,-4,5),energy=400)
cam("c",pos=(0,-4,1),target=(0,0,0),lens=38)
"#,
            true,
        )
        .unwrap();
    let s = &session.scene;
    let mut frames = Vec::new();
    for i in 0..12 {
        // Hold the entire stage and camera from frame 7, changing only lamps.
        let pose = i.min(7) as f64;
        let mut camera = s.cameras[0].clone();
        camera.up[0] += 0.12 * pose;
        camera.lens_mm += 2. * pose;
        let mut objects = s.objects.clone();
        let mut lights = s.lights.clone();
        let mut environment = s.environment.clone();
        if i == 3 {
            objects.get_mut("part").unwrap().material_id = s.objects["other"].material_id.clone();
            objects.get_mut("bulb").unwrap().material_id = s.objects["other"].material_id.clone();
        }
        if i == 4 {
            objects.remove("other");
            objects.get_mut("part").unwrap().transform.translation[0] += 0.5;
        }
        match i {
            5 | 9 => lights.clear(),
            6 => environment.strength = 0.,
            8 => lights[0].energy = 0.,
            10 => {
                lights[0].kind = neoblender_ir::LightKind::Point {
                    position: [-1., -2., 1.],
                    radius: 0.1,
                };
                lights[0].color = [0.1, 1., 0.3];
            }
            _ => {}
        }
        frames.push(serde_json::json!({
            "objects":objects,"cameras":[camera],"lights":lights,"environment":environment,
            "render":{"look":if i==2 {"standard"} else {"agx"}, "exposure":pose * 0.07}
        }));
    }
    let count = frames.len();
    let capture = serde_json::json!({
        "format":"neoblender-three-capture-v1","fps":24,"width":48,"height":32,
        "meshes":s.meshes,"materials":s.materials,"frames":frames
    });
    std::fs::write(dir.join("clip.json"), capture.to_string()).unwrap();
    let run = |args: &[&str]| {
        let mut cli = Command::new(CLI);
        cli.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_CACHE_DIR", &dir)
            .env("NB_DISABLE_METAL", "1")
            .env("NB_VIDEO_RGB", "1")
            .args([
                "render",
                "clip.json",
                "--device",
                "cpu",
                "-s",
                "2",
                "--seed",
                "73",
                "--no-denoise",
                "--json",
            ]);
        run_cli(&mut cli, args, true)
    };
    run(&[
        "--mp4",
        "clip.mp4",
        "--mp4-range",
        &format!("1:{}", count - 1),
        "--frame",
        "0",
        "--pathtrace",
        "picked.png",
    ]);
    let movie = decode_rgb_movie(&dir.join("clip.mp4"));
    let mut expected = Vec::new();
    for i in 0..count {
        run(&["--pathtrace", "still.png", "--frame", &i.to_string()]);
        let png = std::fs::read(dir.join("still.png")).unwrap();
        if i == 0 {
            assert_eq!(std::fs::read(dir.join("picked.png")).unwrap(), png);
        } else {
            let image = neoblender_render::decode_reference(&png).unwrap();
            for pixel in image.rgba.chunks_exact(4) {
                expected.extend_from_slice(&pixel[..3]);
            }
        }
    }
    assert_eq!(movie.len(), (count - 1) * 48 * 32 * 3);
    assert_eq!(movie.len(), expected.len());
    for (i, (got, want)) in movie
        .chunks_exact(48 * 32 * 3)
        .zip(expected.chunks_exact(48 * 32 * 3))
        .enumerate()
    {
        assert!(got == want, "sampled RGB frame {} differed from its still", i + 1);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn absolute_cpu_movie_ranges_match_full_render_and_preflight_companion_files() {
    let dir = std::env::temp_dir().join(format!("nb-absolute-window-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("cut.nb");
    let dst = dir.join("shot.mp4");
    let still = dir.join("keep.png");
    std::fs::write(
        &src,
        r#"timeline(start=120,end=132,fps=24)
part=cube(.43)|move(-.5,0,0)|mat("gold")
cam("a",pos=(.6,-3,1),target=(0,0,0),lens=44)
anim(part,124..132,to_pos=(.6,0,.15),ease="linear")
look(grain=.14)"#,
    )
    .unwrap();
    let invoke = |range: Option<&str>, temporal: bool, ok: bool| {
        let mut cli = Command::new(CLI);
        cli.env("NEOBLENDER_DAEMON", "0")
            .env("NB_VIDEO_RGB", "1")
            .env_remove("NB_MP4_FRAME_RANGE")
            .env_remove("HB_MP4_FRAME_RANGE");
        let mut args = vec![
            "eval",
            src.to_str().unwrap(),
            "--device",
            "cpu",
            "--mp4",
            dst.to_str().unwrap(),
            "--mp4-pathtrace",
            "--no-denoise",
            "--shutter",
            ".75",
            "-W",
            "64",
            "-H",
            "40",
            "-s",
            "3",
            "--json",
        ];
        if let Some(spec) = range {
            args.extend(["--mp4-range", spec]);
            cli.env("NB_MP4_FRAME_RANGE", "0:0");
        }
        if !temporal {
            args.push("--no-temporal");
        }
        if !ok {
            args.extend(["--render", still.to_str().unwrap()]);
        }
        run_cli(&mut cli, &args, ok)
    };
    for temporal in [true, false] {
        invoke(None, temporal, true);
        let full = decode_rgb_movie(&dst);
        let stride = 64 * 40 * 3;
        assert_eq!(full.len(), 13 * stride);
        let clip = invoke(Some("123:130"), temporal, true);
        let details = &clip["artifacts"][0]["details"];
        assert_eq!(details["frame_range"], serde_json::json!([123, 130]));
        assert_eq!(details["frames"], 8);
        assert_eq!(decode_rgb_movie(&dst), &full[3 * stride..11 * stride]);
    }
    let saved = std::fs::read(&dst).unwrap();
    std::fs::write(&still, b"keep still").unwrap();
    for spec in ["0:1", "132:120", "120:133", "120.5:122", "124", "120:121:122"] {
        let d = invoke(Some(spec), true, false);
        assert!(d["error"]["message"].as_str().unwrap().contains("--mp4-range"));
        assert_eq!(std::fs::read(&dst).unwrap(), saved);
        assert_eq!(std::fs::read(&still).unwrap(), b"keep still");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_seed_matches_static_video_stills_regions_and_lightmix() {
    let dir = std::env::temp_dir().join(format!("nb-video-seed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.nb"),
        "timeline(fps=24,frames=8)\npart=sphere(.7,12,8) | mat(\"clear_glass\")\n",
    )
    .unwrap();
    let run = |args: &[&str], reuse: bool, ok: bool| {
        let mut cmd = Command::new(CLI);
        cmd.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_DISABLE_METAL", "1")
            .env("NB_CACHE_DIR", dir.join("cache"))
            .env("NB_DEVICE", "cpu")
            .env("NB_VIDEO_DENOISE", "off")
            .env("NB_VIDEO_RGB", "1")
            .env_remove("NB_DUMP_AOV")
            .env_remove("HB_DUMP_AOV")
            .env("NB_ANIM_STATIC_REUSE", if reuse { "1" } else { "0" });
        run_cli(&mut cmd, &[args, &["--json"]].concat(), ok)
    };
    let eval = |extra: &[&str], reuse, ok| {
        run(
            &[
                &["eval", "scene.nb", "-s", "2", "--no-denoise", "-W", "64", "-H", "40"][..],
                extra,
            ]
            .concat(),
            reuse,
            ok,
        )
    };
    let movie = [
        "--mp4",
        "hold.mp4",
        "--mp4-pathtrace",
        "--glass-samples",
        "5",
        "--seed",
        "0",
    ];
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let result = eval(&[&movie[..], &["--pt", "still.png"]].concat(), true, true);
    let details = &result["artifacts"][1]["details"];
    assert_eq!(details["cpu_traced_frames"], 1, "{result}");
    assert_eq!(details["static_reuse_frames"], 8);
    assert_eq!(details["seed"], 0);
    assert_eq!(result["artifacts"][0]["details"]["seed"], 0);
    let still = read("still.png");
    let rgb: Vec<_> = neoblender_render::decode_reference(&still)
        .unwrap()
        .rgba
        .chunks_exact(4)
        .flat_map(|p| p[..3].iter().copied())
        .collect();
    let video = decode_rgb_movie(&dir.join("hold.mp4"));
    assert_eq!(video.len(), rgb.len() * 9);
    assert!(video.chunks_exact(rgb.len()).all(|f| f == rgb));
    let fresh = eval(&movie, false, true);
    assert_eq!(fresh["artifacts"][0]["details"]["cpu_traced_frames"], 9);
    assert!(decode_rgb_movie(&dir.join("hold.mp4")) == video);
    let area = [
        "--pt",
        "still.png",
        "--region",
        "3,3,10,11",
        "--glass-samples",
        "5",
        "--seed",
    ];
    let denied = eval(&[&area[..], &["42"]].concat(), true, false);
    assert!(denied["error"]["message"].as_str().unwrap().contains("seed"));
    assert_eq!(read("still.png"), still);
    eval(&[&area[..], &["0"]].concat(), true, true);
    assert_eq!(read("still.png"), still);
    let shot = eval(
        &[
            "--pt",
            "max.png",
            "--lightmix",
            "film.exr",
            "--glass-samples",
            "5",
            "--seed",
            "4294967295",
        ],
        true,
        true,
    );
    assert_eq!(shot["artifacts"][0]["details"]["seed"], u32::MAX);
    let edited = run(&["relight", "film.exr", "--out", "back.png"], true, true);
    assert_eq!(edited["capture"]["seed"], u32::MAX);
    assert_eq!(read("max.png"), read("back.png"));
    assert_ne!(read("max.png"), still);
    std::fs::write(dir.join("kept.glb"), b"keep").unwrap();
    for invalid in [
        &["--seed", "2"][..],
        &["--pt", "still.png", "--seed"],
        &["--pt", "still.png", "--seed", "-1"],
        &["--pt", "still.png", "--seed", "4294967296"],
        &["--pt", "still.png", "--seed", "0", "--seed", "9"],
        &["--lightmix", "film.exr", "--device", "gpu", "--seed", "3"],
        &["--mp4", "hold.mp4", "--mp4-pathtrace", "--no-temporal", "--seed", "3"],
    ] {
        let r = eval(&[&["--out", "kept.glb"][..], invalid].concat(), true, false);
        assert_eq!(r["error"]["code"], "ARGUMENT", "{r}");
        assert_eq!(read("kept.glb"), b"keep");
        assert_eq!(read("still.png"), still);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_temporal_filter_preserves_slices_grain_and_exact_holds() {
    let dir = std::env::temp_dir().join(format!("nb-video-history-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let movie = dir.join("clip.mp4");
    std::fs::write(
        dir.join("test.nb"),
        r#"
timeline(start=120,end=136,fps=24)
part = cube(.62) | mat("gold")
p = sphere(.15,16,8) | move(.3,-.5,.25) | mat("clear_glass",transmission=.95)
anim(part,126..129,to_pos=(-.6,.15,0),ease="linear")
cam("a",pos=(.6,-3,1),target=(0,0,0),lens=44)
look(grain=.15)
"#,
    )
    .unwrap();
    let run = |extra: &[&str], reuse: bool, ok: bool| {
        let mut cmd = Command::new(CLI);
        cmd.current_dir(&dir)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_DISABLE_METAL", "1")
            .env("NB_DEVICE", "cpu")
            .env("NB_DENOISER", "atrous")
            .env("NB_CACHE_DIR", dir.join("cache"))
            .env("NB_VIDEO_RGB", "1")
            .env("NB_ANIM_STATIC_REUSE", if reuse { "1" } else { "0" })
            .env("NB_ANIM_PIPELINE", if reuse { "1" } else { "0" })
            .env_remove("NB_DUMP_AOV")
            .env_remove("HB_DUMP_AOV")
            .env_remove("NB_MP4_FRAME_RANGE")
            .env_remove("HB_MP4_FRAME_RANGE");
        run_cli(
            &mut cmd,
            &[
                &["eval", "test.nb", "-W", "64", "-H", "48", "-s", "3", "--json"][..],
                extra,
            ]
            .concat(),
            ok,
        )
    };
    let base = ["--mp4", "clip.mp4", "--mp4-pathtrace", "--glass-samples", "6"];
    for (pattern, hits) in [(&[][..], 7), (&["--seed", "0"][..], 13)] {
        let args = [&base[..], pattern].concat();
        run(&args, true, true);
        let raw = decode_rgb_movie(&movie);
        let mut past = None;
        for (flag, kind, centered) in [
            ("--temporal-filter", "cpu-reproject", false),
            ("--temporal-filter=centered", "cpu-centered", true),
        ] {
            let paired = [&args[..], &[flag]].concat();
            let j = run(&paired, true, true);
            let info = &j["artifacts"][0]["details"];
            assert_eq!(info["temporal_filter"], kind);
            assert_eq!(info["static_reuse_frames"], hits, "{j}");
            assert_eq!(info["cpu_preroll_frames"], 0);
            let expected = if !pattern.is_empty() {
                0
            } else if centered {
                3
            } else {
                5
            };
            assert_eq!(info["cpu_filter_reuse_frames"], expected, "{j}");
            assert!(info["temporal_ms"].as_f64().unwrap() > 0.);
            assert!(info["temporal_history_pixels"].as_u64().unwrap() > 0);
            let full = decode_rgb_movie(&movie);
            let stride = 64 * 48 * 3;
            assert_eq!(full.len(), stride * 17);
            if centered {
                assert_eq!(info["cpu_postroll_frames"], 0);
                let one: &Vec<u8> = past.as_ref().unwrap();
                assert!(one[16 * stride..] == full[16 * stride..]);
                assert!(full != *one);
            } else {
                assert!(full[..stride] == raw[..stride]);
                past = Some(full.clone());
            }
            assert!(full != raw);
            assert!(full[..stride] != full[4 * stride..5 * stride]);
            let uncached = run(&paired, false, true);
            let other = &uncached["artifacts"][0]["details"];
            assert_eq!(other["cpu_filter_reuse_frames"], 0);
            assert_eq!(other["temporal_history_pixels"], info["temporal_history_pixels"]);
            assert!(decode_rgb_movie(&movie) == full);
            for (span, start, count) in [
                ("120:120", 0, 1),
                ("120:124", 0, 5),
                ("126:127", 6, 2),
                ("123:133", 3, 11),
                ("127:127", 7, 1),
                ("136:136", 16, 1),
            ] {
                let cut = run(&[&paired[..], &["--mp4-range", span]].concat(), true, true);
                let info = &cut["artifacts"][0]["details"];
                assert_eq!(info["cpu_preroll_frames"], usize::from(start > 0));
                if centered {
                    assert_eq!(info["cpu_postroll_frames"], usize::from(start + count < 17));
                }
                assert_eq!(info["frames"], count);
                assert_eq!(info["cpu_frames"], count);
                assert_eq!(
                    info["cpu_traced_frames"].as_u64().unwrap() + info["static_reuse_frames"].as_u64().unwrap(),
                    count as u64
                );
                assert!(
                    decode_rgb_movie(&movie) == full[start * stride..(start + count) * stride],
                    "{span}"
                );
            }
        }
    }
    std::fs::write(&movie, b"old clip").unwrap();
    let still = dir.join("still.png");
    std::fs::write(&still, b"keep").unwrap();
    for flag in ["--temporal-filter", "--temporal-filter=centered"] {
        for flags in [
            &["--no-temporal"][..],
            &["--no-denoise"],
            &["--shutter", "0.2"],
            &["--device", "gpu"],
            &["-W", "2"],
        ] {
            let error = run(&[&base[..3], &[flag, "--pt", "still.png"], flags].concat(), true, false);
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("--temporal-filter"),
                "{error}"
            );
        }
        run(&["--mp4", "clip.mp4", flag], true, false);
        run(&["--pt", "still.png", flag], true, false);
    }
    run(
        &[&base[..], &["--temporal-filter", "--temporal-filter=centered"]].concat(),
        true,
        false,
    );
    run(&[&base[..], &["--temporal-filter=unknown"]].concat(), true, false);
    assert_eq!(std::fs::read(&movie).unwrap(), b"old clip");
    assert_eq!(std::fs::read(&still).unwrap(), b"keep");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_movie_reuses_exact_seed_phases_but_keeps_per_frame_film_grain() {
    let dir = std::env::temp_dir().join(format!("nb-movie-holds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("hold.nb");
    let dst = dir.join("hold.mp4");
    let fixed = "timeline(fps=24,frames=16)\npart=cube(1)\nlook(grain=.2)\n";
    let render = |reuse: bool, temporal: bool, shutter: &str| {
        let mut cli = Command::new(CLI);
        cli.env("NEOBLENDER_DAEMON", "0")
            .env("NB_ANIM_STATIC_REUSE", if reuse { "1" } else { "0" })
            .env("NB_VIDEO_DENOISE", "off")
            .env_remove("NB_DUMP_AOV")
            .env_remove("HB_DUMP_AOV");
        let mut args = vec![
            "eval",
            src.to_str().unwrap(),
            "--device",
            "cpu",
            "--mp4",
            dst.to_str().unwrap(),
            "--mp4-pathtrace",
            "--no-denoise",
            "-s",
            "2",
            "-W",
            "64",
            "-H",
            "40",
            "--shutter",
            shutter,
            "--json",
        ];
        if !temporal {
            args.push("--no-temporal");
        }
        let r = run_cli(&mut cli, &args, true);
        let d = &r["artifacts"][0]["details"];
        assert_eq!(d["cpu_frames"], 17);
        let held = d["static_reuse_frames"].as_u64().unwrap();
        assert_eq!(d["cpu_traced_frames"], 17 - held);
        let rgb = decode_rgb_movie(&dst);
        assert_eq!(rgb.len(), 17 * 64 * 40 * 3);
        (held, rgb)
    };

    std::fs::write(&src, fixed).unwrap();
    let (count, frames) = render(true, true, "0");
    assert_eq!(count, 13);
    assert_eq!(frames, render(false, true, "0").1);
    assert_eq!(render(true, false, "0").0, 0);
    assert_eq!(render(true, true, "0.75").0, 13);
    let stride = 64 * 40 * 3;
    assert_ne!(&frames[..stride], &frames[4 * stride..5 * stride]);

    std::fs::write(
        &src,
        format!("{fixed}anim(part,6..9,to_pos=(.6,.3,.2),ease=\"linear\")\n"),
    )
    .unwrap();
    let (count, frames) = render(true, true, "0");
    // Same poses on frames 0..=6 and 9..=16. Each run needs four seeds.
    assert_eq!(count, 7);
    assert_eq!(frames, render(false, true, "0").1);
    assert_eq!(render(true, true, "0.75").0, 0);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn movie_windows_trim_pose_evaluation_and_keep_late_keys() {
    let dir = std::env::temp_dir().join(format!("nb-window-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("long.nb");
    let dst = dir.join("last.mp4");
    std::fs::write(
        &src,
        "timeline(fps=24,frames=100000)\na=cube(.5)\nanim(a,99998..100000,move=(1,0,0),ease=\"linear\")\n",
    )
    .unwrap();
    let args = [
        "eval",
        src.to_str().unwrap(),
        "--mp4",
        dst.to_str().unwrap(),
        "--device",
        "cpu",
        "-W",
        "64",
        "-H",
        "48",
        "--json",
    ];
    let invoke = |range: &str, ok| {
        let mut cli = Command::new(CLI);
        cli.env("NEOBLENDER_DAEMON", "0").env("NB_MP4_FRAME_RANGE", range);
        run_cli(&mut cli, &args, ok)
    };
    let out = invoke("99997:100000", true);
    let detail = &out["artifacts"][0]["details"];
    assert_eq!(detail["frames"], 4);
    assert_eq!(detail["static_reuse_frames"], 1);
    assert_eq!(detail["studio_rasterized_frames"], 3);
    let saved = std::fs::read(&dst).unwrap();
    assert!(!saved.is_empty());
    assert!(invoke("0:100001", false)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("100001 frames"));
    assert_eq!(saved, std::fs::read(&dst).unwrap());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bpy_native_check_is_json() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/05_bpy_compat.py");
    let r = run(&["bpy", src.to_str().unwrap(), "--check-native", "--json"], true);
    assert_eq!(r["bpy_engine"], "native");
    let fail = run(
        &[
            "bpy",
            src.to_str().unwrap(),
            "--native-only",
            "--blender-only",
            "--json",
        ],
        false,
    );
    assert!(fail["error"]["message"]
        .as_str()
        .unwrap()
        .contains("mutually exclusive"));
    assert!(r["native_check"]["objects"].as_u64().unwrap() >= 1);
}
#[test]
fn bpy_blender5_fixture_exports_like_blender() {
    // tests/fixtures/bpy_r16_blender5.py: factory scene kept, Boolean empty slot,
    // unused node-graph material, use_nodes no-op, Smooth by Angle modifier.
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bpy_r16_blender5.py");
    let d = std::env::temp_dir().join(format!("nb-bpy-r16-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let out = Command::new(CLI)
        .args(["bpy", src.to_str().unwrap(), "--native-only", "--json"])
        .current_dir(&d)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let glb = std::fs::read(d.join("output.glb")).unwrap();
    let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: Value = serde_json::from_slice(&glb[20..20 + n]).unwrap();
    let material_of = |node: &str| {
        let node = gltf["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["name"] == node)
            .unwrap();
        let prim = &gltf["meshes"][node["mesh"].as_u64().unwrap() as usize]["primitives"][0];
        gltf["materials"][prim["material"].as_u64().unwrap() as usize]["name"].clone()
    };
    assert_eq!(material_of("Cube"), "Material");
    assert_eq!(material_of("Plate"), "default"); // Blender: no material
    assert_eq!(material_of("Post"), "Clay");
    let clay = gltf["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "Clay")
        .unwrap();
    let c = clay["pbrMetallicRoughness"]["baseColorFactor"].as_array().unwrap();
    assert!((c[2].as_f64().unwrap() - 0.8).abs() < 1e-6);
    // The flat factory cube exports 24 corner vertices (split normals), like Blender.
    let cube = gltf["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == "Cube")
        .unwrap();
    let pos = gltf["meshes"][cube["mesh"].as_u64().unwrap() as usize]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .unwrap() as usize;
    assert_eq!(gltf["accessors"][pos]["count"], 24);
    // A render would evaluate the Smooth by Angle modifier the source export skipped.
    let render = Command::new(CLI)
        .args([
            "bpy",
            src.to_str().unwrap(),
            "--native-only",
            "--pathtrace",
            "x.png",
            "--json",
        ])
        .current_dir(&d)
        .output()
        .unwrap();
    assert!(!render.status.success());
    assert!(String::from_utf8_lossy(&render.stdout).contains("Smooth by Angle"));
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn check_and_measure_json() {
    let d = std::env::temp_dir().join(format!("nb-check-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("parts.nb");
    std::fs::write(
        &src,
        "units(\"mm\")\nplate = box(40, 40, 0.5) | ground()\nknob = box(10, 10, 10) | move(0, 0, 20)\n",
    )
    .unwrap();
    let s = src.to_str().unwrap();
    let v = run(&["check", s, "--profile", "print", "--json"], true);
    assert_eq!(v["check"]["profile"], "print");
    let plate = &v["check"]["objects"][1];
    assert_eq!(plate["id"], "plate");
    assert!((plate["wall"]["min_mm"].as_f64().unwrap() - 0.5).abs() < 1e-9);
    assert!((plate["size_mm"][0].as_f64().unwrap() - 40.0).abs() < 1e-9);
    assert!(v["text"].as_str().unwrap().contains("WARN[plate]: thin wall"));
    assert_eq!(
        run(&["check", s, "--json"], true)["text"],
        "CHECK general: CLEAN (2 objects, 24 tris)"
    );

    let v = run(
        &[
            "measure",
            s,
            "--between",
            "plate",
            "knob",
            "--ray",
            "0,0,100",
            "0,0,-1",
            "--bounds",
            "knob",
            "--json",
        ],
        true,
    );
    let m = &v["measurements"];
    assert_eq!(m[0]["kind"], "between");
    assert!((m[0]["distance"].as_f64().unwrap() - 14.5).abs() < 1e-9);
    assert_eq!(m[1]["hit"]["object"], "knob");
    assert!((m[1]["hit"]["distance"].as_f64().unwrap() - 75.0).abs() < 1e-9);
    assert_eq!(m[2]["size"][2], 10.0);

    // A mesh file is one object named after it; --units gives an STL its millimetres.
    let stl = d.join("plate.stl");
    run(&["eval", s, "--out", stl.to_str().unwrap(), "--json"], true);
    let v = run(
        &[
            "check",
            stl.to_str().unwrap(),
            "--profile",
            "print",
            "--units",
            "mm",
            "--json",
        ],
        true,
    );
    assert_eq!(v["check"]["objects"][0]["id"], "plate");

    for (args, code) in [
        (vec!["measure", s, "--bounds", "nope", "--json"], "OBJECT"),
        (vec!["check", s, "--profile", "printer", "--json"], "ARGUMENT"),
        (vec!["measure", s, "--between", "plate", "--json"], "ARGUMENT"),
        (vec!["measure", s, "--json"], "ARGUMENT"),
        (vec!["check", "/nonexistent/scene.nb", "--json"], "INPUT_OR_OUTPUT_PATH"),
    ] {
        assert_eq!(run(&args, false)["error"]["code"], code, "{args:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
#[test]
fn expect_results_in_json_and_text() {
    let d = std::env::temp_dir().join(format!("nb-expect-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("pin.nb");
    // The pin floats 0.3 mm above the plate.
    std::fs::write(
        &src,
        "units(\"mm\")\nplate = box(40, 40, 4) | ground()\npin = cyl(2, 10) | move(0, 0, 9.3)\n\
         expect(\"touch\", pin, plate)\nexpect(\"size\", plate, x=40, z=4)\n",
    )
    .unwrap();
    let s = src.to_str().unwrap();
    // A failing expectation is a fact about the scene: ok and exit status 0, like lint findings.
    let v = run(&["eval", s, "--json"], true);
    let e = &v["expect"];
    assert_eq!(
        (e["total"].as_u64(), e["passed"].as_u64(), e["failed"].as_u64()),
        (Some(2), Some(1), Some(1))
    );
    assert_eq!(e["units"], "millimeters");
    let r = &e["results"][0];
    assert_eq!(
        (r["kind"].as_str(), r["line"].as_u64(), r["pass"].as_bool()),
        (Some("touch"), Some(4), Some(false))
    );
    assert_eq!(r["subjects"], serde_json::json!(["pin", "plate"]));
    assert!((r["measured"]["distance"].as_f64().unwrap() - 0.3).abs() < 1e-9, "{r}");
    assert_eq!(r["observed"], "0.30 mm apart");
    assert!(e["text"]
        .as_str()
        .unwrap()
        .starts_with("EXPECT FAIL[pin~plate] L4 touch: 0.30 mm apart (want touch within 0.10 mm)"));
    assert!(e["ms"].as_f64().unwrap() >= 0.0);

    let out = Command::new(CLI).args(["eval", s]).output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\nEXPECT FAIL[pin~plate] L4 touch: 0.30 mm apart")
            || stdout.starts_with("EXPECT FAIL[pin~plate]"),
        "{stdout}"
    );
    assert!(stdout.contains("EXPECT: 1 of 2 failed\n"), "{stdout}");

    // `check` on the script shows them as well.
    assert_eq!(run(&["check", s, "--json"], true)["expect"]["failed"], 1);

    // No expect lines: no expect field, no EXPECT text.
    let plain = d.join("plain.nb");
    std::fs::write(&plain, "plate = box(1,1,1) | ground()\n").unwrap();
    assert!(run(&["eval", plain.to_str().unwrap(), "--json"], true)
        .get("expect")
        .is_none());
    let out = Command::new(CLI)
        .args(["eval", plain.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stdout).contains("EXPECT"));

    // Naming an object that does not exist is a DSL error, with a suggestion.
    let typo = d.join("typo.nb");
    std::fs::write(&typo, "plate = box(1,1,1)\nexpect(\"watertight\", plat)\n").unwrap();
    let v = run(&["eval", typo.to_str().unwrap(), "--json"], false);
    assert_eq!(v["error"]["code"], "DSL");
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("unknown object 'plat' (did you mean 'plate'?)"));
    let _ = std::fs::remove_dir_all(&d);
}

/// A plain-background picture with a dark rectangle (x0..x1, y0..y1), or a busy one.
fn reference_png(path: &Path, w: u32, h: u32, rect: Option<(u32, u32, u32, u32)>) {
    let mut img = neoblender_render::ImageBuffer::new(w, h, [245, 243, 240, 255]);
    for y in 0..h {
        for x in 0..w {
            let px = match rect {
                Some((x0, x1, y0, y1)) if (x0..x1).contains(&x) && (y0..y1).contains(&y) => [40, 44, 52, 255],
                Some(_) => continue,
                None => {
                    let v = ((x * 37 + y * 91) % 255) as u8;
                    [v, 255 - v, v.wrapping_mul(3), 255]
                }
            };
            img.set_pixel(x, y, px);
        }
    }
    img.save_png(path).unwrap();
}

#[test]
fn compare_json() {
    let d = std::env::temp_dir().join(format!("nb-compare-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("block.nb");
    std::fs::write(
        &src,
        "units(\"mm\")\nblock = box(20, 20, 40) | ground()\nfloor = plane(200, 200)\n",
    )
    .unwrap();
    let s = src.to_str().unwrap();
    // A drawing of the same 1 x 2 block, at another scale and place: fit (the default for front) ignores that.
    let same = d.join("same.png");
    reference_png(&same, 300, 400, Some((30, 90, 150, 270)));
    let out = d.join("cmp.png");
    let v = run(
        &[
            "compare",
            s,
            "--ref",
            same.to_str().unwrap(),
            "--view",
            "front",
            "--out",
            out.to_str().unwrap(),
            "--json",
        ],
        true,
    );
    let c = &v["compare"];
    assert_eq!(c["view"], "front");
    assert_eq!(c["align"]["mode"], "fit");
    assert_eq!(c["units"], "mm");
    assert_eq!(c["targets"][0]["id"], "block", "the floor is left out: {c}");
    assert_eq!(c["targets_total"], 1);
    assert!(c["iou"].as_f64().unwrap() > 0.95, "{c}");
    assert_eq!(c["passed"], true);
    assert!(c["framing"]["iou"].as_f64().unwrap() < 0.6, "{c}");
    assert_eq!(v["artifacts"][0]["kind"], "compare_png");
    assert!(out.exists());
    assert!(v["text"].as_str().unwrap().starts_with("COMPARE front"));
    // Twice as wide in the drawing: proportions differ, so the block reaches past it at top and bottom (IN).
    let wide = d.join("wide.png");
    reference_png(&wide, 300, 400, Some((30, 150, 150, 270)));
    let v = run(
        &[
            "compare",
            s,
            "--ref",
            wide.to_str().unwrap(),
            "--view",
            "front",
            "--json",
        ],
        true,
    );
    let c = &v["compare"];
    assert_eq!(c["passed"], false);
    assert_eq!(c["gaps"][0]["kind"], "IN", "{c}");
    assert_eq!(c["gaps"][0]["object"], "block");
    // Errors: a busy picture, a missing --ref, an unknown target, no camera for view cam.
    let busy = d.join("busy.png");
    reference_png(&busy, 120, 120, None);
    let e = run(
        &[
            "compare",
            s,
            "--ref",
            busy.to_str().unwrap(),
            "--view",
            "front",
            "--json",
        ],
        false,
    );
    assert_eq!(e["error"]["code"], "REFERENCE", "{e}");
    assert_eq!(run(&["compare", s, "--json"], false)["error"]["code"], "ARGUMENT");
    let e = run(
        &[
            "compare",
            s,
            "--ref",
            same.to_str().unwrap(),
            "--targets",
            "blok",
            "--json",
        ],
        false,
    );
    assert!(
        e["error"]["message"].as_str().unwrap().contains("did you mean 'block'"),
        "{e}"
    );
    let e = run(
        &["compare", s, "--ref", same.to_str().unwrap(), "--view", "cam", "--json"],
        false,
    );
    assert!(e["error"]["message"].as_str().unwrap().contains("no camera"), "{e}");
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn readback_and_device_budgets() {
    let d = std::env::temp_dir().join(format!("nb-readback-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("lamp.nb");
    std::fs::write(
        &src,
        "base = box(1, 1, 0.2) | ground() | mat(\"walnut\")\npost = cyl(0.05, 1) | move(0.3, 0, 0.7) | mat(\"chrome\")\n",
    )
    .unwrap();
    let s = src.to_str().unwrap();
    let (glb, obj, usda) = (d.join("lamp.glb"), d.join("lamp.obj"), d.join("lamp.usda"));
    let r = run(
        &[
            "eval",
            s,
            "--out",
            glb.to_str().unwrap(),
            "--out",
            obj.to_str().unwrap(),
            "--out",
            usda.to_str().unwrap(),
            "--json",
        ],
        true,
    );
    let rb = &r["artifacts"][0]["readback"];
    assert_eq!(rb["clean"], true, "{rb}");
    assert_eq!(rb["format"], "glb");
    assert_eq!(
        (rb["objects"].as_u64(), rb["file_objects"].as_u64()),
        (Some(2), Some(2))
    );
    assert_eq!(rb["tris"], rb["file_tris"]);
    assert_eq!(rb["findings"].as_array().unwrap().len(), 0);
    assert_eq!(rb["text"], "");
    assert!(rb["ms"].as_f64().unwrap() >= 0.0);
    assert_eq!(rb["compared"][4], "textures");
    assert_eq!(r["artifacts"][1]["readback"]["format"], "obj");
    // No importer for .usda: no read-back field.
    assert_eq!(r["artifacts"][2]["kind"], "usda");
    assert!(r["artifacts"][2].get("readback").is_none());
    // Text mode: nothing extra when the file matches.
    let out = std::process::Command::new(CLI)
        .args(["eval", s, "--out", glb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stdout).contains("READBACK"));

    // OBJ holds the rest transform, not the animated pose at the timeline start: a finding, exit status 0.
    let anim = d.join("anim.nb");
    std::fs::write(
        &anim,
        "a = box(1, 1, 1) | mat(\"gold\")\nanim(a, 10..40, from_pos=(3, 0, 0), to_pos=(3, 2, 0), ease=\"linear\")\n",
    )
    .unwrap();
    let out = std::process::Command::new(CLI)
        .args(["eval", anim.to_str().unwrap(), "--out", obj.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let rb_lines: Vec<&str> = text.lines().filter(|l| l.starts_with("READBACK[")).collect();
    assert_eq!(rb_lines.len(), 1, "{text}");
    assert!(
        rb_lines[0].ends_with(
            "]: 1 animated object is at its rest transform in the file (.obj is written with rest transforms, \
             not the pose at the start frame)"
        ),
        "{text}"
    );
    let r = run(
        &["eval", anim.to_str().unwrap(), "--out", obj.to_str().unwrap(), "--json"],
        true,
    );
    let rb = &r["artifacts"][0]["readback"];
    assert_eq!(
        (rb["clean"].as_bool(), rb["findings"][0]["kind"].as_str()),
        (Some(false), Some("rest_pose"))
    );
    let f = &rb["findings"][0];
    assert_eq!(
        (f["objects"][0].as_str(), f["group"].as_str()),
        (Some("a"), Some("animation"))
    );
    assert!(
        f["text"].as_str().unwrap().contains("in the scene") && f["text"].as_str().unwrap().ends_with("(animated)")
    );

    // A static viewer sees the same initial joint pose as the baked animation.
    let rig = d.join("rig.nb");
    std::fs::write(
        &rig,
        "rig(\"arm\") {\n  bone(\"base\", head=(0,0,0), tail=(0,0,0.4))\n  bone(\"upper\", parent=\"base\", tail=(0,0.05,1.2))\n  \
         bone(\"fore\", parent=\"upper\", tail=(0,0.7,1.2))\n}\n\
         up = capsule(0.08, 0.8) | move(0,0,0.8) | attach(\"arm.upper\")\n\
         fore = box(0.1, 0.7, 0.1) | move(0,0.35,1.2) | attach(\"arm.fore\")\n\
         ik(\"arm\", tip=\"fore\", to=(0.4,0.5,0.6), chain=2)\n",
    )
    .unwrap();
    let out = std::process::Command::new(CLI)
        .args(["eval", rig.to_str().unwrap(), "--out", glb.to_str().unwrap()])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(!text.lines().any(|l| l.starts_with("READBACK[")), "{text}");
    let r = run(
        &["eval", rig.to_str().unwrap(), "--out", glb.to_str().unwrap(), "--json"],
        true,
    );
    let rb = &r["artifacts"][0]["readback"];
    assert_eq!(rb["clean"], true, "{rb}");
    assert_eq!(rb["animation"]["checked_keys"], 2);

    // Device budgets: implied game profile, every row in JSON, one summary line when all pass.
    let v = run(&["check", s, "--device", "mobile", "--json"], true);
    assert_eq!(v["check"]["profile"], "game");
    let dev = &v["device"];
    assert_eq!(
        (dev["id"].as_str(), dev["measured"].as_str()),
        (Some("mobile"), Some("scene"))
    );
    assert_eq!(dev["verdict"], "pass");
    let rows = dev["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 9);
    assert_eq!(rows[0]["metric"], "triangles");
    assert_eq!(rows[0]["value"], v["check"]["total_tris"].as_u64().unwrap() as f64);
    assert_eq!(rows[7]["metric"], "morph_targets");
    assert!(rows[7]["budget"].is_null() && rows[7]["passed"].is_null());
    let t = dev["text"].as_str().unwrap();
    assert!(
        t.starts_with("DEVICE mobile: PASS (8 budgets; triangles ") && !t.contains('\n'),
        "{t}"
    );
    // A .glb file is measured as written (its byte size is the file's).
    let v = run(&["check", glb.to_str().unwrap(), "--device", "web", "--json"], true);
    let file_mb = v["device"]["rows"][8]["value"].as_f64().unwrap();
    assert_eq!(v["device"]["measured"], "file");
    assert!((file_mb * 1048576.0 - std::fs::metadata(&glb).unwrap().len() as f64).abs() < 1e-6);
    // A team profile without budgets: measured, no verdict. Over a budget: the failing row is printed.
    let team = d.join("team.json");
    std::fs::write(
        &team,
        r#"[{"id": "kiosk", "name": "Kiosk", "texture_formats": {"color": "rgba8", "normal": "rgba8", "data": "rgba8"}},
            {"id": "watch", "name": "Watch", "texture_formats": {"color": "astc_8x8", "normal": "astc_4x4", "data": "astc_8x8"},
             "budgets": {"triangles": 50, "draw_calls": 8}}]"#,
    )
    .unwrap();
    let v = run(
        &[
            "check",
            s,
            "--device",
            "kiosk",
            "--device-profile",
            team.to_str().unwrap(),
            "--json",
        ],
        true,
    );
    assert!(v["device"]["verdict"].is_null());
    assert!(v["device"]["source"].as_str().unwrap().ends_with("team.json"));
    let out = std::process::Command::new(CLI)
        .args([
            "check",
            s,
            "--device",
            "watch",
            "--device-profile",
            team.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success());
    assert!(text.contains("DEVICE[watch] triangles: "), "{text}");
    assert!(text.contains("DEVICE watch: 1 of 2 budgets over (triangles "), "{text}");
    for (args, code) in [
        (vec!["check", s, "--device", "fridge", "--json"], "ARGUMENT"),
        (
            vec!["check", s, "--profile", "print", "--device", "web", "--json"],
            "ARGUMENT",
        ),
        (
            vec!["check", s, "--device-profile", team.to_str().unwrap(), "--json"],
            "ARGUMENT",
        ),
        (
            vec![
                "check",
                s,
                "--device",
                "web",
                "--device-profile",
                "/nonexistent/p.json",
                "--json",
            ],
            "INPUT_OR_OUTPUT_PATH",
        ),
        (
            vec!["check", obj.to_str().unwrap(), "--device", "web", "--json"],
            "ARGUMENT",
        ),
    ] {
        assert_eq!(run(&args, false)["error"]["code"], code, "{args:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn output_conflicts_do_not_touch_sources_or_earlier_deliveries() {
    use std::fs;
    let d = std::env::temp_dir().join(format!("nb-output-paths-{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    let src = "a=cube(1)\n";
    fs::write(d.join("part.nb"), src).unwrap();
    let scene = serde_json::to_vec(&neoblender_ir::Scene::new()).unwrap();
    fs::write(d.join("scene.json"), &scene).unwrap();
    fs::write(d.join("before.glb"), b"keep").unwrap();
    let check = |args: &[&str], ok| {
        let mut cli = Command::new(CLI);
        cli.current_dir(&d)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_DISABLE_METAL", "1")
            .env("NB_OIDN_DEVICE", "cpu");
        let result = run_cli(&mut cli, args, ok);
        if !ok {
            assert_eq!(result["error"]["code"], "OUTPUT_CONFLICT");
            assert!(
                result["error"]["message"].as_str().unwrap().contains("path conflict"),
                "{result}"
            );
            assert_eq!(fs::read_to_string(d.join("part.nb")).unwrap(), src);
            assert_eq!(fs::read(d.join("scene.json")).unwrap(), scene);
            assert_eq!(fs::read(d.join("before.glb")).unwrap(), b"keep");
        }
    };
    check(
        &[
            "eval",
            "part.nb",
            "--out",
            "before.glb",
            "--render",
            "./part.nb",
            "--json",
        ],
        false,
    );
    check(&["eval", "part.nb", "--render", "new/../part.nb", "--json"], false);
    fs::create_dir(d.join("folder.png")).unwrap();
    for file in [
        "folder.png",
        "folder.png/other.png/..",
        "missing/",
        "missing/.",
        "before.glb/frame.png",
    ] {
        check(
            &["eval", "part.nb", "--out", "before.glb", "--render", file, "--json"],
            false,
        );
    }
    for (a, b) in [
        ("new.glb", "new.glb/shot.png"),
        ("new.glb/model.glb", "new.glb"),
        ("new.glb", "new.glb/../other.png"),
        ("other.glb", "new.glb/../new.glb"),
    ] {
        check(
            &[
                "eval",
                "part.nb",
                "--out",
                "before.glb",
                "-o",
                a,
                "--render",
                b,
                "--json",
            ],
            false,
        );
    }
    for path in ["new.glb", "missing", "other.glb", "other.png"] {
        assert!(!d.join(path).exists());
    }
    check(&["render", "scene.json", "--draw", "scene.json", "--json"], false);
    check(
        &[
            "eval",
            "part.nb",
            "-o",
            "before.glb",
            "--studio",
            "new/preview.png",
            "--pt",
            "./new/./preview.png",
            "--json",
        ],
        false,
    );
    assert!(!d.join("new").exists());
    check(
        &["eval", "part.nb", "-o", "part.obj", "--render", "part.mtl", "--json"],
        false,
    );
    assert!(!d.join("part.obj").exists());
    check(
        &[
            "eval",
            "part.nb",
            "--render",
            "a.png.region-prev.png",
            "--pt",
            "a.png",
            "--region",
            "1,1,2,2",
            "--json",
        ],
        false,
    );
    check(
        &[
            "eval",
            "part.nb",
            "--lightmix",
            "test.exr",
            "--pt",
            "./test.exr",
            "--json",
        ],
        false,
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        fs::hard_link(d.join("part.nb"), d.join("hard.png")).unwrap();
        symlink("part.nb", d.join("soft.png")).unwrap();
        symlink(".", d.join("link")).unwrap();
        for file in ["hard.png", "soft.png"] {
            check(
                &["eval", "part.nb", "--out", "before.glb", "--render", file, "--json"],
                false,
            );
        }
        check(
            &[
                "eval",
                "part.nb",
                "--render",
                "pair.png",
                "--filmstrip",
                "link/pair.png",
                "--json",
            ],
            false,
        );
        check(
            &[
                "eval",
                "part.nb",
                "--device",
                "cpu",
                "--no-denoise",
                "-W",
                "32",
                "-H",
                "24",
                "-s",
                "1",
                "--lightmix",
                "shot.exr",
                "--json",
            ],
            true,
        );
        let capture = fs::read(d.join("shot.exr")).unwrap();
        fs::write(d.join("changes.jsonl"), "{}\n{}\n").unwrap();
        fs::create_dir_all(d.join("batch/edit_1.png")).unwrap();
        fs::write(d.join("batch/edit_0.png"), b"keep").unwrap();
        check(
            &[
                "relight",
                "shot.exr",
                "--batch",
                "changes.jsonl",
                "--out",
                "batch",
                "--json",
            ],
            false,
        );
        assert_eq!(fs::read(d.join("batch/edit_0.png")).unwrap(), b"keep");
        symlink("shot.exr", d.join("edit_1.png")).unwrap();
        check(&["relight", "shot.exr", "--out", "edit_1.png", "--json"], false);
        check(
            &[
                "relight",
                "shot.exr",
                "--batch",
                "changes.jsonl",
                "--out",
                ".",
                "--json",
            ],
            false,
        );
        assert_eq!(fs::read(d.join("shot.exr")).unwrap(), capture);
        assert!(!d.join("edit_0.png").exists());
    }
    // Single-value flags keep their last setting. Distinct files can
    // replace a previous render intentionally.
    fs::write(d.join("new.png"), b"old").unwrap();
    check(
        &[
            "eval", "part.nb", "--render", "part.nb", "--studio", "new.png", "--draw", "new.svg", "-W", "64", "-H",
            "48", "--json",
        ],
        true,
    );
    assert_eq!(fs::read_to_string(d.join("part.nb")).unwrap(), src);
    assert!(fs::read(d.join("new.png")).unwrap().starts_with(b"\x89PNG"));
    assert!(d.join("new.svg").is_file());
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn lightmix_capture_batch_and_reopen_without_the_scene() {
    let d = std::env::temp_dir().join(format!("nb-lightmix-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let run = |args: &[&str], success| {
        run_cli(
            Command::new(CLI)
                .current_dir(&d)
                .env("NB_DISABLE_METAL", "1")
                .env("NB_DEVICE", "cpu")
                .env("NEOBLENDER_DAEMON", "0"),
            args,
            success,
        )
    };
    let src = d.join("scene.nb");
    std::fs::write(&src, include_str!("../../../examples/02_studio_product_turntable.nb")).unwrap();
    let capture = run(
        &[
            "eval",
            "scene.nb",
            "-W",
            "55",
            "-H",
            "31",
            "-s",
            "5",
            "--device",
            "cpu",
            "--no-denoise",
            "--lightmix",
            "capture.exr",
            "--light-groups",
            r#"{"key":"box","fill":"box"}"#,
            "--pathtrace",
            "still.png",
            "--look",
            "standard",
            "--exposure",
            "-0.5",
            "--json",
        ],
        true,
    );
    let first = &capture["artifacts"][0];
    assert_eq!(first["kind"], "lightmix");
    assert_eq!(
        first["details"]["groups"],
        serde_json::json!(["box", "emissive", "rim", "world"])
    );
    assert_eq!(capture["artifacts"][1]["kind"], "pathtrace");
    run(
        &[
            "eval",
            "scene.nb",
            "--lightmix",
            "output.exr",
            "--pathtrace",
            "still.png",
            "--region",
            "0,0,5,5",
            "--json",
        ],
        false,
    );
    assert!(!d.join("output.exr").exists());
    assert_eq!(first["details"]["compression"], "none");
    let zipped = run(
        &[
            "eval",
            "scene.nb",
            "-W",
            "55",
            "-H",
            "31",
            "-s",
            "5",
            "--device",
            "cpu",
            "--no-denoise",
            "--lightmix",
            "packed.exr",
            "--exr-compression",
            "zip",
            "--light-groups",
            r#"{"key":"box","fill":"box"}"#,
            "--look",
            "standard",
            "--exposure",
            "-0.5",
            "--json",
        ],
        true,
    );
    let packed = &zipped["artifacts"][0]["details"];
    assert_eq!(packed["compression"], "zip");
    assert!(packed["bytes"].as_u64().unwrap() < first["details"]["bytes"].as_u64().unwrap());
    run(
        &[
            "eval",
            "scene.nb",
            "--lightmix",
            "bad.exr",
            "--exr-compression",
            "bad",
            "--json",
        ],
        false,
    );
    run(&["eval", "scene.nb", "--exr-compression", "zip", "--json"], false);
    std::fs::remove_file(&src).unwrap();
    let saved = std::fs::read(d.join("capture.exr")).unwrap();
    let v = run(&["relight", "capture.exr", "--out", "restart.png", "--json"], true);
    assert_eq!(v["artifacts"][0]["details"]["trace_ms"], 0);
    let read = |file| std::fs::read(d.join(file)).unwrap();
    assert_eq!(read("restart.png"), read("still.png"));
    run(&["relight", "packed.exr", "--out", "zipped.png", "--json"], true);
    assert_eq!(read("zipped.png"), read("still.png"));
    for (input, out, codec) in [
        ("capture.exr", "repack.exr", "zip"),
        ("packed.exr", "unpacked.exr", "none"),
    ] {
        let repack = run(
            &["relight", input, "--out", out, "--exr-compression", codec, "--json"],
            true,
        );
        assert_eq!(repack["artifacts"][0]["details"]["trace_ms"], 0);
        assert_eq!(repack["artifacts"][0]["details"]["compression"], codec);
    }
    assert_eq!(read("repack.exr"), read("packed.exr"));
    assert_eq!(read("unpacked.exr"), saved);
    run(
        &[
            "relight",
            "capture.exr",
            "--out",
            "capture.exr",
            "--exr-compression",
            "zip",
            "--json",
        ],
        false,
    );
    run(
        &[
            "relight",
            "capture.exr",
            "--out",
            "bad.exr",
            "--exr-compression",
            "zip",
            "--gains",
            "{}",
            "--look",
            "neutral",
            "--json",
        ],
        false,
    );
    assert!(!d.join("bad.exr").exists());
    let edits = d.join("edits.jsonl");
    std::fs::write(&edits, "{}\n{\"gains\":{\"key\":0}}").unwrap();
    run(
        &[
            "relight",
            "capture.exr",
            "--batch",
            "edits.jsonl",
            "--out",
            "bad",
            "--json",
        ],
        false,
    );
    assert!(!d.join("bad").exists());
    std::fs::write(&edits, "{}\n{\"gains\":{\"box\":[0.5,0.15,0.22]},\"exposure\":1}").unwrap();
    let batch = run(
        &[
            "relight",
            "capture.exr",
            "--batch",
            "edits.jsonl",
            "--out",
            "edits",
            "--json",
        ],
        true,
    );
    assert_eq!(batch["artifacts"].as_array().unwrap().len(), 2);
    assert_eq!(read("edits/edit_0.png"), read("still.png"));
    assert_ne!(read("edits/edit_1.png"), read("still.png"));
    run(
        &[
            "relight",
            "capture.exr",
            "--gains",
            r#"{"box":[0.5,0.15,0.22]}"#,
            "--out",
            "single.png",
            "--exposure",
            "1",
            "--json",
        ],
        true,
    );
    assert_eq!(read("single.png"), read("edits/edit_1.png"));
    for bad in [r#"{"box":-1}"#, r#"{"box":null}"#, r#"{"absent":0}"#] {
        run(
            &["relight", "capture.exr", "--out", "bad.png", "--gains", bad, "--json"],
            false,
        );
    }
    assert!(!d.join("bad.png").exists());
    assert_eq!(saved, read("capture.exr"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn cpu_agx_argument_preflights_outputs_and_relights_the_original_film() {
    let dir = std::env::temp_dir().join(format!("nb-grade-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let grade = format!("LUT_3D_SIZE 2\n{}", "0 1 0\n".repeat(8));
    write("view.cube", &grade);
    write("bad.cube", "LUT_3D_SIZE 3\n1 0 0\n");
    write("part.nb", "a = sphere(.4,12,6)\n");
    write("keep.glb", "original");
    write("out.png", "original");
    let cli = |args: &[&str], ok| {
        run_cli(
            Command::new(CLI)
                .current_dir(&dir)
                .env("NB_DEVICE", "cpu")
                .env("NB_DISABLE_METAL", "1")
                .env("NB_OIDN_DEVICE", "cpu")
                .env("NEOBLENDER_DAEMON", "0")
                .env("NB_CACHE_DIR", &dir)
                .env("NB_AGX_ANALYTIC", "1")
                .env("NB_AGX_LUT", "bad.cube"),
            &[args, &["--json"]].concat(),
            ok,
        )
    };
    let doctor = cli(&["doctor", "--agx-lut", "view.cube"], true);
    let profile = &doctor["environment"]["agx_profile"];
    assert!(profile.as_str().unwrap().starts_with("cube-2-"));
    for extra in [
        &["--agx-lut"][..],
        &["--agx-lut", "missing.cube"],
        &["--agx-lut", "bad.cube"],
        &["--agx-lut", "view.cube", "--agx-lut", "view.cube"],
        &["--agx-lut", "view.cube", "--look", "standard"],
    ] {
        let v = cli(
            &[&["eval", "part.nb", "--out", "keep.glb", "--pt", "out.png"][..], extra].concat(),
            false,
        );
        assert_eq!(v["error"]["code"], "ARGUMENT", "{v}");
        assert_eq!(read("keep.glb"), b"original");
        assert_eq!(read("out.png"), b"original");
    }
    let conflict = cli(
        &["eval", "part.nb", "--agx-lut", "view.cube", "--pt", "./view.cube"],
        false,
    );
    assert_eq!(conflict["error"]["code"], "OUTPUT_CONFLICT");
    assert_eq!(read("view.cube"), grade.as_bytes());
    let rendered = cli(
        &[
            "eval",
            "part.nb",
            "-W",
            "36",
            "-H",
            "24",
            "-s",
            "2",
            "--no-denoise",
            "--lightmix",
            "capture.exr",
            "--pt",
            "out.png",
            "--agx-lut",
            "view.cube",
        ],
        true,
    );
    let png = rendered["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|art| art["kind"] == "pathtrace")
        .unwrap();
    assert_eq!(&png["details"]["agx_profile"], profile);
    let before = read("capture.exr");
    let result = cli(
        &["relight", "capture.exr", "--agx-lut", "view.cube", "--out", "green.png"],
        true,
    );
    assert_eq!(&result["artifacts"][0]["details"]["agx_profile"], profile);
    assert_eq!(read("out.png"), read("green.png"));
    assert_eq!(
        &neoblender_render::decode_reference(&read("out.png")).unwrap().rgba[..3],
        &[0, 255, 0]
    );
    let fit = cli(&["relight", "capture.exr", "--out", "fit.png"], true);
    assert_eq!(fit["artifacts"][0]["details"]["agx_profile"], "analytic");
    assert_ne!(read("fit.png"), read("green.png"));
    write("edits.jsonl", "{\"look\":\"agx\"}\n{\"look\":\"standard\"}\n");
    for (table, ok) in [("bad.cube", false), ("view.cube", true)] {
        let v = cli(
            &[
                "relight",
                "capture.exr",
                "--agx-lut",
                table,
                "--batch",
                "edits.jsonl",
                "--out",
                "exports",
            ],
            ok,
        );
        assert_eq!(dir.join("exports").exists(), ok);
        if ok {
            assert_eq!(&v["artifacts"][0]["details"]["agx_profile"], profile);
            assert!(v["artifacts"][1]["details"]["agx_profile"].is_null());
        }
    }
    assert_eq!(read("capture.exr"), before);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_agx_region_checks_the_decoded_table_before_writing() {
    let d = std::env::temp_dir().join(format!("nb-region-lut-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let lut = d.join("primary.cube");
    let copy = d.join("copy.cube");
    let output = d.join("out.png");
    let cube = |rgb: &str| format!("LUT_3D_SIZE 2\n{}", format!("{rgb}\n").repeat(8));
    let red = cube("1 0 0");
    std::fs::write(&lut, &red).unwrap();
    std::fs::write(&copy, format!("# another path\n{red}")).unwrap();
    std::fs::write(
        d.join("scene.nb"),
        "a = sphere(0.4)\ncam(\"c\", pos=(0,-3,1), target=(0,0,0))\n",
    )
    .unwrap();
    let render = |path: &Path, look: &str, patch: bool, success| {
        let mut args = vec![
            "eval",
            "scene.nb",
            "--pathtrace",
            "out.png",
            "-W",
            "36",
            "-H",
            "24",
            "-s",
            "2",
            "--look",
            look,
            "--device",
            "cpu",
            "--no-denoise",
            "--json",
        ];
        if patch {
            args.extend(["--region", "1,2,12,14"]);
        }
        run_cli(
            Command::new(CLI)
                .current_dir(&d)
                .env("NEOBLENDER_DAEMON", "0")
                .env("NB_CACHE_DIR", d.join("cache"))
                .env_remove("NB_AGX_ANALYTIC")
                .env_remove("HB_AGX_ANALYTIC")
                .env("NB_AGX_LUT", path),
            &args,
            success,
        )
    };
    let original = render(&lut, "agx", false, true);
    let profile = &original["artifacts"][0]["details"]["agx_profile"];
    assert!(profile.as_str().unwrap().starts_with("cube-2-"));
    let base = std::fs::read(&output).unwrap();
    std::fs::write(&lut, cube("0 0 1")).unwrap();
    let rejected = render(&lut, "agx", true, false);
    assert!(rejected["error"]["message"]
        .as_str()
        .unwrap()
        .contains("AgX display table"));
    assert!(!d.join("out.png.region-prev.png").exists());
    assert_eq!(std::fs::read(&output).unwrap(), base);
    let same = render(&copy, "agx", true, true);
    assert_eq!(&same["artifacts"][0]["details"]["agx_profile"], profile);
    assert_eq!(std::fs::read(&output).unwrap(), base);
    render(&copy, "standard", false, true);
    let standard = std::fs::read(&output).unwrap();
    render(&lut, "standard", true, true);
    assert_eq!(std::fs::read(&output).unwrap(), standard);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn region_render_lays_into_the_last_render_and_reverts() {
    let d = std::env::temp_dir().join(format!("nb-region-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    // Matching the sample count requires a saved render record. Give these child processes
    // their own writable cache even when the home directory is read-only.
    let run = |args: &[&str], success| run_cli(Command::new(CLI).env("NB_CACHE_DIR", d.join("cache")), args, success);
    let (src, out) = (d.join("scene.nb"), d.join("out.png"));
    let scene = |color: &str| {
        format!(
            "env(\"studio_softbox\")\nfloor = plane(4, 4) | mat(\"concrete\")\n\
             a = box(0.6, 0.6, 0.6) | ground() | move(-0.5, 0, 0) | mat(\"car_paint\", color={color})\n\
             b = sphere(0.3) | ground() | move(0.6, 0, 0) | mat(\"gold\")\n\
             cam(\"c\", pos=(0, -3, 1.4), target=(0, 0, 0.3), lens=40)\n"
        )
    };
    std::fs::write(&src, scene("#d81c28")).unwrap();
    let (s, o) = (src.to_str().unwrap(), out.to_str().unwrap());
    let base = [
        "eval",
        s,
        "--pathtrace",
        o,
        "-W",
        "160",
        "-H",
        "120",
        "-s",
        "4",
        "--device",
        "cpu",
        "--json",
    ];
    let with = |extra: &[&'static str]| [&base[..], extra].concat();
    run(&with(&["--seed", "4294967295"]), true);
    let seeded = std::fs::read(&out).unwrap();
    let conflict = run(&with(&["--seed", "4294967294", "--region", "10,10,40,30"]), false);
    assert!(conflict["error"]["message"].as_str().unwrap().contains("seed"));
    assert_eq!(std::fs::read(&out).unwrap(), seeded);
    assert!(!neoblender_render::region::prev_path(&out).exists());

    run(&base, true);
    let full = std::fs::read(&out).unwrap();

    // Refused without touching the last render.
    for (extra, want) in [
        (&["-s", "8"][..], "samples"),
        (&["-W", "200", "--region", "0,0,10,10"][..], "is 160x120"),
        (&["--region", "1,2,3"][..], "x,y,w,h"),
    ] {
        let args: Vec<&str> = if extra.contains(&"--region") {
            with(extra)
        } else {
            with(&[extra, &["--region", "10,10,40,30"]].concat())
        };
        let e = run(&args, false);
        let msg = e["error"]["message"].as_str().unwrap();
        assert!(msg.contains(want), "{extra:?}: {msg}");
        assert_eq!(std::fs::read(&out).unwrap(), full);
    }
    assert!(
        run(&["eval", s, "--region", "1,1,4,4", "--json"], false)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--pathtrace")
    );

    // A changed material, re-rendered in the region only.
    std::fs::write(&src, scene("#1c6cd8")).unwrap();
    let v = run(&with(&["--region", "0.1,0.25,0.4,0.5"]), true);
    let art = &v["artifacts"][0]["details"];
    assert_eq!(art["region"], serde_json::json!([16, 30, 64, 60]));
    assert!(art["changed_pixels"].as_u64().unwrap() > 0, "{art}");
    let composite = std::fs::read(&out).unwrap();
    assert_ne!(composite, full);
    assert!(d.join("out.png.region-prev.png").exists());

    // --revert swaps the region back (no scene needed), and again.
    let r = run(&["eval", "--pathtrace", o, "--revert", "--json"], true);
    assert_eq!(
        r["artifacts"][0]["details"]["reverted"],
        serde_json::json!([16, 30, 64, 60])
    );
    let px = |b: &[u8]| neoblender_render::decode_reference(b).unwrap().rgba;
    assert_eq!(px(&std::fs::read(&out).unwrap()), px(&full));
    run(&["eval", "--pathtrace", o, "--revert", "--json"], true);
    assert_eq!(px(&std::fs::read(&out).unwrap()), px(&composite));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn frame_guard_matches_exported_vertices_and_protects_all_outputs() {
    let dir = std::env::temp_dir().join(format!("nb-frame-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("input.nb");
    std::fs::write(&src, include_str!("fixtures/hinge.nb")).unwrap();
    let outputs = ["obj", "stl", "3mf", "glb", "usda"].map(|ext| dir.join(format!("snap.{ext}")));
    let invoke = |f, pass| {
        let mut args = vec![
            "eval",
            src.to_str().unwrap(),
            "--frame",
            f,
            "--json",
            "--lint",
            "--require-expect",
        ];
        for p in &outputs {
            args.extend(["--out", p.to_str().unwrap()]);
        }
        run(&args, pass)
    };
    for p in &outputs {
        std::fs::write(p, b"old").unwrap();
    }
    for f in ["0", "2.5"] {
        let v = invoke(f, false);
        assert_eq!(v["error"]["code"], "EXPECT");
        for p in &outputs {
            assert_eq!(std::fs::read(p).unwrap(), b"old");
        }
    }
    let ok = invoke("10", true);
    assert_eq!(ok["frame"], 10.);
    assert_eq!(ok["summary"]["objects"]["pin"]["pos"][0], 1.);
    assert_eq!(ok["lint"]["report"]["contacts"].as_array().unwrap().len(), 1);
    assert_eq!(ok["expect"]["passed"], 3);
    assert_eq!(ok["expect"]["results"][0]["frame"], 0.);
    for (i, format) in ["obj", "stl", "3mf", "glb"].iter().enumerate() {
        let rb = &ok["artifacts"][i]["readback"];
        assert_eq!(rb["format"], *format);
        assert_eq!(rb["clean"], true, "{rb}");
        assert_eq!(rb["frame"], if *format == "glb" { 0. } else { 10. });
        assert_eq!(rb["tris"], rb["file_tris"]);
    }
    for p in &outputs[..2] {
        let mesh = neoblender_export::import_mesh(p).unwrap();
        assert!((mesh.aabb().min.x - 0.9).abs() < 1e-5);
        assert!((mesh.aabb().max.z - 0.1).abs() < 1e-5);
    }
    let held = std::fs::read(&outputs[3]).unwrap();
    let static_pose = std::fs::read(&outputs[2]).unwrap();
    let mut rest = vec!["eval", src.to_str().unwrap(), "--json"];
    for p in &outputs {
        rest.extend(["--out", p.to_str().unwrap()]);
    }
    run(&rest, true);
    assert_eq!(held, std::fs::read(&outputs[3]).unwrap());
    assert_ne!(static_pose, std::fs::read(&outputs[2]).unwrap());
    let mesh = neoblender_export::import_mesh(&outputs[1]).unwrap();
    assert!((mesh.aabb().max.z - 1.1).abs() < 1e-5);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn require_expect_protects_existing_artifacts() {
    let d = std::env::temp_dir().join(format!("nb-guard-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("guard.nb");
    let dst = d.join("out.glb");
    let args = [
        "eval",
        src.to_str().unwrap(),
        "--require-expect",
        "--out",
        dst.to_str().unwrap(),
        "--json",
    ];
    std::fs::write(&dst, b"previous version").unwrap();
    for code in ["a = cube(1)", "a = cube(1)\nexpect(\"size\", a, x=2)"] {
        std::fs::write(&src, code).unwrap();
        let report = run(&args, false);
        assert_eq!(report["error"]["code"], "EXPECT");
        assert_eq!(report["artifacts"], serde_json::json!([]));
        if code.contains("expect") {
            assert_eq!(report["expect"]["failed"], 1);
        }
        assert_eq!(std::fs::read(&dst).unwrap(), b"previous version");
    }
    std::fs::write(&src, "a = cube(1)\nexpect(\"size\", a, x=1)").unwrap();
    let ok = run(&args, true);
    assert_eq!(ok["expect"]["passed"], 1);
    assert!(std::fs::read(&dst).unwrap().starts_with(b"glTF"));
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn oversized_ik_stops_before_replacing_output_then_exports_a_short_cut() {
    let dir = std::env::temp_dir().join(format!("nb-ik-budget-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("long.nb");
    let file = dir.join("motion.glb");
    let args = [
        "eval",
        input.to_str().unwrap(),
        "--out",
        file.to_str().unwrap(),
        "--json",
    ];
    let arm = include_str!("../../../examples/03_robot_arm_ik.nb");
    std::fs::write(&file, b"existing asset").unwrap();
    for end in [349525, u32::MAX] {
        std::fs::write(&input, format!("{arm}\ntimeline(end={end})\n")).unwrap();
        let err = run(&args, false);
        assert!(err["error"]["message"].as_str().unwrap().contains("IK bake exceeds"));
        assert_eq!(std::fs::read(&file).unwrap(), b"existing asset");
    }
    std::fs::write(&input, format!("{arm}\ntimeline(start=4294967285,end=4294967295)\n")).unwrap();
    let doc = run(&args, true);
    let motion = &doc["artifacts"][0]["readback"]["animation"];
    assert_eq!(motion["file_channels"], 3);
    assert_eq!(motion["checked_keys"], 33);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn arm_motion_matches_between_cli_and_mcp() {
    use std::io::Write;
    use std::process::Stdio;
    let d = std::env::temp_dir().join(format!("nb-ik-parity-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/03_robot_arm_ik.nb");
    let cli = d.join("cli.glb");
    let mcp = d.join("mcp.GLB");
    let r = run(
        &["eval", src.to_str().unwrap(), "--out", cli.to_str().unwrap(), "--json"],
        true,
    );
    let rb = &r["artifacts"][0]["readback"];
    assert_eq!(rb["clean"], true, "{rb}");
    let motion = &rb["animation"];
    assert_eq!(motion["expected_channels"], 3);
    assert_eq!(motion["file_channels"], 3);
    assert_eq!(motion["checked_keys"], 183);
    assert_eq!(motion["end_seconds"], 2.0);
    let mut child = Command::new(CLI)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let req = serde_json::json!({"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"nb_eval","arguments":{
        "code":std::fs::read_to_string(src).unwrap(),"out":[mcp],"reset":true
    }}});
    writeln!(child.stdin.take().unwrap(), "{req}").unwrap();
    let reply: Value = serde_json::from_slice(&child.wait_with_output().unwrap().stdout).unwrap();
    assert!(reply["result"]["isError"].is_null(), "{reply}");
    assert_eq!(std::fs::read(cli).unwrap(), std::fs::read(mcp).unwrap());
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn transparent_pathtrace_preserves_alpha_regions_and_rejects_mixed_films() {
    let root = std::env::temp_dir().join(format!("nb-cutout-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("plate.png");
    let script = root.join("part.nb");
    let draw = |x: f32| {
        std::fs::write(
            &script,
            format!(
                r#"
env("studio_softbox",strength=.8)
orb = sphere(.6,24,12) | move({x},0,0) | mat("chrome")
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=42)
"#
            ),
        )
        .unwrap();
    };
    let render = |extra: &[&str], ok: bool| {
        let mut cmd = Command::new(CLI);
        cmd.current_dir(&root)
            .env("NEOBLENDER_DAEMON", "0")
            .env("NB_DISABLE_METAL", "1")
            .env("NB_OIDN_DEVICE", "cpu")
            .env("NB_ADAPTIVE", "0")
            .env("NB_CACHE_DIR", root.join("cache"));
        run_cli(
            &mut cmd,
            &[
                &[
                    "eval",
                    "part.nb",
                    "-W",
                    "96",
                    "-H",
                    "64",
                    "-s",
                    "8",
                    "--no-denoise",
                    "--json",
                ][..],
                extra,
            ]
            .concat(),
            ok,
        )
    };
    let read = |name: &str| {
        neoblender_render::decode_reference(&std::fs::read(root.join(name)).unwrap())
            .unwrap()
            .rgba
    };
    let plate = ["--pt", "plate.png", "--transparent"];
    let replace = ["--region", "8,8,80,48"];
    draw(0.);
    let info = render(&plate, true);
    let d = &info["artifacts"][0]["details"];
    assert_eq!(d["transparent"], true);
    assert_eq!(d["device"], "cpu");
    let before = read("plate.png");
    assert!(before.chunks_exact(4).any(|p| p[3] == 255));
    assert!(before.chunks_exact(4).any(|p| p[3] > 0 && p[3] < 255));
    assert_eq!(&before[..4], &[0; 4]);
    let original = std::fs::read(&path).unwrap();
    for extra in [
        vec!["--pt", "plate.png", "--region", "8,8,80,48"],
        vec!["--pt", "plate.png", "--transparent", "--device", "gpu"],
        vec!["--pt", "plate.png", "--transparent", "--lightmix", "mix.exr"],
        vec!["--pt", "plate.png", "--transparent", "--revert"],
        vec!["--transparent", "--render", "other.png"],
        vec!["--contact-shadow", "-.6,.4,.8", "--pt", "plate.png"],
    ] {
        let fail = render(&extra, false);
        assert!(fail.to_string().contains("transparent"), "{fail}");
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
    assert!(!root.join("mix.exr").exists());
    assert!(!root.join("other.png").exists());
    draw(0.32);
    let patch = render(&[&plate[..], &replace].concat(), true);
    assert_eq!(patch["artifacts"][0]["details"]["transparent"], true);
    let after = read("plate.png");
    assert_ne!(after, before);
    render(&["--transparent", "--pt", "full.png"], true);
    assert_eq!(after, read("full.png"));
    render(&["--revert", "--pt", "plate.png"], true);
    assert_eq!(before, read("plate.png"));
    render(&["--pt", "opaque.png"], true);
    assert!(read("opaque.png").chunks_exact(4).all(|p| p[3] == 255));
    let fail = render(
        &[
            "--transparent",
            "--pt",
            "plate.png",
            "--over",
            "opaque.png",
            "--region",
            "8,8,80,48",
        ],
        false,
    );
    assert!(fail.to_string().contains("transparent"));
    assert_eq!(before, read("plate.png"));
    for invalid in [
        &["--contact-shadow"][..],
        &["--contact-shadow", "0,-1,.5"],
        &["--contact-shadow", "0,.5"],
        &["--contact-shadow", "-.6,.5,1,0"],
        &["--contact-shadow", "NaN,2,.5"],
        &["--contact-shadow", "0,1,2"],
        &["--contact-shadow", "0,1,1.00000001"],
        &["--contact-shadow", "0,1,-1e-90"],
        &["--contact-shadow", "0,1e-90,1"],
        &["--contact-shadow", "0,1,1", "--contact-shadow", "0,1,1"],
    ] {
        let failed = render(&[&plate[..], invalid].concat(), false);
        assert!(failed.to_string().contains("--contact-shadow"), "{failed}");
        assert_eq!(before, read("plate.png"));
    }
    // The virtual receiver is close enough to the sphere to contribute
    // to the uncovered silhouette without reaching the frame boundary.
    std::fs::write(
        &script,
        r#"
orb = sphere(.45,24,12) | move(0,0,.46) | mat("chrome")
cam("hero",pos=(.4,-5,2.7),target=(0,0,.45),lens=42)
"#,
    )
    .unwrap();
    let shade = ["--contact-shadow", "0,.32,.75"];
    let args = [&plate[..], &shade].concat();
    let full = render(&args, true);
    let details = &full["artifacts"][0]["details"];
    assert_eq!(details["contact_shadow"]["opacity"], 0.75);
    let shaded = read("plate.png");
    render(&["--transparent", "--pt", "bare.png"], true);
    assert_ne!(shaded, read("bare.png"));
    for shadow in [
        &[][..],
        &["--contact-shadow", "0,.32,.76"],
        &["--contact-shadow", "0,.31,.75"],
        &["--contact-shadow", ".1,.32,.75"],
    ] {
        let failed = render(&[&plate[..], shadow, &replace].concat(), false);
        assert!(failed.to_string().contains("--contact-shadow"), "{failed}");
        assert_eq!(shaded, read("plate.png"));
    }
    let moved = std::fs::read_to_string(&script)
        .unwrap()
        .replace("move(0,0,", "move(.27,0,");
    std::fs::write(&script, moved).unwrap();
    render(&[&args[..], &replace].concat(), true);
    render(&[&["--pt", "full.png", "--transparent"][..], &shade].concat(), true);
    assert_ne!(read("plate.png"), shaded);
    assert_eq!(read("plate.png"), read("full.png"));
    render(&["--revert", "--pt", "plate.png"], true);
    assert_eq!(read("plate.png"), shaded);
    std::fs::remove_dir_all(root).unwrap();
}
