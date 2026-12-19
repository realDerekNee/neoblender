# Blender production stills on Metal

This is an experimental evaluated-scene bridge and a benchmark for the new NeoBlender path tracer. Run it from this repository's root on a Mac. It never runs Python embedded in a downloaded file. The bridge does not add .blend loading to the normal application.

## Source files and credits

The [Blender demo index](https://www.blender.org/download/demo-files/) lists the following files and licenses. No scene files, maps, generated renders or local paths are needed in git.

| Scene | Author and license as listed by Blender | Put under target/scenes |
| --- | --- | --- |
| [Classroom](https://www.blender.org/download/demo/test/classroom.zip) | Christophe Seux, CC0 | Unpack with linked assets at classroom/classroom.blend |
| [Monster Under The Bed](https://www.blender.org/download/demo/cycles/monster_under_the_bed_sss_demo_by_metin_seven.blend) | Metin Seven, based on a 2D concept by Blake Stevenson, CC BY | monster_under_the_bed_sss_demo_by_metin_seven.blend |
| [Italian Flat](https://download.blender.org/demo/cycles/flat-archiviz.blend) | Flavio Della Tommasa, CC BY | flat-archiviz.blend |
| [Animal Fur Examples](https://www.blender.org/download/demo/geometry-nodes/hair_nodes-animal_fur_examples.blend) | Simon Thommes, Blender Studio, CC0 | hair_nodes-animal_fur_examples.blend |

Our renders use the saved frame and camera, normalized film settings, different sampling and denoising, and the approximations below. Retain the original credits, links and a description of these changes with shared renders. The original Italian Flat file references an unavailable external three-lobe-vee.ies file. The two engines handle this differently.

## Reproduction

The measured setup used Blender 5.3 at /Applications/Blender.app, Metal RT, release Rust and a Python environment with NumPy, SciPy and Pillow. The compare sheet uses macOS Hiragino Sans GB. Use the repository's normal OIDN and AgX setup. Check agx_exact and the selected devices in the output. Place the repository in a workspace's .worktrees directory or set NB_BENCH_LOCK to the shared lock path. The quiet launcher needs access to the process list and the GPU.

```sh
shasum -a 256 -c bench/production/scenes.sha256
cargo build --release -j 2 -p neoblender-render --example production
cargo test --release -j 2 -p neoblender-render --lib contact_pair -- --test-threads=2
python3 bench/production/test_score.py

# One launcher at a time. Allow other work between invocations.
python3 bench/production/run.py capture classroom monster flat fur --round r5 --height 360
python3 bench/production/run.py cycles classroom monster flat fur --round r5 --height 360 --passes 32
python3 bench/production/run.py cycles classroom monster flat fur --round r5 --height 360 --passes 64r --chunks 16
python3 bench/production/run.py neo classroom monster flat fur --round r5 --height 360 --passes 32,16
python3 bench/production/run.py neo fur --round r5 --height 360 --passes 20
python3 bench/production/run.py neo classroom flat monster --round r5 --height 360 --passes 64
python3 bench/production/run.py neo classroom monster flat fur --round r5 --height 360 --passes 64r --chunks 16
python3 bench/production/score.py r5 1024 target/reports
```

Use fresh alphanumeric round names for different setups. If a round has no Cycles data, score.py uses the r1 Cycles set at the same dimensions. For the smaller comparison, omit --height (180 px), use 8,32,64 for the Cycles trials and 16,32,64 for NeoBlender. Rounds 2 through 4 used 8 × 256 raw samples for Cycles and 16 × 128 for NeoBlender. Round 4 additionally measured 20 samples for fur and 128,256 for both interiors. Round 1 used 256 raw samples and predates preparation and camera fixes. NB_PRODUCTION_ONESHOT=1 selects the legacy call path for diagnosis. It omits all prepared-only controls. Reproducing historical timings needs the corresponding historical code and capture.

For an independent seed check, capture monster and fur into rounds check7 and check83 at height 360 and pass --seed 7 and --seed 83 respectively to both trial launchers. Keep the 1024-sample r5 references fixed. The extra runs use 32 samples for both Cycles scenes and for the NeoBlender monster, and 16 samples for NeoBlender fur. Run python3 bench/production/check_seeds.py target/reports to compare the three quality coordinates for each matched seed.

Release tests include an ignored 16 × 16 Metal regression for clipping, retained textures, limits and cache eviction. Obtain the test binary from the cargo test output and run it with python3 bench/core/quiet.py NB_RENDER_CORE=1 followed by that path and --ignored prepared_textures_survive_eviction --test-threads=1.

## Measurement and limits

- run.py uses bench/core/quiet.py, low process priority, three Blender and Rayon threads, fault detection, one GPU lease per job, a timeout, a six-million-triangle export limit and pauses between raw chunks. High-resolution jobs are capped at 64 samples per chunk. Start with a single small scene. Do not use this exporter to flatten arbitrarily large instance forests.
- capture.py evaluates the RENDER graph with a custom Blender render engine. geometry.bin is little-endian f32 xyz, corner normal and UV per vertex. Blocks are keyed by material. Curves become eight camera-facing segments per strand with root UV and quantized length. Unlit material inputs are sampled onto 384 × 384 UV tiles using CPU Cycles. A separate empty-world pass can convert a world shader. Neither the camera image, direct light, shadows nor the Cycles reference enters the NeoBlender renderer.
- The Rust example decodes this snapshot and traces on Metal with NB_RENDER_CORE=1. PreparedMetalStill retains geometry and textures only. Rebuild after any edit. Optional profiles support shifted cameras, primary near clipping, rectangular roll, linear lamp range, path limits and reflective panes. Chord transmission covers a single direct-light estimate at a surface exit. Fiber scattering uses a diffuse cylinder and an approximate reflectance conversion. These are experimental approximations. Read audit.json, scene.json and the scene-specific notes before interpreting a result. The Classroom window-card approximation and Blackman-Harris filter still differ from Cycles' sky and Gaussian filter.
- Both paths retain the camera, exposure and aspect, use AgX without a look, and disable compositing, sequencing, border, dither and transparent film. Timed trials include rendering and denoising, with one initial frame followed by three renders at seed 42. The median of the last three excludes the initial scene preparation and saved PNG. Cycles includes Blender's render invocation. NeoBlender excludes snapshot generation, binary decoding, and startup. Capture and load timings are separate. These are warm still measurements, not end-to-end animation or application timings. Cycles adaptive sampling is off. The NeoBlender trial cap uses its 0.01 adaptive policy, with effective minimums set by the renderer. Raw references disable both denoising and adaptive sampling.
- Each independent reference starts at seed 117. Raw chunks are averaged in linear RGB (Cycles float EXR, NeoBlender float AOV) in f64, then display transformed once. Duplicate and nonfinite chunks are rejected. A guard prevents the Classroom seed animation from overriding the chosen seeds.
- Score the displayed RGB8 channels with PSNR, 7 × 7 sample SSIM, and PSNR on the highest decile of local residual energy in that engine's reference. A measured budget qualifies only if all three match or beat Cycles at 32 samples against its own reference. The gate sheet uses the fastest qualifying time or marks the highest tested setting as failed. Separately inspect the two high-sample images and their absolute difference. A sampling match alone cannot establish equivalent appearance. A white frame can converge perfectly while being completely wrong. Reference noise, different masks, one trial seed and small images limit the conclusion.
