<!-- results:hero -->
<p align="center">
  <img src="docs/images/readme/hero-en.jpg" width="100%" alt="NeoBlender ran at 3.7× Cycles speed on the fastest scene in this test. Spring (Blender Studio), frame 5, 2164×1080. NeoBlender on the left took 3.5 s, Cycles on the right took 12.8 s.">
</p>

<p align="center">Spring used 32 Cycles samples per pixel with adaptive sampling and denoising off. We denoised both sides after timing. <a href="docs/images/readme/compare-en.jpg">View before denoising</a></p>
<!-- /results:hero -->

<h3 align="center">A path tracer for AI agents, timed scene by scene against Blender Cycles.</h3>

<p align="center"><a href="README.zh-CN.md">简体中文</a> · <a href="#quickstart">Quickstart</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#features">Features</a> · <a href="SKILL.md">Agent skill</a> · <a href="docs/ARCHITECTURE.md">Architecture</a></p>

<!-- results:scoreboard -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/scoreboard-en-dark.svg">
  <img src="docs/images/readme/scoreboard-en-light.svg" width="100%" alt="Faster than Blender Cycles at equal image quality on 5 of 10 scenes. Spring 3.68×, Phone 2.12×, Classroom 1.24×, Monster 1.24×, Junk Shop 1.04×, Perfume: 200% detail check failed, Barcelona Pavilion: noise and bias over the limit, Lone Monk: slower, noise and bias over the limit, Racing car: incomplete (unsupported compositor inputs), Scanlands: incomplete (unsupported geometry queries).">
</picture>
<!-- /results:scoreboard -->

<!-- results:compare -->
<!-- /results:compare -->

<!-- results:records -->
<!-- /results:records -->

<!-- results:firstframe -->
<!-- /results:firstframe -->

<!-- results:film -->
<!-- /results:film -->

<p align="center"><a href="#how-this-build-was-measured">How we measure →</a></p>

## What it is

NeoBlender combines a command-line tool, an MCP server and an HTTP worker in a single Rust binary. It builds watertight meshes, rigs and keyframed animation, and renders them with a path tracer that follows Blender Cycles' shading, on an Apple GPU (Metal), an NVIDIA GPU (OptiX + CUDA) or the CPU.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/readme/flow-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/readme/flow-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/flow-dark.svg">
  <img src="docs/images/readme/flow-light.svg" width="100%" alt="Three ways in: the NeoBlender DSL (.nb), your bpy scripts (.py, run natively) or a live three.js page (WebGL capture). One scene IR: mesh kernel, rigs, animation, lint. Out: images and video (PNG, MP4/GIF, SVG drawings), 3D files (.glb, .usda, .obj, .stl, .3mf) and native .blend through Blender (optional).">
</picture>

**Who it is for**

- **AI agents** (Claude Code, Codex and others) that need to make 3D: product shots, mechanical parts, interiors, animated explainers, previs. Every command answers in JSON, and the built-in lint tells the agent whether its mesh is watertight, whether parts touch, and whether the camera frames them, before anything is rendered.
- **Teams with bpy scripts and render jobs** that want them faster, headless and without a GUI process to babysit.
- **Render pipelines on NVIDIA or Apple hardware** that want Cycles-like images in a fraction of the time.

**Made with NeoBlender**, one command each:

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/images/readme/work-product.jpg" alt="A cream jar, a frosted dropper bottle and a sage tube on stone and plaster podiums, crossed by a slice of window light."><br><sub><b>Skincare still life in window light</b><br>1600×1000, 256 spp · <b>5.5 s</b> on an M4 Pro</sub></td>
    <td width="50%" align="center"><img src="docs/images/readme/work-interior.jpg" alt="A minimal living room with a sofa, floor lamp and round table; low sun through a tall window throws light patches on the oak floor and wall."><br><sub><b>Sunlit living room</b><br>1600×1000, 64 spp · <b>1.9 s</b> on an M4 Pro</sub></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="docs/images/readme/work-machine.jpg" alt="An open planetary gearbox in brushed aluminium on a dark plate, with a lime accent ring on the sun gear and the lid set aside."><br><sub><b>Planetary gearbox, brushed aluminium</b><br>1600×1000, 64 spp · <b>0.9 s</b> on an M4 Pro</sub></td>
    <td width="50%" align="center"><img src="docs/images/readme/work-robot.jpg" alt="A white industrial robot arm on a graphite base reaching into a fixture of glass blocks, dark studio."><br><sub><b>Industrial robot arm, Blender-matched IK</b><br>1600×1000, 64 spp · <b>2.4 s</b> on an M4 Pro</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img width="50%" src="docs/images/readme/work-arch.jpg" alt="A flat-roofed glass pavilion with a wooden core, mirrored in a reflecting pool under a dusk sky."><br><sub><b>Glass pavilion at dusk</b><br>1600×1000, 64 spp · <b>2.3 s</b> on an M4 Pro</sub></td>
  </tr>
</table>

Each image is one `neoblender eval` command; the time is the whole command (process start, modeling, path trace, denoise, PNG), median of 3 cold runs on a Mac mini M4 Pro (Metal). Scenes and commands: [docs/images/readme/scenes](docs/images/readme/scenes).

## Why NeoBlender

| | Headless Blender | NeoBlender |
|---|---|---|
| **Render time at equal quality** | Cycles = 1× | <!-- results:why-inline -->faster at equal quality on 5 of 10 scenes ([benchmarks](#benchmarks))<!-- /results:why-inline --> |
| **Start-up** | a Blender process per job, or a daemon you manage | `neoblender daemon` keeps the GPU warm (flange render 82.0 → 50.6 ms) |
| **Output for an agent** | text logs | one JSON document per command: artifacts with paths and sizes, lint, error code and repair hint |
| **Agent interfaces** | your own wrapper around `blender -b --python` | CLI `--json`, MCP server (5 tools, about 1,370 schema tokens), HTTP worker, [SKILL.md](SKILL.md), [GBNF grammar](grammar/neoblender.gbnf) |
| **Code an agent writes** | bpy, 532–785 tokens per task | DSL, 177–244 tokens per task, 98.6–100% first-try pass |
| **Existing bpy scripts** | run | run natively when supported (346/363), 1.04–4.63× faster than a warm Blender; anything else goes to real Blender automatically |
| **Blender compatibility** | — | Cycles-matched shading (converged images agree to 52–58 dB), Blender's IK to < 0.001 mm, native `.blend` export for hand edits |
| **GUI** | yes, not needed headless | none; Blender is optional |

## Quickstart

Needs stable Rust and Python 3 (on macOS, Xcode or the Command Line Tools). Blender 5.x is optional: it is used for `.blend` export, Cycles renders and bpy scripts NeoBlender cannot run natively. FFmpeg is needed for MP4.

**1. Build**

```bash
git clone --branch main https://github.com/realDerekNee/neoblender.git
cd neoblender
# On macOS select the SDK matched to the active developer toolchain.
if [ "$(uname -s)" = Darwin ]; then export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"; fi
cargo build --release -p neoblender-cli --bin neoblender
export PATH="$PWD/target/release:$PATH"
neoblender doctor        # GPU backend, denoisers, Blender, AgX LUT
```

NeoBlender uses Metal on Apple silicon and the CPU elsewhere. For NVIDIA GPUs (Linux, Windows), build with `--features cuda`; see [docs/NVIDIA.md](docs/NVIDIA.md).

**2. Render your first image**

```bash
mkdir -p out
neoblender eval examples/02_studio_product_turntable.nb --pathtrace out/turntable.png -W 1280 -H 720 -s 16
```

Then write a scene of your own. The DSL describes parts and where they sit, not vertices:

```bash
cat > out/quick.nb <<'NB'
units("m")
base = box(1.4, 0.8, 0.12) | bevel(0.02) | ground() | material("walnut")
part = box(0.7, 0.5, 0.12) | cut(cyl(0.09, 0.4, segs=32), at=[(-0.2,0,0),(0.2,0,0)]) | bevel(0.008) | on(base) | material("brushed_steel")
glass = sphere(0.16) | on(part) | material("clear_glass")
env("studio_softbox", strength=1.2)
cam("hero", frame="all", angle=(38,25), fill=0.8)
timeline(fps=24, frames=48)
turntable(part, 0..48, deg=180)
NB
neoblender eval out/quick.nb --lint --json --out out/quick.glb --pathtrace out/quick.png -W 960 -H 540 -s 16
neoblender eval out/quick.nb --json --mp4 out/quick.mp4 --mp4-pathtrace -W 640 -H 360 -s 8
```

The first command checks the model (watertight, contacts, framing), exports a `.glb` and path-traces a still; the second path-traces all 49 frames to MP4 (about half a second on an M4 Pro).

**Try three lighting setups from one render**

<table>
<tr><td width="33%"><img src="docs/images/meridian-gold.png" alt="Meridian, Soft gold"></td><td width="33%"><img src="docs/images/meridian-amber.png" alt="Meridian, Amber rim"></td><td width="33%"><img src="docs/images/meridian-violet.png" alt="Meridian, Violet and cyan"></td></tr>
<tr><td align="center">Soft gold</td><td align="center">Amber rim</td><td align="center">Violet and cyan</td></tr>
</table>

The native CLI stores the key, fill, rim and environment lighting for [Meridian](examples/06_meridian_lightmix.nb) in one EXR. After editing the [light settings](examples/06_meridian_edits.jsonl), rerun just the relight command.

```bash
mkdir -p out
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/06_meridian_lightmix.nb \
  --device cpu -W 480 -H 288 -s 96 --look agx-punchy \
  --lightmix out/meridian.exr --exr-compression zip --pathtrace out/original.png
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender relight out/meridian.exr \
  --batch examples/06_meridian_edits.jsonl --out out/looks --json
```

Each line starts from the same capture and produces one file in order, from `edit_0.png` through `edit_2.png`. Use a scalar for brightness or three RGB multipliers to tint a light. Capture again to move a light, change a material or move the camera. See [Light groups](docs/CPU_RENDERING.md#light-groups).

**3. Run a bpy script**

```bash
cat > out/hello_bpy.py <<'PY'
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
block = bpy.context.active_object
bevel = block.modifiers.new("Bevel", "BEVEL")
bevel.width = 0.08
bevel.segments = 4
bpy.ops.object.modifier_apply(modifier="Bevel")

steel = bpy.data.materials.new("Steel")
steel.use_nodes = True
bsdf = steel.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.82, 1.0)
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.25
block.data.materials.append(steel)

bpy.ops.mesh.primitive_plane_add(size=6.0)

bpy.ops.object.light_add(type="AREA", location=(2.0, -2.0, 3.0))
bpy.context.active_object.data.energy = 400.0

bpy.ops.object.camera_add(location=(3.2, -3.2, 2.4), rotation=(1.1, 0.0, 0.785))
bpy.context.scene.camera = bpy.context.active_object
PY
neoblender bpy out/hello_bpy.py --native-only --json --out out/hello.glb --pathtrace out/hello.png -W 640 -H 480 -s 16
```

No Blender is started. `--native-only` makes NeoBlender say why when a script is outside its native subset. For example, a GLB export with a modifier left unapplied would differ from Blender's exporter, so NeoBlender refuses instead of guessing; that is why this script applies its bevel. Drop `--native-only` and such scripts run in real Blender automatically; `--blender-only` forces Blender for a side-by-side check. Also try `neoblender bpy examples/05_bpy_compat.py --native-only --pathtrace out/bpy.png`.

**4. Connect it to an agent**

```bash
# Claude Code: add the MCP server to this project (.mcp.json), then approve it when Claude Code starts
claude mcp add --scope project neoblender -- "$PWD/target/release/neoblender" mcp

# Any other MCP client: command = /path/to/neoblender, args = ["mcp"] (stdio)

# Agents with a shell can call the CLI directly; give them SKILL.md (also: neoblender skill)
neoblender eval out/quick.nb --lint --json --out out/model.glb

# HTTP worker on 127.0.0.1
neoblender serve --port 8765 &
curl -s localhost:8765/health
curl -s -X POST localhost:8765/eval -d '{"code":"part = box(0.6,0.4,0.1) | cut(cyl(0.08,0.3)) | ground()\ncam(\"hero\", frame=\"all\")"}'
curl -s -X POST localhost:8765/render -d '{"mode":"pathtrace","width":640,"height":360,"samples":16}' -o out/http.png

# Many renders in a row: keep one warm process (identical output, fewer milliseconds)
neoblender daemon start
```

The MCP server exposes five tools: `nb_eval` (build, lint, preview and export in one call), `nb_observe` (scene diff, one part's topology/contact/framing, export checks, measurements, comparison with a reference picture), `nb_render` (preview, filmstrip, path trace, Cycles/EEVEE, MP4), `nb_blend` (inspect or write `.blend`, guarded bpy) and `nb_tx` (snapshot / rollback / list / drop / reset). All the commands above were run on a Mac mini M4 Pro for this page.

For repeated edits, use the same MCP, HTTP or npm session and send only the changed DSL with `reset: false`. The first edit measures geometry. Subsequent edits reuse unchanged mesh bounds and topology while checking the current pose, camera and contacts. Snapshots share unchanged geometry and can be restored multiple times. Read the next delta to see what the restore changed. Use `nb_tx` with `{"action":"drop","name":"v1"}` to release a saved version while keeping the live scene.

## Benchmarks

### All ten scenes from the December 21 test

Five scenes passed the image checks and ran faster. Three missed a quality threshold and two did not finish. The ratios below describe warm frames on the archived build. **Cycles settings varied by scene.** The table does not predict speed with both renderers' default settings. See the [recorded settings](#how-this-build-was-measured).

<!-- results:suite-table -->
| Scene | Cycles | NeoBlender | Speed-up at equal quality, or why not |
|---|---:|---:|---|
| Spring (Blender Studio production scene) | 12.8 s | 3.5 s | **3.68×** |
| Phone (Product lighting and highlights) | 1,507 ms | 712 ms | **2.12×** |
| Classroom (Indirect indoor light) | 3.0 s | 2.4 s | **1.24×** |
| Monster (Fur and scene lighting) | 1,917 ms | 1,550 ms | **1.24×** |
| Junk Shop (Blender Studio production scene) | 2.4 s | 2.3 s | **1.04×** |
| Perfume (Glass, shadows and reflections) | — | — | 200% detail check failed |
| Barcelona Pavilion (Architecture, daylight and glass, untuned) | — | — | noise and bias over the limit |
| Lone Monk (Interior and exterior exposure, untuned) | — | — | slower, noise and bias over the limit |
| Racing car (Automotive paint and reflections, untuned) | — | — | incomplete (unsupported compositor inputs) |
| Scanlands (Landscape and terrain, untuned) | — | — | incomplete (unsupported geometry queries) |

**Machine**: Mac mini M4 Pro (20-core GPU, 64 GB). **Engines**: NeoBlender Metal vs Cycles Metal, Blender 5.3.0. **Equal-quality bar**: same high-sample Cycles reference, noise no higher than Cycles and bias ≤2% (≤3% per channel). **Build**: FREEZE-2 `9ef956ac45db03830974ec944cadf104a9fc4a34` (`explore/renderer-integrated`), every scene on the same machine in the same batch.
<!-- /results:suite-table -->

<!-- results:scene-credits -->
**Scene credits and licences**

- Spring: © Blender Foundation | cloud.blender.org/spring, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://studio.blender.org/projects/spring/pages/about/)
- Classroom: by Christophe Seux, [CC0](https://creativecommons.org/publicdomain/zero/1.0/), [source](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- Monster: Monster Under the Bed by Metin Seven, based on 2D concept art by Blake Stevenson, CC BY, [source](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- Junk Shop: The Junk Shop by Alex Treviño, original concept by Anaïs Maamar, CC BY, [source](https://download.blender.org/archive/gallery/blender-splash-screens/blender-2-81/)
- Barcelona Pavilion: Barcelona Pavillion, archviz demo from eMirage, CC BY, [source](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- Lone Monk: Lone Monk by Carlo Bergonzini / Monorender, CC BY, Lone Monk .blend, README text block: “CC-BY | Creator: Carlo Bergonzini / Monorender”
- Racing car: Racing Car by Pokedstudio, CC BY-SA, [source](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)
- Scanlands: Scanlands by Piotr Krynski, CC BY-SA, [source](https://web.archive.org/web/20250529132156/https://www.blender.org/download/demo-files/)

We cropped, denoised, combined and labelled two renders of the same Spring frame for the banner. We measured image quality before this processing.
<!-- /results:scene-credits -->

### How this build was measured

- **Four project scenes.** [Spring](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/spring/cycles/result.json), [Junk Shop](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/junk/cycles/result.json), [Classroom](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/classroom/cycles/result.json) and [Monster](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/huge/monster/cycles/result.json) used 32 samples per pixel in Cycles with adaptive sampling and render denoising disabled. For these four, the table uses the median of the last two of three runs. [NeoBlender used 12 samples in all four scenes](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/hot.csv). Spring and Junk Shop included project compositing. Classroom and Monster included OIDN denoising.
- **Phone.** [Cycles](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/stills/phone_dark/cycles/record.json) used adaptive sampling at 0.05, a cap of 256 and Open Image Denoise. [NeoBlender](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/final/phone_dark-trials.csv) used a threshold of 0.017, a cap of 144 and denoising. Compare times only within each row.
- **Build and hardware.** The [full report](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/final2/README-DATA.md) covers FREEZE-2 `9ef956ac` on one Mac mini M4 Pro. A single queue serialized GPU work.
- **Equal quality, not equal samples.** Both sides are scored against the same high-sample Cycles reference: NeoBlender's noise may be no higher than Cycles', whole-image bias at most 2 % and at most 3 % per channel.
- **Physics.** FREEZE-2 itself re-ran the physics suite: CPU and Metal, product and strict tiers, 45/45 each, small lights 6/6 each. The fuller audit ran on the previous freeze, FREEZE `556902f7`: 1,000 random scenes against Cycles 5.3 CPU, 979/987 (99.19 %) pass with indirect clamping on (R5 settings) and 929/987 (94.12 %) with clamping off (R6); white furnace 9/9; the fixed-budget spatial check is 7/9 (two refraction images still over the limit).

Reports: `neoblender-renderer/integrated/r14/final2/` (README-DATA.md, TESTS.md) and `explore/physics-audit` `bench/physics/r12/REPORT.md`.

<!-- results:records-table -->
<!-- /results:records-table -->

<!-- results:records-note -->
<!-- /results:records-note -->

### Earlier engine (v0.2-dev): three quality tiers, Apple and NVIDIA

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/chart-speed-dark.svg">
  <img src="docs/images/readme/chart-speed-light.svg" width="100%"
       alt="Bar chart of NeoBlender's speed-up over Cycles at equal quality for six scenes and three quality tiers, on an Apple M4 Pro and on an NVIDIA RTX PRO 6000.">
</picture>

On the RTX PRO 6000 NeoBlender is 3.2–5.7× faster than Cycles at high quality (4.1–6.2× medium, 4.6–7.1× preview). On the Mac it is 5.3–7.4× faster at preview quality and 2.3–4.5× at medium, but only **1.3–2.7×** at high quality. The reason is the denoiser: at 128-sample quality NeoBlender on the Mac needs the high-quality OIDN network, which runs on the CPU (about 0.6 s per 720p frame), while the GPU network it ships for Metal has only OIDN's "fast" weights. On NVIDIA the OptiX denoiser runs on the GPU. Running OIDN's high-quality weights on Metal is the next step.

<details>
<summary>Data table</summary>

| Scene | Mac preview | Mac medium | Mac high | NVIDIA preview | NVIDIA medium | NVIDIA high |
|---|---:|---:|---:|---:|---:|---:|
| Glass (`q01`) | 5.37× | 3.38× | 2.03× | 5.6× | 4.2× | 3.5× |
| Caustics (`q02`) | 5.33× | 3.40× | 1.48× | 5.1× | 4.5× | 5.7× |
| Product turntable | 6.05× | 4.49× | 2.71× | 4.6× | 5.0× | 4.3× |
| Robot arm | 7.38× | 4.20× | 2.23× | 7.1× | 6.2× | 3.5× |
| Precision flange | 7.09× | 3.82× | 2.08× | 5.5× | 4.1× | 3.2× |
| Pavilion | 5.76× | 2.30× | 1.26× | 5.4× | 4.5× | 3.2× |

Mac: Mac mini M4 Pro (14-core CPU, 20-core GPU), NeoBlender Metal vs Cycles Metal (Blender 5.3.0, MetalRT). Glass and caustics: round 16, re-run on the NeoBlender side after the NVIDIA round-5 merge. Turntable, robot arm, flange and pavilion: re-run on 12-16 after their cameras were widened to keep every object in the 16:9 frame and the flange's bolts were seated in their holes (v0.2-dev e7f56da). NVIDIA: RTX PRO 6000 Blackwell (96 GB), NeoBlender OptiX + CUDA vs Cycles OptiX, NVIDIA round 3 (commit 3527c95), with those four scenes' earlier cameras and bolts (not re-run). Example high-tier times on the Mac: turntable 2.04 s vs 5.54 s, robot arm 0.87 s vs 1.93 s, pavilion 1.43 s vs 1.80 s.
</details>

### How the timing is kept fair

- **Equal quality, not equal samples.** Each renderer renders every scene to 16,384 samples per pixel, and each image is scored by its PSNR against the same renderer's own converged image. The three tiers are the PSNR NeoBlender's default settings reach at 4, 16 and 128 samples. For each tier, each renderer gets its fastest setting that reaches it: fixed or adaptive sampling, any of its denoisers (Cycles: OIDN or OptiX; NeoBlender: Metal NN, OIDN or OptiX), with time interpolated on a log scale between measured points.
- **Same machine, both warm.** 1280×720 on both sides. NeoBlender renders in-process; Cycles renders with persistent data inside one Blender process, so neither pays start-up. Mac runs started only when no other process used more than 150% CPU and the load average was below 6; the 12-16 re-run also sampled every 10 s while it ran and redid any run during which another process went above that.
- **The two renderers converge to the same picture.** Converged images agree to 57.9 dB (flange), 56.4 (robot arm), 54.8 (pavilion), 53.1 (glass) and 52.2 dB (caustics). The turntable differs by design (36.6 dB): where the vase sits exactly on the plinth Cycles goes dark, and NeoBlender follows a 10 µm-gap reference instead ([PBR_PARITY.md](docs/PBR_PARITY.md)).
- **The scenes are NeoBlender's own.** All six come from this repository (`bench/scenes/`, `examples/`) and use only what NeoBlender renders natively; complex shader node graphs, hair, particles and other features it hands to Blender are not in the comparison, and there are no third-party or Blender demo scenes yet.
- **Two measurement problems that hurt Cycles were fixed first** (Mac round): Blender 5.x ignores `sample_offset` unless `use_sample_subset` is on, so chunked "16,384-sample" Cycles references were really about 1,024 samples; and Cycles' dithered output, scored against an undithered reference, capped its PSNR at about 53.6 dB. Both fixes raised Cycles' high-tier scores and lowered NeoBlender's speed-ups. The charts show the corrected numbers.

Rerun it: `python3 bench/mac_vs_cycles.py --out DIR` on a Mac, `python3 bench/nvidia_vs_cycles.py --out DIR` on an NVIDIA machine (build steps at the top of each script).

### Same picture as Cycles

<table>
  <tr>
    <td><img src="docs/images/readme/split-q02_caustics.jpg" alt="Caustics scene: left part rendered by Cycles, right part by NeoBlender; the caustic crosses the seam without a visible change."></td>
    <td><img src="docs/images/readme/split-03_robot_arm_ik.jpg" alt="Robot arm scene: left half Cycles, right half NeoBlender."></td>
  </tr>
</table>

Left of the line Cycles, right of it NeoBlender, both converged. The rules NeoBlender follows to match Cycles (GGX multiscatter, glass, layering, light sampling, contact) are written down, with tests, in [docs/PBR_PARITY.md](docs/PBR_PARITY.md). The CPU, Metal and NVIDIA backends render the same image: GPU-vs-CPU parity tests require more than 50 dB.

### Animation

<p align="center"><img src="docs/images/readme/anim-nvidia.jpg" width="80%" alt="Frames 0, 30 and 60 of the turntable animation: NeoBlender at 8 samples, 24.3 ms per frame, next to Cycles at 32 samples, 290 ms per frame."></p>

Animations reuse the scene on the GPU and only refit what moved. On the RTX PRO 6000 the turntable renders at 8 samples in **24.3 ms per frame**; Cycles needs 182 ms per frame for the same quality: **7.5×** (7.2× at 64-sample quality). On the robot arm, Cycles' lowest setting (16 samples) already overshoots NeoBlender's 8-sample quality, so the gain there is at most 9.4×; at 64-sample quality it is 3.9×. On the Mac the 61-frame 640×480 turntable renders in 1.6 s at 12 samples. (The NVIDIA frames show the turntable's earlier, closer camera.) (Cycles' column shows a darker vase base: that is the exact-contact difference described above.)

### Latency

| | Before | Now |
|---|---:|---:|
| First render on a fresh NVIDIA machine (no OptiX cache), turntable / glass / robot arm | 10.5 / 5.6 / 4.6 s | **2.1 / 2.0 / 2.0 s** |
| Mac, one CLI render, cold process vs `neoblender daemon`: flange 640×480, 16 spp | 82.0 ms | **50.6 ms** |
| Same, turntable | 125.7 ms | **73.3 ms** |
| Same, `render` of a saved scene IR | 50.6 ms | **15.4 ms** |

Agents often start in a fresh sandbox, so the cold path matters as much as the warm one. With the daemon running, `eval` and `render` are forwarded to it and produce byte-identical files and JSON.

### Your bpy scripts, natively

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/chart-bpy-dark.svg">
  <img src="docs/images/readme/chart-bpy-light.svg" width="100%"
       alt="Bar chart of wall time per bpy script: NeoBlender native 66 to 82 ms, Blender resident 70 to 379 ms.">
</picture>

Six common scripts, whole command including process start and GLB export, against a Blender that is already warm in its resident daemon (round 15, MacBook, Blender 5.2.3): 1.04–4.63× faster, and the more geometry work, the bigger the gap (plate with holes: 82 vs 379 ms). Coverage over a corpus of 363 unique bpy scripts is **346 (95.3%)**. The corpus is not independent: it is four Claude models' bpy answers to the 24 agent-eval tasks below, plus reference answers and deliberately broken variants. Native support was built against it and there is no held-out set yet, so 95.3% is coverage of what agents write for these kinds of tasks, not of bpy in general. Of the 17 that do not run natively, 16 also fail in real Blender 5.3 (removed operators, the 4.0 `Specular` socket, `Action.fcurves`, broken API use); one is a real gap. Every native pass was audited against real Blender's GLB output. Details in [docs/BPY_COMPAT.md](docs/BPY_COMPAT.md).

### Agents

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/chart-agents-dark.svg">
  <img src="docs/images/readme/chart-agents-light.svg" width="100%"
       alt="Dot plot of first-try pass rate per Claude model, DSL 98.6 to 100 percent vs bpy 90.3 to 94.4 percent; bar chart of code tokens per answer, DSL 177 to 244 vs bpy 532 to 785.">
</picture>

24 tasks (hard-surface modeling, scene assembly, materials/lights/camera, animation including IK), each written in the NeoBlender DSL and in bpy by four Claude models through Claude Code, 3 samples per task. A pass means the code ran, the solid geometry matches the reference (voxel IoU ≥ 0.85), and every probe and check passed (hole radius, fillet vs chamfer, materials, lights, camera, keyframes, IK reach). Harness and full results: [bench/eval](bench/eval/README.md), run `sub_v3`. The tasks and reference answers were written for this project, and SKILL.md and lint were adjusted between runs on failures in these same tasks; the bpy prompt did not change, so its replies were not re-run. Read the DSL-vs-bpy gap as an in-distribution result, not a held-out one.

A fresh Claude Code agent that had only this README, [SKILL.md](SKILL.md) and the binary finished 4 of 4 end-to-end tasks (watertight plate, recovering from a DSL typo, keyframed `.blend` export inspected curve by curve, native bpy), including the `.blend` step inside a sandbox that blocks local sockets. These are the same four tasks whose `.blend` step failed in round 15, re-run once by one model after the fix.

## Features

**Live view**
- `NEOBLENDER_LIVE=share` streams every call to a room on [neoblender.flowith.io](https://neoblender.flowith.io): anyone with the printed link watches the scene being built, part by part, with the agents (Claude Code, Codex) marked where they work and the path-traced pictures as they arrive. Tool answers are unchanged. See [live/README.md](live/README.md).

**Modeling**
- Primitives (`box`, `cyl`, `cone`, `prism`, `sphere`, `torus`, `capsule`, `plane`), `extrude`, `revolve`, `loft`, `tube`, and `load` for `.glb` / `.obj` / `.stl` assets.
- Watertight CSG booleans (`cut`, `union`, `intersect`, `merge`): double precision, dual-BVH, generalized winding number fallback near seams, every result checked for open and non-manifold edges.
- Multi-segment bevel and fillet, also on faces with CSG holes; Loop subdivision; solidify/shell; decimate; mirror; linear and radial arrays; instancing.
- Placement without coordinates (`ground`, `on`, `align`, `beside`, `fit`) and semantic edge selectors (`top_rim`, `sharp`, `vertical`, ...).
- Lint: watertightness, genus, volume, penetrations and floating gaps between parts, camera coverage and clipping, temporal issues in animation; silent when clean.

**Animation and rigging**
- Keyframes with linear, eased, cubic, Bézier, spring, bounce and step interpolation; `turntable`, `orbit_cam`, `dolly_cam`, `follow_path`, `oscillate`.
- Armatures with FK and IK. The IK solver is a re-implementation of Blender's default (legacy) IK: bones match Blender's own IK constraint to < 0.001 mm and < 0.0002° on every frame, pole targets and `chain` length included.
- Skinned meshes with 1–4 bone weights per vertex (from bpy); constraints `track_to`, `copy_location`, `copy_rotation`, `limit_location`, `limit_rotation`.
- Path-traced animation with incremental BVH refit (< 0.3 ms per frame), shutter motion blur and a temporal filter against flicker; MP4 and GIF output; 3×3 filmstrips with motion trails for quick review.

**Materials and rendering**
- Principled BSDF: multiscatter GGX metals and dielectric glass, transmission, clearcoat, emission, alpha, procedural wood / marble / noise / checker / brushed textures with analytic bump, anisotropy and noise node graphs (CPU path).
- Area, sun, point and spot lights; studio, overcast, sunset and neon environments; depth of field; homogeneous fog with spectral MIS; Blender's AgX view transform (uses Blender's LUT when installed).
- Three devices, one image: **Metal** (hardware ray tracing, wavefront or megakernel), **NVIDIA** (OptiX on RT cores + CUDA shading, Turing and newer, Linux and Windows builds), **CPU** (4-wide BVH). Owen-scrambled Sobol sampling and adaptive sampling on all of them.
- Denoisers: a hand-written Metal UNet running OIDN's own weights, Intel OIDN, the OptiX AI denoiser, and an A-Trous fallback.
- A 3 ms CPU studio rasterizer (4-view quad, any camera) for checking geometry before paying for a path trace, and dimensioned 4-view SVG drawings.

**bpy compatibility**
- `neoblender bpy script.py` runs trusted bpy scripts through a strict capture adapter into the same scene IR: primitives, BMesh, modifiers (array, bevel, solidify, decimate, closed-mesh boolean), Principled materials and simple noise node graphs, lights, animated cameras, keyframes and actions, armatures with weights and IK, glTF export.
- Unsupported calls are never emulated silently: the whole script goes to real Blender (or, with `--native-only`, you get the reason). `--check-native` checks a script without exporting; `--ir` saves the scene for `neoblender render`.

**Import and export**
- Pure Rust: `.glb` (PBR, instancing, keyframe and skeletal animation), `.usda`, `.obj`, `.stl`, `.3mf`, PNG, SVG, MP4/GIF (FFmpeg).
- Use `eval --frame 10` to [check and deliver one pose](docs/AGENT_DELIVERY.md#deliver-a-specific-pose). The native OBJ, STL and 3MF writers follow the requested frame, including skinning. `--require-expect` checks the pose before writing. GLB and USDA keep the full timeline.
- Through Blender: native `.blend` (collections, shared meshes, node materials, armatures, IK constraints, F-curve actions), Cycles and EEVEE renders, and `neoblender inspect file.blend` for a compact JSON summary of an existing project.

**three.js interop**
- `neoblender three import <url|dir|index.html>` captures a live WebGL page in headless Chrome: evaluated geometry, animation, image maps, camera background, light replay and fog, into the same IR. Render it with the path tracer or export it; `neoblender three export` writes a viewer. Features it cannot reproduce are listed in the capture, not approximated quietly. See [interop/three](interop/three/README.md).

**Command line and resident process**
- One binary: `eval`, `render`, `bpy`, `three`, `inspect`, `blender`, `daemon`, `doctor`, `mcp`, `serve`.
- `neoblender daemon start` keeps the GPU, kernels and denoiser warm; `eval`/`render` are forwarded to it when it is the same build with the same settings, otherwise they run in-process. `NEOBLENDER_DAEMON=auto` starts one on demand.

**Agent integration**
- `--json` on every command: one stdout document (`schema: "neoblender-cli-v1"`), artifacts with real paths, byte counts and render statistics, error codes with a repair hint, partial artifacts kept when a later step fails.
- MCP server (`neoblender mcp`, 5 fused tools, about 1,370 schema tokens), HTTP worker (`neoblender serve`: `/health`, `/eval`, `/observe`, `/render`), transactional snapshot and rollback.
- [SKILL.md](SKILL.md) (agent guide, also `neoblender skill`), [llms.txt](llms.txt), [GBNF grammar](grammar/neoblender.gbnf) for constrained decoding, and a private WebAssembly / npm build in [npm/](npm/README.md).
- [Progressive previews](npm/README.md#progressive-previews) refine an authored camera and let you change exposure without retracing. The [CPU guide](docs/CPU_RENDERING.md) covers cache behavior and reproducible comparisons.

## Limitations

What NeoBlender does not do, and where it is still behind:

- **No GUI, and not a Blender replacement for artists.** Export `.blend` when a person needs to edit the scene.
- **Not covered natively:** physics simulation, particles and hair, sculpting, geometry nodes, shape keys, UV editing and complex shader node graphs. bpy scripts that use them run in real Blender instead.
- **Mac high quality is only 1.3–2.7× faster than Cycles** (pavilion 1.26×), because the high-quality denoiser runs on the CPU there (see [Benchmarks](#benchmarks)).
- **Animated glass:** sparse bright pixels remain around the contact ring at the bottom of the turntable vase in animation; options that reduce them cost 9–13% more time and are off by default.
- **IK:** Blender's legacy solver only. Joint limits, IK locks, stiffness, stretch and orientation goals are not in the scene IR yet; scripts that use them go to Blender.
- **bpy approximations** (logged, geometry still exact): a 4-segment box bevel has 1.6% more area, flat non-planar polygons are shaded per triangle, smooth CSG seams have different normals. Booleans can produce more triangles than Blender (a radial gear: 9,394 vs 1,208, same volume).
- **CPU-only shading features:** anisotropy and noise node graphs render on the CPU path tracer; Metal falls back to the CPU for those scenes.
- **NVIDIA:** measured on an RTX PRO 6000 under Linux. Not yet run on an RTX 5090; Windows is compile-checked only.
- **Resident process:** macOS and Linux only; it keeps about 0.6 GB of GPU memory while idle.
- **License:** not chosen yet (see [License](#license)).

## Reference for agents and scripts

**Verified edits.** `on(base)` follows edits to the named support within a DSL session. Use `follow=false` for one-time placement. Native `eval --require-expect` and MCP `nb_eval` with `require_expect: true` reject missing or failing checks before writing outputs. The MCP edit rolls back. GLB exports bake IK for playback, and read-back checks channels, timing and key values. Eligible DSL Boolean operations produce editable Blender modifiers after a geometry check. See [delivery tests and limits](docs/AGENT_DELIVERY.md).

**JSON contract.** `--json` works with `eval`, `render`, `bpy`, `three`, `inspect` and `blender`: stdout contains one JSON object (`schema: "neoblender-cli-v1"`, `ok`, `artifacts`, `error` on failure). Check the exit status **and** the artifact list. Each completed artifact includes its actual path, byte count and available render/export statistics; diagnostics go to stderr. `summary.objects.*.wt` reports mesh watertightness, and `--lint` adds contact/topology diagnostics. `requested_spp` is the requested budget, not a claim of the adaptive sampler's actual per-pixel count.

**Blender bridge.** For editable Blender export, use an installed working Blender 5.x or a compatible headless bpy environment. `neoblender blender ping --json` preflights the bridge before you export. If needed set `NEOBLENDER_BLENDER=/path/to/blender` (macOS app executable: `/Applications/Blender.app/Contents/MacOS/Blender`) or `NEOBLENDER_BPY_PYTHON=/path/to/python` (with bpy installed). For parallel sessions choose a distinct short `NEOBLENDER_BLENDER_SOCKET=/tmp/nb-your-task.sock`. Do not share a daemon across simultaneous editing tasks. When a resident Blender cannot be started or reached (for example, a sandbox that forbids local sockets, or Windows), the bridge runs each request in a one-shot Blender process instead (`"bridge_mode": "oneshot"` in `blender ping --json`).

```bash
neoblender blender ping --json
neoblender eval examples/02_studio_product_turntable.nb --blend out/scene.blend --json
neoblender inspect out/scene.blend --json
neoblender blender shutdown
```

**Sandboxes.** Blender and three.js use local subprocesses and sockets. An Agent sandbox may prohibit starting Blender or binding a local HTTP listener for browser capture; a crash or `EACCES/EPERM` is not evidence of a bad scene. Stop dependent steps until preflight/capture succeeds. Ask for the normal execution permission for the specific failing command, then retry; don't disable the sandbox or change security settings. The three.js helper resolves from the current checkout (or the executable's checkout), with `NEOBLENDER_THREE_HOME=/path/to/interop/three` as an explicit override. `npm ci` must have succeeded in that directory. Set `NEOBLENDER_CHROME` to the installed Chrome executable if auto-discovery fails. Quote local paths with query parameters. Capture JSON records exact/approximated/skipped features; inspect it before promising full fidelity. For authoring a native bpy scene, start with `bpy.ops.wm.read_factory_settings(use_empty=True)` in a new script; see the complete [native bpy + animated three.js recipes](SKILL.md#reliable-native-bpy-animation-and-editable-export).

```bash
(cd interop/three && npm ci)
neoblender three import 'interop/three/fixtures/index.html?case=product&variant=0' --out out/three.json --frames 3 --fps 30 --width 320 --height 240 --json
neoblender render out/three.json --pathtrace out/three.png --out out/three.glb -s 4 --json
```

The bpy entrance is a strict native subset, with real Blender fallback for unsupported scripts (unless `--native-only` is used). The three.js entrance captures evaluated triangle geometry and animation; arbitrary shaders, textures, postprocessing and other unsupported features are reported, not silently treated as exact. Existing `.hb` scripts and `hb` / `hyperblend` CLI names remain legacy aliases.

**Warm renders.** Every `neoblender eval` / `render` process starts the GPU from scratch (Metal device, kernels and denoiser; on NVIDIA the CUDA context and OptiX modules). For many renders in a row, keep one warm process of the same build:

```bash
neoblender daemon start        # warms up once; exits after 30 min idle (--idle-timeout SECS, 0 = never)
neoblender eval examples/01_precision_flange.nb --pathtrace out/a.png -W 640 -H 480 -s 16 --json   # unchanged command, served warm
neoblender daemon status --json
neoblender daemon stop         # --all also stops daemons left by other builds
```

While a daemon of the same build runs, `eval` and `render` hand it their arguments, working directory, umask, environment and stdin/stdout/stderr, and it runs the identical code: byte-identical images, the same `--json` document and exit status, relative paths resolved from the caller's directory. Anything that prevents this silently runs the command in-process instead: no daemon, a different build (the socket is named after the executable's identity, and a daemon whose binary is rebuilt exits), a socket the sandbox forbids, a daemon still busy with another command after about a cold start's worth of waiting (it runs one command at a time), `NB_*`/`HB_*`/`OIDN_*` settings that differ from the daemon's, or a sandboxed caller talking to an unsandboxed daemon. `NEOBLENDER_DAEMON=0` disables forwarding; `NEOBLENDER_DAEMON=auto` starts a daemon in the background (10 min idle timeout) whenever none is running. Killing a command (Ctrl-C, a timeout) stops it in the daemon too. The socket lives in a private `neoblender-<uid>` directory (mode 0700) under the per-user temp dir or `$XDG_RUNTIME_DIR` (`NEOBLENDER_DAEMON_DIR` overrides). The daemon works with the rights of whoever started it, so start it inside the same sandbox as the Agent using it. macOS and Linux; on Windows commands always run in-process. `python3 bench/cli_latency.py --out results/` measures cold vs warm wall time and checks that outputs are identical.

**More commands**

```bash
# Lint, export, studio 4-view quad, SVG drawing and path trace in one call
neoblender eval examples/02_studio_product_turntable.nb --lint --out out/product.glb \
  --render out/quad.png --view quad --draw out/product.svg --pathtrace out/product.png -W 800 -H 600 -s 16

# Spend 24 total samples on visible glass and 12 on the rest of the frame.
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --pathtrace out/glass.png --glass-samples 24 -s 12 -W 640 -H 480 --json

# Reduce shimmer with the two adjacent frames at zero shutter. CPU only.
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 out/steady.mp4 --mp4-pathtrace --temporal-filter=centered \
  --glass-samples 24 -s 12 -W 640 -H 480 --json

# Path-traced MP4 with motion blur
# On CPU, 16 samples split across four poses give four paths per pose.
neoblender eval examples/02_studio_product_turntable.nb --mp4 out/product.mp4 --mp4-pathtrace \
  --shutter 0.5 --motion-steps 4 -W 800 -H 600 -s 16

# Re-render twelve scene frames. Keep CPU sample seeds and grain aligned with the full timeline.
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 out/cut.mp4 --mp4-pathtrace --mp4-range 17:28 -W 640 -H 360 -s 8

# Native .blend and a Blender Cycles render of the same scene (needs Blender 5.x)
neoblender eval examples/02_studio_product_turntable.nb --blend out/product.blend --cycles out/cycles.png
```

For glass products, see the [CPU sampling comparison](docs/CPU_RENDERING.md#more-samples-on-visible-glass). The extra samples follow directly visible transmissive surfaces. They also work with LightMix, regions and path-traced movies.

### Transparent product still · Amber 35

[![Satin silver camera with a teal lens, orange shutter and transparent background](docs/images/amber.png)](examples/08_amber.nb)

The CPU tracer writes [straight-alpha PNGs](docs/CPU_RENDERING.md#transparent-png-stills). Change the backdrop in a compositor. The glass and chrome keep their studio reflections.

```bash
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/08_amber.nb --device cpu \
  --pathtrace out/amber.png --transparent --seed 42 --glass-samples 192 -s 96 -W 720 -H 576 --json
```

For a soft [contact shadow](docs/CPU_RENDERING.md#contact-shadows-on-transparent-pngs) under Amber, append `--contact-shadow 0,0.49,0.9`. The PNG stays transparent around the subject and shadow.

### Motion study · Zephyr

[![Four orange blades turning behind a fixed brass grille](docs/images/zephyr.webp)](examples/07_zephyr.nb)

[Zephyr](examples/07_zephyr.nb) uses a rotating parent for the blades and an independent camera orbit. The shutter stays open for 0.8 frames. The MP4 plays frames 0 through 59. The GLB keeps the closing key at 60 for a seamless 2.5 second loop.

```bash
mkdir -p out
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/07_zephyr.nb --device cpu \
  --out out/zephyr.glb --mp4 out/zephyr.mp4 --mp4-range 0:59 --mp4-pathtrace \
  --shutter 0.8 --motion-steps 16 -s 32 -W 640 -H 384 --look agx-punchy --json
```

The command above renders a preview. The animation shown here uses 128 samples per pixel, 64 shutter steps and a 1280 × 768 source, scaled down for the page. See [CPU motion blur](docs/CPU_RENDERING.md#motion-blur-in-cpu-movies).

### Macro focus pull · Relay

[![Frames 0, 36 and 71 with the orange, silver and teal dials in focus in succession](docs/images/relay.png)](examples/09_relay.nb)

[Relay](examples/09_relay.nb) moves the camera sideways as it zooms from 63 to 69 mm. The focus moves from the front dial to the back in two steps. The three stills above were rendered at 144 samples per pixel.

```sh
neoblender eval examples/09_relay.nb --device cpu --mp4 relay.mp4 \
  --mp4-pathtrace -W 800 -H 480 -s 48 --look agx-punchy
```

[Animate the optics](docs/CPU_RENDERING.md#changing-focal-length-and-focus-during-a-shot) with `anim_cam("macro",8..32,focus=(451,504),fstop=(3.25,2.75),ease="smooth")`. Focal length uses millimetres. Focus distance uses scene units, which are also millimetres in this example. Studio renders the zoom. The path tracer also renders focus blur.

## Architecture

```mermaid
flowchart LR
    DSL["NeoBlender DSL (.nb)<br/>CLI / MCP / HTTP / WASM"] --> IR["neoblender-ir<br/>Double-Precision Scene, Mesh,<br/>Material, Rig, Anim & Constraints"]
    BPY["bpy Python<br/>Strict native adapter"] --> IR
    THREE["three.js WebGL<br/>Sampled scene capture"] --> IR
    IR --> KERNEL["neoblender-kernel<br/>Dual-BVH CSG · Multi-Loop Bevel<br/>Loop Subsurf · Shell · FK/IK Solver"]
    KERNEL --> RENDER["neoblender-render<br/>Metal · OptiX/CUDA · CPU path tracers<br/>Metal NN / OIDN / OptiX denoisers<br/>Studio Raster · SVG · FFmpeg MP4"]
    KERNEL --> EXPORT["neoblender-export<br/>glTF (.glb) · OpenUSD (.usda)<br/>OBJ · STL · 3MF"]
    IR -. "Unix Socket JSON-RPC<br/>(Optional)" .-> BRIDGE["neoblender-bridge + neoblender_bridge<br/>Native .blend Compiler<br/>Cycles / EEVEE"]
```

| Crate | Purpose |
| :--- | :--- |
| `crates/neoblender-ir` | Double-precision scene, mesh, material, lighting, camera, rig, animation and constraint IR |
| `crates/neoblender-kernel` | Watertight primitives, dual-BVH CSG, multi-loop bevel, Loop subsurf, shell, FK/IK solver, lint |
| `crates/neoblender-render` | Metal and NVIDIA (OptiX + CUDA) path tracers, CPU BVH4 tracer, denoisers, temporal filter, studio raster, SVG, MP4 |
| `crates/neoblender-export` | Pure-Rust `.glb`, `.usda`, `.obj`, `.stl`, `.3mf` exporters and importers |
| `crates/neoblender-dsl` | Declarative pipe + timeline + rig/constraint DSL, transactional edits and named snapshots |
| `crates/neoblender-bridge` | Persistent Unix-socket JSON-RPC bridge to headless Blender (`neoblender_bridge/`) |
| `crates/neoblender-cli` | Unified `neoblender` binary (CLI, MCP stdio server, HTTP worker, daemon) |
| `npm/` | Private WebAssembly package with [optional local AgX tables](npm/README.md#matching-agx-across-machines) (build and install the local tarball) |

## Documentation

- [Architecture](docs/ARCHITECTURE.md) · [NVIDIA backend](docs/NVIDIA.md) · [PBR parity with Cycles](docs/PBR_PARITY.md) · [bpy compatibility](docs/BPY_COMPAT.md) · [Older benchmarks (round 4, M4 Max)](docs/BENCHMARKS.md)
- [Agent DSL reference](SKILL.md) · [GBNF grammar](grammar/neoblender.gbnf) · [three.js interop](interop/three/README.md) · [LLM eval harness](bench/eval/README.md)
- [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)
- The README images are generated from the benchmark outputs and the scenes in [docs/images/readme/scenes](docs/images/readme/scenes) by the scripts in [docs/images/readme/src](docs/images/readme/src).

## License

License selection is pending maintainer decision (see release notes / repository metadata once finalized). Vendored OIDN fast-RT weights in `crates/neoblender-render/weights/` are licensed under Apache-2.0.
