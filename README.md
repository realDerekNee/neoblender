# HyperBlend (`hb`)

**Next-generation headless 3D modeling, animation, and PBR rendering engine built for AI agents — with 100% native `.blend` compatibility.**

HyperBlend fuses the speed and token efficiency of a **1.8 MB pure-Rust modeling/animation/PBR path-tracing kernel** with the full production ecosystem of **Blender 5.3** via a zero-cold-start persistent headless daemon.

---

## Measured Benchmarks (Apple M6 — 2 Super + 4 Performance + 6 Efficiency cores, 12-core GPU)

Reproduce with `.venv-bpy/bin/python bench/fair_bench.py` (timings, 7 reps, medians),
`bench/quality_compare.py` (render quality vs Cycles) and `bench/run_bench.py` (feature timings).
Raw results: `bench/results/round0/` (v0.1.0) through `bench/results/round3/`.

**Modeling + export** (`hb eval x.hb --out x.glb --lint`, fresh process) vs the equivalent `bpy` script
(round 3, `bench/results/round3/fair_bench_M6.json`):

| Showcase | Tokens, o200k (`hb` w/o comments vs `bpy`) | `hb` build + `.glb` | `bpy` cold process | `bpy` warm (already imported) | vs warm `bpy` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 01 Precision Flange | 480 vs 1,088 (2.27×) | 8.1 ms | 526 ms | 136 ms | 16.9× |
| 02 Studio Product Turntable | 750 vs 1,196 (1.59×) | 3.8 ms | 425 ms | 29.8 ms | 7.8× |
| 03 Robot Arm IK | 776 vs 1,896 (2.44×) | 3.5 ms | 420 ms | 33.7 ms | 9.6× |
| 04 Architectural Pavilion | 557 vs 1,182 (2.12×) | 2.8 ms | 415 ms | 28.3 ms | 10.0× |

`import bpy` alone costs ~360 ms, so the cold-process column is mostly Blender start-up; the warm column
is what a persistent Blender worker pays per request. Round 3 made 01's CSG ~3.5x faster (identical meshes) and
removed ~0.7 ms of process start-up that round 2's Metal backend had added to every call (Metal is now loaded
on first GPU use). The typical agent call `--lint --out x.glb --render quad.png` takes 12-17 ms
(was 17-33 ms at the start of round 3; `bench/stage_ab.py`). The `bpy` scripts are simplified (no procedural
shader graphs), so the token ratios are a lower bound for full parity, not a measured end-to-end saving.

**Built-in path tracer** (640×480, OIDN denoise, total CLI time of a fresh `hb eval` process, 7-run medians;
reproduce with `bench/gpu_bench.py`). The Metal GPU tracer (default on Apple GPUs with ray tracing,
`--device cpu|gpu|auto`, env `HB_DEVICE`) is a port of the CPU tracer with the same sampler, so both give the same
image (74–75 dB apart in `gpu_matches_cpu`). Quality is PSNR / SSIM against a Cycles 1024 spp render of the same
exported `.blend`:

| Showcase | GPU 8 spp | GPU 24 spp | CPU 24 spp | 24 spp PSNR / SSIM | Cycles 32 spp (Metal GPU, warm daemon) | Cycles 32 spp PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 Precision Flange | 141 ms | 168 ms | 430 ms | 42.8 dB / 0.991 | 1,625 ms | 50.1 dB |
| 02 Studio Product Turntable | 181 ms | 292 ms | 1,026 ms | 37.5 dB / 0.970 | 1,939 ms | 41.6 dB |
| 03 Robot Arm IK | 139 ms | 169 ms | 450 ms | 41.7 dB / 0.992 | 1,625 ms | 50.9 dB |
| 04 Architectural Pavilion | 152 ms | 206 ms | 520 ms | 42.6 dB / 0.988 | 2,036 ms | 48.6 dB |

**Default sample count**: the built-in path tracer renders **12 spp** unless `-s` / `samples` is given (CLI,
MCP `hb_render`, `hb serve`, npm); Cycles / EEVEE keep 32. Against the previous 32 spp default this is
144–208 ms instead of 181–344 ms per one-shot CLI render and 56–117 ms instead of 143–308 ms back to back in
a persistent server (GPU denoiser, see below), for 0.04–1.3 dB lower PSNR
(`bench/results/round3/spp_default_*_M6.json`).

In a one-shot CLI run the CPU denoiser (OIDN, ~83 ms at 640×480) is now the largest part: the GPU trace
itself is 35–200 ms including scene upload, and Metal start-up (~17 ms) overlaps script evaluation.
Long-running processes (`hb mcp`, `hb serve`, `--mp4-pathtrace`) keep the GPU state warm and move OIDN to the GPU
for preview sample counts (≤ 16 spp) once its kernels are built in the background. Then a 640×480 render
takes 35–57 ms at 4 spp and 45–89 ms at 8 spp back to back, or 55–116 ms / 78–146 ms with renders ~1 s
apart (clocks drop in between); the trace kernel alone is 8.5–28 ms at 4 spp
(`bench/results/round2/persistent_round2_M6.json`). Measured caveat: an OIDN-Metal pass slows the next GPU
trace by up to 1.5× on this machine, which is why larger sample counts keep OIDN on the CPU. With the
denoiser device switching mid-session, the first render at a new size can differ from later ones by
denoiser rounding; one-shot CLI renders are byte-identical run to run.

v0.1.0's path tracer scored 18.1 / 19.0 / 22.2 / 22.2 dB against the same references (wrong camera framing
on export, non-Cycles shading and lights), with 24 spp times of 227 / 745 / 226 / 345 ms. Side-by-side sheets:
`bench/quality_compare.py` / `bench/before_after.py`.

**Native `.blend` export** (`hb eval x.hb --blend x.blend` against the warm Blender daemon, 7-run medians):
13.7–31.5 ms per call, of which 8.6–10.2 ms is the Blender-side compile (was 26.8–45.7 ms / 21.2–26.7 ms
before round 3: the empty scene is now reset with `read_homefile(use_empty=True, use_factory_startup=True)`
instead of `read_factory_settings`, and meshes are built with vectorized `foreach_set`). The generated files are
unchanged: same meshes and the same scene / render / world / node / object settings for all tested scenes
(`bench/blend_bench.py`, `bench/results/round3/blend_*_M6.json`). Starting the daemon costs ~360 ms once.

> *Other measurements (round 1):* studio 4-view quad 11–27 ms, 3×3 filmstrip 15–26 ms, warm `.blend`
> compile 28–34 ms (414 ms with daemon boot), 61-frame MP4 309 ms, MCP 5-turn session 8.8 ms (5 tools,
> ~989 schema tokens), binary 1.9 MB with the Metal backend (1.8 MB before). Every generated `.blend` is reopened in
> Blender 5.3 and its object / material / armature counts checked. Output is deterministic: the same script
> gives byte-identical meshes, SVGs and renders on the same machine and device.

---

## Zero-install: WebAssembly / npm

`npm/` packages the engine as WebAssembly (one 0.92 MB `.wasm`, 0.38 MB gzipped; Node >= 18 and browsers):
`npx hyperblend eval scene.hb --out scene.glb --render quad.png --lint`. It covers the DSL, lint, `.glb`,
studio quad / filmstrip, SVG blueprints and the path tracer (single-threaded, A-Trous, analytic AgX);
Blender, ffmpeg, OIDN and file import stay native-only. Outputs are byte-identical to `hb` built with
`--features portable-math`. Build with `npm/scripts/build-wasm.sh`; see [npm/README.md](npm/README.md).

---

## Architecture

- **`crates/hb-ir`**: Shared double-precision Scene, Mesh, PBR/Procedural Material, Lighting, Camera, Rig/Bone, and Animation IR with structural hashing and delta-first diffing.
- **`crates/hb-kernel`**: Watertight modeling primitives (`box`, `cyl`, `cone`, `prism`, `sphere`, `torus`, `capsule`, `extrude`, `revolve`, `loft`, `tube`), semantic edge/face selectors, polyhedral multi-segment bevels, hollow shell/solidify, Loop subsurf, BVH-localized Hybrid BSP + Generalized Winding Number CSG booleans, relational spatial placement (`on`, `align`, `beside`, `ground`), deterministic topology/contact/framing/temporal animation lint, and FK + FABRIK IK kinematics.
- **`crates/hb-render`**: Dual-mode pure-Rust headless renderer — (1) multi-threaded CPU Studio Rasterizer (creased auto-smooth shading, SSAO-lite, 4-view quad sheets, 3×3 animation filmstrips with 3D motion trajectory trails), (2) path tracer that follows Blender 5.3 Cycles' formulas, running on the Metal GPU (hardware ray tracing) or multi-threaded on the CPU (Principled BSDF layering with multiscatter GGX, real dielectric Fresnel, Cycles bounce/clamp/filter-glossy rules, spherical-rectangle area lights, importance-sampled world, Blackman-Harris filter, AgX view transform; 4-wide BVH, Owen-scrambled Sobol, deterministic output) denoised with Intel OIDN 2.5 loaded from Blender's own library (A-Trous fallback when Blender is not installed), plus hidden-line dimensioned SVG blueprints and FFmpeg H.264 MP4 / GIF export.
- **`crates/hb-export`**: Pure-Rust glTF 2.0 `.glb` (PBR + KHR extensions + `O(V)` instancing + animations + skeletal skinning) exporter & importer, `.obj`/`.mtl`, binary/ASCII `.stl`, `.3mf` with units, and OpenUSD `.usda` with `timeSamples`.
- **`crates/hb-dsl`**: Ultra-compact declarative pipe + scene + timeline + rig/IK language (`HyperBlend DSL`) with transactional O(1) snapshots/rollback and nearest-match error scent diagnostics.
- **`crates/hb-blender` + `blender_bridge/`**: Persistent headless Blender 5.3 Unix-socket JSON-RPC daemon compiling IR directly into artist-editable native `.blend` files (real Principled + procedural Shader Node graphs, shared mesh instances, Armatures, IK constraints, Blender 5.3 Layered Action F-Curves, Cycles Metal/CUDA GPU & EEVEE raytracing) and inspecting legacy `.blend` files into compact semantic summaries.
- **`crates/hb-cli`**: Unified native binary (`hb`) providing CLI, an ultra-compact 5-tool MCP stdio server (`hb mcp`), and an HTTP worker (`hb serve`).

---

## Quickstart

```bash
# Build release binary (~1.8 MB)
cargo build --release

# One-shot modeling + lint + .glb + 4-view quad + 3x3 filmstrip + PBR path trace + native .blend
./target/release/hb eval examples/02_studio_product_turntable.hb \
  --lint \
  --out out/product.glb \
  --render out/quad.png --view quad \
  --filmstrip out/filmstrip.png \
  --pathtrace out/pathtrace.png -W 800 -H 600 -s 32 \
  --blend out/product.blend

# Render 61-frame articulated IK animation to H.264 MP4 (~0.25s!)
./target/release/hb eval examples/03_robot_arm_ik.hb --mp4 out/robot_ik.mp4 -W 640 -H 480

# Render via persistent Blender 5.3 Cycles (Apple Metal GPU / OIDN)
./target/release/hb eval examples/02_studio_product_turntable.hb --cycles out/cycles.png -W 800 -H 600 -s 32

# Inspect any existing human-made .blend file into compact agent JSON
./target/release/hb inspect out/product.blend

# Start ultra-compact 5-tool MCP server for AI agents
./target/release/hb mcp
```

See [SKILL.md](SKILL.md) for the full agent DSL guide, [grammar/hyperblend.gbnf](grammar/hyperblend.gbnf) for constrained decoding, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for system design details.
