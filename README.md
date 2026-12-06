# NeoBlender

**AI-native, Blender-compatible 3D engine — headless modeling, animation, and physically based rendering in Rust.**

NeoBlender combines a **~3 MB pure-Rust kernel** (watertight CSG booleans, multi-loop bevels, Loop subdivision, FK + Blender-matching IK & constraints, Metal 4 wavefront path tracing, and a hand-written Metal UNet denoiser) with an optional persistent headless Blender bridge for full artist-editable `.blend` workflows.


## Quickstart — three entrances, one native scene IR

From a fresh clone, install stable Rust/Cargo and Python 3 (on macOS, Xcode or
Command Line Tools). The three.js entrance also needs Node.js 20+ and Chrome/Chromium. Blender is **optional** (needed for
full bpy fallback, Cycles and `.blend` export), not for these native examples.
Run from the repository root:

```bash
# On macOS select the SDK matched to the active developer toolchain.
if [ "$(uname -s)" = Darwin ]; then export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"; fi
cargo build --release -p neoblender-cli --bin neoblender
export PATH="$PWD/target/release:$PATH"
mkdir -p out

# 1. Blender-word DSL → native PBR render + GLB
neoblender eval examples/02_studio_product_turntable.nb --pathtrace out/dsl.png --out out/dsl.glb -W 320 -H 240 -s 4

# 2. Blender-compatible bpy Python → same kernel (no Blender launched)
neoblender bpy examples/05_bpy_compat.py --native-only --pathtrace out/bpy.png --out out/bpy.glb -W 320 -H 240 -s 4

# 3. Actual three.js WebGL scene → sampled IR → same renderer
(cd interop/three && npm ci)
neoblender three import 'interop/three/fixtures/index.html?case=product&variant=0' --out out/three.json --frames 3 --fps 30 --width 320 --height 240
neoblender render out/three.json --pathtrace out/three.png --out out/three.glb -s 4
```

The outputs are in `out/`. NeoBlender selects Metal on supported Apple Silicon
and CPU elsewhere; use `--device cpu` to force CPU rendering. Set
`NEOBLENDER_CHROME` if Chrome/Chromium is installed in an unusual location.
For MP4 rendering install FFmpeg. [DSL reference](SKILL.md) ·
[bpy compatibility](docs/BPY_COMPAT.md) · [three.js interop](interop/three/README.md).

The bpy entrance is a strict native subset, with real Blender fallback for
unsupported scripts (unless `--native-only` is used). The three.js entrance
captures evaluated triangle geometry and animation; arbitrary shaders, textures,
postprocessing and other unsupported features are reported, not silently treated
as exact. Existing `.hb` scripts and `hb` / `hyperblend` CLI names remain legacy
aliases.

## First successful Agent run (CLI and JSON)

Create an output directory, then build your own scene with the DSL in
[SKILL.md](SKILL.md). `--json` works with `eval`, `render`, `bpy`, `three`,
`inspect`, and `blender`: stdout contains one JSON object
(`schema: "neoblender-cli-v1"`, `ok`, `artifacts`, `error` on failure).
Check the exit status **and** artifact list. Each completed artifact includes
its actual path, byte count and available render/export statistics; diagnostics
go to stderr. `summary.objects.*.wt` reports mesh watertightness, and
`--lint` adds contact/topology diagnostics. `requested_spp` is the requested
budget, not a claim of the adaptive sampler's actual per-pixel count.

```bash
neoblender eval examples/02_studio_product_turntable.nb --lint --json --out out/model.glb
neoblender eval examples/02_studio_product_turntable.nb --json --pathtrace out/render.png -W 320 -H 240 -s 4
neoblender eval examples/02_studio_product_turntable.nb --json --mp4 out/animation.mp4 --mp4-pathtrace -W 320 -H 240 -s 4
```

For editable Blender export, use an installed working Blender 5.x or a
compatible headless bpy environment. `neoblender blender ping --json`
preflights the bridge before you export. If needed set
`NEOBLENDER_BLENDER=/path/to/blender` (macOS app executable:
`/Applications/Blender.app/Contents/MacOS/Blender`) or
`NEOBLENDER_BPY_PYTHON=/path/to/python` (with bpy installed). For parallel
sessions choose a distinct short `NEOBLENDER_BLENDER_SOCKET=/tmp/nb-your-task.sock`.
Do not share a daemon across simultaneous editing tasks.

```bash
neoblender blender ping --json
neoblender eval examples/02_studio_product_turntable.nb --blend out/scene.blend --json
neoblender inspect out/scene.blend --json
neoblender blender shutdown
```

Blender and three.js use local subprocesses and sockets. If the resident
Blender daemon cannot start (for example an Agent sandbox forbids local
sockets or long-lived processes), Blender commands automatically run one
Blender process per request instead: same `.blend`/inspect results, about a
second slower per command, no socket. `neoblender blender ping --json` then
reports `"bridge_mode": "oneshot"`; `NEOBLENDER_BLENDER_MODE=oneshot|daemon`
forces either mode. A sandbox may still prohibit starting Blender at all or
binding a local HTTP listener for browser capture; a crash or `EACCES/EPERM`
is not evidence of a bad scene. Stop
dependent steps until preflight/capture succeeds. Ask for the normal
execution permission for the specific failing command, then retry; don't
disable the sandbox or change security settings. The three.js helper resolves
from the current checkout (or the executable's checkout), with
`NEOBLENDER_THREE_HOME=/path/to/interop/three` as an explicit override.
`npm ci` must have succeeded in that directory. Set `NEOBLENDER_CHROME` to
the installed Chrome executable if auto-discovery fails. Quote local paths
with query parameters. Capture JSON records exact/approximated/skipped
features; inspect it before promising full fidelity. For authoring a native
bpy scene, start with `bpy.ops.wm.read_factory_settings(use_empty=True)` in
a new script; see the complete [native bpy + animated three.js recipes](SKILL.md#reliable-native-bpy-animation-and-editable-export).

```bash
neoblender three import 'interop/three/fixtures/index.html?case=product&variant=0' --out out/three.json --frames 3 --fps 30 --width 320 --height 240 --json
neoblender render out/three.json --pathtrace out/three.png --out out/three.glb -s 4 --json
```

### Warm renders: `neoblender daemon`

Every `neoblender eval` / `render` process starts the GPU from scratch (Metal
device, kernels and denoiser; on NVIDIA the CUDA context and OptiX modules).
For many renders in a row, keep one warm process of the same build:

```bash
neoblender daemon start        # warms up once; exits after 30 min idle (--idle-timeout SECS, 0 = never)
neoblender eval scene.nb --pathtrace out/a.png -W 640 -H 480 -s 16 --json   # unchanged command, served warm
neoblender daemon status --json
neoblender daemon stop         # --all also stops daemons left by other builds
```

While a daemon of the same build runs, `eval` and `render` hand it their
arguments, working directory, umask, environment and stdin/stdout/stderr, and
it runs the identical code: byte-identical images, the same `--json` document
and exit status, relative paths resolved from the caller's directory. Anything
that prevents this silently runs the command in-process instead: no daemon, a
different build (the socket is named after the executable's identity, and a
daemon whose binary is rebuilt exits), a socket the sandbox forbids, a daemon
still busy with another command after about a cold start's worth of waiting
(it runs one command at a time), `NB_*`/`HB_*`/`OIDN_*` settings that differ
from the daemon's, or a sandboxed caller talking to an unsandboxed daemon. `NEOBLENDER_DAEMON=0` disables forwarding;
`NEOBLENDER_DAEMON=auto` starts a daemon in the background (10 min idle
timeout) whenever none is running. Killing a command (Ctrl-C, a timeout) stops
it in the daemon too. The socket lives in a private `neoblender-<uid>`
directory (mode 0700) under the per-user temp dir or `$XDG_RUNTIME_DIR`
(`NEOBLENDER_DAEMON_DIR` overrides). The daemon works with the rights of
whoever started it, so start it inside the same sandbox as the Agent using it.
macOS and Linux; on Windows commands always run in-process.
`python3 bench/cli_latency.py --out results/` measures cold vs warm wall time
and checks that outputs are identical.

![NeoBlender product turntable alongside Blender Cycles](docs/images/02_studio_product_turntable_compare.png)

---

## Key Capabilities

- **Cycles-Matched PBR Path Tracer (Metal GPU & Multi-Threaded CPU)**
  - Principled BSDF with multiscatter GGX metals & dielectric glass LUTs, clearcoat, alpha transparency, depth of field, homogeneous world volumetrics (3-channel spectral MIS + Henyey-Greenstein phase), analytic 3D Perlin/FBM/Wave bump gradients, Blackman-Harris pixel filter, Owen-scrambled Sobol sampling, and AgX view transform.
  - **Hybrid Wavefront / Megakernel Metal Backend**: split `wf_raygen` -> `wf_intersect` -> `wf_shade` -> `wf_shadow` -> `wf_resolve` with SIMD-group ballot compaction, indirect GPU dispatch, function-constant pipeline specialization, variance-based adaptive sampling, and a hand-written Metal 4 compute UNet denoiser (`rt_hdr_alb_nrm_small`).
- **Incremental Animation & Temporally Stable Video**
  - Keyframes with Linear, Ease, Cubic, Bezier, Spring, Bounce, Step, **Catmull-Rom spline**, and **Quaternion SLERP** interpolation plus `Clamp` / `Cycle` / `PingPong` extrapolation.
  - Articulated FK + IK rigs (same Jacobian/SDLS solve as Blender's default IK, so poses match Blender's own IK constraint) with **pole targets**, **bone rotation limits**, and object constraints (`look_at`, `copy_loc`, `copy_rot`, `limit_loc`).
  - **Incremental per-frame updates**: precomputes local crease-aware normals and Metal `Refit` BVHs once; patches and refits only moved objects (<0.3 ms/frame).
  - **Shutter motion blur** (continuous camera + multi-substep object blur) and **SVGF-style temporal reprojection + 3×3 variance clamping** for flicker-free MP4/GIF sequences.
- **Watertight Modeling Kernel**
  - Dual-BVH localized CSG booleans with BVH ray-parity fast classification + Generalized Winding Number fallback and T-junction seam repair.
  - Native watertight multi-segment chamfer/fillet **bevel on planar faces with CSG holes** (Eberly bridge-cut triangulation), flat-sorted Loop subdivision with boundary stencils, even-thickness shell/solidify, arrays, and centroid-averaged decimation.
- **Native Interop & Agent Ergonomics**
  - Exports `.glb` (glTF 2.0 PBR + instancing + skeletal/keyframe animation), `.usda` (OpenUSD), `.obj`, `.stl`, `.3mf`, hidden-line SVG blueprints, H.264 MP4/GIF, and native `.blend` via a warm Unix-socket Blender bridge.
  - Unified CLI (`neoblender`), 5-tool MCP stdio server (`neoblender mcp`), HTTP worker (`neoblender serve`), and a 0.92 MB WebAssembly / npm package (`npm/`).

---

## Architecture

```mermaid
flowchart LR
    DSL["NeoBlender DSL (.nb)<br/>CLI / MCP / HTTP / WASM"] --> IR["neoblender-ir<br/>Double-Precision Scene, Mesh,<br/>Material, Rig, Anim & Constraints"]
    BPY["bpy Python<br/>Strict native adapter"] --> IR
    THREE["three.js WebGL<br/>Sampled scene capture"] --> IR
    IR --> KERNEL["neoblender-kernel<br/>Dual-BVH CSG · Multi-Loop Bevel<br/>Loop Subsurf · Shell · FK/IK Solver"]
    KERNEL --> RENDER["neoblender-render<br/>Metal Wavefront PT · CPU BVH4 PT<br/>Metal NN UNet · Temporal Filter<br/>Studio Raster · SVG · FFmpeg MP4"]
    KERNEL --> EXPORT["neoblender-export<br/>glTF (.glb) · OpenUSD (.usda)<br/>OBJ · STL · 3MF"]
    IR -. "Unix Socket JSON-RPC<br/>(Optional)" .-> BRIDGE["neoblender-bridge + neoblender_bridge<br/>Native .blend Compiler<br/>Cycles / EEVEE"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed subsystem design.

---

## Round 4 visual quality reference vs Blender Cycles

Side-by-side comparisons against Blender Cycles (same exported `.blend`, Apple M4 Max):

| Hard Surface (`01_precision_flange` — **49.92 dB** raw / 44.90 dB @ 12 spp) | Glass & Studio (`02_studio_product_turntable` — **39.10 dB** raw / 37.28 dB @ 12 spp) |
| :---: | :---: |
| ![Precision Flange Comparison](docs/images/01_precision_flange_compare.png) | ![Studio Product Turntable Comparison](docs/images/02_studio_product_turntable_compare.png) |

| Glass Transmission (`q01` — **44.96 dB**, SSIM 0.991) | Rough Metals (`q03` — **46.88 dB**, SSIM 0.994) | World Volumetrics (`q05` — **39.32 dB**, 143 ms vs 29 s Cycles) |
| :---: | :---: | :---: |
| ![Glass Transmission](docs/images/q01_glass_transmission_compare.png) | ![Rough Metals](docs/images/q03_rough_metals_compare.png) | ![Volumetrics Fog](docs/images/q05_volumetrics_fog_compare.png) |

---

## Round 4 reference benchmarks (Apple M4 Max)

Historical round-4 measurements on **Apple M4 Max** (14 CPU cores, 32-core Metal 4 GPU, 36 GB RAM), not current round-5 regression measurements. Full methodology, reproduction commands, and feature breakdowns are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Persistent Metal Path Tracing + Denoising (640×480, 12 spp)

| Showcase Scene | Warm Render Time (12 spp + Metal NN) | Raw 512 spp PSNR vs Cycles 1024 spp | 12 spp PSNR / SSIM | Cycles 32 spp PSNR |
| :--- | :---: | :---: | :---: | :---: |
| `01_precision_flange` | **20.9 ms** *(1.50× vs R3)* | **49.92 dB** *(+8.32 dB)* | 44.90 dB / 0.991 | 50.05 dB |
| `02_studio_product_turntable` | **46.5 ms** *(2.37× vs R3)* | **39.10 dB** *(+1.72 dB)* | 37.28 dB / 0.963 | 41.54 dB |
| `03_robot_arm_ik` | **21.9 ms** *(1.69× vs R3)* | **49.01 dB** *(+7.27 dB)* | 44.62 dB / 0.992 | 50.88 dB |
| `04_architectural_pavilion` | **55.7 ms** *(2.57× vs R3)* | **47.00 dB** *(+4.32 dB)* | 43.71 dB / 0.988 | 48.61 dB |

### Animation Sequence & Modeling Kernel (Apple M4 Max)

- **61-frame Path-Traced MP4 (`02_studio_product_turntable`, 640×480, 12 spp)**: **8.82 s** total (`144.5 ms/frame`, **1.53× faster** than full rebuild; incremental scene+BVH refit = **0.22 ms/frame**; shutter=0.5 motion blur + temporal filter reduces flicker RMS by **15.0%**).
- **Modeling Kernel**: 3-op CSG sphere/cube/cylinders **34.4 ms** (**1.38×**), Loop subsurf level 4 (27,648 tris) **4.80 ms** (**2.12×**), 64-seg cup shell + 24× array (24,576 tris) **3.46 ms** (**1.51×**), native watertight multi-loop bevel after CSG cut **2.35 ms** — all **100% watertight (`nm=0`)**.

Reproduce locally:
```bash
cargo build --release -p neoblender-cli --bin neoblender --example warm_render
GAPS=0 SPP=4,12,32 python3 bench/persistent_bench.py bench_persistent.json
python3 bench/quality_compare.py --out /tmp/hb_quality --hb-spp 12 --hb-high-spp 512 --cyc-spp 32 --ref-spp 1024
```

---

## More workflows

```bash
# Build the release CLI binary
cargo build --release -p neoblender-cli --bin neoblender

# Model, lint, export .glb, studio 4-view quad, and Metal path trace
mkdir -p out
./target/release/neoblender eval examples/02_studio_product_turntable.nb \
  --lint \
  --out out/product.glb \
  --render out/quad.png --view quad \
  --pathtrace out/product.png -W 800 -H 600 -s 16

# Render a 61-frame path-traced MP4 with motion blur and temporal stability
./target/release/neoblender eval examples/02_studio_product_turntable.nb \
  --mp4 out/product.mp4 --mp4-pathtrace --shutter 0.5 --motion-steps 4 -W 800 -H 600 -s 16

# Export native .blend or render with Blender Cycles (optional, requires Blender 5.2+)
./target/release/neoblender eval examples/02_studio_product_turntable.nb --blend out/product.blend --cycles out/cycles.png

# Keep a warm render process for repeated eval/render calls (identical output)
./target/release/neoblender daemon start

# Start the 5-tool MCP server or HTTP worker
./target/release/neoblender mcp
./target/release/neoblender serve --port 8765
```

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `crates/neoblender-ir` | Double-precision scene, mesh, material, lighting, camera, rig, animation, and constraint IR |
| `crates/neoblender-kernel` | Watertight primitives, dual-BVH CSG, multi-loop bevel, Loop subsurf, shell, FK/IK solver, lint |
| `crates/neoblender-render` | Metal wavefront/megakernel path tracer, CPU BVH4 tracer, Metal NN denoiser, temporal filter, studio raster, SVG, MP4 |
| `crates/neoblender-export` | Pure-Rust `.glb`, `.usda`, `.obj`, `.stl`, `.3mf` exporters and importers |
| `crates/neoblender-dsl` | Declarative pipe + timeline + rig/constraint DSL with O(1) snapshots |
| `crates/neoblender-bridge` | Persistent Unix-socket JSON-RPC bridge to headless Blender (`neoblender_bridge/`) |
| `crates/neoblender-cli` | Unified `neoblender` binary (CLI, MCP stdio server, HTTP worker) |
| `npm/` | Private WebAssembly package (build and install the local tarball) |

## Documentation & Community

- [Architecture Specification](docs/ARCHITECTURE.md)
- [Benchmarks & Reproduction Guide](docs/BENCHMARKS.md)
- [Agent DSL Reference](SKILL.md) & [GBNF Grammar](grammar/neoblender.gbnf)
- [Contributing Guide](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)

## License

License selection is pending maintainer decision (see release notes / repository metadata once finalized). Vendored OIDN fast-RT weights in `crates/neoblender-render/weights/` are licensed under Apache-2.0.

### three.js experimental interoperability

Capture a live WebGL scene into the shared sampled IR and render or export it
without a separate modeling kernel. See [three.js interop quick start and
compatibility matrix](interop/three/README.md).
