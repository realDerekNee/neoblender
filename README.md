# NeoBlender

**AI-native, Blender-compatible 3D engine — headless modeling, animation, and physically based rendering in Rust.**

NeoBlender combines a **~3 MB pure-Rust kernel** (watertight CSG booleans, multi-loop bevels, Loop subdivision, FK/FABRIK IK & constraints, Metal 4 wavefront path tracing, and a hand-written Metal UNet denoiser) with an optional persistent headless Blender bridge for full artist-editable `.blend` workflows.


## Quickstart (from source)

```bash
cargo build --release -p neoblender-cli --bin neoblender
mkdir -p out
./target/release/neoblender eval examples/02_studio_product_turntable.nb --out out/product.glb --pathtrace out/product.png -W 640 -H 480 -s 12
```

![NeoBlender product turntable alongside Blender Cycles](docs/images/02_studio_product_turntable_compare.png)

**Two entrances, one native scene IR:** use the compact `.nb` DSL above or a familiar `import bpy` Python script.

```bash
./target/release/neoblender bpy examples/05_bpy_compat.py --native-only --out out/bpy.glb --pathtrace out/bpy.png -W 640 -H 480 -s 12
```

The bpy entrance runs supported primitives, materials, transforms, modifiers and keyframes without launching Blender. Unsupported scripts are handed to the resident Blender bridge unless `--native-only` is used. The native subset is strict and not full bpy; see [compatibility](docs/BPY_COMPAT.md). Existing `.hb` scripts and the `hb` / `hyperblend` CLI names are supported as legacy aliases.

---

## Key Capabilities

- **Cycles-Matched PBR Path Tracer (Metal GPU & Multi-Threaded CPU)**
  - Principled BSDF with multiscatter GGX metals & dielectric glass LUTs, clearcoat, alpha transparency, depth of field, homogeneous world volumetrics (3-channel spectral MIS + Henyey-Greenstein phase), analytic 3D Perlin/FBM/Wave bump gradients, Blackman-Harris pixel filter, Owen-scrambled Sobol sampling, and AgX view transform.
  - **Hybrid Wavefront / Megakernel Metal Backend**: split `wf_raygen` -> `wf_intersect` -> `wf_shade` -> `wf_shadow` -> `wf_resolve` with SIMD-group ballot compaction, indirect GPU dispatch, function-constant pipeline specialization, variance-based adaptive sampling, and a hand-written Metal 4 compute UNet denoiser (`rt_hdr_alb_nrm_small`).
- **Incremental Animation & Temporally Stable Video**
  - Keyframes with Linear, Ease, Cubic, Bezier, Spring, Bounce, Step, **Catmull-Rom spline**, and **Quaternion SLERP** interpolation plus `Clamp` / `Cycle` / `PingPong` extrapolation.
  - Articulated FK + FABRIK IK rigs with **pole targets**, **bone rotation limits**, and object constraints (`look_at`, `copy_loc`, `copy_rot`, `limit_loc`).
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
