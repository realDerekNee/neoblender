# HyperBlend Architecture Specification

## 1. Mission
HyperBlend (`hb`) is a next-generation, agent-native headless 3D modeling, animation, and physically-based rendering engine with full bidirectional compatibility with traditional Blender (`.blend`) pipelines.

It bridges the gap between:
- **Ultra-lightweight pure-Rust modeling kernels** (millisecond startup, declarative pipe DSL, watertight CSG, zero-GPU previews, ~4x–6x fewer LLM tokens), and
- **Full production 3D suites like Blender** (photorealistic path tracing, procedural shader nodes, articulated armatures & IK, keyframe/F-Curve animations, and native `.blend` assets).

## 2. Dual-Core Hybrid Architecture

```text
AI Agent (Fused 5-Tool MCP / CLI / HTTP API, <1k schema tokens)
        │  HyperBlend DSL (Modeling + Materials/Lighting + Timeline/Rig/IK)
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Core 1: Pure-Rust Fast Engine (`hb`, ~2-3 MB native binary)  │
│  • hb-dsl:     Declarative Pipe + Scene + Timeline language  │
│                Content-addressed DAG cache & O(1) snapshots  │
│  • hb-ir:      Compact Scene/Mesh/Material/Rig/Anim IR       │
│  • hb-kernel:  Double-precision watertight meshes, BVH CSG,  │
│                semantic selectors, modifiers, relational     │
│                placement, FK + 2-Bone/FABRIK IK, spatial &   │
│                temporal animation lint                       │
│  • hb-render:  (A) 3ms CPU Studio Rasterizer (4-view quad,   │
│                    3x3 animation filmstrips + motion trails) │
│                (B) Cycles-matched PBR path tracer: Metal GPU │
│                    (hardware RT) or CPU (BVH4), same Sobol   │
│                    sampler + OIDN-net denoiser (Metal / CPU) │
│                (C) Dimensioned SVG blueprints + FFmpeg MP4   │
│  • hb-export:  Native glTF 2.0 (.glb w/ PBR, instancing,     │
│                keyframe & skeletal animation), .usda, .obj,  │
│                .stl, .3mf                                    │
└───────────────────────────────┬──────────────────────────────┘
                                │ Incremental Scene & Motion IR
                                ▼
┌──────────────────────────────────────────────────────────────┐
│ Core 2: Persistent Headless Blender Daemon (`blender_bridge`)│
│  • Long-lived Unix socket JSON-RPC worker (0ms cold start)   │
│  • IR -> Native .blend compiler (Collections, Shared Mesh    │
│    Instances, Principled + Procedural Shader Node Trees,     │
│    Armatures, IK Constraints, Bezier F-Curve Actions, NLA)   │
│  • Legacy .blend -> Compact semantic scene summary (~300 tok)│
│  • Hardware GPU Cycles (Metal/CUDA/OptiX) & EEVEE Next       │
└──────────────────────────────────────────────────────────────┘
```

### Path tracer devices

`crates/hb-render/src/pathtracer.rs` prepares the scene once (triangles, materials, light-selection CDFs,
baked world map with its sampling CDFs, multiscatter-GGX tables, camera). The CPU loop traces it with a
4-wide BVH. On macOS with a ray-tracing GPU, `metal_pt.rs` uploads the same data, builds two hardware
acceleration structures and runs `metal_pt.metal`, a line-by-line MSL port of the CPU path loop.
- Opaque triangles: closest hit, plus any-hit shadow rays.
- Alpha-transparent triangles: non-opaque, so shadow queries multiply their pass-through fraction.

Both devices use the same Owen-scrambled Sobol sampler, so a GPU render matches the CPU render up to float
rounding (`gpu_matches_cpu` test: 74–75 dB). The AgX view transform is shared.

Long-running processes call `prepare_persistent()`. It warms Metal, and OIDN then builds a Metal plan per image size
in the background, used for ≤ 16 spp GPU frames. Design notes from measuring on Apple M6:
- Regenerating finished paths was slower than a nested per-sample loop.
- 8×8 threadgroups beat 32×8.
- OIDN's CPU path is matrix-unit bound (thread count has no effect).
- An OIDN-Metal pass slows the next trace kernel.

### Denoisers

`HB_DENOISER=metal-nn|oidn|atrous` picks one; each falls back to the next (metal-nn → OIDN → A-Trous).
- **metal-nn** (default for GPU renders ≤ 64 spp, images ≤ 2160×2160): `metal_nn.rs` / `metal_nn.metal` run
  OIDN 2.5's RT UNet with OIDN's own `rt_hdr_alb_nrm_small` weights (the network OIDN uses at
  `quality = fast`, which HB already chose for ≤ 64 spp). The weights are vendored in
  `crates/hb-render/weights/` (Apache-2.0, provenance in its README). Pre/post-processing is OIDN's:
  autoexposure, PU transfer function, aux sanitising, padding to a multiple of 16.
- **oidn**: Intel OIDN loaded at run time from Blender (CPU; Metal device for ≤ 16 spp frames in persistent
  processes). Default for CPU renders, > 64 spp, and when `HB_OIDN_QUALITY` / `HB_OIDN_PREFILTER` ask for it.
- **atrous**: built-in edge-aware wavelet filter, for builds without OIDN (e.g. WASM).

How metal-nn runs:
- **Activations.** fp16 NHWC buffers with a 1-pixel zero border, so 3×3 convolutions read their padding
  from memory.
- **3×3 convolutions.** Implicit GEMMs on the GPU matrix units (Metal 4 `mpp::tensor_ops::matmul2d`).
  - One threadgroup computes 32 output pixels of a row for all output channels.
  - In NHWC the three taps of a kernel row are 3·C contiguous halves. So each kernel row is a single
    matmul over an overlapping strided view of the activation buffer: no im2col buffer and no
    threadgroup staging.
- **Fused pooling.** The 2×2 max pool is fused as four stride-2 GEMMs (one per pool phase) whose results
  share a register layout.
- **Upsample + concat + conv.** One kernel. For each output phase, the 3×3 conv over a nearest-upsampled
  tensor is an exact 2×2 conv on the low-res tensor with summed weights. The upsampled tensor is never
  built.
- **Last layer.** Applies OIDN's inverse transfer function and exposure, and writes f32 RGB.
- **On GPU renders.** The denoiser is encoded right behind the trace on the tracer's queue. It reads the
  accumulation buffers directly, with no AOV readback.
- **Pipelines.** Built once per process on the prewarm thread. Image sizes are runtime parameters, so a new
  size only allocates its buffers (plans for up to 3 sizes / 1 GiB are kept).
- **Validation.** `bench/denoise_quality.py` checks it against OIDN on the CPU and against the Cycles
  references; `crates/hb-render/examples/nn_denoise.rs` times it from `HB_DUMP_AOV` dumps
  (`HB_NN_PROFILE=1` prints per-kernel GPU times).

## 3. Token-Efficiency Design Principles
1. **Declarative Pipe + Relational Spatial Layout**: Zero integer vertex indices; semantic edge/face selectors (`top_rim`, `sharp`, `vertical`, `sides`) and relational positioning (`| on(base)`, `| align(base, x=center)`, `| ground()`).
2. **Fused Single-Turn Operations**: `hb_eval` executes DSL, runs deterministic spatial/topology/temporal lint, renders a preview/filmstrip, and exports `.glb`/`.blend`/`.mp4` in **one** MCP round-trip.
3. **Zero-Noise Deterministic Lint**: Clean builds emit 0 lint tokens. Defects emit structured 1-line diagnostics with exact penetration/gap metrics and camera framing fix hints.
4. **Delta-First State Observation**: `hb_observe` returns diffs from the prior turn rather than re-dumping the entire scene graph.
5. **Visual Compression via Contact Sheets**: 4-view geometry quads and 3x3 animation filmstrips with motion trajectory overlays pack an entire geometry/motion review into a single compact PNG.
6. **Transactional Exploration**: Instant content-addressed `snapshot` / `rollback` / `branch` lets agents backtrack without regenerating scripts.
