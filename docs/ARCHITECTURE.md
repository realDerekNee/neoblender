# NeoBlender Architecture Specification

## 1. Mission
NeoBlender (`hb`) is a next-generation, agent-native headless 3D modeling, animation, and physically-based rendering engine with full bidirectional compatibility with traditional Blender (`.blend`) pipelines.

It bridges the gap between:
- **Ultra-lightweight pure-Rust modeling kernels** (millisecond startup, declarative pipe DSL, watertight CSG, zero-GPU previews, ~4x–6x fewer LLM tokens), and
- **Full production 3D suites like Blender** (photorealistic path tracing, procedural shader nodes, articulated armatures & IK, keyframe/F-Curve animations, and native `.blend` assets).

## 2. Dual-Core Hybrid Architecture

```text
AI Agent (Fused 5-Tool MCP / CLI / HTTP API, about 1,370 schema tokens)
        │  NeoBlender DSL (Modeling + Materials/Lighting + Timeline/Rig/IK)
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Core 1: Pure-Rust Fast Engine (`hb`, ~2-3 MB native binary)  │
│  • neoblender-dsl:     Declarative Pipe + Scene + Timeline language  │
│                Incremental rollback and named snapshots      │
│  • neoblender-ir:      Compact Scene/Mesh/Material/Rig/Anim IR       │
│  • neoblender-image:   Shared PNG/JPEG decoding and texture sampling  │
│  • neoblender-kernel:  Double-precision watertight meshes, BVH CSG,  │
│                semantic selectors, modifiers, relational     │
│                placement, FK + Blender-legacy IK, spatial &  │
│                temporal animation lint                       │
│  • neoblender-render:  (A) 3ms CPU Studio Rasterizer (4-view quad,   │
│                    3x3 animation filmstrips + motion trails) │
│                (B) Cycles-matched PBR path tracer: Metal GPU │
│                    (hardware RT) or CPU (BVH4), same Sobol   │
│                    sampler + OIDN-net denoiser (Metal / CPU) │
│                (C) Dimensioned SVG blueprints + FFmpeg MP4   │
│  • neoblender-export:  Native glTF 2.0 (.glb w/ PBR, instancing,     │
│                keyframe & skeletal animation), .usda, .obj,  │
│                .stl, .3mf                                    │
└───────────────────────────────┬──────────────────────────────┘
                                │ Incremental Scene & Motion IR
                                ▼
┌──────────────────────────────────────────────────────────────┐
│ Core 2: Persistent Headless Blender Daemon (`neoblender_bridge`)│
│  • Long-lived Unix socket JSON-RPC worker (0ms cold start)   │
│  • IR -> Native .blend compiler (Collections, Shared Mesh    │
│    Instances, Principled + Procedural Shader Node Trees,     │
│    Armatures, IK Constraints, Bezier F-Curve Actions, NLA)   │
│  • Legacy .blend -> Compact semantic scene summary (~300 tok)│
│  • Hardware GPU Cycles (Metal/CUDA/OptiX) & EEVEE Next       │
└──────────────────────────────────────────────────────────────┘
```

### Path tracer devices

On macOS, set `NB_DISABLE_METAL=1` before starting a process to keep both
the renderer and OIDN off Metal, including device probes and warm-up.
This is useful for shared displays and CPU-only validation. GPU-only
requests still require a compatible device. Restart a resident process to
change the setting. `neoblender doctor` reports the opt-out.
See [CPU still rendering](CPU_RENDERING.md) for the layout cache, guide
allocation and a paired release benchmark.

`crates/neoblender-render/src/pathtracer.rs` prepares the scene once (triangles, materials, light-selection CDFs,
baked world map with its sampling CDFs, multiscatter-GGX metal and dielectric glass tables, camera). The CPU
loop traces it with a 4-wide BVH (`bvh4.rs`) and skips CPU SAH BVH construction completely when running on GPU.
On macOS with a ray-tracing GPU, `metal_pt.rs` uploads the scene (cached across unchanged-scene renders via a
128-bit content hash), builds two hardware acceleration structures (opaque and alpha-transparent), and runs
`metal_pt.metal` with function-constant specialization (`FC_HAS_TRANSPARENT`, `FC_HAS_VOLUME`) and
`MTLMathMode::Fast`:
- **Hybrid Wavefront / Megakernel Execution**: Scenes with refractive glass, alpha transparency, or world
  volumetrics automatically run the split wavefront pipeline (`wf_raygen` -> indirect-dispatched
  `wf_intersect` -> `wf_shade` -> `wf_shadow` -> `wf_resolve` with SIMD-group ballot compaction), separating
  hardware ray-tracing registers from BSDF shading and compacting finished paths every bounce. Opaque
  non-volumetric scenes run the coherent 8×8 tile megakernel.
- **Analytic Procedural Bump Gradients**: 3D Perlin, FBM, and Wave textures compute exact analytic derivatives
  in a single pass (3× fewer Jenkins hashes than finite-difference bump queries).
- **Adaptive Sampling**: Variance-based early stopping (`HB_ADAPTIVE`, default threshold `0.015` at ≥ 12 spp
  with denoising) skips converged flat/background pixels while preserving full sample budgets on noisy regions.
- **World Volumetrics**: Homogeneous world scattering (`env(..., fog=..., fog_color=..., fog_anisotropy=...)`)
  uses RGB extinction, a Henyey-Greenstein phase function and single-scattering direct light sampling.
  The original distance sampler mixes exponential and equiangular proposals. Metal also samples the lit
  interval of a delta spot directly for small analytic rigs. [Bounded media](../bench/volume/README.md)
  on CPU and Metal use `fog_size`, optional `fog_center` and optional procedural `smoke_scale` / `smoke_phase`.
  Optional `volume_bounces` (0–4) adds RGB free flight and phase-sampled continuation rays to the direct
  estimate. The Blender bridge generates a volume material for the box. GPU and CPU distance proposals may differ.

With `--features cuda`, `cuda_pt.rs` + `src/cuda/` add an NVIDIA device (Linux / Windows): OptiX (RT-core) intersection
programs and CUDA shading kernels in the same wavefront structure (OptiX `wf_intersect` -> `wf_shade` -> OptiX
`wf_shadow` per bounce, camera rays recomputed in bounce 0 instead of a generation pass, then `wf_resolve`), refittable acceleration structures for animation sessions, the OptiX AOV or
OIDN-on-CUDA denoiser and the AgX display transform on the GPU. See [NVIDIA.md](NVIDIA.md).

All devices use the same Owen-scrambled Sobol sampler and AgX view transform (`gpu_matches_cpu`
parity >50 dB with fast math, >70 dB with `HB_METAL_SAFE_MATH=1`).

### Incremental Animation, Motion Blur & Temporal Stability

Multi-frame path-traced sequences (`AnimSequenceRenderer` in `pathtracer.rs` + `GpuAnimSession` in `metal_pt.rs`)
avoid full scene rebuilds per frame:
- `IncrementalSceneTris` (`bvh.rs`) precomputes crease-aware local-space normals once per rigid object and
  re-transforms only objects whose world matrix (or skin pose) changed between frames.
- `GpuAnimSession` builds Metal acceleration structures with `MTLAccelerationStructureUsage::Refit` once,
  patches only dirty triangle ranges into shared GPU buffers, and executes in-place hardware refits (<0.3 ms/frame).
- **Shutter motion blur** uses `--shutter` and `--motion-steps`. GPU sessions interpolate the camera and
  refit the scene at object substeps. The [CPU path](CPU_RENDERING.md#motion-blur-in-cpu-movies) evaluates
  midpoint poses, reuses geometry on camera-only moves and combines linear radiance before denoising.
- **Temporal Stability (`temporal.rs`)**: Screen-space world reprojection (using primary-hit depth in `acc_n.w`)
  with depth/normal/albedo disocclusion rejection and 3×3 neighborhood variance clamping suppresses frame-to-frame
  denoiser shimmer without ghosting.

### Modeling Kernel (`neoblender-kernel`)

- **Dual-BVH CSG Booleans (`csg.rs`, `bvh.rs`)**: `overlapping_tri_masks` restricts BSP construction strictly to
  triangle pairs whose AABBs overlap; `rayon::join` builds and splits both BSP trees in parallel; `classify_inside_fast`
  uses `O(log N)` BVH ray-parity with automatic Generalized Winding Number fallback near edges/seams.
- **Multi-Loop Watertight Bevel (`modifiers.rs`)**: Global collinear vertex simplification preserves half-edge
  pairing across CSG-split edges, while Eberly bridge-cut triangulation natively bevels planar faces with interior
  CSG holes.
- **Loop Subdivision & Modifiers (`modifiers.rs`)**: Flat sorted half-edge indexing replaces tree maps in
  `loop_subdivide_once` (with exact open-boundary Loop stencils); `shell_mesh`, `array_linear`, `array_radial`,
  and centroid-averaged `decimate_mesh` use pre-allocated flat passes.

### Denoisers

`HB_DENOISER=metal-nn|oidn|atrous` picks one; each falls back to the next (metal-nn → OIDN → A-Trous).
- **metal-nn** (default for GPU renders ≤ 64 spp, images ≤ 2160×2160): `metal_nn.rs` / `metal_nn.metal` run
  OIDN 2.5's RT UNet with OIDN's own `rt_hdr_alb_nrm_small` weights (the network OIDN uses at
  `quality = fast`, which HB already chose for ≤ 64 spp). The weights are vendored in
  `crates/neoblender-render/weights/` (Apache-2.0, provenance in its README). Pre/post-processing is OIDN's:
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
  references; `crates/neoblender-render/examples/nn_denoise.rs` times it from `HB_DUMP_AOV` dumps
  (`HB_NN_PROFILE=1` prints per-kernel GPU times).

## 3. Token-Efficiency Design Principles
1. **Declarative Pipe + Relational Spatial Layout**: Zero integer vertex indices; semantic edge/face selectors (`top_rim`, `sharp`, `vertical`, `sides`) and relational positioning (`| on(base)`, `| align(base, x=center)`, `| ground()`).
2. **Fused Single-Turn Operations**: `nb_eval` executes DSL, runs deterministic spatial/topology/temporal lint, renders a preview/filmstrip, and exports `.glb`/`.blend`/`.mp4` in **one** MCP round-trip.
3. **Zero-Noise Deterministic Lint**: Clean builds emit 0 lint tokens. Defects emit structured 1-line diagnostics with exact penetration/gap metrics and camera framing fix hints.
4. **Delta observation** compares the current scene with the last accepted observation. MCP, HTTP and the WebAssembly core use `neoblender_dsl::EditorSession`. It records each mesh replacement and attribute edit, retaining local bounds, summary fields and lazily computed rigid topology for unchanged visible meshes. Skins use the posed surface. Snapshots keep their own measurements and the live reader keeps its own delta baseline. Rust hosts can use `EditorSession::from(session)` and `into_inner()` with an existing `SceneSession`. Mutable access to the underlying public scene invalidates the active measurements. The standalone `SceneSession` continues to check mesh bytes directly.
5. **Visual Compression via Contact Sheets**: 4-view geometry quads and 3x3 animation filmstrips with motion trajectory overlays pack an entire geometry/motion review into a single compact PNG.
6. **Transactional exploration** saves scene metadata on incremental edits and records the original mesh, variable or Boolean operands on their first replacement. UV projection and rebinding a skin save only the attributes they change. A rejected edit restores the original buffers, including generated shot backdrops. A reset moves the previous state aside until validation succeeds. The plain Rust `SceneSession` copies its state for explicit snapshots. `EditorSession` copies metadata and shares frozen versions of meshes, Boolean operands and variables between named saves. Restoring a snapshot reuses live buffers when they still correspond to that version. Direct mutable access invalidates this optimization. Both modes share decoded image storage. `nb_tx` with `action="drop"` and an explicit name releases a saved version.
