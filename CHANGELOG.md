# Changelog

All notable changes to NeoBlender (formerly HyperBlend) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - v0.2-dev

### Rendering and previews

- Capture [LightMix layers](docs/CPU_RENDERING.md#light-groups) once and adjust brightness, colour and exposure in CLI, MCP or JavaScript. Save a linear FLOAT EXR with optional ZIP compression. Try the [Meridian example](examples/06_meridian_lightmix.nb).
- Refine a CPU preview within a pixel budget. Reuse unchanged geometry, use a spatial index for large lighting rigs and opt into guided denoising at low sample counts.
- Render Studio stills and filmstrips with 1, 4 or 16 samples. Preview mapped materials, procedural textures, bump detail, soft contact shadows and transparency. Dense previews retain fewer projected faces. Animated sheets and video share static geometry and visibility when the camera allows it.

- Added a [progressive CPU preview](docs/CPU_RENDERING.md#refining-a-single-camera) and the private npm package's [`Scene.createPreview` and `createTracer`](npm/README.md#progressive-previews). Viewers can reuse geometry across light edits and keep same-named images separate.
- Reuse verified CPU traversal layouts, wide nodes and glass contacts where inputs match. Refresh changed texture and world sources. Validate cached world and GGX tables before reuse.
- Preserve scalar glass thickness, attenuation, tint and independent alpha through GLB round trips. Share the thin and absorbing glass paths between Metal stills and animation.
- Added a CPU-only switch for Metal hosts, deterministic comparison probes and reference tests for materials and transmission.

### Live view

- `NEOBLENDER_LIVE=share` streams every CLI, MCP and HTTP call to a room on [neoblender.flowith.io](https://neoblender.flowith.io). Anyone with the link watches the scene being built. The link is printed on stderr, handed to MCP agents once with their first answer (asking them to give it to the user), and reported by `serve` in `/health`. CLI calls from one folder share a room for 12 hours. A room keeps its session for 30 days after its last frame, so a link opened after the agent has finished shows the whole build. Path-traced, Cycles and EEVEE stills reach watchers also when they are saved to a file. Big scenes: CLI calls send only meshes the room lacks, large calls are split into several frames, a mesh too large to stream is shown as its outline (and the user is told), rooms keep 384 MB of history (streamed from storage to late joiners), and the viewer redraws shadows only on change, batches settled parts, and steps quality down when frames are slow. `NEOBLENDER_LIVE=http://127.0.0.1:7788` streams to a local relay (`live/relay.ts`) instead. Tool answers are unchanged, and nothing is sent unless the variable is set.
- Frames carry the call, the scene and only the meshes not sent before: deflated headers, welded meshes quantised to 16 bits with varint index deltas (about 3 KB per step), and renders as progressive JPEG.
- The viewer and the site are in [`live/`](live/README.md): three.js, annotation cursors for each agent, a time-lapse for long sessions, and rooms with late join.
- `revolve()` warns when both ends of a profile sit off the axis, because the profile is capped into a solid disc rather than a ring.

### Verified scene edits and asset delivery

- Guard explicit output paths against input and artifact collisions in the native and Node CLIs. The JSON error code is `OUTPUT_CONFLICT`.
- Reuse mesh observations and unchanged snapshot data across scene edits. List and drop individual named snapshots. Failed edits restore geometry and camera settings.
- Keep material coordinates and anisotropy through GLB round trips. [Bake procedural maps](docs/AGENT_DELIVERY.md#bake-textures-for-other-viewers) for other viewers. Preserve animation timing, initial joint transforms, IK poses and joint limits.
- For Rust callers, account for the new `TriMesh::texture_spaces` field in struct literals. The WebAssembly host's Rust `Core::session` now uses `EditorSession`. Convert a `SceneSession` with `EditorSession::from` and recover it with `into_inner()`.

- Unified native IK baking for GLB export in CLI, MCP, WebAssembly and device estimates. Verified binary animation keys on read-back and fixed the wasm32 denoiser module selection.
- Made `on` and `stack` follow support edits by default in the active DSL session. Added `follow=false` to opt out and `require_expect` to guard MCP edits.
- Added a through-cut path for straight extrusions, with fallback to general CSG. Preserved eligible Boolean stacks in Blender after evaluating and checking them.
- Added [end-to-end regression instructions](docs/AGENT_DELIVERY.md).

### Round 4 — Engine Parity, GPU Wavefront, Incremental Animation & Modeling Hardening
- **Render Quality (Cycles Parity)**:
  - Fixed Blackman-Harris pixel filter window width (`FILTER_WIDTH = 3.0`) to match Cycles `filter_width=1.5` radius, lifting raw 512 spp PSNR by +4.3 to +8.3 dB on hard-surface and architectural scenes.
  - Added multiscatter GGX dielectric glass energy-compensation 16³ LUTs (`glass_e`, `glass_e_inv`, `glass_e_avg`, `glass_e_inv_avg`) on both CPU and Metal GPU.
  - Fixed grazing smooth-normal reflection clamping, coplanar glass/transparent shadow pass-through (`skip_tri`), and Cycles bounce limit parity (`>` vs `>=`).
  - Added homogeneous world volumetric scattering (`env(..., fog=..., fog_color=..., fog_anisotropy=...)`) with 3-channel spectral MIS distance sampling, Henyey-Greenstein phase function, volumetric NEE, and Blender `World.Volume` bridge parity (39.3 dB vs Cycles 512 spp).
- **Render Speed (Metal GPU & Denoising)**:
  - Implemented a split Metal Wavefront Path Tracer (`wf_raygen`, `wf_intersect`, `wf_shade`, `wf_shadow`, `wf_resolve`) with SIMD-group ballot compaction and indirect GPU dispatch, auto-selected for refractive/transparent/volumetric scenes.
  - Replaced 3× finite-difference procedural bump queries with exact analytic 3D Perlin/FBM/Wave gradients (3× fewer Jenkins hashes per bump evaluation).
  - Added variance-based GPU adaptive sampling (`HB_ADAPTIVE`), Metal function-constant pipeline specialization (`FC_HAS_TRANSPARENT`, `FC_HAS_VOLUME`), `MTLMathMode::Fast`, GPU scene/env/accumulation buffer pooling, and on-disk caches for GGX LUTs and baked environment maps.
  - Tuned Metal NN UNet denoiser (`NSG=2`, `MTLMathMode::Fast`) for ~21% faster GPU denoising on Apple M4 Max.
- **Animation Engine**:
  - Added Catmull-Rom cubic Hermite spline (`ease="catmull_rom"`), shortest-arc quaternion SLERP (`ease="slerp"`), and `Clamp` / `Cycle` / `PingPong` track extrapolation.
  - Added object & rig constraints: `look_at`, `copy_loc`, `copy_rot`, `limit_loc`, `bone_limit`, and explicit IK pole targets (`ik(..., pole=...)`).
  - Built `IncrementalSceneTris` and `GpuAnimSession` for incremental per-frame updates: precomputes local crease-aware normals and Metal `Refit` BVHs once, patching and refitting only moved objects per frame (<0.3 ms/frame update cost).
  - Added continuous camera + multi-substep object shutter motion blur (`--shutter`, `--motion-steps`) and SVGF-style screen-space temporal reprojection with 3×3 variance clamping (`TemporalFilter`) to suppress denoiser flicker across frames.
- **Modeling Kernel**:
  - Accelerated CSG booleans with dual-BVH triangle-pair localization (`overlapping_tri_masks`), BVH ray-parity fast inside/outside classification (`classify_inside_fast`), parallel `rayon::join` BSP build/split, and stack-allocated polygon splitting.
  - Upgraded `bevel_mesh` with Eberly bridge-cut triangulation and global collinear vertex simplification to natively produce watertight chamfers/fillets on planar faces with CSG holes.
  - Replaced `BTreeMap`/`BTreeSet` in Loop subdivision (`loop_subdivide_once`) with a flat sorted half-edge pass + exact open-boundary stencil (~2.1× faster), sped up `shell_mesh` and `array_linear`/`array_radial`, and upgraded `decimate_mesh` to centroid-averaged vertex clustering.
- **Repository & Documentation**:
  - Standardized all repository code, benchmarks, and docs to English; added `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, issue/PR templates, GitHub Actions CI, and workspace rustdoc.

### Round 3 — Metal NN Denoiser, Fast CSG & Warm Blender Bridge
- Implemented hand-written Metal 4 compute UNet denoiser (`metal_nn.metal`) running OIDN 2.5 `rt_hdr_alb_nrm_small` weights directly on the path tracer's GPU buffers (~2.8 ms on Apple M6).
- Lazily loaded Metal/Foundation frameworks so non-GPU CLI invocations pay zero Metal init overhead.
- Sped up CSG welding/T-junction repair and vectorized Blender `.blend` compilation (`foreach_set` + empty homefile reset).

### Round 2 — Hardware Metal Path Tracer & WASM/npm Package
- Added hardware ray-tracing Metal GPU backend (`metal_pt.rs` / `metal_pt.metal`) matching the CPU path tracer statistically (>70 dB parity).
- Added WebAssembly / npm package (`npm/`) with portable-math determinism.

### Round 1 — Cycles-Matched Shading & BVH4 CPU Path Tracer
- Replaced prototype shader with Cycles-matched Principled BSDF, Owen-scrambled Sobol sampler, 4-wide SIMD BVH4, spherical-rectangle area lights, importance-sampled environment maps, OIDN integration, and AgX view transform.

## [0.1.0] - Initial Prototype
- Pure-Rust declarative pipe DSL (`hb-dsl`), IR (`hb-ir`), watertight modeling/CSG/IK kernel (`hb-kernel`), CPU studio rasterizer + initial path tracer (`hb-render`), multi-format exporters (`hb-export`), persistent Blender bridge (`hb-blender`), and unified CLI/MCP/HTTP server (`hb-cli`).
