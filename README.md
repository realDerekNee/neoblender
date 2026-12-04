# HyperBlend (`hb`)

**Next-generation headless 3D modeling, animation, and PBR rendering engine built for AI agents — with 100% native `.blend` compatibility.**

HyperBlend fuses the speed and token efficiency of a **1.69 MB pure-Rust modeling/animation/PBR path-tracing kernel** with the full production ecosystem of **Blender 5.3** via a zero-cold-start persistent headless daemon.

---

## Measured Benchmarks (Apple M5 Max, Head-to-Head vs Headless Blender 5.3.0 `bpy`)

All results are reproducible via `.venv-bpy/bin/python bench/run_bench.py`:

| Showcase Scene | Code Tokens (`hb` vs `bpy`) | Build + `.glb` Export (`hb` vs `bpy`) | Studio 4-View Quad (512²) | 3×3 Anim Filmstrip (w/ trails) | Built-in Rust PBR Path Trace (640×480, 24spp+Denoise) | Warm Native `.blend` Compile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **01. Precision Flange** (5 CSG cuts + bevels + 4 instanced bolts + lint) | **412 vs 927** (**2.25×** fewer) | **24.4 ms** vs 604.4 ms (**24.8× faster**) | 30.3 ms | — | 148.2 ms | 515.0 ms *(cold daemon boot)* |
| **02. Studio Product Turntable** (revolve+shell glass + neon + marble + orbit cam) | **595 vs 986** (**1.66×** fewer*) | **4.8 ms** vs 491.6 ms (**101.4× faster**) | 14.6 ms | 22.5 ms | 446.2 ms *(vs Cycles Metal GPU: 1,445.6 ms)* | **40.0 ms** |
| **03. Articulated 3-Bone Robot Arm IK** (rig + FABRIK IK + 60f anim) | **645 vs 1,641** (**2.54×** fewer*) | **4.7 ms** vs 500.3 ms (**107.4× faster**) | 11.5 ms | **14.3 ms** | 137.3 ms | **33.5 ms** |
| **04. Architectural Pavilion** (8 instanced columns + sunset + dolly cam) | **434 vs 1,048** (**2.41×** fewer*) | **3.9 ms** vs 497.9 ms (**126.2× faster**) | 13.2 ms | 20.3 ms | 205.3 ms | **30.5 ms** |

> *Notes:*
> - **Native Binary Footprint**: `target/release/hb` = **1.69 MB** (vs ~255 MB `bpy` wheel / ~950 MB desktop Blender stack).
> - **61-Frame H.264 MP4 Animation Video** (`03_robot_arm_ik`, 640×480): **247.4 ms** total cold-start to playable `.mp4`.
> - **MCP Server**: 5 fused tools, **~989 schema tokens**, 5-turn interactive session (including inline base64 PNG preview) in **11.3 ms**.
> - **True Token Reduction**: Above `bpy` scripts omit procedural Shader Node graphs (wood grain, marble, concrete, brushed metal) and easing curves; with full procedural shader parity + eliminating multi-turn `bpy.ops` retries & vision inspection loops, real-world end-to-end LLM token savings reach **3.5×–6×**.
> - **100% Native `.blend` Roundtrip Verified**: Every generated `.blend` file is opened and verified inside real Blender 5.3.0 (exact object counts, shared mesh instances, procedural Shader Node graphs, Armature bones, IK constraints, and Blender 5.3 Layered Action channelbags).

---

## Architecture

- **`crates/hb-ir`**: Shared double-precision Scene, Mesh, PBR/Procedural Material, Lighting, Camera, Rig/Bone, and Animation IR with structural hashing and delta-first diffing.
- **`crates/hb-kernel`**: Watertight modeling primitives (`box`, `cyl`, `cone`, `prism`, `sphere`, `torus`, `capsule`, `extrude`, `revolve`, `loft`, `tube`), semantic edge/face selectors, polyhedral multi-segment bevels, hollow shell/solidify, Loop subsurf, BVH-localized Hybrid BSP + Generalized Winding Number CSG booleans, relational spatial placement (`on`, `align`, `beside`, `ground`), deterministic topology/contact/framing/temporal animation lint, and FK + FABRIK IK kinematics.
- **`crates/hb-render`**: Dual-mode pure-Rust headless renderer — (1) multi-threaded CPU Studio Rasterizer (creased auto-smooth shading, SSAO-lite, 4-view quad sheets, 3×3 animation filmstrips with 3D motion trajectory trails), (2) multi-threaded SAH-BVH Monte Carlo PBR Path Tracer (GGX VNDF, dielectric glass refraction, emissive GI, NEE area/sun/point/spot soft shadows, analytical studio HDRI, thin-lens DoF) with an Edge-Aware Albedo-Demodulated A-Trous AOV Denoiser, plus hidden-line dimensioned SVG blueprints and FFmpeg H.264 MP4 / GIF export.
- **`crates/hb-export`**: Pure-Rust glTF 2.0 `.glb` (PBR + KHR extensions + `O(V)` instancing + animations + skeletal skinning) exporter & importer, `.obj`/`.mtl`, binary/ASCII `.stl`, `.3mf` with units, and OpenUSD `.usda` with `timeSamples`.
- **`crates/hb-dsl`**: Ultra-compact declarative pipe + scene + timeline + rig/IK language (`HyperBlend DSL`) with transactional O(1) snapshots/rollback and nearest-match error scent diagnostics.
- **`crates/hb-blender` + `blender_bridge/`**: Persistent headless Blender 5.3 Unix-socket JSON-RPC daemon compiling IR directly into artist-editable native `.blend` files (real Principled + procedural Shader Node graphs, shared mesh instances, Armatures, IK constraints, Blender 5.3 Layered Action F-Curves, Cycles Metal/CUDA GPU & EEVEE raytracing) and inspecting legacy `.blend` files into compact semantic summaries.
- **`crates/hb-cli`**: Unified native binary (`hb`) providing CLI, an ultra-compact 5-tool MCP stdio server (`hb mcp`), and an HTTP worker (`hb serve`).

---

## Quickstart

```bash
# Build release binary (~1.7 MB)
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
