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
│                (B) Multi-threaded SAH-BVH Monte Carlo PBR    │
│                    Path Tracer + A-Trous AOV Denoiser        │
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

## 3. Token-Efficiency Design Principles
1. **Declarative Pipe + Relational Spatial Layout**: Zero integer vertex indices; semantic edge/face selectors (`top_rim`, `sharp`, `vertical`, `sides`) and relational positioning (`| on(base)`, `| align(base, x=center)`, `| ground()`).
2. **Fused Single-Turn Operations**: `hb_eval` executes DSL, runs deterministic spatial/topology/temporal lint, renders a preview/filmstrip, and exports `.glb`/`.blend`/`.mp4` in **one** MCP round-trip.
3. **Zero-Noise Deterministic Lint**: Clean builds emit 0 lint tokens. Defects emit structured 1-line diagnostics with exact penetration/gap metrics and camera framing fix hints.
4. **Delta-First State Observation**: `hb_observe` returns diffs from the prior turn rather than re-dumping the entire scene graph.
5. **Visual Compression via Contact Sheets**: 4-view geometry quads and 3x3 animation filmstrips with motion trajectory overlays pack an entire geometry/motion review into a single compact PNG.
6. **Transactional Exploration**: Instant content-addressed `snapshot` / `rollback` / `branch` lets agents backtrack without regenerating scripts.
