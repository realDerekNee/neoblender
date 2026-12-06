# NVIDIA GPU backend (OptiX + CUDA)

`--features cuda` adds a third path-tracer device next to the CPU (BVH4) and Metal backends: OptiX traces rays on
the RT cores, CUDA kernels shade, and the image is denoised and display-transformed on the GPU. It renders the same
prepared scene as the other two devices (same flattened triangles, light set, world map, Owen-scrambled Sobol
sampler, Principled closure and AgX transform), and `tests::gpu_matches_cpu` checks it against the CPU image
(50 dB on the Pro 6000).

## Build

Needs the CUDA toolkit (12+; tested 13.4) and the OptiX SDK headers (9.0, e.g. `git clone --branch v9.0.0
https://github.com/NVIDIA/optix-dev`):

```bash
export CUDA_PATH=/usr/local/cuda OPTIX_ROOT=$HOME/optix-dev
cargo build --release -p neoblender-cli --features cuda --bin neoblender
```

`build.rs` compiles `src/cuda/*.cu` to PTX with `nvcc` (`HB_CUDA_ARCH`, default `compute_75`, i.e. Turing and newer;
the driver JIT-compiles for the installed GPU and caches it) and the C++ host shim with the system C++ compiler
(MSVC on Windows). Without the toolkit or headers the feature still builds (CI does this) and the backend reports
itself unavailable at run time. The CUDA driver and OptiX are loaded at run time (`libcuda.so.1` / `nvcuda.dll`), so
the same binary runs on machines without an NVIDIA driver, on the CPU.

## Use

`--device gpu` (or `auto`, the default) picks Metal on macOS and the NVIDIA GPU elsewhere. Environment:

| Variable | Effect |
|---|---|
| `HB_DEVICE=cpu` | force the CPU tracer |
| `HB_CUDA_DEVICE=<n>` | CUDA device ordinal |
| `HB_DENOISER=optix` (default) / `oidn` / `atrous` / `none` | GPU OptiX AOV denoiser, OIDN 2.x on the CUDA device (needs its CUDA module, e.g. Blender's `lib/libOpenImageDenoise.so.2`: `HB_OIDN_LIB`, else found next to `NEOBLENDER_BLENDER`), CPU A-Trous, off |
| `NB_ADAPTIVE=off` / `<threshold>` / `auto`, `NB_ADAPTIVE_MIN=<n>` | adaptive sampling (Cycles' criterion, `src/adaptive.rs`; on by default for denoised stills, noise threshold 0.01) |
| `NB_WF_PATHS` / `HB_WF_MAX_PATHS` | paths per wavefront batch (default 16M, ~4.7 GB of path records) |
| `HB_OIDN_PREFILTER=1` | OIDN: denoise albedo / normal first (Cycles' "accurate" prefilter) |
| `HB_CUDA_WAVEFRONT=0` | megakernel instead of the wavefront pipeline (diagnostic) |
| `HB_GPU_DISPLAY=0` | display transform on the CPU instead of the GPU |
| `HB_DEBUG=1`, `HB_CUDA_DEBUG=1` | timings (also of the one-time setup: driver, context, OptiX, pipelines, denoiser); OptiX compile log, register and stack statistics |

The AgX display transform uses Blender's `AgX_Base_sRGB.cube` LUT when it can find a Blender install
(`NEOBLENDER_BLENDER`, `HB_AGX_LUT`, or the usual locations), as on the CPU.

## Layout

- `src/cuda/nb_device.h` — shading shared by both CUDA modules: sampler, procedural textures, Principled closure
  (five fixed register-resident lobe slots), lights, world, volumes, `shade_step` (one path segment, NEE shadow rays
  returned as requests).
- `src/cuda/nb_pt.cu` — OptiX programs: `__raygen__wf_intersect` / `__raygen__wf_shadow` (wavefront steps),
  `__raygen__render` (megakernel), `__raygen__guides` (ideal-specular denoiser guides), closest-hit / any-hit / miss.
  Feature switches (alpha transparency, volume, transmission) are bound at module compile time.
- `src/cuda/nb_wf.cu` — CUDA wavefront kernels (`wf_shade`, which starts bounce 0 from the recomputed camera ray,
  `wf_resolve`, warp-aggregated queue compaction), adaptive-sampling check / dilate kernels, resolve, GPU display
  transform; compiled once per feature combination plus once as the extended kernels (variant 8: image maps,
  camera background, three.js source-light replay, depth fog).
- `src/cuda/nb_host.cpp` — host shim: driver / OptiX loading, pipelines, acceleration structures (refit + periodic
  rebuild for animation sessions), launches, OptiX and OIDN denoisers.
- `src/cuda_pt.rs` — Rust side: packs the same records as `metal_pt.rs`, scene cache, animation session.

## Scene features

Everything the CPU tracer renders: DSL and bpy scenes, and captured three.js scenes with image maps (base /
roughness / metalness / emission / AO / normal / alpha, cutout and blend), camera background colour or image,
source-light replay (ambient, camera-only emission, direct-only rough surfaces), depth fog and physical `thickness`.
The capture features run in one extended kernel variant so the DSL kernels keep their register budget. The first
render that needs a new OptiX pipeline variant compiles it once (about 0.25 s, plus about 1.3 s for the guide pass of
scenes with glass or mirrors); OptiX caches the result on disk. The CUDA kernels ship as machine code.

## Performance notes

- Avoid partial stores into the path records: on the RTX PRO 6000 (ECC on) a 12-byte store into a 16-byte AOV
  record made the first bounces of the shading kernel up to 50% slower. Write whole 16-byte lanes.
- Bounce 0 has no camera-ray pass: the intersect kernel builds the camera ray from the path id and stores only the
  32-byte ray it traced; the shade kernel rebuilds the sampler and state and shades that exact ray (both kernels are
  compiled separately, so recomputing the ray there could round differently).
- 16M paths per batch keep the late bounces' queues full (13-17% faster than 4M at 128 spp; 32M adds ~3%).
- Keep long, rarely run helpers out of `wf_shade` (`NB_COLD`: contact partner lookup, local light selection).
  Inlined together they made the compiler stop overlapping the hit-record loads: the same instruction count with
  twice the memory-latency stalls (glass 140 -> 170 ms at 128 spp). Check with `ncu --metrics
  regex:smsp__average_warps_issue_stalled_.*_per_issue_active.ratio -k wf_shade`, not with the register count.
- Wavefront kernels launch 64-thread blocks: at 160-230 registers a 256-thread block leaves 8 resident warps per SM,
  64-thread blocks reach 10-12 (flange / pavilion 8-11% faster, glass and caustics unchanged).
- One `optixTrace` call site in `closest_hit_raw` (a loop over the opaque and transparent structures): every inlined
  site is a continuation the OptiX compiler saves the live state around. With one site per case the guide pass took
  9 s to compile per variant (first glass render 10.5 s on a fresh machine), now 1.3 s; traced paths also got 2-9%
  faster.
- Tried and dropped: sorting each step's queue by material before shading (3-5% faster on robot / pavilion, 20-30%
  slower on glass: the sort and the scattered path records cost more than the coherence gains); hardware-first
  exact-surface continuation with a retry past the source triangle (turntable 7% slower); register caps.
- A one-shot CLI render spends ~0.45 s outside the path tracer: CUDA driver and context ~160 ms, OptiX context
  ~70 ms, first allocations ~25 ms, first denoise ~45 ms, and ~100 ms of driver teardown at process exit. A
  long-lived process (the MCP server) pays these once.

## Windows

`build.rs` finds the CUDA toolkit (`CUDA_PATH`, else the newest `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*`)
and the OptiX SDK (`OPTIX_ROOT`, `%USERPROFILE%\optix-dev`, else the newest `C:\ProgramData\NVIDIA Corporation\OptiX
SDK *`), runs `nvcc` with the MSVC compiler and environment the `cc` crate finds (no Developer Prompt needed) and links
`cfgmgr32` / `advapi32` for the OptiX loader. `NB_CUDA_STUB=1` forces a stub build. Checked: `cargo check --target
x86_64-pc-windows-msvc` of the CLI and renderer with the feature, and the host shim against MinGW's Windows headers.

## Benchmark against Cycles

`bench/nvidia_vs_cycles.py` renders every scene with NeoBlender (`gpu_bench` example, in-process) and with Cycles on
the same GPU (OptiX device, OptiX and OIDN GPU denoisers, adaptive sampling, persistent data; `bench/cycles_gpu_bench.py`
inside one Blender process), against 16384-spp references from both renderers, and reports the time each needs for
the same PSNR, plus contact sheets. Animations go through the incremental animation renderer (scene resident on the GPU,
refits) and Cycles' per-frame renders. Stages `nb_adapt` / `cyc_adapt` sweep adaptive sampling on both renderers, and
the report's quality tiers give, for NeoBlender's own-reference PSNR at 4 / 16 / 128 fixed samples, the fastest
configuration of each renderer reaching it (plus a count of outlier pixels, to catch left-over fireflies).
