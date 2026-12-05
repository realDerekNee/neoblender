# NeoBlender Benchmarks (Round 4 — Apple M4 Max)

All Round 4 numbers below were measured on the same machine (**Apple M4 Max**, 14 CPU cores, 32-core Metal 4 GPU, 36 GB RAM, Blender 5.2.3 LTS RC Metal Cycles reference).

## Reproducing Benchmarks

```bash
# Build release binaries
cargo build --release -p neoblender-cli --bin neoblender --example warm_render

# 1. Persistent warm path-tracing speed (640x480, 4 / 12 / 32 spp)
GAPS=0 SPP=4,12,32 python3 bench/persistent_bench.py bench_persistent.json

# 2. Render quality vs Cycles 1024 spp reference (PSNR / SSIM + side-by-side PNGs)
python3 bench/quality_compare.py --out /tmp/hb_quality --hb-spp 12 --hb-high-spp 512 --cyc-spp 32 --ref-spp 1024

# 3. 61-frame path-traced animation sequence with incremental updates, motion blur, and temporal stability
./target/release/neoblender eval examples/02_studio_product_turntable.nb \
  --mp4 /tmp/anim.mp4 --mp4-pathtrace --shutter 0.5 --motion-steps 4 -W 640 -H 480 -s 12

# 4. Pure-Rust modeling evaluation & watertightness
for s in examples/*.nb; do ./target/release/neoblender eval "$s" --lint; done
```

---

## 1. Render Quality Parity vs Blender Cycles

Measured against Cycles 1024 spp (showcase scenes) and Cycles 512 spp (dedicated feature suite) rendered from identical exported `.blend` files on Apple M4 Max.

### Showcase Suite (512 spp Raw Convergence & 12 spp Default + Metal NN Denoise)

| Scene | Baseline 512 spp Raw | Round 4 512 spp Raw | Delta | Baseline 12 spp | Round 4 12 spp | Cycles 32 spp (Ref) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_precision_flange` | 41.60 dB | **49.92 dB** | **+8.32 dB** | 42.72 dB | **44.90 dB** | 50.05 dB |
| `02_studio_product_turntable` | 37.38 dB | **39.10 dB** | **+1.72 dB** | 36.56 dB | **37.28 dB** | 41.54 dB |
| `03_robot_arm_ik` | 41.74 dB | **49.01 dB** | **+7.27 dB** | 41.37 dB | **44.62 dB** | 50.88 dB |
| `04_architectural_pavilion` | 42.68 dB | **47.00 dB** | **+4.32 dB** | 41.91 dB | **43.71 dB** | 48.61 dB |

### Feature Quality Suite (Glass, Caustics, Rough Metals, DoF, Volumetrics vs Cycles 512 spp)

| Feature Scene | Baseline 256 spp Raw | Round 4 256 spp Raw | Round 4 32 spp + Denoise | SSIM (32 spp) |
| :--- | :---: | :---: | :---: | :---: |
| `q01_glass_transmission` | 38.52 dB | **40.24 dB** (+1.72 dB) | **44.96 dB** | 0.9911 |
| `q02_caustics` | 36.74 dB | **37.43 dB** (+0.69 dB) | **42.99 dB** | 0.9920 |
| `q03_rough_metals` | 40.58 dB | **46.49 dB** (+5.91 dB) | **46.88 dB** | 0.9941 |
| `q04_depth_of_field` | 44.72 dB | **45.61 dB** (+0.89 dB) | **45.98 dB** | 0.9922 |
| `q05_volumetrics_fog` | 11.18 dB *(unsupported)* | **32.65 dB** (+21.47 dB) | **39.32 dB** *(143 ms vs 29,065 ms Cycles)* | 0.9833 |

---

## 2. Metal GPU Path Tracing & Denoising Speed (Alternating A/B, 640×480)

Persistent warm renders (`warm_render`, median / min across 6 runs, alternating baseline vs Round 4 to control thermal cadence):

| Scene | 4 spp Base -> R4 | 12 spp Base -> R4 | 32 spp Base -> R4 | 12 spp Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `01_precision_flange` | 24.8 -> **16.9 ms** | 31.4 -> **20.9 ms** | 80.1 -> **52.2 ms** | **1.50×** |
| `02_studio_product_turntable` | 39.7 -> **21.2 ms** | 110.3 -> **46.5 ms** | 456.8 -> **347.2 ms** *(min 138.3 ms)* | **2.37×** |
| `03_robot_arm_ik` | 22.4 -> **17.2 ms** | 37.0 -> **21.9 ms** | 79.0 -> **63.5 ms** | **1.69×** |
| `04_architectural_pavilion` | 24.1 -> **22.9 ms** | 143.2 -> **55.7 ms** | 323.2 -> **192.6 ms** | **2.57×** |

Metal NN UNet denoiser (`800×600` GPU kernel time): **7.58 ms** (`NSG=1`) -> **6.01 ms** (`NSG=2`, `MTLMathMode::Fast`, **1.26× faster**).

---

## 3. Animation Engine (61 Frames, 640×480, 12 spp Path-Traced MP4)

| Scene | Baseline (Full Rebuild + Unfiltered) | Round 4 (Incremental Refit + Temporal) | Round 4 + Motion Blur (`shutter=0.5`, 4 sub-steps) | Incremental Update Cost (61 frames total) |
| :--- | :---: | :---: | :---: | :---: |
| `02_studio_product_turntable` | 13,451 ms *(220.5 ms/f)* · Flicker RMS 8.59 | **8,815 ms** *(144.5 ms/f, **1.53×**)* · RMS 7.96 | **9,492 ms** *(155.6 ms/f, **1.42×**)* · RMS **7.30** (-15.0%) | **13.5 ms** *(0.22 ms/f, 29.5% tris updated)* |
| `03_robot_arm_ik` | 5,036 ms *(82.6 ms/f)* · Flicker p95 2.00 | **4,380 ms** *(71.8 ms/f, **1.15×**)* · p95 **1.00** (-50%) | **3,814 ms** *(62.5 ms/f, **1.32×**)* · RMS **4.79** (-10.9%) | **16.5 ms** *(0.27 ms/f)* |

---

## 4. Modeling Kernel (Medians of 7 Runs, 100% Watertight)

| Benchmark Case | Baseline (`8eec28d`) | Round 4 | Speedup | Topology |
| :--- | :---: | :---: | :---: | :---: |
| `csg_sphere_union_diff` *(3-op sphere/cube/2×cyl)* | 47.34 ms | **34.35 ms** | **1.38×** | Watertight (nm=0) |
| `csg_multi_hole_64` *(5 high-seg CSG holes)* | 21.51 ms | **19.26 ms** | **1.12×** | Watertight (nm=0) |
| `subsurf_lvl3` *(6,912 tris)* | 2.65 ms | **1.27 ms** | **2.09×** | Watertight (nm=0) |
| `subsurf_lvl4` *(27,648 tris)* | 10.18 ms | **4.80 ms** | **2.12×** | Watertight (nm=0) |
| `shell_and_array` *(64-seg cup + 24× array, 24,576 tris)* | 5.24 ms | **3.46 ms** | **1.51×** | Watertight (nm=0) |
| `bevel_after_csg` *(3-seg fillet on CSG-holed plate)* | 1.86 ms *(fallback, no fillet)* | **2.35 ms** *(native multi-loop fillet)* | Native support | Watertight (nm=0) |

## 5. Animation experiments (Round 7)

The resident renderer still defaults to the established ordered CPU postprocess/encode pipeline. For small, sharp-shutter (`--shutter 0`) Metal animation workloads, two optional scheduling modes can be compared without changing resolution, samples, or the denoiser:

- `NB_ANIM_GPU_PIPELINE=batch` queues up to two independently owned scene/accumulator slots before waiting on the older trace, using the regular Metal command queue.
- `NB_ANIM_GPU_PIPELINE=overlap` additionally runs NN denoise on a second queue with an explicit event dependency on the completed trace. GPU timestamp-window intersection is reported as a diagnostic, **not** a guarantee of simultaneous GPU execution. Both modes are opt-in because queue/memory contention can outweigh any gain.
- `NB_ANIM_GPU_PIPELINE=0` (the default) keeps synchronous GPU trace/denoise with concurrent ordered CPU postprocess and encode.
- `NB_ANIM_STATIC_REUSE=0` disables exact cross-frame caching of a *fully unchanged* scene and camera. With temporal stability and a sharp shutter, the existing deterministic four-phase seed cycle permits reusing linear HDR/AOV results after the first four frames of an unchanged hold. This does not assume that a stationary surface in a changing scene has unchanged lighting; moving-scene partial-region reuse is not enabled.
- `NB_DEBUG=1` prints per-stage accumulated GPU AS build/refit, trace, denoise, CPU readback, temporal, tone, encoder pipe/flush and static reuse frame counts. Timings overlap and should not be summed to infer wall time.

Example:

```bash
NB_DEBUG=1 NB_ANIM_GPU_PIPELINE=batch ./target/release/neoblender eval \
  examples/03_robot_arm_ik.nb --mp4 /tmp/robot.mp4 --mp4-pathtrace \
  -W 640 -H 480 -s 12 --shutter 0
```
