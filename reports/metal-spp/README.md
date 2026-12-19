# Metal animation quality at the 8 spp transition

The left images use `11d87b0`. The right images use the revised defaults. Each shows frame 23 of the same 48-frame track at 64 requested spp. The clips use the resident MP4 path on an M4 Pro, 384×216, 24 fps, denoising and temporal stability enabled.

| Before | After |
|---|---|
| ![Living room before](interior-before.png) | ![Living room after](interior-after.png) |
| ![Bottle before](perfume-before.png) | ![Bottle after](perfume-after.png) |

## Diagnosis

The first frame is clean. Starting at 8 requested spp on eligible untextured shots, the next frame normally traced 2 fresh samples for opaque scenes or 3 with transmission. The same noisy pilot controlled both history acceptance and selective refinement. Rejected pixels had at most 8 or 1 additional samples respectively. Accepted pixels could use up to 62/64 or 61/64 prior radiance before denoising at 64 spp. Reprojecting and locally clipping this estimate feeds correlated patches back into the next frame. The Sobol stride also covered just the pilot, so refined indices could be reused on the next frame.

In the living room at 12 spp the original averaged 30.08 dB. Disabling the pipeline or GPU post alone gave 30.34 dB, disabling SIMD refinement 30.08 dB, capping history to two samples 35.36 dB, filling the pilot to 12 samples 37.63 dB and disabling sample history 37.68 dB. This isolates the regression to the pre-denoise sampling policy. At 64 spp the separate history-disabled control scored 39.54 dB and 35.05 dB.

Fresh samples now cover at least 8 spp and three quarters of the request. Refined pixels can spend the balance, subject to the queue's 8-bit count. History has at most a fifth of the weight in the denoiser input. The Sobol stride covers the requested budget. The ordinary post-denoise temporal filter uses its standard weight. The moving-glass guarded budget, textured path, and requests below 8 spp retain their own sampling paths. This buys quality with additional tracing time. It does not address GPU hangs.

## Regression check

Mean per-frame RGB PSNR of decoded MP4 against independent, non-temporal 256 spp RGBA8. The shared 1 and 7 spp controls are below the history threshold. See [all measurements](psnr.csv).

| Requested spp | Interior, before → after | Perfume, before → after |
|---|---:|---:|
| 7 | 36.46 → 36.46 | 30.21 → 30.21 |
| 8 | 29.70 → 37.04 | 26.78 → 30.46 |
| 12 | 30.08 → 37.79 | 26.46 → 31.28 |
| 64 | 29.25 → 39.62 | 26.08 → 34.98 |

One 64 spp bottle attempt exited with Metal `00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim`. A repeat completed. No failed output is scored.

Use a clean worktree on a Metal-capable Mac with FFmpeg, Python and NumPy. The script caches clips in `target/spp-check` and fails if 8, 12 or 64 spp falls over 0.3 dB below 7 spp in either scene.

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
mkdir -p target
old=$(mktemp -d target/original.XXXXXX)
git archive 11d87b0 -- crates Cargo.toml Cargo.lock README.md SKILL.md rustfmt.toml | tar -xf - -C "$old"
cp crates/neoblender-render/examples/spp_check.rs "$old/crates/neoblender-render/examples/"
(cd "$old" && cargo build --release --locked -p neoblender-render --example spp_check)
cargo build --release --locked -p neoblender-render --example spp_check
python3 reports/metal-spp/check.py "$old/target/release/examples/spp_check" target/release/examples/spp_check
```
