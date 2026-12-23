# Renderer integration on the shared Mac

Run in the checked-out integration worktree, with the workspace's existing neoblender-renderer sibling data, Blender 5.3, FFmpeg, Python 3.12, NumPy, SciPy, Pillow and scikit-image. Use the source files and checksums in ../production/README.md. Select a new round name for every new executable. Save each branch SHA and the compiler versions first. Never mutate the frozen input images during a round.

```sh
cargo build --release --offline -j 4 -p neoblender-render -p neoblender-cli --bin neoblender --example gpu_bench --example production --example volume_ir --example volume_frames
mkdir -p target/intbin
cp target/release/neoblender target/release/examples/{gpu_bench,production,volume_ir,volume_frames} target/intbin/
py=../.nb-venv/bin/python3
r=${ROUND:?Set ROUND to a new round such as r7}
fifo=../../neoblender-renderer/tools/gpu-lock.sh
for group in phone_dark perfume_glass speaker_light; do
    "$fifo" --run /bin/zsh bench/integrated/batch.sh "$r" "$group" || exit 1
done
for group in water water-cy capture motion volume volref; do
    /bin/zsh bench/integrated/batch.sh "$r" "$group" || exit 1
done
for s in classroom monster; do
    "$py" bench/integrated/locked.py production cycles "$s" --profile scene --round "int${r#r}" --height 1080 --passes 32 --runs 3
    "$py" bench/integrated/locked.py production neo "$s" --profile scene --round "int${r#r}" --height 1080 --passes 32,64,128 --runs 3
    "$py" bench/integrated/locked.py production cycles "$s" --profile scene --round "int${r#r}" --height 1080 --passes 32r --chunks 4 --parts 4
    "$py" bench/integrated/locked.py /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "target/production/$s/int${r#r}/cycles_512r.json"
done
for case in product water production; do
    "$py" bench/integrated/measure.py "$r" "$case"
done
```

The shared Mac uses the workspace FIFO. Each measured command enters the queue through `python3 ../../neoblender-renderer/tools/gpu_lock.py run --`. There is no legacy polling fallback. Start batch.sh directly to release the lock between commands. A short group can instead run under one parent FIFO ticket. The 570-second safety limit is shared by all measured children in that group and excludes time waiting for the ticket. An expired or lost slot invalidates the measurement. A truncated movie never qualifies. Every measured job verifies PID, inode, and process ancestry and takes an advisory lock on the same inode. Other renderers, lost leases, command buffer errors and retries invalidate a job. Only the video encoder belonging to the measured CLI is exempt. Archive raw logs before retrying. Keep the GPU free for other teams between batches. The scene cache, volume parts and raw production images live in target. Reuse reference pixels only with verified identical geometry, settings and camera. Recreate timed controls for the new round.

Product tests require every seed to pass PSNR, SSIM, edge PSNR and the outlier-pixel count on the Studio Cycles 8192 image. Compare every metric with the actual timed Cycles frame and the original acceptance floor. The water test applies eleven independent-seed tests. Real scenes use the Cycles 32 control and Cycles 512 split reference. Fog compares both directions of a held-out pair of 1024-sample images. Motion checks F090 before attempting the expensive full reference pass. A failed checkpoint rejects a movie. A successful checkpoint alone cannot validate 181 frames. Use phone.py with refs, cycles SPP, then parity SPP for that check. Cycles PNG times alone exclude video encoding.

A full workload is one copy of every still plus one complete movie. Divide the sum of qualified Cycles times by the sum of qualified integrated times only after all eight pass. Report incomplete matches separately. Archive.py is an offline diagnostic for archived core outputs only.

The speaker group uses paced 64 spp with a 0.05 threshold. The shared Mac experienced speaker hangs at 720p, fixed 128 spp with seeds 233 and 2027. Leave that combination suspended, including the paced path. Never submit a fallback on the same ticket after a fault. Use a scene name with energy.py (for example, water) to limit readback to that scene. Archive interrupted trials outside the active stills directory. On the shared Mac, split the 96 spp control over two tickets as described below. For a positive film result, verify that the 181 per-frame comparisons are from exactly those deliveries. The F090 threshold is the original 64-spp static score in video-denoise/quality.csv, with a separate diagnostic rescoring the still on the common reference.

Run summary.py ROUND after the three measure.py passes, the volume score, and the movie checks. It exports summary.csv and totals.json, leaves missing and unqualified ratios blank, and keeps unmatched times visible. For water the eleven numeric checks are necessary, and visual approval is separate. Treat all ratios as comparisons to the tested controls only.

## Bounded 96 spp Cycles delivery

Run each group in sequence, with one outstanding ticket. Keep the same revision, machine, Blender build and film input throughout. The four segments cover frames 0–39, 40–85, 86–132 and 133–180. Each timed segment includes a fresh first frame and lossless RGB encoding. The final wall time is the sum of the four active delivery times and the measured stream copy. Queue waits and quality checks are excluded. Preserve the split timing label when reporting this result.

```sh
fifo=../../neoblender-renderer/tools/gpu-lock.sh
for group in film-0 film-1 film-2 film-3 film-join; do
    "$fifo" --run /bin/zsh bench/integrated/batch.sh "$r" "$group" || exit 1
done
# Once the complete raw Cycles r256 reference is available
"$fifo" --run /bin/zsh bench/integrated/batch.sh "$r" film-score
```

The join checks the provenance, coverage and timings before muxing. Compare all 181 decoded RGB frame digests before writing cycles96.json. The common stability pass generates parity-96.csv from the same decoded delivery. If any part fails, archive it and do not accept a partial film.

## Physics R1 amendment

Use the frozen physics suite at 23e3a59. The first audit supplied three renderer fixes through bb17d29. Round 3 includes all six audited ports listed in physics-audit/r3/BRANCHES.md. physical.py prepares disposable, instrumented crates at the current revision and reads five frozen reference arrays from the audit evidence archive. Never time those binaries. Their linear readback is before the 8-bit transform. Run the audit and offline scoring in separate processes.

```sh
"$py" bench/integrated/physical.py "$r" build cpu cpu-sharp cpu-reference
/bin/zsh bench/integrated/batch.sh "$r" physics
/bin/zsh bench/integrated/batch.sh "$r" actual
/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 bench/integrated/linear_refs.py
/bin/zsh bench/integrated/batch.sh "$r" linear
/bin/zsh bench/integrated/batch.sh "$r" linear-rest
"$py" bench/integrated/measure.py "$r" product
"$py" bench/integrated/measure.py "$r" water
"$py" bench/integrated/measure.py "$r" production
"$py" bench/integrated/summary.py "$r"
```

Raw production sums and the volume mean must still be present for linear-rest. The default suite and SHARP + DELTA ablation are reported independently. The latter cannot certify the former. Each trial must meet both its original numeric gates and the actual timed control. Check failures per trial in the CSV files. In summary.csv display_pair_ok records the two image tests before certification. totals.json separately requires the 45 common tests, all eight rows and the motion checks. No interpolation or per-frame extrapolation is used.

For the full movie, stability.py ROUND native checks 181 frames relative to the video team's existing independent raw 256 samples (seed 587). Their timing logs are excluded. This is a supplementary diagnostic. For a positive result use stability.py ROUND cycles under the workspace FIFO with the full independent r256 sequence and decoded Cycles and integrated deliveries. The 17-frame synthetic motion test follows physics R1. It cannot certify any full film on its own.

## Current measurement policy

From round 9, use each saved scene with `--profile scene` on both engines, including every reference part and linear replay. Check effective clamp, glossy filter, six path limits and source file hashes. Round 11 uses standard OIDN, full product guides and the accurate prefilter. Keep joint filtering out of certification until it reproduces detail. Mirror any short Metal bands and explicit serial pacing on the linear pass. A failed command invalidates the trial. Skip the documented GPU Hang configurations.

Score the two independent production reference streams separately. Each pair must exceed 40 dB and each side must match or exceed the measured Cycles 32-sample scores. Keep the common 512-sample reference and its signed split error as separate checks. The procedure and replay inputs are in `reports/renderer-integrated/r11/independent`.

The R11 timed freeze uses `post-r6`. Its later `post-r7` comparisons are untimed. Starting with R12, use an R7-integrated renderer for all eight workloads and supply matching `post-r7` Metal receipts for both product and strict profiles. The common suite must include the four furnace measurements. Never carry timings across these revisions.

## Historical physical modes

Freeze the engine revision and the executables before entering the queue. For measurements based on 44316d5 the integration harness selects NB_PHYSICS_REFERENCE=1 for all measured native paths and linear replays. The R1 harness at 1f2714b remains the reproduction point for the original defaults. Never compare a timed run using one mode with an audit of another. Run the CPU checks with `physical.py r2 build cpu cpu-sharp cpu-reference`, and the Metal and motion checks via the physics batch. The two additional modes diagnose differences. Only the measured configuration can qualify. The production captures and reference files in target must match the current scene and camera. The reducer requires energy replays at the selected budgets for all seven stills, the 45 distinct Metal probes and the real film stability test. Signed per-scene RGB deviations and isolated pixels are published alongside the original gates. The R3 audit amendment requires absolute linear mean error ≤ 2% and worst-channel error ≤ 3% for every selected still and seed. Nonfinite values, duplicate trials and missing replays block certification. A failed film stability check suppresses the film ratio and total. A subset ratio can appear only for a proper subset of the workload. Use the frozen audit binary only for readback.

Rounds 4 through 8 used the explicit production profile `audit` on both timed engines, the 512 spp Cycles reference and all production energy replays. It sets both clamps and glossy filtering to zero and matches the glossy bounce limit to the total bounce limit. The original `physical` profile retains the source direct clamp and rejects environment overrides. Results and references from those profiles cannot be mixed. The audit score checks the actual controls and both depths in every record.
