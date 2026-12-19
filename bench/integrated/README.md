# Renderer integration on the shared Mac

Run in .worktrees/nb-integrated, with the workspace's existing neoblender-renderer sibling data, Blender 5.3, FFmpeg, Python 3.12, NumPy, SciPy, Pillow and scikit-image. Use the source files and checksums in ../production/README.md. Select a new round name for every new executable. Save each branch SHA and the compiler versions first. Never mutate the frozen input images during a round.

```sh
cargo build --release --offline -j 4 -p neoblender-render -p neoblender-cli --bin neoblender --example gpu_bench --example production --example volume_ir --example volume_frames
mkdir -p target/intbin
cp target/release/neoblender target/release/examples/{gpu_bench,production,volume_ir,volume_frames} target/intbin/
py=../.nb-venv/bin/python3
lock=../../neoblender-renderer/tools/gpu-lock.sh
r=r1
for group in products water water-cy capture motion volume volref; do
    "$lock" /bin/zsh bench/integrated/batch.sh "$r" "$group" || exit 1
done
for s in classroom monster; do
    "$py" bench/integrated/locked.py production cycles "$s" --round "int${r#r}" --height 1080 --passes 32 --runs 3
    "$py" bench/integrated/locked.py production neo "$s" --round "int${r#r}" --height 1080 --passes 32,64,128 --runs 3
    "$py" bench/integrated/locked.py production cycles "$s" --round "int${r#r}" --height 1080 --passes 32r --chunks 4 --parts 4
    "$py" bench/integrated/locked.py /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "target/production/$s/int${r#r}/cycles_512r.json"
done
for case in product water production; do
    "$py" bench/integrated/measure.py "$r" "$case"
done
```

Each batch holds the standard shlock. Direct invocation of locked.py also calls that script. Every measured job verifies PID, inode, and process ancestry and takes an advisory lock on the same inode. Other renderers, lost leases, command buffer errors and retries invalidate a job. Only the video encoder belonging to the measured CLI is exempt. Archive raw logs before retrying. Keep the GPU free for other teams between batches. The scene cache, volume parts and raw production images live in target. Reuse reference pixels only with verified identical geometry, settings and camera. Recreate timed controls for the new round.

Product tests require every seed to pass all three core gates on the Studio Cycles 8192 image. The water test applies eleven independent-seed tests. Real scenes use the Cycles 32 control and Cycles 512 split reference. Fog compares both directions of a held-out pair of 1024-sample images. Motion checks F090 before attempting the expensive full reference pass. A failed checkpoint rejects a movie. A successful checkpoint alone cannot validate 181 frames. Use phone.py with refs, cycles SPP, then parity SPP for that check. Cycles PNG times alone exclude video encoding.

A full workload is one copy of every still plus one complete movie. Divide the sum of qualified Cycles times by the sum of qualified integrated times only after all eight pass. Report incomplete matches separately. Archive.py is an offline diagnostic for archived core outputs only.

The products batch repeats the bright speaker at fixed 128 spp, chosen from an offline rescore of the archived quality ladder. Run group speaker for the 256 spp fallback. Use phone.py ROUND delivery 96 for a complete, timed lossless RGB Cycles movie. It holds the lock internally, keeps only one PNG at a time, and records the full elapsed time including encoding. For a positive film result, verify that the 181 per-frame comparisons are from exactly those deliveries. The F090 threshold is the original 64-spp static score in video-denoise/quality.csv, with a separate diagnostic rescoring the still on the common reference.

Run summary.py ROUND after the three measure.py passes, the volume score, and the movie checks. It exports summary.csv and totals.json, leaves missing and unqualified ratios blank, and keeps unmatched times visible. For water the eleven numeric checks are necessary, and visual approval is separate. Treat all ratios as comparisons to the tested controls only.
