# Studio capture for PR 72

This runner uses a disposable candidate worktree. Keep the product tree, this benchmark branch, and the output directory separate. Set `RUNNER_TEMP` to an absolute private scratch directory on the checkout volume with a clean detached candidate checkout under `trees/candidate`. Confirm free space with `df -k` before building. Run `bash scripts/gpu_review/studio/build.sh` on macOS arm64 with an existing offline Cargo cache and Metal toolchain. It checks space during the build and stops below 25 GB. The linked command observer requires ray tracing, records every interval at or above 100 ms and stops on a failed command, invalid clock or interval of at least 250 ms. The checkout receives the included no-retry edit. The artifacts include the exact change, source revision, build flags and hashes.

Verify the manifest via `verify_ci.verify_package(..., candidate_only=True)` with the full expected revision and the build ID in toolchain.txt. Check the compiled shader defines against the checkout. Write the returned metadata to package.json in the batch root and put all scene folders under its work directory.

On the Studio, use the existing lease implementation. Work on one scene at a time. Stop and retain a failed scene, including an invalid or incomplete command. Never resume into the same output. The per-ticket budget is 570 s with a 4 GB free-space floor. Cycles is an external process, so only Neo uses the linked command observer. If a successful image ticket overlaps ffmpeg it can be marked visual only. A contested ticket can never supply a time.

From this worktree, with the benchmark Python environment active and `pair` and `batch` set to absolute paths, each line below requests a separate comparison. Do not run them in parallel.

```sh
python -B scripts/gpu_review/project_stills.py --scene spring --phase capture --artifacts "$pair" --batch "$batch/work"
python -B scripts/gpu_review/product_stills.py --scene phone_dark --phase capture --artifacts "$pair" --batch "$batch/work"
python -B scripts/gpu_review/focus_stills.py --phase capture --artifacts "$pair" --batch "$batch/work"
```

Use the project runner for monster, classroom, junk-shop, barcelona-pavilion, lone-monk, racing-car and scanlands. Use the product runner for perfume_glass and speaker. The latter writes speaker_light. Only after the denoised focus pull passes the capture checks can the focus runner use the adaptive phase. First-frame sample counts cannot establish early stopping on other frames.

Keep the quality and speed decisions separate. A missing hash, unverified image, missing reference, unqualified registration or failed quality check is ineligible for a ratio. Never substitute another revision's clock or the acquisition ticket. Only schedule a separate timing phase after the five priority scenes pass visual and numerical gates.

Run `python -B scripts/gpu_review/studio/gallery.py "$batch"` to build the offline viewer, the scores CSV and the diagnostic ledger. It reads summary files, original command and lease logs, and an optional notes.json with a caption, per-scene text and optional named display windows. Display windows do not change the quality gate. Source frames must pass the stored PNG checksums. The viewer uses lossless WebP and verifies decoded RGB bytes. Do not publish raw projects or machine logs with the viewer.

## Contention check

Use the same build and input registration as the interrupted capture. Run
`export_probe.py SCENE BATCH_DIR METAL_PAIR` once for each project. It runs only
the checked geometry export in the shared FIFO. Confirm matching source hashes,
frame, camera, asset order and original corner offsets in `BLAS/SCENE/export.json`.
This is a re-export. The original temporary vertices were not retained.

After a free-space check, use `space.py` to compile blas.m with review-metal.m
in the same executable (Apple clang, ARC, blocks, Foundation and Metal).
`probe.py BLAS_DIR EXECUTABLE SCENE PART UNIQUE_NAME` takes one FIFO ticket.
It runs the same AS descriptors and unindexed triangle stream at the source
buffer length and byte offset. Only the referenced slice is populated.
B initializes, R reuses, V replaces vertices, D replaces the AS, S replaces
scratch and P replaces both AS and scratch. A fresh Metal object is not
proof of a fresh physical page. Wait for the previous command before each
submission and retain failed partial logs. No automatic retry.

Run `probe_report.py BLAS_DIR` offline. IORegistry readings are sampled, not
a scheduler trace. Their counters need not sum to elapsed time. Check the
wall-clock domain, matched prefix and client changes before inferring
contention. The monitor logs process names and IDs only locally. Do not
publish the raw trace. Diagnostic tickets cannot produce a speedup.

For full images, admission checks happen outside the FIFO and again after
acquisition. A busy timeout does not start the candidate. Visual runs under
observation are excluded from timing. An optional private captures.json
maps scene keys to full batch directories such as work-0123abcd. Both arms
must come from the selected capture. Missing images stay missing.

For busy machines `staged.py --artifacts METAL_PAIR --batch BATCH monster classroom junk-shop`
prepares the registered visual pairs in order. Each control and export
still has an independent FIFO ticket. Inputs remain in per-scene scratch
directories while the caller waits outside the FIFO. Before the candidate
the tool checks the mesh streams, original ticket hashes, film and executable
again. A command error closes that scene permanently in this batch. The
passive wait uses no GPU lease. On exhaustion the report retains the
completed controls and records any unstarted arms explicitly.

`probe_plot.py BLAS_DIR` produces a standalone SVG from the verified
commands.csv. The two panels compare matched command prefixes only.

Run `python -B scripts/gpu_review/studio/command_windows.py "$batch/work-0123abcd"`
offline to align first-capture candidate logs with the observer in the same batch.
The resulting windows.json records the original command ordinals, the device
utilization reading nearest the midpoint and observed non-worker submissions.
The guard records clocks for the first five commands, commands lasting at least
10 ms and failures. Ordinals may therefore have gaps. A submission in the same
time window does not prove preemption. IORegistry can also miss submissions.
An empty list does not imply an idle device. Keep the original logs private.

## Visual captures under load

The diagnostic guard labels each 100 ms interval with its original command number,
clock and duration. It also reports a summary, including the count of such
intervals. A completed command remains eligible for a picture only if the full
receipt reconciles. At three consecutive slow commands the worker must yield
before further submissions. Eight in a row stop the worker. Delays use monotonic
deadlines, so a yield already taken by the renderer is counted once. The stricter
12 and 20 ms trace targets live in the renderer. To run the C policy test without
touching Metal, compile guard_test.c as C11 and run its executable.

Use command_windows.py on the separate capture batch. Classifications use
non-worker AppUsage counter changes between samples bracketing the command.
Matching checks include the registry, client key, population and monotonic
counter sequence. The same 25% heuristic as quiet admission applies. A bracket
over budget gives 被占用. All brackets present and quiet gives 安静时超线.
Missing evidence gives 未能归因. This is a contention screen, not proof that
a given process stalled a GPU dispatch. Keep the timestamps and all intervals.
Never subtract the other clients' time or turn the result into a speed ratio.

The project and product timing runners observe both render arms. Reject a
non-quiet entry, a contested ticket, any missing or reset bracket or any busy
interval. Timing still requires the stricter original latency checks and a new
pair of films. An earlier Cycles control may only be reused for untimed review
when the registered inputs, settings and checksums are verified.

To check a registered, unchanged Cycles control with a newly built candidate
use the following from the benchmark checkout. Supply absolute paths and use a
fresh batch folder, outside both the old batch and the scratch geometry tree.
Repeat offline validation for all five scenes before requesting a lease.
Remove the final flag to acquire one candidate frame. This never launches
Cycles. A display conversion for Phone takes its own subsequent ticket.

```sh
python -B scripts/gpu_review/studio/reuse_controls.py --source "$old_batch" \
    --batch "$new_batch" --inputs "$sealed_inputs" --artifacts "$pair" \
    --scene spring --offline
```

The accepted scene keys are spring, phone_dark, monster, classroom and junk-shop.
The evidence digest identifies the original Studio controls. The new worker
checks registration, device, sampling, input and geometry hashes, verified
binary and embedded libraries. The reused control has a separate provenance
record. Neither timing measurements nor candidate outputs are imported.
