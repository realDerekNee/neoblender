# GPU review on the shared Studio

## PR 72 Studio run with prebuilt workers

Use the paired GitHub Actions artifact from the same macOS job. The two
release builds must contain the same review-only command monitor. Compare
the archive hash against the upload job log before extracting it. Check
the base and head hashes against the PR event, independently of the archive.
No Cargo or Xcode invocation is needed on the Studio.

```sh
python3 -B scripts/gpu_review/verify_ci.py --artifacts "$PAIR" --run "$CI_RUN" \
  --main "$BASE_SHA" --candidate "$HEAD_SHA" --out "$BATCH/probe" --probe
```

The probe uses the installed FIFO and a separate glass fixture. It checks
the native arm64 signatures, instrumented binaries, library manifest,
embedded compiler key, actual device, completed command counts and GPU
backend on each worker. The main probe uses the generic shader. The
candidate probe tests the preamble for the product scenes. The renderer
can still build pipelines for other specializations at runtime.

Start with [the project checks](projects.md) and [native products](products.md).
Use [the motion checks](motion.md) for the two short lens sequences.
Every hardware call takes a fresh ticket under the same FIFO. Abort below
4 GB free or at the lease deadline and skip any scene that has already
experienced a GPU error. Keep the two shorter serial trace limits and the
100 ms per-command check enabled. Commands already submitted to Metal
cannot be withdrawn. The monitor observes buffers inside Neo workers.
It cannot report the duration of individual Blender commands.

Use `python3 -B scripts/gpu_review/report.py "$BATCH"` to inspect a
single batch. Store scene directories in `work/` under their registered
names. `review.json` supplies human findings, preferred zoom centers,
version labels and optional scene-directory overrides. The page and CSV
are generated in `review/` using original images and actual worker results.

## Small device regressions

Use [the pinned fixtures](https://github.com/realDerekNee/neoblender/tree/9f7476a1f47eb5bef40485c7785654f0afc7a3df/fixtures72)
in a private folder. Verify them against the tree before running any code.
Run `python3 -B hdr73.py` there to make the standard HDR pair. Use the
same validated candidate and a fresh result directory per case. Inspect
the ticket and result before starting another case.

* `lens72.py --scene lens` runs the 24 mm hold, stepped cut and linear
  zoom in that order at one and four shutter steps. The stepped frame
  should match the hold. The linear zoom must produce a different silhouette.
* `audit73.py --scene mask`, `hidden` or `hdr` checks the masked emitter,
  the three center EXR passes or the actual shader selection respectively.
  Equal HDR images alone do not prove use of two shader paths.
* `lens72.py --scene dump` requires an intact sibling `lens` with a
  working positive control. The requested local write targets a nonexistent
  folder under this ticket's own scratch directory. It must never be used
  to retry a failed GPU command. The other individual cases are `weight`,
  `area` and `instanced`. The area test includes display history.
* `adaptive72.py --scene adaptive` uses a zero shutter, NN denoising and
  16 spp on the focus clip. Only the first frame exposes raw per-pixel
  counters. Check the full-rate arm and the seven adjacent frame errors.
  The two ordinary half-frame exposures do not exercise early stopping.

Example invocation following a successful paired hardware probe

```sh
python3 -B scripts/gpu_review/lens72.py --artifacts "$PAIR" --inputs "$FIXTURES" \
  --scene lens --out "$BATCH/work/lens"
```

Use the same flags for the other cases, changing the script, scene and
output folder. Omit `--inputs` for `adaptive72.py`.

## Ten README scenes, offline inventory

Run `python3 -B scripts/gpu_review/inventory.py` with Python 3.11 or newer.
It streams the registered files from R22-inputs.zip without extracting them,
checks SHA-256 for the inputs, v2 linear pairs and reference metadata,
and compares the controls recorded in both sources. The JSON retains ten
rows, including missing and mismatched inputs. Exit 1 means at least one
row has an issue. No archived timings enter the output. A clean inventory
does not establish reference convergence, device parity or speed.

[scenes.json](scenes.json) freezes the [R14 procedure](https://github.com/realDerekNee/neoblender/blob/4626229d5bd0a48913369483e6342d6ee4f376af/reports/renderer-integrated/r14/METHOD.md)
camera, resolution and controls from the corresponding
`final2/final/huge/*/cycles/result.json` and `stills/*/cycles/record.json`.
Bounce order is total, glossy, diffuse, transmission, volume and transparent.
The last three controls are direct clamp, indirect clamp and glossy filter.
Null means unknown and requires a live check. The first group is Spring,
Junk Shop, Classroom, Monster and Phone. Retain Perfume and the four remaining
projects regardless of failures. Preserve the original frame and aspect.

For the next hardware run measure all three engines afresh on the same GPU
with active adaptive sampling and denoising. Audit actual settings, pose,
optics, project compositing, color management and device before comparing.
Keep first frames separate, alternate main and candidate, and take medians
over repeats. Include rendering, denoising and compositing for all three.
Record start-to-exit time separately. Never infer actual SPP from a ceiling.
Compare each linear RGB frame X to the same independent high-sample Cycles R.
[score](../../bench/integrated/equal_noise.py) uses
`100 * sqrt(mean_channel(var_xy(X-R)) / mean(R**2))`.
Require residual noise no higher than concurrent Cycles on every seed,
absolute bias at most 2% overall and 3% per channel. Perfume needs 200%
nearest-neighbor inspection of the dark interior, right edge and reflection.
Publish no ratio for missing, failed or unsupported rows.

## Earlier source-build diagnostic for native stills

Use Python 3.11+ with NumPy, Pillow and SciPy. The offline check reads only
the six product inputs from the Studio's R22 archive and the corresponding
independent high-sample Cycles films in `cycles-references-v2`. It verifies
their hashes, convergence and crop definitions. It does not build, start
Blender, claim a ticket or validate the live hardware.

```sh
python3 -B -m unittest discover -s scripts/gpu_review
python3 -B scripts/gpu_review/compare.py
```

For a new measurement, use clean checkouts of the candidate and the exact
main commit it contains. Run from the candidate. The default context is
`~/Documents/.neoblender-context`. The local Xcode Metal toolchain and
Blender 5.3.0 build `02f0899d78e3` must be installed. Supply a new output
directory for each batch. The runner requires 25 GB free before each
build and ticket.

```sh
python3 -B scripts/gpu_review/compare.py --main-tree ../neo-main --measure target/gpu-review-01
```

The runner builds both workers locally and records commits, binary hashes,
host and reference IDs. Each seed uses one FIFO ticket through the installed
Studio client and the 570-second unified watchdog. A second ticket applies
Blender's saved display transform. The timed order alternates Cycles/main/
candidate and Cycles/candidate/main. Every arm renders one cold and two warm
frames with the same seed, resolution, sample ceiling and saved transport.
Cycles uses Metal RT, adaptive sampling at 0.01 and high-quality OIDN with
accurate guide prefilters. Main uses its original adaptive sampler and the
candidate uses the unified camera. Both request fresh, accurate Metal OIDN.
No timing or measured image comes from a previous batch.

Both Neo workers enable serial wavefront pacing, 65,536 paths or fewer per
trace command, a 20 ms trace stop and no retry. Metal cannot revoke a submitted
command. Main exposes rounded trace, guide and AS spans. The candidate also
reports precise Metal and OIDN commands. The 100 ms audit applies to observed
spans only. Main and Cycles lack full OIDN command telemetry. A GPU failure,
missing receipt or timeout ends that scene, without replay. Inspect the
affected ticket logs and `lease.json` for incomplete scenes.

`summary.json` lists raw clocks, first-frame and warm medians, per-process
wall time for the three-frame worker including startup and output, and
display conversion separately. Missing phase times and actual SPP are null.
The candidate supplies per-frame sampling histograms. Main must show its
first adaptive check on every frame. The 32-sample speaker fixture stops
before that check is possible and is recorded as blocked without a lease.
This makes a partial run return nonzero.

These diagnostics use the unified suite. In particular its 1080p perfume
fixture cannot substitute for the README's 720p three-seed review.
In addition to the linear gates, inspect regional errors and edges against
main and Cycles. Even with all numerical checks green the status remains
pending review. The runner cannot verify identical physical GPU IDs,
camera poses or compositor inputs across backends. It emits no automatic
speedups and does not measure the eight project scenes.
