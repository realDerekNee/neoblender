# Studio project diagnostics

Use Python 3.11 or newer with NumPy, Pillow and SciPy. The Studio's
`../neoblender-huge-scenes/.venv-bpy/bin/python` has these dependencies.
Run from the candidate checkout. The offline commands do not request a
ticket or launch Blender.

```sh
python3 -B scripts/gpu_review/projects_test.py
python3 -B scripts/gpu_review/projects.py --scene spring --offline
python3 -B scripts/gpu_review/projects_lone_reference.py --offline
```

## One scene at a time

Use the already verified pair of guarded CI artifacts. This command expects
an absolute path to the directory containing `candidate/instanced` and a
fresh output directory under an existing parent.

```sh
python3 -B scripts/gpu_review/projects.py --artifacts "$PAIR" --scene spring --out "$BATCH/spring" --rounds 1
```

Scene IDs are `spring`, `junk-shop`, `classroom`, `monster`,
`barcelona-pavilion`, `lone-monk`, `racing-car`, and `scanlands`.
The default two rounds use Cycles then candidate, followed by candidate
then Cycles. A single diagnostic round covers only the first order. Each
engine uses one fresh worker per round with seed 17431, one first frame and
two resident frames. The clocks include denoising, film handoff and the
saved compositor where active. Process wall time also includes worker
startup and image output. The scene export and its ticket are separate.
A fresh scene export serves both candidate workers.

The saved frame, camera, display controls and transport must match
[scenes.json](scenes.json). Camera records capture the saved pose and
optics at load time. They cannot establish that every optical effect
in the evaluated Blender scene is reproduced by the renderer. The
candidate's layer control files are preserved for audit. The project
renderer uses the unified instanced path throughout. The optional
`candidate/libnbmesh.dylib` accelerates geometry export. The NumPy
unpacker handles the current film ABI.

Both timed cameras request a 0.01 adaptive threshold, Blender's default
minimum, accurate guide prefilters and high quality Metal OIDN. The shared
96-sample cap allows the first adaptive stop at 80 samples. The older
32-sample protocol would reach its cap first. Saved view layer overrides
can still prevent early stopping, which the per-layer records identify.
Only Neo supplies actual mean sample counts.

The earlier main executable lacks the live adaptive instanced film and
guided denoising interface. It is recorded as blocked. No renderer speed
ratio is inferred. The runner checks the candidate's 100 ms process guard,
submitted and completed command counts, Metal RT, registry ID and GPU name.
Cycles reports the device model. It provides neither registry ID nor
per-command timestamps to this runner.

## Budgets and outputs

The installed Studio FIFO client and unified 570-second watchdog cover
each export, render or display ticket separately. The runner enforces a
4 GB free-space floor before and during each worker. A failed worker ends
the scene. Keep the logs and move to a different scene.

Each completed round retains two final RGB32F files of 12 bytes per pixel,
two PNGs, a crop panel when the independent reference is available, and
logs under `tickets/`. Allow roughly 60–80 MB per Spring or Junk Shop
round plus a temporary set of frame files and the scene-dependent geometry
and texture export. Junk Shop also needs about 404 MB for its project.
Existing expanded inputs are checked in place. Missing inputs come from
the registered R22 archive. The private `.scratch-*` tree contains the
extracted members, generated captures, private worker layout, archives
and temporary frames. The runner removes only its own temporary tree on
normal exit or a caught failure.

Check `summary.json` for first and warm clocks, measured sample counts,
source and binary hashes, reference convergence, linear residuals, bias
and local detail checks. The v2 cache supplies independent high-sample
references only. A stopped worker may leave partial or unverified films.
Only completed arms in the same round can contribute to quality checks.

## Lone Monk

If the independent v2 pair is still pending, the diagnostic retains the
new films and clocks with no quality decision. To advance the reference
after that run, use the same scene directory.

```sh
python3 -B scripts/gpu_review/projects_lone_reference.py --out "$BATCH/lone-monk"
```

This creates a new `reference-v2/` under the run. Allow at least 260 MB
above the 4 GB floor. It validates both rolling sums, all committed
tickets and the last display witness before copying the completed prefix.
The default adds one new 256-sample block per independent stream and
one display ticket. Only reference acquisition uses raw Cycles with
denoising and adaptive sampling disabled. The two displayed independent
streams must exceed 40 dB PSNR. Otherwise `reference-v2/result.json`
records `pending` and the private sums remain available. If convergence
is reached, the script scores verified films in this run and writes the
results separately. The original cache and measured summary remain intact.
