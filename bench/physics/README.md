# Physics audit • R1

The archive has three manifests. `start.txt` is the first build, `revisions.txt` updates two active branches, and `heads.txt` is the final seven-way snapshot. The last two changed heads have identical `crates` trees to the prior builds. R1 rebuilt and ran them anyway. `build.py` extracts each revision in a disposable directory. It adds a pre-display RGB float dump and calls the CPU closure from the same crate. The production and video probes use their branch APIs. No benchmark result is used as an input to the renderers.

## Run

Use a fresh checkout on macOS with Apple ray tracing, Xcode and the Metal toolchain, Rust with the locked dependencies fetched, OIDN, Blender, ffmpeg with libx264rgb, Python 3.12+ with NumPy, SciPy and Pillow. Fetch the revisions from the three manifests if missing. The project uses `cargo --offline`. The scratch directory `.audit` is private to a run, and builds share a target directory. Run one build at a time. The lease is a shlock PID file, released only by its owner. The default path is the shared flowith-space GPU lock.

```sh
sh bench/physics/replay.sh
cargo test --offline -p neoblender-render --lib physics_
```

`validate.py` checks execution and evidence integrity. Physical failures are reported in `.audit/checks.csv`. `gate.py` exits 1 if any common gate fails. To score a saved run use the following command after unzipping the R1 evidence at the checkout root.

```sh
python bench/physics/gate.py .audit/heads/renderer-core
```

With no argument it builds the current core-compatible HEAD in `.audit`, runs the standard Metal cases and scores them. Preserve the two Cornell reference arrays and the three port60 control arrays. Use `python bench/physics/score.py`, `analysis.py` and `figures.py` in that order to regenerate the tables and panels without a GPU. `ledger.py` and `gate_examples.py` also need the git revisions. The latter runs three small scoring functions from the frozen revisions on artificial metrics. These are logic tests, never timings or real image scores.

## Interpretation

- Each full probe writes 29 scene-linear frames plus 24 ordered-pair comparisons of CPU BRDF values. The full matrix has 45 checks per branch, including secondary metrics. These checks are correlated. The count is not a percentage of unbiased paths.
- RGB is little-endian float32, origin at the top left. Dimensions, materials, lights, spp and seeds are in each inputs.json. Run-specific environment settings are in settings.json. For the overlay called rebased-core, revision.txt identifies the base. The applied patch range is recorded in renders.csv. No source branch is rewritten.
- Base irradiance checks use the analytic value at the pixel centre. Sampling uses the renderer's pixel filter. The audit includes finite raster tolerance. The planar glass port2 expectation includes the first through path only. Lower results are evidence of lost energy. Higher values include possible positive returns. Port60 instead compares to a mean of three sharp runs and is only a relative diagnostic.
- Reciprocity checks are for reflected directions on one side of the interface. No claim is made about transmitted adjoint transport or independent Metal BSDF evaluation. A nonfinite check on the beauty will miss discarded paths. A single seed cannot establish expectation. Preserve the separate ablations.
- The moving-object example uses 17 × 192 × 128 display RGB frames. Unencoded transport is tested before any external preflight, fallback or delivery encoding. The integer 4 is the subpixel parameter for queue1. See motion.rs and video.py. No full-resolution delivery speed can be inferred.
- R1 thresholds are engineering tolerances, not blinded statistical tests. When adopting these for future work freeze the tolerances before seeing candidate output. Keep signed linear checks, display quality, temporal stability and elapsed time separate.
