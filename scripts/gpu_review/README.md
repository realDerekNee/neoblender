# Interleaved Metal stills on the shared Studio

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

`summary.json` lists raw frame times, warm medians, linear errors and failing
crops per seed. Speedups use the median of paired warm-time ratios. They
require every seed and all three quality gates. Candidate must match or
improve on main and both must meet the timed Cycles quality level under the
unified energy, residual noise and regional RMSE/edge checks, plus linear
NRMSE. Review the PNGs for detail. This covers speaker, phone and perfume
stills only. It does not certify animation, instanced scenes or a release.
