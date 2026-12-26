# Native products with guarded CI artifacts

Run one scene per invocation from the candidate checkout on the Studio.
Supply an absolute artifact root with executable `main/gpu_bench` and
`candidate/gpu_bench` from the same CI job. Check both revision IDs and
artifact hashes against CI before starting. The runner records the binary
hashes and checks them before every seed. It never invokes Cargo or Xcode.
Main specializes its Metal shader at runtime when applying the saved scene
settings. The first-frame clock includes this work. Logs retain library
timings and the candidate's embedded library receipts. Each Neo revision
has a private table cache within the new scene folder.

```sh
python3 -B -m unittest discover -s scripts/gpu_review -p 'products_test.py'
python3 -B scripts/gpu_review/products.py --artifacts "$ARTIFACTS" --scene phone_dark --out "$OUTPUT/phone"
python3 -B scripts/gpu_review/products.py --artifacts "$ARTIFACTS" --scene speaker_light --out "$OUTPUT/speaker"
python3 -B scripts/gpu_review/products.py --artifacts "$ARTIFACTS" --scene perfume_glass --out "$OUTPUT/perfume"
```

Each output directory must be new. Python 3.11+, NumPy, Pillow, SciPy and
Blender 5.3.0 build `02f0899d78e3` are required. Use the installed Studio FIFO
and read-only fixtures in `~/Documents/.neoblender-context`. The runner
validates R22 hashes and the installed FIFO client before GPU work.
A worker failure, queue timeout, missing command evidence or free space
below 4 GB stops the scene. Preserve the partial folder. Skip a scene
after any GPU error. Never retry it to complete the table.

| Scene | Timed SPP ceiling, all three engines | Seeds | Independent raw Cycles reference |
|---|---:|---|---|
| Phone | 256 | 365, 2027, 7919 | Read-only v2, two 512 SPP arms |
| Speaker | 128 | 365, 2027, 7919, 1709, 8867, 3209 | Read-only v2, two 256 SPP arms |
| Perfume preview | 128 | 365, 2027, 7919 | New 720p pair, two 256 SPP arms, up to one further pair |

All three use the whole 1280 × 720 frame. The original speaker registration
at 32 samples cannot reach the first adaptive check at 80. Validate its
original key, both raw sums, independent seeds and settings before raising
only the timed cap. The 512-sample mean still covers four times the new cap.

Perfume uses the README camera size and timing seeds. The 1080p reference
and its timings are never read. Each new raw sample block has its own FIFO
ticket. If the displayed independent arms remain at or below 40 dB, keep
the measurements as diagnostics with `numerical_gates=reference_pending`.
The 20 registered windows use outward rounding. Examine each seed's
`manual-200.png` at native size for the interior, right rim and reflection.
The panel uses 2× nearest-neighbor enlargement. No automated pass grants
manual approval.

## Evidence and limits

Each seed gets one 570-second FIFO ticket for three serial processes.
Cycles runs first, then main and candidate alternate order between seeds.
Each engine renders one first frame and two resident repeats with adaptive
sampling and denoising enabled. Cycles uses Metal RT and Accurate High OIDN.
Only the independent references disable both filters. Neo uses the saved
scene bounce and clamp controls, fresh guides, the 20 ms serial trace limit
and the CI process guard. Every Neo receipt must have a matching GPU name,
stable registry ID, equal submitted and completed counts and a peak below
100 ms. Cycles supplies its device settings and the lease watchdog. This
runner has no per-command Cycles timing.

`summary.json` records raw frame clocks, resident medians, worker elapsed
times excluding queue wait, and available phase and sampling receipts.
Unavailable values remain null. Worker clocks include process startup and
output. The first frame can benefit from macOS driver caches. Full logs
and lease metadata live under `tickets/`. The completed linear films are
scored against the same independent reference. A separate ticket applies
the saved Blender view to the three last-frame PNGs in each seed directory.
The run keeps the linear reference, the first seed's complete linear
triplet, all PNGs, all film hashes and all logs. Later seeds' linear files
are removed only after the summary is saved and each SHA-256 is rechecked.

Exit 0 means collection completed. All rows remain diagnostic. The matched
build lacks separate OIDN command telemetry, Cycles does not report the
Metal registry ID, and a shared scene name does not certify Neo pose,
compositor or clamp parity. Check the saved Blender pose, active layers,
effective controls, device receipts and image evidence before drawing
conclusions. No automatic speed ratio is produced.
