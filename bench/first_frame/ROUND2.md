# Round 2 · Progressive input and local topology

Apple M4 Pro, 20 GPU cores, Blender 5.3.0, Metal, AgX, seed 42. See the
[driver and replay instructions](README.md#progressive-charts-geometry-workers-and-structural-edits).
The implementation through 0894791 preserves the ordinary full-export
triangle order. Measurements used the shared GPU lease.

## First PNG after a fresh .blend request

All numbers in the table are milliseconds, with three observations per
configuration. Cold requests vary the Metal kernel entry and denoiser source
key and reopen Blender. OS file and internal driver caches remain available.
Shader-hot runs also reopen Blender. Neither reuses a scene export.

| Configuration | Classroom 640×360 | Monster 360×360 |
|---|---:|---:|
| Cycles 4 spp, OIDN | 2285 | 3347 |
| Previous cold 4 spp, 384 px charts | 2291 | 2815 |
| Cold 4 spp, 96 px charts | 1826 | 1986 |
| Shader-hot 4 spp, 96 px charts | 1441 | 1963 |
| Cold 4 spp, full charts, cumulative | 2785 | 2633 |
| Cold at measured Cycles quality | No match | 2048 with 192 px charts, 12 spp |
| Full charts on the matched route | — | 2732 |

The first pass uses two CPU Blender workers with five threads each. They
start the 384 px charts only after the preview PNG is closed. Classroom
reaches full texture resolution 493 ms later than the previous cold path.
The 500 ms quality target remains open for both scenes. Startup and file
loading alone took 718 / 856 ms at 4 spp. The Metal library took 462 / 458
ms and the main PSO took 1268 / 1013 ms, overlapping capture. Monster graph
evaluation and export fell from 1387 to 747 ms. The six-thread render graph
and bounded workers produced the same packed corners as serial capture.

## Common quality anchors

Compare each candidate with **both** 512 spp raw Cycles references
(seeds 18041 and 39953) at display resolution. Use the three production
metrics. The gate is the measured Cycles 4 spp OIDN score against the same
anchor. The result also held against the per-coordinate maxima of three
Cycles runs. Fixed seeds test repeatability across these two demos only.

| Scene and charts | spp | RGB PSNR A | SSIM A | Detail PSNR A | Both anchors |
|---|---:|---:|---:|---:|---|
| Classroom Cycles | 4 | 28.736 | .84205 | 23.163 | gate |
| Classroom 96 | 32 | 26.662 | .83515 | 25.057 | fail |
| Classroom 384, direct replay | 128 | 27.330 | .87215 | 26.637 | fail |
| Monster Cycles | 4 | 30.602 | .85157 | 25.030 | gate |
| Monster 96 | 12 | 31.104 | .8494 | 25.693 | fail |
| Monster 192 | 12 | 31.100 | .85336 | 25.597 | pass |
| Monster 384 | 12 | 31.001 | .85459 | 25.539 | pass |
| Monster 96 | 16 | 31.369 | .85360 | 26.102 | pass |

## Resident edits

Medians and maxima include the initial command, three forward changes and
three reversals per operation. Timing begins with the RNA edit and ends
after PNG writing and the renderer reply. The resident setup includes an
empty 8×8 CPU film to initialize chart output. The count-changing edits
splice shared buffer planes and rebuild the Metal AS. Refit is available
when counts and contact conditions allow. An earlier experiment adding
zero-area faces to the AS changed pixels and was removed.

| Edit, median / max ms | Classroom 4 spp | Monster 4 spp | Monster 12 spp |
|---|---:|---:|---:|
| Inset or planar cut | 94.8 / 96.0 | 81.1 / 85.6 | 138.8 / 140.2 |
| Rewire and restore color branch | 74.8 / 97.2 | 39.8 / 44.6 | 94.9 / 103.3 |

All 84 images matched the independently exported ordinary IR result in
every decoded RGBA byte. The original four operations passed 48/48 under
100 ms. The two structural operations passed 24/24 at 4 spp and 4/12 at
12 spp. Forward-only Monster node rewires at 12 spp took 103.3, 99.0 and
100.5 ms. Quality alignment was measured on the unedited scenes.
