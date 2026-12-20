# Round 3 · Correct classroom lighting and reuse scene inputs

Mac mini M4 Pro, 20 GPU cores, Blender 5.3.0, AgX, seed 42.
[Commands and service protocol](README.md#round-3--reusable-blender-and-metal-sessions).
The common quality gate requires RGB PSNR, 7×7 SSIM and detail PSNR
against each of two independent 512 spp Cycles images. Use the maximum
score in each coordinate over the three measured Cycles 4 spp OIDN runs.

## Original films, milliseconds from input request to first qualifying PNG

| Route | Classroom 640×360 | Monster 360×360 |
|---|---:|---:|
| Cycles, round 2 median | 2285 | 3347 |
| New Blender and fresh shader variants | No valid result | 2157 |
| New Blender and archive hit | 1694 | 2099 |
| New renderer with validated inputs and archive | 359 | 322 |

Each Neo entry above is a single completed request. Fresh exports use
192 px charts with 9 and 12 spp. Cached inputs contain 384 px charts with
8 and 12 spp. Renders always start at sample zero. Cold requests bypass
scene and shader archive reuse, change the Metal entry point and denoiser
source marker and keep OS file and driver caches. Exclude queue time,
benchmark interpreter startup and teardown. The 500 ms cold target is open.

### Classroom

Round 2 reached 27.330 dB at 128 spp. The strict threshold for anchor A
was 28.736 dB. At fixed 16 spp with the source quadratic smoothing enabled,
restoring object shadow exclusions raised PSNR from 25.458 to 28.889 dB.
Respecting the source lamp shadow and MIS controls added another 0.189 dB.
Area-based sampling of the finite cards and emitters gave 30.004 dB.
These are diagnostic replays, excluded from the latency table.

| Input | RGB PSNR A | SSIM A | Detail PSNR A | Both anchors |
|---|---:|---:|---:|---|
| Cycles threshold | 28.736 | .84205 | 23.16 | gate |
| 8 spp, 192 | 28.765 | .83907 | 23.46 | fail |
| 9 spp, 192 | 28.926 | .84292 | 23.65 | pass |
| 8 spp, 384 | 28.802 | .84287 | 23.51 | pass |

The two opaque shadow-query layouts produced identical 4 and 8 spp
RGBA images. Compiling the still-only source cut the measured library
compile from 477 to 341 ms with identical pixels in that experiment.

## Independent 180-line experiment

Three 640×360 classroom requests reported Metal ErrorHang at 24, 16
and 10 spp. The last failure was during refinement on the single-AS path.
All three requests were discarded. The first retried internally before
the stop-on-reset check was added. The others aborted on the first
failure. Limited subsequent measurements to 180 lines, paced submission,
one sample per command and one command in flight. The cause is unresolved.

Rendered new native-resolution Cycles baselines and anchors. Both 192
and 384 px charts passed the six thresholds at 8 / 12 spp. Times in ms.

| Request | Classroom 320×180 | Monster 180×180 |
|---|---:|---:|
| Cycles, three runs | 2188 / 2026 / 1952 | 3108 / 2547 / 2492 |
| Cold, three runs | 3146 / 2470 / 2412 | 2029 / 2847 / 2817 |
| Cold median | 2470 | 2817 |
| Blender already initialized, fresh export, archive hit | 932 / 949 | 1422 |
| Disk input and pipeline hits, new process | 226 / 238 / 238 / 226 | 244 / 249 / 251 |
| Combined service, streamed miss, archive hit | 1614 | 1958 |
| Same service after refinement, seed 42 | 59.23 / 58.81 | 77.51 / 75.96 |

The median cold Blender startup cost 782 / 891 ms and the file open
cost 62 / 233 ms. Shader pipeline creation took 1894 / 1634 ms and
overlapped scene capture. A verified binary archive hit cost under
1 ms in the repeated Blender runs. Building an archive is charged to
the first miss. One Monster open with a disk hit but no archive took
1334 ms. Reusing Blender reduced startup to 5 / 3 ms. Fresh input
preparation still took 742 / 1210 ms, including graph evaluation,
ordered geometry export and the first chart pass.

The combined service reused the full charts and BVH after streamed
refinement. Switching 42 → 99 changed 56,711 / 31,724 pixels. Both
42 draws matched the cold full render, and 99 matched a separate
process. Switching back to classroom from Monster reloaded the disk
generation, rebuilt the BVH and rendered in 205 ms.

## Edit checks

Every changed state has an independent Blender export via the ordinary
IR. Repeat and undo compare to the matching state. An initial change of
the exterior fill light had no visible effect after restoring the lamp
flags. Replaced it with the blackboard light and repeated the suite.
Use the same display, denoiser, seed and sample budget as the full export.
Cycles qualification applies to the original cameras and scenes.

The first 48 valid comparisons were pixel-exact, 47 under 100 ms.
One Monster topology edit took 100.010292 ms. Overlapping the complete
geometry key computation with the Metal acceleration structure build
reduced the measured cut/undo median from 99.58 to 89.58 ms. The final
suite below repeats the higher tier three times. All 96 frames changed
pixels and had zero RGBA error. Of these, 83 were under 100 ms.

| Final edit, median / max ms | Classroom 8 spp | Monster 12 spp |
|---|---:|---:|
| Material | 52.33 / 111.49 | 95.60 / 140.83 |
| Light | 52.00 / 102.03 | 95.93 / 149.06 |
| Camera | 52.02 / 99.79 | 82.07 / 141.39 |
| Object | 56.88 / 114.43 | 88.73 / 148.54 |
| Topology | 89.52 / 91.05 | 89.58 / 97.53 |
| Node rewire | 75.77 / 97.12 | 55.85 / 61.51 |
| Under 100 ms | 33/36 | 26/36 |

The separate 4 spp interactive tier passed 24/24 with maxima of
69.83 / 64.31 ms. All 13 higher-tier misses occurred during repeated
basic edits. The GPU trace medians for passing vs slow basic edits were
24.54 vs 62.83 ms and 36.71 vs 66.06 ms. The source of variation is unknown.
