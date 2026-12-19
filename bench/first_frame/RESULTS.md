# Round 1 • 2026-12-19

Measured on Apple M4 Pro (20 GPU cores), Blender 5.3.0, at c579fbe. See
[the benchmark guide](README.md) for commands, cache validation and scope.
Fixed seed 42, 4 samples, AgX, 640×360 Classroom and 360×360 Monster. The
two engines use their own materials and denoisers. The comparison covers
preview latency only.

| Request to PNG in ms | Classroom | Monster |
|---|---:|---:|
| Blender + Cycles MetalRT and OIDN, one run | 2384.8 | 3782.9 |
| Serial export and ordinary IR, unique shader entry, one run | 10254.2 | 6652.7 |
| Overlap and direct reader, serial charts, one run | 8325.7 | 5328.9 |
| Stream to one 8-thread worker, cold | 2647.2 | 2866.7 |
| Stream to two 5-thread workers, cold | 2291.4 | 2814.8 |
| Two workers, shader cache only | 2148.8 | 2780.9 |
| Validated scene inputs plus shader cache, new renderer | 228.7 | 207.9 |

The last four rows use three-run medians. No system caches were cleared.
The two-worker cold trials were 2291, 2236 and 2324 ms for Classroom and
3867, 2815 and 2781 ms for Monster. Keep all trials. CPU load on this
shared machine can vary independently of the GPU lease. Neither fresh
import target (2 s cold, 0.5 s shader cache only) was met.

| Two-worker cold stages in ms, overlapping | Classroom | Monster |
|---|---:|---:|
| All Blender inputs ready since request | 2026.4 | 2633.4 |
| Main Blender startup through script imports | 729.3 | 857.9 |
| Evaluated geometry export | 543.4 | 1387.1 |
| Triangulation and triangle corner indices | 44.6 | 111.5 |
| Material node translation | 12.0 | 5.8 |
| Wall time across chart batches | 1122.6 | 919.4 |
| Metal library | 457.2 | 456.5 |
| Metal pipeline | 1359.8 | 960.8 |
| Denoiser compilation | 255.3 | 248.5 |
| Shared-buffer copies | 17.6 | 19.4 |
| GPU acceleration structure build | 27.6 | 36.3 |
| Trace and guides | 36.8 | 26.7 |

A preliminary five-thread Classroom capture produced a PNG in 5369 ms.
Repeated subdivision UV evaluation varied by one float ULP on an instanced
desk mesh. This affected 1980 pixels by one display level after a material
edit. Restricting the geometry process to one thread stabilized the original
float values. It also slowed serial in-process baking. The serial row serves as
an exactness control. Historical application timings require a separate run.

| Live request to PNG, median / max in ms | Classroom | Monster |
|---|---:|---:|
| Constant color | 54.47 / 55.18 | 35.30 / 35.69 |
| Translate lamp | 54.85 / 55.70 | 34.78 / 35.59 |
| Switch camera | 54.39 / 55.17 | 34.19 / 35.68 |
| Translate mesh | 57.60 / 61.55 | 41.08 / 44.78 |

Three sequences of four cumulative edits followed by their four inverses
per scene. All 48 PNGs changed and matched the corresponding freshly
exported state byte for byte in decoded RGBA8. All 34 measured startup
variants also matched their ordinary IR controls. Each blackboard move
sent 2 triangles, each hand move sent 9628. Six GPU refits per scene took
2.36 and 3.06 ms on average. Every edit retraced the full film.

The next bottlenecks are chart evaluation and pipeline creation for
Classroom, render graph evaluation and delayed first chart availability for
Monster. Any further concurrency change should repeat the independent
export check before comparing time.
