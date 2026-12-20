# Round 4 · Three fresh opens per scene and exact continuous edits

Measured on the Mac mini M4 Pro (20 GPU cores), Blender 5.3, code
`7e4a4a2`. [Commands, validation and pack format](README.md#round-4--precompiled-pipelines-verified-material-scheduling-and-shorter-redraws).
The 500 ms cold target remains open on both scenes.

## Milliseconds from the file request to the first qualifying PNG

| Route | Classroom 640×360 | Median | Monster 360×360 | Median |
|---|---|---:|---|---:|
| Cycles 4 spp OIDN | 2317 / 2253 / 2132 | 2253 | 2915 / 2758 / 2736 | 2758 |
| Fresh Blender, fresh shader variants | 2393 / 2341 / 2171 | 2341 | 1983 / 2146 / 1926 | 1983 |
| Distributed pipelines, on-demand charts | 1768 / 1698 / 1744 | 1744 | 2222 / 2305 / 2076 | 2222 |
| Distributed pipelines, early charts | 1787 / 1761 / 1672 | 1761 | 2041 / 2232 / 1897 | 2041 |
| Validated scene on disk, distributed pipelines | 314 / 323 / 311 | 314 | 308 / 311 / 309 | 309 |

Every 360-line trial completed, including refinement. Each preview,
refined image and reopen passed RGB PSNR, SSIM and detail PSNR on both
512 spp Cycles references. Each requirement uses the highest corresponding
score of the three 4 spp Cycles runs. Film seed 42, anchors 18041 and
39953. Fresh captures use 9 / 12 spp and 192 px charts, then replace
the charts with 384 px inputs. Validated scene reopens start from 384 px
charts at 8 / 12 spp. Every render restarts sampling. Identical budgets
and chart sizes gave identical RGBA across routes.

Cold trials vary the Metal kernel entry and denoiser source. They bypass
all scene and application shader archives. File and driver caches remain
intact. Timings include the Blender processes and PNG write, excluding
queue time, benchmark harness initialization and shutdown.

| Cold medians in ms, overlapping stages | Classroom | Monster |
|---|---:|---:|
| Blender startup / file open | 695 / 49 | 665 / 189 |
| Graph and mesh export | 665 | 789 |
| Triangulation / node translation | 49 / 18 | 116 / 6 |
| Chart workers, summed | 880 | 954 |
| Source library / pipeline / denoiser setup | 358 / 1628 / 276 | 348 / 1232 / 258 |
| GPU upload / AS build / GPU trace | 16 / 29 / 124 | 20 / 35 / 101 |
| Full chart refinement from initial request | 3542 | 2791 |

Building two binary archives took 2489 ms. A new process verified both in
37 ms. The relocated pack hit on all 18 distributed and disk requests.
The median render pipeline took 0.83 / 0.85 ms with preinstalled archives
and early charts. Only this Mac was tested. A separate empty-pack miss
compiled normally and matched the independent reference.

The first implementation predicted two pages. Its two cold medians were
1951 / 2110 ms. The final implementation planned every Monster page before
the graph ran and completed Classroom's two instance-dependent pages from
the render graph. Both sets matched all evaluated page inputs. Early charts
helped Monster by 181 ms against on-demand in the final pack comparison.
Classroom cost 17 ms extra, so this feature remains optional. Different
batches had different concurrent CPU and driver workloads. In particular,
the faster Monster pipeline did not lower the median wall time against
its forced-compile trials.

Against the previous single 360-line observations, the Classroom pack
with early charts took 67 ms more (1694 to 1761), and Monster took 58 ms
less (2099 to 2041). This comparison also changes the kind of archive
and the scheduling policy. The prior Monster cold observation was 2157 ms.

## Native 180-line controls and live redraw

Alternated `e4b4126` and the physics integration `8a6b92e` at identical
settings and the same previous pacing policy. Only these two columns
represent an interleaved port comparison. The later short-pacing trial
used a new reader and pipeline pack. Its supplementary 180-line series
stopped after two complete pairs.

| ms | Before, median of 3 | Port, median of 3 | Final, two trials |
|---|---:|---:|---:|
| Classroom cold | 1836 | 1847 | 1809 / 1839 |
| Monster cold | 2023 | 1995 | 1800 / 1802 |
| Classroom cached | 228 | 229 | 196 / 198 |
| Monster cached | 239 | 244 | 204 / 206 |

The port alone had small mixed timing changes. Classroom had one
4775 ms cold request, included in its three runs. The final 360-line
cached medians improved on the previous single observations of 359 /
322 ms. The previous round had no valid 360-line Classroom cold result.
The final 180-line resident medians were 43.86 / 46.73 ms. Changing
seed to 99 altered 56,720 / 31,724 pixels. Returning to seed 42 matched
the independent ordinary render exactly.

| Consecutive live edits | Frames | Median ms | P95 ms | Worst ms | Different pixels |
|---|---:|---:|---:|---:|---:|
| Material, light, camera, transform at 8 / 12 spp | 48 | 36.91 | 43.79 | 48.58 | 0 |
| Topology and node rewire at 8 / 12 spp | 24 | 68.23 | 78.43 | 79.71 | 0 |
| Basic at 4 spp | 16 | 20.44 | 25.50 | 28.08 | 0 |
| Topology and rewire at 4 spp | 8 | 52.21 | 58.63 | 59.93 | 0 |

All 96 forward and reverse edits changed the image and matched a full
ordinary Blender export byte for byte in RGBA. We rendered 28 independent
full states across scenes and tiers. The basic sweeps at 8 / 12 spp went
from 13 misses in 48 to zero. The serial short-pacing policy retains
one outstanding command and one sample per command.

During the additional 180-line comparison a third fresh Classroom request
reported one Metal ErrorHang during full chart refinement. The whole
request was discarded and the lease released. It was not replayed.
The previous 360-line failures remain unresolved. No stability guarantee
follows from the completed 360-line trials.

## Physics integration

Applied `audit/port-first-frame` with `git cherry-pick -m 1 99fde76`.
The integration kept the direct reader, shadow override, resident state,
static compiler and unique cold entry. The audit profiles bypass product
archives. First-frame measurements use the product profile.

Three Metal configurations with 52 images and 24 scattering checks each
were scored using the native audit probe, paired Cycles controls and
the audit branch's `port_check.py`. The physical profile passed 45/45 common, 9/9 paired
means and 6/6 small-source checks. The product profile scored 36/45,
9/9 and 3/6. Both had zero isolated bright pixels, zero loss at equal
IOR, 0.11 px error in the millimeter defocus case, and zero absolute
error in the zero-extinction fog channel. The port regression passed.
Both fixed-budget spatial scores remain 7/9. The 512 spp glass probes
port2 and port60 exceeded the 6% threshold. Full acceptance remains open.

A two-seed follow-up on the same glass scenes used 16,384 spp per seed.
Spatial error fell from 26.33% / 6.75% to 4.61% / 1.13% for physics and
from 29.46% / 10.51% to 5.11% / 1.83% for product. Both this diagnostic
and the original fixed-budget scores are retained separately.

## Optional low-light regression

The native probe on `7e4a4a2` passed the requested port suite. Extending
the run to dark stress scenes exposed a mean shift after high-quality OIDN.
Four of six filtered images exceeded the 1.5% per-channel limit. The worst
deviation was 1.6851%, compared with 0.0827% on the raw film.

`0b8e7f2` applies the audit line's uniform receiver guard from `21975e0`
after successful plane filtering. It uses the raw linear film for eligible
full, opaque stills with the selective guide policy, high-quality Metal
OIDN and at least 64 spp. The guide, peak, gain and coverage tests limit
the influence of the correction. No previous frame or target is consulted.

A second full native run repeated the fixed budgets, 160 spp low-light
checks and 16,384 spp glass cases. The maximum filtered bias was 0.08272%.
Only the six filtered stress frames changed among 180 linear images.
The port regression with both optional checks passed. Fixed-budget scores
remain unchanged. We also compared Metal-NN at 4 / 8 / 9 / 12 spp for
di32, Cornell, area and port60. All 16 float buffers matched byte for
byte. The timed scene measurements remain those from `7e4a4a2`.
The real scene timing series stayed closed after the hang.

Release checks passed for 152 standard library tests, two production
reader tests, five physics tests and eleven Metal tests. The Python
driver and production suites passed 29 and 16 tests respectively.
