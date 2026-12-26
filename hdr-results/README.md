# HDR exposure evidence for NeoBlender #73

[GitHub CPU run](https://github.com/realDerekNee/neoblender/actions/runs/51963444233) · [Measurement code](../hdr-check/measure.py) · [Original 4K environment generator](../audit73/hdr73.py) · [Main data](before/metrics.json) · [PR data](after/metrics.json)

The high-sample control gives **0.196454** on the corrected 4K map and **0.196458** when the same environment is reduced to 1K. The earlier 4K sampler stays at **0.109411**, even after increasing its budget from 16 to 2048 paths per pixel. These numbers use the first float32 RGB plane of NB_DUMP_AOV, before display processing. The difference between the two corrected means is about **0.002%**. This convergence test is specific to this composition and illumination.

| Main · 4K · 2048 spp | PR · 4K · 2048 spp | PR · 1K · 2048 spp |
|---|---|---|
| ![Old 4K](before/4096-2048-1.png) | ![New 4K](after/4096-2048-1.png) | ![New 1K](after/1024-2048-1.png) |

## Measurements

The PNG columns are the arithmetic mean of all three channels after decoding sRGB. AgX is still present. The scene columns are the mean of the raw RGB values. A weighted luminance Y is also recorded in both JSON files. The shortfall is 100 × (1 − main / PR). Each number is measured with seed 1 and a fixed budget, without adaptive sampling or denoising. Columns link to the unedited CI outputs.

| Input · spp | Scene main | Scene PR | Scene shortfall | PNG main | PNG PR | PNG shortfall |
|---|---:|---:|---:|---:|---:|---:|
| 256 × 128 · 2048 | 0.1959739 | 0.1961470 | 0.088% | [0.2042230](before/256-2048-1.png) | [0.2043575](after/256-2048-1.png) | 0.066% |
| 512 × 256 · 2048 | 0.1956126 | 0.1963865 | 0.394% | [0.2039509](before/512-2048-1.png) | [0.2045555](after/512-2048-1.png) | 0.296% |
| 1024 × 512 · 2048 | 0.1935882 | 0.1964578 | 1.461% | [0.2023210](before/1024-2048-1.png) | [0.2045892](after/1024-2048-1.png) | 1.109% |
| 2048 × 1024 · 2048 | 0.1834870 | 0.1964473 | 6.597% | [0.1940321](before/2048-2048-1.png) | [0.2045904](after/2048-2048-1.png) | 5.161% |
| 4096 × 2048 · 16 | 0.1090947 | 0.1961999 | 44.396% | [0.1241908](before/4096-16-1.png) | [0.2038319](after/4096-16-1.png) | 39.072% |
| 4096 × 2048 · 2048 | 0.1094106 | 0.1964539 | 44.307% | [0.1260957](before/4096-2048-1.png) | [0.2046123](after/4096-2048-1.png) | 38.373% |
| 8192 × 4096 · 2048 | 0.0098497 | 0.1964540 | 94.986% | [0.0058426](before/8192-2048-1.png) | [0.2046465](after/8192-2048-1.png) | 97.145% |
| dark_studio · 512 | 0.1281314 | 0.1298058 | 1.290% | [0.1523755](before/dark_studio-512-1.png) | [0.1540790](after/dark_studio-512-1.png) | 1.106% |
| night_neon · 512 | 0.1066504 | 0.1078036 | 1.070% | [0.1326655](before/night_neon-512-1.png) | [0.1339286](after/night_neon-512-1.png) | 0.943% |
| overcast · 512 | 0.2399840 | 0.2407845 | 0.332% | [0.2538300](before/overcast-512-1.png) | [0.2544569](after/overcast-512-1.png) | 0.246% |
| sky · 512 | 0.2763961 | 0.2764074 | 0.004% | [0.2604309](before/sky-512-1.png) | [0.2604409](after/sky-512-1.png) | 0.004% |
| solid · 512 | 0.0961241 | 0.0961241 | 0.000% | [0.1210799](before/solid-512-1.png) | [0.1210799](after/solid-512-1.png) | 0.000% |
| studio · 512 | 0.2888026 | 0.2919631 | 1.082% | [0.2886025](before/studio-512-1.png) | [0.2907182](after/studio-512-1.png) | 0.728% |
| sunset · 512 | 0.1013317 | 0.1018053 | 0.465% | [0.1245311](before/sunset-512-1.png) | [0.1250633](after/sunset-512-1.png) | 0.426% |

The 16 spp case is pixel-identical to the two original PR thumbnails. Its linearized PNG mean rises by 64.13% relative to the old PNG. This uses a different denominator and a different color stage than the scene shortfall.

## Inputs and scope

- Main `940c0713436c6607f697401d52d028d8264786c1` and audit `ce38e7310b1ec2589d109ca4eec39b864022d0d5` were built from unmodified source on Linux. Both CLIs used two rendering threads. The CI runners are separate, so this test makes no timing comparison.
- Each HDR render is 320 × 200. The input has two small, bright rectangular panels on a dark nonzero background. The 4K input is the original RLE RGBE. Smaller maps are box averages of the decoded linear radiance, quantized back to RGBE. The 8K input repeats each source pixel over a 2 × 2 block. The fixture keeps the lighting and the camera fixed.
- For the presets the camera and geometry are unchanged. Renders are 128 × 80, 512 spp. The physical sky requires a sun, here at direction (0,1,−1). Solid is a constant world. Small differences include sampling noise and resampling effects. There is no universal exposure correction or abrupt size cutoff.
- With a 24-bit coordinate, a 4096 × 2048 map has only two residual values inside each starting bucket, 0 and 0.5. A threshold of 0.25 accepts half the draws instead of a quarter. At 8192 × 4096, only even initial indices are reachable. A concentrated source on a dim field is especially sensitive. This explains why the old result need not recover at high sample counts.
- The CPU patch refines the index and probability calculation with another Sobol coordinate. The separate GPU patch in [#72](https://github.com/realDerekNee/neoblender/pull/72) chooses the axes individually with a separate threshold draw. No device images or hardware speed claims are included here.
