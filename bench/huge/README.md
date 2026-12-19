# Static large scenes on Metal RT

This experiment measures geometry capacity, build cost and time to a fixed image quality on Apple Silicon. It lives in `neoblender_render::huge`. Other render backends, CLI defaults and the public path-tracing entry point are unchanged.

## First round geometry

- The city has 32,025 buildings. The facades and structural parts use 64,050 placements of 32 reusable assets. Including the ground, this gives 100,116 stored and 200,220,924 expanded triangles.
- Lucy is one real scan with 14,027,872 vertices and 28,055,742 faces. Only a translation and uniform scale are applied. The camera frames the upper body.
- The rabbit has 10 million distinct two-control-point tapered hairs and 172,812 triangles. Both engines trace thick linear curves. There is no strand thinning or triangular replacement.
- Twelve vases use twelve different 8192 × 8192 BGRA8 images, totaling 3 GiB before headers. All textures are resident at full resolution. This does not exercise streaming, mipmapping or a working set larger than system memory.

`Renderer::load(dir, width, height)` reads local-space assets straight into shared buffers and builds one Metal BLAS per asset plus a TLAS of 64-byte instance descriptors. Independent BLAS builds use disjoint offsets in a shared scratch buffer. Large oriented curve sets submit work in batches. `Renderer::render` returns linear RGB and resamples every frame. The optional `render_filtered` path is a biased estimator for dense fibers. It traces two indirect samples per pixel, fits local irradiance against depth and orientation, and reduces primary sampling after four matching, non-curve pilot samples. Thin occluders can be missed and shadow texture can look soft. Only the first round hair benchmark uses this mode. No image or converged reference enters the integrator.

`Renderer::diffuse_preview(scene, frame, width, height)` also accepts opaque untextured static IR geometry and shares storage across affine placements with the same mesh and material. It uses flat normals and the diffuse base color. Both first round paths assume a perspective pinhole camera, sharp white sun, solid world and one diffuse bounce. This is a restricted geometry renderer. No arbitrary Blender material graph, Principled hair, depth of field, deformation, motion blur or full .blend importer is included.

### Binary assets

`scene.json` contains eye, target, optional up (+Z by default), lens in mm for a 36 mm horizontal sensor, linear sky RGB, unitizable direction toward the sun, sun energy and an asset array. Each array element specifies verts, faces, base color, texture side length (size or zero) and a list of XYZ offsets. See [generate.py](generate.py) for a writer.

- Each numbered `K.bin` starts with `verts` packed float32 XYZ triples, little endian.
- Triangle data then carries `faces` local uint32 triples and optionally `verts` float32 UV pairs. A nonzero size requires the matching numbered `K.tga`, uncompressed bottom-up BGRA8 with an 18-byte header, square power-of-two dimensions, linear RGB and repeat bilinear filtering.
- Zero faces selects curves. Each consecutive pair of points defines one segment. After all XYZ values there is one positive float32 radius per point.
- Source data stays in the ignored build tree. The input assumes trusted local benchmark files. Stream offsets, index range, coordinates and curve widths are checked before GPU use.

## Reproduce the first round

Run from a checkout two directories below the shared Documents folder with the standard Mac GPU lease. The local machine used Blender 5.3.0 in /Applications, a 40-core M5 Max GPU and 64 GiB unified memory. Use Xcode with Metal compilation, Rust and a Python 3.11+ environment with NumPy, SciPy and Pillow. Blender supplies its own Python and the AgX LUT. The plots use Hiragino Sans GB. A fresh set of run labels is required for reruns.

Obtain the [Lucy scan from the Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) for noncommercial research under the repository's terms. Credit for Lucy belongs to the Stanford Computer Graphics Laboratory. The archive and mesh are excluded from this repository. Place `lucy.tar.gz` in `target/huge`. The SHA-256 used here was `c4beb1f7bfa965643bbbf889bd1849a4b4b955e95c731941be61e6edac65616a`.

```sh
mkdir -p target/huge
tar -xzf target/huge/lucy.tar.gz -C target/huge lucy.ply
for scene in city scan hair texture
do
    .venv-bpy/bin/python bench/huge/generate.py "$scene"
done

cargo build --release -j 4 -p neoblender-render --example huge
clang -fobjc-arc -fmodules-cache-path=target/clang -framework Metal -framework Foundation -O2 -dynamiclib bench/huge/observe.m -o target/huge/observe.dylib
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
```

The runner reuses [quiet.py](../core/quiet.py), the shlock-compatible PID file plus advisory lock used by the core benchmarks. Every GPU process holds its own lease. Only the child is terminated on a timeout, lock loss or a sampled physical footprint over 24 GiB. Overlapping renders invalidate a run. Do not use a failed directory for scoring.

The sweep syntax is samples per pixel, random seed and invocation count as colon-separated integers. The two targets and reference images are rendered in a persistent session per scene. The driver also collects separate instrumented runs for resource accounting.

```sh
/usr/bin/python3 bench/huge/run.py final cycles city scan hair texture --sweep 16:41:4,16:97:4,16:131:4,128:8731:1
/usr/bin/python3 bench/huge/run.py oidn cycles city scan hair texture --oidn --sweep 4:41:4,8:41:4,12:41:4,16:41:4
/usr/bin/python3 bench/huge/run.py r1 cycles hair scan city texture --clean --sweep 16:9631:4,16:11969:4,16:15473:4,32:9631:4,32:11969:4,32:15473:4,512:7919:1
/usr/bin/python3 bench/huge/run.py r1 neo hair --filtered --sweep 10:9631:4,10:11969:4,10:15473:4,32:9631:4,32:11969:4,32:15473:4,512:7919:1
/usr/bin/python3 bench/huge/run.py r1 neo city scan --sweep 16:9631:4,16:11969:4,16:15473:4,40:9631:4,40:11969:4,40:15473:4,512:7919:1
/usr/bin/python3 bench/huge/run.py r1 neo texture --sweep 20:9631:4,20:11969:4,20:15473:4,64:9631:4,64:11969:4,64:15473:4,512:7919:1
/usr/bin/python3 bench/huge/run.py frontier neo hair --filtered --sweep 22:9631:4,22:11969:4,22:15473:4,24:9631:4,24:11969:4,24:15473:4,26:9631:4,26:11969:4,26:15473:4,28:9631:4,28:11969:4,28:15473:4,30:9631:4,30:11969:4,30:15473:4
/usr/bin/python3 bench/huge/run.py checkA cycles city hair scan texture --sweep 16:9631:1,32:9631:1,512:7919:1
/usr/bin/python3 bench/huge/run.py checkA neo hair --filtered --sweep 10:9631:1
/usr/bin/python3 bench/huge/run.py checkA neo city scan --sweep 16:9631:1
/usr/bin/python3 bench/huge/run.py checkA neo texture --sweep 20:9631:1
/usr/bin/python3 bench/huge/run.py checkB cycles city hair scan texture --sweep 16:9631:1
/usr/bin/python3 bench/huge/run.py checkB neo hair --filtered --sweep 10:9631:1
/usr/bin/python3 bench/huge/run.py checkB neo city scan --sweep 16:9631:1
/usr/bin/python3 bench/huge/run.py checkB neo texture --sweep 20:9631:1
.venv-bpy/bin/python bench/huge/score.py target/huge/report --oidn oidn --frontier frontier --checks checkA checkB
.venv-bpy/bin/python -m unittest discover -s bench/huge
cargo test --release -p neoblender-render --lib huge::tests --no-run
# Substitute the test executable path printed by Cargo.
# /usr/bin/python3 bench/core/quiet.py <test-executable> huge::tests --include-ignored
```

## Interpreting the first round

For each 1280 × 720 frame, score AgX RGB8 PSNR, mean channel SSIM with a 7 × 7 window and PSNR at the upper decile of local residual energy in the reference. Each candidate must match or exceed the same-seed Cycles baseline against both its own raw 512-sample reference and the shared Cycles 512-sample reference. Repeat on the face crop for hair. Numerical agreement does not guarantee visual identity. The 9 × 9 smoothed face error in code values is a further visual diagnostic. The OIDN sweep is a separate single-seed pilot against a 128-sample reference.

Discard the first invocation at every sample and seed setting for steady-state timing. Use the median of three timings, then the median of three seeds. The ratio uses the two resulting times. Include render submission, tracing, reconstruction and return of linear pixels, excluding display transform and PNG writes. First frame adds data loading, setup and BVH construction to the first invocation in a fresh process, excluding process startup and assuming normal file and shader caches. Blender constructs editable data through bpy. The first-frame ratios depend on that choice.

Cycles wall times use `--clean` without the observer or verbose logging. In separate background Blender processes [observe.m](observe.m) records completion times of acceleration-structure command buffers and samples Metal allocations every 2 ms and at build completion. GPU build cost uses the union of first-render command intervals including compaction. It excludes idle gaps, overlapping time and CPU setup. See `builds.csv` for per-process windows and the extra native CPU wall measurement. Metal allocation counts and process physical footprint overlap on Apple Silicon. Do not sum them.

The reported build cost is the median over fresh processes. For memory use the highest observed native value and the lowest observed Cycles peak. Blender snapshots before PNG and subsequent reference work. Native footprint includes all repetitions. Native Metal sampling includes encoded scratch and each completed batch. Transient driver allocations and external helper processes may be missed. These are in-process measurements with different host applications, not an accounting of total system memory.


### Round 1 on M5 Max

All three seeds cleared the numerical quality checks in both tiers. Columns show Neo / Cycles in milliseconds and the resulting ratio. The extra hair sweep ranged from a fast but visibly softer image at 24 primaries to better full-image scores at 28. Neither passed the face check in all seeds. Keep the limits of this test in mind when comparing to production assets.

| Asset | 16-sample Cycles target | 32-sample Cycles target | First frame at lower tier |
|---|---:|---:|---:|
| City | 19.11 / 96.82 · 5.07× | 33.23 / 177.43 · 5.34× | 78.86 / 486.98 · 6.18× |
| Lucy | 6.77 / 45.00 · 6.65× | 16.23 / 73.07 · 4.50× | 462.38 / 6833.91 · 14.78× |
| Hair | 39.31 / 126.18 · 3.21× | 98.54 / 235.29 · 2.39× | 288.82 / 837.19 · 2.90× |
| Textures | 19.55 / 84.94 · 4.35× | 38.97 / 162.08 · 4.16× | 360.54 / 13779.46 · 38.22× |

At the higher tier, the fine hair needs 98.54 ms against a 78.43 ms budget. The filtered side still shows low-frequency mottling in shadow. The throughput result is specific to static, opaque, single-bounce diffuse scenes and warmed persistent sessions.

## Round 2 on Metal RT

The manifest renderer also accepts the following optional fields. The static IR preview keeps the older restrictions.

* `limits` gives total and diffuse bounce counts. `near` moves the pinhole ray origin to the near plane in both engines. `lamps` gives positions, RGB colors and radiant power of zero-radius points. Each diffuse vertex draws a light in proportion to its unoccluded RGB energy, tests visibility and divides by the proposal probability.
* The asset `kind` can be diffuse, mirror, glass (with `ior`) or burley (three positive `radius` values). Glass and metal are sharp. Burley uses a projected disk along one of three axes, intersects the original instance and samples among crossings. A diffuse history switches the next event to diffuse. `veins` enables position-dependent albedo. Additive `emission` and the constant environment are hit by BSDF paths in both engines.
* With `orient_curves`, long groups of hairs are partitioned by tangent direction and expressed in rigid local frames on load. Optional `bundles` are disjoint positive segment counts from an exporter, in stream order. The primary hair test passes unsorted controls. No visibility or BVH data comes from the generator.
* The geometry type, materials and placements select the traversal kernel. A lone identity triangle mesh can use its BLAS directly. With only non-emissive diffuse surfaces the last escape test takes any hit. A conservative stage bound accelerates provable misses in the single-sun case. On compatible hardware one SIMD group reduces 32 paths for a pixel in eligible dense fiber and diffusion scenes. The raw mode always evaluates the full requested sample count.

### Reproduce

Use the first round asset creation, compiler and observer steps above in a clean build tree. The scripts assume the common GPU lock and the same Blender installation. `studio` and `bundles` are additional controls. Result folders must be new. The first two render commands split uninstrumented timings from Metal allocation and build observations.

```sh
set -e
set -- groom marble night gallery studio bundles
for scene in "$@"
do
    .venv-bpy/bin/python bench/huge/studies.py "$scene"
done

sweep=32:17431:4,32:69061:4,32:91387:4
refs=256:233:1,256:9941:1
/usr/bin/python3 bench/huge/run.py r2raw cycles "$@" --width 1920 --audit --clean --sweep "$sweep"
/usr/bin/python3 bench/huge/run.py r2ref cycles "$@" --width 1920 --audit --sweep "32:17431:1,$refs"
/usr/bin/python3 bench/huge/run.py r2check neo "$@" --width 1920 --audit --sweep "$sweep,$refs"

for scene in "$@"
do
    c="target/huge/r2ref/$scene/cycles/c"
    n="target/huge/r2check/$scene/neo/n"
    for p in "$c" "$n"
    do
        target/release/examples/huge --mean 1920 1080 "${p}256-233.rgb" "${p}256-9941.rgb" "${p}512.png"
    done
    .venv-bpy/bin/python bench/huge/audit.py "$scene" --native r2check
done
.venv-bpy/bin/python bench/huge/figures.py target/huge/r2-report groom=r2check marble=r2check night=r2check gallery=r2check studio=r2check bundles=r2check
.venv-bpy/bin/python -m unittest discover -s bench/huge
```

The optional residual panel also reads a historical filtered capture and its matched Cycles reference from the evidence archive. The other panels use only current results. Use the guarded Rust test procedure above to exercise the GPU paths. Each `.rgb` file is a 1920 × 1080 × 3 top-down array of little-endian scene-linear float32 values. The CPU-only `--mean` command resolves the average of the two linear frames through the Blender AgX LUT.

### Reading audit.json

For each of three seeds, both engines have four real 32 spp timings. The saved image is the fourth render with that seed. First frame includes scene loading and setup plus the very first render in a new process. File and pipeline caches are left in their normal state. Blender builds editable data through bpy and its first render includes device synchronization and BVH work. The native path reads packed data and builds its acceleration structures before the first invocation. Generation, process launch and writing images are outside both timers.

`matched` requires the three displayed-image metrics to be at least as good as the timed Cycles image for every seed, against both independent per-engine references and the common Cycles reference. The face ROI must also pass for hair. The mean product of residuals against disjoint 256 spp halves must be positive and no larger than Cycles. In linear RGB the two 512 spp means must agree to 2% globally, 3% in each channel, 6% relative RMS and 6% in each cell of a 4 × 4 grid. These checks use the high-sample averages to screen for systematic errors. The 32 spp linear errors are separate diagnostics.

`equivalent_speed` requires a quality match, no resource regression and at least 3× as fast in the indicated timer. `verified` additionally requires no negative channels below −1e−6, nonfinite values or isolated bright pixels in the native 32 spp frames and native 512 spp mean. Flags on real emitters remain in that count. Compare the masks and coordinates with `repeat` and `isolated.png`. A failed check remains in the JSON with its measured ratio. This benchmark does not run the full renderer-wide physics suite.

### Check the first image independently

Each of the following runs saves the actual first image from a fresh process. Keep the reference and steady-state captures in place. Compare the first images by seed, and report both individual ratios and the ratio of the two median first-frame times.

```sh
set -e
for seed in 17431 69061 91387
do
    set -- neo cycles
    if [ "$seed" = 69061 ]
    then
        set -- cycles neo
    fi
    for backend in "$@"
    do
        mode=
        if [ "$backend" = cycles ]
        then
            mode=--clean
        fi
        /usr/bin/python3 bench/huge/run.py "r2first$seed" "$backend" groom night marble gallery --width 1920 --audit $mode --sweep "32:$seed:1"
    done
done
.venv-bpy/bin/python bench/huge/first_frames.py --output target/huge/first-frames.json
```
