# Static large scenes on Metal RT

This experiment measures geometry capacity, build cost and time to a fixed image quality on Apple Silicon. It lives in `neoblender_render::huge`. The R8 branch also carries the physics audit R6 changes to shared transport and the general product defaults.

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

## R3 • Studio projects

A native film is eligible only when all the original material sockets, curve
closures, lighting, camera and compositing can run. The current huge integrator
cannot execute these projects. The flat input reader rejects unknown fields,
including roughness and shader graphs, so a rough glass input cannot quietly
become an ideal interface. `diffuse_preview` is ineligible.

This round measures a narrower question. Does the fast-build preference used
in `huge.rs` help when real Blender geometry is shaded by the original project?
`cycles` runs stock Cycles. `hybrid` applies the Metal fast-build preference
to top and bottom level descriptors before the size query in an isolated
Blender invocation. The hook is process-local. Cycles still owns the buffers,
build commands, compaction, traversal, BSDFs and sampling. A diagnostic probe
on each side counts descriptor queries and submitted primitive counts, including
repeated queries across view layers. No result of this experiment is a native
speedup. The time ratios only compare two actual Cycles runs.

### Pinned data

Obtain the original files from [Blender](https://www.blender.org/download/demo-files/).
Use a fresh `target/huge/r3/assets` directory. No third-party binary is committed.

* [Junk Shop](https://download.blender.org/demo-files/archives/art-gallery/blender-splash-screens/blender-2-81/thejunkshopsplashscreen-35a35553b3dd4f8c8fb5a6ccc5065ff1.blend) goes in `junk.blend`.
* [Spring](https://download.blender.org/demo-files/archives/art-gallery/blender-splash-screens/blender-2-80/blender-2-87fa4cd2c41b4fac82ea2780d98c105d.blend) goes in `spring.blend`.
* [Sprite Fright](https://download.blender.org/demo-files/archives/art-gallery/blender-splash-screens/blender-3-0/blender-3-0-cd30f78645644eb1a5a27031eea2b7bd.zip) goes in `sprite.zip`. Extract under `sprite/` with the relative file structure intact.
* [Barbershop interior](https://svn.blender.org/svnroot/bf-blender/trunk/lib/benchmarks/cycles/barbershop_interior/barbershop_interior.blend) goes in `barber.blend`. The same project in [Blender Benchmark 2.0](https://download.blender.org/release/BlenderBenchmark2.0/scenes/barbershop_interior.tar.bz2) has the same seven external references.
* [Agent 327 shot 11_01_A](https://studio.blender.org/projects/agent-327/gallery/?asset=3145) goes in `shot.zip`. Use the Blender Studio download linked in `barber_maps.py`. For a separate shot test extract the directory containing `11_01_A.lighting.flamenco.blend` as `shot/`, retaining the linked libraries.

`barber_maps.py` checks the pinned shot archive and installs only six exact
relative-path PNGs. The bruise map is absent even there. Their vintage cannot
be verified from names. Report the supplemented benchmark separately. The shot
test reads the original Studio tree with no restored files. `official.py`
pins the blends and the complete Sprite and shot trees. Inspection disables
Python auto-execution. For rendering, only the pinned Sprite and barber benchmark
assets run their embedded scripts, under a restricted local subprocess profile.
The two legacy Sprite animation scripts see Blender's single channel bag via the
old Action API. No material, action or script is rewritten on disk.

### Recording and evaluation

Use the R1 environment, observer build and shared lease. The optional prime step
copies the existing Blender generic GPU cache into separate homes for both
sandboxed renders. The Sprite specialization here is specific to Blender
5.3.0 on this machine. A missing binary is compiled by Blender.
Never reuse a failed or interrupted output directory.

```sh
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
P=.venv-bpy/bin/python
clang -fobjc-arc -fmodules-cache-path=target/clang -framework Metal -framework Foundation -O2 -dynamiclib bench/huge/metal_policy.m -o target/huge/r3/policy.dylib
"$P" bench/huge/official.py look1 inspect junk spring barber sprite shot
"$P" bench/huge/barber_maps.py
"$P" bench/huge/official.py restore inspect barber
"$P" bench/huge/official.py probe cycles junk spring --debug
"$P" bench/huge/prime.py
"$P" bench/huge/prime.py --sprite
"$P" bench/huge/official.py probe cycles barber sprite --debug
"$P" bench/huge/official.py probe hybrid junk spring barber sprite --debug
sweep=32:17431:4,32:69061:1,32:91387:1,128:233:1,128:9941:1
for mode in cycles hybrid
do
    "$P" bench/huge/official.py main "$mode" junk spring barber --sweep "$sweep"
    "$P" bench/huge/official.py main "$mode" sprite --sweep "32:17431:2"
done
"$P" bench/huge/official.py proof cpu-proof shot
out=target/huge/r3/results
mkdir -p "$out"
"$P" bench/huge/project_score.py "$out" junk spring barber sprite
```

The full shot can also run through `probe cycles shot --debug`. The motion-blur
Metal shader compilation on the test machine exceeded the 29 GiB combined
budget including compiler services. The separate CPU proof has no score.
The Sprite run caps the number of concurrent Cycles states at 4,194,304 on
each side. Four active layers each keep all 32 samples. Both sides release
persistent data at the end of the frame to avoid a Blender 5.3 Metal crash.
For this shot the two-render schedule measures a first frame and one repeat.
It cannot earn the full quality gate. There is no independent high-sample
reference for that pair. Use the long sweep on both sides for a full gate.

Score only complete pairs. Time the first render from file open through
compositing, excluding process launch and proof-file encoding. The median of
three repeats of seed 17431 measures steady rendering. The other two seeds
check generalization. Neither a high-sample time nor an interpolated sample
rate enters a speed ratio. Use probes for memory and the union of the first
frame's AS command intervals. Use uninstrumented timings without the probe.
On unified memory, do not add Metal currentAllocatedSize to the process footprint.

Check three timed seeds against each independent 128-spp display reference,
on the whole frame and a fixed crop, using PSNR, SSIM, detail PSNR, and a
split-reference cross error. Require no regression against the corresponding
timed Cycles 32-spp image. Repeat against the candidate's own references.
Also compare the linear means over seeds 233 and 9941, with the R2 energy,
channel, NRMSE and block thresholds. A `.rgb` file is top-down little-endian
linear float32 RGB from the project's final EXR. Values follow the project's
compositor if active. The supplemental benchmark cannot pass asset integrity
with a missing image.

### Rechecking the frozen R2 night flags

Use the original R2 inputs and captures. These diagnostics never alter a
pixel in the image passed to the gate. The slab solver first checks all
triangle indices and box corners, then integrates camera visibility independently
of either ray tracer. Its direct radiance is only the emission contribution.

```sh
for mode in cycles neo
do
    /usr/bin/python3 bench/huge/run.py r3night0 "$mode" night --width 1920 --audit --sweep 1024:15107:1,1024:30259:1,1024:47623:1,1024:62053:1
    /usr/bin/python3 bench/huge/run.py r3night1 "$mode" night --width 1920 --audit --sweep 1024:81233:1,1024:85381:1,1024:95603:1,1024:104729:1
done
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$P" bench/huge/window_truth.py "$out/primary.csv" --side 256
"$P" bench/huge/night_review.py "$out"
for name in n c
do
    f=target/huge/r3/${name}8192
    target/release/examples/huge --mean 1920 1080 "$f.rgb" "$f.rgb" "$f.png"
done
"$P" bench/huge/official_figures.py "$out" junk spring barber sprite
"$P" -m unittest discover -s bench/huge
```

## R4 · Native film from the official projects

The `instanced` example is a research path on macOS. Start from the R3
assets, Cycles probe and complete 32/128 sweeps described above. Keep the
per-project SHA-256 checks. Build the example in the same worktree.
Outputs under `target/huge/r4` are immutable run directories. Use fresh
tags to rerun a job.

```sh
P=.venv-bpy/bin/python
cargo build --release --locked -p neoblender-render --example instanced -j 3
"$P" bench/huge/native.py capture cat spring junk
"$P" bench/huge/native.py trace final32 spring --source cat --spp 32 --seed 17431 --repeat 2
"$P" bench/huge/native.py compose cfinal32 spring --source final32
"$P" bench/huge/native.py trace vary junk --source cat --spp 32 --seed 17431 --repeat 2
"$P" bench/huge/native.py compose cvary junk --source vary

collect_project_references() {
    local project="$1" prefix="$2" entry samples seed tag
    for entry in 32:69061 32:91387 128:233 128:9941
    do
        samples=${entry%:*}
        seed=${entry#*:}
        tag="$prefix$seed"
        "$P" bench/huge/native.py trace "$tag" "$project" --source cat --spp "$samples" --seed "$seed" || return 1
        "$P" bench/huge/native.py compose "c$tag" "$project" --source "$tag" || return 1
    done
}
collect_project_references spring s
collect_project_references junk v
out=target/huge/r4/results
mkdir -p "$out"
"$P" bench/huge/native_gate.py spring cat final32 s "$out/spring.json"
"$P" bench/huge/native_gate.py junk cat vary v "$out/junk.json"
"$P" bench/huge/native_figures.py "$out" --junk cvary
"$P" -m unittest discover -s bench/huge
```

The renderer reads the render dependency graph once per original .blend.
It groups mesh instances by source geometry and material. It skips old Curve
containers whose evaluated mesh components are already supplied by Blender.
Native Catmull-Rom ribbons carry tapered radii, arc length and emitter
attributes. Programs evaluate the two legacy Hair BSDF components, including
the authored offset, roughnesses, tangent and mixed closures. Principled Hair
on a linked character still requires its own binding. The new integrator
separately accumulates Combined, Emit and AO for the project's actual
compositor. The compositor has a pass-through RenderEngine. Neither it nor
the Metal tracer reads the reference film. Only the scoring scripts open
both sets of renders.

First frame includes original project load, full graph extraction,
serialization, the Rust loader, Metal pipeline and BVH, tracing, film I/O,
second project load for compositing, and the original composite. A repeat
includes the same trace, film I/O and compositing without either setup.
Acquiring a lease, starting executables and encoding exported comparisons
are outside the frame. Report the first repeat separately from the Cycles
median over three repeats. Report the maximum physical footprint of the
serial stages and the peak Metal allocation observed by the native tracer.
Do not add the two on unified memory. Each measured stage has its own GPU
lease, a 24 GiB process guard and a 27 GiB sampled guard including compiler
services.

Use `native_score.py` for quick first-seed results only. `native_gate.py`
also evaluates the other two seeds and both sets of high-sample references.
The linear split diagnostic uses the dot product of independent differences
to estimate residual bias. Keep the original strict NRMSE threshold even
when the reference noise alone is high. Unreviewed tangent frames,
heterogeneous volume integration and SSS prevent a claim of full transport
equivalence. Times from auxiliary probes, CPU renders and high-sample
references never enter the reported 32-spp ratio.

### Barbershop motion pipeline and remaining project coverage

```sh
"$P" bench/huge/official.py r4slots nodes barber sprite
"$P" bench/huge/official.py r4nodes nodes shot
"$P" bench/huge/warm_motion.py motion1
"$P" bench/huge/official.py r4primed cycles shot --debug --states 1048576 --optimization OFF --sweep 32:17431:2
"$P" bench/huge/official.py r4timed cycles shot --states 1048576 --optimization OFF --sweep 32:17431:2
```

The node check compiles the material slots on the original objects. It
does not prove visibility or produce a synthetic film for unsupported
graphs. The motion warmup is only a compiler job. It uses the pinned,
smaller Junk Shop project with motion enabled to build generic Metal
pipelines before the large production is loaded. Keep motion and all linked
assets in the actual lighting shot. Record the full precompile cost as a
separate prerequisite. `studio_proof.py` checks the cache key for surface,
volume and shadow on this machine using the archived cold interruption
(`r4generic`), R3 CPU proof and both successful runs. On an already warm
machine those cold records will be absent. Do not purge a shared cache to
force a cold run.

## R5 · Visibility, path queues and sparse changes

Run the R3 Metal instrumentation build and the R4 example build first. Use
a Python environment matching Blender's Python with Pillow for the packed
PNG fast path. Fallback byte and float paths read through Blender RNA.
The two image runs use the same pinned original projects and production
compositors. Unedited full captures must have zero texture-cache hits.

```sh
P=.venv-bpy/bin/python
out=target/huge/r5/results
mkdir -p "$out"
"$P" bench/huge/official.py r5probe cycles spring junk --debug
"$P" bench/huge/official.py r5main cycles spring junk --sweep 32:17431:4,32:69061:1,32:91387:1,128:233:1,128:9941:1
"$P" bench/huge/native.py capture stream5 spring junk
for scene in spring junk
do
    "$P" bench/huge/native.py paired stable5 "$scene" --source stream5 --repeat 4
    for entry in 128:233 128:9941 32:69061 32:91387
    do
        tag=stable5r${entry#*:}
        "$P" bench/huge/native.py paired "$tag" "$scene" --source stream5 --spp "${entry%:*}" --seed "${entry#*:}"
    done
    "$P" bench/huge/native_gate.py "$scene" stream5 stable5 stable5r "$out/$scene.json" --cycles-prefix r5
done
"$P" bench/huge/check_repeats.py stable5 spring junk > "$out/repeat-hashes.json"
"$P" bench/huge/native_figures.py "$out" --spring cstable5 --junk cstable5 --cycles-prefix r5
"$P" bench/huge/native.py trace replay5 spring junk --source stream5 --spp 1 --replay
```

The capture streams each evaluated RNA strand vector to a bounded float
block. For post-processing the in-memory image feeds replace the sources
of the project graph. Disconnected Render Layers sources are removed from
the temporary open scene only. Leaving one behind can cause a second
dependency graph evaluation including child particles. No project files
are saved. Compare the pixels and linear RGB checksums, since the PNG
metadata can contain both a date and a render duration.

The paired subcommand holds the same shared GPU lease across tracing and
composition of one seed. It checks ownership and contention again before
starting each serial child. It releases the lock between seeds. Set
CARGO_TARGET_DIR when staging an isolated release build.

Both 32-sample timings use the first call and the median of three subsequent
calls with identical camera, frame and seed. Repeat time includes film handoff
and composition. Keep GPU command times separate. Shadow resolve time is a
subset of the GPU trace. No adaptive sampling or denoising is enabled.

Compare all repeats before removing the raw films. The repeat check hashes
all three pre-compositor passes, the linear RGB file and decoded PNG pixels.
It detects changes within a fixed-seed run on one device. On M5 Max an
out-of-line medium_span produced sparse changes in the Junk Shop smoke.
Keep this regression separate from independent-seed quality tests.

A standalone 1-sample replay uses the serial integrator with counters, six
slots per pixel, no deferred light queue and no material bins. Camera replays
take the first recorded non-volume camera segment. Mesh and single-placement
masks change what the ray can hit. Segment replays exclude shadow, AO and
BSSRDF probes. Their graph pass exercises representative node inputs, without
reconstructing complete path state. The four cutoff experiments change path
length and divergence, so their savings overlap. Never use the diagnostic
film or its timers in a quality or speed claim.

At the bounce limit the light and BSDF samples still compete. Follow the
last direction up to a lamp, environment or emissive intersection, through
null boundaries as needed. Do not scatter again. An early break that keeps
only explicit light samples loses sharp transmitted highlights. A useful
regression crop in Junk Shop starts at (1152, 576), 24 by 24 pixels from
the upper left. Compare the linear film over the same region and keep the
full-image tests independent.

Surface-only visibility can multiply transmission in candidate order with
duplicate callbacks disabled. Dynamic media keep ordered boundary queries.
Unknown transparency keeps the original VM. The deferred visibility queue
uses at most one ticket per real bounce. Scattering scenes can group surviving
paths by shader before continuing. Each task carries pixel, RNG, depth,
medium and MIS state. Both queues have memory and depth limits. The original
integrator remains available for larger inputs.

### Apply explicit edits to a frozen capture

```sh
changes='{"lens":25.5,"lights":{"Area.019":589},"materials":[{"name":"Table","node":"Principled BSDF","socket":3,"value":1.55}]}'
"$P" bench/huge/native.py update inc5 junk --source stream5 --edits "$changes"
"$P" bench/huge/native.py capture reexport5 junk --source stream5 --edits "$changes"
"$P" bench/huge/native.py trace tinc5 junk --source inc5 --spp 3
"$P" bench/huge/native.py trace treexport5 junk --source reexport5 --spp 3
"$P" bench/huge/native.py update hat5 junk --source stream5 --edits '{"locations":{"Hat":[0.24783603847,0.18806561828,3.96783008575]}}'
"$P" bench/huge/native.py update inc5 spring --source stream5 --edits '{"lens":51,"lights":{"Area.001":41},"materials":[{"name":"ground","node":"Principled BSDF","socket":2,"value":0.47}]}'
```

The source must be a completed unedited capture of the same pinned file,
Blender version and frame. The optional controls in controls.json help pick
scalar sockets. An update reopens the original file, evaluates the edits and
writes sparse camera, light, static translation and material records into
delta.json. Old streams and native.json are immutable hard links on the same
volume. Never edit one in place. The loader applies translations to its own
copy before uploading the TLAS. Each new invocation still loads the streams
and builds acceleration structures.

Only use this path when the edited controls have no indirect dependencies
on geometry or other materials. Moving an object requires an independent
unparented non-instanced mesh without modifiers, animation or dependent
objects. New topology, hair changes, driven bindings, new images, node links
or frame changes require a full capture. A full capture with a previous
source can reuse clean packed textures by content digest and decoding
parameters. The score rejects both edits and cache-primed captures.

## R6 · Matched timing, optional GPU compositing and transport response

The instanced Metal tracer evaluates up to four independent samples at
once. Each sample keeps its own camera jitter, path, light and Sobol
sequence. Accumulation is deterministic in increasing sample order.
The group size divides the requested sample count. Additional path and
film storage is limited to a 4 GiB working set for batched launches.
Odd sample counts and the ray replay path still use one lane.

For scattering scenes the next intersection travels with the path.
A GPU scan of the 64 material bins sets the next dispatch size. No CPU
readback is needed between bounces. For surface scenes the visibility
kernel applies queued lights per lane in path order. The material
feature analysis runs on the validated graph after applying edits.
An unproved feature keeps the general shader.

Use new tags for each attempt. The commands below use a pinned, unedited
capture from R5. For a fresh workspace use the R5 capture command first.
Run on macOS with the shared lease and memory guards described above.
With P set to the Python environment and out to an empty report directory,
run the timing and convergence tests separately.

```sh
"$P" bench/huge/official.py r6probe cycles spring junk --debug
"$P" bench/huge/official.py r6main cycles spring junk --sweep 32:17431:4,32:69061:1,32:91387:1,128:233:1,128:9941:1
for scene in spring junk; do
    "$P" bench/huge/native.py paired stable6 "$scene" --source stream5 --repeat 4
    for entry in 128:233 128:9941 32:69061 32:91387; do
        seed="${entry#*:}"
        "$P" bench/huge/native.py paired "stable6r$seed" "$scene" --source stream5 --spp "${entry%:*}" --seed "$seed"
    done
    "$P" bench/huge/native_gate.py "$scene" stream5 stable6 stable6r "$out/$scene.json" --cycles-prefix r6
done
"$P" bench/huge/check_repeats.py stable6 spring junk
"$P" bench/huge/native.py compose gpu6 spring junk --source stable6 --compositor gpu
"$P" bench/huge/compositor_pair.py stable6 gpu6 "$out"
"$P" bench/huge/native_figures.py "$out" --spring cstable6 --junk cstable6 --cycles-prefix r6
```

The default compositor setting is `project`. The two pinned projects use
CPU/AUTO. The optional `--compositor gpu` uses GPU/FULL without modifying
the saved file. Replay the exact same Combined, Emission and AO buffers
as above to isolate the difference. The formal score rejects this option.
Phase timings include the input read, normalization, image-node updates
and Blender call. Compute the median after adding each frame's phases.

```sh
for scene in spring junk; do
    samples=384
    if [ "$scene" = junk ]; then samples=896; fi
    i=0
    for seed in 11371 35267 71429 93563; do
        "$P" bench/huge/official.py "r6ref$i" cycles "$scene" --sweep "$samples:$seed:1"
        "$P" bench/huge/native.py paired "high6$i" "$scene" --source stream5 --spp "$samples" --seed "$seed"
        i=$((i+1))
    done
    "$P" bench/huge/linear_groups.py "$scene" stream5 high6 r6 "$out/high-$scene.json"
done
"$P" bench/huge/transport.py cycles pairs6 stream5 spring-skin junk-skin junk-smoke
"$P" bench/huge/transport.py native stable6 stream5 spring-skin junk-skin junk-smoke
"$P" bench/huge/transport_score.py stable6 pairs6 "$out/transport.json"
```

The four extra seeds are a separate matched-budget convergence check.
They never enter 32-sample timing or replace the original 2 × 128
linear test. The response probes use two 1024-sample seeds, fixed
top-left pixel crops of the original camera and pre-compositor linear
Combined passes. Both engines vary a single property in memory. The
smoke probe additionally connects the existing noise Fac to density
via max(0, 3 × Fac + 3). No edited scene participates in timing.

For each engine subtract the disabled image from the enabled one at
each seed. Compare these response images across engines. Store the
unadjusted difference, half-split noise and signed cross-products.
If independent halves cannot resolve a positive signal or squared
residual, report it as unresolved. The isolated tests cannot certify
all materials, all pixels or arbitrary volume nesting.

### Separating direct and indirect volume lighting

A zero volume-bounce budget still admits direct illumination. At a
sampled collision evaluate the analytic lights, then choose between
the uncollided beam and a phase-sampled continuation. Weight each
branch by the reciprocal of its selection probability. Explicit
lights already sampled at this collision must not contribute again
on the continuation segment. Only the phase branch spends a volume
bounce. Keep that counter when the path enters another material bin.

Use this additional two-engine intervention to detect a lost bounce.
Keep the original volume settings in the primary measurements above.

```sh
"$P" bench/huge/transport.py cycles direct6 stream5 junk-smoke --direct-only
"$P" bench/huge/transport.py native direct6 stream5 junk-smoke --direct-only
"$P" bench/huge/transport_score.py direct6 direct6 "$out/direct.json" --cases junk-smoke
```

Compare both the original and varying-density responses to the main
run. The smoke effect must remain measurable with the zero budget.
Treat visible differences within the sampling noise as unresolved.

## R7 · Separate residual and measured noise

Use the two independent 128 spp controls from the R6 protocol.
Reuse the frozen Cycles images and regenerate both native controls
for the current binary and snapshot. The
bias test uses the cross-inner-product of the two residuals in scene-linear
RGB divided by the cross-inner-product of the two Cycles images. Keep the
signed statistic, including negative values. A nonpositive value means
the experiment cannot resolve the residual. Keep the 6% RMS threshold,
2% mean energy, 3% per-channel and 6% block guards. The old mean-film
NRMSE remains in the report.

For noise, compare every actual timed frame to the *same* independent
Cycles reference, the mean of the four extra seeds above. Score each
seed separately in linear RGB. This distance includes both residual bias
and reference noise. It must be no larger than the corresponding Cycles
32 spp distance for each seed. Keep the original display tests against
both half references and the separate review of local transport. Never
extrapolate Cycles time from another sample count. An image-level pass
does not establish equivalent scattering or a cold-start win.

With the R6 Cycles measurements, project permissions and assets in place,
use fresh tags for each rerun. Each paired call holds the shared GPU lease
from tracing to post-processing. Only the project CPU compositor counts
for the speed claim.

```sh
P=.venv-bpy/bin/python
out=target/huge/r7
mkdir -p "$out"
"$P" bench/huge/native.py capture root7 spring junk
for scene in spring junk; do
    n=20
    if [ "$scene" = junk ]; then n=24; fi
    for run in fin07 fin17; do
        "$P" bench/huge/cold.py "$run" "$scene" "$n"
    done
    "$P" bench/huge/native.py paired w7 "$scene" --source root7 --spp "$n" --seed 17431 --repeat 4
    "$P" bench/huge/native.py compose gw7 "$scene" --source w7 --compositor gpu
    for seed in 69061 91387 233 9941; do
        samples=$n
        if [ "$seed" -lt 10000 ]; then samples=128; fi
        "$P" bench/huge/native.py paired "w7r$seed" "$scene" --source root7 --spp "$samples" --seed "$seed"
    done
    "$P" bench/huge/cold_score.py "$scene" w7 "$out/cold-$scene.json" fin07 fin17
    "$P" bench/huge/split_gate.py "$scene" root7 w7 w7r "$n" "$out/$scene.json"
done
"$P" bench/huge/native.py capture sealed7 spring junk --seal
"$P" bench/huge/native.py reopen reuse7 spring junk --source sealed7
"$P" bench/huge/transport.py native w7 stream5 spring-skin junk-skin junk-smoke
"$P" bench/huge/transport_score.py w7 pairs6 "$out/transport.json"
```

For a different native budget use a fresh tag for the three timed seeds
and retain the same 128 spp control prefix for the same renderer and
snapshot. Keep the new timings separate. Reuse the pinned R6 export
for isolated material interventions to keep the geometry constant.

The bulk child-path reader targets the pinned macOS build. It verifies
the evaluated particle layout and representative coordinates against RNA
before copying blocks on the Blender thread. Three workers pack owned
arrays in emitter order. Other builds use the standard RNA reader.
Snapshot reuse is opt-in for these pinned demos. Reopening validates
the source, exporter, Blender binary, dependencies and all captured
streams. A miss requires a new capture. Count preparation and verification
separately and never substitute the cache hit for a first encounter.

For the updated hair export use a fresh snapshot and rerun the five
seeds, including the two 128 spp controls. The two-word hash input
is the zero-based curve ordinal within the emitter and zero. The
ordinal spans its particle systems. The new root stream uses a
negative one-based index to keep historical captures readable. On
the pinned build the quad interpolation path also checks emitter UV
and legacy MCol against RNA. Quads containing vertex zero use RNA
directly because legacy tessellation can rotate their corners.

`cold.py` measures a fresh directory in a single Blender session. It
captures from the original project, retains its compositor and color
configuration, passes the evaluated buffers to a new Metal process,
and waits for the completed film before compositing. There is no
snapshot lookup. The wall timer starts with project loading and
stops when Blender finishes composition. The supervising process
checks both children together under one GPU lease. Measure the first
pipeline compilation separately from repeated fresh opens.

The main pipeline is compiled on one scoped worker while the render
thread transfers geometry and builds the acceleration structures.
`pipeline_ready_ms` and `bvh_ready_ms` are both measured from the start
of load and may overlap. Use `load_ms` once. The cold score records the
time outside the export, load, first trace, handoff and compositor.
Compare fresh and steady films at the same seed, including the linear
image distance and the maximum display code difference. Keep any
difference visible in the report.

For the high-sample local comparison regenerate the four native
references at the resolution of the original measured camera.

```sh
for scene in spring junk; do
    n=384
    if [ "$scene" = junk ]; then n=896; fi
    i=0
    for seed in 11371 35267 71429 93563; do
        "$P" bench/huge/native.py paired "end7$i" "$scene" --source root7 --spp "$n" --seed "$seed"
        i=$((i+1))
    done
    "$P" bench/huge/linear_groups.py "$scene" root7 end7 r6 "$out/high-$scene.json"
done
```

### Lighting and scattering controls

A BSDF ray hitting a lamp on its first segment is a direct contribution.
Use the previous bounce for background, emission and path hits. Keep
the current bounce for explicit lighting, including deferred shadows.
The film clamp uses mean absolute RGB and a zero control disables it.
The background and emitter depth convention matches
[Cycles film accumulation](https://raw.githubusercontent.com/blender/blender/02f0899d78e3/intern/cycles/kernel/film/light_passes.h).

A light with restricted diffuse, glossy or transmission visibility sees
a subset of the closure mixture. For those lights the power heuristic
uses the flat emitter-selection probability on both the lamp and BSDF
paths. Keep the actual importance probability in the estimator. Replacing
it by the heuristic probability would change the expected light energy.
Full-visibility lights continue to use the importance density on both sides.

Use the fixed camera and identical seeds for each on/off pair. Compare
the signed gain, cross-residual and per-image error together. A gain
near one cannot exclude spatial errors or differences in unrelated
materials. Check high-sample crops of backlit hair after changing MIS.

## R8 • Staged first open and per-path reconstruction

The evaluated array reader, native packer, material-library loader and
instance batching follow [first-frame at 5258a25b](https://github.com/realDerekNee/neoblender/tree/5258a25b/bench/first_frame).
Keep positions and normals in the local BLAS coordinate system. The
placement buffer carries each instance transform. The batch reads
evaluated RNA arrays inside the render callback and falls back to
`foreach_get` on an unexpected layout. Shared topology never outlives
the callback. The verified snapshot key includes the native packer.

For a new directory, two optional factory Blender workers load materials
from that same file when the capture starts. An image may be linked only
when its source bytes, Blender version, encoding, dimensions, alpha mode,
color space and output length agree. Other images use the original host.
Neither helper accepts a previous rendering, image estimate or snapshot.
The process monitor measures the host, helpers and Metal child together.
Never run either benchmark outside the shared GPU lease. Do not combine
a first-open measurement with a cache hit or a retained Cycles session.

With `--bulk-mesh --staged`, the layout marker allows compilation after
the graph and indexed geometry are complete. The final ready marker
requires all decoded textures, n-gon jobs and per-corner tangent
attributes. This wait is charged inside renderer load. MikkTSpace uses
the original evaluated render triangles. A missing or malformed stream
fails the run. Report both time to layout and time to full publication.
Add only the former to renderer load in a serial breakdown. The formal
first-frame timer still spans original project load through completed
composition. Record the first compilation separately from subsequent opens.

Use a fresh tag per run. Build the native executable and mesh helper,
then time a virgin open before any other use of that exact GPU pipeline.
The factory hosts are running when the project-open timer starts on
both sides. Do not purge shared macOS caches.

```sh
P=.venv-bpy/bin/python
sh bench/first_frame/build_mesh.sh
SDKROOT="$(xcrun --sdk macosx --show-sdk-path)" cargo build --locked --offline --release -p neoblender-render --example instanced -j 2
"$P" -m unittest discover -s bench/huge
"$P" bench/huge/cold.py open8 junk 12 --bulk-mesh --workers 2 --staged
"$P" bench/huge/cold.py open8 spring 16 --bulk-mesh --staged
"$P" bench/huge/cold.py next8 junk 12 --bulk-mesh --workers 2 --staged
"$P" bench/huge/cold.py next8 spring 16 --bulk-mesh --staged
"$P" bench/huge/cold.py gpu8 junk 12 --bulk-mesh --workers 2 --staged --compositor gpu
"$P" bench/huge/cold.py gpu8 spring 16 --bulk-mesh --staged --compositor gpu
"$P" bench/huge/official.py r8probe cycles spring junk --debug
"$P" bench/huge/official.py r8main cycles spring junk --sweep 32:17431:4,32:69061:1,32:91387:1,128:233:1,128:9941:1
"$P" bench/huge/official.py r8gpu cycles spring junk --sweep 32:17431:4 --compositor gpu
"$P" bench/huge/native.py capture mesh8 spring junk --bulk-mesh
```

The general R6 product preset disables clamping. The project harness
explicitly requests the two blend-file clamp limits with
`NB_CLAMP_INDIRECT=1`. The project path already reads glossy depth and
blur from the camera block. The JSON trace records the effective limits.
Keep experimental preset runs separate. A diagnostic override for
unclamped transport must fail a formal score when either original limit
is nonzero. Retain CPU/AUTO for the main comparison. GPU/FULL is a
separate, paired control for both engines.

A lens sample comes from one unit film cell. Within that cell the
proposal is the sum of all overlapping normalized Blackman–Harris
windows. The two outer cells extend to the external supports, mirroring
the right edge. Gather each independent path in deterministic order
with its exact filter weights, compactly stored as half precision, once
visibility or all wavefront stages have completed. The lane count times
the number of groups is exactly the requested per-pixel sample budget.
No previous-frame radiance is read. The filter tests integrate the
mass, centroid and variance including both image boundaries.

For the original CPU comparison, pair each seed with its corresponding
32-sample Cycles frame. Reuse only the independent reference films from
the verified R6 four-seed run. Each reference must match the project hash,
transport, camera and image dimensions. For a new project or transport
regenerate them as in R7. For the optional GPU comparison, recompose
the same four films and compare the resulting pixels and total time.

```sh
out=target/huge/r8/check
mkdir -p "$out"
for scene in spring junk; do
    n=16
    if [ "$scene" = junk ]; then n=12; fi
    "$P" bench/huge/native.py paired main8 "$scene" --source mesh8 --spp "$n" --seed 17431 --repeat 4
    "$P" bench/huge/native.py compose gmain8 "$scene" --source main8 --spp "$n" --seed 17431 --repeat 4 --compositor gpu
    for seed in 69061 91387 233 9941; do
        spp=$n
        if [ "$seed" -lt 10000 ]; then spp=128; fi
        "$P" bench/huge/native.py paired "main8r$seed" "$scene" --source mesh8 --spp "$spp" --seed "$seed"
    done
    "$P" bench/huge/split_gate.py "$scene" mesh8 main8 main8r "$n" "$out/$scene.json" --cycles r8 --high r6
    "$P" bench/huge/cold_score.py "$scene" main8 "$out/cold-$scene.json" open8 next8
done
"$P" bench/huge/compositor_pair.py main8 gmain8 "$out"
```

For a formal first-frame ratio, divide Cycles `first_ms` by the first
record from `cold_score.py`. The independent `split_gate.py` result also
contains a first-frame estimate for the older multi-process pipeline.
That estimate combines separate invocations and double counts startup
when applied to the staged path. Only its steady-state ratio applies
to this comparison. Store independent timing and image controls with
the samples, including the exact executable digest, effective camera
values, source SHA and per-frame clocks. A shared GPU collision,
fallback, cache hit or invalid checksum disqualifies the corresponding
timing run.

## R9 · Measuring first use and reuse of compiled Metal pipelines

The ordinary instanced executable stores binary archives in
`~/Library/Caches/NeoBlender/instanced-v1`. Set `NB_INSTANCED_ARCHIVES`
to a separate directory to isolate a test or to an empty string to
disable the cache. Each archive describes a complete pipeline family.
The key includes the device registry ID, full generated Metal source and
entry points. Only a successful strict Metal lookup for **every** entry
is a hit. Corrupt or incompatible entries are rebuilt. A cache write
failure is recorded and rendering can continue. No geometry, texture,
camera values, illumination, film or node output is taken from a pipeline
archive. A different scene can reuse a compatible family. Changes that
alter the compiled shader, such as a different path group size, may need
another archive.

With `--staged`, the capture starts the renderer at project open, publishes
the graph before the batch of mesh writes completes, and releases the
geometry separately. The last fence protects texture and tangent reads.
`--precompile` predicts layouts using the original mesh slots, hair systems,
light classes and packed image headers before the render graph is evaluated.
Unsupported input defers discovery to the evaluated graph. No texture reads
from the renderer, geometry or shader bindings depend on the prediction.
A speculative pipeline is used only if the final shader source and entry
list both match exactly. All startup work and waits are charged to the
same first-frame clock. The elapsed time reported for compiling overlaps
part of the export and BVH build.

For large fixed CPU graphs, `--parallel-post` starts a separate factory Blender
after the first open clock starts. It reads the same pinned file with scripts
disabled and runs constant subgraphs concurrently. The host waits for atomic
publication of the independent Metal film before evaluating dynamic inputs.
It shares the same GPU lease and memory budget. Its startup, file open, graph
preparation and final composite are all inside the first-frame interval.

Prebuild common full-frame pipeline families from complete exports under
`target/huge/r4` with the same executable as rendering. Use separate tags.
The command reports one log per manifest in `target/huge/precompile`. It
does not run Blender, render pixels or read geometric streams. Re-run it
with a fresh tag to check strict Metal archive hits. Never point an empty
archive benchmark at a prepared directory.

```sh
export NB_CLAMP_INDIRECT=1
export NB_INSTANCED_ARCHIVES="$PWD/target/huge/prepared"
"$P" bench/huge/precompile.py warm1 mesh8:junk:9 mesh8:spring:16
"$P" bench/huge/precompile.py warm2 mesh8:junk:9 mesh8:spring:16
"$P" bench/huge/cold.py prepared1 junk 9 --bulk-mesh --staged --precompile --workers 2 --parallel-post
NB_INSTANCED_ARCHIVES="$PWD/target/huge/unseen1" \
    "$P" bench/huge/cold.py clean1 junk 9 --bulk-mesh --staged --precompile --workers 2 --parallel-post
```

Use a new directory and new output tags for each cohort. The following
example assumes the R8 toolchain, assets and bulk mesh library above.
Each command runs under the standard shared GPU lease. Run on a machine
with enough free disk for four full exports or deduplicate only byte-identical
streams after each process has completely exited.

```sh
run="r9-$(date +%s)"
export NB_INSTANCED_ARCHIVES="$PWD/target/huge/archives-$run"
export NB_CLAMP_INDIRECT=1
test -n "$run" && test ! -e "$NB_INSTANCED_ARCHIVES" || exit 1
for tag in "first-$run" "again-$run"; do
    "$P" bench/huge/cold.py "$tag" junk 9 --bulk-mesh --staged --workers 2 --precompile
    "$P" bench/huge/cold.py "$tag" spring 16 --bulk-mesh --staged
done
```

Keep the CPU compositor for the formal comparison. Constant masks of
eligible immutable groups are evaluated by Blender in a private copy
and retained only inside the current fixed render session. Compare to
independent 32-sample Cycles measurements under identical project bounce,
clamping, glossy filtering, exposure and compositing settings. Report
the empty archive and the later hit separately. An empty application
archive does not imply an empty system driver cache.

`pipeline_score.py` checks pairs recorded with an executable SHA-256 in
each cold folder's `signature` file. The capture CLI records the exact
executable digest beside each result. The scorer's optional `--profile SPLIT REPLAY` reads a separate two-run Junk Shop trace
made with `NB_INSTANCED_TIMESTAMPS=1` and a one-sample `--replay` trace.
Enabling timestamps introduces extra command buffer boundaries. Keep
both diagnostic runs out of the formal speed and quality cohort.
The traversal and material graph replays are nested microbenchmarks
and cannot be summed with the full rendering time.

For paired material experiments use `response_groups.measure` on two
(on, off) tuples, one per renderer. Stack equal full-resolution crops
in seed order with an explicit list of unique seeds. Use `previous=` for
the older native pair on exactly the same seeds. The gain change then
uses the same Cycles reference on both sides. Leave-one-seed-out standard
errors quantify sensitivity to the seed set. A negative squared signal
or residual is unresolved. The effect-relative and image-relative
denominators are reported separately. These diagnostics do not replace
the timed display, bias or noise gates.

When the light tree is disabled and a lamp differentiates glossy and
diffuse hits, the continuation label affects lamp visibility. For these
projects, sample the dielectric reflection from visible normals and use
the same mixture PDF at direct evaluation. Its sampling weight uses the
GGX Fresnel estimate with darkening. The reciprocal BSDF and its multiple
scattering energy remain unchanged. The non-tree heuristic for restricted
surface lamps allots half the reference density to analytical lamps when
the graph has a potential mesh emitter. The actual directional proposal
still divides contributions by the true probability. This heuristic is
not a mesh-light sampler. It does not reproduce arbitrary Cycles light
trees, visibility links or user overrides to mesh-emission sampling.
New snapshots carry the light-tree setting, older snapshots assume it
was disabled. Verify it against the original project before comparing.

At a camera hit with only one active surface lobe, both ways of
reaching an analytic light can use the actual spatial proposal in
the power heuristic. A fully diffused base may leave one reflective
lobe at entry. Its projected exit also has a single diffuse lobe.
Carry this choice through the continuation queue separately from the
normal used to select the light. Retain the restricted-lamp heuristic
for multi-lobe hits and indirect bounces, where visibility masks and
project clamping affect the result. To test this change, compare both
the original and SSS-disabled scene at identical seeds. Inspect the
nose as well as the brow and validate the timed frames separately.

### Passing the native film to Blender

Each native frame is an interleaved, linear float32 buffer with three
RGBA passes. The producer validates and closes the complete file before
publishing it. Keep the file immutable until composition finishes. The
reader checks its exact size before mapping and validates all passes,
including unused ones. It splits disjoint row ranges between four CPU
workers, normalizes the samples, flips the vertical axis and populates
contiguous arrays for the passes used by the project. The workers touch
only NumPy memory. The main thread performs every Blender API call.

Record the total of read, normalization, node update and compositing.
The read phase opens the mapping. Faulting in its pages is charged to
normalization. A later replay of a large intermediate may be much
slower than reading the frame just written by the renderer. When
comparing implementations, retain the source and verify SHA-256 for
each of the four composited float RGB outputs. Keep delayed replays
separate from the same-session CPU comparison.

## R10 · Cold pipelines and transport checks

Use fresh paths for the application archive and all output tags. For
Spring, use `--bulk-mesh --staged --precompile` with no texture workers.
Original material slots can be incomplete. In that case the exporter
publishes an evaluated preview while geometry is still being written.
For Junk Shop add `--workers 2 --parallel-post`. Record each pair with
its real Cycles time. Keep the first run even if Metal library creation
is more expensive. Do not remove system caches on the shared machine.

In the specialized wavefront variant the compiler emits a separate
switch for the optical-depth loop. It covers all volume programs at
their original layout indices, including indices shared with surface
programs. Only unspecialized transparent surfaces need a full graph in
the shadow branch. Medium boundaries and the full surface evaluator are
unchanged. The scene manifest and evaluated snapshot must agree on this
second switch as well as on the main evaluator. General or over-budget
programs still use the interpreter.

In the deferred visibility variant Light Path can distinguish a shadow
from a diffuse reflection through a transparent material. Check both the
mean red response and the independent-seed SSS on/off difference at the
eye, nose and brow. The renderer evaluates the two transmittance products
on one set of shadow intersections for eligible masked diffuse lights.
A change of spatial MIS weight must leave the reference mixture invariant.
Never apply a correction once per hit or to a graph with matching opacity.

## R11 · Reopening an immutable scene and handing frames to Blender

Use fresh tags and a fresh archive directory for each cold trial. Keep each
trial and its restart on the same local filesystem. The commands below use
the protected GPU lease internally. Build the mesh helper as in R8, build
the release `instanced` example, and optionally enable the fused CPU film
unpack step. The vector and NumPy paths validate all three passes.

```sh
sh bench/huge/build_planes.sh
P=.venv-bpy/bin/python
export NB_INSTANCED_ARCHIVES="$PWD/target/huge/archives/r11example"
export NB_CLAMP_INDIRECT=1
"$P" bench/huge/cold.py first11demo junk 8 --staged --precompile --bulk-mesh --workers 2 --parallel-post --seal
"$P" bench/huge/cold.py again11demo junk 8 --staged --precompile --bulk-mesh --parallel-post --reuse-from first11demo
"$P" bench/huge/pipeline_score.py target/huge/reuse11demo.json first11demo again11demo --scene junk --restored
```

For Spring use 12 spp and omit `--parallel-post` and `--workers 2`.
A seal is created **after** the image is available. Report `seal_ms`
separately and include it when measuring time to a reusable cache. The
restart checks the source, toolchain, frame, resolution, external
dependencies and each stream before linking anything into a fresh directory.
Do not modify the linked inputs. A miss causes a full export. Verify
`capture.restored`, the Metal archive status and output pixels independently.
Rebuild the acceleration structures and trace the entire image each time.
A hit applies only to these pinned, immutable projects. Changes during live
editing must use the normal capture or incremental update path.

For a loaded scene, use a completed capture (here `mesh8`) with one fresh
output tag per call. Use `--shared-film` only in paired mode. Keep the
standalone trace and compose commands when saved films are required.

```sh
"$P" bench/huge/native.py paired example11j junk --source mesh8 --spp 8 --seed 17431 --repeat 4 --shared-film
"$P" bench/huge/native.py paired example11s spring --source mesh8 --spp 12 --seed 17431 --repeat 4 --shared-film
```

The paired host gives the two sequential children a private unlinked POSIX
shared memory descriptor. Each accumulation buffer is page aligned and is
backed by the corresponding Metal mapping. The compositor maps it read-only
after tracer exit. At most eight full frames and 1 GiB can be in flight.
The descriptor closes even on a failed run. Unsupported modes fail before
scoring. There is no saved `.film` for later replay. Compare each linear RGB
SHA-256 against the file path, including the first frame. Both paths use the
original project compositor by default.

Compute loaded-frame cost by adding renderer wall time, handoff validation
and CPU compositing for each frame before taking medians. Mapping and
allocation of the buffer set belong to setup. Use the three calls after
warmup, paired with three measured Cycles calls at 32 spp. Compare the two
128-spp splits for bias and all three production seeds against the same
high-sample reference. Report all group ratios and the ratio of the two
nine-frame medians. Separate diagnostic runs with
`NB_INSTANCED_TIMESTAMPS=1` introduce GPU fences and are unsuitable for
speed comparisons. These repeated, fixed-camera frames do not measure
animation or scene editing.

The optimized tracer reuses material registers after their last consumer,
leaving slot zero live and falling back to the graph interpreter for
unsupported layouts. The light proposal stratifies the camera CDF. Early
roulette rescales throughput and any applicable clamp together. Only
unclamped contributions use probabilistic visibility in the wavefront path.
The reciprocal diffuse return factor under an uncoated dielectric is an
approximation shared by ordinary and projected diffusion exits. Check skin
with scattering both enabled and disabled, reporting the absolute color
error separately from the relative error of the much weaker difference.

## R12 · Moving the camera and character, then editing the mesh

Run in a fresh output namespace. The pinned Spring project has a single
pose in this range. `spring_take.py` creates camera keys and a rigid
character action in memory. The motion preserves the original deformers,
particle children and materials. The fifth render changes the scarf control
mesh at the same camera and character pose as the fourth. Neither project
on disk is saved.

```sh
P=.venv-bpy/bin/python
B=bench/huge
"$P" "$B/native.py" capture mesh12 spring --bulk-mesh
"$P" "$B/channel_score.py" mesh12 inspect12 channels.json
"$P" "$B/motion.py" action12 export --controls --source mesh12
"$P" "$B/motion.py" actionFull12 export --source mesh12
"$P" "$B/motion.py" play12 timed
"$P" "$B/motion.py" play12 reference
"$P" "$B/motion.py" anim12 native --take action12 --spp 12 --seed 17431
for seed in 69061 91387 233 9941; do
    case "$seed" in
        233|9941) spp=128 ;;
        *) spp=12 ;;
    esac
    "$P" "$B/motion.py" "anim12r$seed" native --take action12 --spp "$spp" --seed "$seed"
done
"$P" "$B/motion_score.py" anim12 play12 action12 actionFull12 12 motion.json
```

The timed take uses one continuous session per stage and a warm initial
frame. The score adds the recorded Blender update and delta export to
resident tracing (including acceleration updates), readback and the original
CPU compositor. Cycles measures frame evaluation and rendering together.
Neither path times benchmark image encoding. This is a serial frame cost
for the action under test, not a viewport refresh rate. The controlled graph
is valid only if every packet agrees byte for byte with full evaluation.
Unrelated dependency changes, topology changes and deforming hair require
a different export path.

Each motion step has separate 32-sample and 128-sample Cycles renders plus
four independent 384-sample linear references. Only step 0 is a warmup.
`motion_score.py` checks all three measured noise cohorts and both display
reference sets per step. Keep unsuccessful rows. Report animation and
post-edit times separately, including any dropped or contaminated runs.

The project channel check captures evaluated corners using a second Blender
render engine and checks missing inputs, same-name color storage and the
active UV against Cycles. For the independent Junk Shop transport controls,
pass `--components` to the medium probe on both engines. Both component
renders have black absorption color and the same varying extinction.
Subtracting the black-albedo render from the grey one isolates returned light.
A negative signed cross product is unresolved.

On shared Studio worktrees, the huge benchmark joins the sibling
`.gpu-queue` FIFO when present, then takes the existing shlock-compatible
PID lease. A paired trace and compositor use a single turn. Do not wrap
these jobs in a second GPU ticket. The Spring motion command limits the
Blender child to 2,097,152 Cycles path states with growth disabled. Both the
timed capture and its independent controls use this setting to stay within
the 24 GiB process limit. The static capture runs separately with its own
defaults. The gate checks the recorded capacity and growth policy together.
R12 captures produced before these fields were recorded have a null queue
field. Check the R12 command and report for their launch environment.

The R7 Blender product path selects directional shading, the project's
caustic mask and the inverse glossy filter threshold. A strict trace
retains reciprocal shading. Check the recorded cycles_directional field
and the complete effective_controls array when comparing runs.

### Physics audit R8 and two-level captures

Use fresh capture names and the original project for both scenes after
this update. The exporter reads Cycles emission sampling metadata. An
unsampled emitter still contributes its material graph at a hit. The
two-level exporter resolves unavailable file textures to constants before
allocating atlas indices. A changed texture binding during incremental
editing requires a fresh capture. An Eevee Specular branch has black,
opaque coverage in Cycles, including when joined with an emitter.

Verify a fresh capture with `snapshot_cache.inventory` before reusing
a renderer measurement with another exporter build. Compare the entire
set, including controls, index files and every geometry and texture
stream. A material count or a matching project digest alone is insufficient.
The two-level kernel has its own direct lighting and medium integrator.
Run its scene checks in addition to the standard audit probes.

### Consecutive Spring poses

The skeletal benchmark authors keys in memory at 24 fps. Frame 5 is a
warmup. Frames 6 through 29 use the source `RIG-autumn` control chain,
`scarf_rig`, vertex weights and modifiers. The camera and the Autumn
collection move as well. Hair follows the rigid placement. This is a
fixed-topology test without a particle simulation or topology changes.

Run from the repository root with the same Python and background Blender
as the other huge benchmarks. Use fresh alphanumeric tags. First capture
the original project into the tag used for `--source`. Then run:

```sh
python bench/huge/motion.py full13 export --source mesh13 --skeletal
python bench/huge/motion.py take13 export --source mesh13 --skeletal --controls
python bench/huge/motion.py playback13 timed --skeletal
python bench/huge/motion.py playback13 reference --skeletal
python bench/huge/motion.py auto13 timed --skeletal --auto-threads
python bench/huge/motion.py native13 native --take take13 --auto-threads --spp 16 --min-spp 8
for seed in 69061 91387; do
  python bench/huge/motion.py "native13r$seed" native --take take13 --auto-threads --spp 16 --min-spp 8 --seed "$seed"
done
for seed in 233 9941; do
  python bench/huge/motion.py "native13r$seed" native --take take13 --auto-threads --spp 128 --seed "$seed"
done
python bench/huge/motion_score.py native13 playback13 take13 full13 16 motion13.json --timed auto13
```

The score requires a continuous Cycles run without queue overrides and
with persistent data. Only diagnostic runs should specify `--states`.
The child clears inherited Cycles queue limits. Work that collects only
reference pixels holds the same lease and records any overlapping
processes. The scorer rejects its timings. Reference batches retain their
exact frame, seed, input digest and transport. Each scored pose has three
timed-tier images per engine, two independent 128-sample controls per
engine and four independent 384-sample Cycles references. Every mesh
packet must match a second export from the full graph. The estimator
checks the original linear, display and three-seed noise gates per frame.
The extra scarf window uses the previous fixed coordinates. No renderer
sees a reference film or a preceding frame's radiance.

`--timed` selects an entire measured Cycles session. The example uses
automatic CPU scheduling on both paths. Compare whole-run medians after
warmup before selecting a session. Retain the default persistent run.
The selected session supplies the wall clock and the primary 32-sample
image at every step. Each independent exposure remains tied to its own
reference cohort. A change in scene, seed, pose, transport or compositor
invalidates the comparison.

The optional coverage budget currently requires the deferred full-frame
pipeline, shared reconstruction and four samples per group. A center
visibility ray skips volume boundaries and classifies opaque strands and
transparent surfaces on meshes. An eight-pixel group votes once before
the first jittered ray. Each source cell divides its contribution by its
own budget before filter weighting. Recorded camera counts exclude these
guide rays and secondary rays. Timing includes the guide, sample counting
and reconstruction. Disable the option on both 128-sample controls.

`motion_score.py` reports the sum of measured stages. Delta export, the
persistent Metal session and CPU compositing use separate captures. Check
the verified packet hashes and per-stage times when comparing with a single
Blender process. This test does not measure interactive viewport latency.

To repeat the entire clip with a different maximum, render all three
timed-tier seeds into a fresh prefix and set `--spp 24 --min-spp 8`. To
reuse the two uniform controls from the example, score with

```sh
python bench/huge/motion_score.py dense13 playback13 take13 full13 24 dense13.json --timed auto13 --controls native13
```

The three new runs and both independent controls must have matching
renderer signatures. Keep their original tags, seeds, sample counts,
poses and compositor records. An untimed exposure cannot enter the
timed tier. The two 128-sample controls supply no primary pixels or times.
