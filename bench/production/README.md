# Blender production stills on Metal

This is an experimental evaluated-scene bridge and a benchmark for the new NeoBlender path tracer. Run it from this repository's root on a Mac. It never runs Python embedded in a downloaded file. The bridge does not add .blend loading to the normal application.

## Source files and credits

The [Blender demo index](https://www.blender.org/download/demo-files/) lists the following files and licenses. No scene files, maps, generated renders or local paths are needed in git.

| Scene | Author and license as listed by Blender | Put under target/scenes |
| --- | --- | --- |
| [Classroom](https://www.blender.org/download/demo/test/classroom.zip) | Christophe Seux, CC0 | Unpack with linked assets at classroom/classroom.blend |
| [Monster Under The Bed](https://www.blender.org/download/demo/cycles/monster_under_the_bed_sss_demo_by_metin_seven.blend) | Metin Seven, based on a 2D concept by Blake Stevenson, CC BY | monster_under_the_bed_sss_demo_by_metin_seven.blend |
| [Italian Flat](https://download.blender.org/demo/cycles/flat-archiviz.blend) | Flavio Della Tommasa, CC BY | flat-archiviz.blend |
| [Animal Fur Examples](https://www.blender.org/download/demo/geometry-nodes/hair_nodes-animal_fur_examples.blend) | Simon Thommes, Blender Studio, CC0 | hair_nodes-animal_fur_examples.blend |

Our renders use the saved frame and camera, normalized film settings, different sampling and denoising, and the approximations below. Retain the original credits, links and a description of these changes with shared renders. The original Italian Flat file references an unavailable external three-lobe-vee.ies file. The two engines handle this differently.

## Reproduction

The measured setup used Blender 5.3 at /Applications/Blender.app, Metal RT, release Rust and a Python environment with NumPy, SciPy and Pillow. The compare sheet uses macOS Hiragino Sans GB. Use the repository's normal OIDN and AgX setup. Check agx_exact and the selected devices in the output. Place the repository in a workspace's .worktrees directory or set NB_BENCH_LOCK to the shared lock path. The quiet launcher needs access to the process list and the GPU.

```sh
shasum -a 256 -c bench/production/scenes.sha256
cargo build --release -j 2 -p neoblender-render --example production
cargo test --release -j 2 -p neoblender-render --lib contact_pair -- --test-threads=2
python3 -m unittest discover -s bench/production
```

### 1080-high protocol

Keep the source camera aspect. Use a fresh round for any change to geometry, material extraction or rendering. The shared launcher releases the lock between raw groups. The most recent Flat correction enables filtered displacement for unresolved normal charts. Set NB_RAW_BUMP=1 to inspect the unfiltered case. To reproduce the earlier illumination-only step use the corresponding pre-displacement capture.

```sh
python3 bench/production/run.py capture classroom flat monster fur --round demo6 --height 1080
python3 bench/production/run.py cycles classroom flat monster fur --round demo6 --height 1080 --passes 32 --runs 3
python3 bench/production/run.py cycles flat --round demo6 --height 1080 --passes 8,16 --runs 3
python3 bench/production/run.py cycles classroom flat monster --round demo6 --height 1080 --passes 32r --chunks 4 --parts 4
python3 bench/production/run.py cycles fur --round demo6 --height 1080 --passes 16r --chunks 4 --parts 8
python3 bench/production/run.py neo classroom --round demo6 --height 1080 --passes 16,32,64,128 --runs 3
python3 bench/production/run.py neo monster --round demo6 --height 1080 --passes 16,32,48,64,128 --runs 3
python3 bench/production/run.py neo flat --round demo6 --height 1080 --passes 4,8,16,32,64 --runs 3
python3 bench/production/run.py neo fur --round demo6 --height 1080 --passes 8,16,32,64 --runs 3
python3 bench/production/run.py neo classroom flat --round demo6 --height 1080 --passes 32r --chunks 4 --parts 4
python3 bench/production/run.py neo monster --round demo6 --height 1080 --passes 16r --chunks 4 --parts 8
python3 bench/production/run.py neo fur --round demo6 --height 1080 --passes 8r --chunks 4 --parts 16
python3 bench/core/quiet.py /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- target/production/*/demo6/*_512r.json
python3 bench/production/precision.py demo6 512 target/reports
python3 bench/production/score.py demo6 512 target/reports --split-check
```

Use identical frozen inputs and the seeds described in precision.py for optional paired portal checks. NB_NO_WINDOWS=1 disables window sampling. NB_NO_CAMERA_BG=1 disables the separate camera background.

### Cold capture and input reuse

Use `--fresh` on capture to measure an empty input cache. To test a verified hit, capture into a new, empty round under the same scene. Both cases require a new `neo` render. The cache contains evaluated geometry, curves, unlit tile inputs, camera, environment and their metadata. No computed lighting or timing is reused. A small atomic manifest points to the most recent complete source round. Keep that directory. A missing or modified file, changed input blend, different capture implementation, Blender installation metadata, resolution or tracked external input invalidates reuse. Untracked sequence patterns and external dependencies outside the scene directory and bundled Blender assets disable the cache. Use trusted, local benchmark inputs. Invalidate manually for changes to the surrounding runtime such as color configuration or preferences.

```sh
python3 bench/production/run.py capture flat --round start1 --height 1080 --fresh
python3 bench/production/run.py neo flat --round start1 --height 1080 --passes 8 --runs 3
python3 bench/production/run.py capture flat --round start2 --height 1080
python3 bench/production/run.py neo flat --round start2 --height 1080 --passes 8 --runs 3
```

Cold means a new process with no scene snapshot. This does not purge OS pages, GPU shader caches or first-launch checks. Keep first launch after a rebuild separate. For each claimed speedup record the fastest tested sample count passing all checks and verify appearance independently.

### Paired noise probes

Use a different directory for each variant. A probe never replaces a scored trial. Capture both engines at two distinct seeds, with denoising and adaptive sampling off. For the diffuse-continuation control add `--diffuse 0` to both probes. Glossy paths, emissive hits and transmission can still contribute. Use `--tree on` or `--tree off` to change only the Cycles light tree. For Neo, `NB_STILL_GLOBAL_LIGHTS=0` selects local weights, `=1` uses the power CDF and `=uniform` samples equal emitter indices with the original area proposal. The default for sky portals adds solid-angle sampling. These are diagnostics. A different light selector also changes the contribution tails subject to clamping. Report linear means as well as absolute and relative noise.

```sh
python3 bench/production/run.py capture classroom --height 1080 --round testA
python3 bench/production/run.py cycles classroom --height 1080 --round testA --passes 32 --probe
python3 bench/production/run.py neo classroom --height 1080 --round testA --passes 32 --probe
python3 bench/production/compare_probes.py target/noise.csv target/production/classroom/testA
python3 bench/production/replay.py target/production/classroom/testA
python3 bench/production/guide_scores.py testA demo6 target/guide.csv --scenes classroom
```

AOV files have two little-endian u32 dimensions followed by three top-to-bottom interleaved RGB f32 planes (linear beauty, albedo, normal). Distinct seeds default to 42 and 83. The noise estimate is the RMS difference divided by √2. The replay uses the same OIDN profile on each engine's own planes with RGB only, RGB and albedo, or all three inputs. The second argument of guide_scores must contain the matching 512-sample halves and 32-sample trials. The optional split check also records mean squared difference of the two display halves divided by four. This estimates the noise in the reference and never relaxes the gate.

Compare the [Cycles Chiang closure](https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/bsdf_principled_hair_chiang.h), [glossy filtering](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/surface_shader.h), [denoising passes](https://github.com/blender/blender/blob/main/intern/cycles/kernel/film/denoising_passes.h) and [film filters](https://github.com/blender/blender/blob/main/intern/cycles/scene/film.cpp) for the reference conventions.

### Historical reproduction

Use the previous snapshot at 6d9603d for the 360-high experiment including its ribbon geometry. Current builds require a fresh export for native curves.

```sh

# One launcher at a time. Allow other work between invocations.
python3 bench/production/run.py capture classroom monster flat fur --round r5 --height 360
python3 bench/production/run.py cycles classroom monster flat fur --round r5 --height 360 --passes 32
python3 bench/production/run.py cycles classroom monster flat fur --round r5 --height 360 --passes 64r --chunks 16
python3 bench/production/run.py neo classroom monster flat fur --round r5 --height 360 --passes 32,16
python3 bench/production/run.py neo fur --round r5 --height 360 --passes 20
python3 bench/production/run.py neo classroom flat monster --round r5 --height 360 --passes 64
python3 bench/production/run.py neo classroom monster flat fur --round r5 --height 360 --passes 64r --chunks 16
python3 bench/production/score.py r5 1024 target/reports
```

Use fresh alphanumeric round names for different setups. If a round has no Cycles data, score.py uses the r1 Cycles set at the same dimensions. For the smaller comparison, omit --height (180 px), use 8,32,64 for the Cycles trials and 16,32,64 for NeoBlender. Rounds 2 through 4 used 8 × 256 raw samples for Cycles and 16 × 128 for NeoBlender. Round 4 additionally measured 20 samples for fur and 128,256 for both interiors. Round 1 used 256 raw samples and predates preparation and camera fixes. NB_PRODUCTION_ONESHOT=1 selects the legacy call path for diagnosis. It omits all prepared-only controls. Reproducing historical timings needs the corresponding historical code and capture.

For an independent seed check, capture monster and fur into rounds check7 and check83 at height 360 and pass --seed 7 and --seed 83 respectively to both trial launchers. Keep the 1024-sample r5 references fixed. The extra runs use 32 samples for both Cycles scenes and for the NeoBlender monster, and 16 samples for NeoBlender fur. Run python3 bench/production/check_seeds.py target/reports to compare the three quality coordinates for each matched seed.

Release tests include an ignored 16 × 16 Metal regression for clipping, retained textures, limits and cache eviction. Obtain the test binary from the cargo test output and run it with python3 bench/core/quiet.py NB_RENDER_CORE=1 followed by that path and --ignored prepared_textures_survive_eviction --test-threads=1.

## Measurement and limits

- The launcher uses a process check, a shared GPU lock, five Blender render and Rayon threads, three CPU chart threads, low priority, fault detection, a timeout and pauses between chunks. Each 1080-high raw chunk uses at most 32 samples. The same command resumes matching raw checkpoints. Use a fresh round after changing inputs. No adaptive sampling at 1080.
- Blender evaluates the RENDER depsgraph without auto-running embedded scripts. geometry.bin stores little-endian f32 xyz, corner normal and UV per triangle corner. curves.bin stores world xyz and radius as float4 followed by a float2 UV per root. One set of equal-length opaque linear strands can share the scene with opaque meshes. The exporter preserves ray-facing ribbons and round curves. A missing shape in old files still means round. A separate native Metal curve acceleration structure also handles shadows. The four-component Chiang model uses longitudinal scattering, trimmed logistic azimuth and random roughness per strand. Once the incident path PDF falls, the source glossy filter widens longitudinal variance and radial scale. The denoiser receives the transverse frame direction and an absorption-based albedo. Prefer the quality OIDN path for prepared scenes with curves or subsurface scattering at 24 samples or above when available. The material chart interpolates eight intercept coordinates. Zero cuticle offset and direct color only. The random sequence and curve basis can differ from Cycles.
- Cycles evaluates unlit 384 × 384 parameter charts. Texture-limited color batches use 12 samples on Metal when available, with a pause between batches. Other chart jobs use CPU. Intermediate RGB atlases are split by up to three workers. World shaders use empty-scene panoramas. NeoBlender traces the entire image from geometry, material inputs and lighting. No Cycles camera frame or illumination cache enters the renderer. Some displacement graphs are approximated on a unit UV plane. For highly incoherent normal charts an isotropic cone preserves the first moment when integrating diffuse response. The original surface metric, pixel derivatives and directional anisotropy can differ. See audit.json.
- Prepared Metal stills support camera shift, primary near clipping, source lamp axes, linear and Smootherstep lamp ranges, per-lobe limits, Fast GI Replace, reflective panes, independent camera sky and rectangular window proposals mixed with full-sphere sampling. MIS includes overlapping portals. The bridge still approximates sky cards. The source reconstruction filter selects Gaussian, box or Blackman-Harris. For nonconstant skies seen through portals, the default proposal uses uniform emitter indices and uniform solid angle within a selected aperture. The full-sphere component remains in the mixture. Evaluate the same PDF on escape. A fixed clamp can make means change with proposal choice. Monster uses RGB free flights with repeated isotropic scattering, roulette, a 128-step bound, same-material boundaries, next-event estimation and indirect continuation at exit. Anisotropy, open shells, nested materials and texture-varying radii need separate handling. The F1 Euclidean 3D Voronoi subset supports object coordinates, affine roughness and coat roughness, inverted bump via an analytic gradient, and a scalar Fresnel input for specular level. Other cell metrics, fractal detail, nonuniform jitter and finite footprint filtering are not implemented.
- For method details compare Blender's [random walk](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/subsurface_random_walk.h), [legacy radius convention](https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/bssrdf.h) and [Fast GI bounce accounting](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/path_state.h). The benchmark used Blender 5.3.0.
- Preserve frame, camera, aspect and exposure. Both engines use AgX without a look and disable compositing, sequencing, border, dithering and transparent film. At seed 42 measure one first frame and the median of two warm repeats including denoising. File-to-PNG is launch through saving. For NeoBlender add capture through tile splitting to the Rust launch through saving, excluding queue waits and pauses between runs. Time spent inside the capture, including the small pauses between charts, is counted. Each budget reuses the measured capture duration. Warm renders reuse geometry and texture buffers. No radiance is reused. System and shader caches affect timings.
- Independent raw references start at seed 117. Average disjoint batches in linear RGB using f64. Cycles uses float EXR and NeoBlender uses float AOV. Apply the display transform once. Reject duplicate sample buffers within a batch and reused seeds across batches. The display check replays each engine's linear input through Blender and writes disjoint half-reference images.
- The raw gate requires matching or exceeding Cycles at 32 samples against its own reference on PSNR, 7 × 7 sample SSIM and PSNR over the most detailed decile in that engine's high reference. Score the full RGB8 film before reducing previews. The optional split check requires positive cross-product MSE no higher than Cycles at 32. This check was added after observing noisy indoor references. For two independent halves A and B and a trial I, average (I − A)(I − B) to reduce the effect of reference noise. Tone mapping creates residual bias. Preserve the uncorrected scores. Only compare qualifying budgets. Inspect the two high-sample images, full-resolution crops and differences separately before making any visual parity claim.

### Separating noise and appearance, round 17

Use the original per-engine gate above. Measure the gap between references
separately, after verify_display.py has written disjoint A and B halves.

```sh
python3 bench/production/decompose.py demo6 target/reports/gap.csv
```

For means of the two display-space halves, estimate noise with one quarter
of the mean squared difference between the halves, per engine. Subtract
both variances from the measured mean-image MSE. This is also the average
of the two possible cross-products of differences with disjoint halves.
Keep signed results. This diagnostic assumes uncorrelated errors and
includes tone-map and quantization bias. The fraction describes MSE only.
The SSIM column uses the actual full render. A block size of 8 averages
non-overlapping 8 by 8 RGB blocks and drops incomplete border blocks for
diagnosis only. Scores and times still use the full frame.

For the Monster entry-guide regression, capture the same source to two
fresh directories with identical settings. Keep the walk active for
production. The diagnostic removes constant top-level Principled
subsurface weights on hands and monster. The control changes transport
while preserving their surface features.

```sh
for t in walk17 control17; do
    python3 bench/production/run.py capture monster --round "$t" --height 1080
done
for e in cycles neo; do
    python3 bench/production/run.py "$e" monster --round walk17 --height 1080 --probe --passes 32
    python3 bench/production/run.py "$e" monster --round control17 --height 1080 --probe --passes 32 --no-walk
done
python3 bench/production/check_walk.py target/production/monster/walk17 target/production/monster/control17
```

Classroom has three optional light-selection tests. Set
`NB_STILL_GLOBAL_LIGHTS=sky` to reserve one third of draws for the
environment, `mesh` for half the draws on the mesh group, or `paired`
for two antithetic light samples after the first surface. The other
emitters retain support. The paired estimates use the same single-draw
MIS density as emitter hits and average after clamping. Add
`--smooth-falloff` on Neo to evaluate captured constant Quadratic Light
Falloff smoothing for finite lamps. Use separate captures per experiment
and the same settings on trial and reference. Smoothing increased the
reference gap in this room. None of these options replaces the default.

Flat exports static image-based Specular IOR Level and constant Principled
sheen on compatible dielectrics. The Metal closure uses the interpolated
LTC fit in [Blender's shader tables](https://github.com/blender/blender/blob/main/intern/cycles/scene/shader.tables).
See src/sheen_ltc.in in the renderer crate for attribution and conversion.
Unresolved displaced height fields sample the azimuth of the existing
normal cone for sheen. Tangent normal maps combined with displacement
still lack a reliable frame. Check the capture audit for omissions.

### Finite sky cards, appearance and indirect guiding, round 18

For compatible parallel quads with a dark world and a Backfacing switch
between transparent and emission, keep every rectangle and its visibility
flags. The captured sky map still supplies directional radiance. Direct
sampling and escaping paths intersect the rectangles before accepting it.
Other portal graphs retain the earlier approximation. NB_NO_WINDOWS also
disables that finite support, so it changes the scene in this case.

For compatible final Overlay nodes, the capture stores the monochrome
corner shift for interpolation in the second UV channel. Each marked
triangle contributes three little-endian floats to overlay.bin in block
order. Thresholds on Object Info Random select a finite set of base
charts per material. Continuous random variation and arbitrary color
attributes remain unsupported. Flat includes constant Blackbody inputs,
an incoming-normal translucent mix and a shared color/emission texture.
Both direct mesh-light samples and BSDF hits read the emission map.
For legacy Principled random walks, sample rough dielectric entry and
reconstruct the exit shading normal. Compare Blender's
[entry selection](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/subsurface.h)
and [Principled closure](https://github.com/blender/blender/blob/main/intern/cycles/kernel/svm/closure.h).
The isotropic walk still uses a bounded number of collisions.

Run check_regions.py on two rounds containing Cycles and Neo 512-sample
references with verified halves. It requires identical Cycles pixels and
reports signed signal MSE even in the diagnostic crops. The targeted
regression checks compare with the pre-fix capture from round 17.

The optional guided mode uses the same light selection and solid-angle
window proposal as default Classroom. It learns an indirect direction
moment from other pixels in the SIMD group after each completed sample,
only for this render. At the first diffuse camera surface, a linear tilt
on the projected disk changes the conditional proposal. Its reciprocal
density ratio corrects throughput. The original MIS weights and glossy
filter are retained. Clamping and finite reference noise can affect the
observed mean. The extra float4 per pixel lives beyond the color plane.
Use fixed samples below the checkpoint threshold. Evaluate a separate
reference and keep both modes' controls and raw seed probes.

```sh
python3 bench/production/check_regions.py r17c r18 target/reports/regions.csv
python3 bench/production/run.py capture classroom --height 1080 --round tilt18
NB_STILL_GLOBAL_LIGHTS=guided python3 bench/production/run.py neo classroom --height 1080 --round tilt18 --passes 32 --probe
NB_STILL_GLOBAL_LIGHTS=guided python3 bench/production/run.py neo classroom --height 1080 --round tilt18 --passes 32,128 --runs 3
NB_STILL_GLOBAL_LIGHTS=guided python3 bench/production/run.py neo classroom --height 1080 --round tilt18 --passes 32r --chunks 4 --parts 4 --raw-seed 181
python3 bench/core/quiet.py /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- target/production/classroom/tilt18/neo_512r.json
```
