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

Keep the source camera aspect. Use a fresh round for any change to geometry, material extraction or rendering. The shared launcher releases the lock between raw groups. For legacy unresolved normal charts set NB_RAW_BUMP=1 to inspect the unfiltered case. Captures with image height fields use per-hit derivatives instead.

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

- The launcher uses a process check, a shared GPU lock, five Blender render and Rayon threads, three CPU chart threads, low priority, fault detection, a timeout and pauses between chunks. Each 1080-high raw chunk uses at most 32 samples. The same command resumes matching raw checkpoints. Use a fresh round after changing inputs. At 1080 lines the default is fixed sampling. The explicit diagnostic below is limited to short denoised candidates.
- Blender evaluates the RENDER depsgraph without auto-running embedded scripts. geometry.bin stores little-endian f32 xyz, corner normal and UV per triangle corner. curves.bin stores world xyz and radius as float4 followed by a float2 UV per root. One set of equal-length opaque strands can share the scene with opaque meshes. The exporter preserves ray-facing ribbons and round curves. A missing shape in old files still means round. A separate native Metal curve acceleration structure also handles shadows. The four-component Chiang model uses longitudinal scattering, trimmed logistic azimuth and random roughness per strand. Once the incident path PDF falls, the source glossy filter widens longitudinal variance and radial scale. The denoiser receives the transverse frame direction and an absorption-based albedo. Prefer the quality OIDN path for prepared scenes with curves or subsurface scattering at 24 samples or above when available. The material chart interpolates eight intercept coordinates. Zero cuticle offset and direct color only. The random sequence and curve basis can differ from Cycles.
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
MIS density as emitter hits and average after clamping. Use separate
captures per experiment and the same settings on trial and reference.
As of round 19 captured constant Quadratic Light Falloff smoothing is on
by default. Use `--no-smooth-falloff` for the previous control. Smoothing
on its own gave the wrong conclusion while we ignored lamp shade visibility.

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

The optional guided mode retains the round 18 uniform group selection and
solid-angle window proposal. It learns an indirect direction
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

### Material and sampling controls, round 19

Recapture inputs before this comparison. Shadow visibility is per object,
so a material used by both kinds of object gets a second palette entry.
The no-shadow geometry stays in the secondary AS. It cannot also define
a scatter boundary or coexist with the native curve AS. Finite lights
retain their own shadow flags. A rectangular light with MIS off only
participates in next-event estimation. Point and spot emitters retain
the earlier finite-source approximation.

A constant Diffuse/Glossy Mix with a shared normal and a constant isotropic
gloss weight now keeps that weight and tint. Beckmann uses the GGX
distribution and is marked in the audit. Linked mix factors and arbitrary
nested closures remain unsupported. For matching displaced image graphs,
integer uniform repeats are applied to the geometry UVs so the atlas can
store one repeat. Normal cones still approximate the footprint of complex
cloth. The 3D F1 bump uses integer cell jitter and primary pixel secants.
The bounded subsurface walk still has a 128-collision budget. Its internal
roulette no longer forces at least 5% termination in high-albedo channels.
The outer surface roulette and all scene bounce limits are unchanged.

With finite cards, analytic lamps and mesh emitters present, automatic
selection reserves half the mass for lamps, divided evenly. The remaining
mass is proportional to area, with a conditional solid-angle proposal on
the sky cards. Direct sampling and the reverse hit density use the same
probabilities. This reproduces one part of the non-tree Cycles distribution. `NB_STILL_GLOBAL_LIGHTS=area` requests this
mode when eligible. `uniform` also switches the conditional window proposal
to uniform area. Do not attribute that control to light selection alone.

The probe-only values of `NB_STILL_PROBE` isolate individual changes.

| Value | Change from the current default |
| --- | --- |
| independent | Scramble the sequence separately for each sample |
| lamp | Disable direct BSDF hits on analytic rectangles and use unit NEE weight on them |
| nee | Drop the BSDF contribution where a competing direct-light proposal has support |
| balance | Substitute the balance heuristic for the power heuristic on both sides of MIS |
| rr / full | Start outer roulette earlier / disable outer roulette |
| legacy | Replace camera-space continuous denoising guides with the older binary policy |
| walk-cap | Restore the 0.95 internal survival ceiling |
| walk-qmc | Draw collision samples from a separate scrambled stream |
| dwivedi / walk-both | Test a directional and free-flight mixture with joint MIS, alone / with that stream |

A probe stores two raw linear RGB, albedo and normal triplets at seeds
S and S+41. The runner rejects these diagnostic variants for normal
trials and references. Inspect the means alongside dispersion. Disabling
MIS or changing light selection with clamped paths can change the signal.
The top-ten and top-0.1% fractions rank **pixels** by squared RGB norm.
No outliers are removed. For Cycles probes also test `--tree on`,
`--pattern SOBOL_BURLEY`, `--no-lamp-mis` and `--diffuse 0 --mute-light POINT`
in separate rounds. For example, after preparing the original files and
building the example, from the repository root run

```sh
for t in test19 cap19 feature19; do
    python3 bench/production/run.py capture classroom monster --height 1080 --round "$t"
done
for e in cycles neo; do
    python3 bench/production/run.py "$e" classroom monster --height 1080 --round test19 --passes 32 --probe
done
python3 bench/production/run.py cycles classroom monster --height 1080 --round feature19 --passes 32 --probe
NB_STILL_PROBE=legacy python3 bench/production/run.py neo classroom monster --height 1080 --round feature19 --passes 32 --probe
NB_STILL_PROBE=walk-cap python3 bench/production/run.py neo monster --height 1080 --round cap19 --passes 32 --probe
python3 bench/production/check_sampling.py cap19 test19
python3 bench/production/replay.py --seeds 2 target/production/{classroom,monster}/{feature19,test19}
python3 bench/production/compare_guides.py feature19 test19 target/paired.csv
python3 bench/production/compare_probes.py target/probes.csv target/production/{classroom,monster}/test19 target/production/monster/cap19
```

Repeat the walk comparison with `--seed 7` in fresh rounds. For the
skin comparison, also pass `--skin-before OLD --cycles test19` to
check_sampling.py with a pre-lattice probe whose normals are already in
camera space. The replay accepts `--engine neo` to skip regenerating
unchanged Cycles developments. compare_guides.py requires byte-equivalent
radiance on **each** seed. Paired variance measures stability, not accuracy.
Run guide_scores.py against the corresponding high samples for accuracy.

If the raw RGB differs, preserve the failed control. Isolate the guide
policy in a new offline round by combining the **entire** current Neo
radiance plane with the legacy Neo albedo and normal planes for the same
scene, settings and seed. The stage records the count of different pixels
before this combination and omits timing. Use it only on identical scene
inputs. The regular comparison still requires identical RGB on each seed.

```sh
python3 bench/production/compare_guides.py feature19 test19 fixed19 --isolate --scenes classroom
python3 bench/production/replay.py --engine neo --seeds 2 target/production/classroom/fixed19
python3 bench/production/compare_guides.py fixed19 test19 target/paired-fixed.csv --scenes classroom
```

Once independent references, verified halves and trials exist for all
four scenes, run the following commands. noise_bands.py keeps the signed
split estimate, the reference noise and the nonlinear display residual
separate. The masks chosen by the other engine are a sensitivity check.
They do not replace the existing self-reference gate. check_regions.py
returns a nonzero status for any target without a strict improvement,
and still writes every row.

```sh
python3 bench/production/noise_bands.py r19 target/noise-bands.csv
python3 bench/production/check_regions.py r18 r19 target/details.csv --details
```

The implementation was checked against Blender's public source for
[light selection](https://github.com/blender/blender/blob/main/intern/cycles/scene/light.cpp),
[light PDFs](https://github.com/blender/blender/blob/main/intern/cycles/kernel/light/sample.h),
[feature passes](https://github.com/blender/blender/blob/main/intern/cycles/kernel/film/denoising_passes.h),
[Voronoi](https://github.com/blender/blender/blob/main/intern/cycles/kernel/svm/voronoi.h),
[hash functions](https://github.com/blender/blender/blob/main/intern/cycles/util/hash.h)
and [subsurface sampling](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/subsurface_random_walk.h).
These links track main. Measurements use the local Blender executable.

### Matched transport and sampling, round 20

Capture the original scene once per renderer input. Use separate round directories
for each profile, with identical input geometry, lights, camera, material charts
and source limits. The two switches are read from the file. `--profile scene`
uses both original values. `no-indirect` sets only the indirect clamp to zero,
`no-glossy` sets only glossy filtering to zero and `physical` sets both to zero.
All four retain the file's **direct** clamp. This diagnostic does not remove
other approximations or guarantee an unbiased solution. In the Metal implementation
clamp limits apply to the RGB sum and are three times the Blender settings.
A positive glossy setting is inverted for the minimum ray PDF test.

Example from the repository root with the production Python environment active.
Use the shared lock and small batches. Run both engines serially.

```sh
cargo build --offline --release -j 2 -p neoblender-render --example production
for pair in stock:scene phys:physical nocl:no-indirect nobl:no-glossy
do
  dir=${pair%:*}
  mode=${pair#*:}
  python3 bench/production/run.py capture classroom monster flat fur --height 1080 --round "$dir"
  for engine in cycles neo
  do
    python3 bench/production/run.py "$engine" classroom monster flat fur --height 1080 --round "$dir" --profile "$mode" --probe --passes 32
  done
done
python3 bench/production/compare_controls.py target/controls.csv stock phys nocl nobl
```

The comparison verifies profile, source settings, effective settings, frame size,
exposure, seeds and budget. Each linear probe has two independent realizations.
Report the arithmetic mean in linear RGB, paired RMS and variance share of extreme
pixels. All pixels, including isolated bright events, contribute to the result.
The isolated count uses the physics audit's 3 x 3 median, mean and neighbor rules.
No timing claim comes from these probes. For speed, run the original split-reference
protocol in one profile only. The scorer rejects a mixed profile or a crop. Legacy
references without metadata are accepted only for the original source profile.

For the small tests, extract the scene descriptions from the audit branch and use
an empty output directory. These commands do not change branches.

```sh
mkdir -p target/physics-input
git show 23e3a59:bench/physics/fixtures.py >target/physics-input/fixtures.py
python3 bench/production/audit_controls.py target/physics-input/fixtures.py target/controls-test --controls
python3 bench/production/score_fixtures.py target/controls-test target/fixture-measurements.csv
```

The CPU and Metal native paths each run 28 pre-display fixtures. The post-process
haze test is excluded. The prepared path runs 13 controls at three seeds per
profile. The small mirror uses 128 samples to expose rare-event variance. The
other controls use 512. The white furnace compares mean linear radiance against
100. The mirror subtracts a direct-only image and compares the remainder with
the analytic virtual rectangle. `--before` on the score command accepts an
earlier raw directory and prints which native RGB planes differ. This subset
does not reproduce all 45 audit gates.

For a conservative local precheck after capture, a region uses the original
film, lens and sample coordinates. Raw crops can be compared against the
corresponding full-reference crop. Denoising is not invariant near crop edges.
Keep these results in separate directories. A final image must use the full film.

```sh
python3 bench/production/run.py neo monster --round stock --height 1080 --region 448 576 240 264 --passes 32r --chunks 8 --parts 2
python3 bench/production/run.py neo flat --round stock --height 1080 --region 405 750 172 164 --passes 32r --chunks 8 --parts 2
```

Two experimental sampling options are available for separate runs. Use
`NB_STILL_GLOBAL_LIGHTS=projected` for a prepared random-walk scene without
fog to bias local lamp choice by projected extent. Both MIS directions use
the same normal, including after the walk. This leaves the global selector,
card mixture and large-light-count fallback unchanged when those paths are
selected. Use a separate directory and fresh references for this proposal.
For Neo denoised trials, `--adaptive 0.06` enables the existing convergence
test after 16 samples and every 16 thereafter, within a 17–64 sample cap.
`NB_DEBUG=1` prints the number of active pixels at each checkpoint.
A cap is not an average sample count. Compare the actual output against the
same fixed-sample raw references, and include mask and denoising costs.

For prepared stills without volume, light mixing or progress checkpoints,
`NB_CORE_PACK=1` also compacts active pixel indices after each adaptive check.
The sampler still uses the full film index. Compare a matched pair of packed
and unpacked frames before relying on its timings. Each variant needs its own
round directory. For example, with captured inputs in each directory:

```sh
NB_DEBUG=1 NB_CORE_PACK=1 python3 bench/production/run.py neo monster --round packed --height 1080 --adaptive 0.055 --passes 32,34,36
python3 bench/production/check_regions.py r19 r20 target/regressions.csv --regressions
```

The region check compares independent split references for the light pouf
and the chin. The score script also checks the light proposal against the
associated reference. For legacy records a missing proposal means auto.

## Round 22 · independent raw reference films

Use the original camera, 1080 lines and the scene's transport settings.
Accumulate two streams of equally weighted EXR chunks in float64, with
consecutive even and odd seed numbers starting at 31000. Each developed
film uses Blender's AgX transform on its own linear mean. The shared Mac
runs one low-priority renderer per lease. Chunks include a cool-down.
Resume by rerunning the same command. Keep the .blend files, linked assets,
Blender version, config.py and cycles.py fixed during a run. Start in a
new directory if any input changes.

```sh
cd /path/to/neoblender
python3 bench/production/reference_ladder.py target/production/independent22 classroom monster flat fur
```

The per-scene state.json points to one of two rotating checkpoints. Sums
are little-endian float64 with shape (2,1080,width,3), bottom row first.
Divide by the number of chunks per stream, not by the number of samples.
Only a successfully completed lease can replace the saved state. A collision
discards the pending batch. Exit 76 means stop and investigate the GPU
incident before further work. A renderer with a different path-sampling
strategy or material capture needs its own Neo reference.

```sh
cargo build --release -p neoblender-render --example production -j 3
python3 bench/production/run.py capture classroom --height 1080 --round prod22 --fresh
python3 bench/production/run.py neo classroom --height 1080 --round prod22 --passes 32r --chunks 4 --parts 4
python3 bench/production/run.py cycles classroom --height 1080 --round timed23 --passes 32r --chunks 4 --parts 4 --raw-seed 701
job=target/production/classroom/prod22/neo_512r.json
baseline=target/production/classroom/timed23/cycles_512r.json
python3 bench/core/quiet.py /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "$job" "$baseline"
python3 bench/production/certify.py target/production/independent22/classroom "$job" "$baseline"
```

Compare timed raw Cycles C and Neo N against the **same** independent
Cycles films A and B. Each timed run can use its own sample budget.
In round 23 both used 512 spp. Require all three checks.

1. PSNR(A, B) strictly exceeds 40 dB. Stop the Cycles stream at the first
   tested budget that passes. Never interpolate a passing score.
2. PSNR(A, N) >= PSNR(A, C) and PSNR(B, N) >= PSNR(B, C). No averaging
   or selecting the easier split. The reference repeat PSNR only qualifies
   the references. It never sets a timed quality target.
3. Read the saved Cycles prefixes U, V at C's sample budget (512 spp)
   from the corresponding streams A, B. Use only mean((A-U)(B-V)).
   Swapping U and V would introduce shared noise. Neither prefix is
   the timed Cycles run. Take the larger of 0.5 display codes and the
   square root of this mean (clamped to zero) as the scene's RMS limit.
   Pass a second full Neo run with `--neo-repeat PATH_TO_JOB_JSON`
   (same build, capture, settings and budget, disjoint seeds). Average
   (A-N)(B-N2) and (A-N2)(B-N). Compare the square root of the nonnegative
   part of the mean with the limit. Only N counts for timing and PSNR.
   Keep the signed estimate and the diagnostic bound sqrt(|mean| + 1.96 SE)
   from 32 by 32 pixel blocks including partial edges. These blocks also
   contain spatial variation in the errors. No IID coverage is assumed.
   Without a full repeat, the round 23 split-film screen uses that bound
   on the two disjoint halves of N. Check a borderline result with a full
   repeat since nonlinear development can change the mean of a half film.
   Keep split-film trends separate from full-repeat estimates.

Keep both raw films, manifests and Blender verification images together.
The Cycles timed seeds must be disjoint from both reference streams.
Reported times sum measured render chunks, including the first in each
batch, excluding deliberate pauses, export, and reference accumulation.
Do not present a ratio unless all checks pass on the actual timed films.
No pass is possible from
a single pair, a crop, a denoised result or each engine's self-convergence
scores. A reference pass alone does not establish a speed ratio.

### Physics audit and production profiles

The opt-in R3 audit transport from 21975e0 is a separate reference
implementation. Its PHYSICS_REFERENCE setting changes sampling and
reflection, removes both clamps and disables glossy filtering. The
production `--profile physical` control keeps the original direct clamp
and switches off indirect clamping and glossy filtering in *both*
engines. The production launcher rejects active NB_PHYSICS_REFERENCE
and NB_PHYSICS_UNCLAMPED overrides, including their legacy HB aliases.
Use a fresh process per profile. Never reuse an audit probe as one of
the two production films.

For R3 tests use the scripts at 90dd5dd on explore/physics-audit.
Extract bench/physics to a separate folder and point its accept.py at
the committed production revision with `--repo . --ref <sha> --profile
physics --out <new-folder>`. On a shared Mac set NB_BENCH_LOCK to the
machine's shared lock and guard the executable and Blender children with
the same stop-on-reset policy used here. Report common physics, small
lights, paired energy and spatial results separately. The test of a
single transmissive layer against a lamp's inclusive bounce limit is
part of the prepared-textures Metal test. Run that test explicitly
through quiet.py with `--ignored --test-threads=1`.

## Round 21 · historical equal-budget diagnostics and rare paths

The following reproduces the historical paired 512 spp tests. The former
35 dB criterion has been retired. Use certify.py above for acceptance.

```sh
python3 bench/production/run.py capture classroom --height 1080 --round inputs21 --fresh
for engine in neo cycles
do
  python3 bench/production/run.py "$engine" classroom --height 1080 --round inputs21 --passes 32r --chunks 4 --parts 4
done
python3 bench/production/run.py cycles classroom --height 1080 --round repeat21 --passes 32r --chunks 4 --parts 4 --raw-seed 701
p=target/production/classroom
python3 bench/core/quiet.py /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "$p/inputs21/neo_512r.json" "$p/inputs21/cycles_512r.json"
python3 bench/production/cross_reference.py "$p/inputs21" "$p/inputs21" --repeat "$p/repeat21"
python3 bench/production/replay.py "$p/inputs21" --reference --spp 512
```

For fur use 16r and eight parts with four chunks each. Verification develops
two disjoint half-budgets from the saved linear sums. The cross-product of
the split errors estimates persistent disagreement. Half the difference of
the two halves estimates noise in a full film. Display nonlinearities make
these estimates approximate. The optional RGB-only replay uses OIDN on each
linear average separately. Both the noise model and the denoised pair are diagnostic.

### Solar disk and trace replay

Prepared Metal stills use the brightest eligible finite sun for a second
directional proposal. Delta, explicitly excluded, volume, grid and LightMix
cases retain the old direct estimator. The analytic emitter stores the
integrated value. Divide that and its selection mass by the disk solid
angle before computing the power heuristic against the full BSDF PDF.
Trace the complementary BSDF shadow query at the same vertex, including
the last allowed bounce. Close to a mirror alignment, replace the disk's
part of the ordinary light mixture by one guaranteed draw. Keep all
other light probabilities unchanged. The split decision precedes both
draws. No measured brightness or reference pixel drives the decision.

To isolate sampling, run all variants on the same capture. Use different
round directories to keep the inputs fixed and prevent overwrites.

```sh
for mode in off mis split
do
  python3 bench/production/run.py capture classroom --height 1080 --round "sun$mode"
  NB_STILL_SUN="$mode" python3 bench/production/run.py neo classroom --height 1080 --profile physical --round "sun$mode" --passes 32 --probe
done
p=target/production/classroom
python3 bench/production/trace_paths.py "$p/sunoff" target/paths-before --count 24
python3 bench/production/trace_paths.py "$p/sunsplit" target/paths-after --rank-from "$p/sunoff" --count 24
python3 bench/production/sun_check.py target/solar-energy
```

The audit compiles a separate instrumented kernel for one-pixel replays.
It ranks paired linear RGB differences, keeps absolute film coordinates
and replays all 32 samples with the brighter seed. The exported CSV lists
each bounce of the sample with the largest RGB sum. The decoder fails
if averaging the replays does not reproduce the probed pixel. Indices are
zero based. The outgoing continuation PDF generally differs from the BSDF
density evaluated in the sampled light direction. The discrete sun PMF
in old traces is converted to inverse steradians for comparison. The
legacy light value remains integrated. The new light value is radiance.
The light fields describe the last visible explicit draw in that step.

### Supported graph subsets, updated in round 24

- Per-light Cycles bounce limits apply after real scattering events.
  A diffuse-ray transparency switch preserves the previous scattering
  label. Explicit sampling, reverse hits on rectangles and solar-disk
  contributions use the same inclusive limit. Old snapshots with no
  per-light data must be recaptured. The diagnostic light_depth_probe.py
  relaxes point and area limits separately on an unsaved CPU crop.
- For BUMP-only Principled graphs with the masking correction enabled,
  height_fields.py recognizes a scalar image product or a nested product
  of a Bump normal and a blue channel. Preserve UV repeats and decode
  color JPEGs before taking derivatives. Two packed 16-bit linear fields
  replace the flat normal tile. The kernel uses the world-space triangle
  metric, an isotropic ray cone and the displaced normal for masking.
  A regular shader Bump uses a one-pixel step. Cycles' implicit bump
  uses a tenth of a pixel and cancels that step in the derivative.
  Project scalar displacement on the input normal. For Normal-to-Value
  in a nested displacement graph, bypass the inner derivative. A tangent
  normal map uses its own triangle basis and a separate displacement
  reference for masking. The compact cone includes near clipping.
  The second height input is resampled. A triangle frame can differ from
  per-corner tangents, especially at seams. True geometric displacement,
  nonuniform UV scales and arbitrary graphs remain outside this subset.
  Run `bump_probe.py` with a background, factory-startup Blender and
  `-- <results.json>` to check the differential widths, focus and tilts
  on 18 one-sample CPU renders.
- Surface height and roughness can carry separate integral repeat rates
  with shared UV reroutes. A recognized sRGB base multiplied by a gray
  data mask with fixed factor uses separate native image grids. Reduce
  byte images to the scene's texture limit, interpolate, then decode sRGB
  and apply the mask in linear space. Only marked bases take this path.
  Older captures require re-export to populate these fields.
- A missing external IES profile with a constant strength on a lamp
  uses the Cycles fallback of 100 times the input strength. The file's
  absence participates in the snapshot dependency check. `ies_probe.py`
  measures the fallback on two intensities with headless CPU Cycles.
  Existing and embedded profiles still lack their angular distribution.
- For a freshly captured non-tree scene with ordinary world portals and
  camera/glossy-only glazing, the production runner selects
  `NB_STILL_GLOBAL_LIGHTS=portal-diffuse`. Finite sky cards have a separate
  path. An explicit environment override always wins. Use distinct run
  directories for these 1080-line raw controls.
  - `auto` retains the previous light selector.
  - `portal` uses equal eligible openings, a 50% environment component
    and the non-tree lamp/mesh split. PDFs include overlapping portals.
  - `portal-mis` uses this reference partition for environment MIS while
    drawing the sky with probability 1/3 and favoring larger projected
    openings. The throughput denominator is the actual sampling PDF.
  - `portal-diffuse` retains the reference partition on non-diffuse
    escapes. Diffuse rays see the same exterior panes as shadow rays,
    so they use the actual proposal for MIS as well. At a light sample,
    average the two complementary MIS weights using the conditional
    probability of sampling the diffuse label for that direction.
    For a diffuse probability d and escape weights b and g, the shadow
    weight is d(1−b) + (1−d)(1−g). This preserves the sum of weights even
    for mixed closures. It does not make sample clamping linear or infer
    the emitter distribution of arbitrary world shaders.

- Constant Diffuse + empty Mix Shader preserves closure weight in either
  socket order. A grayscale geometry attribute may pass through Gamma
  before Overlay. This uses gamma-corrected vertex values, so a gradient
  across a triangle is approximate.
- Isotropic Beckmann Glossy uses its own NDF and Smith term. At grazing
  angles the sampling proposal switches to visible GGX and both directions
  use its PDF. Constant mixed gloss and anisotropy still have limitations.
- A static pair of compatible Principled dielectrics may combine a textured
  base with a Fresnel-driven second layer and either sheen or clearcoat.
  Recognized BOX images now sample all contributing faces at the actual
  hit. The object-space normal determines the blend. Instances reuse
  image tiles and keep their own transforms. A normal map still uses
  triangle tangents, so mirrored seams and per-corner tangents can differ.
- A single-material mesh can use the scalar geometric part of BOTH
  displacement with a static grayscale BOX input. Move each evaluated
  vertex once along its original normal before expanding corners. This
  keeps the same tessellation and smooth normals. Residual shader bump
  on that displacement and adaptive subdivision are still missing.
- In supported static UV graphs, store height and roughness as data.
  Interpolate two repeated neutral images at their respective scales
  before combining them and applying color and roughness transfer tables.
  A separately supported cutout uses associated alpha for filtering.
  Only fold a vertex color when all uses prove that it is constant.
- Regenerate snapshots to capture the source transparent bounce limit.
  A surface hidden from the current ray can be skipped without consuming
  a shader transparency event. Old scenes keep their previous defaults.
- On a small planar mesh with an object gradient and procedural bump,
  the two broad faces after Solidify can have different noise values.
  For suitable static graphs, keep the original texture space and each
  evaluated layer's actual local Z. Bake unlit color, scalar height and
  roughness separately per layer, retaining signed height differences.
  Verify the original XY positions in every evaluated layer before
  splitting a range. The edge faces keep the original material. Curved
  sheets, general deformations and time-dependent fields are outside
  this mapping.
- Facing ramps use 257 linear samples in the incoming cosine. A recognized
  glass group with achromatic shadow tint includes its diffuse/shadow
  bypass and curve-driven GGX reflection. Capture collapses a complete
  duplicate, opaque-alpha, full-transmission block only if its material
  variant and every world-space corner byte match. This preserves thin
  gaps, opposite winding and different UVs. It does not handle partial
  coplanar overlaps or volumetric absorption. To count repeated hits on
  the same point in all samples, run `python3 bench/production/trace_paths.py
  <snapshot> <logs> --interface "Glass Kitchen"` on a clean trace directory.
  The counter distinguishes a repeated hit from an alternating A-B-A loop.
- Production ribbons use Catmull–Rom segments with duplicated endpoint
  control points. The acceleration structure, intersection radius, center
  and tangent use the same basis. Set NB_PRODUCTION_SPLINE=0 for the linear
  control. The general prepared API still defaults to linear strands.

### Known multi-panel regression

The four R5 ports apply in order. The Metal dispatch compatibility changes
in the fourth commit are required for this branch. Run the final revision
through the physics audit with the native probe. Check the 45 common,
six needle, nine mean and nine spatial results separately. The optional
16,384-sample portal diagnostic leaves the original 512-sample entries
intact. Run `physics_many` to check the selection probabilities, rectangle
density and complementary MIS weights. Test the terminal fog emitter with
independent processes so transport flags cannot leak between presets.

For f02, use the audit branch's `panel_replay.py` with the signed-off
draw hash, the original inputs and three seeds. Check both product and
unclamped results, including the per-seed excess NRMSE ceiling of 0.005.
Score new local Cycles captures separately with the same frozen job plan.
Report this as a known regression only. An independent holdout and the
production quality gates are still needed for a speed claim.

### Round 25 · R6 transport and regional controls

Use the five ports from `audit/port-r6-production-scenes` in order
(`9eb4070`, `07e9ebc`, `b419b73`, `bd5972f`, `bd9fb7c`). Replay using
the native R6 probe from `explore/physics-audit` at `8f882a9`, once
per profile. Preserve the original 512-sample spatial scores when
reporting the separate 16,384-sample paired portal diagnostic.

The R6 product defaults use reciprocal scattering, no indirect clamp,
no glossy filter and a glossy limit of eight. Prepared production shots
still supply the captured scene controls. Check the effective numbers
for both renderers. The production `physical` comparison keeps the direct
clamp. For a fully unclamped pair also set the direct clamp to zero in
both inputs. Keep the per-lobe and Fast GI settings identical in each
pair. Previous throughput measurements do not apply to this transport.

Regenerate captures for the following changes.

- On BOX-mapped meshes without a UV layer the image lookup still uses
  the object projection. The normal-map tangent uses a separate spherical
  coordinate with the seam unwrapped per triangle. Smooth per-corner
  tangents can still differ.
- For a recognized Diffuse graph sharing color and bump, preserve two
  repeated byte images and a separate modulation chart. Evaluate the
  original texture scales before mixing. The color branch can adjust
  saturation while height uses the undisturbed product.
- Curve randomness uses the strand index. Root-to-tip shading uses
  cumulative control-polygon length, interpolated within the hit segment.

For the room diagnostic use two independent raw probes per engine.
Measure signed differences of linear RGB means over the same primary
material mask. A 0/1/full total-depth sweep estimates the accumulated
change after each limit, including any change to sampling at the terminal
hit. `--diffuse 0` only changes the diffuse limit. To isolate analytic
lights keep emissive geometry, world and portal rectangles fixed.

For finite point-light depth, run the prepared-textures Metal regression
through the shared guard. A nonbinding finite limit must preserve the
round emitter's hit and direct-sampling MIS at the same seed. A binding
limit must still exclude the light. Check explicit zero total depth with
the same fixture. The mirror proposal requires an eligible opaque plane,
a visible area emitter and unclamped transport.
