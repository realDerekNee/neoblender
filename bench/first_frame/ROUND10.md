# R10 · Uncached, serial first opens

Start in the checkout root on the M4 Pro with Blender 5.3. The ordinary
backend needs a release build of `production` and the two native helpers.
The benchmark Python needs NumPy and Pillow. The Zstandard input reader uses
libzstd. The existing production inputs remain in `target/scenes`. Link
`{spring,junk-shop,bistro,sponza}.blend` there, keeping the source directories
intact. Symlinks are resolved before passing paths to the hosts.

```sh
sh bench/first_frame/build_mesh.sh
cargo build --release --locked -p neoblender-render --example production
python3 -m unittest discover -s bench/first_frame
```

Build the instanced dependency separately. This preserves its native geometry,
hair, material evaluation, archive key and Metal kernel as a single pinned unit.
The reference branch is `explore/huge-scenes`. The first-frame checkout has
no merge dependency on that branch.

```sh
rev=0916b59356a41fce6c7fce14ab329a9307397cfb
backend="$PWD/target/.r10-instances"
mkdir -p "$backend"
git archive "$rev" Cargo.toml Cargo.lock crates bench/huge bench/production bench/first_frame interop profiles | tar -xf - -C "$backend"
git rev-parse "$rev" > "$backend/revision.txt"
(
  cd "$backend"
  sh bench/first_frame/build_mesh.sh
  sh bench/huge/build_planes.sh
  cargo build --release --locked -p neoblender-render --example instanced
)
```

Use a compatible Pillow wheel for Blender's embedded Python, installed
locally into `$pillow`. On the shared machine, run all Metal commands,
including archive construction, through the FIFO. Keep each group under
five minutes and leave at least 35 s between groups. Stop on the first device
error. Never use concurrent bands in this comparison.

```sh
queue=../../neoblender-renderer/tools/gpu-lock.sh
pack="$PWD/target/.r10-pack"
"$queue" --run python3 bench/first_frame/pack.py "$pack" --extended
```

The extended pack installs eight texture specializations. The fresh device
initializes the two basic PSOs without inspecting a project. Offline validation
rejects any pipeline miss. The instance backend uses its own device archive
under `$backend/target/first-frame-archives`. Populate it once using a
separate untimed request under the lock before collecting pairs. Each
measurement requires a new destination. Example commands inside a lease follow.

```sh
python3 bench/first_frame/first_open.py classroom target/pairs/1/B/classroom --pack "$pack"
python3 bench/first_frame/first_open.py spring target/pairs/1/B/spring --backend "$backend" --pillow "$pillow"
python3 bench/first_frame/new_scene.py spring cycles target/controls/1/spring
```

The third Sponza B preview at `d814f1bc` contained a wide strip of missing
geometry. That six-scene run failed. Keep it in the evidence, even if the
full refinement looks fine. The preset now uses bounded bands for Sponza.
The grouped fine schedule is rejected before loading the project. This is
a precaution, not an attribution of cause. Keep new control pairs separate.

Use `--baseline` for A. For the four flat scenes run A from an identical
snapshot with the R9 executable (`b267e2bb`) and the same extended pack.
Both sides include the constant Mix Color emission import fix. The first-open
preset retains the existing two project-specific graph contracts. All new
controls use 12 samples. No output of these experiments is an input to a
later rendering. Optional `--barrier` isolates the first button press on the
two original projects. The resident edit path is independent.

```sh
python3 bench/first_frame/compare_six.py target/pairs --count 3
```

Supply six scenes in each of `{1,2,3}/{A,B}` with reversed order in at least
one repeat per scene. The offline checker reports all results and returns
nonzero for any regression in the two median comparisons, any changed image
or any mismatched input. It does not certify parity with Cycles. Use the
separate 4-spp denoised baseline and two independent 512-spp controls in
`gate.py` for that. Full reports, settings and per-request evidence are
in the workspace under `neoblender-renderer/first-frame/r10/`.
