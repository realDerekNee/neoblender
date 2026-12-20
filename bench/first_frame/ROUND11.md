# R11 · Uncached first PNGs and film fidelity

Use the hosts, assets, pinned instanced renderer and matching Blender Python
environment in [ROUND10.md](ROUND10.md). Run each GPU job behind the shared
FIFO and end the group at the first Metal fault. The measured group accepts
only serial commands. Disabled schedules remain disabled. The new shader
changes the archive key, so build a separate extended pack for each revision.
Keep compilation outside the new-file interval. Both engines have an empty
Blender process ready when the name of the file is received.

## First-open comparison

Use two clean worktrees. The A executable and scripts come from 7292623a,
including its Sponza guard. Use the regular first_open command for each build,
without the historical baseline flag. Pass a fresh destination for every
request. Example inside a lease, from either checkout:

```sh
python3 bench/first_frame/first_open.py bistro "$pairs/1/B/bistro" --pack "$pack"
python3 bench/first_frame/first_open.py junk-shop "$pairs/1/B/junk-shop" --backend "$backend" --pillow "$pillow"
python3 bench/first_frame/new_scene.py bistro cycles "$controls/1/bistro" --height 360
```

Run three pairs per scene, alternating AB, BA and AB. Controls are unmodified
Cycles at 4 samples per pixel, denoised. Use two independent 512-sample
reference images without denoising. The controls JSON maps each project name
to a list of directories, each containing cycles.json and cycles.png.
The first directory must also contain both refA and refB as JSON and PNG.
Supply all matched controls. Each metric uses the strongest control for that
reference. Recompute the full six-project result on CPU:

```sh
python3 bench/first_frame/compare_tier.py "$pairs" "$controls.json" > "$report"
python3 -m unittest discover -s bench/first_frame -p 'test_*.py'
cargo test --locked --release -p neoblender-render --example production film::tests
cargo test --locked --release -p neoblender-render --lib metal_pt::emitter_tree::tests
```

A speed result needs both the scene median and the median paired delta to
hold. All B frames must clear both references, including the separate full
texture pass where present. Each median metric must also hold against A.
Publish failed cases. The same-seed exact-pixel edit check compares incremental
and full exports **on the same release**. That is separate from measuring
intentional changes to preview shading and reconstruction across releases.

## Isolated film fix for integration and audit

On a clean checkout of the integrated renderer at 1458ecdc or 343a96af:

```sh
git fetch --no-tags origin refs/heads/explore/first-frame
git show e8c77394:bench/first_frame/ports/integrated-film.patch | git apply --check &&
git show e8c77394:bench/first_frame/ports/integrated-film.patch | git apply --index &&
cargo test --locked --release -p neoblender-render --features bench-linear --example production film::tests
```

Recapture Blender snapshots. Old captures lack cycles.film_exposure and
default to a gain of one. Apply film exposure once to linear RGB, leave
guides and raw transport untouched, and use view EV separately for display.
The portable patch covers the integrated linear export and excludes sampling,
texture and scheduling changes. An audit checkout without the production
adapter can validate the patch on an isolated integrated snapshot.
