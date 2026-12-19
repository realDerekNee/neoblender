#!/bin/bash
# Run from the core worktree. No checkout, network access or edits to Studio.
set -euo pipefail
out=${1:-../../neoblender-renderer/core}
snapshot=${2:-HEAD}
case "${3:-bands}" in
    bands|packed|focus|diag|prev|final|guarded|verify|finalcheck|v16) name="${3:-bands}" ;;
    no_nee|replay|windows|v15) name="$3" ;;
    *) echo "unknown binary name" >&2; exit 1 ;;
esac
t=target/single
mkdir -p "$t/scenes" "$t/$name"
for scene in phone_dark perfume_glass speaker_light; do
    cp "$out/../round1/scenes/$scene.nb" "$t/scenes/"
done
grep -E 'scenes/(phone_dark|perfume_glass|speaker_light)\.nb$' "$out/round10/scenes.sha256" | (cd "$t" && shasum -a 256 -c -)
src="$t/source-$name"
if [[ -e $src ]]; then
    echo "$src already exists, choose a fresh target" >&2
    exit 1
fi
mkdir "$src"
git archive 17f802c Cargo.toml Cargo.lock crates | tar -x -C "$src"
for file in metal_pt.metal metal_pt.rs metal_still.rs lightmix.rs; do
    file=crates/neoblender-render/src/$file
    git show "$snapshot:$file" > "$src/$file"
done
case "$name" in
    v16|finalcheck)
        git diff 2665ccf "$snapshot" -- crates/neoblender-render/src/pathtracer.rs crates/neoblender-render/src/oidn.rs \
            | git apply --directory="$src" -
        ;;
    replay|windows) python3 bench/core/replay_probe.py "$src" ;;
    v15) python3 bench/core/aux_probe.py "$src" ;;
    no_nee) python3 bench/core/nee_probe.py "$src" ;;
esac
cargo build --release --offline --manifest-path "$src/Cargo.toml" --target-dir "$t/build" \
    -p neoblender-render --example gpu_bench
cp "$t/build/release/examples/gpu_bench" "$t/$name/"
