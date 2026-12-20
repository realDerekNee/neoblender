#!/bin/bash
# Run from the core worktree. No checkout, network access or edits to Studio.
set -euo pipefail
out=${1:-../../neoblender-renderer/core}
snapshot=${2:-HEAD}
case "${3:-bands}" in
    bands|packed|focus|diag|prev|final|guarded|verify|finalcheck|v16|v17|v18|v19|split|v20|v22|v23|v24|v25|v26|v27|v28|v29|v31|v34|v36|v37|v38|v39|v40|v41|v45|v46|v47|v48|v50|v51|v52|v53|v54|v55|v56|v57|v6[6-9]|v7[0-9]|v[89][0-9]|v1[0-9][0-9]|encoders) name="${3:-bands}" ;;
    no_nee|replay|windows|v15|raycheck) name="$3" ;;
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
if [[ $name =~ ^v(7[4-9]|[89][0-9]|1[0-9][0-9])$ ]]; then
    # Preserve the Studio shot and camera definitions from round 68.
    # R7 adds an optional integrator description to the IR and uses it in
    # both CPU and Metal. Keep Studio's material presets and loader intact.
    if git cat-file -e "$snapshot:crates/neoblender-render/src/pathtracer/transport.rs" 2>/dev/null; then
        git diff 2665ccf "$snapshot" -- crates/neoblender-ir/src/scene.rs | git apply --directory="$src" -
    fi
    for file in clear_sphere.rs look.rs envmap.rs microfacet.rs metal_nn.rs metal_nn.metal pathtracer/transport.rs pathtracer/coat.rs pathtracer/conductor.rs pathtracer/glass_flux.rs; do
        file=crates/neoblender-render/src/$file
        if git cat-file -e "$snapshot:$file" 2>/dev/null; then
            mkdir -p "$src/$(dirname "$file")"
            git show "$snapshot:$file" > "$src/$file"
        fi
    done
fi
if git cat-file -e "$snapshot:crates/neoblender-render/src/still_band.rs" 2>/dev/null; then
    git show "$snapshot:crates/neoblender-render/src/still_band.rs" > "$src/crates/neoblender-render/src/still_band.rs"
fi
case "$name" in
    v16|finalcheck|v17|v18|v19|split|v20|v22|v23|v24|v25|v26|v27|v28|v29|v31|v34|v36|v37|v38|v39|v40|v41|v45|v46|v47|v48|v50|v51|v52|v53|v54|v55|v56|v57|v6[6-9]|v7[0-9]|v[89][0-9]|v1[0-9][0-9]|encoders)
        git diff 2665ccf "$snapshot" -- crates/neoblender-render/src/pathtracer.rs crates/neoblender-render/src/oidn.rs \
            | git apply --directory="$src" -
        if [[ $name == v54 || $name == v55 || $name == v56 || $name == v57 || $name == v6[6-9] || $name == v7[0-9] || $name == v[89][0-9] || $name == v1[0-9][0-9] ]]; then python3 bench/core/product_capture.py "$src"; fi
        if [[ $name == v67 ]]; then python3 bench/core/trace_probe.py "$src"; fi
        if [[ $name == v66 ]]; then python3 bench/core/limit_probe.py "$src"; fi
        if [[ $name == v18 ]]; then python3 bench/core/filter_probe.py "$src"; python3 bench/core/flat_probe.py "$src"; fi
        if [[ $name == v26 ]]; then python3 bench/core/shade_probe.py "$src"; fi
        if [[ $name == v50 || $name == v52 ]]; then python3 bench/core/sobol_probe.py "$src"; fi
        if [[ $name == v37 ]]; then python3 bench/core/filter_probe.py "$src"; fi
        if [[ $name == v17 ]]; then python3 bench/core/filter_probe.py "$src"; fi
        ;;
    raycheck) python3 bench/core/replay_probe.py "$src"; python3 bench/core/raycheck_probe.py "$src" ;;
    replay|windows) python3 bench/core/replay_probe.py "$src" ;;
    v15) python3 bench/core/aux_probe.py "$src" ;;
    no_nee) python3 bench/core/nee_probe.py "$src" ;;
esac
cargo build --release --offline --manifest-path "$src/Cargo.toml" --target-dir "$t/build" \
    -p neoblender-render --example gpu_bench
cp "$t/build/release/examples/gpu_bench" "$t/$name/"
