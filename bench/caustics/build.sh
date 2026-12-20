#!/bin/bash
# Run from the checkout root. Only modify the local ignored target directory.
set -euo pipefail
src=target/caustics-studio
work=target/caustics
render=crates/neoblender-render
mkdir -p "$src" "$work/base"
build() {
    cargo build --offline --release --manifest-path "$src/Cargo.toml" \
        --target-dir target/caustics-build -p neoblender-render --example "$1"
    cp "target/caustics-build/release/examples/$1" "$2/"
}
# Freeze the Studio DSL and color transform used to produce the original reference.
overlay() {
    git archive 17f802c Cargo.toml Cargo.lock crates | tar -x -C "$src"
    if [[ $# == 0 ]]; then
        cp -R "$render/src/." "$src/$render/src/"
    else
        git archive "$1" "$render/src" | tar -x -C "$src"
    fi
    if [[ -f "$src/$render/src/pathtracer/transport.rs" && $# == 0 ]]; then
        # Keep Studio's full scene IR and add only R7's optional transport.
        git diff 6f04cc8f f9fafb16 -- crates/neoblender-ir/src/scene.rs > "$work/transport.patch"
        git apply --directory="$src" "$work/transport.patch"
    fi
    git show "17f802c:$render/src/tonemap.rs" > "$src/$render/src/tonemap.rs"
    git diff 2665ccf "$@" -- "$render/src/pathtracer.rs" > "$work/path.patch"
    git show "17f802c:$render/src/pathtracer.rs" > "$src/$render/src/pathtracer.rs"
    git apply --directory="$src" "$work/path.patch"
}
if [[ ! -x "$work/base/gpu_bench" ]]; then
    overlay f55be81
    build gpu_bench "$work/base"
fi
# Label an isolated still build without touching any archived comparator.
if [[ -n "${GLASS_BUILD:-}" ]]; then
    [[ "$GLASS_BUILD" =~ ^r[4567][a-zA-Z0-9_]+$ ]]
    mkdir "$work/$GLASS_BUILD"
    overlay
    cp "$render/examples/gpu_bench.rs" "$src/$render/examples/"
    build gpu_bench "$work/$GLASS_BUILD"
    exit 0
fi
# Reproduce the initial adaptive pilot, before the reflected-glass guard.
if [[ ! -x "$work/pilot/gpu_bench" ]]; then
    mkdir -p "$work/pilot"
    overlay 7315c4e
    build gpu_bench "$work/pilot"
fi
# The reference implementation for the second campaign. The original
# "sharp" archive remains preferred if present. On fresh checkouts use
# the frozen renderer with NB_RENDER_CORE=0 and NB_CAUSTICS_SHARP=1.
if [[ ! -x "$work/fdc/gpu_bench" ]]; then
    mkdir -p "$work/fdc"
    overlay fdc556b
    build gpu_bench "$work/fdc"
fi
overlay
build gpu_bench "$work"
cp bench/caustics/crop.rs "$src/$render/examples/core_bench.rs"
build core_bench "$work"
cargo build --offline --release -p neoblender-cli --bin neoblender
