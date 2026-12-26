#!/bin/bash
# PR 72 candidate only. Use a disposable detached worktree.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ ${1:-} != --monitored ]]; then
    : "${RUNNER_TEMP:?set an empty, private directory with a detached trees/candidate checkout}"
    test ! -e "$RUNNER_TEMP/metal-pair"
    test -z "$(git -C "$RUNNER_TEMP/trees/candidate" status --short)"
    ! git -C "$RUNNER_TEMP/trees/candidate" symbolic-ref -q HEAD || exit 1
    cd "$RUNNER_TEMP"
    export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=6
    export GITHUB_RUN_ID=studio-large-$(git -C trees/candidate rev-parse --short HEAD) GITHUB_RUN_ATTEMPT=1
    exec python3 "$here/space.py" bash "$here/build.sh" --monitored
fi
mkdir -p .github/scripts
cp "$here/review-metal.m" .github/scripts/
pair="$RUNNER_TEMP/metal-pair"
mkdir -p "$pair"
export MACOSX_DEPLOYMENT_TARGET=14.0
if [[ -d /Applications/Xcode_16.4.app ]]; then
    export DEVELOPER_DIR=/Applications/Xcode_16.4.app/Contents/Developer
fi
if ! xcrun --no-cache -sdk macosx metal --version; then
    unset DEVELOPER_DIR
    exit 1
fi
test "$(uname -m)" = arm64
xcrun -sdk macosx clang -std=gnu11 -O2 -fobjc-arc -fblocks -c .github/scripts/review-metal.m -o "$RUNNER_TEMP/guard.o"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS="-C link-arg=$RUNNER_TEMP/guard.o -C link-arg=-framework -C link-arg=Metal -C link-arg=-framework -C link-arg=Foundation"
args=(--release --locked --target aarch64-apple-darwin -p neoblender-cli -p neoblender-render
      --features neoblender-render/huge-scenes,neoblender-render/bench-linear
      --bin neoblender --example gpu_bench --example instanced --example production)
{
    echo "$GITHUB_RUN_ID $GITHUB_RUN_ATTEMPT"
    rustc -Vv
    xcodebuild -version
    xcrun --no-cache -sdk macosx metal --version
    xcrun -sdk macosx --show-sdk-version
    echo "MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET"
    echo "cargo build ${args[*]}"
    shasum -a 256 .github/scripts/review-metal.m
} | tee "$pair/toolchain.txt"
for side in candidate; do
    cd "$RUNNER_TEMP/trees/$side"
    out="$pair/$side"
    mkdir -p "$out/shaders"
    git rev-parse HEAD > "$out/revision"
    if [[ "$side" == candidate ]]; then
        export NB_STILL_BUILD_KEY="$(shasum -a 256 "$pair/toolchain.txt" | cut -d' ' -f1)"
        cp crates/neoblender-render/src/metal_pt/still.defines "$out/shaders/"
    else
        unset NB_STILL_BUILD_KEY
    fi
    # The Studio skips the whole scene on an incomplete shutter. Apply the same
    # no-retry guard in both disposable checkouts and include the exact patch.
    python3 - <<'PYTHON'
from pathlib import Path
p = Path("crates/neoblender-render/src/metal_pt.rs")
src = p.read_text()
match = 'Err(TraceFailure::Incomplete(e)) if attempt == 0 => {'
assert src.count(match) == 1
p.write_text(src.replace(match, match.replace("if attempt == 0", 'if attempt == 0 && std::env::var_os("NB_BENCH_STOP_ON_RESET").is_none()')))
PYTHON
    git diff > "$out/no-retry.patch"
    messages="$RUNNER_TEMP/$side-cargo.jsonl"
    cargo build "${args[@]}" --message-format=json-render-diagnostics > "$messages"
    dir=target/aarch64-apple-darwin/release
    cp "$dir/neoblender" "$dir/examples/"{instanced,production,gpu_bench} "$out/"
    # Use Cargo's actual OUT_DIR, including on runners with a separate build directory.
    shader_dir=$(python3 - "$messages" <<'PYTHON'
from pathlib import Path
import json, sys
with open(sys.argv[1]) as f:
    reports = [json.loads(row) for row in f]
paths = {Path(r["out_dir"]) for r in reports if r["reason"] == "build-script-executed"}
matches = [p for p in paths if (p / "metal_pt.metallib").is_file()]
assert len(matches) == 1, f"Expected one Metal output, got {matches} from {paths}"
print(matches[0])
PYTHON
)
    echo "$side shaders: $shader_dir"
    for file in "$shader_dir"/*.metallib; do
        test "$(head -c 4 "$file")" = MTLB
        cp "$file" "$out/shaders/"
    done
    test -s "$out/shaders/metal_pt.metallib"
    test -s "$out/shaders/metal_post.metallib"
    sh bench/first_frame/build_mesh.sh
    sh bench/huge/build_planes.sh
    cp target/release/libnb{mesh,planes}.dylib "$out/"
    file "$out/neoblender"
done
cd "$pair"
find candidate -type f | LC_ALL=C sort | xargs shasum -a 256 > SHA256SUMS
shasum -a 256 toolchain.txt >> SHA256SUMS
cat SHA256SUMS
COPYFILE_DISABLE=1 tar -czf "$RUNNER_TEMP/metal-pair.tar.gz" candidate toolchain.txt SHA256SUMS
shasum -a 256 "$RUNNER_TEMP/metal-pair.tar.gz"
