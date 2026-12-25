#!/usr/bin/env bash
# Build crates/neoblender-wasm for wasm32 and generate npm/pkg/ (JS glue + .wasm).
#   npm/scripts/build-wasm.sh            # profile wasm-release (opt-level s, fat LTO) + wasm-opt -Oz
#   PROFILE=wasm-min npm/scripts/build-wasm.sh   # smallest (opt-level z), ~1.5x slower rendering
#   PROFILE=release npm/scripts/build-wasm.sh   # workspace release profile instead
#   FEATURES=--no-default-features ...   # drop the path tracer
# Needs: rustup target wasm32-unknown-unknown, wasm-bindgen-cli matching the crate's wasm-bindgen
# version (0.2.130), and optionally binaryen's wasm-opt.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$here/.." && pwd)"
profile="${PROFILE:-wasm-release}"
features="${FEATURES:-}"

cd "$root"
# shellcheck disable=SC2086
cargo build --locked -p neoblender-wasm --target wasm32-unknown-unknown --profile "$profile" $features
raw="${CARGO_TARGET_DIR:-$root/target}/wasm32-unknown-unknown/$profile/neoblender_wasm.wasm"

# Leave the previous package available if either generator fails.
staging="$(mktemp -d "$here/.wasm-build.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
# Debug names can add several MB even when wasm-opt is unavailable.
# Leave them in the unoptimized bundle for profiling on request.
set --
if [ "${KEEP_WASM_NAMES:-0}" != "1" ]; then
  set -- --remove-name-section
fi
wasm-bindgen --target web --out-dir "$staging" --out-name neoblender_wasm "$@" "$raw"

wasm="$staging/neoblender_wasm_bg.wasm"
if [ "${NO_WASM_OPT:-0}" != "1" ] && command -v wasm-opt >/dev/null 2>&1; then
  # wasm-bindgen output uses these post-MVP features (enabled by default in Rust's wasm32 target).
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals --enable-reference-types --enable-multivalue \
    -o "$wasm.opt" "$wasm"
  mv "$wasm.opt" "$wasm"
fi

mkdir -p "$here/pkg/docs/licenses/rattle"
cp "$root/THIRD_PARTY_NOTICES.md" "$here/pkg/"
cp "$root/docs/licenses/rattle/"{LICENSE,NOTICE} "$here/pkg/docs/licenses/rattle/"
cp "$root/SKILL.md" "$here/SKILL.md"
for name in neoblender_wasm{.js,.d.ts,_bg.wasm,_bg.wasm.d.ts}; do
  cp "$staging/$name" "$here/pkg/$name"
done

size=$(wc -c < "$wasm" | tr -d ' ')
gz=$(gzip -9 -c "$wasm" | wc -c | tr -d ' ')
echo "neoblender_wasm_bg.wasm: $size bytes raw, $gz bytes gzip -9 (profile=$profile)"
