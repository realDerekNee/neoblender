#!/bin/zsh
set -euo pipefail
r=../../neoblender-renderer/integrated/r15
w=.integrate/rr15
p=$r/qa-crop
test "$(git branch --show-current)" = explore/renderer-integrated
rev=$(cat "$r/revision.txt")
test "$rev" = "$(git rev-parse 730e21b4)"
tree="$w/qa-crop"
test "$(df -k . |awk 'END{print $4}')" -gt 1350000
if [[ ! -d "$tree" ]]; then
    mkdir "$tree"
    git archive "$rev" Cargo.toml Cargo.lock crates bench interop neoblender_bridge blender_bridge examples profiles README.md README.zh-CN.md SKILL.md llms.txt docs grammar | tar -x -C "$tree"
    git apply --directory="$tree" "$r/window/intrinsic-energy.patch"
fi
cmp "$tree/crates/neoblender-render/src/pathtracer.rs" "$w/crop-cpu/crates/neoblender-render/src/pathtracer.rs"
diff -qr -x target crates "$tree/crates" |grep -v -E '(neoblender-render/src/pathtracer.rs differ$|__pycache__|\.pyc$)' > "$p/other-sources.log" || :
test ! -s "$p/other-sources.log"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR="$PWD/$w/motion-r1/target"
cargo test --manifest-path "$tree/Cargo.toml" --release --workspace --features neoblender-render/huge-scenes,neoblender-render/bench-linear --locked --offline --no-fail-fast -j3 --no-run --message-format=json > "$w/qa-crop-binaries.jsonl"
../.nb-venv/bin/python3 -B - "$w/qa-crop-binaries.jsonl" "$p" <<'PY'
import sys,json,hashlib
from pathlib import Path
r=Path(sys.argv[2])
files=[]
for line in Path(sys.argv[1]).read_text().splitlines():
    b=json.loads(line)
    if b.get('executable') and b.get('profile',{}).get('test'):
        files.append(b['executable'])
assert any('neoblender_render-' in f for f in files)
with (r/'qa.sha256').open('w') as output:
    for name in sorted(files)+[str(r.parent/'window/intrinsic-energy.patch'),'.integrate/rr15/qa-crop/crates/neoblender-render/src/pathtracer.rs']:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,sep='  ',file=output)
PY
