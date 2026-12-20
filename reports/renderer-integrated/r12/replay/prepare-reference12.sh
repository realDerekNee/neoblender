#!/bin/zsh
set -eu
w=.integrate/r1-r12
p=$w/.audit
d=../../neoblender-renderer
o=$d/integrated/r12
mkdir -p "$p/sharp/renderer-caustics"
git archive 23e3a59 bench/physics | tar -xf - -C "$w"
../.nb-venv/bin/python3 - "$w" "$d" <<'PY'
import zipfile,sys
from pathlib import Path
dest,d=map(Path,sys.argv[1:])
with zipfile.ZipFile(d/'physics-audit/r1/evidence.zip') as z:
    for n in (233,9941):z.extract(f'.audit/cornell-{n}.f32',dest)
    for n in (17431,69061,91387):z.extract(f'.audit/sharp/renderer-caustics/port60_{n}.f32',dest)
PY
cp -c .integrate/r7-r12/.audit/integrated12 "$p/candidate"
cp .integrate/r7-r12/.audit/integrated12.sha "$p/candidate.sha"
cmp "$o/revision.txt" "$p/candidate.sha" || test "$(cat "$o/revision.txt")" = "$(cat "$p/candidate.sha")"
shasum -a256 "$p/candidate" >"$o/reference-probe.sha256"
