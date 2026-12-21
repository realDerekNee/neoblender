#!/bin/zsh
set -eu
p=$PWD/../.nb-venv/bin/python3
z="$PWD/../../neoblender-renderer/integrated/r14/final2"
test "$(git rev-parse HEAD)" = "$(cat "$z/revision.txt")"
test -f "$z/ready"
t="$PWD/.integrate/cpureplay15r16"
test ! -e "$t"
mkdir -p "$t"/{frozen,new,target/vol2/hero/forward}
cp -c target/int11-vol5/forward.rays "$t/frozen/"
cp -c bench/volume/v3/flask.nb "$t/target/vol2/hero/forward/forward.nb"
export NB_EVENT_SCENE="$PWD/bench/volume/v3/flask.nb" RAYON_NUM_THREADS=3 NB_DUMP_AOV="$t/new/forward" BENCH_DEVICE=cpu NEOBLENDER_DAEMON=0
render="/Users/dereknee/Documents/flowith/.worktrees/nb-integrated-r4/.integrate/rc15/build/release/deps/neoblender_render-539e8d8e4209f068"
test -f "$render"
( cd "$t"
  NB_EVENT_FOLDER="$t/frozen" "$render" consume_forward_rays --ignored --test-threads=1 --nocapture
  "$render" forward_boundaries --ignored --test-threads=1 --nocapture
  NB_EVENT_FOLDER="$t/new" "$render" consume_forward_rays --ignored --test-threads=1 --nocapture
  NB_DUMP_AOV="$t/new/clear" "$render" infinite_render_probe --ignored --test-threads=1 --nocapture
) > "$z/cpu-pre.log" 2>&1
"$p" - "$t" >>"$z/cpu-pre.log" <<'PY'
from pathlib import Path
import numpy as np,sys
t=Path(sys.argv[1])
for mode in ['frozen','new']:
    r=np.fromfile(t/mode/'forward.rays','<f4').reshape(-1,24)
    data=np.fromfile(t/mode/'forward.new','<f4').reshape(-1,3)
    assert 0<len(r)==len(data) and np.isfinite(data).all()
    print(mode,len(data),'replayed, finite RGB')
PY
NB_CYCLES_BSDF=1 NB_PHYSICS_REFERENCE=1 "$render" cycles_directional_bsdf --ignored --nocapture > "$z/directional.log" 2>&1
unset NB_EVENT_SCENE NB_DUMP_AOV BENCH_DEVICE
zsh .integrate/rc15/branch-window13.sh
"$p" .integrate/rc15/aux-tests13.py offline
zsh .integrate/volume9-test12.sh > "$z/python-volume9-recheck.log" 2>&1
tail -4 "$z/python-volume9-recheck.log"
