#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r13
py=../.nb-venv/bin/python3
label=$1
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
echo "$(date) TAKE $label $PPID" |tee -a "$o/queue.log"
trap 'echo "$(date) END $label $PPID" >>"$o/queue.log"' EXIT
test "$(git branch --show-current)" = explore/renderer-integrated
test "$(cat "$o/revision.txt")" = d4b69a442f04b012b2b04eb5f411d219305547f7
shasum -a256 -c "$o/bench.sha256"
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT="$(cat "$o/stop.txt")" NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if (( $(date +%s)+35>=INTEGRATED_STOP_AT ));then exit 74;fi
[[ "$label" = direction || "$label" = glasslook ]]
shasum -a256 -c "$o/directional/candidate.sha256"
shasum -a256 -c "$o/study.sha256"
"$py" .integrate/study13.py "$label"
if [[ -f "$o/directional/probe.sha256" && ! -e "$o/directional/gate/metal.log" && $(( $(date +%s)-$(stat -f %m ../../.gpu-bench.lock) )) -lt 235 ]];then
  shasum -a256 -c "$o/directional/probe.sha256"
  "$py" .integrate/dir_gate13.py metal > "$o/directional/gate/metal.log" 2>&1
fi
