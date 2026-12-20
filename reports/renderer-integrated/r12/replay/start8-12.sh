#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r12
z=$o/post-r8
py=../.nb-venv/bin/python3
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
test "$(git rev-parse HEAD)" = "$(cat "$z/revision.txt")"
test -e "$z/ready"
test ! -e "$z/metal.log"
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT="$(cat "$z/stop.txt")" NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "$(date) TAKE r8 $PPID" |tee -a "$o/queue.log"
trap 'echo "$(date) END r8 $PPID" >>"$o/queue.log"' EXIT
if (( $(date +%s) + 52 >= INTEGRATED_STOP_AT ));then exit 74;fi
shasum -a256 -c "$z/native.sha256"
"$py" .integrate/precheck12.py
"$py" .integrate/r8gate12.py metal > "$z/metal.log" 2>&1 || { tail -11 "$z/metal.log";exit 1; }
tail -4 "$z/metal.log"
if (( $(date +%s) + 22 < INTEGRATED_STOP_AT ));then
  "$py" .integrate/qa8-12.py 250
fi

if (( $(date +%s) + 36 < INTEGRATED_STOP_AT ));then
  "$py" .integrate/readme12.py 314
fi
