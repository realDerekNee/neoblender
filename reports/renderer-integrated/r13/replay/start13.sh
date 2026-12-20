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
"$py" .integrate/lane13.py "$label"

# Run short non-scoring checks only AFTER acquisition of this scene has finished.
# The outer script exits immediately on a discarded or failed scene.
if [[ "$label" = perfume || "$label" = speaker || "$label" = monster || "$label" = classroom || "$label" = water || "$label" = volume || "$label" = spring || "$label" = junk ]];then
    if (( $(date +%s)-$(stat -f %m ../../.gpu-bench.lock)<225 ));then
        "$py" .integrate/qa13.py 303
    fi
fi
