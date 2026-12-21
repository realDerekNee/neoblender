#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r14/final2/final
label=$1
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
echo "$(date +%s) TAKE $label $PPID" | tee -a "$o/queue.log"
trap 'echo "$(date +%s) END $label $PPID" >>"$o/queue.log"' EXIT
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797822960 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
../.nb-venv/bin/python3 .integrate/rc15/delivery13.py "$label"
