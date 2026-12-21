#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r15/final
label=$1
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
echo "$(date +%s) TAKE $label $PPID" | tee -a "$o/queue.log"
trap 'echo "$(date +%s) END $label $PPID" >>"$o/queue.log"' EXIT
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797837300 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
../.nb-venv/bin/python3 .integrate/rr15/delivery13.py "$label"
