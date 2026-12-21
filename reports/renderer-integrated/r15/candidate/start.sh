#!/bin/zsh
set -eu
rr=../../neoblender-renderer/integrated/r15
p=$rr/candidate
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" = inside ]];then
    test "$(cat ../../.gpu-bench.lock)" = "$PPID"
    echo "$(date +%s) TAKE candidate $PPID" | tee -a "$p/queue.log"
    trap 'echo "$(date +%s) END candidate $PPID" >> "$p/queue.log"' EXIT
    export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797837300 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    ../.nb-venv/bin/python3 "$p/run.py"
    exit 0
fi
test "$#" = 0
test ! -e "$p/queue.log"
test "$(git branch --show-current)" = explore/renderer-integrated
(( $(date +%s)+275 < 1797837300 ))
setopt noclobber
echo "$(date +%s) REQUEST candidate" > "$p/queue.log"
rc=0
../../neoblender-renderer/tools/gpu-lock.sh --run /bin/zsh "$p/start.sh" inside > "$p/batch-candidate.log" 2>&1 &
client=$!
while kill -0 "$client" 2>/dev/null;do sleep 2;done
wait "$client" || rc=$?
echo "$(date +%s) RETURN candidate $rc" >> "$p/queue.log"
tail -8 "$p/batch-candidate.log" | cut -c1-180
exit "$rc"
