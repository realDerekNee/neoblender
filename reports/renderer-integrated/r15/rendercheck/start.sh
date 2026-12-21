#!/bin/zsh
set -eu
rr=../../neoblender-renderer/integrated/r15
p=$rr/rendercheck
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" = inside ]];then
    test "$(cat ../../.gpu-bench.lock)" = "$PPID"
    echo "$(date +%s) TAKE rendercheck $PPID" | tee -a "$p/queue.log"
    trap 'echo "$(date +%s) END rendercheck $PPID" >> "$p/queue.log"' EXIT
    export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797837300 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    ../.nb-venv/bin/python3 "$p/run.py"
    exit 0
fi
test "$#" = 0
test ! -e "$p/queue.log"
test "$(git branch --show-current)" = explore/renderer-integrated
(( $(date +%s)+190 < 1797837300 ))
setopt noclobber
echo "$(date +%s) REQUEST rendercheck" > "$p/queue.log"
rc=0
../../neoblender-renderer/tools/gpu-lock.sh --run /bin/zsh "$p/start.sh" inside > "$p/batch-rendercheck.log" 2>&1 &
client=$!
while kill -0 "$client" 2>/dev/null;do sleep 2;done
wait "$client" || rc=$?
echo "$(date +%s) RETURN rendercheck $rc" >> "$p/queue.log"
tail -8 "$p/batch-rendercheck.log" | cut -c1-180
exit "$rc"
