#!/bin/zsh
# Use the same official FIFO entry and process guards in a separate evidence directory.
set -eu
d=../../neoblender-renderer
rr=$d/integrated/r15
o=$rr/water-fresh
py=../.nb-venv/bin/python3
export PYTHONDONTWRITEBYTECODE=1
test "$(git branch --show-current)" = explore/renderer-integrated
test "$(cat "$rr/revision.txt")" = "$(git rev-parse 730e21b4)"
if [[ "${1:-}" = inside ]];then
    test "$(cat ../../.gpu-bench.lock)" = "$PPID"
    echo "$(date +%s) TAKE water $PPID" | tee -a "$o/queue.log"
    trap 'echo "$(date +%s) END water $PPID" >>"$o/queue.log"' EXIT
    export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797837300 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    "$py" "$rr/water-ticket.py" run
    exit 0
fi
test "$#" = 0
(( $(date +%s)+460<1797837300 ))
"$py" "$rr/water-ticket.py" init
setopt noclobber
rc=0
echo "$(date +%s) REQUEST water" >> "$o/queue.log"
"$d/tools/gpu-lock.sh" --run /bin/zsh "$rr/water-ticket.sh" inside > "$o/batch-water.log" 2>&1 &
client_pid=$!
echo "$client_pid" > "$o/client-water.pid"
while kill -0 "$client_pid" 2>/dev/null; do sleep 2; done
wait "$client_pid" || rc=$?
echo "$(date +%s) RETURN water $rc" >> "$o/queue.log"
tail -6 "$o/batch-water.log" | cut -c1-170
exit "$rc"
