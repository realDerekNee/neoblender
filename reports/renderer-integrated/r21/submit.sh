#!/bin/zsh
set -eu
test "$(git branch --show-current)" = explore/renderer-integrated
d=../../neoblender-renderer
r=$d/integrated/r21
# Archived R21. A two-fault stop must survive direct calls as well as series dispatch.
if [[ -e "$r/STOP.json" ]]; then echo "R21 closed after consecutive device faults" >&2; exit 76; fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONUNBUFFERED=1
if [[ "$1" == inside ]];then
  shift
  test "$(cat ../../.gpu-bench.lock)" = "$PPID"
  export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797882400
  echo "$(date +%s) TAKE $1 $PPID" >> "$r/queue.log"
  trap 'echo "$(date +%s) END $1 $PPID" >> "$r/queue.log"' EXIT
  ../.nb-venv/bin/python3 "$r/isolate21.py" "$@"
  exit
fi
function run_in_background {
 "$@" &
 local work_pid=$!
 echo "$work_pid" > "$r/job-$label.pid"
 while kill -0 "$work_pid" 2>/dev/null;do sleep 2;done
 wait "$work_pid"
}
label=$1
test ! -e "$r/job-$label.log"
if (( $(date +%s)+200>=1797882400 ));then exit 74;fi
test -d "$r/evidence"
test -f "$r/queue.log"
setopt noclobber
# IOAccelerator can carry the last active interval until its next refresh.
# Save it separately. A fresh pre-queue sample and the five lock samples must pass.
../.nb-venv/bin/python3 "$r/idle21.py" > "$r/arrival-$label.json" || { test "$?" = 75 || exit 1; }
sleep 4
test "$(df -m . | tail -1|awk '{print $4}')" -gt 8192
../.nb-venv/bin/python3 "$r/idle21.py" > "$r/before-$label.json"
echo "$(date +%s) REQUEST $label" >> "$r/queue.log"
rc=0
run_in_background "$d/tools/gpu-lock.sh" --run /bin/zsh "$r/submit.sh" inside "$@" > "$r/job-$label.log" 2>&1 || rc=$?
echo "$(date +%s) RETURN $label $rc" >> "$r/queue.log"
tail -5 "$r/job-$label.log" |cut -c1-180
exit "$rc"
