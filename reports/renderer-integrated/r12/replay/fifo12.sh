#!/bin/zsh
set -eu
d=../../neoblender-renderer
o=$d/integrated/r12
function run_in_background {
  "$@" &
  local work_pid=$!
  echo "$work_pid" > "$o/client-$label.pid"
  while kill -0 "$work_pid" 2>/dev/null; do sleep 2; done
  wait "$work_pid"
}
for label in "$@";do
  test ! -e "$o/batch-$label.log"
  echo "$(date) REQUEST $label" >> "$o/queue.log"
  rc=0
  run_in_background "$d/tools/gpu-lock.sh" --run /bin/zsh .integrate/start12.sh "$label" > "$o/batch-$label.log" 2>&1 || rc=$?
  echo "$(date) RETURN $label $rc" >> "$o/queue.log"
  tail -3 "$o/batch-$label.log" |cut -c1-164
  if (( rc != 0 ));then exit "$rc";fi
done
