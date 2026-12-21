#!/bin/zsh
# One task per fresh FIFO ticket. On interruption never overwrite a ticket's record.
set -eu
d=../../neoblender-renderer
o=$d/integrated/r14/final2/final
py=../.nb-venv/bin/python3
export PYTHONDONTWRITEBYTECODE=1
function run_in_background {
  "$@" &
  local work_pid=$!
  echo "$work_pid" > "$o/client-$label.pid"
  while kill -0 "$work_pid" 2>/dev/null; do sleep 2; done
  wait "$work_pid"
}
"$py" .integrate/rc15/delivery13.py start
function submit_scene {
  local label="$1" rc=0
  if [[ -e "$o/batch-$label.log" ]]; then
    grep -q " RETURN $label " "$o/queue.log" || { echo "active or interrupted ticket $label";exit 77; }
    return
  fi
  if (( $(date +%s)+95>=1797822960 ));then echo 'reserve handoff';exit 74;fi
  setopt localoptions noclobber
  echo "$(date +%s) REQUEST $label" >> "$o/queue.log"
  run_in_background "$d/tools/gpu-lock.sh" --run /bin/zsh "$o/dk_start15.sh" "$label" > "$o/batch-$label.log" 2>&1 || rc=$?
  echo "$(date +%s) RETURN $label $rc" >> "$o/queue.log"
  tail -4 "$o/batch-$label.log" | cut -c1-171
  if (( rc != 0 )); then echo "inspect $label (rc=$rc) before continuing";exit "$rc";fi
}
[[ "$#" = 1 && "$1" = holdout ]] || exit 64
"$py" "$o/dk_holdout.py" check
for label in lone-monk barcelona-pavilion racing-car scanlands;do submit_scene "$label";done
