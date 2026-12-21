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
  if (( $(date +%s)+380>=1797822960 ));then echo 'reserve handoff';exit 74;fi
  setopt localoptions noclobber
  echo "$(date +%s) REQUEST $label" >> "$o/queue.log"
  run_in_background "$d/tools/gpu-lock.sh" --run /bin/zsh .integrate/rc15/delivery_start13.sh "$label" > "$o/batch-$label.log" 2>&1 || rc=$?
  echo "$(date +%s) RETURN $label $rc" >> "$o/queue.log"
  tail -4 "$o/batch-$label.log" | cut -c1-171
  if (( rc != 0 )); then echo "inspect $label (rc=$rc) before continuing";exit "$rc";fi
}
if [[ "${1:-}" = suite ]];then
  for label in junk spring monster classroom phone_dark perfume_glass speaker_light water volume film; do
    submit_scene "$label"
  done
  for n in 1 2 3 4; do
    "$py" -c 'import sys;sys.path.insert(0,".integrate/rc15");import delivery13 as a;sys.exit(0 if a.film_progress()==181 else 1)' && break
    submit_scene "filmseq$n"
  done
elif [[ "${1:-}" = holdout ]]; then
  "$py" -c 'import sys;sys.path.insert(0,".integrate/rc15");import delivery13 as a,regression15;sys.exit(0 if a.complete_suite() and regression15.main()["eligible"] else 1)'
  for label in barcelona-pavilion lone-monk racing-car scanlands;do submit_scene "$label";done
else
  case "${1:-}" in
    junk|spring|monster|classroom|phone_dark|perfume_glass|speaker_light|water|volume|film|filmref|filmseq[1-4]) submit_scene "$1";;
    *) exit 64;;
  esac
fi
