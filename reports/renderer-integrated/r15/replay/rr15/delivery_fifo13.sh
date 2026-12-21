#!/bin/zsh
# One task per fresh FIFO ticket. On interruption never overwrite a ticket's record.
set -eu
d=../../neoblender-renderer
o=$d/integrated/r15/final
py=../.nb-venv/bin/python3
export PYTHONDONTWRITEBYTECODE=1
function run_in_background {
  "$@" &
  local work_pid=$!
  echo "$work_pid" > "$o/client-$label.pid"
  while kill -0 "$work_pid" 2>/dev/null; do sleep 2; done
  wait "$work_pid"
}
"$py" .integrate/rr15/delivery13.py start
function submit_scene {
  local label="$1" rc=0
  if [[ -e "$o/batch-$label.log" ]]; then
    grep -q " RETURN $label " "$o/queue.log" || { echo "active or interrupted ticket $label";exit 77; }
    return
  fi
  if (( $(date +%s)+380>=1797837300 ));then echo 'reserve handoff';exit 74;fi
  setopt localoptions noclobber
  echo "$(date +%s) REQUEST $label" >> "$o/queue.log"
  run_in_background "$d/tools/gpu-lock.sh" --run /bin/zsh .integrate/rr15/delivery_start13.sh "$label" > "$o/batch-$label.log" 2>&1 || rc=$?
  echo "$(date +%s) RETURN $label $rc" >> "$o/queue.log"
  tail -4 "$o/batch-$label.log" | cut -c1-171
  if (( rc != 0 )); then echo "inspect $label (rc=$rc) before continuing";exit "$rc";fi
}
if [[ "${1:-}" = suite ]];then
  for label in junk spring volume monster classroom phone_dark perfume_glass speaker_light water film; do
    submit_scene "$label"
  done
  for n in {1..9}; do
    "$py" -c 'import sys;sys.path.insert(0,".integrate/rr15");import delivery13 as a;sys.exit(0 if a.film_progress()==181 else 1)' && break
    submit_scene "filmseq$n"
  done
  for n in {1..30}; do
    "$py" -c 'import sys;sys.path.insert(0,".integrate/rr15");import delivery13 as a;sys.exit(0 if len({r["frame"] for f in (a.DEST/"film").glob("refs-*.json") for r in a.l.read(f)})==181 else 1)' && break
    submit_scene "filmref$n"
  done
else
  case "${1:-}" in
    junk|spring|monster|classroom|phone_dark|perfume_glass|speaker_light|water|volume|film|filmref<1-30>|filmseq<1-9>) submit_scene "$1";;
    *) exit 64;;
  esac
fi
