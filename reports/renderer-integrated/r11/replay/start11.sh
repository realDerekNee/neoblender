#!/bin/zsh
set -eu
d=../../neoblender-renderer
o=$d/integrated/r11
py=../.nb-venv/bin/python3
here=bench/integrated
[[ "$(cat ../../.gpu-bench.lock)" == "$PPID" ]] || exit 76
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT="$(cat "$o/stop.txt")" NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "$(date) TAKE $1 $PPID" | tee -a "$o/queue.log"
trap 'echo "$(date) END $1 $PPID" >>"$o/queue.log"' EXIT
if (( $(date +%s) >= INTEGRATED_STOP_AT )); then exit 76;fi
if [[ ! -e "$o/saved-controls.json" ]];then
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 2 --python-exit-code 2 -P "$o/controls.py" >"$o/controls.log" 2>&1
fi
"$py" "$o/input_recheck.py" >"$o/inputs-$1.log"
if [[ "$1" == r7-* ]];then
    "$py" .integrate/confirm7-11.py "$1"
elif [[ -s .integrate/run11.py ]];then "$py" .integrate/run11.py "$1";else echo "Only profile capture available";fi
