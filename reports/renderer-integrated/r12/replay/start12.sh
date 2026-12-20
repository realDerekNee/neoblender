#!/bin/zsh
set -eu
d=../../neoblender-renderer
o=$d/integrated/r12
py=../.nb-venv/bin/python3
here=bench/integrated
[[ "$(cat ../../.gpu-bench.lock)" == "$PPID" ]] || exit 76
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT="$(cat "$o/stop.txt")" NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "$(date) TAKE $1 $PPID" | tee -a "$o/queue.log"
trap 'echo "$(date) END $1 $PPID" >>"$o/queue.log"' EXIT
if (( $(date +%s) >= INTEGRATED_STOP_AT )); then exit 76;fi
test "$(git rev-parse HEAD)" = "$(cat "$o/revision.txt")"
test -r "$o/executables.sha256"
shasum -a256 -c "$o/executables.sha256"
if [[ $1 = r7-probes || $1 = r7-checks ]];then
    "$py" .integrate/precheck12.py
    "$py" "$o/input_recheck.py" > "$o/inputs-$1.log"
    shasum -a256 -c "$o/probes.sha256" >/dev/null
    "$py" .integrate/checks12.py
    exit $?
fi
if "$py" .integrate/window12.py;then
    "$py" .integrate/pre8.py
else
    code=$?
    ((code==71)) || exit "$code"
    "$py" .integrate/precheck12.py
    test -r "$o/saved-controls.json"
    "$py" "$o/input_recheck.py" > "$o/inputs-$1.log"
    shasum -a256 -c "$o/probes.sha256" >/dev/null
    "$py" .integrate/quality12.py "$1"
    exit $?
fi
if [[ ! -e "$o/saved-controls.json" ]];then
    "$py" bench/integrated/locked.py --batch-child "$PPID" /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 2 --python-exit-code 2 -P "$o/controls.py" >"$o/controls.log" 2>&1
fi
"$py" "$o/input_recheck.py" >"$o/inputs-$1.log"
if [[ ! -e "$o/shaders.ok" ]]; then
  "$py" .integrate/shader12.py
  date > "$o/shaders.ok"
fi
case "$1" in
  phone_dark|speaker_light|perfume_glass|perfume-clean)
    prc=0
    scene="$1"
    if [[ "$1" == perfume-clean ]];then scene=perfume_glass;fi
    "$py" .integrate/product12.py "$scene" || prc=$?
    if ((prc!=0 && prc!=74));then exit "$prc";fi
    if [[ $1 = speaker_light ]];then "$py" .integrate/gates12.py 369; "$py" .integrate/qa12.py 369;fi
    if [[ $scene = perfume_glass ]];then
      "$py" .integrate/runhops12.py speed
      "$py" .integrate/auxiliary12.py 548
    fi
    exit "$prc"
    ;;
  *) "$py" .integrate/batch12.py "$1";;
esac
