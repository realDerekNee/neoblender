#!/bin/zsh
set -eu
d=../../neoblender-renderer
o=$d/integrated/r10
py=../.nb-venv/bin/python3
here=bench/integrated
[[ "$(cat ../../.gpu-bench.lock)" == "$PPID" ]] || exit 76
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT="$(cat "$o/stop.txt")" NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
echo "$(date) TAKE $1 $PPID" | tee -a "$o/queue.log"
trap 'echo "$(date) END $1 $PPID" >>"$o/queue.log"' EXIT
function slot_age { echo $(( $(date +%s) - $(stat -f %m ../../.gpu-bench.lock) )) }
if [[ "$1" == monster ]]; then
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 2 --python-exit-code 2 -P "$o/controls.py" >"$o/controls.log" 2>&1
    "$py" "$o/input_recheck.py" >"$o/input-recheck.log"
    "$py" .integrate/shader10.py
fi
if [[ -f "$o/ready" ]];then
    # Surface child failures while recording release even when a probe fails.
    set +e
    ( set -e; source .integrate/held10.sh )
    rc=$?
    set -e
    if [[ "$1" == ref-classroom && "$rc" != 0 && ! -e "$o/workspace.log" && ! -e "$o/post-r6/metal.log" ]] && (( $(slot_age) < 205 ));then
        if ! grep -Eiq 'kIOGPU|GPU Hang|Metal command buffer error|Metal retry|GPU reset|GPU timeout|expired GPU slot' "$o/batch-$1.log" "$o"/linear/classroom*.log(N);then
            echo 'Independent checks after excluded reference, no timing repeated'
            "$py" .integrate/pre8.py
            shasum -a256 -c "$o/probes.sha256"
            source .integrate/tail10.sh
        fi
    fi
    if [[ "$1" == perfume-final && "$rc" != 0 && ! -e "$o/metal-correctness.log" ]] && (( $(slot_age) < 181 ));then
        if ! grep -Eiq 'kIOGPU|GPU Hang|Metal command buffer error|Metal retry|GPU reset|GPU timeout|expired GPU slot' "$o/batch-$1.log" "$o"/stills/perfume_glass-*/*.log(N) "$o"/references/perfume_glass/*.log(N) "$o"/linear/perfume_glass*.log(N);then
            echo 'Independent remaining checks, no render repeated'
            "$py" .integrate/pre8.py
            source .integrate/tail10.sh
        fi
    fi
    echo "$(date) batch status $rc"
    exit "$rc"
else
    if [[ "$1" == classroom ]];then "$py" .integrate/pre8.py && "$py" .integrate/count10.py;else echo "No verified timing binaries yet.";fi
fi
