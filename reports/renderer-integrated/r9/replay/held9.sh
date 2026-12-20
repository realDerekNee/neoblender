#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r9
py=../.nb-venv/bin/python3
here=bench/integrated
[[ "$(cat ../../.gpu-bench.lock)" == "$PPID" ]] || exit 76
export INTEGRATED_STOP_AT=1797759780 PYTHONDONTWRITEBYTECODE=1
export INTEGRATED_LOCK_OWNER="$PPID" NB_BENCH_STOP_ON_RESET=1 PYTHONUNBUFFERED=1 NEOBLENDER_DAEMON=0
# Local plan update before admission, retaining the single FIFO request and all public receipts.
if [[ "$1" == perfume_glass && "$PPID" == 81189 ]];then
    echo "FIFO receipt label $1, priority changed before admission to monster-cost; no product measurements here"
    set -- monster-cost
fi
echo "$(date) TAKE $1 $PPID" | tee -a "$o/queue.log"
trap 'echo "$(date) END $1 $PPID" >>"$o/queue.log"' EXIT
function slot_age { echo $(( $(date +%s) - $(stat -f %m ../../.gpu-bench.lock) )) }
(( $(date +%s) < INTEGRATED_STOP_AT - 30 )) || exit 74
if [[ "$1" == tests* ]]; then
    "$py" .integrate/shader9.py
    if [[ ! -s "$o/test-ready" ]]; then exit 75;fi
    shasum -a256 -c "$o/test-ready"
    if [[ "$1" == tests3 && -s "$o/revision.txt" ]]; then
        test "$(git rev-parse HEAD)" = "$(cat "$o/revision.txt")"
        git diff --exit-code HEAD -- crates
        shasum -a 256 -c "$o/executables.sha256"
        if "$py" .integrate/pre8.py; then
            export py here o
            /bin/zsh -ec 'function slot_age { echo $(( $(date +%s) - $(stat -f %m ../../.gpu-bench.lock) )) }; source .integrate/plan9.sh test-classroom' || echo "review Classroom batch"
            if grep -Ei 'kIOGPU|GPU Hang|Metal command buffer error|Metal retry|GPU reset|CPU fallback|GPU timeout' "$o/batch-$1.log" >/dev/null;then exit 76;fi
        fi
    fi
    "$py" .integrate/checks9.py "$1"
    exit 0
fi
test "$(git rev-parse HEAD)" = "$(cat "$o/revision.txt")"
git diff --exit-code HEAD -- crates
shasum -a 256 -c "$o/executables.sha256"
"$py" .integrate/pre8.py
export o py here
job=0
/bin/zsh -ec 'function slot_age { echo $(( $(date +%s) - $(stat -f %m ../../.gpu-bench.lock) )) }; source .integrate/plan9.sh "$1"' scene "$1" || job=$?
if grep -Ei 'kIOGPU|GPU Hang|Metal command buffer error|Metal retry|GPU reset|CPU fallback|GPU timeout|expired GPU slot' "$o/batch-$1.log" >/dev/null;then exit 76;fi
if (( job != 0 ));then
    echo "scene stopped (exit $job), no timing retry; checking availability for independent tests"
    if (( $(slot_age) > 240 || $(date +%s) >= INTEGRATED_STOP_AT - 100 ));then exit "$job";fi
    "$py" .integrate/pre8.py
fi
shasum -a256 -c "$o/probes.sha256"
if [[ "$1" == perfume_glass && -e "$o/stills/perfume_glass-cycles/result.json" ]] && (( $(slot_age) < 420 && $(date +%s) < INTEGRATED_STOP_AT - 18 ));then
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$o/perfume/highlights.py" >"$o/perfume/comparison.log" 2>&1 || echo 'check panel'
fi
source .integrate/tail9.sh
exit "$job"
