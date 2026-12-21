#!/bin/zsh
set -eu
base=../../neoblender-renderer/integrated/r14/candidates/bistro
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
test "$(git branch --show-current)" = explore/renderer-integrated
test "$(date +%s)" -lt 1797812460
echo "$(date) TAKE $PPID" |tee -a "$base/ticket.log"
trap 'echo "$(date) END $PPID" >> "$base/ticket.log"' EXIT
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=$(( $(date +%s)+190 )) NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NB_BENCH_STOP_ON_RESET=1
shasum -a256 -c "$base/input.sha256"
../.nb-venv/bin/python3 "$base/probe14.py"
