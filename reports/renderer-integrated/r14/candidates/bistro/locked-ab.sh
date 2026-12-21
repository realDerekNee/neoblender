#!/bin/zsh
set -eu
p=../../neoblender-renderer/integrated/r14/candidates/bistro
key=$1
case "$key" in monster|classroom) ;; *) exit 64 ;; esac
base=$p/ab-$key
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
test "$(git branch --show-current)" = explore/renderer-integrated
echo "$(date) TAKE $PPID" |tee -a "$base/ticket.log"
trap 'echo "$(date) END $PPID" >> "$base/ticket.log"' EXIT
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT=1797812280 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NB_BENCH_STOP_ON_RESET=1
test $(( $(date +%s) + 185 )) -lt "$INTEGRATED_STOP_AT" || exit 74
shasum -a256 -c "$p/input.sha256"
shasum -a256 -c "$p/retained.sha256"
shasum -a256 -c "$p/compare.sha256"
../.nb-venv/bin/python3 "$p/compare14.py" "$key"
