#!/bin/sh
set -eu
LOCK=${NB_BENCH_LOCK:-/Users/dereknee/Documents/flowith-space/.gpu-bench.lock}
until shlock -f "$LOCK" -p $$; do sleep 0.25; done
trap 'if [ "$(tr -d " " <"$LOCK")" = "$$" ]; then rm -f "$LOCK"; fi' EXIT
trap 'exit 1' INT TERM
"$@"
