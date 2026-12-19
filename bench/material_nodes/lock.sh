#!/bin/sh
set -eu
lock=${NB_BENCH_LOCK:-"$(cd ../.. && pwd)/.gpu-bench.lock"}
until shlock -f "$lock" -p $$; do sleep 0.2; done
release() {
  if [ "$(cat "$lock" 2>/dev/null | tr -d '[:space:]')" = "$$" ]; then rm -f "$lock"; fi
}
trap release EXIT
trap 'exit 130' INT TERM HUP
"$@"
