#!/bin/sh
set -eu
lock=${NB_BENCH_LOCK:-"$(cd ../.. && pwd)/.gpu-bench.lock"}
until shlock -f "$lock" -p $$; do
  # Observe the current inode until the owner releases it. shlock alone
  # grants ownership, including when several waiting clients wake up.
  if [ -f "$lock" ]; then
    NB_BENCH_LOCK="$lock" PYTHONPATH="$(dirname "$0")/../core" \
      python3 -c 'from quiet import wait_for_slot; wait_for_slot()' || sleep 0.2
  else
    sleep 0.05
  fi
done
release() {
  if [ "$(cat "$lock" 2>/dev/null | tr -d '[:space:]')" = "$$" ]; then rm -f "$lock"; fi
}
trap release EXIT
trap 'exit 130' INT TERM HUP
"$@"
