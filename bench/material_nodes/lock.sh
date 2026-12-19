#!/bin/sh
set -eu
lock=${NB_BENCH_LOCK:-"$(cd ../.. && pwd)/.gpu-bench.lock"}
if ! shlock -f "$lock" -p $$; then
  # Watch unlink/rename without spinning, including during long leases.
  # Only shlock grants ownership. Tie it to this shell, not the waiter.
  NB_BENCH_LOCK="$lock" PYTHONPATH="$(dirname "$0")/../core" \
    python3 -c '
import os, subprocess, sys, time
from quiet import LOCK, wait_for_slot
owner = sys.argv[1]
while os.getppid() == int(owner):
    if LOCK.exists():
        wait_for_slot()
    if subprocess.call(["shlock", "-f", str(LOCK), "-p", owner]) == 0:
        sys.exit(0)
    if not LOCK.exists():
        time.sleep(0.05)
sys.exit(130)
' "$$"
fi
release() {
  if [ "$(cat "$lock" 2>/dev/null | tr -d '[:space:]')" = "$$" ]; then rm -f "$lock"; fi
}
trap release EXIT
trap 'exit 130' INT TERM HUP
"$@"
