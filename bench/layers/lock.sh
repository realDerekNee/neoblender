#!/bin/sh
# Serialize this worktree's leases and leave a full 30s for the other lines.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
lock=${NB_BENCH_LOCK:-"$(cd "$root"/../.. && pwd)/.gpu-bench.lock"}
mkdir -p "$root/target"
local_lock="$root/target/layers.lock"
stamp="$root/target/layers.released"
until shlock -f "$local_lock" -p $$; do sleep 1; done
release() {
    if [ "$(cat "$lock" 2>/dev/null | tr -d '[:space:]')" = "$$" ]; then
        rm -f "$lock"
        touch "$stamp"
    fi
    rm -f "$local_lock"
}
trap release EXIT
trap 'exit 130' INT TERM HUP
if [ -e "$stamp" ]; then
    left=$((31 + $(stat -f %m "$stamp") - $(date +%s)))
    if [ "$left" -gt 0 ]; then sleep "$left"; fi
fi
if ! shlock -f "$lock" -p $$; then
    NB_BENCH_LOCK="$lock" PYTHONPATH="$root/bench/core" python3 -c '
import os, sys, subprocess, time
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
"$@"
