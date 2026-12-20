#!/bin/bash
# Lease covers the whole command including any Blender CPU subprocesses.
set -eu
label=$1
shift
: "${NB_BENCH_LOCK:?}" "${PY:?}" "${U:?}" "${P:?}"
mkdir -p "$U/log"
log="$U/log/$label.log"
"$PY" "$P/gpu_fifo.py" "$PY" -u "$@" >"$log" 2>&1 &
pid=$!
echo "FIFO PID $pid $label"
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
rc=0
wait "$pid" || rc=$?
tail -10 "$log"
exit "$rc"
