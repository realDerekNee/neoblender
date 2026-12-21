#!/bin/zsh
set -eu
d=../../neoblender-renderer
o=$d/integrated/r14/final2
v=.integrate/rc15
export RAYON_NUM_THREADS=4 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 INTEGRATED_LOCK_OWNER=$PPID
export INTEGRATED_STOP_AT=1797820500
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
test ! -e "$o/post-r10/metal.log"
../.nb-venv/bin/python3 "$v/qa14.py" 110
test -e "$o/post-r10/metal.ok"
tail -4 "$o/post-r10/metal.log"
