#!/bin/zsh
set -eu
d=../../neoblender-renderer
v=.integrate/rc15
j=$d/integrated/r14/final2
py=../.nb-venv/bin/python3
test -e "$j/ready"
test -e "$j/post-r10/cpu-physics-needle.csv"
/bin/zsh "$v/fifo14.sh" r16
test -e "$j/post-r10/metal.ok"
test -e "$j/metal-correctness.ok"
"$d/tools/gpu-lock.sh" --run "$py" "$v/smoke15.py" > "$j/synthetic.log" 2>&1
grep SYNTHETIC "$j/synthetic.log" |tail -3
/bin/zsh "$v/cpu-extra13.sh" > "$j/supplement-offline.log" 2>&1
"$py" "$v/aux-tests13.py" network >> "$j/supplement-offline.log" 2>&1
tail -7 "$j/supplement-offline.log"
