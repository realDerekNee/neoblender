set -eu
v=.integrate/rc15
j=../../neoblender-renderer/integrated/r14/final2
/bin/zsh "$v/build.sh" > "$j/build-steps.log" 2>&1
../.nb-venv/bin/python3 "$v/gate14.py" build cpu > "$j/post-r10/cpu.log" 2>&1
tail -4 "$j/post-r10/cpu.log"
