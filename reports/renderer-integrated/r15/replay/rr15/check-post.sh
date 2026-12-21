set -eu
o=../../neoblender-renderer/integrated/r15
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y --python-exit-code 1 -P .integrate/rr15/smoke_post.py -- '{"source":".integrate/rr15"}'
