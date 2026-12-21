set -eu
o=../../neoblender-renderer/integrated/r14/final2
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y --python-exit-code 1 -P .integrate/rc15/smoke_post.py -- '{"source":".integrate/rc15"}'
