# Launch only after release. Never keep a second ticket in the FIFO.
set -eu
o=../../neoblender-renderer/integrated/r10
label="$1"
pid="$(cat "$o/client-$label.pid")"
while kill -0 "$pid" 2>/dev/null;do sleep 2;done
grep -q " END $label $pid$" "$o/queue.log" || exit 1
if grep -Eiq 'kIOGPU|GPU Hang|Metal command buffer error|Metal retry|GPU reset|GPU timeout|expired GPU slot' "$o/batch-$label.log";then exit 76;fi
(( $(date +%s) < $(cat "$o/stop.txt") - 1170 )) || exit 74
shift
/bin/zsh .integrate/fifo10.sh "$@"
