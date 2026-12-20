# Observe one already submitted job. This never sends a signal, changes a ticket or applies a wait deadline.
set -eu
o=../../neoblender-renderer/integrated/r10
label="$1"
pid="$(cat "$o/client-$label.pid")"
until grep -Fq " TAKE $label " "$o/queue.log";do
    kill -0 "$pid" 2>/dev/null || break
    sleep 3
done
date
tail -3 "$o/queue.log"
tail -3 "$o/batch-$label.log" |cut -c1-110
