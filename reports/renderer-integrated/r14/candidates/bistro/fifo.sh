#!/bin/zsh
set -eu
base=../../neoblender-renderer/integrated/r14/candidates/bistro
test ! -e "$base/ticket.log"
echo "$(date) REQUEST" >> "$base/ticket.log"
../../neoblender-renderer/tools/gpu-lock.sh --run /bin/zsh "$base/probe14.sh" >"$base/batch.log" 2>&1 &
ticket=$!
while kill -0 "$ticket" 2>/dev/null; do sleep 2;done
rc=0
wait "$ticket" || rc=$?
echo "$(date) RETURN $rc" >> "$base/ticket.log"
tail -8 "$base/batch.log" |cut -c1-110
exit "$rc"
