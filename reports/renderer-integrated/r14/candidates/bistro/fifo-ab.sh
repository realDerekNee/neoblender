#!/bin/zsh
set -eu
p=../../neoblender-renderer/integrated/r14/candidates/bistro
key=$1
case "$key" in monster|classroom) ;; *) exit 64 ;; esac
base=$p/ab-$key
mkdir "$base"
function run_in_background {
  "$@" &
  local work_pid=$!
  while kill -0 "$work_pid" 2>/dev/null; do sleep 2; done
  wait "$work_pid"
}
echo "$(date) REQUEST" >> "$base/ticket.log"
rc=0
run_in_background ../../neoblender-renderer/tools/gpu-lock.sh --run /bin/zsh "$p/locked-ab.sh" "$key" > "$base/batch.log" 2>&1 || rc=$?
echo "$(date) RETURN $rc" >> "$base/ticket.log"
tail -8 "$base/batch.log"|cut -c1-141
exit "$rc"
