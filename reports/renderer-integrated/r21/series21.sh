#!/bin/zsh
# Sequential short FIFO jobs. No retry on failure, no held leases between entries.
set -eu
r=../../neoblender-renderer/integrated/r21
py=../.nb-venv/bin/python3
test "$(git branch --show-current)" = explore/renderer-integrated
export PYTHONDONTWRITEBYTECODE=1
for job in "$@";do
  "$py" "$r/sentry21.py"
  parts=( ${=job} )
  echo "RUN $job"
  rc=0
  /bin/zsh "$r/submit.sh" "${parts[@]}" || rc=$?
  "$py" "$r/sentry21.py"
  (( rc==0 )) || exit "$rc"
  "$py" -B -c 'import json,sys;from pathlib import Path;a=json.loads((Path(sys.argv[1])/(sys.argv[2]+"-safety.json")).read_text());assert not a["device"] and a["rc"]==0' "$r" "$parts[1]"
done
