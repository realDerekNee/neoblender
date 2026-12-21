set -eu
v=.integrate/rc15
d=../../neoblender-renderer
o=$d/integrated/r14/final2
tag="$1"
shift
for label in "$@";do
  t="$o/$tag-$label.log"
  test ! -e "$t"
  rc=0
  "$d/tools/gpu-lock.sh" --run ../.nb-venv/bin/python3 "$v/structural.py" "$label" >"$t" 2>&1 || rc=$?
  echo "$label $rc"
  grep -E 'STRUCTURE|Error|Unsupported|failed|Hang' "$t"|cut -c1-130 | tail -8 || true
done
