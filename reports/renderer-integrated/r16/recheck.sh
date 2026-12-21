#!/bin/zsh
set -euo pipefail
py=$PWD/../.nb-venv/bin/python3
w=$PWD/.integrate/rr16
r=$PWD/../../neoblender-renderer/integrated/r16
"$py" -B "$r/check-fixtures.py"
dest=$PWD/.integrate/neoblender-renderer
target=$(cd ../../neoblender-renderer && pwd -P)
test ! -e "$dest" && test ! -L "$dest"
ln -s "$target" "$dest"
trap 'if [[ -L "$dest" && "$(readlink "$dest")" == "$target" ]]; then unlink "$dest";fi' EXIT
for n in vol2 vol4 vol8 vol9;do if [[ -z "$(ls -A "$w/src/target/$n" 2>/dev/null)" ]];then mkdir -p "$w/src/target/$n";cp -cR "$PWD/.integrate/volume9-check/target/$n/" "$w/src/target/$n/";fi;done
cd "$w/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/bench/volume/v8:$PWD/bench/volume/v7:$PWD/bench/volume/v6:$PWD/bench/volume/v5:$PWD/bench/volume/v4"
export HB_BIN=$w/bin/coverage/neoblender HBPROBE_BIN=$PWD/target/release/hbprobe HB_EVAL_BPY_PYTHON=$PWD/.integrate/bpy-python
export PYTHONPATH="$PYTHONPATH:$PWD/.integrate/pydeps:$PWD/bench/eval:$PWD/bench/volume/v2"
rc=0
for suite in bench/core bench/caustics bench/integrated bench/volume/v9;do
 echo "$suite"
 "$py" -B -m unittest discover -s "$suite" || rc=1
done
exit $rc
