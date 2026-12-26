#!/bin/sh
# Run only inside an extracted source kit. Blender --version and offline checks only.
set -eu
cd "$(dirname "$0")/../.."
test "$(uname -s)" = Darwin
test "$(uname -m)" = arm64
test -f KIT.json
test "${1:-}" = --r27-kit
OLD=$2
shift 2
export NEOBLENDER_DAEMON=0
export PYTHONDONTWRITEBYTECODE=1
mkdir -p target/.host
export TMPDIR="$PWD/target/.host"
python3 -B bench/unified/run.py plan
python3 -B -c 'import sys;sys.path.insert(0,"bench/unified");import run;print(run.source_tree())'
# Deliberately no Cargo, C compiler or shader compilation in this runner-only freeze.
python3 -B bench/unified/reuse_r27.py "$OLD"
python3 -B -m unittest discover -s bench/unified -p 'test_*.py'
python3 -B bench/unified/audit.py "target/.host/probe-$$"
python3 -B bench/unified/run.py stamp
python3 -B bench/unified/run.py verify "$@"
