#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r14/final2
w=.integrate/rc15
py=../.nb-venv/bin/python3
label=$1
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
echo "$(date) TAKE $label $PPID" |tee -a "$o/queue.log"
trap 'echo "$(date) END $label $PPID" >>"$o/queue.log"' EXIT
test "$(git branch --show-current)" = explore/renderer-integrated
test -e "$o/ready"
git diff --quiet "$(cat "$o/base.txt")" -- Cargo.toml Cargo.lock crates
shasum -a256 -c "$o/bench.sha256"
export INTEGRATED_LOCK_OWNER="$PPID" INTEGRATED_STOP_AT="$(cat "$o/stop.txt")" NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CARGO_TARGET_DIR=$PWD/$w/build CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
if (( $(date +%s)+35>=INTEGRATED_STOP_AT ));then exit 74;fi
case "$label" in
  audit|supplement|r16|r16-follow) test -e "$o/post-r10/receipt.json"; "$py" "$w/qa14.py" full;;
  phone_dark|phone_metal|phone_144|speaker_pixels|speaker_light|monster_graph|monster|junk|classroom|perfume_glass|spring) "$py" "$w/pilot14.py" "$label";;
  *) exit 64;;
esac
