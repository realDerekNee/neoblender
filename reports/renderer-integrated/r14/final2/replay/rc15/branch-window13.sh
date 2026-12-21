# Only CPU function volume_branch_window. Supply the mandatory diagnostic inputs.
set -eu
o=../../neoblender-renderer/integrated/r14/final2
d="$PWD/target/vol15/branch-r16"
test ! -e "$d"
mkdir -p "$d"
printf '%s %s 512 1237 696 384 12 12\n%s %s 512 1237 792 732 12 12\n' "$PWD/bench/volume/v3/flask.nb" "$d/top" "$PWD/bench/volume/v3/flask.nb" "$d/lower" > "$o/branch-window13.txt"
test -f /Users/dereknee/Documents/flowith/.worktrees/nb-integrated-r4/.integrate/rc15/build/release/deps/neoblender_render-539e8d8e4209f068
shasum -a256 /Users/dereknee/Documents/flowith/.worktrees/nb-integrated-r4/.integrate/rc15/build/release/deps/neoblender_render-539e8d8e4209f068 bench/volume/v3/flask.nb "$o/branch-window13.txt" >"$o/branch-window.sha256"
env BENCH_DEVICE=cpu BENCH_REQUIRE_GPU=0 RAYON_NUM_THREADS=2 NB_DUMP_AOV="$d/frame" NB_GLASS_SPLIT="$d/frame" DENOISE=0 NB_BRANCH_WINDOWS="$o/branch-window13.txt" /Users/dereknee/Documents/flowith/.worktrees/nb-integrated-r4/.integrate/rc15/build/release/deps/neoblender_render-539e8d8e4209f068 volume_branch_window --ignored --nocapture --test-threads=1 >"$o/branch-window.log" 2>&1
grep 'test result: ok. 1 passed' "$o/branch-window.log"
