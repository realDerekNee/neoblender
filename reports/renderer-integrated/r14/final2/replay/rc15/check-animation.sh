set -eu
test "$(cat ../../.gpu-bench.lock)" = "$PPID"
export RAYON_NUM_THREADS=4 NB_RENDER_CORE=1 NB_BENCH_STOP_ON_RESET=1 NEOBLENDER_DAEMON=0
p=../../neoblender-renderer/integrated/r14/final2
../.nb-venv/bin/python3 -c 'import sys;sys.path.insert(0,".integrate/rc15");import lane13 as l;assert not l.api.workers.screen(l.tests_only(l.api.quiet.competing()))'
"$(cat "$p/render.path")" tests::core_animation_audit --exact --ignored --nocapture --test-threads=1
