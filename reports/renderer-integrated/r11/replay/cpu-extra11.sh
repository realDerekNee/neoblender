export RAYON_NUM_THREADS=2 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 NEOBLENDER_DAEMON=0
mkdir -p target/int11-vol5
NB_DUMP_AOV="$PWD/target/int11-vol5/clear-cpu" BENCH_DEVICE=cpu cargo test --offline --release -p neoblender-render -j 2 --lib infinite_render_probe -- --ignored --nocapture
NB_DUMP_AOV="$PWD/target/int11-vol5/forward" NB_EVENT_SCENE="$PWD/bench/volume/v3/flask.nb" cargo test --offline --release -p neoblender-render --lib forward_boundaries -- --ignored --nocapture
NB_PHYSICS_REFERENCE=1 cargo test --offline --release -p neoblender-render --lib physics_reference_tests -- --ignored --nocapture
mkdir -p crates/neoblender-render/target/vol2/hero/forward
if [[ ! -e crates/neoblender-render/target/vol2/hero/forward/forward.nb ]]; then cp -c bench/volume/v3/flask.nb crates/neoblender-render/target/vol2/hero/forward/forward.nb; fi
cmp bench/volume/v3/flask.nb crates/neoblender-render/target/vol2/hero/forward/forward.nb || exit 1
NB_EVENT_FOLDER="$PWD/target/int11-vol5" cargo test --offline --release -p neoblender-render --lib consume_forward_rays -- --ignored --nocapture
