set -eu
o=../../neoblender-renderer/integrated/r9
date
cargo check --offline --release --workspace --all-targets -j 4 >$o/check.log 2>&1 || { tail -75 $o/check.log;exit 1; }
date
cargo build --release --offline -j 4 -p neoblender-render -p neoblender-cli --bin neoblender --example gpu_bench --example production --example volume_ir --example volume_frames >$o/build.log 2>&1 || { tail -42 $o/build.log; exit 1; }
cp -c target/release/neoblender target/release/examples/{gpu_bench,production,volume_ir,volume_frames} target/intbin/
shasum -a 256 target/intbin/* >$o/executables.sha256
date
