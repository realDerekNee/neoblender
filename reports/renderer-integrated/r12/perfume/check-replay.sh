set -eu
q=../../neoblender-renderer/integrated/r12/perfume
rustc --edition=2021 -C panic=abort -C lto -O "$q/develop.rs" --extern neoblender_render=target/release/deps/libneoblender_render-490953383a105b6d.rlib --extern neoblender_dsl=target/release/deps/libneoblender_dsl-60db9a0df780b594.rlib -L dependency=target/release/deps -o .integrate/develop12
../.nb-venv/bin/python3 "$q/repeat.py"
