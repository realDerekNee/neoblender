#!/bin/zsh
set -eu -o pipefail
d=../../neoblender-renderer/integrated/r13
test ! -e "$d/final"
test "$(date +%s)" -lt 1797814800
../.nb-venv/bin/python3 .integrate/frozen13.py
for key in production-full plain-output;do shasum -a256 -c "$d/$key.sha256";done
for key in .integrate/delivery*.sh;do /bin/zsh -n "$key";done
shasum -a256 .integrate/delivery*13.{sh,py} .integrate/seal_delivery13.sh .integrate/extra_proof13.py .integrate/proof13.py .integrate/capture_finish13.py .integrate/plain_output13.py .integrate/equal_noise.py "$d/recipes.json" "$d"/production/{monster,classroom}/{receipt.json,common.npy} > "$d/delivery.sha256"
../.nb-venv/bin/python3 .integrate/delivery13.py check
