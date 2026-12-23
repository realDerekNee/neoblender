#!/bin/bash
# Use the audit's linear capture hook and fixture reader in an isolated source archive.
set -euo pipefail
base=target/audit
mkdir -p "$base"
git archive 23e3a59 bench/physics | tar -x -C "$base"
# build.py runs inside target/audit. Force git archive to use the checkout root.
sed -e "s/\['git','archive'/['git','-C','..\/..','archive'/" "$base"/bench/physics/build.py > "$base"/bench/physics/local_build.py
"../.nb-venv/bin/python3" "$base"/bench/physics/local_build.py candidate
cp "$base"/.audit/candidate "$base"/physics_probe
cp "$base"/.audit/candidate.sha "$base"/physics_probe.sha
