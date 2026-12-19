#!/bin/sh
# Run from the audit checkout in a fresh worktree. Do not overwrite previous evidence.
set -eu
if [ -e .audit ]; then echo 'Use a clean worktree, .audit already exists' >&2; exit 2; fi
mkdir .audit
B=bench/physics
export SDKROOT="${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}"
python "$B/fixtures.py"
sh "$B/lock.sh" /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python "$B/cycles.py" >.audit/blue.log 2>&1
export PHYS_REFS=start.txt
python "$B/build.py"
python "$B/run.py" metal
python "$B/run.py" cpu renderer-core
mv .audit/cpu/renderer-core .audit/cpu/core
python "$B/run.py" stress
python "$B/build.py" fixed-core
python "$B/run.py" metal fixed-core
python "$B/run.py" cpu fixed-core
python "$B/video.py" video-denoise video-10x
sh "$B/motion.sh" video-denoise video-10x radius0
python "$B/prepared.py"
python "$B/extra.py" volume prep split needle variants factor
export PHYS_REFS=revisions.txt
python "$B/build.py" renderer-core volume-light
python "$B/latest.py" renderer-core volume-light
export PHYS_REFS=heads.txt
python "$B/build.py" renderer-core renderer-caustics volume-light
PHYS_FINAL=1 python "$B/latest.py" volume-light
python "$B/run.py" heads renderer-core renderer-caustics
python "$B/run.py" cpu renderer-core
python "$B/run.py" repeat renderer-core
mv .audit/repeat/renderer-core .audit/metal/head-control
python "$B/build.py" rebased-core
python "$B/run.py" metal rebased-core
python "$B/run.py" cpu rebased-core
python "$B/sweep.py"
python "$B/score.py"
python "$B/analysis.py"
python "$B/ledger.py"
python "$B/gate_examples.py"
python "$B/figures.py"
python "$B/validate.py"
