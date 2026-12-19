#!/bin/bash
set -eu
cd "$(git rev-parse --show-toplevel)"
lib=../../.scene-library/dl
p=reports/video-10x/round12
r=.experiment/r12
mkdir -p "$r"
extract_geometry(){
/Applications/Blender.app/Contents/MacOS/Blender --background -t 2 --factory-startup --disable-autoexec "$lib/$2" --python-exit-code 1 --python "$p/extract12.py" -- "$1" "$r/$1.npz" >"$r/$1-export.log" 2>&1
tail -5 "$r/$1-export.log"
}
extract_geometry attic attic/x/attic.blend
extract_geometry cone sprite-fright/x/030_0020_A/lib/props/pine_cone/pine_cone.blend
extract_geometry cloister lone-monk/lone-monk_cycles_and_exposure-node_demo.blend
