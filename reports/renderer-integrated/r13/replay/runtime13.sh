#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r13
test "$(git rev-parse HEAD)" = d4b69a442f04b012b2b04eb5f411d219305547f7
test ! -e "$o/runtime.sha256"
shasum -a 256 .integrate/{lane13,metrics13,check_only9,check_only13,worker12,speaker13,real13,huge13,media13,movie13,volume-cy13,water-cy13,frozen13,qa13}.py .integrate/{start13,fifo13}.sh .integrate/film13/{cycles.py,export.py,film_control.py,scene.json} "$o"/control/{core-r145,baseline-r12}.json "$o"/{bench.sha256,saved-controls.json,v13/source.json} "$o"/v13/film.nb ../../neoblender-renderer/round1/scenes/{phone_dark,speaker_light,perfume_glass}.nb /Applications/Blender.app/Contents/MacOS/Blender > "$o/runtime.sha256"
