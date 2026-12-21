#!/bin/zsh
set -eu -o pipefail
z=../../neoblender-renderer/integrated/r15
w=.integrate/rr15
test ! -e "$z/final"
test "$(date +%s)" -lt 1797837300
test "$(git branch --show-current)" = explore/renderer-integrated
shasum -a256 -c "$z/bench.sha256"
shasum -a256 "$w"/{lane13,metrics13,frozen13,qa14,gate14,media13,delivery_film13,volume-cy13,water-cy13,huge13,plain_output13,speaker14}.py .integrate/{check_only9,check_only13,worker12}.py "$w"/film13/{cycles.py,export.py,film_control.py,scene.json} "$z"/{bench.sha256,features.json,saved-controls.json,v13/source.json} "$z"/v13/film.nb ../../neoblender-renderer/round1/scenes/{phone_dark,speaker_light,perfume_glass}.nb /Applications/Blender.app/Contents/MacOS/Blender > "$z/runtime.sha256"
typeset -a files_r14
for mod in "$w"/*.py;do
  case "${mod:t}" in cache_clones.py|configure14.py|volatile.py|cache_space.py) continue;; esac
  files_r14+=("$mod")
done
shasum -a256 "${files_r14[@]}" "$w"/*.sh "$z"/recipes.json bench/integrated/release_policy.py bench/integrated/compat/*.py > "$z/delivery.sha256"
../.nb-venv/bin/python3 "$w/delivery13.py" check
