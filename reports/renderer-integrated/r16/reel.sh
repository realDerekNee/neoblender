#!/bin/zsh
set -eu
r=../../neoblender-renderer/integrated/r16
stage=$1
o=$r/reel/$stage/film
/bin/zsh "$r/submit.sh" reel-$stage film16 first "$stage"
for n in {1..10};do
  count=$(../.nb-venv/bin/python3 -B -c 'import pathlib,sys,json;print(sum(len(json.loads(p.read_text())["times"]) for p in pathlib.Path(sys.argv[1]).glob("cycles-*.json")))' "$o")
  echo "Complete control frames: $count"
  if (( count==181 ));then break;fi
  /bin/zsh "$r/submit.sh" reel-$stage-$n film16 next "$stage"
done
