#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r12
z=$o/motion
mkdir -p "$z"
test "$(git rev-parse HEAD)" = "$(cat $o/revision.txt)"
w="$PWD/.integrate/motion12"
p=$w/bench/physics
for task in integrated upstream prior-upstream prior-integrated;do
  case "$task" in
    integrated) sha=$(cat "$o/revision.txt");;
    upstream) sha=$(tail -1 "$o/refs.txt"|cut -d' ' -f2);;
    prior-upstream) sha=$(tail -1 "$o/../r11/refs.txt"|cut -d' ' -f2);;
    prior-integrated) sha=$(cat "$o/../r11/revision.txt");;
  esac
  printf 'origin/explore/video-denoise %s\norigin/explore/video-10x %s\n' "$sha" "$sha" > "$p/draw.txt"
  echo "origin/explore/renderer-core $sha" >> "$p/draw.txt"
  modes=(video-10x)
  if [[ $task == integrated ]]; then modes+=(video-denoise);fi
  echo $(date) "$task" "$sha"
  PHYS_REFS=draw.txt PYTHONDONTWRITEBYTECODE=1 ../.nb-venv/bin/python3 "$p/video.py" "${modes[@]}" > "$z/build-$task.log" 2>&1 || { tail -25 "$z/build-$task.log";exit 1; }
  mkdir -p "$w/$task"
  for m in "${modes[@]}";do
    test "$sha" = "$(cat "$w/.audit/$m-motion.sha")"
    cp -c "$w/.audit/$m-motion" "$w/.audit/$m-motion.sha" "$w/$task/"
    shasum -a256 ".integrate/motion12/$task/$m-motion" >> "$z/binaries.sha256"
  done
  cp -c "$w/.audit/motion.json" "$z/$task.json"
  cmp "$z/integrated.json" "$z/$task.json"
done
date
