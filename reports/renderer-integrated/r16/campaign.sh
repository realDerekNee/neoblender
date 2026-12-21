#!/bin/zsh
set -eu
r=../../neoblender-renderer/integrated/r16
py=../.nb-venv/bin/python3
function ticket {
  /bin/zsh "$r/submit.sh" "$@"
}
function option {
  local section=$1
  shift
  if ! ticket "$section" "$@";then
    echo "Excluded $section"
    return 1
  fi
}
ordered=(base transmission layered-tests normal glass-test textures bump direct exposure scalar zero contact1 contact2 contact3 cpu coverage)
case "$1" in
  pairs|volume) echo 'Archived batch. Failed render configurations are now blocked.'; exit 78 ;;
  control)
    for i in {1..6};do
      ticket "filmCtrl$i" movie_trial ctrl
      n=$("$py" -B -c 'import json,sys,pathlib;print(max(json.loads(p.read_text())["stop"] for p in (pathlib.Path(sys.argv[1])/"reel/base/control").glob("cycles-*.json")))' "$r")
      if (( n==181 ));then break;fi
    done
    ;;
  refs)
    for i in {1..12};do
      ticket "movieRef$i" movie_trial ref
      n=$("$py" -B -c 'import json,sys,pathlib;print(sum(len(json.loads(p.read_text())) for p in (pathlib.Path(sys.argv[1])/"reel/base/control").glob("refs-*.json")))' "$r")
      if (( n==181 ));then break;fi
    done
    ;;
  films)
    shift
    for pair in "$@";do
      if (( $(date +%s)+445>=1797842800 ));then break;fi
      ticket "stage-${pair%% *}" movie_trial stage ${=pair}
    done
    ;;
  *) exit 2 ;;
esac
