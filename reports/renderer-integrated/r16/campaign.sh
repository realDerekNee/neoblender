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
  pairs)
    option monsterAll projects monster "${ordered[@]}" || true
    option perfumeGuide guide_compare perfume_glass base transmission layered-tests normal glass-test cpu coverage textures bump direct exposure scalar zero contact1 contact2 contact3 || true
    ;;
  volume)
    ticket volumeRef volume_stage volume base
    ticket volumeStable volume_stage volume base transmission layered-tests normal glass-test textures bump direct
    ticket volumeLater volume_stage volume direct exposure scalar zero contact1 contact2 contact3 cpu
    ;;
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
