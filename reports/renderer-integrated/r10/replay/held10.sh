set -eu
export o py here
[[ "$(git rev-parse HEAD)" == "$(cat "$o/revision.txt")" ]]
git diff --exit-code HEAD -- crates
shasum -a256 -c "$o/executables.sha256"
"$py" .integrate/pre8.py
function real_ref {
    local s="$1"
    local base="target/production/$s/int10"
    "$py" "$here/locked.py" production cycles "$s" --profile scene --height 1080 --round int10 --passes 32r --chunks 4 --parts 4
    "$py" "$here/locked.py" /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "$base/cycles_512r.json"
    cp -c "$base"/cycles_512r*.{json,png,log} "$o/production/$s/"
    if [[ -s "$o/probes.sha256" ]];then
        shasum -a256 -c "$o/probes.sha256"
        PYTHONPATH="$here" "$py" "$here/energy.py" r10 "$s"
    fi
}
function real_scene {
    local s="$1"
    local base="target/production/$s/int10"
    if [[ "$s" == classroom ]];then
        "$py" .integrate/real10.py "$s" histogram full joint
    else
        "$py" .integrate/real10.py "$s"
    fi
    "$py" "$here/locked.py" production cycles "$s" --profile scene --height 1080 --round int10 --passes 32 --runs 3
    cp -c "$base"/cycles_32.{json,log,png} "$o/production/$s/"
    if [[ "$s" == classroom && ! -s "$o/depth/cycles.log" ]] && (( $(slot_age) < 330 && $(date +%s) < INTEGRATED_STOP_AT - 218 ));then
        "$py" .integrate/count10.py
    fi
    if (( $(slot_age) < 365 && $(date +%s) < INTEGRATED_STOP_AT - 205 ));then real_ref "$s"; fi
    if [[ "$s" == classroom ]] && (( $(slot_age) < 332 && $(date +%s) < INTEGRATED_STOP_AT - 82 ));then
        "$py" .integrate/real10.py "$s" hit paths
    fi
}
case "$1" in
    monster|monster-four) real_scene monster ;;
    classroom|classroom-fixed) real_scene classroom ;;
    paths-only) "$py" .integrate/count10.py ;;
    tests*) "$py" .integrate/checks10.py "$1" ;;
    extra*) "$py" .integrate/verify10.py >"$o/extra-verify.log" 2>&1 ;;
    classroom-contrast)
        shasum -a256 -c "$o/probes.sha256"
        if "$py" .integrate/raw_pairs10.py;then
            shasum -a256 -c "$o/accepted-classroom.sha256" >"$o/post-reference.log"
            PYTHONPATH="$here" "$py" "$here/energy.py" r10 classroom
        else
            if grep -Ei 'kIOGPU|GPU Hang|Metal command buffer error|GPU reset|expired GPU slot' "$o"/reference-pairs/*.log(N) >/dev/null;then exit 76;fi
            echo 'Independent validation only after a missing reference'
            "$py" .integrate/pre8.py
        fi
        ;;
    ref-classroom)
        shasum -a256 -c "$o/accepted-classroom.sha256" >"$o/pre-reference.log"
        real_ref classroom
        shasum -a256 -c "$o/accepted-classroom.sha256" >"$o/post-reference.log"
        ;;
    ref-monster) real_ref monster ;;
    *) source .integrate/rest10.sh ;;
esac
if [[ "$1" == monster* || "$1" == classroom* ]] && [[ ! -s "$o/depth/cycles.json" && ! -s "$o/depth/cycles.log" ]] && (( $(slot_age) < 342 && $(date +%s) < INTEGRATED_STOP_AT - 218 ));then
    "$py" .integrate/count10.py || echo 'diagnostic-only Cycles histogram requires inspection'
fi
if [[ -s "$o/probes.sha256" && -f .integrate/tail10.sh ]] && (( $(slot_age) < 284 ));then
    source .integrate/tail10.sh
fi
