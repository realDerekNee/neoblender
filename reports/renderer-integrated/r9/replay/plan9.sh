function real_scene {
    local s="$1"
    local base="target/production/$s/int9"
    export NB_CORE_DIAGNOSTICS=encoders
    [[ -s "$base/capture_scene.json" ]] || "$py" "$here/locked.py" production capture "$s" --height 1080 --round int9
    [[ -s "$base/cycles_32.json" ]] || "$py" "$here/locked.py" production cycles "$s" --profile scene --height 1080 --round int9 --passes 32 --runs 3
    [[ -s "$base/neo_32.json" ]] || "$py" "$here/locked.py" production neo "$s" --profile scene --height 1080 --round int9 --passes 32 --runs 3
    "$py" .integrate/profile9.py r9 "$s"
    unset NB_CORE_DIAGNOSTICS
    mkdir -p "$o/production/$s"
    cp -c "$base"/{capture_scene,cycles_32,neo_32}.{log,json} "$base"/{cycles_32,neo_32}.png "$o/production/$s/"
}
function real_ref {
    local s="$1"
    local base="target/production/$s/int9"
    "$py" "$here/locked.py" production cycles "$s" --profile scene --height 1080 --round int9 --passes 32r --chunks 4 --parts 4
    "$py" "$here/locked.py" /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "$base/cycles_512r.json"
    cp -c "$base"/cycles_512r*.{json,png,log} "$o/production/$s/"
    PYTHONPATH="$here" "$py" "$here/energy.py" r9 "$s"
}
case "$1" in
    monster-cost) "$py" .integrate/diagnostic9.py r9 monster ;;
    classroom*|monster*)
        s=${1%%-*}
        real_scene "$s"
        if (( $(slot_age) < 161 && $(date +%s) < INTEGRATED_STOP_AT - 265 )); then real_ref "$s"; fi ;;
    ref-classroom|ref-monster) real_ref "${1#ref-}" ;;
    test-classroom)
        real_scene classroom
        if (( $(slot_age) < 128 ));then real_ref classroom;fi ;;
    *) source .integrate/rest9.sh ;;
esac
