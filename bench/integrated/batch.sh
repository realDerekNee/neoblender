#!/bin/zsh
# Enqueue each render separately. A short group can also share a parent FIFO ticket.
set -eu
here=bench/integrated
py=../.nb-venv/bin/python3
round=$1
group=$2
unset INTEGRATED_LOCK_OWNER
if [[ -f ../../.gpu-bench.lock && "$(<../../.gpu-bench.lock)" == "$PPID" ]]; then
    parent=$(ps -p "$PPID" -o command=)
    if [[ "$parent" != *"gpu_lock.py run -- "* && "$parent" != *"gpu-lock.sh --run "* ]]; then
        echo 'Expected the FIFO runner as the parent, refusing nested acquisition' >&2
        exit 2
    fi
    export INTEGRATED_LOCK_OWNER=$PPID
fi
echo "$(date) start $group owner=${INTEGRATED_LOCK_OWNER:-per-command}"
case $group in
    linear) "$py" "$here/energy.py" "$round" stills ;;
    linear-rest) "$py" "$here/energy.py" "$round" volume production ;;
    physics) "$py" "$here/physical.py" "$round" metal metal-sharp metal-reference motion ;;
    phone_dark|perfume_glass|speaker_light)
        "$py" "$here/stills.py" "$round" "$group"
        "$py" "$here/energy.py" "$round" "$group" ;;
    products) "$py" "$here/stills.py" "$round" phone_dark perfume_glass speaker_light ;;
    actual) "$py" "$here/stills.py" "$round" actual ;;
    speaker) "$py" "$here/stills.py" "$round" speaker_light ;;
    water) "$py" "$here/stills.py" "$round" water ;;
    water-cy) "$py" "$here/stills.py" "$round" water-cycles ;;
    stability) "$py" "$here/stability.py" "$round" native ;;
    motion) "$py" "$here/phone.py" "$round" movie
            "$py" "$here/phone.py" "$round" mid
            "$py" "$here/stability.py" "$round" native ;;
    classroom|monster)
        for engine in cycles neo; do
            budgets=32
            if [[ "$engine" == neo ]]; then budgets=32,64,128; fi
            "$py" "$here/locked.py" production "$engine" "$group" --profile audit --round "int${round#r}" --height 1080 --passes "$budgets" --runs 3
        done ;;
    classroom-ref|monster-ref)
        scene=${group%-ref}
        "$py" "$here/locked.py" production cycles "$scene" --profile audit --round "int${round#r}" --height 1080 --passes 32r --chunks 4 --parts 4
        "$py" "$here/locked.py" /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "target/production/$scene/int${round#r}/cycles_512r.json" ;;
    film-0|film-1|film-2|film-3|film-join) "$py" "$here/film_parts.py" "$round" "${group#film-}" ;;
    film-score) "$py" "$here/stability.py" "$round" cycles ;;
    film-control) "$py" "$here/phone.py" "$round" delivery 96 ;;
    capture) "$py" "$here/locked.py" production capture classroom monster --height 1080 --round "int${round#r}" ;;
    volume) "$py" "$here/volume.py" "$round" native ;;
    volref) "$py" "$here/volume.py" "$round" reference score ;;
    *) echo "No such group: $group" >&2; exit 2 ;;
esac
echo "$(date) end $group"
