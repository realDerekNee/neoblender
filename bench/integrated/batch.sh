#!/bin/zsh
# The only entry point for a batch is the workspace's unmodified gpu-lock.sh.
set -eu
here=bench/integrated
py=../.nb-venv/bin/python3
round=$1
group=$2
if [[ "$(<../../.gpu-bench.lock)" != "$PPID" ]]; then
    echo 'Run under neoblender-renderer/tools/gpu-lock.sh' >&2
    exit 2
fi
export INTEGRATED_LOCK_OWNER=$PPID
echo "$(date) start $group lock=$PPID"
case $group in
    linear) "$py" "$here/energy.py" "$round" stills ;;
    linear-rest) "$py" "$here/energy.py" "$round" volume production ;;
    physics) "$py" "$here/physical.py" "$round" metal metal-sharp metal-reference motion ;;
    products) "$py" "$here/stills.py" "$round" core cycles fixed128 ;;
    actual) "$py" "$here/stills.py" "$round" actual ;;
    speaker) "$py" "$here/stills.py" "$round" fixed256 ;;
    water) "$py" "$here/stills.py" "$round" water ;;
    water-cy) "$py" "$here/stills.py" "$round" water-cycles ;;
    stability) "$py" "$here/stability.py" "$round" native ;;
    motion) "$py" "$here/phone.py" "$round" movie
            "$py" "$here/phone.py" "$round" mid
            "$py" "$here/stability.py" "$round" native ;;
    capture) "$py" "$here/locked.py" production capture classroom monster --height 1080 --round "int${round#r}" ;;
    volume) "$py" "$here/volume.py" "$round" native ;;
    volref) "$py" "$here/volume.py" "$round" reference score ;;
    *) echo "No such group: $group" >&2; exit 2 ;;
esac
echo "$(date) end $group"
