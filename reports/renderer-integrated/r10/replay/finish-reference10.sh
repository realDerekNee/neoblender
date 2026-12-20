# Independent, untimed reference. No timed render is launched here.
set -eu
o=../../neoblender-renderer/integrated/r10
py=../.nb-venv/bin/python3
here=bench/integrated
b=target/production/classroom/int10
shasum -a256 -c "$o/accepted-classroom.sha256" >"$o/pre-reference-final.log"
[[ ! -f "$b/cycles_512r.p3.log" && ! -f "$b/cycles_512r.3.linear" && ! -s "$b/cycles_512r.json" ]]
"$py" .integrate/pre8.py
"$py" "$here/locked.py" production cycles classroom --profile scene --height 1080 --round int10 --passes 32r --chunks 4 --parts 4
"$py" "$here/locked.py" /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/production/verify_display.py -- "$b/cycles_512r.json"
shasum -a256 -c "$o/accepted-classroom.sha256" >"$o/post-reference.log"
cp -c "$b"/cycles_512r*.{json,png,log} "$o/production/classroom/"
shasum -a256 -c "$o/probes.sha256"
PYTHONPATH="$here" "$py" "$here/energy.py" r10 classroom
