set -eu
o=../../neoblender-renderer/integrated/r11
py=../.nb-venv/bin/python3
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" "$o/independent/check.py"
/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 "$o/independent/streams.py"
"$py" "$o/independent/compare.py"
