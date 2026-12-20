set -eu
wd=$PWD
py=$wd/../.nb-venv/bin/python3
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$wd/bench/volume/v9:$wd/bench/volume/v8:$wd/bench/volume/v7:$wd/bench/volume/v5:$wd/bench/volume/v4:$wd/bench/volume/v3:$wd/bench/volume/v2:$wd/bench/core
cd .integrate/volume9-check
"$py" "$wd/bench/volume/v9/test_gate9.py" -v
