set -e
export HB_BIN=$PWD/target/release/neoblender HBPROBE_BIN=$PWD/target/release/hbprobe HB_EVAL_BPY_PYTHON=$PWD/.integrate/bpy-python
export PYTHONPATH="$PWD/../nb-integrated/.integrate/pydeps:$PWD/bench/eval:$PWD/bench/volume/v2" RAYON_NUM_THREADS=2
for suite in bench/core bench/caustics bench/production bench/volume/v5 bench/video_denoise bench/eval/tests reports/video-10x/round3 reports/video-10x/round10 reports/video-10x/round12 reports/video-10x/round13 bench/integrated; do
 echo "$suite"
 ../.nb-venv/bin/python3 -m unittest discover -s "$suite"
done
../.nb-venv/bin/python3 bench/volume/sampling_test.py
