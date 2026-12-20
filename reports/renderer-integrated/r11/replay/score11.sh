#!/bin/zsh
set -eu
p=../.nb-venv/bin/python3
o=../../neoblender-renderer/integrated/r11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$p" "$o/input_recheck.py" >"$o/input-recheck.log"
"$p" "$o/production_audit.py"
for section in production product;do "$p" bench/integrated/measure.py r11 "$section" >"$o/metrics-$section.log";done
zsh .integrate/cross11.sh >"$o/independent/cross.log"
if [[ -s "$o/stills/water-cycles/result.json" ]];then "$p" bench/integrated/measure.py r11 water >"$o/metrics-water.log";fi
if [[ -s "$o/volume/native.json" && -s "$o/volume/reference-2048.png" ]];then "$p" bench/integrated/volume.py r11 score >"$o/metrics-volume.log";fi
"$p" bench/integrated/summary.py r11
"$p" "$o/diagnose.py"
"$p" "$o/budget.py"
if [[ -s "$o/workspace.log" ]];then "$p" "$o/check_tests.py";fi
"$p" "$o/anim/verify.py"
"$p" "$o/queue_stats.py"
"$p" "$o/cost_review.py"
