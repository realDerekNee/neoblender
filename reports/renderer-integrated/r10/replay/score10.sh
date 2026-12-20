#!/bin/zsh
set -eu
p=../.nb-venv/bin/python3
o=../../neoblender-renderer/integrated/r10
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$p" "$o/input_recheck.py"
"$p" "$o/production_audit.py"
"$p" "$o/costs.py"
for section in production product;do "$p" bench/integrated/measure.py r10 "$section" >"$o/metrics-$section.log";done
if [[ -s "$o/stills/water-cycles/result.json" ]];then "$p" bench/integrated/measure.py r10 water >"$o/metrics-water.log";fi
if [[ -s "$o/volume/native.json" && -s "$o/volume/reference-2048.png" ]];then "$p" bench/integrated/volume.py r10 score >"$o/metrics-volume.log";fi
"$p" bench/integrated/summary.py r10
"$p" "$o/diagnose.py"
"$p" "$o/budget.py"
if [[ -s "$o/depth/cycles.json" || -s "$o/profile/classroom/cost_histogram.json" ]];then "$p" "$o/depth/report.py";fi
if [[ -s "$o/workspace.log" ]];then "$p" "$o/check_tests.py";fi
"$p" "$o/depth/aliases.py"
"$p" "$o/depth/compare.py"
"$p" "$o/queue_stats.py"
