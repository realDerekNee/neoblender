#!/bin/zsh
set -eu
py=../.nb-venv/bin/python3
o=../../neoblender-renderer/integrated/r9
"$py" "$o/production_audit.py"
"$py" "$o/costs.py"
for s in production product;do "$py" bench/integrated/measure.py r9 "$s" > "$o/metrics-$s.log";done
if [[ -s "$o/stills/water-cycles/result.json" ]];then "$py" bench/integrated/measure.py r9 water > "$o/metrics-water.log";fi
"$py" bench/integrated/summary.py r9
"$py" "$o/diagnose.py"
"$py" "$o/budget.py"
"$py" "$o/check_tests.py"
"$py" "$o/queue_stats.py"
