#!/bin/bash
# Run at the root of a clean worktree after build.sh, with Python 3.11+.
set -euo pipefail
p="${PYTHON:-.experiment/venv/bin/python}"
r=reports/video-10x
if [[ -e .experiment/runs.jsonl ]]; then
    echo "Results already exist. Use a fresh worktree to avoid mixing benchmark sessions." >&2
    exit 1
fi
for s in interior perfume; do
    "$p" "$r/bench.py" run "$s" ref
    "$p" "$r/check_refs.py" "$s" | tee -a .experiment/reference-verify.log
done
for s in interior perfume; do
    keys=(d1 d2 d3 d4 d5 d8 d12 d24 i4 i8)
    if [[ "$s" == interior ]]; then
        extra=(i16 k2-3-1.0 k2-5-1.0 k2-8-1.0 k2-16-1.1 k3-8-1.0 k3-8-1.15 k3-12-1.0 k3-12-1.1
               k3-16-1.0 k3-16-1.1 k3-24-1.25 k4-32-1.25 k3-10-1.25 k3-12-1.2
               k3-12-1.15 k3-14-1.1 k3-14-1.15 k3-8-1.4 k3-9-1.35 k2-1-1.0)
        main=k3-10-1.3
        balanced=k3-10-1.1
        fast=k2-2-1.0
    else
        extra=(c4 k1-6-1.0 k1-16-1.0 k1-20-1.1 k1-24-1.1 k1-32-1.25 k1-48-1.4 k1-64-1.25)
        main=k1-12-1.0
        balanced=k1-8-1.0
        fast=k1-4-1.0
    fi
    all=("${keys[@]}" "${extra[@]}" "$main" "$balanced" "$fast")
    "$p" "$r/bench.py" run "$s" "${all[@]}"
    "$p" "$r/bench.py" trials "$s" d4 "$balanced" d1 "$fast" d12
    if [[ "$s" == interior ]]; then
        "$p" "$r/bench.py" trials "$s" k2-1-1.0
    fi
    "$p" "$r/bench.py" trials "$s" d4 "$main"
    "$p" "$r/bench.py" measure "$s" "${all[@]}"
    "$p" "$r/compare.py" "$s" d4 "$main"
done
"$p" "$r/summarize.py" --save
"$p" "$r/plot.py"
"$p" "$r/local.py"
"$p" "$r/bench.py" stress both
"$p" "$r/reliability.py"
cp .experiment/reference-verify.log "$r/references.txt"
