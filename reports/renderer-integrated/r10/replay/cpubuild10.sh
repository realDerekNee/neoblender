set -eu
o=../../neoblender-renderer/integrated/r10
py=../.nb-venv/bin/python3
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
date
"$py" .integrate/r6gate10.py build cpu > "$o/post-r6/cpu.log" 2>&1 || { tail -12 "$o/post-r6/cpu.log";exit 1; }
date
"$py" bench/integrated/physical.py r10 build cpu-reference > "$o/probes.log" 2>&1 || { tail -15 "$o/probes.log";exit 1; }
date
p=.integrate/r10/.audit
ls "$p" |head -20
shasum -a 256 .integrate/r6-r10/.audit/integrated10 "$p"/{candidate,video-10x-motion,video-denoise-motion} "$p"/target/release/examples/{production,gpu_bench,volume_frames} >"$o/probes.sha256"
