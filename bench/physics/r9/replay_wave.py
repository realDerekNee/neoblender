"""Re-export the animated Wave, check raw frame identity, then time the candidate."""
from pathlib import Path
import os
import sys
import json
import numpy as np

from prepare import ROOT, WORK, sha
from wave_time import run

checkout, executable, r8, dest = (Path(v).resolve() for v in sys.argv[1:5])
sys.path.insert(0, str(checkout/"bench/material_nodes"))
import animation, render, replay
assert not animation.lease() and int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) == os.getppid()
animation.BINARY = render.BINARY = executable
dest.mkdir(exist_ok=False)
src = dest/"frames"
animation.evaluate(r8/"anim/wave.blend",src,range(1,13),192,64)
for i in range(1,13):
    key = f"{i:06d}"
    d = src/key
    before = r8/"lastinput/frames"/key
    for name in ("cycles42.npy","cycles83.npy","reference.json"):
        (d/name).symlink_to(before/name)
    for name in ("geometry.bin","overlay.bin","attr0.rgba"):
        assert sha(d/name)==sha(before/name)
    def parse(path):
        spec = json.loads((path/"scene.json").read_text().replace(str(path),"@"))
        graph = spec["materials"]["Displacement"].pop("node_graph")
        ops = graph["ops"]
        wave, = [op for op in ops if op[0]=="wave"]
        phase = ops[wave[2][-1]]
        return spec,phase,len(ops)
    a,b=parse(before),parse(d)
    assert a[0] == b[0] and a[1][3] == b[1][3] and b[1][1] == int(i == 1) and b[2] == 14
replay.replay(src,dest/"compiled","1")
rows=json.loads((dest/"compiled/comparison.json").read_text())
for row in rows:
    frame = f"{row['frame']:06d}/frame-0.aov"
    a,b = r8/"anim/verified/compiled"/frame,dest/"compiled"/frame
    row.update(prior=sha(a),candidate=sha(b))
    row["max_abs_r8"]=float(np.max(np.abs(np.fromfile(a,"<f4",offset=8)-np.fromfile(b,"<f4",offset=8))))
    print(row["frame"], row["passed"], row["max_abs_r8"],flush=True)
(dest/"identity.json").write_text(json.dumps(rows,indent=2)+"\n")
assert len(rows)==12 and all(row["passed"] and row["max_abs_r8"]<=1e-5 for row in rows)
os.environ.pop("NB_COMPILE_NODES",None)
# Interleave both versions inside one FIFO lease. Each block has
# two starts per order for each mode, including all process launches.
for i,label in enumerate(("r8","r9","r9","r8","r9","r8","r8","r9")):
    before = label=="r8"
    run(checkout, (r8/"verified").resolve() if before else executable,
        r8/"lastinput/frames" if before else src,dest/f"{i}-{label}.csv",2)
