"""Mesh identity check between two hb binaries: .glb + .obj of examples/*.hb and bench/eval/tasks/*/*.hb.
   python3 bench/mesh_identity.py <old hb> <new hb> [repo root]"""
import subprocess, sys, glob, os, tempfile
from pathlib import Path
OLD, NEW = sys.argv[1], sys.argv[2]
ROOT = Path(sys.argv[3] if len(sys.argv) > 3 else "/Users/stanmac2/flowith/.staging/hyperblend-src")
scripts = sorted(glob.glob(str(ROOT / "examples/*.hb"))) + sorted(glob.glob(str(ROOT / "bench/eval/tasks/*/*.hb")))
tmp = tempfile.mkdtemp(prefix="meshcmp_")
same = diff = err = 0
for sc in scripts:
    name = (Path(sc).parent.name + "_" + Path(sc).stem) if "/tasks/" in sc else Path(sc).stem
    outs = {}
    for tag, hb in (("old", OLD), ("new", NEW)):
        os.makedirs(f"{tmp}/{tag}", exist_ok=True)
        g, o = f"{tmp}/{tag}/{name}.glb", f"{tmp}/{tag}/{name}.obj"
        r = subprocess.run([hb, "eval", sc, "--out", g, "--out", o], cwd=Path(sc).parent, capture_output=True, text=True)
        outs[tag] = (r.returncode, open(g, "rb").read() if r.returncode == 0 else r.stderr[-200:], open(o, "rb").read() if r.returncode == 0 else b"")
    if outs["old"][0] or outs["new"][0]:
        if outs["old"][0] == outs["new"][0]: same += 1
        else: err += 1; print("ERRDIFF", name, outs["old"][0], outs["new"][0])
    elif outs["old"][1:] == outs["new"][1:]: same += 1
    else: diff += 1; print("DIFF", name)
print(f"{len(scripts)} scripts: identical {same}, differ {diff}, error-status differs {err}")
