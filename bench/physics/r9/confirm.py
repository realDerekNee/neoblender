"""Check recorded R8 inputs without modifying the source, images or branch."""
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import numpy as np

from prepare import ROOT, WORK, sha

prior=ROOT/"target/r8"
module=Path(sys.argv[1]).resolve()
candidate=Path(sys.argv[2]).resolve()
sys.path[:0]=[str(module/"bench/material_nodes"),str(module/"bench/production")]
import render
from gates import assess
from node_graph import Compiler


def write(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def diff(old, new):
    a,b=[np.fromfile(p,"<f4",offset=8).astype(float) for p in (old,new)]
    assert a.shape == b.shape and np.all(np.isfinite(b))
    return dict(before=sha(old),after=sha(new),max_abs=float(np.max(np.abs(a-b))),
                nrmse_pct_vs_r8=100*np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-20))


def load(src, out, nodes=False):
    out.mkdir()
    for f in src.iterdir():
        if f.suffix in (".bin",".rgba",".gz",".hdr",".dat",".tga",".npy") or f.name=="reference.json" or (
                f.name.startswith("map") and f.suffix==".png" and not nodes):
            (out/f.name).symlink_to(f)
    spec=json.loads((src/"scene.json").read_text())
    if nodes:
        # Apply the new terminal compiler pass to the archived Blender output.
        for m in spec["materials"].values():
            g=m.get("node_graph")
            if not g or not any(v[0]=="wave" for v in g["ops"]):
                continue
            c=Compiler(None,{})
            c.ops,c.leaves=g["ops"],g["leaves"]
            assert c.ops[:2]==[["constant",0,[],[[v]*4]] for v in (0,1)]
            c.stabilize_wave_phases()
            g.update(ops=c.ops,leaves=c.leaves)
    (out/"scene.json").write_text(json.dumps(spec))
    return spec


def nodes():
    render.BINARY=candidate
    rows=[]
    for folder in ("cases","expanded"):
        for path in sorted((prior/"lastinput"/folder).glob("*/scene.json")):
            d=path.parent
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                out=Path(tmp)/d.name
                load(d,out,True)
                render.render(out,leased=True)
                images,_=render.score(out)
                result=diff(d/"verified-neo-0.aov",out/"neo-0.aov")
                rows.append(dict(case=d.name,**assess(*images),**result))
    write(WORK/"nodes.csv",rows)
    print(len(rows),sum(r["passed"] for r in rows),max(r["max_abs"] for r in rows))
    assert len(rows)==89 and all(r["passed"] for r in rows)


def scenes():
    rows=[]
    for name in ("classroom","monster","flat","cloth26","d110"):
        hero=name=="d110"
        src=prior/"neo64/actual-rr-hair" if hero else prior/"real"/name
        binary=candidate if hero else prior/"still4"
        tag="h512" if hero else "still4"
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            out=Path(tmp)/name
            spec=load(src,out)
            job=dict(out=str(out),height=spec["height"],ref=True,probe=True,runs=2,
                     spp=512 if hero else 8 if name=="cloth26" else 96,
                     seed=117 if hero else 42,tag="repeat")
            env=dict(os.environ,NB_DUMP_AOV=str(out/"probe"),NB_RENDER_CORE="1",NB_ADAPTIVE="0")
            if hero:
                env.update(NB_STILL_GLOBAL_LIGHTS="0",NB_R8_PASS="0")
            else:
                job.update(profile="scene",name="cloth" if name=="cloth26" else name)
            text=sp.check_output(["nice","-n","12",binary,json.dumps(job)],env=env,stderr=sp.STDOUT,text=True)
            result,=[json.loads(s[7:]) for s in text.splitlines() if s.startswith("RESULT ")]
            assert result["device"]=="metal" and result["denoiser"]=="none" and "Metal retry" not in text
            for i,seed in enumerate(result["seeds"]):
                change=diff(src/f"{tag}-{i}.aov",out/f"repeat-{i}.aov")
                rows.append(dict(scene=name,binary=sha(binary),seed=seed,spp=job["spp"],**change))
                print(name,seed,change["max_abs"],change["nrmse_pct_vs_r8"],flush=True)
        write(WORK/"scenes.csv",rows)
    assert len(rows)==10 and all(r["nrmse_pct_vs_r8"]<0.001 for r in rows)


if __name__=="__main__":
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text())==os.getppid()
    (nodes if sys.argv[3]=="nodes" else scenes)()
