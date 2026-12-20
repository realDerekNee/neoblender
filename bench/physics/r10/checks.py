"""Integrated renderer tests on the frozen measurement inputs. No other scene is inspected."""
import csv
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from project import HERE, WORK, R9, ARCH, REV, OUT, ROOT, PROBE, AUDIT, sha

sys.path.insert(0,str(HERE.parent))
from accept import execute, report
prior=ROOT/"target/r8"
rough=ROOT/"target/r7/rough"


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def leased():
    if int(Path(os.environ["NB_BENCH_LOCK"]).read_text())!=os.getppid():
        raise RuntimeError("Missing parent lease")


def gates(name=PROBE,output=OUT,collect=False):
    revision=(AUDIT/(name+".sha")).read_text().strip()
    if name==PROBE:
        assert revision==REV
    dest=WORK/"physics"
    dest.mkdir(exist_ok=True)
    if not (dest/"cycles").exists(): (dest/"cycles").symlink_to(prior/"audit/cycles")
    if not collect:
        leased()
        for profile in ("physics","product","control"):
            execute(name,dest/name,[profile],parent_lease=True)
    rec=dict(ref=revision,revision=revision,binary=name,probe_sha256=sha(AUDIT/name),
             adapter="native-r7",dark=False,mirror=False,profiles=["physics","product"])
    report(dest,rec)
    output.mkdir(exist_ok=True,parents=True)
    (output/"probe.json").write_text(json.dumps(rec,indent=2)+"\n")
    for p in (dest/name).glob("*.csv"):
        (output/p.name).write_bytes(p.read_bytes().replace(b"\r\n",b"\n"))


def scan(name=PROBE,output=OUT,collect=False):
    target=WORK/"scan"/name
    target.mkdir(exist_ok=True,parents=True)
    if not collect:
        leased()
        with (target/"log").open("w") as f:
            sp.run([AUDIT/name,rough/"plan.json",target,"metal"],stdout=f,check=True,
                   env=dict(os.environ,NB_RENDER_CORE="1",NB_WAVEFRONT="1"))
        data=[json.loads(s) for s in (target/"log").read_text().splitlines()]
        assert all(s["device"]=="metal" and s["denoiser"]=="none" for s in data if "device" in s)
    rows=[]
    for item in read(R9/"measurements/corrected/scan.csv"):
        key=item["case"]
        files=sorted(p.name for p in rough.glob(key+"_*.f32"))
        assert files
        def avg(base):
            return np.mean([np.fromfile(base/f,"<f4").astype(float) for f in files],axis=0)
        x,y=avg(target),avg(rough)
        assert np.isfinite(x).all() and x.shape==y.shape
        d=100*(x.mean()/y.mean()-1)
        n=100*np.linalg.norm(x-y)/np.linalg.norm(y)
        rows.append(dict(case=key,energy_pct=d,nrmse_pct=n,r9_energy_pct=item["energy_pct"],
                         r9_nrmse_pct=item["nrmse_pct"],energy_ok=abs(d)<=2,passed=abs(d)<=2 and n<=6))
    save(output/"scan.csv",rows)
    for random in (False,True):
        group=[r for r in rows if r["case"].startswith("r")==random]
        print("rough",len(group),sum(r["energy_ok"] for r in group),sum(r["passed"] for r in group),flush=True)


def node_cases():
    expected={v["case"]:v for v in read(R9/"measurements/nodes.csv")}
    assert len(expected)==89
    for short in expected:
        paths=[prior/"lastinput"/d/short for d in ("cases","expanded") if (prior/"lastinput"/d/short/"scene.json").is_file()]
        src,=paths
        ref=src/"verified-neo-0.aov"
        assert sha(ref)==expected[short]["after"]
        yield short,src,expected[short]


def nodes(binary,output,selection=(),preflight=False):
    sys.path[:0]=[str(ROOT.parent/"r9-mat"/p) for p in ("bench/material_nodes","bench/production")]
    from node_graph import Compiler
    import render
    from gates import assess
    render.BINARY=binary
    rows=[]
    errors={}
    for name,src,baseline in node_cases():
        if selection and name not in selection: continue
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            d=Path(tmp)/name
            d.mkdir()
            for f in src.iterdir():
                if f.suffix in (".bin",".rgba",".gz",".hdr",".dat",".tga",".npy") or f.name=="reference.json":
                    assert f.exists(),f
                    (d/f.name).symlink_to(f)
            spec=json.loads((src/"scene.json").read_text())
            graphs=[m["node_graph"] for m in spec["materials"].values() if m.get("node_graph")]
            for g in graphs:
                if any(v[0]=="wave" for v in g["ops"]):
                    c=Compiler(None,{})
                    c.ops,c.leaves=g["ops"],g["leaves"]
                    c.stabilize_wave_phases()
                    g.update(ops=c.ops,leaves=c.leaves)
            (d/"scene.json").write_text(json.dumps(spec))
            row=dict(case=name,graphs=len(graphs),input_sha=sha(d/"scene.json"),r9_energy_pct=baseline["energy_pct"],
                     r9_ratio=baseline["ratio"],r9_sha=baseline["after"],binary=sha(binary))
            if preflight:
                rows.append(row)
                continue
            leased()
            try:
                render.render(d,leased=True)
                images,_=render.score(d)
                result=assess(*images)
                x=images[2]
                old=np.fromfile(src/"verified-neo-0.aov","<f4",count=x.size,offset=8).reshape(x.shape).astype(float)
                row.update(**result,output_sha=sha(d/"neo-0.aov"),nrmse_vs_r9=100*np.linalg.norm(x-old)/np.linalg.norm(old))
            except Exception as e:
                errors[name]=str(e)[-900:]
                row.update(passed=False,error=type(e).__name__)
                print(name,errors[name][-300:],flush=True)
            rows.append(row)
            if len(errors)>=3 and len(set(errors.values()))==1:
                break
    print("nodes",len(rows),sum(r["graphs"]>0 for r in rows),sum(bool(r.get("passed")) for r in rows),flush=True)
    if not preflight:
        save(output/"nodes.csv",rows)
        if errors: (output/"node-errors.json").write_text(json.dumps(errors,indent=2)+"\n")
    assert len(rows)==(len(selection) if selection else 89)


if __name__=="__main__":
    if sys.argv[1:2]==["check"]:
        nodes(WORK/"integrated",OUT,preflight=True)
    elif sys.argv[1:2]==["nodes"]:
        nodes(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),sys.argv[4:])
    else:
        success=True
        for fn in (gates,scan,nodes):
            try:
                if fn==nodes:
                    if "--collect" not in sys.argv: fn(WORK/"integrated",OUT)
                else:
                    fn(collect="--collect" in sys.argv)
            except Exception:
                traceback.print_exc()
                success=False
        assert success
