"""Factor the 26 archived scenes by adapter, port and original launch flags."""
from pathlib import Path
import os,csv,json,sys,subprocess as sp,tempfile,hashlib
import numpy as np
from prepare import ROOT,WORK,sha
src=ROOT/"target/r7/rough"
plan=json.loads((src/"plan.json").read_text())
assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text())==os.getppid()
plan["cases"]={k:v for k,v in plan["cases"].items() if k.startswith("r")}
keys=list(dict.fromkeys(k.split("_")[0] for k in plan["cases"]))
assert len(keys)==26 and all(v["cycles"]==plan["cycles"] for v in plan["cases"].values())
env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
modes={"fuzz":{},"core":dict(NB_RENDER_CORE="1",NB_WAVEFRONT="0"),
       "scan":dict(NB_RENDER_CORE="1",NB_WAVEFRONT="1")}
rows=[]
with tempfile.TemporaryDirectory(dir=WORK) as d:
    tmp=Path(d)
    path=tmp/"plan.json"
    path.write_text(json.dumps(plan))
    for abi,binary in [("sss",WORK/"probe/audit9"),("port",ROOT/".audit/p168d461f76"),
                       ("audit",ROOT/".audit/pb1ff966b73")]:
        for mode,extra in modes.items():
            dest=tmp/(abi+mode)
            dest.mkdir()
            result=sp.check_output(["nice","-n","12",binary,path,dest,"metal"],env={**env,**extra},text=True)
            assert len(result.splitlines())==len(plan["cases"])
            errors=[]
            for k in keys:
                names=sorted(n for n in plan["cases"] if n.startswith(k+"_"))
                def mean(root):
                    return np.mean([np.fromfile(root/(n+".f32"),"<f4").astype(float) for n in names],axis=0)
                a,b=mean(dest),mean(src)
                assert np.isfinite(a).all() and b.mean()>0
                energy=100*(a.mean()/b.mean()-1)
                errors.append(energy)
                rows.append(dict(abi=abi,mode=mode,case=k,metal=a.mean(),ref=b.mean(),delta_pct=energy,
                           nrmse_pct=100*np.linalg.norm(a-b)/np.linalg.norm(b),
                           sha=hashlib.sha256(b"".join((dest/(n+".f32")).read_bytes() for n in names)).hexdigest()))
            print(abi,mode,"within 2%",sum(abs(v)<=2 for v in errors),rows[-26]["case"],rows[-26]["nrmse_pct"],flush=True)
with (WORK/"crosscheck.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
