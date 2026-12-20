"""Repeat the R8 non-regression probes under a single parent lease."""
import csv,sys,json,os,subprocess
import numpy as np
from pathlib import Path
from prepare import ROOT, WORK, sha
sys.path.insert(0,str(ROOT/"bench/physics"))
from accept import execute, report, work

def compare(actual,original):
    a={f.name:sha(f) for f in actual.glob("*.f32")}
    b={f.name:sha(f) for f in original.glob("*.f32")}
    assert a and a==b,(len(a),len(b),[k for k in a if a[k]!=b.get(k)][:4])
    return len(a)

if __name__=="__main__":
    collect = "--collect" in sys.argv
    if not collect:
        assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text())==os.getppid()
    prior=ROOT/"target/r8/audit"
    dest=WORK/"audit"
    dest.mkdir(exist_ok=True)
    if not (dest/"cycles").exists():
        (dest/"cycles").symlink_to(prior/"cycles")
    checks={}
    for name in ("pb1ff966b73","p168d461f76"):
        rec,=json.loads((prior/(name+".json")).read_text())
        assert sha(work/name)==rec["probe_sha256"]
        item=checks[name]=dict(binary=rec["probe_sha256"],revision=rec["revision"])
        for key in ("physics","product","control"):
            if not collect:
                execute(name,dest/name,[key],parent_lease=True)
        report(dest,rec)
        item["summary"]=list(csv.DictReader((dest/name/"summary.csv").open()))
        for row in item["summary"]:
            assert (row["common"],row["stress"],row["spatial"],row["energy_passed"],row["clean"])==("45","6","7","True","True")
        for key in ("physics","product","control"):
            item[key+"_identical"]=compare(dest/name/key/name,prior/name/key/name)
        print(item,flush=True)
    folder=ROOT/"target/r7/rough"
    name="pb1ff966b73"
    out=dest/"scan"
    out.mkdir(exist_ok=True)
    if not collect:
        with (out/"log").open("w") as f:
            subprocess.run([work/name,folder/"plan.json",out,"metal"],stdout=f,check=True,
                       env=dict(os.environ,NB_RENDER_CORE="1",NB_WAVEFRONT="1"))
    plan=json.loads((folder/"plan.json").read_text())["cases"]
    keys=[r["case"] for r in csv.DictReader((ROOT/"bench/physics/r8/measurements/scan.csv").open())]
    changed=[]
    for key in plan:
        f=key+".f32"
        old,new=(np.fromfile(p/f,"<f4") for p in (folder/name,out))
        assert np.all(np.isfinite(new))
        if not np.array_equal(old,new):
            assert key.startswith("r") and np.max(np.abs(new-old)) < 1e-8
            changed.append(dict(frame=key,values=int(np.count_nonzero(old!=new)),
                                max_abs=float(np.max(np.abs(new-old)))))
    checks["input_pairs"]=len(plan)
    checks["rounding"]=changed
    checks["scan_identical"]=len(plan)-len(changed)
    scores=[]
    for case in keys:
        parts=[k for k in plan if k.startswith(case+"_")]
        def avg(d):
            return np.mean([np.fromfile(d/(p+".f32"),"<f4").astype(float) for p in parts],axis=0)
        y,x=avg(folder),avg(out)
        scores.append(dict(case=case,energy_pct=100*(x.mean()/y.mean()-1),
                           nrmse_pct=100*np.linalg.norm(x-y)/np.linalg.norm(y)))
    scan=[r for r in scores if not r["case"].startswith("r")]
    assert len(scan)==104 and all(abs(r["energy_pct"])<=2 and r["nrmse_pct"]<=6 for r in scan)
    checks["sweep"]=len(scan)
    with (dest/"scan.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=scores[0],lineterminator="\n")
        w.writeheader()
        w.writerows(scores)
    checks["scan_source_sha"]=sha(ROOT/"bench/physics/r8/measurements/scan.csv")
    print("roughness",checks["scan_identical"],flush=True)
    (dest/"guard.json").write_text(json.dumps(checks,indent=2)+"\n")
