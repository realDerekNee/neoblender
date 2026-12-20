"""Equivalence test for the corrected fuzz shader against the R8 audit head."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from prepare import ROOT,WORK,sha
sys.path.insert(0,str(ROOT/"bench/physics"))
from accept import execute,report,work,compile_probe

new="9536ff2de708c64cb764219a4c589afef4f9a85a"
name="p"+new[:10]
dest=WORK/"corrected/audit"
prior=ROOT/"target/r8/audit"
folder=ROOT/"target/r7/rough"
out=dest/"scan"

def measure():
    if int(Path(os.environ["NB_BENCH_LOCK"]).read_text())!=os.getppid():
        raise RuntimeError("missing FIFO lease")
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/"cycles").exists():
        (dest/"cycles").symlink_to(prior/"cycles")
    for key in ("physics","product","control"):
        execute(name,dest/name,[key],parent_lease=True)
    out.mkdir(exist_ok=True)
    with (out/"log").open("w") as f:
        subprocess.run([work/name,folder/"plan.json",out,"metal"],stdout=f,check=True,
                       env=dict(os.environ,NB_RENDER_CORE="1",NB_WAVEFRONT="1"))


def check():
    reference="pb1ff966b73"
    old="p168d461f76"
    rec=json.loads((prior/(old+".json")).read_text())[0]
    rec.update(ref=new,revision=new,binary=name,probe_sha256=sha(work/name))
    report(dest,rec)
    rows=list(csv.DictReader((dest/name/"summary.csv").open()))
    for r in rows:
        assert (r["common"],r["stress"],r["compared"],r["energy_passed"],r["clean"])==("45","6","9","True","True")
    old_phys=prior/old/"physics"/old
    new_phys=dest/name/"physics"/name
    pairs=[]
    for file in sorted(old_phys.glob("*.f32")):
        a,b=[np.fromfile(p/file.name,"<f4") for p in (old_phys,new_phys)]
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-7)
        pairs.append(float(np.abs(a-b).max()))
    assert pairs
    keys=[r["case"] for r in csv.DictReader((ROOT/"bench/physics/r8/measurements/scan.csv").open())]
    records=[]
    for k in keys:
        names=[p.name for p in folder.glob(k+"_*.f32")]
        assert names
        def read(d):
            return np.mean([np.fromfile(d/n,"<f4").astype(float) for n in sorted(names)],axis=0)
        y,x,base=read(folder),read(out),read(folder/reference)
        assert np.isfinite(x).all()
        records.append(dict(case=k,energy_pct=100*(x.mean()/y.mean()-1),
                            nrmse_pct=100*np.linalg.norm(x-y)/np.linalg.norm(y),
                            max_abs_vs_reference=float(np.abs(base-x).max())))
    blind=[r for r in records if r["case"].startswith("r")]
    sweep=[r for r in records if not r["case"].startswith("r")]
    comparison=list(csv.DictReader((WORK/"crosscheck.csv").open()))
    before=[r for r in comparison if r["abi"]=="port" and r["mode"]=="scan"]
    def good(r):
        return abs(float(r["delta_pct"]))<=2
    receipt=dict(port=rec,summary=rows,physics_pairs=len(pairs),physics_max_abs=max(pairs),
                 old_pass=sum(map(good,before)),corrected_pass=int(sum(abs(r["energy_pct"])<=2 for r in blind)),
                 sweep=int(sum(abs(r["energy_pct"])<=2 and r["nrmse_pct"]<=6 for r in sweep)),
                 max_abs_vs_reference=max(r["max_abs_vs_reference"] for r in records))
    print(receipt,flush=True)
    (dest/"proof.json").write_text(json.dumps(receipt,indent=2)+"\n")
    with (dest/"scan.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    assert len(before)==len(blind)==26 and receipt["old_pass"]==11
    assert receipt["corrected_pass"]==26 and len(sweep)==receipt["sweep"]==104

if __name__=="__main__":
    if "--build" in sys.argv:
        assert compile_probe(name,revision=new)=="native-r7"
    else:
        if "--collect" not in sys.argv: measure()
        check()
