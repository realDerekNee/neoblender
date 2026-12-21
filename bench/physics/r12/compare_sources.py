"""Join per-step control runs. Nothing in this module renders or updates the renderer."""
import os
from pathlib import Path

from freeze import D,FROZEN,PROD,PREV,sha,dump,git
from compare import read,save,js

R30=Path(os.environ.get("P30","/Users/derek/Documents/NeoBlender-production/round30"))
R11=PREV/"measurements"/PROD[:12]


def gather():
    provenance={}
    mapping=read(R30/"revision-map.csv")
    steps=read(R11/"steps.csv")
    control=read(R30/"tests.csv")
    assert len(steps)==len(mapping)==len(control)==6
    assert steps[-1]["revision"]==PROD
    build=js(D/"build.json")
    assert build["commit"]==FROZEN
    assert steps[0]["probe_sha256"]==build["binaries"]["p"+FROZEN[:10]]
    for s,a,b in zip(steps,mapping,control,strict=True):
        assert s["adapter_sha256"]==build["adapter"]
        assert s["revision"]==a["delivered_candidate"]
        assert s["production"]==a["bench/production"] and s["crates"]==a["crates"]
        assert b["revision"]==a["measured"] and b["label"]==a["label"]
        for name in ["crates","bench/production","Cargo.toml","Cargo.lock"]:
            assert git("rev-parse",s["revision"]+":"+name)==a[name]
    for d,f in [(D,"cycles.csv"),(R11,"cycles.csv")]:
        controls={k:next(r for r in read(d/f) if r["profile"]=="product" and r["case"]==k)
                  for k in ("port2","port60")}
        expected=control[0 if d==D else -1]
        assert all(float(expected[k])==float(r["nrmse_pct"]) and r["spp_per_seed"]=="512"
                   for k,r in controls.items())
    for src,name in [(R30,"tests.csv"),(R30,"revision-map.csv"),(R11,"steps.csv"),(R11,"glass.csv"),
                     (R11,"glass-seeds.csv"),(R11,"boundary.csv"),(R11,"cycles.csv")]:
        file=src/name
        out=("r11-" if src==R11 else "r30-")+name
        (D/out).write_bytes(file.read_bytes().replace(b"\r\n",b"\n"))
        provenance[out]=dict(source=src.name+"/"+name,original_sha256=sha(file),table_sha256=sha(D/out))
    dump(D/"controls.json",dict(freeze=FROZEN,production_candidate=PROD,tables=provenance))
    print("Matched R30 source and test fingerprints against R11 and both R12 endpoints",len(control))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    gather()
