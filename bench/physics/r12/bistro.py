"""Recompute the two distinct masked-luminance experiments from first-frame R11."""
import csv
import json
from pathlib import Path

D=Path(__file__).resolve().parent/"measurements"


def rows(name):
    with (D/name).open(newline="") as f:
        return list(csv.DictReader(f))


def metrics():
    light={r["engine"]:r for r in rows("bistro-energy.csv")}
    assert len(light)==3 and all(r["mode"]=="main" and r["region"]=="lit" and r["count"]=="228060" for r in light.values())
    def qualify(before,after,ref):
        a,b,r=map(float,[before,after,ref])
        return dict(before=a,after=b,reference=r,before_pct=100*(a/r-1),after_pct=100*(b/r-1),
                    absolute_gap_reduction_pct=100*(1-abs(b-r)/abs(a-r)))
    effect=qualify(*[light[k]["Y"] for k in ("Neo","Film","Cycles")])
    assert abs(effect["after"]/effect["before"]-5)<1.e-6
    scores={}
    for row in rows("bistro-color-to-value.csv"):
        assert row["stage"]=="raw"
        group=scores.setdefault(row["mode"]+"/"+row["region"],{})
        assert row["engine"] not in group
        group[row["engine"]]=row
    charts={}
    for key,group in scores.items():
        assert len({r["pixels"] for r in group.values()})==1
        data=qualify(*[group[k]["Y"] for k in ("color","scalar","Cycles")])
        charts[key]=dict(pixels=int(group["Cycles"]["pixels"]),**data)
    assert charts["main/lit"]["pixels"]==228060 and charts["main/lit"]["reference"]==effect["reference"]
    return dict(film=effect,rgba=charts)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    data=metrics()
    (D/"bistro.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(data["film"])
    for key in ("main/lit","main/right_patio","main/wall","direct/lit"):print(key,data["rgba"][key])
