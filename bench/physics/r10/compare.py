"""Cross-check published R9 vs R10 per scene. Never replace a two-seed score."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from project import R9, OUT, ROOT, REV, PROBE, sha

OLD = R9/"measurements/corrected"
BASE = ROOT/"target/r9/corrected/audit/p9536ff2de7"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def js(path):
    return json.loads(path.read_text())


def index(path,fields=("case",)):
    rows=read(path)
    d={tuple(r[f] for f in fields):r for r in rows}
    assert len(d)==len(rows)
    return d


def triggers(row):
    if row["status"].startswith("black"): return row["status"]
    flags=[n for n,col,limit in (("energy","delta_pct",2),("spatial","nrmse_pct",6),("clamp","clip_gap_pp",1))
           if abs(float(row[col]))>limit]
    assert (not flags)==(row["status"]=="pass")
    return "+".join(flags) or "ok"


def compare(key,now=OUT):
    a,b=[index(p/f"{key}.csv") for p in [OLD,now]]
    before,after=[js(p/f"{key}.json") for p in [OLD,now]]
    assert list(a)==list(b) and len(b)==1000
    for name in ["generator","seeds","scenes.py","paired.py","reference.py","prepare.py","accept.py"]:
        assert before["signature"][name]==after["signature"][name]
    if now!=OLD:
        assert after["signature"]["renderer"]==REV
        assert after["signature"][PROBE]==js(OUT/"source.json")["hash"][PROBE]
    first=before["receipts"][0]
    for z in [before,after]:
        assert not z["missing"] and not z["todo"]
        for r in z["receipts"]:
            assert (r["blender"],r["settings"])==(first["blender"],first["settings"])
    names=["index","family","unit","shape","seed","node","roughness","side","lights","fog","hdri","dof","motion","alpha"]
    rows=[]
    for k,old in a.items():
        r=b[k]
        assert all(r[n]==old[n] for n in names) and r["final"]=="1"
        if r["status"]==old["status"]: move="same"
        elif "black" in r["status"]+old["status"]: move="black_changed"
        elif r["status"]=="pass": move="gained"
        elif old["status"]=="pass": move="lost"
        else: move="severity"
        changed_budget=r["spp"]!=old["spp"]
        same=lambda channel:"spp" if changed_budget else ("same" if r[channel+"_digest"]==old[channel+"_digest"] else "different")
        rows.append(dict(case=r["case"],node=r["node"],move=move,r9=old["status"],r10=r["status"],
                         r9_reason=triggers(old),r10_reason=triggers(r),r9_spp=old["spp"],r10_spp=r["spp"],
                         cycles=same("cycles"),metal=same("neo"),
                         **{lab+"_"+col:x[col] for col in ["delta_pct","nrmse_pct","clip_gap_pp","neo_half_error_pct","cycles_half_error_pct"] for lab,x in [("r9",old),("r10",r)]}))
    imgs={r["image"] for r in b.values() if r["image"]}
    with ZipFile(now/f"{key}-failed.zip") as z:
        assert imgs=={f for f in z.namelist() if f.endswith(".png")} and z.testzip() is None
    report=dict(r9=before["final"],r10=after["final"],transition=Counter(r["move"] for r in rows),
                cycles=Counter(r["cycles"] for r in rows),metal=Counter(r["metal"] for r in rows),
                flags=Counter(r["r10_reason"] for r in rows),
                lost=[r["case"] for r in rows if r["move"]=="lost"],
                gained=[r["case"] for r in rows if r["move"]=="gained"],
                strong=[r["case"] for r in rows if r["r10"]=="strong"],
                material={n:Counter(r["move"] for r in rows if r["node"]==n) for n in sorted({r["node"] for r in rows})})
    print(key,report["r10"],report["transition"],report["cycles"],report["metal"],flush=True)
    if now!=OLD:
        save(now/f"{key}-vs-r9.csv",rows)
        (now/f"{key}-vs-r9.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def checks(now=OUT):
    rows=[]
    for name,n,fields,col in [("checks",90,("run","check"),"value"),("needle",12,("run","check"),"value"),
                               ("cycles",18,("profile","case"),"delta_pct")]:
        a,b=[index(p/(name+".csv"),fields) for p in [BASE,now]]
        assert a.keys()==b.keys() and len(b)==n
        for k,ref in a.items():
            r=b[k]
            row=dict(suite=name,profile=k[0],case=k[1],r9=ref[col],r10=r[col],old_pass=ref["passed"],new_pass=r["passed"])
            if name=="cycles":
                for f in ["nrmse_pct","spatial_passed","clip_gap_pp"]:
                    row.update({"r9_"+f:ref[f],"r10_"+f:r[f]})
            rows.append(row)
    if now!=BASE: save(now/"checks-vs-r9.csv",rows)
    print("gate counts",Counter((r["suite"],r["old_pass"],r["new_pass"]) for r in rows))
    print("fixed-budget spatial misses",[r["case"] for r in rows if r.get("r10_spatial_passed")=="False"])


if __name__=="__main__":
    for arg in sys.argv[1:] or ["r5","r6","checks"]:
        if arg=="test":
            for key in ["r5","r6"]:
                assert compare(key,OLD)["transition"]=={"same":1000}
            checks(BASE)
        elif arg=="checks": checks()
        else: compare(arg)
