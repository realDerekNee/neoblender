"""Check complete runs against the pinned cohort. A low-spp miss stays a miss at 64."""
import csv
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from campaign import DATA, FUZZ, PROFILES, draw, restored, signature, sha

OUT = Path(__file__).resolve().parent/"measurements"
OUT.mkdir(exist_ok=True)

def write(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def counts(rows):
    n=Counter(r["status"] for r in rows)
    valid=len(rows)-n["black-both"]
    return dict(n=len(rows),usable=valid,passed=n["pass"],near_noise=n["resample"],
                strong=n["strong"],black_both=n["black-both"],black_one=n["black-one"],
                rate_pct=100*n["pass"]/valid if valid else None)

def proof(cases, key, complete):
    paths=sorted((DATA/key).glob("*/*.json"))
    if not paths:
        assert not complete
        return
    receipts=[]
    for path in paths:
        d=json.loads(path.read_text())
        assert d.pop("signature")==signature()
        batch=d.pop("rows")
        receipts.append(dict(**d,first=batch[0]["case"],n=len(batch),digest=sha(path)))
    low,high=(restored(cases,key,stage) for stage in ("screen","retry"))
    required={k for k,r in low.items() if r["status"]!="pass"}
    assert high.keys() <= required
    base={r["case"]:r for r in csv.DictReader((FUZZ/"r6/change.csv").open())}
    assert list(cases)==list(base)
    rows=[]
    for k in cases:
        if k not in low: continue
        a=low[k]
        v=high.get(k,a)
        assert a["spp"]==64 and v["spp"]==(1024 if k in high else 64)
        ok=v["status"]=="pass"
        if v["status"] in ("strong","resample","pass"):
            assert ok == (abs(v["delta_pct"])<=2 and v["nrmse_pct"]<=6 and v["clip_gap_pp"]<=1)
        ready=k not in required or k in high
        assert bool(v["image"])==(ready and not ok)
        rows.append(dict(**v,old_r5=base[k]["r5"],old_r6=base[k]["r6"],
                         screen=a["status"],screen_energy_pct=a["delta_pct"],
                         screen_nrmse_pct=a["nrmse_pct"],screen_gap_pp=a["clip_gap_pp"],final=int(ready)))
    missing=len(cases)-len(low)
    todo=len(required-set(high))
    print(key,"screen",counts(low.values()),"missing",missing,"pending",todo)
    write(OUT/f"{key}.csv",rows)
    details=dict(signature=signature(),receipts=receipts,screen=counts(low.values()),missing=missing,todo=todo)
    if not (missing or todo):
        assert len(rows)==1000 and all(r["final"] for r in rows)
        details.update(final=counts(rows),old_pass_to_fail=[],fail_to_pass=[],strong26=[],changed_black=[])
        for r in rows:
            prev=r["old_"+key]
            if prev=="pass" and r["status"]!="pass": details["old_pass_to_fail"].append(r["case"])
            if prev!="pass" and r["status"]=="pass": details["fail_to_pass"].append(r["case"])
            if (prev=="black-both")!=(r["status"]=="black-both"): details["changed_black"].append(r["case"])
            if r["old_r6"]=="strong": details["strong26"].append([r["case"],r["node"],r["status"]])
        assert len(details["strong26"])==26
        by=[]
        for node in sorted({r["node"] for r in rows}):
            group=[r for r in rows if r["node"]==node]
            by.append(dict(material=node,**counts(group),
                           failures=" ".join(r["case"] for r in group if r["status"] not in ("pass","black-both")),
                           invalid=" ".join(r["case"] for r in group if r["status"]=="black-both")))
        write(OUT/f"{key}-materials.csv",by)
        print(key,details["final"],"lost",details["old_pass_to_fail"])
        errors=[r for r in rows if r["status"]!="pass"]
        if errors:
            write(OUT/f"{key}-failed.csv",errors)
            images={DATA/r["image"] for r in errors}
            assert images==set((DATA/"failed"/key).glob("*.png"))
            with ZipFile(OUT/f"{key}-failed.zip","w",ZIP_DEFLATED) as z:
                for p in sorted(images):
                    z.writestr(ZipInfo(p.relative_to(DATA).as_posix()),p.read_bytes(),compress_type=ZIP_DEFLATED)
                name=f"{key}-failed.csv"
                z.writestr(ZipInfo(name),(OUT/name).read_bytes(),compress_type=ZIP_DEFLATED)
    else:
        assert not complete, (key,missing,todo)
    (OUT/f"{key}.json").write_text(json.dumps(details,indent=2)+"\n")

if __name__=="__main__":
    cohort=draw()
    for key in PROFILES:
        proof(cohort,key,"--final" in sys.argv)
