"""Offline check of completed R11 tables and failure-only archives. No Blender or Git required."""
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"measurements"


def js(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def profile(d,key,build):
    rows=csv_rows(d/(key+".csv"))
    m=js(d/(key+".json"))
    v=js(d/"validation.json")[key]
    rev=build["commit"]
    program="p"+rev[:10]
    assert m["signature"]["renderer"]==rev and m["signature"][program]==build["binaries"][program]
    assert m["signature"]["seeds"]==[233,9941]
    assert len({r["case"] for r in rows})==len(rows)==1000 and m["missing"]==m["todo"]==0
    counts=Counter(r["status"] for r in rows)
    assert counts["black-both"]==13 and counts["black-one"]==0
    assert counts["pass"]==m["final"]["passed"] and v["final"]==m["final"]
    assert v["screen_Cycles_matches_R9"]==1000
    assert sum(r["n"] for r in m["receipts"] if r["stage"]=="screen")==1000
    assert sum(r["n"] for r in m["receipts"] if r["stage"]=="retry")==v["retries"]
    assert sum(r["screen"]!="pass" for r in rows)==v["retries"]
    images=set()
    for r in rows:
        assert r["final"]=="1" and r["spp"]==("64" if r["screen"]=="pass" else "1024")
        assert len(r["cycles_digest"])==len(r["neo_digest"])==64
        if r["status"]!="black-both":
            e,n,g=(float(r[k]) for k in ("delta_pct","nrmse_pct","clip_gap_pp"))
            assert all(math.isfinite(t) for t in (e,n,g))
            assert (r["status"]=="pass")==(abs(e)<=2 and n<=6 and abs(g)<=1)
        assert bool(r["image"])==(r["status"]!="pass")
        if r["image"]: images.add(r["image"])
    with ZipFile(d/(key+"-failed.zip")) as z:
        assert z.testzip() is None
        assert {name for name in z.namelist() if name.endswith(".png")}==images
        assert z.read(key+"-failed.csv")==(d/(key+"-failed.csv")).read_bytes()
    print(d.name,key,counts["pass"],"of",1000-counts["black-both"],"black",counts["black-both"])
    return {r["case"]:r for r in rows}


def run():
    if not __debug__: raise RuntimeError("assertions required")
    manifest=ROOT/"SHA256SUMS"
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            expected,name=line.split("  ",1)
            path=ROOT/name
            assert path.resolve().is_relative_to(ROOT)
            assert sha256(path.read_bytes()).hexdigest()==expected,name
    tables={}
    for folder in sorted(DATA.glob("*/build.json")):
        d=folder.parent
        build=js(folder)
        assert d.name==build["commit"][:12]
        if (d/"white.txt").exists():
            assert sum(l.endswith(" ... ok") for l in (d/"white.txt").read_text().splitlines())==9
            for k in ("physics","product"):
                for f,n in (("checks",45),("needle",6)):
                    rows=[r for r in csv_rows(d/(f+".csv")) if r["run"]==k]
                    assert len(rows)==n
                    print(d.name,k,f,sum(r["passed"]=="True" for r in rows),"/",n)
        if (d/"validation.json").exists():
            tables[d.name]={k:profile(d,k,build) for k in ("r5","r6")}
    for branch,r in js(DATA/"lineage.json").items():
        source=r["measured"][:12]
        assert r["render_inputs_match_measured"] and r["measured"]==js(DATA/source/"build.json")["commit"]
        print(branch,r["tip"][:12],"measured",source)
    for name,table in tables.items():
        validation=js(DATA/name/"validation.json")
        if "baseline" not in validation: continue
        baseline=tables[validation["baseline"][:12]]
        for key,now in table.items():
            old=baseline[key]
            assert list(old)==list(now)
            for k,a in old.items():
                if a["spp"]==now[k]["spp"]: assert a["cycles_digest"]==now[k]["cycles_digest"]
            for change,was,after in (("lost",True,False),("gained",False,True)):
                changed=[k for k in old if (old[k]["status"]=="pass")==was and (now[k]["status"]=="pass")==after]
                assert validation[key]["baseline"][change]==changed
    print("verified",len(tables),"complete two-profile runs")


if __name__=="__main__": run()
