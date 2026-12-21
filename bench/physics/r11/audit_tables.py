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


def check_production(d,tables):
    build=js(d/"build.json")
    staged=csv_rows(d/"steps.csv")
    valid=js(d/"validation.json")
    early=js(d/"priority.json")
    assert early["revision"]==build["commit"]==valid["commit"]==staged[-1]["revision"]
    assert early["baseline"]==valid["baseline"]==staged[0]["probe_source"]
    assert len(staged)==6 and len({s["adapter_sha256"] for s in staged})==1
    assert len({s["instance_shader"] for s in staged})==1
    assert staged[-1]["probe_sha256"]==build["binaries"]["p"+build["commit"][:10]]
    plane=js(d/"boundary.json")
    assert plane["label"]==build["commit"] and plane["binary"]==build["binaries"]["production"]
    assert len(plane["tests"])==8 and all(plane["tests"].values())
    control=csv_rows(DATA/"boundary/distinct/boundary.csv")
    today=csv_rows(d/"boundary.csv")
    assert len(today)==len(control)==14
    for a,b in zip(today,control):
        assert (a["spec_sha"],a["digest"])==(b["spec_sha"],b["digest"])
        assert a["binary"]==plane["binary"]
    keys=early["cases"]
    assert len(set(keys))==len(keys)==84
    for key in ("r5","r6"):
        rows=tables[d.name][key]
        old=tables[valid["baseline"][:12]][key]
        proof=early[key]
        receipts=js(d/(key+".json"))["receipts"]
        for stage,signature in proof["digests"].items():
            hit,=[row for row in receipts if row["digest"]==signature]
            assert hit["stage"]==stage and hit["n"]==proof["rows"][stage]
        assert proof["passed"]==sum(rows[k]["status"]=="pass" for k in keys)
        assert proof["base_passed"]==sum(old[k]["status"]=="pass" for k in keys)
        assert proof["cycles_match"]==sum(rows[k]["cycles_digest"]==old[k]["cycles_digest"] for k in keys)
        assert proof["changes"]=={k:[old[k]["status"],rows[k]["status"]] for k in keys
                                 if old[k]["status"]!=rows[k]["status"]}
        for name in ("r11072","r2524","r3921"):
            assert old[name]["neo_digest"]==rows[name]["neo_digest"]
        assert sum(rows[k]["neo_digest"]==old[k]["neo_digest"] and rows[k]["spp"]==old[k]["spp"]
                   for k in old)==valid[key]["baseline"]["same_budget_and_neo_hash"]
    for kind in ("physics","product"):
        gates=valid["gates"][kind]
        for name,failed in [("checks","common_failed"),("needle","stress_failed")]:
            tab=[r for r in csv_rows(d/(name+".csv")) if r["run"]==kind]
            assert gates[failed]==[r["check"] for r in tab if r["passed"]!="True"]
        common=[r for r in csv_rows(d/"cycles.csv") if r["profile"]==kind]
        assert len(common)==9
        assert gates["mean_failed"]==[r["case"] for r in common if r["passed"]!="True"]
        assert gates["spatial_failed"]==[r["case"] for r in common if r["spatial_passed"]!="True"]
    if "nodes89" in valid["gates"]:
        nodes=csv_rows(d/"nodes.csv")
        assert len(nodes)==89 and all(n["binary"]==plane["binary"] for n in nodes)
        assert valid["gates"]["nodes89"]["failed"]==[n["case"] for n in nodes if n["passed"]!="True"]
        for legacy,key,n in [(True,"legacy26",26),(False,"roughness104",104)]:
            group=[r for r in csv_rows(d/"scan.csv") if r["case"].startswith("r")==legacy]
            assert len(group)==n and valid["gates"][key]["passed"]==sum(r["passed"]=="True" for r in group)
    print(d.name,"verified production probes and both 84-scene priority sets")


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
    freeze=js(DATA/"freeze-observation.json")
    source=js(DATA/freeze["compared_to"][:12]/"build.json")
    assert source["objects"]==freeze["objects"] and source["commit"]==freeze["compared_to"]
    assert freeze["title"].startswith("FREEZE ") and not freeze["parent_diff_outside_reports"]
    assert freeze["confirmation"]==dict.fromkeys(("freeze.txt","revision.txt"),freeze["revision"])
    check_production(DATA/"5603fd1edb9e",tables)
    print("verified",len(tables),"complete two-profile runs")


if __name__=="__main__": run()
