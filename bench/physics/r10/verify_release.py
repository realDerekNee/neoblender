"""Offline verification of the R10 handoff. Uses only checked-in tables, never the GPU."""
from collections import Counter
from hashlib import sha256
import json
import math
import re
from zipfile import ZipFile
from compare import OLD, OUT, R9, read, index, js, triggers

if not __debug__:
    raise RuntimeError("Run without -O to check all assertions")

final=OUT/"separated"
proof=js(OUT/"verification.json")
for key,counts in [("r5",[977,978,979]),("r6",[924,925,929])]:
    old=index(OLD/(key+".csv"))
    for folder,label,n in zip([OUT,OUT/"directional",final],["stock","patch","separated"],counts):
        data=index(folder/(key+".csv"))
        assert len(data)==1000 and data.keys()==old.keys()
        passed=sum(triggers(r)=="ok" for r in data.values())
        assert passed==n==proof[key][label]["passed"]
        assert sum(r["status"]=="black-both" for r in data.values())==13
        assert not any(r["status"]=="black-one" for r in data.values())
        assert {k for k,r in data.items() if r["status"]=="black-both"}=={k for k,r in old.items() if r["status"]=="black-both"}
        paired=[k for k in data if data[k]["spp"]==old[k]["spp"]]
        assert len(paired)==proof[key][label]["same_final_reference"]
        assert all(data[k]["cycles_digest"]==old[k]["cycles_digest"] for k in paired)
        lost={k[0] for k in data if old[k]["status"]=="pass" and data[k]["status"]!="pass"}
        gained={k[0] for k in data if old[k]["status"]!="pass" and data[k]["status"]=="pass"}
        assert lost==set(proof[key][label]["lost"]) and gained==set(proof[key][label]["gained"])
        with ZipFile(folder/(key+"-failed.zip")) as z:
            assert z.testzip() is None
            images={v["image"] for v in data.values() if v["status"]!="pass"}
            assert "" not in images and len(images)==1000-n
            assert set(z.namelist())==images|{key+"-failed.csv"}
            assert z.read(key+"-failed.csv")== (folder/(key+"-failed.csv")).read_bytes()
        if folder==final:
            assert len(paired)==1000
            assert (lost,gained)==((set(),set()) if key=="r5" else ({"r4324"},{"r3578"}))
        print(key,label,passed,"/ 987",len(lost),len(gained))
for folder,both in [(OUT,20),(OUT/"directional",21),(final,21)]:
    results=read(folder/"checks-vs-r9.csv")
    assert all(r["old_pass"]==r["new_pass"]=="True" for r in results)
    assert Counter((r["profile"],r["suite"]) for r in results)=={
        (p,s):n for p in ("physics","product") for s,n in [("checks",45),("cycles",9),("needle",6)]}
    assert Counter(r["case"] for r in results if r.get("r10_spatial_passed")=="False")=={"port2":2,"port60":2}
    scan=read(folder/"scan.csv")
    assert len(scan)==130
    for r in scan:
        assert (r["passed"]=="True")==(abs(float(r["energy_pct"]))<=2 and float(r["nrmse_pct"])<=6)
    assert sum(not r["case"].startswith("r") and r["passed"]=="True" for r in scan)==104
    assert sum(r["case"].startswith("r") and r["passed"]=="True" for r in scan)==both
    assert sum(r["energy_ok"]=="True" for r in scan)==(129 if folder==OUT else 130)
baseline=index(R9/"measurements/nodes.csv")
s=index(OUT/"nodes.csv")
f=index(OUT/"v5/nodes.csv")
assert baseline.keys()==s.keys()==f.keys() and len(f)==89
assert sum(int(r["graphs"])>0 for r in f.values())==83
for k,r in f.items():
    assert r["input_sha"]==s[k]["input_sha"] and r["r9_sha"]==baseline[k]["after"]
    for v,expect in [(r,True),(s[k],False)]:
        assert (v["passed"]=="True")==expect
        assert (max(float(v["ratio_42"]),float(v["ratio_83"]))<=1 and
                abs(float(v["energy_pct"]))<=2 and float(v["channel_pct"])<=3)==expect
    assert r["local_diagnostic"]==baseline[k]["local_diagnostic"]
assert {k[0] for k,r in f.items() if r["local_diagnostic"]=="False"}=={"Hair","PrincipledHair"}
assert "ok. 9 passed" in (OUT/"v5/fixed-white-tests.txt").read_text()
a=js(OUT/"cover-angles.json")
angles=read(OUT/"cover-angles.csv")
assert len(angles)==1920 and sum(int(r["samples"]) for r in angles)==1280
for m in ("product","masked","reference"):
    for field,ext in [("shader","metallib"),("results","metallib.f32")]:
        assert len({a[field][f"cover-{k}-{m}.{ext}"] for k in ("huge","integrated","candidate")})==1
for r in angles:
    assert float(r["pdf_error"])==float(r["value_error"])==0
    if r["mode"]!="reference" and r["material"] in ("surface","projected"):
        assert float(r["before_factor"])==1
        assert math.isclose(float(r["after_factor"]),float(r["expected_factor"]),abs_tol=1.e-6)
    else:
        assert r["before_red"]==r["after_red"] and r["pdf_before"]==r["pdf_after"]
assert len(read(OUT/"cover-regions.csv"))==75
with ZipFile(OUT/"R10-patches.zip") as z:
    meta=js(OUT/"applicability.json")
    assert json.loads(z.read("applicability.json"))==meta
    assert z.testzip() is None and len(meta["sha256"])==3 and len(meta["trees"])==6
    assert set(meta["trees"].values())=={meta["picks_tree"]}
    assert all(sha256(z.read(p)).hexdigest()==h for p,h in meta["sha256"].items())
    assert js(OUT/"integrated-refs.json")[meta["integrated"]]["same_render_inputs"]
    assert js(OUT/"v5/source.json")["revision"]==meta["port"]==js(final/"source.json")["renderer"]
for file in OUT.glob("*.md"):
    for path in re.findall(r"\]\(([^)]+)\)",file.read_text()):
        assert (OUT/path).is_file(),path
print("Verified physics, node gates, cover probes, failure archives, handoff and report links.")
