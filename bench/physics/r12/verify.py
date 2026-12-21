"""Re-evaluate the published tables with the Python standard library. No device, Git or network."""
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from runpy import run_path
import statistics
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
D=HERE/"measurements"
FREEZE="556902f7f6995a235da414600b6c153308e971a6"
PROBE="p"+FREEZE[:10]
GEN="0885ca349a3224c2c5d3f4dfaea904830e2f3f23"


def js(name):
    return json.loads((D/(name+".json")).read_text())


def read(name):
    with (D/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def matches(a,b,tol=1.e-9):
    assert math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),(a,b)


def sources():
    src=js("source")
    b=js("build")
    sig=js("probe")
    v=js("validation")
    assert v["commit"]==src["commit"]==b["commit"]==sig["revision"]==sig["ref"]==FREEZE
    assert src["confirmation"]==dict.fromkeys(["freeze.txt","revision.txt"],FREEZE)
    assert src["title"]==b["subject"] and b["subject"].startswith("FREEZE ")
    assert src["included"]["4716e3ce"] and not src["included"]["5603fd1e"] and not src["included"]["ae4b13f9"]
    assert sig["binary"]==PROBE and sig["probe_sha256"]==b["binaries"][PROBE]
    assert len(b["objects"])==8 and len(b["metallib_sha256"])==64
    assert v["identical_build_inputs"] and v["baseline"].startswith("5af3ee1b")
    assert all(sha(D/name)==item["table_sha256"] for name,item in js("controls")["tables"].items())
    return b


def gates(b):
    g=js("validation")["gates"]
    tests=(D/"white.txt").read_text().splitlines()
    assert len({t for t in tests if t.endswith(" ... ok")})==g["white"]==9
    assert "9 passed; 0 failed" in tests[-1]
    out=dict(white=9)
    reports=read("summary")
    assert len(reports)==2
    for p in ["physics","product"]:
        summary,=[r for r in reports if r["profile"]==p]
        assert summary["clean"]==summary["energy_passed"]=="True" and summary["passed"]=="False"
        for k,name,n in [("checks","common",45),("needle","stress",6)]:
            rows=[r for r in read(k) if r["run"]==p]
            assert len({r["check"] for r in rows})==len(rows)==n==int(summary[name])
            assert all(r["branch"]==PROBE and abs(float(r["value"]))<=float(r["limit"])
                       and r["passed"]=="True" for r in rows)
            assert not g[p][name+"_failed"]
        rows=[r for r in read("cycles") if r["profile"]==p]
        assert len({r["case"] for r in rows})==len(rows)==9==int(summary["compared"])
        misses={}
        for r in rows:
            case=r["case"]
            assert int(r["limit_pct"])==(5 if case in ("port2","port60","bounce") else 2)
            matches(r["delta_pct"],100*(float(r["neo"])/float(r["cycles"])-1))
            assert abs(float(r["delta_pct"]))<=float(r["limit_pct"]) and r["passed"]=="True"
            n=float(r["nrmse_pct"])
            assert math.isfinite(n) and (n<=6)==(r["spatial_passed"]=="True")
            if n>6: misses[case]=n
        assert list(misses)==g[p]["spatial_failed"]==["port2","port60"] and not g[p]["mean_failed"]
        assert 9-len(misses)==int(summary["spatial"])==7
        out[p]=dict(common=45,needle=6,public_mean=9,public_spatial=7,spatial_misses_pct=misses)
    scan=read("scan")
    fine=[r for r in scan if not r["case"].startswith("r")]
    assert len(scan)==len({r["case"] for r in scan})==130
    assert {r["case"] for r in fine}=={k+f"{i:03}" for k in ("front","back","metal","transmission") for i in range(50,101,2)}
    for r in scan:
        assert abs(float(r["energy_pct"]))<=2 and r["energy_ok"]=="True"
        assert (float(r["nrmse_pct"])<=6)==(r["passed"]=="True")
    assert all(r["passed"]=="True" for r in fine)
    legacy=[r["case"] for r in scan if r["passed"]!="True"]
    assert len(legacy)==5 and legacy==g["legacy26"]["failed"]
    out["scan"]=dict(roughness=104,legacy_energy=26,legacy_both=21,legacy_misses=legacy)
    nodes=read("nodes")
    assert len(nodes)==len({r["case"] for r in nodes})==89
    for r in nodes:
        assert r["binary"]==b["binaries"]["production"]
        matches(r["ratio"],max(float(r["ratio_42"]),float(r["ratio_83"])))
        assert float(r["ratio"])<=1 and abs(float(r["energy_pct"]))<=2 and float(r["channel_pct"])<=3
        assert r["both_seeds"]==r["energy_ok"]==r["passed"]=="True"
        assert (float(r["worst_tile_channel_pct"])<=6)==(r["local_diagnostic"]=="True")
    flagged={r["case"]:float(r["worst_tile_channel_pct"]) for r in nodes if r["local_diagnostic"]=="False"}
    assert set(flagged)=={"Hair","PrincipledHair"} and sum(int(r["graphs"])>0 for r in nodes)==83
    assert sum(r["output_sha"]==r["r9_sha"] for r in nodes)==g["nodes89"]["identical_to_R9"]
    out["nodes"]=dict(passed=89,graphs=83,nonblocking_local_pct=flagged)
    return out


def cohort(key,b):
    rows=read(key)
    data=js(key)
    sig=data["signature"]
    v=js("validation")[key]
    assert sig["renderer"]==FREEZE and sig["generator"]==GEN and sig["seeds"]==[233,9941]
    assert sig[PROBE]==b["binaries"][PROBE] and sig["instrument.rs"]==b["adapter"]
    assert len(rows)==len({r["case"] for r in rows})==1000 and data["missing"]==data["todo"]==0
    assert v["screen_Cycles_matches_R9"]==1000 and v["baseline"]["same_budget_Cycles"]==1000
    assert not any(v["baseline"][k] for k in ("lost","gained","black_changed","severity"))
    counts=Counter()
    for item in data["receipts"]:
        assert item["blender"]=="5.3.0" and item["profile"]==key and len(item["digest"])==64
        a,z=item["settings"]
        assert a["max_bounces"]==12 and a["sample_clamp_direct"]==0
        assert not a["use_denoising"] and not a["use_adaptive_sampling"]
        assert (a["sample_clamp_indirect"],a["blur_glossy"],a["glossy_bounces"])==(
            (10,1,4) if key=="r5" else (0,0,8))
        assert z==dict(a,sample_clamp_indirect=0)
        counts[item["stage"]]+=item["n"]
    assert counts=={"screen":1000,"retry":v["retries"]}
    assert v["retries"]==sum(r["screen"]!="pass" for r in rows)
    assert sum(r["screen"]=="pass" for r in rows)==data["screen"]["passed"]
    failed=[]
    issues=Counter()
    black=[]
    for r in rows:
        assert r["final"]=="1" and r["spp"]==("64" if r["screen"]=="pass" else "1024")
        assert len(r["neo_digest"])==len(r["cycles_digest"])==64
        assert r["image"]==("" if r["status"]=="pass" else "failed/"+key+"/"+r["case"]+".png")
        if r["status"]=="black-both":
            assert float(r["neo"])==float(r["cycles"])==0
            black.append(r["case"])
            continue
        assert float(r["neo"])>0 and float(r["cycles"])>0
        e,n,g=[float(r[f]) for f in ("delta_pct","nrmse_pct","clip_gap_pp")]
        assert all(math.isfinite(t) for t in [e,n,g]) and n>=0
        matches(e,100*(float(r["neo"])/float(r["cycles"])-1))
        matches(abs(g),abs(float(r["neo_clip_pct"])-float(r["cycles_clip_pct"])))
        flags=[name for name,hit in [("energy",abs(e)>2),("spatial",n>6),("clamp",abs(g)>1)] if hit]
        assert (r["status"]=="pass")==(not flags)
        if flags:
            failed.append(r["case"])
            issues["+".join(flags)]+=1
    m=data["final"]
    assert len(black)==m["black_both"]==13 and m["black_one"]==0
    assert m["n"]==1000 and m["usable"]==987 and m["passed"]==987-len(failed)
    assert m==v["final"] and m["near_noise"]==len(failed) and m["strong"]==0
    matches(100*m["passed"]/m["usable"],m["rate_pct"])
    assert read(key+"-failed")==[r for r in rows if r["image"]]
    with ZipFile(D/(key+"-failed.zip")) as z:
        assert z.testzip() is None
        panels={r["image"] for r in rows if r["image"]}
        assert len(panels)==len(failed)+13
        assert sorted(panels)==sorted(p for p in z.namelist() if p.endswith(".png"))
        assert z.read(key+"-failed.csv")==(D/(key+"-failed.csv")).read_bytes()
    materials={}
    for t in read(key+"-materials"):
        name=t["material"]
        group=[r for r in rows if r["node"]==name]
        assert name not in materials and len(group)==int(t["n"])
        ids=[r["case"] for r in group if r["case"] in failed]
        assert t["failures"].split()==ids
        assert int(t["usable"])==len(group)-sum(r["case"] in black for r in group)
        assert int(t["passed"])+len(ids)==int(t["usable"])
        materials[name]=len(ids)
    assert set(materials)=={r["node"] for r in rows} and sum(materials.values())==len(failed)
    return dict(screen_pass=data["screen"]["passed"],retries=v["retries"],**m,
                reasons=dict(issues),misses_by_node=materials,misses=failed,excluded=black)


def check_glass():
    steps=read("r11-steps")
    tests=read("r30-tests")
    link=read("r30-revision-map")
    assert len(steps)==len(tests)==len(link)==6
    for i,(a,b,c) in enumerate(zip(steps,tests,link)):
        assert b["label"]==c["label"] and b["revision"]==c["measured"]
        assert a["revision"]==c["delivered_candidate"] and a["crates"]==c["crates"]
        assert int(b["spatial"])==(7 if i<2 else 8)
        assert b["port2"]==tests[0 if i<2 else 2]["port2"]
        assert b["port60"]==tests[0 if i<2 else 2]["port60"]
    for name,control in [("cycles",tests[0]),("r11-cycles",tests[-1])]:
        for r in read(name):
            if r["case"] in ("port2","port60"):
                assert r["spp_per_seed"]=="512"
                matches(control[r["case"]],r["nrmse_pct"])
    rows=read("r11-glass")
    raw=read("r11-glass-seeds")
    assert len(rows)==36 and len(raw)==(32+2)*6*3
    for r in rows:
        step=int(r["step"])
        assert r["source"]==steps[step]["probe_source"]
        z=[x for x in raw if all(x[k]==r[k] for k in ["case","step","group"])]
        seeds=[int(x["seed"]) for x in z]
        assert len(seeds)==int(r["seeds"])
        assert seeds==([233,9941] if r["group"]=="scored" else [190001+1021*i for i in range(32)])
        ref=statistics.mean(float(x["cycles"]) for x in z)
        d=[100*(float(x["mean"])-float(x["cycles"]))/ref for x in z]
        matches(statistics.mean(d),r["energy_pct"])
        matches(statistics.stdev(d)/math.sqrt(len(d)),r["energy_se_pp"])
        if r["group"]=="scored" and step==0:
            src,=[x for x in read("r6") if x["case"]==r["case"]]
            matches(r["nrmse_pct"],src["nrmse_pct"],1.e-5)
    for group in ("scored","diagnostic"):
        for k in ("r884","r1093","r4722"):
            x=[r for r in rows if r["case"]==k and r["group"]==group]
            assert len(x)==6 and len({r["cycles"] for r in x})==1
            assert len({r["metal"] for r in x[2:]})==1 and x[0]["metal"]==x[1]["metal"]!=x[2]["metal"]


def check_monster(b):
    meta=js("monster-inputs")
    rows=read("monster")
    data=read("monster-pairs")
    links=read("r30-revision-map")
    assert len(rows)==6 and len(data)==12
    assert meta["commit"]==FREEZE and meta["size"]==[1080,1080] and meta["seeds"]==[42,83] and meta["spp"]==32
    assert len(set(meta["reference_sha256"]))==2
    assert meta["pixels"]["sheet"]==47118 and meta["pixels"]["iris_glint"]==1092
    assert rows[0]["crates"]==b["objects"]["crates"] and rows[0]["capture"]==js("source")["production_tree"]
    assert rows[-1]["delivered"]==js("source")["production_candidate"]
    by_stage=[]
    for i,(r,link) in enumerate(zip(rows,links)):
        assert i==int(r["step"]) and r["label"]==link["label"]
        assert r["measured"]==link["measured"] and r["delivered"]==link["delivered_candidate"]
        assert r["crates"]==link["crates"] and r["capture"]==link["bench/production"]
        frames=[f for f in data if f["label"]==r["label"]]
        assert [int(f["seed"]) for f in frames]==meta["seeds"]
        total=sum(int(f[k]) for f in frames for k in ("sse_A","sse_B"))
        matches(math.sqrt(total/(4*3*math.prod(meta["size"]))),r["rmse"])
        by_stage.append([f["rgb"] for f in frames])
    assert by_stage[3]==by_stage[4]
    return dict(rgb8_rmse=[float(r["rmse"]) for r in rows],
                reduction_pct=100*(1-float(rows[-1]["rmse"])/float(rows[0]["rmse"])))


def check_probes(b):
    f=js("film")
    assert f["commit"]==FREEZE and f["binary"]==b["binaries"]["production"]
    assert f["cycles"]["device"]=="CPU" and f["cycles"]["minimum"]==0
    refs=f["cycles"]["results"]
    assert [x["film"] for x in refs]==[1,5,.25,0]
    assert all(x["maximum_error"]==0 and x["view"]==0 for x in refs)
    assert f["stock"]["actual_gain"] is None and f["sockets"]["actual_gain"]==5
    samples=f["stock"]["frozen_production"]
    assert [r["input"] for r in samples]==[None,1,5]
    assert len({r["digest"] for r in samples})==1 and samples[0]["mean"]>0
    charts=js("chart")
    a,c,p=[charts[k] for k in ("stock","sockets","next")]
    assert a["sockets"]==p["sockets"] and a["pixel_hash"]==c["pixel_hash"]
    assert a["stored"]==[384,384] and a["red_range"]==[125,125]
    assert p["stored"]==[768,768] and p["red_range"]==[18,232]
    for i,color,correct in [(0,[0,223,0],192),(4,[206,223,85],213)]:
        assert a["sockets"][i:i+4]==[color,color,color,[223]*3]
        assert c["sockets"][i:i+4]==[[correct]*3,[correct]*3,color,[223]*3]
    conversion=js("scalar")
    assert conversion["device"]=="CPU" and conversion["film"]==1 and conversion["blender"]=="5.3.0"
    assert [r["name"] for r in conversion["rows"]]==["green","color","gray","G","B"]
    for r in conversion["rows"]:
        ref=(r["input"][r["channel"]] if r["channel"] is not None else
             sum(a*t for a,t in zip(r["input"],[.2126,.7152,.0722])))
        matches(r["nominal"],ref)
        matches(r["mean"],ref,.0005)
        assert r["span"]<1.e-5
    assert run_path(str(HERE/"bistro.py"))["metrics"]()==js("bistro")
    assert js("bistro")["rgba"]["main/wall"]["absolute_gap_reduction_pct"]<0
    lights=js("lamps")
    before=lights["frozen"]
    after=lights["candidate"]
    plane=js("normals")
    assert plane["frozen"]==js("boundary")
    assert before["binary"]==plane["frozen"]["binary"]==f["binary"]
    assert after["binary"]==plane["candidate"]["binary"]
    assert plane["candidate"]["label"]==js("source")["production_candidate"]
    assert {k for k,v in plane["frozen"]["tests"].items() if not v}=={
        "rear_dark","diffuse_boundary","dielectric_boundary"}
    assert len(plane["candidate"]["tests"])==8 and all(plane["candidate"]["tests"].values())
    first,last=read("boundary"),read("r11-boundary")
    assert len(first)==len(last)==14
    for x,y in zip(first,last):
        assert x["spec_sha"]==y["spec_sha"] and x["binary"]==before["binary"] and y["binary"]==after["binary"]
        if x["kind"]=="rear": assert .068<float(x["mean"])<.074 and float(y["mean"])==0
    for name in ("disk","ellipse","rectangle"):
        a,b=before["lamp"][name],after["lamp"][name]
        assert b["outside"]==0 and b["passed"]
        assert a["passed"]==(name=="rectangle")
        matches(a["outside"],0 if name=="rectangle" else 1,1.e-5)
    blue=js("blue")
    assert blue["stock"]["samples"]==blue["next"]["samples"]==5187
    assert blue["stock"]["displacement_max"]==blue["next"]["displacement_max"]==0
    assert blue["stock"]["slope_rms"]>.02 and blue["next"]["slope_rms"]<1.e-12


def scorecards():
    b=sources()
    out=dict(commit=FREEZE,gates=gates(b))
    assert js("r5")["signature"]==js("r6")["signature"]
    fields="case index family unit shape seed node roughness side lights fog hdri dof motion alpha".split()
    assert all(all(x[f]==y[f] for f in fields) for x,y in zip(read("r5"),read("r6")))
    for k in ("r5","r6"):
        m=out[k]=cohort(k,b)
        p=js("comparisons")[k]
        assert p["baseline"]["same_build_inputs"] and not p["baseline"]["changed_from_frozen"]
        assert p["baseline"]["matching_neo"]==js("validation")[k]["baseline"]["same_budget_and_neo_hash"]
        assert p["production"]["changed_from_frozen"]==({} if k=="r5" else {"r4722":["resample","pass"]})
        assert all(x["matching_cycles"]==1000 for x in p.values())
        rows=[x for x in read(k) if x["status"]!="black-both"]
        for field in ("delta_pct","nrmse_pct","clip_gap_pp"):
            values=sorted(abs(float(x[field])) for x in rows)
            m["absolute_"+field]=dict(median=statistics.median(values),
                                      p95=values[math.ceil(.95*len(values))-1],maximum=values[-1])
    assert out["r5"]["excluded"]==out["r6"]["excluded"]
    assert (out["r5"]["passed"],out["r6"]["passed"])==(979,929)
    assert out["r5"]["reasons"]=={"spatial":7,"clamp":1}
    assert out["r6"]["reasons"]=={"spatial":47,"energy+spatial":11}
    check_glass()
    out["monster_control"]=check_monster(b)
    return out


def main():
    if not __debug__: raise RuntimeError("assertions required")
    manifest=HERE/"SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            digest,name=line.split("  ",1)
            path=(HERE/name).resolve()
            assert HERE in path.parents and sha(path)==digest,name
    result=scorecards()
    check_probes(js("build"))
    assert result==js("metrics")
    print(FREEZE,"R5 979/987 R6 929/987 white 9/9 both 45/45 6/6 spatial 7/9 scan 104/104 nodes 89/89 OK")


if __name__=="__main__": main()
