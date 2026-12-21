"""Re-evaluate the published tables with the Python standard library. No device, Git or network."""
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import io
import sys
from collections import defaultdict
import statistics
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
D=HERE/"measurements"
FREEZE="556902f7f6995a235da414600b6c153308e971a6"
HEAD="e26e840a11b218a58f54018e180b7b4fcf157e05"
GUARD="02a2322edca814db2dafd575682478d4c989eee7"
PROBE="p"+HEAD[:10]
GEN="0885ca349a3224c2c5d3f4dfaea904830e2f3f23"


def js(name):
    return json.loads((D/(name+".json")).read_text())


def table(name):
    with (D/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def matches(a,b,tol=1.e-9):
    assert math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),(a,b)


def gates(folder,step,ref,g):
    def read(name):
        return table(folder+"/"+name)
    b=js(folder+"/build")
    probe=js(folder+"/probe")
    tag="p"+ref[:10]
    assert probe["ref"]==probe["revision"]==b["commit"]==ref
    assert probe["binary"]==tag and probe["probe_sha256"]==b["binaries"][tag]
    tests=(D/folder/"white.txt").read_text().splitlines()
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
            assert all(r["branch"]==tag and abs(float(r["value"]))<=float(r["limit"])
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
            if case in ("port2","port60"): assert int(r["spp_per_seed"])==512
            n=float(r["nrmse_pct"])
            assert math.isfinite(n) and (n<=6)==(r["spatial_passed"]=="True")
            if n>6: misses[case]=n
        assert list(misses)==g[p]["spatial_failed"]==(["port2","port60"] if step<2 else ["port2"]) and not g[p]["mean_failed"]
        assert 9-len(misses)==int(summary["spatial"])==(7 if step<2 else 8)
        out[p]=dict(common=45,needle=6,public_mean=9,public_spatial=9-len(misses),spatial_misses_pct=misses)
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
    if "nodes89" not in g: return out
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
    def read(name): return table("main/"+name)
    rows=read(key)
    data=js("main/"+key)
    sig=data["signature"]
    v=js("main/validation")[key]
    assert sig["renderer"]==HEAD and sig["generator"]==GEN and sig["seeds"]==[233,9941]
    assert sig[PROBE]==b["binaries"][PROBE] and sig["instrument.rs"]==b["adapter"]
    assert len(rows)==len({r["case"] for r in rows})==1000 and data["missing"]==data["todo"]==0
    assert v["screen_Cycles_matches_R9"]==1000 and v["freeze"]["same_budget_Cycles"]==1000
    assert not any(v["freeze"][k] for k in ("lost","black_changed","severity"))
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
    with ZipFile(D/"main"/(key+"-failed.zip")) as z:
        assert z.testzip() is None
        panels={r["image"] for r in rows if r["image"]}
        assert len(panels)==len(failed)+13
        assert sorted(panels)==sorted(p for p in z.namelist() if p.endswith(".png"))
        assert z.read(key+"-failed.csv")==(D/"main"/(key+"-failed.csv")).read_bytes()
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




EPS=1.e-6
FINAL=("delta_pct","nrmse_pct","clip_gap_pp")
SCREEN=("screen_energy_pct","screen_nrmse_pct","screen_gap_pp")
METRICS=("energy","spatial","clamp")
LIMIT=(2,6,1)
FRESH=[510007+2039*i for i in range(16)]
FIELDS="case index family unit shape seed node roughness side lights fog hdri dof motion alpha".split()


def nums(r,keys=FINAL):
    v=tuple(float(r[k]) for k in keys)
    assert all(map(math.isfinite,v)) and min(v[1:])>=0
    return v


def bad(values):
    return [k for k,v,t in zip(METRICS,values,LIMIT) if abs(v)>t]


def movement(a,b):
    return [abs(y)-abs(x) for x,y in zip(a,b)]


def delta(a,b):
    return max(abs(y-x) for x,y in zip(a,b))


def sources():
    source=js("source")
    assert source["base"]==FREEZE==js("freeze/source")["commit"]==js("main/validation")["base"]
    assert source["head"]==HEAD==js("main/validation")["commit"]
    assert source["first_frame_patch"]==js("freeze/source")["first_frame_patch"]
    assert source["bundle"]==sha(HERE/"ports/seven.bundle")
    manifest=js("stages")
    assert manifest["guard"]==GUARD and manifest["guard_bundle"]==sha(HERE/"ports/zero-guard.bundle")
    proof=js("fingerprints")
    assert proof["commits"]==[{k:v for k,v in c.items() if k!="gates"} for c in manifest["commits"]]
    commits=manifest["commits"]
    steps=source["steps"]
    assert len(steps)==8 and len(commits)==9
    assert [c["commit"] for c in commits]==[s["commit"] for s in steps]+[GUARD]
    assert [s["step"] for s in steps]==list(range(8))
    assert steps[0]["commit"]==FREEZE and steps[-1]["commit"]==HEAD
    assert len({c["adapter"] for c in commits})==len({s["src"] for s in steps[5:]})==1
    assert len({c["metal"] for c in commits[5:]})==len({c["probe"] for c in commits[5:]})==1
    assert steps[6]["crates"]==steps[7]["crates"] and commits[6]["production"]==commits[7]["production"]
    assert steps[6]["capture"]!=steps[7]["capture"]
    old=table("freeze/r11-steps")
    baseline=js("freeze/build")
    builds={"freeze":gates("freeze",0,FREEZE,js("freeze/validation")["gates"])}
    for i,c in enumerate(commits):
        folder="main" if i==7 else "stages/"+str(i)
        b=js(folder+"/build")
        assert c["step"]==i and c["adapter"]==b["adapter"]
        assert b["commit"]==c["commit"] and b["metallib_sha256"]==c["metal"]
        assert c["production"]==b["binaries"].get("production")
        assert b["binaries"]["p"+c["commit"][:10]]==c["probe"]==old[min(i,5)]["probe_sha256"]
        if i<8: assert b["objects"]["crates"]==steps[i]["crates"]
        assert all(b["objects"][k]==v for k,v in baseline["objects"].items() if k!="crates")
        builds[str(i)]=gates(folder,i,c["commit"],c["gates"])
    assert commits[7]["gates"]==js("main/validation")["gates"]
    assert {k:v for k,v in builds["freeze"].items() if k!="nodes"}==builds["0"]
    assert builds["7"]==builds["8"]
    return builds,commits


def check_fixed():
    folders=["stages/"+str(i) if i!=7 else "main" for i in range(9)]
    changes=[]
    for name,ids,metrics in [
            ("checks",("run","check"),("value",)),("needle",("run","check"),("value",)),
            ("cycles",("profile","case"),FINAL),("scan",("case",),("energy_pct","nrmse_pct"))]:
        def indexed(path):
            return {tuple(r[k] for k in ids):r for r in table(path+"/"+name)}
        ref=indexed("freeze")
        series=[indexed(d) for d in folders]
        assert all(set(c)==set(ref) for c in series)
        for idx,r in ref.items():
            for f in metrics:
                a=float(r[f])
                values=[float(c[idx][f]) for c in series]
                assert all(map(math.isfinite,values))
                assert abs(values[0]-a)<=EPS
                changes_at=[i for i in range(1,9) if abs(values[i]-values[i-1])>EPS]
                if changes_at or abs(a-values[7])>EPS:
                    assert changes_at==[2] and idx[-1] in ("port2","port60")
                if a!=values[7] or changes_at:
                    changes.append(dict(table=name,item="/".join(idx),field=f,freeze=a,seven=values[7],
                              error_change=abs(values[7])-abs(a),steps=changes_at,values=values))
    def nodes(path):
        return {r["case"]:(r["input_sha"],r["output_sha"]) for r in table(path+"/nodes")}
    assert nodes("freeze")==nodes("main")==nodes("stages/8")
    return changes


def cohort_pairs(key):
    a,b=table("freeze/"+key),table("main/"+key)
    assert len(a)==len(b)==1000
    meta=js("main/validation")[key]
    assert sha(D/"freeze"/(key+".csv"))==meta["input_csv"]["freeze"]
    pairs={}
    transitions=defaultdict(list)
    for x,y in zip(a,b):
        k=x["case"]
        assert all(x[f]==y[f] for f in FIELDS+["spp","screen","cycles_digest","cycles"])
        assert k not in pairs
        if x["status"]=="black-both":
            assert x["status"]==y["status"] and not float(x["neo"]) and not float(x["cycles"])
            continue
        for r in (x,y):
            assert (not bad(nums(r)))==(r["status"]=="pass")
            assert (not bad(nums(r,SCREEN)))==(r["screen"]=="pass")
            if r["spp"]=="64":assert nums(r)==nums(r,SCREEN)
        pairs[k]=(x,y)
        if x["status"]!=y["status"]:
            transitions["lost" if x["status"]=="pass" else "gained"].append(k)
        for metric in set(bad(nums(y)))-set(bad(nums(x))):transitions[metric+"_lost"].append(k)
        for metric in set(bad(nums(x)))-set(bad(nums(y))):transitions[metric+"_gained"].append(k)
    assert meta["freeze"]["same_budget_and_neo_hash"]==sum(x["neo_digest"]==y["neo_digest"] for x,y in zip(a,b))
    assert dict(transitions)==({} if key=="r5" else
        {"gained":["r4722"],"energy_lost":["r1093"],"energy_gained":["r884"],"spatial_gained":["r4722"]})
    assert len(pairs)==987
    return pairs,dict(transitions)


def selected(pairs,mode):
    ids={}
    for k,(a,b) in pairs.items():
        if mode=="final" and (a["neo_digest"]!=b["neo_digest"] or nums(a)!=nums(b) or a["status"]!=b["status"]):
            ids[k]=int(a["spp"])
        elif mode=="screen" and a["spp"]=="1024" and (a["screen"]!=b["screen"] or delta(nums(a,SCREEN),nums(b,SCREEN))>EPS):
            ids[k]=64
        elif mode=="seeds" and (a["status"]!=b["status"] or delta(nums(a),nums(b))>EPS):
            ids[k]=1024
    return ids


def draws(rows,d):
    assert len(d)==32
    means=[]
    for r,i in zip(rows,[0,7]):
        q=[x for x in d if int(x["step"])==i]
        assert [int(x["seed"]) for x in q]==FRESH
        avg=lambda k:statistics.mean(float(x[k]) for x in q)
        for name,src in (("product_mean","neo"),("control_mean","control"),
                         ("reference_mean","cycles"),("reference_control_mean","cycles_control")):
            matches(r[name],avg(src))
        ref=avg("cycles")
        e=[100*(float(x["neo"])-float(x["cycles"]))/ref for x in q]
        matches(statistics.stdev(e)/4,r["energy_se_pp"])
        means.append(q)
    assert all(x["cycles"]==y["cycles"] and x["cycles_control"]==y["cycles_control"] for x,y in zip(*means))
    shifts=[100*(float(y["neo"])-float(x["neo"]))/ref for x,y in zip(*means)]
    matches(statistics.mean(shifts),rows[-1]["shift_pp"])
    matches(statistics.stdev(shifts)/4,rows[-1]["shift_se"])


def trace(key,mode,pairs,commits):
    targets=selected(pairs,mode)
    groups=defaultdict(list)
    seed_data=defaultdict(list)
    for path in sorted((D/"trace").glob(key+"-"+mode+"-*.csv")):
        dest=seed_data if path.name.endswith("-draws.csv") else groups
        for r in table("trace/"+path.stem): dest[r["case"]].append(r)
    assert groups.keys()==targets.keys(),(key,mode,len(groups),len(targets))
    independent=mode=="seeds"
    assert set(seed_data)==(set(groups) if independent else set())
    results={}
    fields=SCREEN if mode=="screen" else FINAL
    max_drift=0.
    max_repeat=0.
    for k,rows in groups.items():
        plan=[0,7] if independent else [*range(8),0,7]
        assert [int(r["step"]) for r in rows]==plan
        assert [int(r["repeat"]) for r in rows]==[int(i>=8) for i in range(len(rows))]
        assert len({r["cycles_pair"] for r in rows})==1
        for r,i in zip(rows,plan):
            assert r["commit"]==commits[i]["commit"] and r["binary"]==commits[i]["probe"]
            assert int(r["spp"])==targets[k] and int(r["seeds"])==(16 if independent else 2)
            assert (not bad(nums(r)))==(r["passed"]=="True")
            x,t,y,u=[float(r[f]) for f in ("product_mean","control_mean","reference_mean","reference_control_mean")]
            assert min(x,y,t,u)>0
            matches(100*(x/y-1),r["delta_pct"])
            matches(100*abs(x/t-y/u),r["clip_gap_pp"])
            if mode=="final": assert r["cycles_pair"]==pairs[k][0]["cycles_digest"]
        if mode=="final" and key=="r6":
            for expected,r in zip(pairs[k],(rows[0],rows[7])):
                for which in ("neo","cycles"):
                    field=which+"_half_error_pct"
                    assert abs(float(r[field])-float(expected[field]))<EPS,(k,field,r[field],expected[field])
                    assert r[which+"_isolated"]==expected[which+"_isolated"]
            for i in range(1,8):
                q,r=rows[i-1],rows[i]
                moved=abs(float(q["neo_half_error_pct"])-float(r["neo_half_error_pct"]))>EPS
                if moved or q["neo_isolated"]!=r["neo_isolated"]: assert i==2,(k,i)
        if independent:
            draws(rows,seed_data[k])
            results[k]=dict(fresh0=nums(rows[0]),fresh7=nums(rows[1]),shift=float(rows[1]["shift_pp"]),
                            se=float(rows[1]["shift_se"]))
            continue
        a,b=[nums(r,fields) for r in pairs[k]]
        drift=max(delta(a,nums(rows[0])),delta(b,nums(rows[7])))
        repeat=max(delta(nums(rows[0]),nums(rows[8])),delta(nums(rows[7]),nums(rows[9])))
        max_repeat=max(max_repeat,repeat)
        max_drift=max(max_drift,drift)
        steps=[i for i in range(1,8) if delta(nums(rows[i-1]),nums(rows[i]))>EPS]
        assert drift<=EPS and repeat<=EPS,(key,k,mode,drift,repeat)
        if delta(a,b)>EPS:
            assert steps==[2],(key,k,mode,steps)
        else:
            assert not steps,(key,k,mode,steps)
        results[k]=dict(steps=steps,repeat_pp=repeat,drift_pp=drift,
                        peak_on=float(rows[7]["peak_change"]),peak_off=float(rows[7]["peak_control_change"]))
    return dict(n=len(targets),spp1024=sum(v==1024 for v in targets.values()),max_repeat=max_repeat,
                max_drift=max_drift),results


def differences(key,mode,pairs,info,extra):
    rows=[]
    fields=SCREEN if mode=="screen" else FINAL
    status="screen" if mode=="screen" else "status"
    for k,(x,y) in pairs.items():
        a,b=nums(x,fields),nums(y,fields)
        if k not in info and (mode!="screen" or x["spp"]!="1024" or a==b):continue
        replay=info.get(k,{})
        d=movement(a,b)
        steps=replay.get("steps",[])
        fresh=extra.get(k) if mode=="final" else None
        row=dict(profile=key,stage=mode,case=k,node=x["node"],side=x["side"],spp=int(x["spp"]) if mode=="final" else 64,
                 before=x[status],after=y[status],step=" ".join(map(str,steps)),
                 source="e89f5b49" if steps==[2] else "",replayed=int(k in info),
                 worse=" ".join(n for n,v in zip(METRICS,d) if v>EPS),
                 better=" ".join(n for n,v in zip(METRICS,d) if v<-EPS),
                 new_miss=" ".join(n for n in bad(b) if n not in bad(a)),
                 recovered=" ".join(n for n in bad(a) if n not in bad(b)))
        for i,f in enumerate(METRICS):
            row[f+"_freeze"]=a[i]
            row[f+"_seven"]=b[i]
            row[f+"_abs_change_pp"]=d[i]
            for stage in (0,7): row[f+"_fresh"+str(stage)]=fresh["fresh"+str(stage)][i] if fresh else ""
        for f in ("neo_half_error_pct","neo_isolated","neo_clip_pct","cycles_clip_pct"):
            row[f+"_freeze"]=x[f] if mode=="final" else ""
            row[f+"_seven"]=y[f] if mode=="final" else ""
        for field in ("drift_pp","repeat_pp","peak_on","peak_off"): row[field]=replay.get(field,"")
        for field in ("shift","se"): row["fresh_"+field+"_pp"]=fresh[field] if fresh else ""
        rows.append(row)
    return rows


def counts(rows):
    out={}
    for side in ("worse","better"):
        out[side]=[r["case"] for r in rows if r[side]]
    out["changed"]=[r["case"] for r in rows if r["step"]]
    for f in METRICS:
        x=[r[f+"_abs_change_pp"] for r in rows]
        out[f]=dict(worse=sum(d>EPS for d in x),better=sum(d<-EPS for d in x),
                    tiny_up=sum(0<d<=EPS for d in x),tiny_down=sum(-EPS<=d<0 for d in x),
                    largest_increase=max(x),largest_reduction=min(x))
    return out


def production(commits):
    steps=js("source")["steps"]
    stages={"freeze":0,"five":5,"film":6,"next":7,"guard":8}
    expo=js("film")
    cpu=expo["cycles"]
    assert cpu["device"]=="CPU" and cpu["version"]=="5.3.0" and cpu["minimum"]==0
    assert [r["film"] for r in cpu["results"]]==[1,5,.25,0]
    assert all(r["maximum_error"]==r["view"]==0 for r in cpu["results"])
    exports=js("exports")
    films=expo["stages"]
    for stage,i in stages.items():
        f=films[stage]
        assert exports[stage]["commit"]==f["commit"]==commits[i]["commit"]
        assert exports[stage]["source"]==steps[min(i,7)]["capture"]
        assert (f["film"],f["view"],f["triangles"])==(None if i<6 else 5,0,12)
        if i==5:
            assert not f["samples"]
            continue
        s=f["samples"]
        assert [x["input"] for x in s]==[None,1,5,.25,0]
        assert len({x["other"] for x in s})==1 and s[0]["mean"]>0
        for r in s:
            factor=r["input"] if i>=6 and r["input"] is not None else 1
            matches(s[0]["mean"]*factor,r["mean"],1.e-7)
    assert films["film"]["samples"]==films["next"]["samples"]==films["guard"]["samples"]
    assert exports["next"]["files"]==exports["guard"]["files"]
    chart=js("chart")
    assert chart["next"]==chart["guard"] and chart["five"]==chart["film"]
    assert chart["freeze"]["sockets"]==chart["five"]["sockets"]
    assert chart["freeze"]["stored"]==[384,384] and chart["freeze"]["red_range"]==[125,125]
    assert chart["five"]["pixel_hash"]==chart["next"]["pixel_hash"]
    assert chart["next"]["stored"]==[768,768] and chart["next"]["red_range"]==[18,232]
    for i,color,value in ((0,[0,223,0],192),(4,[206,223,85],213)):
        assert chart["film"]["sockets"][i:i+4]==[color,color,color,[223]*3]
        assert chart["next"]["sockets"][i:i+4]==[[value]*3,[value]*3,color,[223]*3]
    lamp=js("lamps")
    boundary=js("boundary")
    assert boundary["binary"]==lamp["binary"]==commits[7]["production"]
    assert boundary["label"]==HEAD and all(boundary["tests"].values()) and len(boundary["tests"])==8
    assert len(table("boundary"))==14 and all(r["binary"]==boundary["binary"] for r in table("boundary"))
    assert boundary["rear"]==[0]*4 and lamp["normal_test_status"]==lamp["lamp_test_status"]==0
    for k in ("disk","ellipse","rectangle"):
        assert lamp["lamp"][k]["outside"]==0 and lamp["lamp"][k]["passed"]
    blue=js("blue")
    assert blue["five"]==blue["film"]==blue["next"]==blue["guard"]
    assert blue["freeze"]["slope_rms"]>.02 and blue["next"]["slope_rms"]<1.e-12
    assert blue["next"]["samples"]==5187
    return {"light_shapes":3,"boundary":8,"cases":14,"film":films["next"]["film"],"chart_luma":[192,213]}


def check_chunks(commits):
    rows=js("chunks")
    mid=js("chunk-steps")
    assert len(rows)==12 and len(mid)==10
    stages={"freeze":0,"film":6,"next":7,"guard":8}
    matrix={}
    for r in rows+mid:
        i=stages[r["stage"]] if "stage" in r else r["step"]
        if i in (0,6,7,8):assert r["binary"]==commits[i]["production"]
        else:assert r["metal"]==commits[i]["metal"]
        assert r["commit"]==commits[i]["commit"] and r["seeds"]==[42,43] and r["spp"]==8
        g=r["gain"]
        assert (i,g) not in matrix
        matrix[i,g]=r["rgb"]
        if i in (6,7) and g==0:
            assert r["exit"]!=0 and r["failure"]=="duplicate linear sample chunk" and r["rgb"] is None
        else:
            assert r["exit"]==0 and (r["peak"]==0)==(i==8 and g==0) and len(r["rgb"])==64
    assert all(matrix[i,1]==matrix[i,0] for i in range(6))
    assert matrix[0,5]==matrix[0,1] and matrix[5,1]==matrix[6,1]
    for g in (1,5): assert matrix[6,g]==matrix[7,g]==matrix[8,g]
    return dict(failed_zero=[6,7],fixed=8,nonzero_equal=[1,5],
                gain1_changes=[i for i in range(1,9) if matrix[i,1]!=matrix[i-1,1]])


def check_unit():
    data=js("unit")
    counts={"film":3,"transport":8,"maps":14}
    for k,n in counts.items():
        r=data[k]
        assert r["commit"]==HEAD and n==len(set(r["tests"]))==r["count"]
        assert all(t.endswith(" ... ok") for t in r["tests"])
    assert data["transport"]["binary"]==js("main/build")["binaries"]["libtests"]
    return counts


def glass_inventory():
    inventory=table("glass-inputs")
    raw=table("main/r6")
    assert len(inventory)==len({r["scene_sha256"] for r in inventory})==len(raw)
    smooth={}
    for r,a in zip(inventory,raw):
        assert (r["case"],r["hero"],r["side"])==(a["case"],a["node"],a["side"])
        assert int(r["usable"])==int(a["status"]!="black-both")
        for name in ("hero","side"):
            assert bool(r[name+"_glass"])==(r[name]=="glass")
        if r["hero"]=="glass":matches(r["hero_glass"],a["roughness"])
        obs=[n for n in ("hero","side") if r[n+"_glass"] and not float(r[n+"_glass"])]
        assert obs==r["smooth"].split()
        if obs and int(r["usable"]):smooth[r["case"]]=r["smooth"]
    assert Counter(smooth.values())=={"hero":23,"side":16}
    return smooth


def summarize():
    builds,commits=sources()
    base=js("main/build")
    assert js("main/r5")["signature"]==js("main/r6")["signature"]
    assert all(all(x[k]==y[k] for k in FIELDS) for x,y in zip(table("main/r5"),table("main/r6")))
    out=dict(freeze=FREEZE,seven=HEAD,guard=GUARD,builds=builds,fixed=check_fixed(),
             production=production(commits),unit=check_unit())
    out["smooth_glass"]=glass_inventory()
    rows=[]
    for key in ("r5","r6"):
        data=out[key]=cohort(key,base)
        pairs,data["transitions"]=cohort_pairs(key)
        final,info=trace(key,"final",pairs,commits)
        screen,pre=trace(key,"screen",pairs,commits)
        fresh,extra=trace(key,"seeds",pairs,commits)
        changes=differences(key,"final",pairs,info,extra)
        startup=differences(key,"screen",pairs,pre,{})
        rows+=changes+startup
        data["replays"]=dict(final=final,screen=screen,seeds=fresh)
        data["deltas"]=counts(changes)
        data["screen_moves"]=counts(startup)
        assert set(extra)==set(data["deltas"]["changed"])
        assert all("glass" in (pairs[k][0]["node"],pairs[k][0]["side"]) for k in extra)
        assert set(extra)==(set(out["smooth_glass"])-({"r5857"} if key=="r5" else set()))
        data["glass_primary"]=sum(out["smooth_glass"][k]=="hero" for k in extra)
        data["small_only_worse"]=sum(not r["step"] and any(r[f+"_abs_change_pp"]>0 for f in METRICS) for r in changes)
        data["fresh_failed"]={stage:[k for k,v in extra.items() if bad(v[stage])] for stage in ("fresh0","fresh7")}
        data["unaffected_failures"]=sum(k not in extra and y["status"]!="pass" for k,(x,y) in pairs.items())
        data["worse_still_passing"]=sum(pairs[k][0]["status"]==pairs[k][1]["status"]=="pass"
                                         for k in data["deltas"]["worse"])
        for field in METRICS:
            worse=[r for r in changes if field in r["worse"]]
            still=[r["case"] for r in worse if abs(r[field+"_fresh7"])-abs(r[field+"_fresh0"])>EPS]
            data["deltas"][field]["fresh_still_worse"]=still
        data["isolated_moves"]={k:[int(x["neo_isolated"]),int(y["neo_isolated"])]
            for k,(x,y) in pairs.items() if x["neo_isolated"]!=y["neo_isolated"]}
        assert data["isolated_moves"]==({} if key=="r5" else {"r884":[1,2],"r1093":[1,0]})
        diffs=[float(y["neo_half_error_pct"])-float(x["neo_half_error_pct"]) for x,y in pairs.values()]
        data["split_diagnostic"]=dict(up=sum(x>EPS for x in diffs),down=sum(x<-EPS for x in diffs),
                                      maximum_increase=max(diffs),maximum_reduction=min(diffs))
        data["fresh_over_two_se"]=[k for k,v in extra.items() if abs(v["shift"])>2*v["se"]]
        assert len(changes)==final["n"]
    assert out["r5"]["excluded"]==out["r6"]["excluded"]
    assert (out["r5"]["passed"],out["r6"]["passed"])==(979,930)
    assert out["r5"]["reasons"]=={"spatial":7,"clamp":1}
    assert out["r6"]["reasons"]=={"spatial":46,"energy+spatial":11}
    return out,rows


def main():
    if not __debug__:raise RuntimeError("assertions required")
    manifest=HERE/"SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            digest,name=line.split("  ",1)
            path=(HERE/name).resolve()
            assert HERE in path.parents and sha(path)==digest,name
    out,rows=summarize()
    out["chunks"]=check_chunks(js("stages")["commits"])
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    changes=stream.getvalue()
    if sys.argv[1:]==["--write"]:
        assert not manifest.exists()
        (D/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        (D/"changes.csv").write_text(changes)
    assert js("summary")==out and (D/"changes.csv").read_text()==changes
    print(HEAD,"R5 979/987 R6 930/987 white 9/9 both 45/45 6/6 spatial 8/9 scan 104/104 nodes 89/89 guard verified")


if __name__=="__main__": main()
