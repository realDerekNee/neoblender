"""Follow up flagged R6-setting 1024-spp pairs without modifying benchmark scores."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

import corrected  # select the published corrected probe and preserve the frozen plan
from campaign import BIN, NAME, WORK, draw, paired, sha, execute, check_lease

OUT=Path(__file__).resolve().parent/"measurements"
SEEDS=(233,9941)
EXTRA=tuple(70001+1009*i for i in range(32))
ENGINES=("metal","cycles")
DIR=WORK/"outliers"


def flagged():
    with (OUT/"corrected/r6.csv").open() as f:
        records={r["case"]:r for r in csv.DictReader(f) if r["spp"]=="1024" and
                 (int(r["neo_isolated"]) or int(r["cycles_isolated"]))}
    assert len(records)==8
    return records


def variants(selected):
    choices={}
    for case,rec in selected.items():
        for index in range(len(rec["lights"])):
            v=copy.deepcopy(rec)
            v["lights"][index]["energy"]*=.5
            choices[case+"L"+str(index)]=v
        v=copy.deepcopy(rec)
        v["world"]["strength"]*=.5
        choices[case+"W"]=v
        if "side" in rec["objects"]:
            v=copy.deepcopy(rec)
            del v["objects"]["side"]
            choices[case+"S"]=v
    return choices


def rerun(label,recipes,seeds=SEEDS,role="product6",**settings):
    baseline=paired.PROFILES["product"]
    paired.PROFILES["product"]=dict(baseline,**settings)
    paired.SEEDS=seeds
    try:
        with tempfile.TemporaryDirectory(dir=WORK) as t:
            out=Path(t)/label
            execute(out,recipes,role)
            plan=json.loads((out/"plan.json").read_text())
            actual=json.loads((out/"actual.json").read_text())
            assert plan["cycles"]==paired.settings(role,0)
            for key,c in plan["cases"].items():
                assert actual[key]["settings"]==dict(plan["cycles"],samples=c["spp"],seed=c["seed"])
            assert "Metal retry" not in (out/NAME/"run.log").read_text()
            res={}
            for case,r in recipes.items():
                films=np.empty((2,len(seeds),16,16,3))
                for j,seed in enumerate(seeds):
                    parts=[(f'{case}_{v["seed"]-seed}_{seed}',v) for v in paired.frames(r,seed,out)]
                    for i,folder in enumerate((out/NAME,out)):
                        films[i,j]=np.mean([paired.accept.rgb(folder,k,v) for k,v in parts],axis=0)
                res[case]=films
            print(label,"verified",len(res),len(seeds),flush=True)
            return res
    finally:
        paired.PROFILES["product"]=baseline
        paired.SEEDS=SEEDS


def locations(films):
    from scipy.ndimage import median_filter,convolve
    y=films.mean((0,3))
    high=(y>8*median_filter(y,size=3)) & (y>2*y.mean()) & (y>1e-4)
    return np.argwhere(high & (convolve(high.astype(int),np.ones((3,3),int),mode="constant")==1))


def write(name,rows):
    with (DIR/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metal_sums(recipes,seed_by_case):
    """Unmodified probe. Only query cumulative sample sums for the selected pixel."""
    import subprocess as sp
    check_lease()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        out=Path(tmp)/"prefix"
        job=paired.prepare(out,recipes,profile="product6")
        dest=out/NAME
        dest.mkdir()
        env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
        cmd=["nice","-n","12",str(BIN),str(out/"plan.json"),str(dest),"metal"]
        p=sp.run(cmd,env=env,stdout=sp.PIPE,stderr=sp.PIPE,text=True)
        if p.returncode or "Metal retry" in p.stderr:
            raise RuntimeError(p.stderr[-800:])
        records={d["name"]:d for d in map(json.loads,p.stdout.splitlines())}
        assert records.keys()==job["cases"].keys()
        assert all(r["device"]=="metal" and r["denoiser"]=="none" for r in records.values())
        sums={}
        for name,rec in recipes.items():
            key=seed_by_case[name]
            result=0
            for v in paired.frames(rec,key["seed"],out):
                file=f'{name}_{v["seed"]-key["seed"]}_{key["seed"]}'
                result=result+v["spp"]*paired.accept.rgb(dest,file,v)[key["y"],key["x"]]
            sums[name]=result
        return sums


def prefixes(cases,peaks):
    # Find the first prefix carrying half the pixel total. A crossing on a
    # bright sample is only informative if its individual share is also high.
    points={r["case"]:r for r in peaks if r["engine"]=="metal"}
    count={k:4 if cases[k].get("travel") else 1 for k in points}
    lo={k:0 for k in points}
    hi={k:1024//count[k] for k in points}
    lower={k:np.zeros(3) for k in points}
    upper=metal_sums({k:cases[k] for k in points},points)
    total={k:x.copy() for k,x in upper.items()}
    for k,v in points.items():
        np.testing.assert_allclose(total[k],1024*np.array([v[j] for j in "RGB"]),rtol=1e-5,atol=.0001)
    consistent={k:True for k in points}
    while True:
        mid={k:(lo[k]+hi[k])//2 for k in points if hi[k]-lo[k]>1}
        if not mid: break
        sums=metal_sums({k:dict(cases[k],spp=n*count[k]) for k,n in mid.items()},points)
        for k,v in sums.items():
            consistent[k] &= bool(np.all(v>=lower[k]-.01) and np.all(v<=upper[k]+.01))
            if v.mean()<.5*total[k].mean():
                lo[k],lower[k]=mid[k],v
            else:
                hi[k],upper[k]=mid[k],v
    results=[]
    # Replay the last two prefixes, with and without each individual intervention.
    variants_by_case=variants(cases)
    for index in (0,1):
        tests={}
        mapping={}
        for k in points:
            n=(lo if index==0 else hi)[k]*count[k]
            if not n: continue
            for op in ("","W","S","L0","L1","L2"):
                source=cases[k] if not op else variants_by_case.get(k+op)
                if source is not None:
                    tests[k+op]=dict(source,spp=n)
                    mapping[k+op]=points[k]
        sums=metal_sums(tests,mapping) if tests else {}
        if not index:
            previous=sums
    for k,p in points.items():
        v=upper[k]-lower[k]
        row=dict(case=k,seed=p["seed"],x=p["x"],y=p["y"],strata=count[k],index=lo[k],
                 monotonic=consistent[k],share_pct=100*v.mean()/total[k].mean(),
                 R=v[0],G=v[1],B=v[2],mean=v.mean(),replay_error=float(np.max(np.abs(
                    sums[k]-previous.get(k,0)-v))))
        for op in ("L0","L1","L2","W","S"):
            row[op]=float((sums[k+op]-previous.get(k+op,0)).mean()) if k+op in sums else ""
        results.append(row)
    write("outlier-prefix.csv",results)
    print("prefixes",[(r["case"],r["index"],round(r["share_pct"],2)) for r in results])


def run():
    check_lease()
    DIR.mkdir(exist_ok=True)
    recs=flagged()
    base=draw()
    cases={name:dict(base[name],spp=1024) for name in recs}
    expected=json.loads((OUT/"corrected/r6.json").read_text())["signature"]
    assert sha(BIN)==expected["audit9"]
    orig=rerun("original",cases)
    control=rerun("noclamp",cases,role="control6")
    digests=[]
    for key,r in recs.items():
        for i,engine in enumerate(ENGINES):
            h=hashlib.sha256()
            for films in (orig[key],control[key]):
                for j in sorted(range(2),key=lambda j:str(SEEDS[j])):
                    h.update(films[i,j].tobytes())
            old=r[("neo" if i==0 else "cycles")+"_digest"]
            digests.append(dict(case=key,engine=engine,digest=h.hexdigest(),matches=h.hexdigest()==old))
    write("outlier-replay.csv",digests)
    alt=rerun("newseeds",cases,seeds=EXTRA)
    totals=[]
    for k,a in orig.items():
        for i,engine in enumerate(ENGINES):
            for j,seed in enumerate(SEEDS+EXTRA):
                x=a[i,j] if j<2 else alt[k][i,j-2]
                totals.append(dict(case=k,engine=engine,seed=seed,original=int(j<2),mean=x.mean(),
                                  largest_pixel=x.mean(2).max(),isolated=len(locations(x[None]))))
    write("outlier-seeds.csv",totals)
    changed=rerun("interventions",variants(cases))
    cap=rerun("cap",cases,sample_clamp_indirect=10)
    depth={d:rerun("max"+str(d),cases,max_bounces=d) for d in (0,1,2,3,4,6)}
    peaks=[]
    stats=[]
    for k,r in recs.items():
        a=orig[k]
        m,c=alt[k].mean(1)
        stats.append(dict(case=k,metal=m.mean(),cycles=c.mean(),energy_pct=100*(m.mean()/c.mean()-1),
                          nrmse_pct=100*np.linalg.norm(m-c)/np.linalg.norm(c),old_energy_pct=r["delta_pct"],
                          old_nrmse_pct=r["nrmse_pct"],new_halves_metal_pct=50*np.linalg.norm(alt[k][0,:16].mean(0)-
                          alt[k][0,16:].mean(0))/np.linalg.norm(c),new_halves_cycles_pct=50*np.linalg.norm(
                          alt[k][1,:16].mean(0)-alt[k][1,16:].mean(0))/np.linalg.norm(c)))
        for i,engine in enumerate(ENGINES):
            for y,x in locations(a[i]):
                j=int(a[i,:,y,x].mean(1).argmax())
                def at(b):
                    return float(b[i,j,y,x].mean())
                row=dict(case=k,engine=engine,x=x,y=y,seed=SEEDS[j],bright=at(a),
                         other=a[i,1-j,y,x].mean(),new_median=np.median(alt[k][i,:,y,x].mean(1)),
                         new_max=alt[k][i,:,y,x].mean(1).max(),cap10=at(cap[k]))
                for d,films in depth.items():
                    row["depth"+str(d)]=at(films[k])
                for op in ("L0","L1","L2","W","S"):
                    row[op]=at(changed[k+op]) if k+op in changed else ""
                # Keep three-channel point measurements, never the image.
                for ch,letter in enumerate("RGB"):
                    row[letter]=a[i,j,y,x,ch]
                    row[letter+"_other"]=a[i,1-j,y,x,ch]
                    row[letter+"_median"]=np.median(alt[k][i,:,y,x,ch])
                    for li in ("L0","L1","L2","W"):
                        row[letter+"_"+li]=changed[k+li][i,j,y,x,ch] if k+li in changed else ""
                peaks.append(row)
    write("outlier-peaks.csv",peaks)
    write("outlier-summary.csv",stats)
    print("matched",sum(v["matches"] for v in digests),len(digests),"isolated",len(peaks))
    prefixes(cases,peaks)
    assert all(v["matches"] for v in digests)
    assert len(peaks)==sum(int(r["neo_isolated"])+int(r["cycles_isolated"]) for r in recs.values())


if __name__=="__main__":
    if "--plan" in sys.argv:
        base=draw()
        subset={k:dict(base[k],spp=1024) for k in flagged()}
        assert paired.SEEDS==SEEDS
        print("validated",len(subset),len(variants(subset)),BIN,sha(BIN))
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            for group,recipes in (("orig",subset),("interventions",variants(subset))):
                plan=paired.prepare(Path(tmp)/group,recipes,profile="product6")
                print(group,len(plan["cases"]))
    else:
        run()
