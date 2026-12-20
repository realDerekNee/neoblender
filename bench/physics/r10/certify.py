"""Require frame, seed, settings and case parity. Recompute every decision from the tables."""
from collections import Counter
import json
from project import ARCH, OUT, WORK, sha
from compare import index, js, read, save, triggers, OLD


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")


def screening(folder,key):
    items=[r for p in sorted((folder/key/"screen").glob("*.json")) for r in js(p)["rows"]]
    assert len(items)==1000
    data={r["case"]:r["cycles_digest"] for r in items}
    assert len(data)==1000
    return data


def frozen(new,separated=False):
    summary={}
    dirs={"R9":(OLD,ARCH/"corrected/batches"),"stock":(OUT,WORK/"batches")}
    if new: dirs["patch"]=(OUT/"directional",WORK/"directional")
    if separated: dirs["separated"]=(OUT/"separated",WORK/"separated")
    for key in ("r5","r6"):
        cur=summary[key]={}
        old=before=None
        for label,(folder,batches) in dirs.items():
            data=index(folder/(key+".csv"))
            m=js(folder/(key+".json"))
            assert len(data)==m["final"]["n"]==1000 and m["missing"]==m["todo"]==0
            n=Counter(r["status"] for r in data.values())
            assert n["pass"]==m["final"]["passed"] and n["black-both"]==13 and n["black-one"]==0
            for row in data.values():
                assert (row["screen"]=="pass")== (int(row["spp"])==64)
                assert int(row["spp"]) in (64,1024)
                triggers(row)
            screen=screening(batches,key)
            if old is None: old,before=data,screen
            assert old.keys()==data.keys() and screen==before
            paired=[k for k in data if old[k]["spp"]==data[k]["spp"]]
            assert all(data[k]["cycles_digest"]==old[k]["cycles_digest"] for k in paired)
            assert all((old[k]["status"]=="black-both")==(data[k]["status"]=="black-both") for k in data)
            cur[label]=dict(passed=n["pass"],eligible=len(data)-n["black-both"],retry=m["final"]["n"]-m["screen"]["passed"],
                same_screen_reference=len(screen),same_final_reference=len(paired),other_budget=len(data)-len(paired),
                lost=[k[0] for k in data if old[k]["status"]=="pass" and data[k]["status"]!="pass"],
                gained=[k[0] for k in data if data[k]["status"]=="pass" and old[k]["status"]!="pass"])
            print(key,label,cur[label])
        for folder in ([OUT/"directional",OUT/"separated"] if separated else [OUT/"directional"] if new else []):
            a,b=[index(p/(key+"-extra-seeds.csv"),("case","engine","seed")) for p in (OUT,folder)]
            assert a.keys()==b.keys()
            assert all(a[k]["digest"]==b[k]["digest"] for k in a if k[1]=="cycles")
            # A second launch of the same R9 Metal executable can vary in low
            # float bits. Report hash misses and the actual summary deltas.
            keys=[k for k in a if k[1]=="r9"]
            maxima={f:max(abs(float(a[k][f])-float(b[k][f])) for k in keys)
                    for f in ("mean","control_mean","peak")}
            cur[folder.name+"_extra_replay"]=dict(cycles_hash_matches=len(keys),r9_pairs=len(keys),
                r9_hash_misses=sum(a[k]["digest"]!=b[k]["digest"] for k in keys),r9_max_abs=maxima)
            assert all(v < 1.e-8 for v in maxima.values())
            e,f=[index(p/(key+"-extra.csv"),("case","engine")) for p in (OUT,folder)]
            assert all(e[k]["passed"]==f[k]["passed"] for k in e if k[1]=="r9")
            assert len(set(k[2] for k in a))==16
    return summary


def nodes(target):
    a,b=[index(f/"nodes.csv") for f in (OUT,target)]
    assert a.keys()==b.keys() and len(b)==89
    assert all(a[k][field]==b[k][field] for k in a for field in ["input_sha","r9_sha","graphs"])
    assert len(set(r["binary"] for r in b.values()))==1
    assert not any(r.get("error") for r in b.values())
    save(target/"nodes-vs-stock.csv",[dict(case=k[0],graphs=a[k]["graphs"],
        r9_ratio=a[k]["r9_ratio"],stock_ratio=a[k]["ratio"],new_ratio=b[k]["ratio"],
        r9_delta=a[k]["r9_energy_pct"],stock_delta=a[k]["energy_pct"],new_delta=b[k]["energy_pct"],
        stock=a[k]["passed"],patched=b[k]["passed"],nrmse_vs_r9=b[k]["nrmse_vs_r9"]) for k in a])
    return dict(stock=sum(r["passed"]=="True" for r in a.values()),patched=sum(r["passed"]=="True" for r in b.values()),
                failed=[k[0] for k in b if b[k]["passed"]!="True"],graphs=sum(int(r["graphs"])>0 for r in b.values()),
                r9_identical=sum(r["output_sha"]==r["r9_sha"] for r in b.values()))


def history():
    a=index(OUT/"history.csv",("case","revision","profile"))
    profiles={"r5":"product","r6":"product6"}
    rows=[]
    for key,profile in profiles.items():
        for r in read(OUT/(key+"-vs-r9.csv")):
            if r["move"] not in ("lost","gained"): continue
            name=r["case"]
            for h,folder in [("r9",OLD),("d4b69a44",OUT),("c865bcca",OUT/"directional")]:
                x=a[name,h,profile]
                y=index(folder/(key+".csv"))[name,]
                if y["spp"]=="1024":
                    for col in ("delta_pct","nrmse_pct","clip_gap_pp"):
                        assert abs(float(x[col])-float(y[col])) < 2e-4,(name,h,col,x[col],y[col])
            order=[v for (k,h,f),v in a.items() if name==k and f==profile]
            rows.extend(dict(budget=key,move=r["move"],**v) for v in order)
    save(OUT/"history-gates.csv",rows)


if __name__=="__main__":
    import sys
    run="final" in sys.argv
    data=frozen(run,"--volume" in sys.argv)
    if run:
        history()
        data["nodes"]=nodes(OUT/sys.argv[2])
        dump(OUT/"verification.json",data)
        print(data["nodes"])
