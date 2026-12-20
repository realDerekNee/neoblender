"""Cross-check each run against the real parent and historical baselines."""
import argparse
from collections import Counter
from zipfile import ZipFile

from drive import HERE, OUTPUT, Run, dump, git, sha
from project import R9, ARCH
from compare import js, read, save, triggers, index
from certify import screening
from revision import record

R10=HERE.parent/"r10/measurements"
OLD=R9/"measurements/corrected"
FIELDS="index family unit shape seed node roughness side lights fog hdri dof motion alpha".split()
FROZEN="generator seeds scenes.py paired.py reference.py prepare.py accept.py".split()


def gates(folder):
    w=[l for l in (folder/"white.txt").read_text().splitlines() if l.endswith(" ... ok")]
    assert len(set(w))==9
    m=js(folder/"probe.json")
    b=js(folder/"build.json")
    assert m["revision"]==b["commit"] and m["probe_sha256"]==b["binaries"][m["binary"]]
    reports={}
    for profile in ("physics","product"):
        def table(name,k):
            return [r for r in read(folder/(name+".csv")) if r[k]==profile]
        checks,needle,cycles=table("checks","run"),table("needle","run"),table("cycles","profile")
        assert (len(checks),len(needle),len(cycles))==(45,6,9)
        failures=lambda rows,key,score="passed":[r[key] for r in rows if r[score]!="True"]
        reports[profile]=dict(common_failed=failures(checks,"check"),stress_failed=failures(needle,"check"),
                 mean_failed=failures(cycles,"case"),spatial_failed=failures(cycles,"case","spatial_passed"))
    if (folder/"scan.csv").is_file():
        scan=read(folder/"scan.csv")
        for k in (True,False):
            group=[r for r in scan if r["case"].startswith("r")==k]
            assert len(group)==(26 if k else 104)
            reports["legacy26" if k else "roughness104"]=dict(
                passed=sum(r["passed"]=="True" for r in group),
                energy_failed=failures(group,"case","energy_ok"),failed=failures(group,"case"))
    if (folder/"nodes.csv").is_file():
        a=index(R10/"nodes.csv")
        b=index(folder/"nodes.csv")
        assert len(b)==89 and b.keys()==a.keys()
        assert all(b[k][f]==a[k][f] for k in b for f in ["graphs","input_sha","r9_sha"])
        assert all(v["binary"]==js(folder/"build.json")["binaries"]["production"] for v in b.values())
        reports["nodes89"]=dict(failed=failures(b.values(),"case"),
                                identical_to_R9=sum(v.get("output_sha")==v["r9_sha"] for v in b.values()))
    return dict(white=len(w),**reports)


def table(path,key):
    m=js(path/(key+".json"))
    data={r["case"]:r for r in read(path/(key+".csv"))}
    assert not m["missing"] and not m["todo"] and len(data)==m["final"]["n"]==1000
    assert sum(r["status"]=="pass" for r in data.values())==m["final"]["passed"]
    for r in data.values():
        assert r["final"]=="1" and r["spp"]==("64" if r["screen"]=="pass" else "1024")
        triggers(r)
    return m,data


def validate(run,key,refs):
    folder=run.outputs
    manifest,data=table(folder,key)
    sig=manifest["signature"]
    m=js(run.record)
    assert sig["renderer"]==run.rev and sig[run.name]==m["binaries"][run.name]
    assert sig["instrument.rs"]==m["adapter"]
    with ZipFile(folder/(key+"-failed.zip")) as z:
        assert z.testzip() is None
        assert {r["image"] for r in data.values() if r["image"]}=={p for p in z.namelist() if p.endswith(".png")}
        assert all(bool(r["image"])==(r["status"]!="pass") for r in data.values())
    results=dict(screen=manifest["screen"],final=manifest["final"],
                 retries=sum(r["spp"]=="1024" for r in data.values()))
    raw=run.work/"batches"
    if raw.exists():
        assert screening(raw,key)==screening(ARCH/"corrected/batches",key)
        assert sorted(sha(p) for p in (raw/key).glob("*/*.json"))==sorted(r["digest"] for r in manifest["receipts"])
        results["screen_Cycles_matches_R9"]=1000
    moves=[]
    for label,ref in refs.items():
        before,old=table(ref,key)
        assert list(data)==list(old)
        assert sig["campaign.py"]==before["signature"].get("campaign.py",before["signature"].get("driver"))
        assert all(sig[n]==before["signature"][n] for n in FROZEN)
        assert all((r["blender"],r["settings"])==(before["receipts"][0]["blender"],before["receipts"][0]["settings"])
                   for r in manifest["receipts"])
        changed=[]
        counts=Counter()
        for k,x in data.items():
            y=old[k]
            assert all(x[f]==y[f] for f in FIELDS)
            if x["spp"]==y["spp"]:
                assert x["cycles_digest"]==y["cycles_digest"],(key,label,k)
                counts["same_budget_Cycles"]+=1
                if x["neo_digest"]==y["neo_digest"]: counts["same_budget_and_neo_hash"]+=1
            if x["status"]==y["status"]: continue
            move=("black_changed" if "black" in x["status"]+y["status"] else
                  "lost" if y["status"]=="pass" else "gained" if x["status"]=="pass" else "severity")
            changed.append((k,move))
            moves.append(dict(vs=label,case=k,node=x["node"],change=move,before=y["status"],after=x["status"],
                         old_reason=triggers(y),new_reason=triggers(x),
                         **{tag+f:r[f] for f in ["spp","delta_pct","nrmse_pct","clip_gap_pp"]
                            for tag,r in [("before_",y),("after_",x)]}))
        results[label]=dict(commit=before["signature"]["renderer"],**counts,
             **{t:[k for k,m in changed if m==t] for t in ["lost","gained","black_changed","severity"]})
    if moves: save(folder/(key+"-changes.csv"),moves)
    return results


def review(ref,parent=None,profiles=("r5","r6")):
    run=Run(ref)
    build=js(run.record)
    assert build["objects"]==record(run.rev)["objects"] and build["commit"]==run.rev
    refs={"R9":OLD,"R10_stock":R10,"R10_repaired":R10/"separated"}
    result=dict(commit=run.rev,gates=gates(run.outputs))
    if parent:
        full=git("rev-parse",parent)
        old=OUTPUT/full[:12]
        obj=record(full)["objects"]
        assert js(old/"build.json")["objects"]==obj
        refs["baseline"]=old
        result.update(baseline=full,identical_build_inputs=obj==build["objects"])
    for key in profiles:
        result[key]=validate(run,key,refs)
        check=result[key][list(refs)[-1]]
        print(key,result[key]["final"],"vs",list(refs)[-1],"lost",check["lost"],"gained",check["gained"])
    if len(profiles)==2:
        dump(run.outputs/"validation.json",result)
    print(result["gates"])


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("--baseline")
    p.add_argument("--profile",choices=("r5","r6"))
    a=p.parse_args()
    review(a.ref,a.baseline,[a.profile] if a.profile else ("r5","r6"))
