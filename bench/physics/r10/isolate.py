"""Counterfactual Metal paths on the same two seeds. This is a diagnostic only."""
import copy, json, os, subprocess as sp, tempfile, sys
from pathlib import Path
import numpy as np
from random10 import runner
from project import WORK, PROBE, OUT, sha
from compare import save, read
from project import ARCH
LEGACY=ARCH/"corrected/probe/audit9"
paired=runner.paired
SEEDS=(233,9941)


def conditions():
    for name,b in [("r9",LEGACY),("native",runner.BIN),("runtime",WORK/(PROBE+".jit"))]:
        yield name,b,{}
        if name!="runtime":
            yield name+"_fused",b,{"NB_WAVEFRONT":"0"}
            yield name+"_split",b,{"NB_WAVEFRONT":"1"}
    yield "safe",runner.BIN,{"NB_METAL_SAFE_MATH":"1"}


def variants(cases,key):
    v=dict(cases[key],spp=1024)
    yield "orig",v
    for i,l in enumerate(v["lights"]):
        w=copy.deepcopy(v)
        w["lights"]=[w["lights"][i]]
        w["world"]["strength"]=0
        yield f"light{i}",w
        w=copy.deepcopy(v)
        w["lights"][i]["energy"]*=.5
        yield f"half{i}",w
    w=copy.deepcopy(v)
    w["lights"]=[]
    yield "world",w
    w=copy.deepcopy(v)
    w["world"]["strength"]=0
    yield "noWorld",w
    if "side" in v["objects"]:
        w=copy.deepcopy(v)
        del w["objects"]["side"]
        yield "noSide",w
    if v["world"].get("fog_density"):
        w=copy.deepcopy(v)
        w["world"]["fog_density"]=0
        yield "noFog",w
    if key=="r11072":
        for label,angle in [("delta",0.),("small",1.),("wide",16.)]:
            w=copy.deepcopy(v)
            w["lights"][0]["kind"]["angle_deg"]=angle
            yield label,w
        w=copy.deepcopy(v)
        w["lights"][1]["kind"]["radius"]=0
        yield "noRadius",w
        w=copy.deepcopy(v)
        w["objects"]["hero"]["material"]["ior"]=1.
        yield "noSpec",w


def metal(binary,opts,cases,role):
    runner.check_lease()
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        target=Path(td)/"probe"
        job=paired.prepare(target,cases,profile=role)
        env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
        env.update(paired.flags("metal",role,0,False))
        env.update(opts)
        p=sp.run([binary,target/"plan.json",target,"metal"],env=env,stdout=sp.PIPE,stderr=sp.PIPE,text=True)
        assert not p.returncode and "Metal retry" not in p.stderr,p.stderr[-1000:]
        data=[json.loads(t) for t in p.stdout.splitlines()]
        assert len(data)==len(job["cases"])==len(set(r["name"] for r in data))
        for r in data:
            c=job["cases"][r["name"]]
            assert (r["spp"],r["seed"],r["device"],r["denoiser"])==(c["spp"],c["seed"],"metal","none")
        result={}
        for name,v in cases.items():
            frames=[]
            for seed in SEEDS:
                layers=[paired.accept.rgb(target,f'{name}_{w["seed"]-seed}_{seed}',w) for w in paired.frames(v,seed,target)]
                frames.append(np.mean(layers,axis=0))
            result[name]=np.array(frames)
        return result


def run(targets):
    pool=runner.draw()
    cases={k+"_"+label:w for k in targets for label,w in variants(pool,k)}
    rows=[]
    baseline={}
    for tag,bin,opts in conditions():
        print(tag,len(cases),flush=True)
        active=cases if tag in ["r9","native","native_fused","runtime"] else {k:v for k,v in cases.items() if k.endswith("_orig")}
        for role in ["product","control"]:
            if role=="control" and tag not in ["r9","native"]:
                active={k:v for k,v in active.items() if k.endswith("_orig")}
            data=metal(bin,opts,active,role)
            if not baseline.get(role):baseline[role]=data
            for name,img in data.items():
                k,label=name.split("_",1)
                ref=baseline[role][name]
                delta=img.mean()-ref.mean()
                rows.append(dict(case=k,variant=label,profile=role,engine=tag,mean=img.mean(),r9=ref.mean(),
                    seed233=img[0].mean(),seed9941=img[1].mean(),change=delta,
                    change_pct=100*delta/ref.mean() if ref.mean() else None,peak=img.mean(3).max(),
                    nrmse=100*np.linalg.norm(img.mean(0)-ref.mean(0))/np.linalg.norm(ref.mean(0)) if ref.mean() else None,
                    binary=sha(bin)))
        save(OUT/"isolate.csv",rows)


if __name__=="__main__":
    if "check" in sys.argv:
        cases=runner.draw()
        print([k for k,_ in variants(cases,"r11072")])
        print([(name,b.is_file()) for name,b,_ in conditions()])
    else:
        targets=sys.argv[1:] or ["r11072","r2524"]
        run(targets)
