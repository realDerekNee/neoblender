"""Verify the paired Studio RGB frames and the two fixed Monster masks from production R30."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from freeze import D,FROZEN,PROD,git,lease,sha,dump
from compare import read,save

SOURCE=Path(os.getenv("P30","/Users/derek/Documents/NeoBlender-production/round30"))
LABELS="base0 data1 rr2 shape3 blue4 walk5".split()


def load(path):
    with Image.open(path) as im:
        a=np.array(im.convert("RGB"))
    assert a.shape==(1080,1080,3)
    return a


def checked(row,field,value):
    assert math.isclose(float(row[field]),float(value),abs_tol=1.e-6,rel_tol=2.e-7),(field,row[field],value)


def run():
    lease()
    mapping={r["label"]:r for r in read(SOURCE/"revision-map.csv")}
    snapshots={r["label"]:r for r in read(SOURCE/"steps.csv")
               if r["name"]=="monster" and r["tag"]=="release"}
    region={(r["label"],r["region"]):r for r in read(SOURCE/"regions.csv")
            if r["scene"]=="monster" and r["tag"]=="release"}
    index={r["job"]:r for r in read(SOURCE/"runs.csv") if r["job"].startswith("release-monster-")}
    ref_paths=sorted((SOURCE/"references").glob("monster-?.png"))
    assert len(ref_paths)==2
    refs=[load(p).astype("f4") for p in ref_paths]
    ref_sha=[sha(p) for p in ref_paths]
    zones_file=SOURCE/"regions.npz"
    with np.load(zones_file,allow_pickle=False) as f:
        z,names=f["zones"],list(map(str,f["zones_names"]))
    assert z.shape==(1080,1080)
    masks={k:z==names.index(k) for k in ("sheet","iris_glint","skin_rest","contact")}
    rows=[]
    raw=[]
    for i,label in enumerate(LABELS):
        record=mapping[label]
        delivered=record["delivered_candidate"]
        for key in ("crates","Cargo.toml","Cargo.lock","bench/production"):
            assert git("rev-parse",delivered+":"+key)==record[key]
            if not i: assert git("rev-parse",FROZEN+":"+key)==record[key]
        if i: assert git("rev-parse",delivered+"^1")==rows[-1]["delivered"]
        r=snapshots[label]
        assert r["seeds"]=="42/83" and int(r["spp"])==32 and r["sha"]==record["measured"]
        images=[]
        total=0
        for seed in (42,83):
            key=f"release-monster-{seed}-{label}"
            src=index[key]
            item=json.loads((SOURCE/"measurements"/(key+".json")).read_text())
            assert item["sha"]==record["measured"]==src["commit"] and item["refs"]==ref_sha
            assert item["name"]=="monster" and int(item["seed"])==seed and item["spp"]==32
            name=src["file"]
            assert Path(name).name==name
            img=load(SOURCE/"films"/name)
            digest=hashlib.sha256(img.tobytes()).hexdigest()
            assert digest==item["rgb_digest"]==src["rgb"]
            sse=[int(np.square(img.astype("i4")-a.astype("i4")).sum(dtype="i8")) for a in refs]
            assert sse==item["sse"]==[int(src["ref_a_sse"]),int(src["ref_b_sse"])]
            total+=sum(sse)
            raw.append(dict(label=label,seed=seed,job=key,rgb=digest,sse_A=sse[0],sse_B=sse[1]))
            images.append(img.astype("f4"))
        rmse=math.sqrt(total/(4*images[0].size))
        checked(r,"rmse",rmse)
        x,y=images
        a,b=refs
        # Recreate the original mask summary in float32 before an f64 reduction.
        error=sum(((v-a)**2+(v-b)**2).mean(2)*.5 for v in images)/2
        signed=(x+y)*.5-(a+b)*.5
        row=dict(step=i,label=label,measured=record["measured"],delivered=delivered,
                 crates=record["crates"],capture=record["bench/production"],rmse=rmse)
        for name,mask in masks.items():
            sub=region[label,name]
            assert int(sub["pixels"])==int(mask.sum())
            for metric,value in [("rmse",float(np.mean(error[mask],dtype="d")**.5)),
                                 ("signed",float(signed[mask].mean()))]:
                checked(sub,metric,value)
                row[name+"_"+metric]=value
        rows.append(row)
    assert rows[-1]["delivered"]==PROD
    save(D/"monster.csv",rows)
    save(D/"monster-pairs.csv",raw)
    dump(D/"monster-inputs.json",dict(source="NeoBlender-production/round30",commit=FROZEN,
         comparison="paired RGB from matching production input trees, no timing claims",
         reference_sha256=ref_sha,mask_sha256=sha(zones_file),pixels={k:int(m.sum()) for k,m in masks.items()},
         size=[1080,1080],spp=32,seeds=[42,83],source_files={n:sha(SOURCE/n) for n in
         ["revision-map.csv","regions.csv","steps.csv","runs.csv"]}))
    print("rechecked",len(raw),"renders",len(refs),"references",len(rows),"stages",flush=True)
    lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    run()
