"""Extend the same draw stream, including SSS, in paired and SSS partitions per lease."""
import argparse
import json
from pathlib import Path
import shutil

from paired import AUDIT, prepare, run, render_batch, collect, generate, vars_for_replay


def partition(start, count, seed, width, spp):
    paired, walk = {}, {}
    for i in range(start,start+count):
        v=generate(i,seed)
        target=walk if v["objects"].get("hero",{}).get("node")=="sss" else paired
        target[f"r{i}"]=dict(v,w=width,h=width,spp=spp,map_resolution=64)
    return paired,walk


def main(args):
    args.probes=[args.before,args.after]
    saved=vars_for_replay(args)
    for start in range(args.start,args.start+args.count,args.batch):
        count=min(args.batch,args.start+args.count-start)
        if shutil.disk_usage(AUDIT).free < 400_000_000+count*60_000:
            raise RuntimeError(f"insufficient space for {count} new scenes")
        datasets=partition(start,count,args.seed,args.width,args.spp)
        jobs=[]
        for base,recipes,binaries in zip(("pairs","walk"),datasets,(args.probes,[args.after])):
            if not recipes:
                continue
            path=args.out/base/f"shard-{start:06}"
            if (path/"done").exists():
                if json.loads((path/"done").read_text())!=saved:
                    raise ValueError("resume options changed")
                continue
            prepare(path,recipes)
            jobs.append((path,binaries))
        print("indices",start,start+count,"paired/SSS",*[len(d) for d in datasets],flush=True)
        with render_batch() as batch:
            for folder,binaries in jobs:
                run(folder,binaries,batch=batch)
        for folder,binaries in jobs:
            recipes=json.loads((folder/"recipes.json").read_text())
            for b in binaries:
                rows=collect(folder,recipes,b)
                both=sum(r["passed"] and r["spatial_passed"] for r in rows.values())
                print(folder,b,len(rows),"passed",both,flush=True)
            (folder/"done").write_text(json.dumps(saved))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--batch",type=int,default=1408)
    p.add_argument("--seed",type=int,default=61743)
    p.add_argument("--width",type=int,default=16)
    p.add_argument("--spp",type=int,default=64)
    p.add_argument("--before",default="before")
    p.add_argument("--after",default="split")
    args=p.parse_args()
    if args.start<0 or min(args.batch,args.count,args.width,args.spp)<1:
        p.error("expected nonnegative start and positive dimensions")
    main(args)
