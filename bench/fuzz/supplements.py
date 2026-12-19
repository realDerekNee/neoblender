"""The R1 short renders, queued together to avoid repeated contention for the device."""
from pathlib import Path
import argparse
import json

from paired import prepare, run, render_batch, collect
from scenes import generate
from reduce import choose, variants


def walks(seed, total, offset, spp):
    candidates=(generate(i,seed) for i in range(total))
    data=[v for v in candidates if v["objects"].get("hero",{}).get("node")=="sss"]
    return {f'r{q["index"]}':dict(q,w=16,h=16,spp=spp,map_resolution=64) for q in data[offset:]}


def generate_reductions(parent,out):
    jobs,groups={},{}
    base=json.loads((parent/"recipes.json").read_text())
    for case in ("r315","r130","r144","r311","r206","r256"):
        groups[case]={}
        recipe=dict(base[case],w=20,h=20,spp=512)
        for item,mask,exhaustive in variants(recipe,7):
            name=f"v{len(jobs)}"
            jobs[name]=item
            groups[case][name]=(mask,exhaustive)
    prepare(out,jobs)
    (out/"groups.json").write_text(json.dumps(groups))


def main(root, before, after):
    # The first 150 SSS candidates and the first reduction are already
    # rendered. Only the additional recipes require new Cycles images.
    more=root/"walk/shard-000150"
    hold=root/"hold-walk/shard-000000"
    extra=root/"extra"
    prepare(more,walks(61743,4608,150,64))
    prepare(hold,walks(911407,192,0,1024))
    generate_reductions(root/"pairs/shard-000000",extra)
    work=[(root/"regression",[after],False),(root/"reduced",[after],False),
          (more,[after],True),(hold,[after],True),(extra,[before,after],True)]
    with render_batch() as batch:
        for folder, binaries, cycles in work:
            run(folder,binaries,cycles=cycles,batch=batch)
    for folder, binaries, _ in work:
        recipes=json.loads((folder/"recipes.json").read_text())
        scores={b:collect(folder,recipes,b) for b in binaries}
        passed=sum(r["passed"] and r["spatial_passed"] for r in scores[after].values())
        print(folder,passed,len(recipes),flush=True)
        if folder==extra:
            result=choose(extra,before,json.loads((extra/"groups.json").read_text()),scores[before],recipes)
            for case, item in result.items():
                print(case,item["status"],item.get("best"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--before",default="before")
    p.add_argument("--after",default="split")
    args=p.parse_args()
    main(args.root,args.before,args.after)
