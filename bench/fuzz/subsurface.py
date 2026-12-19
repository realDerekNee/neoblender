"""Complete the SSS draws excluded from a paired baseline that lacks SSS."""
from pathlib import Path
import argparse
import json

from paired import run, collect, prepare
from scenes import generate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("binary")
    p.add_argument("--count", type=int, default=4608)
    p.add_argument("--seed", type=int, default=61743)
    p.add_argument("--batch", type=int, default=150)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--spp", type=int, default=64)
    args = p.parse_args()
    items = [v for v in (generate(i,args.seed) for i in range(args.count))
             if v["objects"].get("hero",{}).get("node") == "sss"]
    for offset in range(0,len(items),args.batch):
        batch = items[offset:offset+args.batch]
        jobs = {f'r{v["index"]}':dict(v,w=args.width,h=args.width,spp=args.spp,map_resolution=64) for v in batch}
        shard = args.out/f"shard-{offset:06}"
        prepare(shard, jobs)
        run(shard, [args.binary])
        rows = collect(shard, json.loads((shard/"recipes.json").read_text()), args.binary)
        print(shard, len(rows), sum(r["passed"] for r in rows.values()), flush=True)
