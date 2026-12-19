"""Complete the SSS draws excluded from a paired baseline that lacks SSS."""
from pathlib import Path
import argparse
import json

from paired import run, collect, prepare, vars_for_replay
from scenes import generate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("binary")
    p.add_argument("--count", type=int, default=4608)
    p.add_argument("--seed", type=int, default=61743)
    p.add_argument("--batch", type=int, default=150)
    p.add_argument("--offset", type=int, default=0, help="start at this offset in the SSS subset")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--spp", type=int, default=64)
    args = p.parse_args()
    args.probes=[args.binary]
    items = [v for v in (generate(i,args.seed) for i in range(args.count))
             if v["objects"].get("hero",{}).get("node") == "sss"]
    for offset in range(args.offset,len(items),args.batch):
        batch = items[offset:offset+args.batch]
        jobs = {f'r{v["index"]}':dict(v,w=args.width,h=args.width,spp=args.spp,map_resolution=64) for v in batch}
        shard = args.out/f"shard-{offset:06}"
        if (shard/"done").exists():
            if json.loads((shard/"done").read_text()) != vars_for_replay(args):
                raise ValueError("resume options changed")
            continue
        prepare(shard, jobs)
        run(shard, [args.binary])
        rows = collect(shard, json.loads((shard/"recipes.json").read_text()), args.binary)
        print(shard, len(rows), sum(r["passed"] for r in rows.values()), flush=True)
        (shard/"done").write_text(json.dumps(vars_for_replay(args)))
