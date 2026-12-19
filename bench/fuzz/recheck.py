"""Rerender an explicit selection at higher SPP or score a new probe on frozen Cycles films."""
import argparse
import json
from pathlib import Path

from paired import run, prepare, collect
from scenes import mat, scene, plane, convert


def controls():
    rows = {}
    for name, node, m in (
        ("alloy", "metal", mat([.22,.42,.71], metallic=1., roughness=.94, ior=1.5)),
        ("alloy_white", "metal", mat(1., metallic=1., roughness=.94, ior=1.5)),
        ("glass_front", "glass", mat(1., transmission=1., roughness=.94, ior=1.5)),
        ("glass_back", "glass", mat(1., transmission=1., roughness=.94, ior=1.5)),
    ):
        ob = dict(hero=dict(plane(0,m,-50,50,-50,50),node=node))
        # The absorbing plane blocks one hemisphere of a uniform white world.
        if node == "glass":
            ob["black"] = plane(-.1 if name=="glass_front" else 3,mat(0),-1000,1000,-1000,1000)
        v = scene(ob, [], env=1.)
        v.update(index=-1, family=name)
        rows[name] = convert(v,"meters")
    return rows


def replay(path, probes, *, render=True):
    recipes=json.loads((path/"recipes.json").read_text())
    if render:
        run(path, probes, cycles=False)
    for b in probes:
        results=collect(path,recipes,b)
        print(path,b,len(results),sum(r["passed"] and r["spatial_passed"] for r in results.values()),flush=True)


def main(args):
    if args.out:
        selected = {}
        if args.controls:
            selected.update(controls())
        for folder in args.inputs:
            data=json.loads((folder/"recipes.json").read_text())
            for case in args.cases:
                if case in data:
                    if case in selected:
                        raise ValueError(f"duplicate case {case}")
                    selected[case]=data[case]
        if not selected or set(args.cases)-selected.keys():
            raise ValueError(f"missing cases {set(args.cases)-selected.keys()}")
        recipes={k:dict(v,spp=args.spp,**(dict(w=args.width,h=args.width) if args.width else {}))
                 for k,v in selected.items()}
        prepare(args.out,recipes)
        run(args.out,args.probes)
        replay(args.out,args.probes,render=False)
    else:
        if args.controls or args.cases or args.width:
            raise ValueError("use a fresh --out for changes to inputs")
        for path in args.inputs:
            replay(path,args.probes)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("inputs",nargs="+",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cases",nargs="+",default=[])
    p.add_argument("--probes",nargs="+",required=True)
    p.add_argument("--spp",type=int,default=2048)
    p.add_argument("--width",type=int)
    p.add_argument("--controls",action="store_true")
    main(p.parse_args())
