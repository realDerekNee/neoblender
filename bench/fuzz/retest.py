"""Rerender every newly failing pair plus high-contrast residuals with 16x the sample budget."""
import argparse
import copy
import json
import math
from pathlib import Path

from paired import collect, prepare, run
from summarize import summary, write


def selection(old, new):
    if summary(new)=="pass":
        return None
    if summary(old)=="pass":
        return "lost-pass"
    if new.get("invalid"):
        return "black-one" if new["neo"]!=new["cycles"] else None
    noise = math.hypot(new["neo_half_error_pct"],new["cycles_half_error_pct"])
    if new["nrmse_pct"]>1.6*noise:
        return "strong-residual"
    return None


def subset(source):
    labels={}
    recipes={}
    for shard in sorted(source.glob("shard-*")):
        old,new=(json.loads((shard/b/"scores.json").read_text()) for b in ("before","split"))
        data=json.loads((shard/"recipes.json").read_text())
        if set(data)!=set(old) or set(data)!=set(new):
            raise ValueError(shard)
        for k,case in data.items():
            why=selection(old[k],new[k])
            if not why:
                continue
            if k in recipes:
                raise ValueError(k)
            labels[k]=why
            recipes[k]=dict(case,spp=case["spp"]*16)
            if case["objects"].get("hero",{}).get("node")=="coat":
                # Paired ablation of the top layer only. Retain the identical
                # Principled substrate, neighboring materials and sample seeds.
                q=copy.deepcopy(recipes[k])
                q["objects"]["hero"]["material"]["clearcoat"]=0.
                recipes[k+"_bare"]=q
                labels[k+"_bare"]="coat-off"
    # Do not use the holdout to fit changes. Follow up only pairs that
    # crossed the gate in the wrong direction, under the same 16x rule.
    for shard in sorted((source.parent/"hold").glob("shard-*")):
        old,new=(json.loads((shard/b/"scores.json").read_text()) for b in ("before","split"))
        data=json.loads((shard/"recipes.json").read_text())
        for k,case in data.items():
            if selection(old[k],new[k])=="lost-pass":
                labels["h"+k[1:]]="holdout-lost-pass"
                recipes["h"+k[1:]]=dict(case,spp=case["spp"]*16)
    return recipes,labels


def export(folder, output):
    labels=json.loads((folder/"labels.json").read_text())
    tables={b:json.loads((folder/b/"scores.json").read_text()) for b in ("before","split")}
    rows=[]
    for k,reason in labels.items():
        row=dict(case=k,reason=reason)
        for b,d in tables.items():
            r=d[k]
            row.update({b+"_status":summary(r), b+"_node":r["node"]})
            for key in ("delta_pct","nrmse_pct","neo_half_error_pct","cycles_half_error_pct"):
                row[b+"_"+key]=r.get(key,"")
        rows.append(row)
    write(output,rows)


def main(args):
    recipes,labels=subset(args.source)
    if not recipes:
        print("No failing pairs selected.")
        return
    print(len(recipes),"jobs including",sum(r=="coat-off" for r in labels.values()),"controls")
    if args.check:
        if recipes != json.loads((args.out/"recipes.json").read_text()):
            raise ValueError("changed retest recipe")
        if labels != json.loads((args.out/"labels.json").read_text()):
            raise ValueError("changed selection")
    else:
        prepare(args.out,recipes)
        (args.out/"labels.json").write_text(json.dumps(labels))
        run(args.out,["before","split"])
    for b in ("before","split"):
        actual=collect(args.out,recipes,b,save=not args.check,relocated=args.check)
        if args.check and actual!=json.loads((args.out/b/"scores.json").read_text()):
            raise ValueError(b)
    export(args.out,args.csv)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("csv",type=Path)
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
