"""Re-score complete shards from float films, reject mismatched inputs, and export one row per draw."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from paired import collect, digest, HERE, SEEDS
from scenes import generate, FAMILIES
from reduce import signature
from collections import Counter


def summary(row):
    if row.get("invalid"):
        return "black"
    if row["passed"] and row["spatial_passed"]:
        return "pass"
    if signature(row) is not None:
        return "energy" if not row["passed"] else "spatial"
    return "spatial-low-SNR"


def metrics(row):
    noise = math.hypot(row.get("neo_half_error_pct", 0),row.get("cycles_half_error_pct",0))
    return dict(status=summary(row), delta=row.get("delta_pct",""), nrmse=row.get("nrmse_pct",""),
                noise=noise, neo=row["neo"], cycles=row["cycles"], negative=sum(row["negatives"]),
                isolated_neo=row["isolated"][0], isolated_cycles=row["isolated"][1])


def tags(v):
    hero=v["objects"].get("hero",{})
    world=v["world"]
    lights=v["lights"]
    def lamp(l):
        k=l["kind"]
        if k["type"]=="area" and max(k["size"])*v["metres"]<.1:
            return "tiny"
        if k["type"]=="point" and k["radius"]:
            return "sphere"
        return k["type"]
    return dict(index=v["index"], family=v["family"], unit=v["units"], shape=v.get("shape","flat"),
                seed=v["campaign"], node=hero.get("node","-"),
                roughness=hero.get("material",{}).get("roughness",""),
                side=v["objects"].get("side",{}).get("node","-"), lights="+".join(lamp(l) for l in lights),
                fog=int("fog_density" in world), hdri=world.get("pattern","-"),
                dof=int("dof_fstop" in v["camera"]), motion=int("travel" in v),
                alpha=int(any(q["material"]["alpha"] != 1 for q in v["objects"].values())))


def records(shard, probes, replay=True, relocated=False):
    source=json.loads((shard/"recipes.json").read_text())
    options=json.loads((shard/"done").read_text()) if (shard/"done").exists() else {}
    if (shard/"reference.sha").read_text() != digest(HERE/"reference.py"):
        raise ValueError(f"Cycles implementation changed in {shard}")
    if not source or any(k != f'r{v["index"]}' for k,v in source.items()):
        raise ValueError("name does not match scene index")
    if replay:
        actual=json.loads((shard/"actual.json").read_text())
        if len({v["blender"] for v in actual.values()}) != 1:
            raise ValueError(f"multiple Cycles versions in {shard}")
    tables=[]
    for b in probes:
        path=shard/b/"scores.json"
        frozen=json.loads(path.read_text())
        if replay:
            actual=collect(shard,source,b,save=False,relocated=relocated)
            if frozen!=actual:
                raise ValueError(f"score mismatch in {shard} {b}")
        if set(frozen) != set(source):
            raise ValueError(f"incomplete scores for {shard} {b}")
        tables.append(frozen)
    for k,v in source.items():
        family=FAMILIES[v["index"]%len(FAMILIES)] if options.get("stress") else None
        if options.get("studio"):
            family="studio"
        original=dict(generate(v["index"],v["campaign"],family,options.get("minimal",False)),
                      w=v["w"],h=v["h"],spp=v["spp"],map_resolution=64)
        if json.loads(json.dumps(original)) != v:
            raise ValueError(f"input changed in {shard} {k}")
        row=tags(v)
        row.update(shard=shard.name,spp=v["spp"],size=v["w"])
        for label,table in zip(("after","before"),tables[::-1]):
            row.update({label+"_"+field:value for field,value in metrics(table[k]).items()})
        yield row


def stats(rows, key):
    a=[r for r in rows if key+"_status" in r]
    def passed(r):
        return r[key+"_status"]=="pass"
    valid=[r for r in a if r[key+"_delta"]!=""]
    def pct(field):
        return round(statistics.median(abs(r[key+"_"+field]) for r in valid),4) if valid else None
    return dict(n=len(a), energy=sum(abs(r[key+"_delta"])<=2 for r in valid),
                spatial=sum(r[key+"_nrmse"]<=6 for r in valid), both=sum(map(passed,a)),
                black=len(a)-len(valid), median_abs_delta=pct("delta"), median_nrmse=pct("nrmse"),
                negative=sum(r[key+"_negative"] for r in a))


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    rows=[]
    manifest={}
    revisions={}
    blender=set()
    for path,probes in [(args.random,[args.before,args.after]),(args.sss,[args.after])]:
        if path is None:
            continue
        for shard in sorted(path.glob("shard-*")):
            if not (shard/probes[-1]/"scores.json").exists():
                continue
            blender.update(a["blender"] for a in json.loads((shard/"actual.json").read_text()).values())
            for b in probes:
                info=json.loads((shard/b/"source.json").read_text())
                if (info["device"] != "metal" or info["env"] !=
                        {"NB_PHYSICS_REFERENCE":"1","NB_RENDER_CORE":"1","NB_WAVEFRONT":"1"}):
                    raise ValueError("unexpected probe device or preset")
                if revisions.setdefault(b,info)!=info:
                    raise ValueError("mixed binary or flags")
            rows.extend(records(shard,probes,not args.quick,args.relocated))
            if not args.quick:
                h=hashlib.sha256()
                for file in sorted(shard.rglob("*")):
                    if file.is_file() and file.suffix in (".json",".jsonl",".f32",".hdr"):
                        h.update(str(file.relative_to(shard)).encode()+b"\0"+bytes.fromhex(digest(file)))
                manifest[str(shard)]=h.hexdigest()
    if not rows:
        raise ValueError("no complete shards")
    if len(blender)!=1 or len({(r["seed"],r["spp"],r["size"]) for r in rows})!=1:
        raise ValueError("mixed campaign, sampling, size or Blender version")
    revisions.update(cycles=blender.pop(),seeds=SEEDS)
    rows.sort(key=lambda r:r["index"])
    if len(set(r["index"] for r in rows))!=len(rows):
        raise ValueError("duplicate index")
    if args.expect and [r["index"] for r in rows]!=list(range(args.expect)):
        raise ValueError("missing index")
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/"draws.csv",rows)
    counts=Counter((r.get("before_status","unsupported"),r["after_status"]) for r in rows)
    write(args.out/"transitions.csv",[dict(before=a,after=b,n=n) for (a,b),n in sorted(counts.items())])
    def followup(r):
        status = r["after_status"]
        if status=="black":
            return "black-both" if r["after_neo"]==r["after_cycles"]==0 else "black-one"
        if status=="pass":
            return "pass"
        if r["after_nrmse"] <= 1.6*r["after_noise"]:
            return "resample"
        return "check-mean" if status=="energy" else "check-image"
    triage=[dict(r,review=followup(r)) for r in rows if r["after_status"]!="pass"]
    if triage:
        triage.sort(key=lambda r:(r["review"], -abs(r["after_delta"] or 0)))
        write(args.out/"triage.csv",triage)
    groups=collections.defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        if "before_status" in row:
            groups["paired"].append(row)
        groups["family/"+row["family"]].append(row)
        if row["node"]!="-":
            groups["node/"+row["node"]].append(row)
            if row["node"] in ("metal","glass","transmission","coat","principled"):
                band = ">=0.78" if row["roughness"]>=.78 else "<0.78"
                groups["roughness/"+row["node"]+band].append(row)
        for feature in ("dof","motion","fog","alpha"):
            if row[feature]:
                groups[feature].append(row)
        if row["hdri"]!="-":
            groups["hdri"].append(row)
        groups["unit/"+row["unit"]].append(row)
        for kind in sorted(set(row["lights"].split("+"))-{""}):
            groups["lamp/"+kind].append(row)
    summary_rows=[]
    for key,items in groups.items():
        for version in ("before","after"):
            result=stats(items,version)
            if result["n"]:
                summary_rows.append(dict(group=key,version=version,**result))
                if key in ("all","paired","family/studio","node/sss"):
                    print(key,version,result)
    write(args.out/"summary.csv",summary_rows)
    (args.out/"revisions.json").write_text(json.dumps(revisions,indent=1))
    if not args.quick:
        (args.out/"shards.json").write_text(json.dumps(manifest,indent=1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("random",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--sss",type=Path)
    p.add_argument("--before",default="before")
    p.add_argument("--after",required=True)
    p.add_argument("--expect",type=int)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--relocated",action="store_true")
    main(p.parse_args())
