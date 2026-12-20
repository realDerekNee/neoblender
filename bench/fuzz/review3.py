"""Reconstruct the two-stage decision for each draw, fail closed on omissions or substitutions."""
from collections import Counter, defaultdict
import argparse
from pathlib import Path

from cohort import group
from paired import collect, flags
from repeat import read
from review2 import write
from summarize import tags
from product import selection


def load_panel(source, name, *, profile="physics", volume_bounces=0, verify=False, completed_only=False):
    draws = {}
    versions = set()
    for path in sorted(source.glob("shard-*")):
        here = path if profile == "physics" else path/profile
        if completed_only and not (here/name/"scores.json").is_file():
            continue
        meta = read(here/name/"source.json")
        if meta["env"] != flags("metal", profile, volume_bounces, False) or meta["device"] != "metal":
            raise ValueError(f"wrong settings in {path}")
        versions.add((meta["commit"],meta["binary"]))
        recipes = read(here/"recipes.json")
        scores = read(here/name/"scores.json")
        if scores.keys() != recipes.keys() or draws.keys() & recipes.keys():
            raise ValueError(f"duplicate or missing draw in {path}")
        if verify:
            off = None
            if profile in ("product","product6"):
                off = {}
                control = "control6" if profile == "product6" else "control"
                ctrl = path/control
                src = read(ctrl/name/"source.json")
                if (src != dict(meta, env=flags("metal",control,0,False))
                        or read(ctrl/"recipes.json") != recipes):
                    raise ValueError("unpaired control")
                before = collect(ctrl, recipes, name, profile=control, capture=off, save=False, relocated=True)
                if before != read(ctrl/name/"scores.json"):
                    raise ValueError(f"control drift in {path}")
            replay = collect(here, recipes, name, profile=profile, control=off, volume_bounces=volume_bounces,
                             save=False, relocated=True)
            if scores != replay:
                raise ValueError(f"score drift in {path}")
        draws.update({k:(v,scores[k]) for k,v in recipes.items()})
    if len(versions)>1:
        raise ValueError("mixed revisions")
    return draws, versions


def decisions(low, high, dark=None):
    from scenes import volume_case
    dark = {} if dark is None else dark
    todo = {k for k,(_,r) in low.items() if group(r)!="pass"}
    if high.keys() & dark.keys() or todo != high.keys() | dark.keys():
        raise ValueError("incomplete or opportunistically selected retry")
    for k,(v,r) in low.items():
        if k in dark:
            if group(r)!="black-both":
                raise ValueError("volume override on a lit draw")
            expected = dict(volume_case(v), spp=1024)
            inputs, final = dark[k]
        elif k in high:
            expected = dict(v, spp=1024)
            inputs, final = high[k]
        else:
            expected, inputs, final = v, v, r
        if inputs != expected or v["spp"] != 64 or v["index"] != int(k[1:]):
            raise ValueError(f"changed scene {k}")
        row = dict(case=k, **tags(v), spp=inputs["spp"], volume_bounces=inputs.get("volume_bounces",0),
                   screen=group(r), final=group(final), valid=not bool(final.get("invalid")))
        for prefix,s in [("low_",r),("",final)]:
            for col in ("neo","cycles","delta_pct","nrmse_pct","neo_half_error_pct","cycles_half_error_pct",
                        "clip_gap_pp","neo_clip_pct","cycles_clip_pct","passed","spatial_passed"):
                row[prefix+col] = s.get(col,"")
        yield row


def breakdown(rows):
    subsets = defaultdict(list)
    for r in rows:
        for key in ("all","node/"+r["node"],"screen/"+r["screen"]):
            subsets[key].append(r)
    for label, subset in sorted(subsets.items()):
        item = dict(subset=label,n=len(subset),retested=sum(r["spp"]==1024 for r in subset))
        for k in ("screen","final"):
            counts = Counter(r[k] for r in subset)
            for status in ("pass","resample","strong","black-both","black-one"):
                item[k+"_"+status] = counts[status]
            den = len(subset)-counts["black-both"]
            item[k+"_pct"] = 100*counts["pass"]/len(subset)
            item[k+"_excl_double_black_pct"] = 100*counts["pass"]/den if den else ""
        yield item


def export(out, label, low, high, dark=None):
    rows = list(decisions(low,high,dark))
    if not rows:
        raise ValueError("no draws")
    out.mkdir(parents=True,exist_ok=True)
    write(out/(label+".csv"),rows)
    groups = list(breakdown(rows))
    write(out/(label+"-groups.csv"),groups)
    print(label,groups[0],flush=True)


def closed_prefix(low,high,dark,block=1000):
    """Consecutive blocks only. Never form a population from fast-to-render scenes."""
    limit=0
    for i in range(len(low)):
        k=f"r{i}"
        if group(low[k][1])!="pass" and k not in high and k not in dark:
            break
        limit=i+1
    limit-=limit%block
    if limit<=0:
        raise ValueError("no closed blocks")
    return tuple({k:v for k,v in panel.items() if int(k[1:])<limit} for panel in (low,high,dark))


def main(src, root, out, volume, product, verify, prefix=False):
    low, version = load_panel(src/"open","shortgap",verify=verify)
    if set(low) != {f"r{i}" for i in range(12000)} or any(v["campaign"]!=20261220 for v,r in low.values()):
        raise ValueError("wrong population")
    high, check = load_panel(root/"retry","shortgap",verify=verify,completed_only=prefix)
    if version != check:
        raise ValueError("different low and high kernels")
    fog, _ = load_panel(root/"fog/sun",volume,verify=verify,volume_bounces=1)
    dark = {k[5:]:v for k,v in fog.items() if k.startswith("open_")}
    if prefix:
        if product:
            raise ValueError("the product draw has a separate random order")
        print("closed non-dark retries",len(high),"/ 5443")
        export(out,"physics-prefix",*closed_prefix(low,high,dark))
        return
    export(out,"physics",low,high,dark)
    if product:
        raw, version = load_panel(root/"product/screen",product,profile="product",verify=verify)
        high, check = load_panel(root/"product/retry",product,profile="product",verify=verify)
        if selection(low) != {k:v for k,(v,_) in raw.items()} or version != check:
            raise ValueError("product inputs or revision changed")
        export(out,"product",raw,high)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--volume",default="optics")
    p.add_argument("--product")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--prefix",action="store_true",help="Only complete 1000-case blocks, output labelled prefix")
    a = p.parse_args()
    main(a.src,a.root,a.out,a.volume,a.product,a.verify,a.prefix)
