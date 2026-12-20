"""Re-score R6 + R7 stills on checked R6 product-profile references only."""
import json
import math
from statistics import mean, stdev, median

import numpy as np
from scipy.stats import binomtest, t
from glass_seven import check_split, checked_reference, plans, seeds
from product_six import prod, check_settings, product_ref, limits
from round_six import (criteria, csvfile, key, load, read, sha, trials, row_for, focus_widths,
                       root as r6, TOL)
from run import out

root = r6.parent / "r7"
data = root / "product6"
wet = "cascade.d.n1440.s6.k131072.l.j.cic-r6native-"
old = wet+"608-7-42-1"
backup = wet+"640-6-42-1"


def interval(values, observed):
    if len(values) != len(seeds) or not all(math.isfinite(v) for v in values):
        raise ValueError("The preregistered sample is incomplete")
    n = len(values)
    centre, sd = mean(values), stdev(values)
    spread = float(t.ppf(.975, n-1))*sd
    lo, hi = centre-spread/math.sqrt(n), centre+spread/math.sqrt(n)
    up = sum(v > 0 for v in values)
    nz = sum(v != 0 for v in values)
    sign_p = binomtest(up, nz, alternative="less").pvalue if nz else 1.
    return dict(n=n, observed=observed, mean=centre, median=median(values), sd=sd,
                minimum=min(values), maximum=max(values), lower95=lo, upper95=hi,
                single_95=spread, nonnegative=n-nz+up, sign_p=sign_p,
                single_ok=int(abs(observed)<=spread), mean_ok=int(hi>=0))


def water_check(rows):
    tags = [wet+f"608-7-{s}-1" for s in seeds]
    index = {r["tag"]:r for r in rows if r["scene"]=="water" and r["w"]==1920}
    if not all(tag in index for tag in tags+[old,backup]):
        return
    assert len({index[k]["png_sha"] for k in tags+[old,backup]})==len(tags)+2
    assert all(index[k]["seed"]==seed and index[k]["binary_sha"]==index[old]["binary_sha"]
               for k,seed in zip(tags,seeds))
    reference = focus_widths(load(prod/"1920/water/cycles/probmean.png"))
    edges, report = [], []
    for tag in [old,backup]+tags:
        r = index[tag]
        frame = load(out/r["png"])
        widths = focus_widths(frame[810:,1215:1305])
        delta = [widths[k]["edge10_90"]-reference[k]["edge10_90"] for k in reference]
        for (x,side),d in zip(reference,delta):
            edges.append(dict(tag=tag,x=x,side=side,delta=d,ok=int(abs(d)<=TOL)))
        report.append(dict(tag=tag,seed=r["seed"],ms=r["first_ms"],
                           **{k:r[k] for k in criteria},width_ok=sum(abs(d)<=TOL for d in delta),
                           max_px=max(map(abs,delta)),png_sha=r["png_sha"]))
    stats = interval([index[k]["subject"] for k in tags],index[old]["subject"])
    for metric in criteria:
        if metric == "subject":
            continue
        stats["avg_"+metric] = mean(index[k][metric] for k in tags)
    other = all(index[old][k]>=0 and stats["avg_"+k]>=0 for k in criteria if k!="subject")
    assert report[1]["width_ok"]==18 and all(index[backup][k]>=0 for k in criteria)
    passed = stats["mean_ok"] and stats["single_ok"] and other and report[0]["width_ok"]==18
    chosen = index[old if passed else backup]
    stats.update(other_ok=int(other), edge_ok_total=sum(r["width_ok"] for r in report[2:]),
                 chosen=chosen["tag"], x=chosen["cy_ms"]/chosen["first_ms"])
    csvfile(root/"water-seeds.csv",report)
    csvfile(root/"water-edges.csv",edges)
    csvfile(root/"water-test.csv",[stats])
    print("water",stats,flush=True)
    return stats


def cycles(cy,scene,w,cap):
    tag = "tier"+str(cap)
    if not (cy/(tag+".json")).is_file():
        return
    c = json.loads((cy/(tag+".json")).read_text())
    check_settings(c,scene,w)
    assert c["scene"]==scene and c["count"]==c["spp"]==cap and c["seed"]==42
    assert c["denoise"] and abs(c["threshold"]-.01)<1.e-6 and not c["persistent_warmup"]
    assert c["stage"]==tag and not c["offset"] and c["ms"]>0
    assert c.get("auto_tile")== (None if scene=="perfume_glass" else (768 if w==1920 else 384))
    return "cycles",cy/(tag+".png"),42,cap,c["ms"],tag


def inspect():
    cache = {key(r):r for f in (prod/"quality.csv",root/"quality.csv") for r in read(f)}
    quality, comparisons, profiles, splits = [], [], [], {}
    for k,(scene,w,*_) in plans.items():
        cy = data/str(w)/scene/"cycles"
        if (cy/f"join{k}.json").is_file():
            splits[k] = check_split(cy,k)
            print(k,"A/B",splits[k]["ab_db"],"pass",splits[k]["passed"],flush=True)
    csvfile(root/"splits.csv",list(splits.values()))
    for (w, scene),cap in limits.items():
        if w not in (1920,640):
            continue
        prior, new = [path/str(w)/scene for path in (prod,data)]
        cy = new/"cycles"
        fixed = product_ref(prior/"cycles",scene,w) or product_ref(cy,scene,w)
        split_key = {(640,"ring"):"stone", (640,"whisky"):"small",
                     (640,"water"):"cup", (1920,"whisky"):"whisky"}.get((w,scene))
        if not fixed and split_key:
            k = checked_reference(splits,split_key)
            if k:
                fixed = cy/("join"+k+".png")
        if w==640 and scene=="ring":
            cap = 1536
        base = cycles((prior/"cycles" if w==1920 else cy),scene,w,cap)
        if not fixed or base is None:
            continue
        ref, digest = load(fixed), sha(fixed)
        def score(entry):
            q = row_for(scene,w,entry,ref,fixed,digest,cache)
            assert all(math.isfinite(q[k]) for k in criteria)
            quality.append(q)
            return q
        controls = [score(base)]
        if scene=="ring":
            for tier in (("ring","paired") if w==1920 else ("band",)):
                if splits.get(tier,{}).get("passed"):
                    role = "partial" if splits[tier]["cpu_groups"] else "split"
                    ceil = splits[tier]["samples_or_cap"]
                    controls.append(score((role,cy/("join"+tier+".png"),"mixed",ceil,
                                           splits[tier]["gpu_ms"],role+str(ceil))))
        for path in (prior,new):
            for entry,meta in trials(path):
                q = score(entry)
                profiles.append(meta)
                for c in controls:
                    diff = {k: q[k]-c[k] for k in criteria}
                    misses = " ".join(k for k in criteria if diff[k]<0)
                    ok = not misses and q["seed"]==42 and not meta["cpu_overlap"]
                    partial = c["role"] == "partial"
                    comparisons.append(dict(scene=scene,w=w,tag=q["tag"],seed=q["seed"],spp=q["cap"],
                                            first_ms=q["first_ms"],mean_spp=meta["mean_spp"],
                                            cy_cap=c["cap"],cy_ms="" if partial else c["first_ms"],control=c["tag"],
                                            **diff,misses=misses,matched_x=c["first_ms"]/q["first_ms"] if ok and not partial else "",
                                            gpu_subtotal_ms=c["first_ms"] if partial else "",
                                            subtotal_x=c["first_ms"]/q["first_ms"] if ok and partial else "",
                                            cpu_overlap=meta["cpu_overlap"],png=q["png"],png_sha=q["png_sha"],
                                            binary_sha=meta["binary_sha"]))
        for c in controls:
            passed = [r for r in comparisons if r["w"]==w and r["scene"]==scene
                      and r["control"]==c["tag"] and r["matched_x"]]
            best = max(passed,key=lambda r:r["matched_x"],default={})
            print(w,scene,c["tag"],len(passed),best.get("tag"),best.get("matched_x"),flush=True)
    for name,rows in [("quality",quality),("profile",profiles),("comparisons",comparisons)]:
        csvfile(root/(name+".csv"),rows)
    water_check(comparisons)
    return quality,comparisons,profiles


if __name__ == "__main__":
    inspect()
