"""The post-port table is disjoint from all R5 measurements, even for identical tags."""
import json
import math
from statistics import median
import numpy as np
from glass_score import fixed_film
from round_six import (base, root, trials, limits, criteria, edges, row_for, key, read, load, sha,
                       csvfile, out, passing, qualified_ms)

prod = root / "product6"


def compare():
    old = read(prod / "quality.csv")
    cache = {key(r): r for r in old}
    qs, ps, ds = [], [], []
    for (w, scene), cap in limits.items():
        if w == 1280:
            continue
        path = prod / str(w) / scene
        cy = path / "cycles"
        fixed = fixed_film(cy) or fixed_film(base / str(w) / scene / "cycles")
        if not fixed or not path.is_dir():
            continue
        ref, ref_sha = load(fixed), sha(fixed)
        def score(entry):
            q = row_for(scene,w,entry,ref,fixed,ref_sha,cache)
            assert all(math.isfinite(q[k]) for k in criteria)
            qs.append(q)
            return q
        controls = []
        for j in sorted(cy.glob("tier*.json")):
            c = json.loads(j.read_text())
            assert (c["w"], c["scene"], c["device"], c["seed"]) == (w,scene,"metal",42)
            assert (c["clamp"],c["glossy"],c["glossy_bounces"],c["max_bounces"],
                    c["diffuse_bounces"],c["transmission_bounces"]) == (0,0,8,12,4,12)
            assert c["denoise"] and abs(c["threshold"]-.01)<1e-6 and c["spp"]==c["count"]
            assert c["offset"]==0 and not c["persistent_warmup"]
            controls.append(score(("cycles",j.with_suffix(".png"),42,c["spp"],c["ms"],j.stem)))
        for entry, meta in trials(path):
            q = score(entry)
            ps.append(meta)
            for c in controls:
                diff = {k:q[k]-c[k] for k in criteria}
                misses = " ".join(k for k,v in diff.items() if v<0)
                t=qualified_ms(c,controls)
                ds.append(dict(scene=scene,w=w,tag=q["tag"],seed=q["seed"],spp=q["cap"],
                               cpu_overlap=meta["cpu_overlap"],cy_cap=c["cap"],target=int(c["cap"]==cap),
                               first_ms=q["first_ms"],cy_ms=c["first_ms"],**diff,misses=misses,
                               qualified_ms=t,fastest_x=t/q["first_ms"] if not misses else ""))
    csvfile(prod/"quality.csv",qs)
    csvfile(prod/"profile.csv",ps)
    csvfile(prod/"comparisons.csv",ds)
    if any(q["scene"]=="water" and q["w"]==1920 for q in qs):
        edges(qs,prod,prod/"1920/water/cycles")
    return qs,ps,ds


def finalists(qs,ps,ds):
    # Screening may use a CPU-only overlap. A confirmed timing may not.
    choices = {r["scene"]:r["tag"] for r in read(prod/"selected.csv")}
    summary = []
    for (w,scene),cap in limits.items():
        rows = [r for r in ds if r["w"]==w and r["scene"]==scene and r["target"] and r["seed"]==42]
        if not rows:
            continue
        first = next((r for r in rows if "-r6phys-" in r["tag"]),rows[0])
        eligible = [r for r in rows if r["fastest_x"]]
        best = min(eligible, key=lambda r:r["first_ms"], default=first)
        if w==1920 and scene in choices:
            best = next(r for r in rows if r["tag"]==choices[scene])
        def config(r):
            ids = r["tag"].split("-")
            return ids[0],ids[2:]
        repeats = [r for r in rows if "-r6time" in r["tag"] and config(r)==config(best)]
        if repeats:
            assert not any(r["cpu_overlap"] for r in repeats)
            assert len({meta["binary_sha"] for meta in ps if meta["scene"]==scene and meta["w"]==w
                        and meta["tag"] in {r["tag"] for r in repeats+[best]}})==1
        timings = [r["first_ms"] for r in repeats] or [best["first_ms"]]
        ok = all(r["fastest_x"] for r in repeats+[best])
        verified = ok and not any(r["cpu_overlap"] for r in (repeats or [best]))
        t=median(timings)
        misses = sorted({k for r in repeats+[best] for k in r["misses"].split()})
        summary.append(dict(scene=scene,w=w,cap=cap,cy_ms=best["qualified_ms"],
                            baseline=first["tag"],baseline_ms=first["first_ms"],baseline_x=first["fastest_x"],
                            tag=best["tag"],ms=t,n=len(timings),times=" ".join(map(str,timings)),
                            x=best["qualified_ms"]/t if verified else "",misses=" ".join(misses),
                            **{k:min(r[k] for r in repeats+[best]) for k in criteria}))
    csvfile(prod/"summary.csv",summary)


if __name__=="__main__":
    finalists(*compare())
