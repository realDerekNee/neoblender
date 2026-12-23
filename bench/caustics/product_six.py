"""The post-port table is disjoint from all R5 measurements, even for identical tags."""
import json
import math
from statistics import median

import numpy as np
from glass_score import fixed_film
from round_six import (root, trials, limits as legacy_limits, criteria, edges, row_for, key, read, load, sha,
                       csvfile, qualified_ms)

# A Metal incident invalidated the R6 4608-cap ring control. The
# pre-existing lower tier has its own row, never credit it as 4608.
limits = {**legacy_limits, (1920, "ring"): 1536}
prod = root / "product6"
anchors = {
    (1920, "ring"): "studio.t.l.j.x.c-r6native-3072-6-42-1",
    (1920, "whisky"): "studio.t.l.j.z.c.cross-r6native-512-10-42-1",
    (1920, "perfume_glass"): "studio.t.p.l.j.y.c.a2.cross-r6native-2560-3-42-1",
    (1920, "water"): "cascade.d.n1440.s6.k131072.l.j.cic-r6native-768-5-42-1",
    (640, "ring"): "studio.t.l.j.a1-r6native-3072-9-42-1",
    (640, "water"): "cascade.d.n1152.s3.k131072.l.j-r6native-3072-5-42-1",
    (640, "whisky"): "studio.t.l.j.q.c.a2.ord8-r6native-2560-10-42-1",
    (640, "perfume_glass"): "studio.t.p.l.j.y.c.ord8-r6native-2048-3-42-1",
}


def check_settings(c, scene, width):
    assert (c["w"], c["h"], c["scene"], c["device"]) == (width, width * 9 // 16, scene, "metal")
    assert (c["clamp"], c["glossy"], c["glossy_bounces"], c["max_bounces"],
            c["diffuse_bounces"], c["transmission_bounces"]) == (0, 0, 8, 12, 4, 12)


def product_ref(cy, scene, width):
    # Keep historical R4/R5 references entirely out of the post-port score.
    film = fixed_film(cy)
    if film is None:
        return None
    stages = ["full"] if film.stem == "full" else ["band" + str(i) for i in range(8)]
    for stage in stages:
        r = json.loads((cy / (stage + ".json")).read_text())
        check_settings(r, scene, width)
        assert (r["stage"], r["seed"], r["spp"], r["count"], r["offset"]) == (stage, 117, 8192, 8192, 0)
        assert not (r["threshold"] or r["denoise"] or r["persistent_warmup"])
    return film


def bottom_only(scene, w, path, cy, ps):
    """Independent crop only. Do not add a row to comparisons or use for selection."""
    media = list(trials(path))
    ps.extend(m for _,m in media)
    if (scene,w) != ("whisky",1920) or not (cy/"tier512.json").exists():
        return
    regions = []
    for i in (1,0):
        j = cy/f"band{i}.json"
        if not j.exists():
            return
        r = json.loads(j.read_text())
        check_settings(r,scene,w)
        assert (r["seed"],r["count"],r["offset"],r["threshold"],r["denoise"]) == (117,8192,0,0,False)
        assert (r["y0"],r["y1"]) == (945-i*135,1080-i*135)
        regions.append(load(j.with_suffix(".png")))
    ref = np.concatenate(regions,axis=0)
    assert ref.shape == (270,w,3)
    c = json.loads((cy/"tier512.json").read_text())
    check_settings(c,scene,w)
    assert c["seed"] == 42 and c["spp"] == c["count"] == 512 and c["denoise"]
    assert abs(c["threshold"]-.01)<1e-6 and not c["persistent_warmup"]
    entries = [("cycles",cy/"tier512.png",42,512,c["ms"],"tier512")]+[entry for entry,_ in media]
    rows = []
    for role, png, seed, cap, ms, tag in entries:
        patch = load(png)[810:]
        assert patch.shape == ref.shape
        rows.append(dict(scene=scene,w=w,role=role,tag=tag,y0=810,y1=1080,seed=seed,cap=cap,
                         ms=ms,patch_psnr=-10*math.log10(float(np.mean((ref-patch)**2))),
                         partial=1,png=str(png.relative_to(prod)),sha256=sha(png)))
    csvfile(prod/"whisky-crop.csv",rows)


def compare():
    old = read(prod / "quality.csv")
    cache = {key(r): r for r in old}
    qs, ps, ds = [], [], []
    for (w, scene), cap in limits.items():
        if w == 1280:
            continue
        path = prod / str(w) / scene
        cy = path / "cycles"
        fixed = product_ref(cy,scene,w)
        if not fixed or not path.is_dir():
            bottom_only(scene,w,path,cy,ps)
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
            check_settings(c, scene, w)
            assert c["seed"] == 42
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
        previous = [q for q in read(root/"quality.csv") if q["w"]=="1920" and q["scene"]=="water"
                    and q["role"]=="trial" and "-r5port-" in q["tag"]]
        edges(qs+[{**q,"w":1920} for q in previous],prod,prod/"1920/water/cycles")
    return qs,ps,ds


def finalists(qs,ps,ds):
    # Screening may use a CPU-only overlap. A confirmed timing may not.
    choices = {r["scene"]:r["tag"] for r in read(prod/"selected.csv")}
    summary = []
    # Report the five-metric screen and the independent, sharper
    # reference condition separately. Never substitute the 32k mean
    # or rank a scene for which the reference was interrupted.
    focus = {r["tag"]:r for r in read(prod/"focus-summary.csv")}
    e32 = {r["tag"]:r for r in read(prod/"edge.csv") if r["reference"]=="mean"}
    screen = []
    for (w,scene),cap in limits.items():
        rows = [r for r in ds if r["w"]==w and r["scene"]==scene and r["target"] and r["seed"]==42]
        if not rows:
            continue
        first = next((r for r in rows if r["tag"]==anchors[w,scene]),rows[0])
        eligible = [r for r in rows if r["fastest_x"] and not r["cpu_overlap"] and "-r6time" not in r["tag"]]
        best = min(eligible, key=lambda r:r["first_ms"], default=first)
        if w==1920 and scene=="water" and focus:
            for row in sorted(eligible,key=lambda r:r["first_ms"]):
                f=focus[row["tag"]]
                e=e32[row["tag"]]
                screen.append(dict(tag=row["tag"],ms=row["first_ms"],five_x=row["fastest_x"],
                                   within_32k=e["within"],worst_32k=e["worst"],
                                   within_131k=f["within"],worst_131k=f["worst"],
                                   both=int(f["within"]==e["within"]=="18")))
            strict = [r for r in eligible if focus[r["tag"]]["within"]=="18"]
            if strict:
                best = min(strict,key=lambda r:r["first_ms"])
        if w==1920 and scene in choices:
            best = next(r for r in rows if r["tag"]==choices[scene])
            if scene=="water" and focus:
                assert focus[best["tag"]]["within"]=="18"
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
    csvfile(prod/"water-screen.csv",screen)


if __name__=="__main__":
    finalists(*compare())
