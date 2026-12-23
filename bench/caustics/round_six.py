"""R6 full film comparison. Keep every trial and never fit a quality/time curve."""
import json
from pathlib import Path

import numpy as np
from glass_edge import Y, profile_samples
from glass_equal import criteria, inputs
from glass_round import base, key, profile, read, row_for, sha
from run import out, trial_diagnostics, work
from score import csvfile, load

root = base / "r6"
scenes = ("ring", "water", "whisky", "perfume_glass")
budgets = {1920: (4608, 1536, 512, 1536), 640: (3072, 3072, 3072, 1536)}
limits = {(w, name): cap for w, caps in budgets.items() for name, cap in zip(scenes, caps)}
limits[1280, "perfume_glass"] = 1536
# One native pixel both ways, at each of the 9 x 2 original crossings.
TOL = 1.0


def trials(path):
    for j in sorted(path.glob("*/results.json")):
        tag = j.parent.name
        if "-r5port-" not in tag and "-r6" not in tag and "-r7" not in tag:
            continue
        (r,) = json.loads(j.read_text())
        p = Path(r["png"])
        assert r["device"] == "metal" and r["tag"] == tag and p.parent == j.parent
        assert r["runs"] == 1 and r["first_ms"] > 0
        if r.get("part_seeds"):
            n = r["flags"]["NB_CAUSTICS_PARTS"]
            assert 2 <= n <= 4 and 128 <= r["samples_per_part"] <= 1536
            assert r["part_seeds"] == [r["seed"]+1009*i for i in range(n)]
            assert r["spp"] == r["samples_per_part"]*n
        else:
            assert 0 < r["spp"] <= 3072 and "NB_CAUSTICS_PARTS" not in r["flags"]
        assert r["denoise"] and r["denoiser"] == "oidn-quality-metal"
        assert "NB_DUMP_AOV" not in r["flags"]
        diagnostics = trial_diagnostics(j.parent / "render.log")
        assert "caustic-eye:" in diagnostics and not any(
            word in diagnostics for word in ("InnocentVictim", "DISCARD", "GPU Hang",
                                             "Metal retry", "GPU path tracer unavailable")
        )
        meta = profile(r, diagnostics)
        text = (j.parent / "render.log").read_text()
        preflight = text.rsplit("clear / GPU queue + PID", 1)[0].splitlines()[-5:]
        meta["cpu_overlap"] = int("R6 CPU overlap" in diagnostics or any("R6 CPU overlap" in s for s in preflight))
        exe = work / tag.split("-")[1] / "gpu_bench"
        assert Path(r["binary"]) == exe
        meta["binary_sha"] = sha(exe) if exe.exists() else r["sha256"]
        assert r["sha256"] == meta["binary_sha"]
        yield ("trial", p, r["seed"], r["spp"], r["first_ms"], tag), meta


def passing(q, cy):
    return [c for c in cy if all(q[k] >= c[k] for k in criteria)]


def qualified_ms(control, cy):
    # Count a faster camera renderer only if its own output reaches
    # the chosen control on all five axes. Never count a cheaper miss.
    return min(c["first_ms"] for c in cy if passing(c, [control]))


def measurements():
    old = read(root / "quality.csv") + read(base / "r4/quality.csv")
    cache = {key(r): r for r in old}
    qs, ps, ds = [], [], []
    for (w, scene), cap in limits.items():
        controls = [r for r in inputs(scene, w) if r[0] in ("reference", "cycles")]
        if not controls:
            continue
        (_, fixed, *_), *controls = controls
        ref, ref_sha = load(fixed), sha(fixed)
        def score(entry):
            q = row_for(scene, w, entry, ref, fixed, ref_sha, cache)
            assert all(np.isfinite(q[k]) for k in criteria)
            qs.append(q)
            return q
        cy = [score(c) for c in controls]
        for entry, meta in trials(base / str(w) / scene):
            q = score(entry)
            ps.append(meta)
            for c in cy:
                diff = {k: q[k] - c[k] for k in criteria}
                failures = " ".join(k for k, v in diff.items() if v < 0)
                ds.append(dict(scene=scene, w=w, tag=q["tag"], seed=q["seed"], spp=q["cap"], cpu_overlap=meta["cpu_overlap"],
                               cy_cap=c["cap"], target=int(c["cap"] == cap), first_ms=q["first_ms"],
                               cy_ms=c["first_ms"], **diff, misses=failures,
                               matched_x=c["first_ms"] / q["first_ms"] if not failures else "",
                               qualified_ms=qualified_ms(c, cy),
                               fastest_x=qualified_ms(c, cy) / q["first_ms"] if not failures else ""))
    csvfile(root / "quality.csv", qs)
    csvfile(root / "profile.csv", ps)
    csvfile(root / "comparisons.csv", ds)
    return qs


def widths(im, y0=0):
    rows, _ = profile_samples((im @ Y)[None], ["frame"], False, 3, first_row=y0)
    assert len(rows) == 142
    return {(r["x"], r["side"]): r for r in rows}


def focus_widths(im):
    assert im.shape == (270, 90, 3)
    raw = np.pad(im, ((0,0),(1215,0),(0,0)))
    rows, _ = profile_samples((raw @ Y)[None], ["frame"], False, 3, first_row=810)
    values = {(r["x"],r["side"]): r for r in rows}
    assert set(values)=={(x,s) for x in range(1249,1274,3) for s in ("upper","lower")}
    return values


def focus(frames, folder, dest):
    if not (folder / "probmean.json").exists():
        return
    mean = json.loads((folder / "probmean.json").read_text())
    seeds = mean["sources"]
    assert len(set(seeds)) == len(seeds) == 16
    assert set(seeds).isdisjoint({"prob117","prob8107","prob31415","prob42613"})
    for tag, group in [("probfirst",seeds[:8]),("problast",seeds[8:])]:
        assert json.loads((folder / (tag+".json")).read_text())["sources"]==group
    samples = {}
    for tag in seeds+["probfirst","problast","probmean"]:
        meta=json.loads((folder / (tag+".json")).read_text())
        assert (meta["x0"],meta["x1"],meta["y0"],meta["y1"])==(1215,1305,810,1080)
        assert (meta["clamp"],meta["glossy"],meta["glossy_bounces"],meta["max_bounces"])==(0,0,8,12)
        assert (meta["scene"],meta["w"],meta["h"],meta["diffuse_bounces"],meta["transmission_bounces"])==("water",1920,1080,4,12)
        if tag in seeds:
            assert tag=="prob"+str(100003+1009*seeds.index(tag))=="prob"+str(meta["seed"])
            assert (meta["device"],meta["count"],meta["offset"],meta["threshold"],meta["denoise"])==("metal",8192,0,0,False)
        else:
            assert meta["spp"]==8192*len(meta["sources"])
        samples[tag]=focus_widths(load(folder/(tag+".png")))
    for tag,(im,start) in frames.items():
        a = load(im) if isinstance(im,Path) else im
        samples[tag]=focus_widths(a[810-start:,1215:1305])
    details, summary = [], []
    for tag,measured in samples.items():
        signed=[]
        for k, row in measured.items():
            ref=samples["probmean"][k]
            span=lambda f:samples[f][k]["edge10_90"]
            gap=span(tag)-span("probmean")
            signed.append(gap)
            details.append(dict(tag=tag,x=k[0],side=k[1],delta=gap,passed=int(abs(gap)<=TOL),
                                width=span(tag),ref_width=span("probmean"),
                                first8=span("probfirst"),last8=span("problast"),
                                seed_sd=np.std([span(f) for f in seeds],ddof=1),
                                half=row["half_pos"]-ref["half_pos"],peak=row["peak"]/ref["peak"],
                                slope=row["max_slope"]/ref["max_slope"]))
        a=np.array(signed)
        assert a.size==18 and np.isfinite(a).all()
        summary.append(dict(tag=tag,within=(abs(a)<=TOL).sum(),wide=(a>TOL).sum(),narrow=(a< -TOL).sum(),
                            upper=np.median(a[::2]),lower=np.median(a[1::2]),worst=abs(a).max(),
                            rms=np.sqrt(np.mean(a*a))))
    csvfile(dest/"focus.csv",details)
    csvfile(dest/"focus-summary.csv",summary)


def edges(qs, dest=root, folder=None):
    folder = folder or base / "1920/water/cycles"
    refs = {"fixed": widths(load(out / next(q["ref"] for q in qs if q["scene"] == "water" and q["w"] == 1920)))}
    frames = {q["tag"]: (out / q["png"], 0) for q in qs if q["scene"] == "water" and q["w"] == 1920}
    for path in sorted(folder.glob("edge*.json")):
        meta = json.loads(path.read_text())
        x, y = meta["x0"], meta["y0"]
        img = load(path.with_suffix(".png"))
        assert img.shape == (1080-y, meta["x1"]-x, 3)
        patch = np.pad(img, ((0,0), (x,0), (0,0)))
        if path.stem == "edgemean":
            refs["mean"] = widths(patch, y)
        frames[path.stem] = (patch, y)
    details, summary = [], []
    for tag, (im, start) in frames.items():
        obs = widths(load(im) if isinstance(im, Path) else im, start)
        for label, ref in refs.items():
            right = []
            for (x, side), row in obs.items():
                r = ref[x, side]
                delta = row["edge10_90"] - r["edge10_90"]
                details.append(dict(tag=tag, reference=label, x=x, side=side, right9=int(x>=1249),
                                    ref_width=r["edge10_90"], width=row["edge10_90"], delta=delta,
                                    half=row["half_pos"]-r["half_pos"], peak=row["peak"]/r["peak"],
                                    slope=row["max_slope"]/r["max_slope"], passed=int(abs(delta)<=TOL)))
                if x >= 1249:
                    right.append(delta)
            d = np.array(right)
            assert d.size == 18 and np.isfinite(d).all()
            summary.append(dict(tag=tag, reference=label, within=int((abs(d)<=TOL).sum()),
                                wide=int((d>TOL).sum()), narrow=int((d < -TOL).sum()),
                                positive=int((d>0).sum()), upper=np.median(d[::2]), lower=np.median(d[1::2]),
                                worst=abs(d).max(), rms=np.sqrt(np.mean(d*d)),
                                all142=sum(r["passed"] for r in details[-142:])))
    csvfile(dest / "flanks.csv", details)
    csvfile(dest / "edge.csv", summary)
    focus(frames, folder, dest)


if __name__ == "__main__":
    edges(measurements())
