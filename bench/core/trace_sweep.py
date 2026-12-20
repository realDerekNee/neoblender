"""Same-ray Metal ablations, including a second run in reverse order."""

import re
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import numpy as np
import product_metal as pm
from paired_pacing import save
from product_linear import load
from trace_breakdown import SAFE, execute

PROGRAM = pm.work / "v67/gpu_bench"
FIX = pm.flags["fixed"]
RECT = {**FIX, "NB_CORE_RECT": "2"}
ARMS = {
    "old": pm.flags["reference"],
    "plain": {},
    "static": {"BENCH_STATIC_AS": "1"},
    "means": pm.flags["means"],
    "fixed": FIX,
    "rect": RECT,
    "defer": {**RECT, "TEST_REJECT": "1"},
    "transmit": {**RECT, "TEST_REJECT": "2"},
    "both": {**RECT, "TEST_REJECT": "3"},
    "hits": {**RECT, "TEST_REJECT": "4"},
    "glass": {**RECT, "TEST_REJECT": "8"},
    "combined": {**RECT, "TEST_REJECT": "7"},
}
DRIVER = ["old", "plain", "static", "fixed", "rect", "both", "hits", "combined"]


def worker(d):
    mb.locked()
    for i, seed in enumerate(pm.seeds[:2]):
        for scene in SAFE[:: 1 if not i else -1]:
            for name in list(ARMS)[:: 1 if not i else -1]:
                if name == "glass" and scene == SAFE[0]:
                    continue
                flags = {"TEST_REJECT": "0", **ARMS[name]}
                execute(
                    d,
                    scene,
                    f"{seed}_{name}",
                    flags,
                    spp=16,
                    runs=6,
                    seed=seed,
                    program=PROGRAM,
                    raw=True,
                )
    for scene in SAFE:
        for name in DRIVER:
            flags = {"TEST_REJECT": "0", **ARMS[name], "NB_PROFILE_PASSES": "1"}
            execute(d, scene, f"profile_{name}", flags, spp=4, runs=4, program=PROGRAM)


def raw(folder):
    r = load(folder / "actual.json")
    path = folder / "linear.f32"
    assert r["linear_hash"] == pm.digest(path)
    a = np.fromfile(path, dtype="<f4").astype(float)
    assert np.isfinite(a).all() and a.size == r["w"] * r["h"] * 3
    return a


def delta(x, y):
    return 100 * float(np.linalg.norm(x - y) / np.linalg.norm(y))


def score(d):
    assert 0 < load(d / "lease.json")["seconds"] < 600
    rows = []
    summary = []
    for scene in SAFE:
        for mode in ARMS:
            if scene == SAFE[0] and mode == "glass":
                continue
            folder = d / scene
            items = []
            for seed in pm.seeds[:2]:
                dest = folder / f"{seed}_{mode}"
                r = load(dest / "actual.json")
                assert (
                    r["attempts"] == 6 and len(r["trace"]) == 5 and not any(r["limits"])
                )
                logs = (dest / "gpu.log").read_text()
                t = [
                    float(x) for x in re.findall(r"hb: gpu kernel\s+([\d.]+) ms", logs)
                ]
                assert len(t) == 6
                assert ("refittable=true" in logs) == (mode not in ("old", "static"))
                frame = raw(dest)
                base = raw(folder / f"{seed}_plain")
                rect = raw(folder / f"{seed}_rect")
                entry = {
                    "scene": scene,
                    "mode": mode,
                    "seed": seed,
                    "trace_ms": r["trace_ms"],
                    "kernel_ms": median(t[1:]),
                    "min_ms": min(r["trace"]),
                    "max_ms": max(r["trace"]),
                    "drift": r["drift"],
                    "base_diff_pct": delta(frame, base),
                    "rect_diff_pct": delta(frame, rect),
                    "same_as_rect": bool(np.array_equal(frame, rect)),
                    "same_as_base": bool(np.array_equal(frame, base)),
                    "peak": float(np.max(np.abs(rect - frame))),
                }
                rows.append(entry)
                items.append(entry)
            profile = folder / f"profile_{mode}" / "actual.json"
            passes = load(profile)["passes"] if profile.exists() else {}
            sm = dict(
                scene=scene,
                mode=mode,
                trace_ms=median(x["trace_ms"] for x in items),
                gpu_ms=median(x["kernel_ms"] for x in items),
                drift=max(x["drift"] for x in items),
                vs_plain=max(x["base_diff_pct"] for x in items),
                vs_rect=max(x["rect_diff_pct"] for x in items),
                exact=all(x["same_as_rect"] for x in items),
                **{
                    name: passes.get(name, "")
                    for name in ["queue", "hit", "shade", "shadow"]
                },
            )
            summary.append(sm)
            print(
                scene,
                mode,
                *[
                    round(sm[k], 4)
                    for k in ("trace_ms", "gpu_ms", "drift", "vs_plain", "vs_rect")
                ],
                sm["shade"],
            )
    save(d / "speed.csv", summary)
    save(d / "seed.csv", rows)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    folder = root / "round67"
    job = sys.argv[2]
    if job == "run":
        assert (root / "round66/lease.json").exists() and not (
            folder / SAFE[0]
        ).exists()
        mb.batch(folder, str(root), "worker")
    elif job == "worker":
        worker(folder)
    elif job == "score":
        score(folder)
    else:
        raise SystemExit(2)
