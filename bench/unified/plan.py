"""One camera contract. Region registration is independent of measured output."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INTEGRATED = HERE.parent / "integrated"
HUGE = HERE.parent / "huge"
sys.path.insert(0, str(INTEGRATED))
import detail_gate
from release_policy import camera_plan, require_fresh_guides
from cycles_policy import ref_seed, STRIDE

VERSION = "02f0899d78e3"
FRESH = {"NB_STILL_EXACT_GUIDES": "0", "HB_STILL_EXACT_GUIDES": "0"}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(p):
    return Path(p).read_text(encoding="utf-8")


def data(p):
    return json.loads(read(p))


def write(p, record):
    p = Path(p)
    temp = p.with_suffix(p.suffix + ".part")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(p)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checksum(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def clean_env():
    # No ambient flags, including aliases, CPU overrides, caches or sample budgets.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("NB_", "HB_", "NEOBLENDER_", "CYCLES_", "BENCH_", "METAL_", "MTL_",
                                "INTEGRATED_", "DYLD_", "PYTHON", "BLENDER_"))
           and k not in ("SEED", "DENOISE", "FRAME", "RUSTFLAGS")}
    env.update(FRESH, NEOBLENDER_DAEMON="0", RAYON_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    return env


def independent(env):
    require_fresh_guides(env)
    check(all(env.get(k) == "0" for k in FRESH), "missing either prefilter override")


def sequence():
    plan = data(HERE / "suite.json")
    rows = plan["development"] + plan["holdout"]
    check(len(plan["development"]) == 14 and len(plan["holdout"]) == 4, "wrong suite size")
    check(len(set(x["id"] for x in rows)) == len(rows), "duplicate scene")
    for r in rows:
        check(r["frames"] in (1, 181) and type(r["cycles"]) is int and r["cycles"] > 0 and r["ref"] == max(512, 4*r["cycles"]),
              "invalid reference or controls")
        check(not set(r).intersection(("neo_spp", "noise", "cap", "min_spp", "roi_flags", "candidate", "threshold", "denoise")),
              "per-scene camera override")
        check(len(set(r["seeds"])) == len(r["seeds"]) > 0 and not set(r["seeds"]) & {233, 9941, 587, 117},
              "duplicate or reference seed")
        profile = dict(res=[480,480], layers=[["Combined",True,0]], samples=r["cycles"],
                       use_adaptive_sampling=True, adaptive_threshold=0.01)
        check(camera_plan(profile) == (r["cycles"], True), "wrong shared cap or missing guides")
    return plan


FILM_SAMPLES = tuple(range(0,181,10))
FILM_NOTE = "画质按 19 帧抽样验收"


def quality_frames(job):
    if job["frames"] == 1:
        return (0,)
    check(job["frames"] == 181 and job["backend"] == "native", "unsupported quality timeline")
    return FILM_SAMPLES


def film_transport(first, frame):
    """Preserve the F000 project controls even on frames without a quality reference."""
    check(first["view"]["frame"] == 0 and 0 <= frame < 181, "wrong film anchor")
    return dict(first, view=dict(first["view"], frame=frame))


def samples(job):
    # Each tuple is (seed, full count, first sample, count in this ticket).
    first = job.get("reference_seed", 233)
    check(first in (233, 117, 587), "invalid independent reference seed")
    n = max(256, 2 * job["cycles"])
    check(job["ref"] == 2*n, "reference below four times Cycles cap or below 512")
    # Each seed is one complete Sobol sequence. Split only raw native
    # renders into disjoint sample intervals, releasing the FIFO in between.
    chunk = min(n, 1024) if job["backend"] == "native" else n
    return [(seed, n, i, min(chunk, n-i))
            for seed in (first, 9941) for i in range(0, n, chunk)]


def extension(job, round_index):
    """One independent block per arm after completing the four-times floor."""
    check(round_index>0, "initial round required")
    k=min(1024,job["ref"]//2)
    return [(ref_seed(s,round_index),k,0,k) for s in (job.get("reference_seed",233),9941)]


def progression(job, rounds):
    check(type(rounds) is int and 1<=rounds<=1+2**31//STRIDE,"invalid progression length")
    return samples(job)+[x for i in range(1,rounds) for x in extension(job,i)]


def complete(parts, job):
    extra=len(parts)-len(samples(job))
    check(extra>=0 and extra%2==0 and parts==progression(job,1+extra//2),
          "missing, unbalanced or duplicate sample ranges")
    check(not {p[0] for p in parts} & set(job["seeds"]), "reference overlap")
    return 1+extra//2


def reference_boxes(rgb):
    """For scenes without an inherited plan choose one 128x96 crop per quadrant.
    Highest reference gradient energy wins, ties in raster order. No measured input.
    """
    h, w, _ = rgb.shape
    dx, dy = min(128, w // 2), min(96, h // 2)
    check(min(dx, dy) > 1, "too small")
    s = rgb.astype(np.int32)
    def integral(v):
        return np.pad(np.cumsum(np.cumsum((v * v).sum(axis=2, dtype=np.int64), 0), 1), ((1,0),(1,0)))
    def get(tab, x, y, width, height):
        return int(tab[y+height,x+width]-tab[y,x+width]-tab[y+height,x]+tab[y,x])
    gx, gy = integral(np.diff(s, axis=1)), integral(np.diff(s, axis=0))
    boxes = []
    for y0, y1 in [(0,h//2), (h//2,h)]:
        for x0, x1 in [(0,w//2), (w//2,w)]:
            choices = ((get(gx,x,y,dx-1,dy)+get(gy,x,y,dx,dy-1), -y, -x)
                       for y in range(y0,y1-dy+1,16) for x in range(x0,x1-dx+1,16))
            _, ny, nx = max(choices)
            boxes.append([f"ref-{len(boxes)+1}", -nx, -ny, dx, dy])
    return boxes


def regions(job, rgb):
    h, w, _ = rgb.shape
    boxes = []
    source = job.get("blend_sha256", job.get("source_sha256"))
    standard = data(INTEGRATED / "detail_regions.json")
    for item in standard["scenes"].values():
        if item["source"] != source:
            continue
        if item["res"] == [w, h]:
            rects = detail_gate.registered(source, [w,h], standard["timing_seeds"][0])
            boxes += [[name, x, y, u-x, v-y] for name, (x,y,u,v) in rects]
        else:
            # 720p catalog entries use their original 1080p field of view.
            # Round bounds outwards on the native image, never resize pixels.
            sw, sh = item["res"]
            check(sw*h == w*sh, "aspect changed")
            for name, (x,y,u,v) in detail_gate.registered(source, [sw,sh], standard["timing_seeds"][0]):
                left, top = x*w//sw, y*h//sh
                boxes.append([name,left,top,(u*w+sw-1)//sw-left,(v*h+sh-1)//sh-top])
    if "legacy" in job:
        fixed = data(HERE/"legacy.json")[job["legacy"]]
        check(fixed["size"] == [w,h], "wrong historical crop size")
        boxes += fixed["boxes"]
    for f in job.get("windows", []):
        fixed = data(INTEGRATED / f)
        if "source" in fixed and len(fixed["source"]) == 64:
            check(source == fixed["source"], "source drift")
        if "source_sha256" in fixed:
            check(source == fixed["source_sha256"], "window source drift")
        if "width" in fixed:
            check([w,h] == [fixed["width"], fixed["height"]], "window size drift")
        boxes += fixed["windows"] + fixed.get("additional", [])
    if job.get("speaker_regions"):
        sp = data(HERE/"speaker.json")
        check(sp["resolution"] == [w,h], "linear registration")
        boxes += [[name,x,y,u-x,v-y] for name,(x,y,u,v) in sp["boxes"].items()]
    if not boxes:
        boxes = reference_boxes(rgb)
    for _,x,y,dx,dy in boxes:
        check(dx>1 and dy>1 and 0<=x<x+dx<=w and 0<=y<y+dy<=h, "crop outside film")
    check(bool(boxes), "missing detail evidence")
    return boxes
