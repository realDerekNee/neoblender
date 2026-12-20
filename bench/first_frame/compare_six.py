"""Validate uncached, paired first requests, including the large-scene controls.

Input: <root>/<repeat>/{A,B}/<name>/first.{json,png}. Integer repeats
start at 1. Compare within each scene, never average speedups across scenes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from compare_new import check_geometry, check_hosts, load, verify_grid_schedule
from instanced_preview import BACKEND, NAMES
from resident import SCENE_FILES
from verify import pixels


def digest(d, tag, size):
    frame = pixels(d / (tag + ".png"))
    if frame.shape[:2] != size or not frame[:, :, :3].any():
        raise ValueError(f"{d}: empty or wrong-sized image")
    return hashlib.sha256(frame.tobytes()).hexdigest()


def read_run(d, label=None):
    r = load(d / "first.json")
    elapsed, scene = r["file_to_png_ms"], d.name
    if (r["name"] != scene or r["height"] != 360 or r["seeds"] != [42] or not 0 < elapsed < math.inf
            or not 0 < r["startup_ms"] < math.inf or not r["request_ns"] > 0):
        raise ValueError(f"{d}: bad timing or mismatched scene")
    size = r["height"], r["width"]
    key = dict(resolution=size, spp=r["spp"], preview=digest(d, "first", size))
    if scene in NAMES:
        capture, m = r["capture"], r["metal"]
        if (r["backend"] != BACKEND or not m["metal_rt"] or m["seed"] != 42 or m["spp"] != r["spp"]
                or not m["staged"] or capture["restored"] or capture["atlas"]["hits"]
                or m["archive"]["status"] != "hit" or (m["height"], m["width"]) != size
                or abs((r["saved_ns"]-r["request_ns"])/1e6-elapsed) > .001
                or not 0 < r["launch_metal_ms"] < elapsed):
            raise ValueError(f"{d}: require a fresh full capture and a verified device archive")
        if label is not None and (r.get("overlap") != (label == "B")
                                  or r.get("evaluation_threads") != (6 if scene == "spring" else 1) or r.get("denoiser") != "OIDN CPU"):
            raise ValueError(f"{d}: wrong backend schedule, evaluation threads or denoiser")
        atlas = capture["atlas"]
        workers = atlas.get("workers", [])
        if (r.get("material_workers", 0) != len(workers) or any(w["atlas"]["hits"] for w in workers)
                or (workers and not atlas.get("linked"))):
            raise ValueError(f"{d}: missing or reused materials")
        key.update(texture_bytes=atlas["written"] + atlas.get("linked", 0),
                   executable=r["executable"], geometry=capture["stats"], controls=m["effective_controls"],
                   film=m["archive"]["key"])
    else:
        check_hosts(r, "neo", False)
        verify_grid_schedule(r)
        if r.get("parallel_bands"):
            raise ValueError("only serial dispatches are admitted")
        if r["first_stages"].get("prepack_hit"):
            check_geometry(r, load(d / "first-capture.json"), elapsed)
        elif scene in ("classroom", "monster"):
            raise ValueError(f"{d}: missing staged upload")
        spec = load(d / "scene.json")
        key.update(widths=r.get("preview_pages"), mip=r["mip_size"], residual=bool(r.get("residual")),
                   settings=spec["cycles"], frame=spec["frame"], camera=spec["camera"],
                   geometry={k: v for k, v in r["sha256"].items() if k.endswith((".bin", ".hdr", ".tga"))},
                   full=digest(d, "first-full", size))
    return r, key


def compare_times(a, b):
    if len(a) < 3 or len(a) != len(b) or not all(0 < x < math.inf for x in a+b):
        raise ValueError("need at least three complete pairs")
    old, new = median(a), median(b)
    paired = median(x-y for x, y in zip(a, b))
    return dict(a=a, b=b, before_ms=old, after_ms=new, saved_ms=old-new, ratio=old/new,
                paired_saved_ms=paired,
                wins=sum(x > y for x, y in zip(a, b)), passes=new <= old and paired >= 0)


def verify(root, count):
    seen = set()
    report = {}
    for scene in SCENE_FILES:
        a, b, order, keys = [], [], [], []
        for i in range(1, count+1):
            stamps = []
            for label, array in (("A", a), ("B", b)):
                row, key = read_run(root / str(i) / label / scene, label)
                stamp = row["request_ns"]
                if stamp in seen:
                    raise ValueError("repeated request")
                seen.add(stamp)
                stamps.append(stamp)
                array.append(row["file_to_png_ms"])
                keys.append(key)
            order.append("AB" if stamps[0] < stamps[1] else "BA")
        if len(set(order)) != 2:
            raise ValueError(f"{scene}: alternate the order of measurements")
        differences = [k for k in keys[0] if any(x[k] != keys[0][k] for x in keys)]
        # Include failures in the report even when the timing alone passes.
        report[scene] = dict(compare_times(a, b), order=order, differences=differences,
                             unique_previews=len({x["preview"] for x in keys}))
    return dict(results=report, accepted=all(r["passes"] and not r["differences"] for r in report.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    result = verify(args.root, args.count)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["accepted"]:
        raise SystemExit(1)
