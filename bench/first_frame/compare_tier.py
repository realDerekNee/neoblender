"""Compare intentional film changes with two independent Cycles references.

Use compare_six for pixel-identical scheduling changes. This report keeps
separate timing, fidelity, HD and exact-pixel results when an adapter or a
denoiser intentionally changes pixels. Never drop a trial or pool projects.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from compare_six import compare_times, read_run
from gate import evaluate, score_pair
from instanced_preview import NAMES
from resident import SCENE_FILES


def sources(scene, key):
    # Chart filtering can change RGB texels, never geometry or the camera.
    if scene in NAMES:
        return {k: key[k] for k in ("geometry", "resolution", "controls", "executable", "texture_bytes", "film")}
    geo = {k: v for k, v in key["geometry"].items() if k.endswith((".bin", ".hdr"))}
    if "geometry.bin" not in geo:
        raise ValueError("geometry digest is missing")
    return dict(geometry=geo, **{k: key[k] for k in ("resolution", "camera", "frame", "settings")})


def compare_quality(a, b):
    if len(a) < 3 or len(a) != len(b):
        raise ValueError("need three complete pairs")
    scores = np.asarray([[row["scores"] for row in frames] for frames in (a, b)], dtype=float)
    if scores.shape != (2, len(a), 2, 3) or not np.isfinite(scores).all():
        raise ValueError("need three finite metrics on each of two references")
    old, new = np.median(scores, axis=1)
    counts = {k: sum(bool(r["qualifies"]) for r in frames) for k, frames in [("A", a), ("B", b)]}
    return dict(qualified=counts, same_pixels=len({r["digest"] for r in a+b}) == 1,
                median_delta=(new-old).tolist(), no_drop=bool(np.all(new >= old)))


def compare_scene(root, scene, runs, controls):
    if scene not in SCENE_FILES or runs < 3 or len(controls) < 3:
        raise ValueError("need a supported project, three pairs and three controls")
    first, *others = [Path(p) for p in controls]
    report = evaluate(first, None, [], others)
    tier = json.loads((first / "cycles.json").read_text())
    if tier["name"] != scene or tier["seeds"] != [42] or tier["height"] != 360:
        raise ValueError("control belongs to a different project")
    refs = [Image.open(first / ("ref" + tag + ".png")).convert("RGB") for tag in "AB"]
    scores, stamps, order = [], set(), []
    expected = None
    timings = {"A": [], "B": []}
    for i in range(1, runs + 1):
        pair = []
        for label in timings:
            d = root / str(i) / label / scene
            r, key = read_run(d)
            stamp = r["request_ns"]
            if stamp in stamps:
                raise ValueError("reused request")
            stamps.add(stamp)
            pair.append(stamp)
            identity = sources(scene, key)
            if expected is None:
                expected = identity
            if (identity != expected or key["resolution"] != (tier["height"], tier["width"])
                    or key.get("frame", tier["frame"]) != tier["frame"]):
                raise ValueError(f"{d}: mismatched inputs")
            if r["seeds"] != tier["seeds"] or r.get("exposure", tier["exposure"]) != tier["exposure"]:
                raise ValueError(f"{d}: inconsistent seed or view exposure")
            if label == "B" and "film_exposure" in r:
                for folder in (first, *others):
                    data = json.loads((folder / "cycles.json").read_text())
                    if data.get("film_exposure", r["film_exposure"]) != r["film_exposure"]:
                        raise ValueError(f"{d}: mismatched film exposure")
            timings[label].append(r["file_to_png_ms"])
            for stage, tag in ([("preview", "first")] if scene in NAMES else
                               [("preview", "first"), ("full", "first-full")]):
                image = Image.open(d / (tag + ".png")).convert("RGB")
                row = score_pair(image, refs, report["gates"])
                margins = np.subtract(row["scores"], report["gates"])
                scores.append(dict(pair=i, label=label, stage=stage, spp=r["spp"], digest=key[stage],
                                   margins=margins.min(axis=0).tolist(), **row))
        order.append("AB" if pair[0] < pair[1] else "BA")
    if len(set(order)) != 2:
        raise ValueError("balance the order of measurements")
    timing = compare_times(timings["A"], timings["B"])
    stages = {}
    for stage in sorted({row["stage"] for row in scores}):
        batch = {k: [r for r in scores if r["label"] == k and r["stage"] == stage] for k in timings}
        stages[stage] = compare_quality(batch["A"], batch["B"])
    return dict(scene=scene, controls=report, timing=timing, order=order, stages=stages, frames=scores,
                passed=timing["passes"] and all(v["qualified"]["B"] == runs and v["no_drop"] for v in stages.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("controls", type=Path, help="JSON map from scene to ordered control directories")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    plans = json.loads(args.controls.read_text())
    if set(plans) != set(SCENE_FILES):
        raise ValueError("need all six controls")
    reports = [compare_scene(args.pairs, name, args.runs, plans[name]) for name in SCENE_FILES]
    print(json.dumps(reports, allow_nan=False, indent=2))
    if not all(v["passed"] for v in reports):
        raise SystemExit(1)
