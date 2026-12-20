"""Recheck fresh requests, button trials, cold compiles and edits offline.

Pass the extracted measurement directory. Only decoded PNG pixels and the
accompanying JSON are required. Derived comparisons never overwrite inputs.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from compare_new import compare, load
from gate import evaluate
from timeline import ledger
from verify import compare as compare_edits, difference, pixels


def check_cold(row, capture, seen):
    stamp = row.get("variant")
    stages = row["first_stages"]
    if (not stamp or stamp in seen or stamp != capture["launch_ns"]
            or any(row.get(k) for k in ("cache_hit", "archive", "pipeline_pack", "resident", "blender_pool"))
            or any(stages.get(k) for k in ("bundle_hit", "bundle_miss", "archive_hit", "archive_miss"))
            or not all(0 < stages[k] < math.inf for k in ("library", "pipeline", "denoiser_compile"))
            or not 0 < capture["stages"]["blender_start_ms"] < capture["capture_ms"]
            or not capture["capture_ms"] < row["file_to_png_ms"] < row["refinement"]["file_to_full_ms"]
            or row["file_to_png_ms"] != row["launch_to_png_ms"]):
        raise ValueError("expected fresh Blender and unique Metal compilation through PNG")
    seen.add(stamp)


def check_scene(root, scene, *, paired_only=False):
    seen = set()
    reference = {}
    summary = {}

    def verify_image_pair(folder, tag, row):
        if row["name"] != scene or row["seeds"] != [42] or row["height"] != 360:
            raise ValueError("incorrect input scene, seed or film height")
        for suffix in (".png", "-full.png"):
            image = pixels(folder / (tag + suffix))
            if (image.shape[:2] != (row["height"], row["width"])
                    or difference(image, reference.setdefault(suffix, image))[0]):
                raise ValueError(f"pixel mismatch in {folder}/{tag}{suffix}")

    def trials(prefix):
        return [root / f"{prefix}{i}" / scene for i in (1, 2, 3)]

    for group in ("open", "press"):
        neo = trials(group)
        cycles = trials(group + "-cycle")
        results = compare(neo, cycles, group == "press")
        summary[group] = {k: v for k, v in results.items() if k != "quality"}
        for folder, tag in [(n, "first") for n in neo] + [(c, "cycles") for c in cycles]:
            row = load(folder / (tag + ".json"))
            if row["request_ns"] in seen:
                raise ValueError("request repeated between trials")
            seen.add(row["request_ns"])
            if tag == "first":
                verify_image_pair(folder, tag, row)
                if row.get("overlap_geometry"):
                    ledger(row, load(folder / "first-capture.json"))

    if paired_only:
        # Explicitly scoped score. The default still requires all six
        # additional cold preview/refinement PNGs for this scene.
        summary["scope"] = "open and press only, cold not evaluated"
        return summary
    cold = root / "cold" / scene
    tags = ["raw1", "raw2", "raw3"]
    cycles = trials("open-cycle")
    scores = evaluate(cycles[0], cold, tags, cycles[1:])
    if len(scores["measured"]) != 6 or any(not v["cold"] or not v["qualifies"]
                                           for v in scores["measured"].values()):
        raise ValueError("cold preview or full frame failed")
    elapsed, launch = [], []
    for tag in tags:
        row = load(cold / (tag + ".json"))
        capture = load(cold / (tag + "-capture.json"))
        check_cold(row, capture, seen)
        if "t_atlas" in row["first_stages"]:
            ledger(row, capture)
        verify_image_pair(cold, tag, row)
        elapsed.append(row["file_to_png_ms"])
        launch.append(capture["stages"]["blender_start_ms"])
    summary.update(cold_ms=elapsed, cold_median_ms=median(elapsed), startup_median_ms=median(launch))
    return summary


def check_edits(folder, full, scene):
    groups = {}
    with TemporaryDirectory(dir=folder) as tmp:
        for tier, repeats in (("high", 3), ("low", 1)):
            for suite, n in (("basic", 4), ("structural", 2)):
                relative = Path(tier, suite, scene)
                rows = compare_edits(folder / relative, full / relative / "refs",
                                     Path(tmp), scene, full / tier / "full" / scene, quiet=True)
                if len(rows) != 2*n*repeats or any(not r["changed_by_edit"] or r["different"] for r in rows):
                    raise ValueError("missing edit, no change or nonzero RGBA error")
                times = [r["edit_to_png_ms"] for r in rows]
                if not all(0 < t < math.inf for t in times):
                    raise ValueError("invalid edit time")
                groups[f"{tier}-{suite}"] = dict(count=len(times), median_ms=median(times),
                                                  max_ms=max(times), under_100=sum(t < 100 for t in times))
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="contains open1, press1, open-cycle1, ..., cold")
    p.add_argument("--edits", type=Path, help="optional directory containing high and low edit runs")
    p.add_argument("--full", type=Path, help="independent full exports, required with --edits")
    p.add_argument("--paired-only", action="store_true",
                   help="check both three-run paired groups only, omit the independent cold diagnostic")
    args = p.parse_args()
    if bool(args.edits) != bool(args.full):
        p.error("supply both --edits and --full")
    result = {}
    for scene in ("classroom", "monster"):
        result[scene] = check_scene(args.root, scene, paired_only=args.paired_only)
        if args.edits:
            result[scene]["edits"] = check_edits(args.edits, args.full, scene)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
