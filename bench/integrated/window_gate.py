"""Check fixed, native-resolution windows on both timed display frames."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from detail_gate import sharpness
from paired_instance import check_pair, digest
from PIL import Image


def image(path, spec):
    with Image.open(path) as pic:
        if (
            pic.format != "PNG"
            or pic.size != (spec["width"], spec["height"])
            or pic.mode not in ("RGB", "RGBA")
        ):
            raise ValueError(f"expected native RGB PNG: {path}")
        return np.asarray(pic.convert("RGB"))


def compare(spec, target, neo, cycles):
    shape = (spec["height"], spec["width"], 3)
    if any(a.shape != shape or a.dtype != np.uint8 for a in (target, neo, cycles)):
        raise ValueError("expected native display RGB8")
    rows = {}
    for name, x, y, w, h in spec["windows"]:
        if (
            not name
            or name in rows
            or min(x, y) < 0
            or min(w, h) <= 0
            or x + w > shape[1]
            or y + h > shape[0]
        ):
            raise ValueError("duplicate or invalid window")
        window = np.s_[y : y + h, x : x + w]
        reference = target[window].astype(np.int32)
        differences = [frame[window] - reference for frame in (neo, cycles)]
        a, b = (int(np.abs(delta).sum(dtype=np.int64)) for delta in differences)
        u, v = (int(np.square(delta).sum(dtype=np.int64)) for delta in differences)
        count = 3 * w * h
        edges = sharpness(neo[window], cycles[window], reference)
        flat_exact = edges["reference_dot"] == 0 and u == 0
        rows[name] = {
            **edges,
            "neo_mae": a / count,
            "cycles_mae": b / count,
            "neo_rmse": math.sqrt(u / count),
            "cycles_rmse": math.sqrt(v / count),
            "flat_exact": flat_exact,
            "passed": a <= b and u <= v and (flat_exact or edges["sharpness_pass"] is True),
        }
    if not rows:
        raise ValueError("missing windows")
    return rows


def evaluate(spec, pairs):
    source = spec["source_sha256"]
    expected = spec["reference"]["linear_mean_sha256"]
    common = None
    results = {}
    for path in pairs:
        score, control, post = (
            json.loads((path / name).read_text())
            for name in ("score.json", "cycles.json", "post.json")
        )
        seed = score["seed"]
        if seed in results or seed not in spec["seeds"]:
            raise ValueError("duplicate or unexpected seed")
        if (
            any(row["source_sha256"] != source for row in (score, control, post))
            or score["ref"] != expected
            or not score["uniform"]
        ):
            raise ValueError("different scene, reference or camera policy")
        check_pair(
            control, post, score["cap"], seed, denoise=True, guides=True, uniform=True
        )
        if (
            digest(path / "2.rgb") != post["rows"][-1]["sha"]
            or digest(path / f"32-{seed}.rgb") != control["rows"][-1]["rgb_sha256"]
        ):
            raise ValueError("timed linear frame changed")
        files = [path / "2.png", path / f"32-{seed}.png"]
        reference = path / "reference-display.png"
        hashes = {
            "neo": digest(files[0]),
            "cycles": digest(files[1]),
            "reference": digest(reference),
        }
        if score["detail"]["png_sha256"] != hashes:
            raise ValueError("display frames changed after timing")
        target = image(reference, spec)
        if common is not None and not np.array_equal(common, target):
            raise ValueError("different display targets across seeds")
        common = target
        windows = compare(spec, target, *(image(file, spec) for file in files))
        detail = all(row["passed"] for row in windows.values())
        results[seed] = {
            "windows": windows,
            "png_sha256": hashes,
            "detail": detail,
            "paired": score["passed"],
            "passed": detail and score["passed"],
        }
    if not results or set(results) != set(spec["seeds"]):
        raise ValueError("incomplete seed coverage")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("pairs", type=Path, nargs="+")
    args = parser.parse_args()
    results = evaluate(json.loads(args.manifest.read_text()), args.pairs)
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(row["passed"] for row in results.values()) else 1)
