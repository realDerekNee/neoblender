"""Offline comparison of archived float32 Cycles and Metal images to the published tables."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def verify_planes(name, row, a, b, x):
    h, w, channels = x.shape
    assert a.shape == b.shape == x.shape and channels == 3
    assert all(np.isfinite(f).all() for f in (a, b, x))
    # Deliberately independent of gates.assess, using the archived
    # float planes rather than trusting the reported pass or numerator.
    norm = lambda v: float(np.linalg.norm(v.ravel()) / np.sqrt(v.size))
    ref = (a + b) / 2
    noise = norm(a - b)
    assert noise > 0
    r, s = norm(x - a) / noise, norm(x - b) / noise
    rgb = ref.mean((0, 1))
    scale = float(rgb.mean())
    assert scale > 0
    delta = (x - ref).mean((0, 1))
    dc = float(delta.mean() / scale)
    channels = float(max(abs(delta) / np.maximum(rgb, 0.01 * scale)))
    tiles = []
    for iy, rr in enumerate(np.array_split(np.arange(h), min(h, 4))):
        for ix, cc in enumerate(np.array_split(np.arange(w), min(w, 4))):
            ij = np.ix_(rr, cc)
            target = ref[ij].mean((0, 1))
            biases = (x[ij].mean((0, 1)) - target) / np.maximum(target, 0.05 * scale)
            tiles.extend((float(t), ix, iy, ch) for t, ch in zip(biases, "RGB"))
    tile, tx, ty, channel = max(tiles, key=lambda z: abs(z[0]))
    for key, value in {
        "ratio": max(r, s),
        "ratio_42": r,
        "ratio_83": s,
        "energy_pct": dc * 100,
        "channel_pct": channels * 100,
        "worst_tile_channel_pct": abs(tile) * 100,
        "signed_tile_pct": tile * 100,
    }.items():
        assert np.isclose(float(row[key]), value, atol=1e-8, rtol=1e-11), (name, key)
    assert (int(row["tile_x"]), int(row["tile_y"]), row["tile_channel"]) == (tx, ty, channel), name
    energy = abs(dc) <= 0.02 and channels <= 0.03
    for key, value in {
        "local_diagnostic": abs(tile) <= 0.06,
        "energy_ok": energy,
        "both_seeds": max(r, s) <= 1,
        "passed": max(r, s) <= 1 and energy,
    }.items():
        assert str(row[key]) == str(bool(value)), (name, key)


def check(root, filename, table, tag):
    count = 0
    with zipfile.ZipFile(root / filename) as z, (root / table).open() as csvfile:
        for row in csv.DictReader(csvfile):
            name = row["name"].removeprefix("Frame ")
            ref = json.loads(z.read(name + "/reference.json"))
            meta = json.loads(z.read(name + ("/run.json" if tag == "neo" else "/render.json")))
            if tag == "neo":
                assert meta["job"]["spp"] == ref["spp"]
                meta = meta["result"]
            elif "spp" in meta:
                assert meta["spp"] == ref["spp"]
            assert meta["device"] == "metal" and meta["denoiser"] == "none" and meta["seeds"] == [117]
            assert ref["seeds"] == [42, 83] and ref["spp"] == int(row["spp"])
            a, b = (
                np.load(io.BytesIO(z.read(f"{name}/cycles{i}.npy")), allow_pickle=False).astype(float)
                for i in [42, 83]
            )
            buf = z.read(f"{name}/{tag}-0.aov")
            w, h = map(int, np.frombuffer(buf, "<u4", count=2))
            assert len(buf) == 8 + 36 * w * h and a.shape == b.shape == (h, w, 3)
            x = np.frombuffer(buf, "<f4", count=w * h * 3, offset=8).reshape(a.shape).astype(float)
            for key, err in (("neo42", x - a), ("neo83", x - b), ("cycles4283", a - b)):
                assert np.isclose(np.sqrt(np.mean(err * err)), float(row[key]), atol=1e-10, rtol=0), name
            verify_planes(name, row, a, b, x)
            count += 1
    return count


def count_controls(refs, outputs):
    a, b = refs[:2]
    spread = np.sum((a - b) ** 2)
    expected = (a + b).mean((0, 1)) / 2
    scale = expected.mean()
    residual = outputs.mean((1, 2)) - expected
    mask = np.abs(residual.mean(1)) <= 0.02 * scale
    mask &= (np.abs(residual) <= 0.03 * np.maximum(expected, 0.01 * scale)).all(axis=1)
    for image in (a, b):
        mask &= ((outputs - image) ** 2).sum((1, 2, 3)) <= spread
    return int(mask.sum())


def verify_normals(root):
    meta = json.loads((root / "normal-runs.json").read_text())
    checked = set()
    with (
        np.load(root / "normal-linear.npz", allow_pickle=False) as images,
        (root / "normal-measures.csv").open() as stream,
    ):
        assert len(meta) == 8 and len(images.files) == 24
        for row in csv.DictReader(stream):
            key, tag = row["case"], row["variant"]
            assert tag in ("before", "after") and (key, tag) not in checked
            checked.add((key, tag))
            record = meta[key]
            assert record["cycles"]["seeds"] == [42, 83, 149, 211, 307, 433, 547, 641]
            assert record["cycles"]["spp"] == 64
            assert record[tag]["seeds"] == [117 + 41 * i for i in range(8)]
            assert record[tag]["device"] == "metal" and record[tag]["denoiser"] == "none"
            refs, neo = (images[key + "__" + k].astype(float) for k in ("cycles", tag))
            assert refs.shape == neo.shape == (8, 128, 128, 3)
            assert np.isfinite(refs).all() and np.isfinite(neo).all()
            verify_planes(key, row, refs[0], refs[1], neo[0])
            if "neo_pass_count" in row:
                assert int(row["neo_pass_count"]) == count_controls(refs, neo)
                assert int(row["cycles_control_count"]) == count_controls(refs, refs[2:])
                centers = [v.sum(axis=0) / len(v) for v in (neo, refs)]
                sums = [((v - m) ** 2).sum() for v, m in zip((neo, refs), centers)]
                assert np.isclose(float(row["image_sd_ratio"]), np.sqrt(sums[0] / sums[1]))
                error = np.sqrt(np.mean(np.subtract(*centers) ** 2))
                assert np.isclose(float(row["mean_image_rmse"]), error)
            ref, output = (f[:, 64:96, 64:96, 0].mean((1, 2)) for f in (refs, neo))
            for col, value in {
                "red42": ref[0],
                "red83": ref[1],
                "red117": output[0],
                "red_pct": 100 * (output[0] / ref[:2].mean() - 1),
                "red_eight_pct": 100 * (output.mean() / ref.mean() - 1),
                "neo_mean": output.mean(),
                "cycles_mean": ref.mean(),
                "cycles_sd": ref.std(ddof=1),
                "neo_sd": output.std(ddof=1),
            }.items():
                assert np.isclose(float(row[col]), value, atol=1e-10, rtol=0), (key, tag, col)
    assert len(checked) == 16
    print("normal-measures.csv", len(checked), "pairs from 192 images")


def verify_demo_timing(root):
    timing = json.loads((root / "demo-timing.json").read_text())
    ref = json.loads((root / "reference.json").read_text())
    assert ref["spp"] == 64 and ref["seeds"] == [42, 83]
    assert timing["neo"]["seeds"] == [117] * 6
    assert timing["cycles"]["seed"] == 117 and timing["cycles"]["samples"] == 64
    a, b, y = (
        np.load(root / name, allow_pickle=False).astype(float)
        for name in ("cycles42.npy", "cycles83.npy", "cycles-metal-64.npy")
    )
    buf = (root / "neo-0.aov").read_bytes()
    w, h = map(int, np.frombuffer(buf, "<u4", count=2))
    assert len(buf) == 8 + 36 * w * h
    x = np.frombuffer(buf, "<f4", offset=8, count=w * h * 3).reshape(h, w, 3).astype(float)
    for key, frame in (("Neo", x), ("Cycles", y)):
        row = timing["summary"][key]
        verify_planes(key, row, a, b, frame)
        ts = timing[key.lower()]["ms"]
        assert len(ts) == 6 and ts[0] == row["first_ms"] and np.median(ts[1:]) == row["warm_ms"]
    print("demo-timing.json", "competing", timing["competing"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for args in [
        ("nodes.zip", "coverage.csv", "neo"),
        ("frames.zip", "animation.csv", "frame"),
        ("demo-data.zip", "demo-scores.csv", "neo"),
        ("compiled-frames.zip", "compiled-animation.csv", "frame"),
        ("atlas.zip", "atlas.csv", "neo"),
        ("packed.zip", "packed.csv", "neo"),
        ("quality-frames.zip", "quality-animation.csv", "frame"),
        ("switch-cases.zip", "switch-cases.csv", "neo"),
    ]:
        if (
            args[0].startswith(("compiled", "packed", "quality", "atlas", "switch"))
            and not (root / args[0]).exists()
        ):
            continue
        print(args[1], check(root, *args))
    if (root / "normal-linear.npz").exists():
        verify_normals(root)
    if (root / "monster-speed/demo-timing.json").exists():
        verify_demo_timing(root / "monster-speed")
