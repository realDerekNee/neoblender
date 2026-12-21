"""Portable checks only. No Blender, scene files, renderer or GPU required.
Use Python 3.11+, numpy, scipy and Pillow. No files are overwritten."""

from pathlib import Path
import csv, sys, hashlib, json, gzip
import numpy as np
from PIL import Image
from intervals import load, PARTS, welch, share

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)
proof = root / "proof"


def rows(key):
    return load(proof / (key + ".csv"))


def check(a, b, eps=1e-9):
    assert abs(float(a) - float(b)) < eps, (a, b)


def stats(target, a, b, eps=1.0e-9):
    for k, v in welch(a, b).items():
        if k in ("se", "lo", "hi", "delta"):
            check(target[k], v, eps)
    check(target["A"], np.mean(a), eps)
    check(target["B"], np.mean(b), eps)


def matrix(data, arm):
    by = {(int(z["seed"]), z["branch"]): float(z["R"]) for z in data if z["arm"] == arm}
    ordered = sorted(set(k[0] for k in by))
    assert len(by) == len(ordered) * 4
    return np.array([[by[s, p] for p in PARTS] for s in ordered])


def verify_ci(key, a, b):
    d = rows(key + "-seeds")
    v = matrix(d, a)
    w = matrix(d, b)
    target = rows(key + "-ci")
    for part, aa, bb in zip(PARTS, v.T, w.T):
        row = next(z for z in target if z["component"] == part)
        stats(row, aa, bb)
        if part in ("all", "transmission"):
            print(key, part, len(aa), len(bb), row["delta"], row["lo"], row["hi"])
    return v, w


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def manifests():
    f = root / "SHA256SUMS"
    if f.exists():
        manifest = f.read_text().splitlines()
        for line in manifest:
            h, p = line.split("  ", 1)
            assert checksum(root / p) == h, p
        print("SHA-256", len(manifest))


def optics():
    obj = json.loads(gzip.decompress((proof / "settings.json.gz").read_bytes()))
    for k in ("cycles", "objects", "materials"):
        assert obj["36"][k] == obj["legacy"][k]
    assert obj["16"]["cycles"] == obj["36"]["cycles"]
    assert obj["36"]["sampling"]["samples"] == 256
    assert not obj["36"]["sampling"]["use_denoising"]
    assert not obj["36"]["sampling"]["use_adaptive_sampling"]
    for label, arms in [("fresh", ["stock", "cycles"]), ("wide", ["cpu", "cycles"])]:
        a, b = verify_ci(label, *arms)
        if label == "fresh":
            z = share(a, b, "stock")
            for k in ["ratio", "low", "high"]:
                check(z[k], rows("fresh-share")[0][k])
            print("Fieller", z["ratio"], z["low"], z["high"])
        src = sorted((root / "references").glob(label + "-*.npz"))
        assert len(src) == len(b)
        for file, v in zip(src, b):
            with np.load(file, allow_pickle=False) as npz:
                rgb = npz["data"].astype(float)
                if label == "fresh":
                    rgb = rgb[10:22, 10:22]
                channels = {
                    n.split(".")[1]: rgb[..., i] for i, n in enumerate(npz["names"]) if n.endswith(".R")
                }

                def light(k):
                    return np.mean(
                        (channels[k + " Direct"] + channels[k + " Indirect"])
                        * channels.get(k + " Color", 1.0)
                    )

                measured = np.array(
                    [
                        light("Volume") + light("Diffuse"),
                        light("Glossy"),
                        light("Transmission"),
                        np.mean(channels["Combined"]),
                    ]
                )
                assert np.allclose(measured, v, atol=1e-8, rtol=0), file
    for r in rows("mask-ci"):
        groups = [
            [
                float(z[r["component"]])
                for z in rows("mask-seeds")
                if z["engine"] == eng and z["mask"] == r["experiment"]
            ]
            for eng in ("neo", "cycles")
        ]
        stats(r, *groups)
    for r in rows("control-ci"):
        tag = r["experiment"]
        b = PARTS.index(r["component"])
        data = rows("control-seeds")
        stats(r, matrix(data, "neo-" + tag)[:, b], matrix(data, "cy-" + tag)[:, b])
    for r in rows("endpoint-ci"):
        if (
            r["region"] == "tiny"
            and r["event"] == "surface"
            and r["when"] == "post-scatter"
            and r["branch"] == "all"
        ):
            print("after scatter surface", r["R"], r["clamp_loss"])
    if (proof / "limits-ci.csv").exists():
        for r in rows("limits-ci"):
            sz, kind = r["experiment"].split("_", 1)

            def values(engine, side):
                return np.array(
                    [
                        float(z[r["component"]])
                        for z in rows("limits-seeds")
                        if (z["engine"], z["size"], z["key"]) == (engine, sz, side)
                    ]
                )

            def choose(engine):
                if kind == "capped":
                    return values(engine, "R")
                if kind == "extra":
                    return values(engine, "without_limits") - values(engine, "R")
                if kind == "replay" and sz == "tiny" and engine == "neo":
                    return values(engine, "replay")
                return values(engine, "without_limits")

            stats(r, choose("neo"), choose("cycles"), 2e-7)


def film():
    def tile(path, x, y, w, h):
        with Image.open(root / path) as im:
            return np.asarray(im.convert("RGB").crop((x, y, x + w, y + h)))

    for z in rows("glints"):
        if z["threshold"] != "165":
            continue
        name = z["mode"]
        if name == "cycles-2048":
            path = "references/F16.png"
        elif name.startswith("r11-"):
            path = "references/" + name + ".png"
        else:
            path = f"images/f16-{z['seed']}-{name}-{z['stage']}.png"
        y = tile(path, 1032, 811, 96, 28) @ np.array([0.2126, 0.7152, 0.0722])
        active = y.max(0) >= 165
        d = np.diff(np.r_[0, active.astype(int), 0])
        begin = np.flatnonzero(d == 1)
        end = np.flatnonzero(d == -1)
        assert int(z["runs"]) == len(begin) and int(z["longest"]) == max(end - begin, default=0), z
        assert int(z["lit"]) == active.sum()
    for r in rows("stage-means"):
        q = [
            float(z["R"])
            for z in rows("linear-reference")
            if z["frame"] == r["frame"] and z["region"] == r["region"]
        ]
        check(np.mean(q), r["cycles"])
        check(float(r["linear_R"]) - np.mean(q), r["dR"], 2e-6)
    plates = 0
    for path in [proof / "tiles.csv", *sorted(proof.glob("*-tiles.csv"))]:
        if not path.exists():
            continue
        for z in load(path):
            s, x, y, w, h, j, k = map(int, [z[c] for c in ("scale", "x", "y", "w", "h", "row", "column")])
            a = tile(z["path"], x, y, w, h)
            b = tile(z["plate"], (k - 1) * w * s, (j - 1) * h * s, w * s, h * s)
            assert checksum(root / z["path"]) == z["sha256"]
            assert np.array_equal(a.repeat(s, axis=0).repeat(s, axis=1), b), z
            plates += 1
    print("verified tiles", plates)


if __name__ == "__main__":
    manifests()
    optics()
    film()
    print("OK")
