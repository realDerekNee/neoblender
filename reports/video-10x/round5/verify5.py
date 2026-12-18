"""Independently decode the committed inputs and audit the gate and timing ledger."""

import csv
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, log10
from statistics import mean
import subprocess as sp
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from capture5 import here, cases, sha

# Keep the check read-only. Earlier render drivers create scratch folders
# when imported and must not be needed on a clean copy of the report.
sys.path.insert(0, str(here.parent))
from bench import ssim, luma


def load(tag):
    return [json.loads(s) for s in (here / (tag + ".jsonl")).read_text().splitlines()]


def take(path, index):
    raw = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            path,
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype="uint8").reshape((1080, 1920, 3))


def metrics(rgb, truth, scene):
    a = rgb.astype(np.float32)
    b = truth.astype(np.float32)
    mse = np.square(a - b).mean(dtype="f8")
    y0, y1 = luma(a), luma(b)
    err = np.abs(y0 - y1)
    v = dict(psnr=10 * log10(255**2 / mse), ssim=ssim(y0, y1), mae=err.mean(dtype="f8"))
    if scene == "classroom":
        v.update(front=err[640:].mean(dtype="f8"), window=err[:640, 1488:].mean(dtype="f8"))
    else:
        v.update(
            metal=err[306:614, 836:1764].mean(dtype="f8"), hotspot=err[440:480, 1280:1320].mean(dtype="f8")
        )
    return v, err.reshape(27, 40, 48, 40).mean(axis=(1, 3), dtype="f8")


r2 = here.parent / "production"
r3 = here.parent / "round3"
r4 = here.parent / "round4"


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def close(r, key, x):
    assert isclose(float(r[key]), x, abs_tol=1e-6), (r["tag"], key, r[key], x)


def decode(blob):
    rgb = sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            "pipe:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        input=blob,
        stdout=sp.PIPE,
        check=True,
    ).stdout
    return np.frombuffer(rgb, dtype="uint8").reshape((1080, 1920, 3))


def audit(scene, z):
    ids = cases[scene]
    records = [x for x in table(here / "frames.csv") if x["scene"] == scene]
    groups = {x["tag"]: x for x in table(here / "summary.csv") if x["scene"] == scene}
    assert set(groups) == {"film64", *(path.stem for path in here.glob("*.jsonl"))}
    assert len(records) == len(groups) * len(ids)
    if scene == "classroom":
        original = r2 / "sources/classroom-fine64.mp4"
        (audit,) = [r for r in table(r3 / "stock.csv") if r["scene"] == scene]
        hashes = {int(r["frame"]): r["sha256"] for r in table(r2 / "references.csv") if r["scene"] == scene}
        regions = ["front", "window"]
    else:
        original = r4 / "sources/blind-64.mp4"
        audit = json.loads((r4 / "blind-audit.json").read_text())
        hashes = {int(r["frame"]): r["sha256_rgb"] for r in table(r4 / "blind-references.csv")}
        regions = ["metal"]
    assert sha(original) == audit["sha256"]
    reference = {}
    base_tiles = {}
    for i in ids:
        data = z.read(f"ref/{scene}-{i:03}.png")
        img = np.asarray(Image.open(BytesIO(data)).convert("RGB"))
        assert sha256(data if scene == "classroom" else img.tobytes()).hexdigest() == hashes[i]
        reference[i] = img
        base_tiles[i] = metrics(take(original, i), img, scene)
    accepted = []
    for tag, group in groups.items():
        points = [r for r in records if r["tag"] == tag]
        assert sorted(int(r["frame"]) for r in points) == list(ids)
        stock = float(audit["success"])
        close(group, "stock", stock)
        for row in points:
            f = int(row["frame"])
            if tag == "film64":
                m, tiles = base_tiles[f]
            else:
                trials = [v for v in load(tag) if v["scene"] == scene and v["frame"] == f]
                (v,) = [v for v in trials if not v["errors"]]
                assert v["code"] == 0 and v["output"]["frames"] == 1
                clip = z.read(tag + "/" + v["name"])
                assert sha256(clip).hexdigest() == v["sha256"]
                m, tiles = metrics(decode(clip), reference[f], scene)
                close(row, "cold", sum(v["wall"] for v in trials))
                close(row, "failure", sum(v["wall"] for v in trials if v["errors"]))
                if v["events"]:
                    (e,) = v["events"]
                    (o,) = e["outputs"]
                    assert e["start"] == f - v["radius"] and o["frame"] == f
                    ts = e["path_seconds"]
                    assert len(ts) == 2 * v["radius"] + 1 and all(t > 0 for t in ts)
                    close(row, "path", mean(ts))
                    close(row, "fixed", v["wall"] - sum(ts) - o["total"])
                    close(row, "resolve", o["resolve"])
                    close(row, "post", o["total"] - o["resolve"])
                    close(row, "packet_bytes", 40 * 4 * 1920 * 1080 * len(ts))
            for key, x in m.items():
                if x is not None:
                    close(row, key, x)
            diff = tiles - base_tiles[f][1]
            close(row, "worst", float(diff.max()))
        for key in list(points[0])[3:]:
            if key not in ["x", "y"] and points[0][key]:
                close(group, key, mean(float(r[key]) for r in points))
        if tag in ["film64", "base64", "base8"]:
            continue
        a = {
            k: float(group[k])
            for k in ("path", "post", "resolve", "fixed", "psnr", "ssim", "cold", *regions)
        }
        cost = (
            a["fixed"]
            + 240 * (a["path"] + a["post"] + a["resolve"])
            + sum(float(r["failure"]) for r in points)
        )
        close(group, "seconds", cost)
        close(group, "speed", stock / cost)
        close(group, "cold_speed", float(groups["base64"]["cold"]) / a["cold"])
        gates = []
        for name, flag in [("film64", "film_ok"), ("base64", "single_ok")]:
            b = groups[name]
            ok = (
                a["psnr"] >= float(b["psnr"]) - 0.30
                and a["ssim"] >= float(b["ssim"]) - 0.003
                and all(a[k] <= float(b[k]) for k in regions)
            )
            gates.append(ok)
            assert group[flag] == str(ok)
        passed = all(gates) and stock / cost >= 5
        assert group["passed"] == str(passed)
        if passed:
            accepted.append(tag)
    print(scene, len(records), "measurements, qualified", accepted)
    return set(accepted)


def audit_raw():
    runs = [json.loads(line) for line in (here / "raw-runs.ndjson").read_text().splitlines()]
    rows = table(here / "raw.csv")
    assert len(rows) == 10
    with ZipFile(here / "raw.zip") as z, ZipFile(here / "evidence.zip") as source:
        for row in rows:
            scene, tag, i = row["scene"], row["tag"], int(row["frame"])

            def same(r):
                return r["scene"] == scene and r["tag"] == tag and r["frame"] == i

            (run,) = [r for r in runs if same(r) and "rgba" in r]
            (target,) = [r for r in load(tag) if same(r) and not r["errors"]]
            key = run["key"]
            image = Image.open(BytesIO(z.read(key + ".png"))).convert("RGBA")
            assert sha256(image.tobytes()).hexdigest() == run["rgba"]
            clip = z.read(key + ".mp4")
            assert sha256(clip).hexdigest() == run["video"]
            ref = np.asarray(Image.open(BytesIO(source.read(f"ref/{scene}-{i:03}.png"))).convert("RGB"))
            raw = metrics(np.asarray(image.convert("RGB")), ref, scene)[0]
            for k, x in raw.items():
                if x is not None:
                    close(row, k, x)
            after = decode(clip)
            enc = metrics(after, ref, scene)[0]
            close(row, "encoded", enc["psnr"])
            close(row, "encoded_ssim", enc["ssim"])
            old = decode(source.read(tag + "/" + target["name"]))
            assert str(np.array_equal(after, old)) == row["identical"]
            close(row, "rerun_rgb_mae", np.abs(after.astype("f") - old).mean(dtype="f8"))
    print("Raw diagnostic pairs verified")


def check_review(path):
    raw = sp.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            path,
        ]
    )
    (s,) = json.loads(raw)["streams"]
    assert (s["width"], s["height"], s["r_frame_rate"], int(s["nb_frames"])) == (1920, 1080, "24/1", 240)
    sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python -O, verification requires assertions")
    with ZipFile(here / "evidence.zip") as z:
        accepted = set.intersection(*(audit(scene, z) for scene in cases))
    print("All-scene qualifiers", sorted(accepted))
    if "--frames-only" not in sys.argv:
        audit_raw()
        for key in ("classroom", "ship"):
            check_review(here / f"{key}-gates.mp4")
        for line in (here / "SHA256SUMS").read_text().splitlines():
            digest, path = line.split("  ", 1)
            assert sha(here / path) == digest, path
        print("Reels and manifest verified")
