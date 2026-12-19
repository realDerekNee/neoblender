"""Evaluate archived or local exports after rendering. No render process imports this file."""

import csv
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
from statistics import mean
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image

from capture6 import here, tmp, cases, sha

previous = here.parent / "round5"
sys.path.insert(0, str(previous))
from verify5 import take, decode, luma, metrics, table, check_review  # noqa: E402

pixels = 1920 * 1080
stock_time = {
    "classroom": next(r for r in table(here.parent / "round3/stock.csv") if r["scene"] == "classroom"),
    "blind": json.loads((here.parent / "round4/blind-audit.json").read_text()),
}
stock_file = {
    "classroom": here.parent / "production/sources/classroom-fine64.mp4",
    "blind": here.parent / "round4/sources/blind-64.mp4",
}
old_raw = [json.loads(line) for line in (previous / "raw-runs.ndjson").read_text().splitlines()]


def load(tag):
    return [json.loads(line) for line in (here / f"{tag}.jsonl").read_text().splitlines()]


def trial(tag, scene, i):
    runs = [r for r in load(tag) if r["scene"] == scene and r["frame"] == i]
    (r,) = [r for r in runs if not r["errors"]]
    return r, runs


def photo(payload):
    return np.asarray(Image.open(BytesIO(payload)).convert("RGB"))


def read(tag, scene, i, archive=False):
    if tag == "film64":
        return take(stock_file[scene], i), None
    if tag == "truth":
        with ZipFile(previous / "evidence.zip") as src:
            data = src.read(f"ref/{scene}-{i:03}.png")
        rgb = photo(data)
        if scene == "classroom":
            rows = table(here.parent / "production/references.csv")
            images = {int(r["frame"]): r["sha256"] for r in rows if r["scene"] == scene}
            assert sha256(data).hexdigest() == images[i]
        else:
            rows = table(here.parent / "round4/blind-references.csv")
            images = {int(r["frame"]): r["sha256_rgb"] for r in rows}
            assert sha256(rgb.tobytes()).hexdigest() == images[i]
        return rgb, None
    if tag in ("base64", "hold17"):
        (r,) = [v for v in load_old(tag) if v["frame"] == i and v["scene"] == scene and not v["errors"]]
        with ZipFile(previous / "evidence.zip") as src:
            vid = src.read(tag + "/" + r["name"])
        assert sha256(vid).hexdigest() == r["sha256"]
        (item,) = [
            r
            for r in old_raw
            if r["tag"] == tag and r["scene"] == scene and r["frame"] == i and r.get("rgba")
        ]
        with ZipFile(previous / "raw.zip") as src:
            image = Image.open(BytesIO(src.read(item["key"] + ".png"))).convert("RGBA")
            assert sha256(image.tobytes()).hexdigest() == item["rgba"]
        return decode(vid), np.asarray(image.convert("RGB"))
    r, _ = trial(tag, scene, i)
    file = tmp / tag / r["name"]
    raw = None
    if archive:
        with ZipFile(here / "exports.zip") as z:
            vid = z.read(tag + "/" + r["name"])
            key = tag + "/" + file.stem + ".png"
            if tag in z.read("raw.txt").decode().splitlines():
                raw = Image.open(BytesIO(z.read(key))).convert("RGBA").tobytes()
    else:
        vid = file.read_bytes()
        raw = file.with_suffix(".rgba").read_bytes()
    assert sha256(vid).hexdigest() == r["sha256"]
    if raw is not None:
        assert sha256(raw).hexdigest() == r["rgba"]
        raw = np.frombuffer(raw, dtype="uint8").reshape(1080, 1920, 4)[:, :, :3]
    return decode(vid), raw


def costs(tag, scene, i):
    r, runs = trial(tag, scene, i)
    (e,) = r["events"]
    (o,) = e["outputs"]
    paths = e["path_seconds"]
    vis = e["visibility_seconds"]
    assert r["code"] == 0 and r["output"]["frames"] == 1
    assert e["radius"] == r["radius"] and e["start"] == i - r["radius"] and o["frame"] == i
    assert len(paths) == len(vis) == 2 * r["radius"] + 1 and not e["motion"]
    assert all(0 <= a < b for a, b in zip(vis, paths))
    bins = e.get("bins")
    if bins:
        assert len(bins) == len(vis)
        for a, b, c, n in bins:
            assert 4 * pixels <= a + b + c <= 8 * pixels
            # Each classified quadrant contributes its main layer once
            # and may contribute one complement. n is actual full paths.
            scales = {"dense": (4, 8), "lean": (2, 3), "light6": (2, 3)}.get(r["variant"], (2, 4))
            assert n == (r["spp"] // 4) * (a + scales[0] * b + scales[1] * c)
        spp = mean(b[-1] / pixels for b in bins)
        split = mean(sum(b[:3]) / (4 * pixels) - 1 for b in bins)
    else:
        spp = r["spp"]
        split = None
    return dict(
        cold=sum(a["wall"] for a in runs),
        failed=sum(a["wall"] for a in runs if a["errors"]),
        spp=spp,
        split=split,
        geometry=mean(vis),
        path=mean(paths),
        min_path=min(paths),
        max_path=max(paths),
        resolve=o["resolve"],
        post=o["total"] - o["resolve"],
        fixed=r["wall"] - sum(paths) - o["total"],
        ring=e["packet_bytes"],
    )


def values(img, truth, scene):
    m, t = metrics(img, truth, scene)
    y = abs(luma(img.astype("f")) - luma(truth.astype("f")))
    if scene == "classroom":
        m["inset"] = float(y[844:1070, 1312:1920].mean(dtype="f8"))
    else:
        m["inset"] = m["hotspot"]
    return m, t


def evaluate(tags, archive=False):
    for tag in tags:
        rows = load(tag)
        assert all(r["tag"] == tag for r in rows)
        expected = {(scene, i) for scene in cases for i in cases[scene]}
        assert {(r["scene"], r["frame"]) for r in rows} == expected
        assert (
            len({(r["program"], r["spp"], r["radius"], r["variant"]) for r in rows if not r["errors"]}) == 1
        )
    records, summary = [], []
    for scene, ids in cases.items():
        assert sha(stock_file[scene]) == stock_time[scene]["sha256"]
        base = float(stock_time[scene]["success"])
        truth = {i: read("truth", scene, i)[0] for i in ids}
        previous_tiles = {}
        for tag in ["film64", "base64", "hold17", *tags]:
            rows = []
            for i in ids:
                color, raw = read(tag, scene, i, archive)
                m, tiles = values(color, truth[i], scene)
                if tag == "film64":
                    previous_tiles[i] = tiles
                worst = tiles - previous_tiles[i]
                y, x = np.unravel_index(np.argmax(worst), worst.shape)
                row = dict(scene=scene, tag=tag, frame=i, **m, worst=float(worst.max()), x=40 * x, y=40 * y)
                if raw is not None:
                    for k, v in values(raw, truth[i], scene)[0].items():
                        row["raw_" + k] = v
                if tag in tags:
                    row.update(costs(tag, scene, i))
                elif tag == "base64":
                    row["cold"] = sum(
                        v["wall"] for v in load_old(tag) if v["scene"] == scene and v["frame"] == i
                    )
                rows.append(row)
            records.extend(rows)
            a = dict(scene=scene, tag=tag)
            for k in list(rows[0])[3:]:
                if k not in ("x", "y") and all(v.get(k) is not None for v in rows):
                    a[k] = mean(v[k] for v in rows)
            if tag == "film64":
                film = a
            if tag == "base64":
                single = a
            if tag in tags:
                fixed = a["fixed"] + sum(r["failed"] for r in rows)
                common = fixed + 240 * (a["resolve"] + a["post"])
                secs = common + 240 * a["path"]
                a.update(
                    stock=base,
                    seconds=secs,
                    speed=base / secs,
                    cold_speed=single["cold"] / a["cold"],
                    slow=base / (common + 240 * a["max_path"]),
                    fast=base / (common + 240 * a["min_path"]),
                )
                regions = ["front", "window"] if scene == "classroom" else ["metal"]

                def equal(b):
                    return (
                        a["psnr"] >= b["psnr"] - 0.30
                        and a["ssim"] >= b["ssim"] - 0.003
                        and all(a[k] <= b[k] for k in regions)
                    )

                a.update(
                    film_ok=equal(film),
                    single_ok=equal(single),
                    passed=equal(film) and equal(single) and a["speed"] >= 5,
                )
            summary.append(a)
            print(
                scene,
                tag,
                *(
                    round(a[k], 4)
                    for k in (
                        "psnr",
                        "ssim",
                        "front",
                        "window",
                        "metal",
                        "inset",
                        "raw_psnr",
                        "spp",
                        "speed",
                        "cold_speed",
                    )
                    if k in a
                ),
                a.get("passed", ""),
                flush=True,
            )
    print("qualifiers", [k for k in tags if all(a["passed"] for a in summary if a["tag"] == k)])
    return records, summary


def load_old(tag):
    return [json.loads(line) for line in (previous / f"{tag}.jsonl").read_text().splitlines()]


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def verify():
    tags = [r["tag"] for r in table(here / "summary.csv") if r["scene"] == "classroom" and r["speed"]]
    assert set(tags) == {f.stem for f in here.glob("*.jsonl")}
    with ZipFile(here / "exports.zip") as z:
        raw_tags = z.read("raw.txt").decode().splitlines()
        assert raw_tags and set(raw_tags).issubset(tags)
        assert len(z.namelist()) == 1 + (len(tags) + len(raw_tags)) * sum(map(len, cases.values()))
    records, summary = evaluate(tags, True)
    for results, file in [(records, "frames.csv"), (summary, "summary.csv")]:
        saved = table(here / file)
        assert len(saved) == len(results)
        for row, expected in zip(results, saved):
            for k, value in row.items():
                if value is None:
                    continue
                if isinstance(value, (bool, str)):
                    assert str(value) == expected[k]
                else:
                    assert isclose(float(expected[k]), value, abs_tol=1.0e-6), (k, expected[k], value)
    for which in ["classroom", "ship"]:
        check_review(here / (which + ".mp4"))
    for line in (here / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha(here / name) == digest, name
    print("Verified", len(records), "records and both freeze-frame reels")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["--verify"]:
        verify()
    else:
        tags = sys.argv[1:]
        assert tags and len(set(tags)) == len(tags)
        frames, groups = evaluate(tags)
        save(here / "frames.csv", frames)
        save(here / "summary.csv", groups)
