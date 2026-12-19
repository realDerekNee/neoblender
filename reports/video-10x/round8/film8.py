"""Check matching H.264 deliveries on the original main and holdout pairs."""

import json
from hashlib import sha256
from io import BytesIO
import sys
from statistics import mean
from zipfile import ZipFile
import numpy as np
from PIL import Image
from gate8 import p, r, assess6, table, save
import ship
import motion7


def ship_score(tag, verify):
    ref = ship.references(False)
    ship.p = motion7.p = p
    ship.references = lambda _: ref
    ship.test(tag, verify=verify)
    result = motion7.summarize(tag)
    store(verify, tag + "-motion", [result])


def store(verify, key, rows):
    f = p / (key + ".csv")
    if not verify:
        save(f, rows)
    else:
        for a, b in zip(rows, table(f), strict=True):
            for k, v in a.items():
                assert str(v) == b[k] or abs(v - float(b[k])) < 1e-6


def classroom_truth(pack):
    checks = {
        int(item["frame"]): item["sha256"]
        for item in table(p.parent / "production/references.csv")
        if item["scene"] == "classroom"
    }
    other = {}
    for item in map(json.loads, (p / "reference.jsonl").read_text().splitlines()):
        if item["ok"]:
            for file, digest in item["hashes"].items():
                i = int(file.split(".")[0])
                assert i not in checks
                checks[i] = digest
                other[i] = r / item["name"] / file
    assert sorted(checks) == ship.ids
    data = {}
    with ZipFile(p / "classroom-truth.zip", "w" if pack else "r") as archive:
        for i in ship.ids:
            name = f"{i:03}.png"
            payload = (
                other.get(i, r.parent / "r2/classroom-ref256" / name).read_bytes()
                if pack
                else archive.read(name)
            )
            assert sha256(payload).hexdigest() == checks[i]
            if pack:
                archive.writestr(name, payload)
            data[i] = np.asarray(Image.open(BytesIO(payload)).convert("RGB"))
    return data


def classroom(tag, verify):
    base = assess6.stock_file["classroom"]
    stock = assess6.stock_time["classroom"]
    candidate = p / (tag + ".mp4")
    info = json.loads((p / (tag + "-video.json")).read_text())
    assert assess6.sha(base) == stock["sha256"] and assess6.sha(candidate) == info["sha256"]
    ref = classroom_truth(False)
    rows = []
    motion = []
    last = None
    prev = {}
    for i, (a, b) in enumerate(zip(ship.decode(base), ship.decode(candidate), strict=True)):
        x, y = (assess6.luma(img.astype("f")) for img in (a, b))
        error = y - x
        if i:
            change = abs(error - last)
            motion.append(
                dict(
                    frame=i,
                    delta=ship.avg(change),
                    front=ship.avg(change[640:]),
                    window=ship.avg(change[:640, 1488:]),
                )
            )
        last = error
        if i in ref:
            for name, rgb, value in (("base", a, x), ("new", b, y)):
                group = ship.labels[i]
                e = value - assess6.luma(ref[i].astype("f"))
                d = abs(e - prev[name]) if i - 1 in ship.pairs[group] else None
                m = assess6.metrics(rgb, ref[i], "classroom")[0]
                rows.append(
                    dict(
                        group=group,
                        method=name,
                        frame=i,
                        **m,
                        tmae=ship.avg(d) if d is not None else "",
                        front_t=ship.avg(d[640:]) if d is not None else "",
                        window_t=ship.avg(d[:640, 1488:]) if d is not None else "",
                    )
                )
                prev[name] = e
    summary = []
    for group in ("main", "extra", "gate"):
        for method in ("base", "new"):
            keep = [
                x
                for x in rows
                if x["method"] == method
                and (x["frame"] in (16, 103, 229) if group == "gate" else x["group"] == group)
            ]
            fields = ["psnr", "ssim", "mae", "front", "window"] + (
                [] if group == "gate" else ["tmae", "front_t", "window_t"]
            )
            values = {k: mean(row[k] for row in keep if row[k] != "") for k in fields}
            if method == "base":
                target = values
            ok = values["psnr"] >= target["psnr"] - 0.30 and values["ssim"] >= target["ssim"] - 0.003
            ok = ok and (
                all(values[k] <= target[k] for k in ("front", "window"))
                if group == "gate"
                else values["tmae"] <= target["tmae"] * 1.10
            )
            summary.append(dict(group=group, method=method, passed=ok, **values))
            print(group, method, ok, *(round(v, 6) for v in values.values()))
    for name, data in (("quality", summary), ("movement", motion), ("pairs", rows)):
        store(verify, tag + "-" + name, data)
    print("speed", float(stock["success"]) / info["wall"], float(stock["wall"]) / info["wall"])


if __name__ == "__main__":
    tag = sys.argv[1]
    if tag == "--pack":
        classroom_truth(True)
    else:
        label = json.loads((p / (tag + "-video.json")).read_text())["scene"]
        (ship_score if label == "blind" else classroom)(tag, "--verify" in sys.argv)
