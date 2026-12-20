"""Score live 20-frame pilots, then seal and recheck their archives once R8 controls exist."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from offline15 import docs, work, g, q, score, read, unpack, detail, references, delivery
from stages14 import rgb


def read_frame(k, i, raw):
    tag = k + "-64"
    if not (docs / (tag + ".json")).exists():
        return
    base = read(tag)
    if not raw:
        frame = unpack(docs / (tag + ".mp4"), i)
        saved = q.table(docs / (tag + "-observed.csv"))
        assert (
            next(a["decoded_sha"] for a in saved if int(a["frame"]) == i)
            == sha256(frame.tobytes()).hexdigest()
        )
        return frame
    name = f"{tag}/{i:03}.png"
    file = docs / f"{k}-inputs.zip"
    if file.exists():
        with ZipFile(file) as z:
            pixels = z.read(name)
    else:
        pixels = (work / name).read_bytes()
    return rgb(pixels, base["groups"][i // 20]["frames"][i % 20]["sha"])


def check(data, case, seal):
    group = json.loads(data["receipt.json"])
    assert group["jobs"] == json.loads(data["jobs.json"])
    parts = group["jobs"]
    row = parts[-1]
    for a in parts:
        assert a["counters"] == score.counts13.parse(data[a["file"]].decode(errors="replace").splitlines())
    observed = score.counts13.check(row["counters"], row["result"])
    assert observed == row["verified"] and observed["matched"] and row["finished"] == 20
    assert all(x["finished"] == 0 for x in parts[:-1])
    values = seal["still" if row["surface_history"] else "moving"]
    assert all(int(s) in values for c in row["counters"] if c["kind"] == "observed" for s in c["hist"])
    movie = data["group.mp4"]
    assert sha256(movie).hexdigest() == group["group"]["sha"]
    frames = group["group"]["frames"]
    assert [x["frame"] for x in frames] == list(range(row["first"], row["first"] + 20))
    if case:
        assert case["sha"] == group["group"]["sha"] and case["paths"] == observed["total"]
    pixels = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-xerror", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        input=movie,
    )
    return (
        np.frombuffer(pixels, "u1").reshape(20, 1080, 1920, 3),
        frames,
        observed["total"] / (score.area * 20),
    )


def inputs(k, name, pairs, complete, verify, seal):
    path = docs / f"{name}-{k}-tests.zip"
    root = work / (name + "-tests")
    if complete and not path.exists():
        assert not verify
        pending = path.with_suffix(".zip.partial")
        with ZipFile(pending, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for group in pairs:
                for f in sorted((root / group).iterdir()):
                    assert f.suffix in (".json", ".png", ".log", ".mp4")
                    z.write(f, str(f.relative_to(root)))
        pending.rename(path)
    for group in pairs:
        if path.exists():
            with ZipFile(path) as z:
                data = {Path(f).name: z.read(f) for f in z.namelist() if f.startswith(group + "/")}
        else:
            data = {f.name: f.read_bytes() for f in (root / group).iterdir() if f.suffix != ".rgba"}
        frames, raw, spp = check(data, pairs[group], seal)
        for j, row in enumerate(raw):
            i = row["frame"]
            if i not in g.ids:
                continue
            yield i, False, frames[j], spp
            file = f"{i:03}.png"
            if file in data:
                yield i, True, rgb(data[file], row["sha"]), spp


def pilot(name, k, verify):
    seal = read(name + "-build")
    finished = (docs / (name + "-tests.json")).is_file()
    if finished:
        plan = read(name + "-tests")
        for ticket in plan["locks"]:
            score.lock(ticket)
        assert seal["exe"] == plan["exe"]
        pairs = {f"{k}-{c['first']}": c for c in plan["cases"] if c["key"] == k}
    else:
        assert not verify
        pairs = {f.parent.name: None for f in (work / (name + "-tests")).glob(k + "-*/receipt.json")}
    if not pairs:
        return
    truth_ready = (docs / (k + "-references.csv")).exists()
    truth = references(k, True) if truth_ready else {}
    baseline_ready = (docs / (k + "-64-observed.csv")).exists()
    if baseline_ready:
        delivery(k, k + "-64")
    if verify:
        assert truth_ready and baseline_ready
    result, crops = [], []
    for i, raw, im, spp in inputs(k, name, pairs, finished, verify, seal):
        target = truth.get(i)
        if target is None:
            f = work / f"{k}-ref256/{i:03}.png"
            if not f.exists():
                continue
            target = np.asarray(Image.open(f).convert("RGB"))
        base = read_frame(k, i, raw) if baseline_ready else None
        y = g.assess6.luma(target.astype("f"))
        info = dict(frame=i, stage="source" if raw else "decoded", spp=spp)
        for arm, img in (("base", base), ("new", im)):
            if img is None:
                continue
            metrics = g.assess6.metrics(img, target, k)[0]
            result.append(
                dict(
                    **info,
                    arm=arm,
                    psnr=metrics["psnr"],
                    ssim=metrics["ssim"],
                    center=g.avg(abs(g.assess6.luma(img.astype("f"))[g.box] - y[g.box])),
                )
            )
            for d in detail(k, i, target, img):
                crops.append(dict(**info, arm=arm, **d))
                print(
                    k,
                    i,
                    info["stage"],
                    d["region"],
                    arm,
                    "edge",
                    round(d["edge_mae"], 6),
                    "MAE",
                    round(d["mae"], 6),
                    "gradient",
                    round(d["gradient"], 6),
                )
    if result and baseline_ready:
        for raw in ("source", "decoded"):
            rows = [x for x in result if x["stage"] == raw]
            if not rows:
                continue

            def delta(a, b, f):
                return b[f] - a[f]

            paired = list(zip(rows[::2], rows[1::2], strict=True))
            assert all(
                a["arm"] == "base" and b["arm"] == "new" and a["frame"] == b["frame"] for a, b in paired
            )
            roi = [delta(a, b, "center") for a, b in paired if a["frame"] in (16, 103, 229)]
            print(
                name,
                k,
                raw,
                len(paired),
                "dB change",
                round(mean(delta(a, b, "psnr") for a, b in paired), 6),
                "central change",
                round(mean(roi), 6) if roi else "n/a",
            )
    if finished and truth_ready and baseline_ready:
        assert result
        for tag, rows in (("frames", result), ("details", crops)):
            if rows:
                g.store(f"{name}-{k}-{tag}.csv", sorted(rows, key=lambda x: (x["frame"], x["stage"])), verify)


if __name__ == "__main__":
    cases = [k for k in sys.argv[2:] if k in score.keys] or score.keys
    for k in cases:
        pilot(sys.argv[1], k, "--verify" in sys.argv)
