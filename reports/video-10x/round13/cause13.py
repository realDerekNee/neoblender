"""Cross the target frame with its other 19 prediction/bit-allocation inputs. No GPU."""

import numpy as np
import subprocess as sp
import hashlib
from PIL import Image
from job13 import p, t, r, v, b
from codec_check import convert
from statistics import mean
from csv import DictReader, DictWriter
import sys
import shutil

points = (16, 103, 229)


def roi(rgb):
    x = rgb[270:810, 480:1440].astype("f")
    return 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]


def diff(a, c):
    d = np.abs(c.astype("i2") - a.astype("i2"))
    return dict(count=int(np.any(d, axis=2).sum()), worst=int(d.max()), mean=float(d.mean()))


def take(path, i):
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
            f"select=eq(n\\,{i})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(raw, "u1").reshape(1080, 1920, 3)


def run(f, i):
    first = i // 20 * 20
    j = i - first
    target = roi(np.asarray(Image.open(v / "cone-ref256" / f"{i:03}.png").convert("RGB")))

    def mae(x):
        return float(np.abs(roi(x) - target).mean(dtype="f8"))

    src = []
    historical = []
    for packet, tag, slot in [(1, "cone-64", "native"), (4, "cone", "candidate")]:
        folder = r / "replay" / str(first) / str(packet)
        job = b.read(folder / "jobs.json")["jobs"][-1]
        src.append([(folder / job["source"], n) for n in range(20)])
        historical.append(b.read(t / (tag + ".json"))[slot]["groups"][first // 20])
    originals = [b.pixels(x[j]) for x in src]
    rgba = [np.frombuffer(x, "u1").reshape(1080, 1920, 4) for x in originals]
    for p0, x in enumerate(rgba):
        assert np.all(x[:, :, 3] == 255)
        Image.fromarray(x).save(p / f"cone-F{i:03}-{p0}.png")
    raw = [x[:, :, :3] for x in rgba]
    yuv = [convert(x, False) for x in originals]
    a, c = map(mae, raw)
    y, z = map(mae, yuv)
    outputs = {}
    records = {}
    expected = [take(t / (name + ".mp4"), i) for name in ["cone-64", "cone"]]
    for actor, context in [(0, 0), (1, 1), (0, 1), (1, 0)]:
        name = f"{actor}{context}"
        out = f / name
        out.mkdir()
        batch = [src[actor if n == j else context][n] for n in range(20)]
        record = b.encode(out, first, batch)
        record["matching_sources"] = sum(
            row["sha"] == historical[actor if n == j else context]["frames"][n]["sha"]
            for n, row in enumerate(record["frames"])
        )
        media = out / "group.mp4"
        outputs[name] = take(media, j)
        if actor == context:
            record["exact_group"] = record["sha"] == historical[actor]["sha"]
            record["exact_target"] = np.array_equal(outputs[name], expected[actor])
        else:
            shutil.copyfile(media, p / f"cone-F{i:03}-{name}.mp4")
        records[name] = record
    h = {k: mae(x) for k, x in outputs.items()}
    d0 = c - a
    d1 = z - y
    direct = ((h["10"] - h["00"]) + (h["11"] - h["01"])) * 0.5
    indirect = ((h["01"] - h["00"]) + (h["11"] - h["10"])) * 0.5
    ledger = dict(
        frame=i,
        raw_base=a,
        raw_old=c,
        yuv_base=y,
        yuv_old=z,
        **{"gop_" + k: v0 for k, v0 in h.items()},
        render=d0,
        conversion=d1 - d0,
        own_codec=direct - d1,
        neighbors=indirect,
        delivered=h["11"] - h["00"],
        original=mae(expected[1]) - mae(expected[0]),
    )
    details = dict(
        groups=records, raw=diff(*raw), yuv=diff(*yuv), encoded=diff(outputs["00"], outputs["11"])
    )
    print(i, ledger, details["raw"], [x.get("exact_group") for x in records.values()], flush=True)
    return ledger, details


def check():
    evidence = b.read(p / "cone-codec.json")
    table = list(DictReader((p / "cone-causality.csv").open()))
    assert len(table) == 4
    original = {
        (int(x["frame"]), x["method"]): float(x["roi"]) for x in DictReader((t / "cone-frames.csv").open())
    }
    from io import BytesIO
    from zipfile import ZipFile

    for row, i in zip(table[:3], points, strict=True):
        groups = evidence[str(i)]["groups"]
        assert all(x["matching_sources"] == 20 for x in groups.values())
        assert all(groups[x]["exact_group"] and groups[x]["exact_target"] for x in ("00", "11"))
        idx = i % 20
        with ZipFile(
            t
            / f"cone-truth-{(16, 17, 30, 31, 59, 60, 76, 77, 103, 104, 134, 135, 146, 147, 187, 188, 201, 202, 229, 230).index(i) // 5}.zip"
        ) as arc:
            target = roi(np.asarray(Image.open(BytesIO(arc.read(f"{i:03}.png"))).convert("RGB")))

        def equal(key, x):
            assert abs(float(row[key]) - x) < 1e-9, (i, key, x, row[key])

        for code in ["00", "11", "01", "10"]:
            frames = groups[code]["frames"]
            for n, item in enumerate(frames):
                actor = int(code[0 if n == idx else 1])
                tag, slot = [("cone-64", "native"), ("cone", "candidate")][actor]
                group = b.read(t / (tag + ".json"))[slot]["groups"][i // 20]
                assert item["sha"] == group["frames"][n]["sha"]
            if code[0] == code[1]:
                actor = int(code[0])
                rgb = np.asarray(Image.open(p / f"cone-F{i:03}-{actor}.png").convert("RGBA"))
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == frames[idx]["sha"]
                assert groups[code]["sha"] == group["sha"]
                equal("raw_" + ["base", "old"][actor], float(abs(roi(rgb) - target).mean(dtype="f8")))
                equal(
                    "yuv_" + ["base", "old"][actor],
                    float(abs(roi(convert(rgb.tobytes(), False)) - target).mean(dtype="f8")),
                )
                equal("gop_" + code, original[i, ["base", "new"][actor]])
            else:
                media = p / f"cone-F{i:03}-{code}.mp4"
                assert b.digest(media) == groups[code]["sha"]
                equal("gop_" + code, float(abs(roi(take(media, idx)) - target).mean(dtype="f8")))
        h = {x: float(row["gop_" + x]) for x in groups}
        equal("render", float(row["raw_old"]) - float(row["raw_base"]))
        equal("conversion", float(row["yuv_old"]) - float(row["yuv_base"]) - float(row["render"]))
        equal("neighbors", ((h["01"] - h["00"]) + (h["11"] - h["10"])) * 0.5)
        equal("delivered", sum(float(row[x]) for x in ["render", "conversion", "own_codec", "neighbors"]))
        equal("delivered", h["11"] - h["00"])
        equal("original", float(row["delivered"]))
    for key in table[0]:
        if key != "frame":
            assert abs(mean(float(x[key]) for x in table[:3]) - float(table[-1][key])) < 1e-10
    print("All six GOPs and factorial contributions verified.", flush=True)


if __name__ == "__main__":
    if "--verify" not in sys.argv:
        data = {}
        rows = []
        for i in points:
            folder = r / "counterfactual" / str(i)
            folder.mkdir(parents=True)
            row, data[str(i)] = run(folder, i)
            rows.append(row)
        b.save(p / "cone-codec.json", data)
        rows.append(dict(frame="mean", **{k: mean(x[k] for x in rows) for k in rows[0] if k != "frame"}))
        with (p / "cone-causality.csv").open("w") as f:
            wr = DictWriter(f, list(rows[0].keys()), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
    check()
