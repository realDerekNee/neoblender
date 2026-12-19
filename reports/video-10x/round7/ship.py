"""Evaluate decoded films and reference pairs independently from the renderer."""

import json
import sys
from hashlib import sha256
from io import BytesIO
import subprocess as sp
import numpy as np
from PIL import Image
from zipfile import ZipFile
from statistics import mean

from gate7 import here7 as p, table, save
from assess6 import luma, metrics, sha

q = p.parent / "round4"
r = p.parents[2] / ".experiment/r4"
stock = json.loads((q / "blind-audit.json").read_text())
pairs = {"main": [16, 59, 103, 146, 187, 229], "extra": [30, 76, 134, 201]}
labels = {a + b: k for k, ids in pairs.items() for a in ids for b in (0, 1)}
ids = sorted(labels)
roi = np.s_[306:614, 836:1764]
old = q / "sources/blind-64.mp4"
hashes = {int(v["frame"]): v["sha256_rgb"] for v in table(q / "blind-references.csv")}


def references(pack):
    data = {}
    with ZipFile(p / "ship-truth.zip", "w" if pack else "r") as z:
        for i in ids:
            file = f"{i:03}.png"
            if pack:
                folder = stock["ref_folders"].get(str(i))
                src = (r / "audit-stock" / folder if folder else r / "blind-ref256") / file
                raw = src.read_bytes()

            else:
                raw = z.read(file)
            img = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
            assert sha256(img.tobytes()).hexdigest() == hashes[i]
            if pack:
                data_png = BytesIO()
                Image.fromarray(img).save(data_png, "PNG")
                z.writestr(file, data_png.getvalue())
            data[i] = img
    return data


def decode(movie):
    info = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_frames,codec_name,pix_fmt:frame=key_frame",
                "-of",
                "json",
                movie,
            ]
        )
    )
    (s,) = info["streams"]
    assert (s["width"], s["height"], s["nb_frames"], s["r_frame_rate"], s["pix_fmt"], s["codec_name"]) == (
        1920,
        1080,
        "240",
        "24/1",
        "yuv420p",
        "h264",
    )
    assert [j for j, f in enumerate(info["frames"]) if f["key_frame"]] == list(range(0, 240, 20))
    hashes = set()
    with sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            movie,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=sp.PIPE,
    ) as proc:
        for _ in range(240):
            data = proc.stdout.read(1920 * 1080 * 3)
            hashes.add(sha256(data).digest())
            yield np.frombuffer(data, "u1").reshape(1080, 1920, 3)
        assert not proc.stdout.read(1)
    assert proc.returncode == 0 and len(hashes) == 240


def avg(x):
    return float(np.mean(x, dtype="f8"))


def motion(raw):
    # Use only reference-film brightness to define highlights in the frozen metal ROI.
    rows = []
    for i in range(1, len(raw) - 1):
        prior, central, later = raw[i - 1][0], raw[i][0], raw[i + 1][0]
        current = raw[i][1]
        diff = central - current
        prev = prior - raw[i - 1][1]
        foll = later - raw[i + 1][1]
        active = np.maximum(np.maximum(prior, central), later) >= 160
        velocity = 0.5 * (later - prior)
        delta = raw[i][1] - raw[i - 1][1]
        rows.append(
            dict(
                frame=i,
                highlights=int(active.sum()),
                prior=avg(abs(current - prior)[active]),
                same=avg(abs(diff)[active]),
                next=avg(abs(current - later)[active]),
                cross=avg((velocity * diff)[active]),
                power=avg((velocity**2)[active]),
                old_change=avg(abs(central - prior)[active]),
                new_change=avg(abs(delta)[active]),
                change_error=avg(abs(diff - prev)[active]),
                pulse=avg(abs(diff - 0.5 * (prev + foll))[active]),
                old_pulse=avg(abs(central - 0.5 * (prior + later))[active]),
                new_pulse=avg(abs(current - 0.5 * (raw[i - 1][1] + raw[i + 1][1]))[active]),
            )
        )
    return rows


def highlight_pairs(raw, ref):
    """Keep true highlight changes separate from apparent flicker in the decoded films."""
    rows = []
    for group, starts in pairs.items():
        for i in starts:
            a, b = [luma(ref[k][roi].astype("f")) for k in (i, i + 1)]
            active = np.maximum(a, b) >= 160
            assert np.any(active)
            for j, name in enumerate(("base", "new")):
                u, v = raw[i][j] - a, raw[i + 1][j] - b
                rows.append(
                    dict(
                        group=group,
                        first=i,
                        method=name,
                        count=int(active.sum()),
                        mae=avg((abs(u) + abs(v))[active]) * 0.5,
                        tmae=avg(abs(u - v)[active]),
                    )
                )
    return rows


def test(label, pack=False, verify=False):
    source = p / (label + ".mp4")
    info = json.loads((p / (label + "-video.json")).read_text())
    assert sha(source) == info["sha256"] and sha(old) == stock["sha256"]
    ref = references(pack)
    rows = []
    previous = {}
    sequence = []
    raw = []
    last = x0 = y0 = None
    frame_mae = []
    for i, (a, b) in enumerate(zip(decode(old), decode(source), strict=True)):
        x, y = luma(a.astype("f")), luma(b.astype("f"))
        raw.append((x[roi].copy(), y[roi].copy()))
        err = y - x
        frame_mae.append(avg(abs(err)))
        if i:
            sequence.append(
                dict(
                    frame=i,
                    delta=avg(abs(err - last)),
                    metal_delta=avg(abs(err[roi] - last[roi])),
                    mae=frame_mae[-1],
                    metal=avg(abs(err[roi])),
                    old=avg(abs(x - x0)),
                    new=avg(abs(y - y0)),
                )
            )
        last = err
        x0 = x
        y0 = y
        if i in ref:
            target = luma(ref[i].astype("f"))
            for name, pixels, value in [("base", a, x), ("new", b, y)]:
                errors = value - target
                rec = metrics(pixels, ref[i], "blind")[0]
                t = errors - previous[name] if i - 1 in pairs[labels[i]] else None
                rows.append(
                    dict(
                        method=name,
                        frame=i,
                        group=labels[i],
                        **rec,
                        tmae=avg(abs(t)) if t is not None else "",
                        metal_t=avg(abs(t[roi])) if t is not None else "",
                    )
                )
                previous[name] = errors
    assert len(sequence) == 239
    out = []
    for group in [*pairs, "gate"]:
        for method in ("base", "new"):
            subset = [
                v
                for v in rows
                if v["method"] == method
                and (v["frame"] in (16, 201) if group == "gate" else v["group"] == group)
            ]
            keys = ["psnr", "ssim", "metal", "mae"] + ([] if group == "gate" else ["tmae", "metal_t"])
            m = {k: mean(v[k] for v in subset if v[k] != "") for k in keys}
            if method == "base":
                base = m
            ok = m["psnr"] >= base["psnr"] - 0.3 and m["ssim"] >= base["ssim"] - 0.003
            ok = ok and (
                m["metal"] <= base["metal"] if group == "gate" else m["tmae"] <= 1.10 * base["tmae"]
            )
            print(group, method, *(round(x, 6) for x in m.values()), ok)
            out.append(dict(group=group, method=method, passed=ok, **m))
    mo = motion(raw)
    print(
        "speed",
        stock["success"] / info["wall"],
        stock["wall"] / info["wall"],
        "lag",
        sum(v["cross"] for v in mo) / sum(v["power"] for v in mo),
    )
    for name, records in [
        ("pairs", rows),
        ("quality", out),
        ("movement", sequence),
        ("highlights", mo),
        ("bright-pairs", highlight_pairs(raw, ref)),
    ]:
        file = p / (label + "-" + name + ".csv")
        if verify:
            expected = table(file)
            assert len(expected) == len(records)
            for a, b in zip(records, expected):
                for k, v in a.items():
                    if isinstance(v, (float, np.floating)):
                        assert abs(float(b[k]) - v) < 1e-6, (k, v, b[k])
                    else:
                        assert str(v) == b[k]
        else:
            save(file, records)


if __name__ == "__main__":
    test(sys.argv[1], "--pack" in sys.argv, "--verify" in sys.argv)
