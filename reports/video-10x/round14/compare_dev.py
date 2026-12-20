"""Development diagnostics only. Choose R5 truth and base as soon as available."""

import sys
from io import BytesIO
from zipfile import ZipFile
from statistics import mean
import subprocess as sp
from PIL import Image
import numpy as np
from score14 import p, r, g, q, read, keys

t = p.parent / "round12"
u = p.parent / "round13"


def unpack(file, i):
    data = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(i / 24),
            "-i",
            file,
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(data, "u1").reshape(1080, 1920, 3)


def ground(k, i):
    name = f"{i:03}.png"
    path = r / (k + "-ref256") / name
    if path.is_file():
        return "r5", np.asarray(Image.open(path).convert("RGB"))
    folder = u if k == "cloister" else t
    with ZipFile(folder / f"{k}-truth-{g.ids.index(i) // 5}.zip") as blob:
        return "archive", np.asarray(Image.open(BytesIO(blob.read(name))).convert("RGB"))


def trial(name, k, strict):
    meta = read(name + "-tests")
    output = []
    base = p / f"{k}-64.mp4"
    if not base.is_file():
        base = t / base.name
    for job in meta["cases"]:
        if job["k"] != k:
            continue
        anchor = job["first"]
        file = r / (name + "-tests") / f"{k}-{anchor}" / "group.mp4"
        assert q.sha(file) == job["sha"]
        prev0 = prev1 = None
        for i in g.ids:
            if not anchor <= i < anchor + 20:
                continue
            source, tgt = ground(k, i)
            if strict:
                assert source == "r5" and base.parent == p
            a = unpack(base, i)
            b = unpack(file, i - anchor)
            yt = g.assess6.luma(tgt.astype("f"))
            ya, yb = [g.assess6.luma(x.astype("f")) for x in (a, b)]
            e0, e1 = ya - yt, yb - yt
            v0, v1 = [g.assess6.metrics(x, tgt, k)[0] for x in (a, b)]
            edges = (
                np.maximum(
                    abs(np.diff(yt, axis=1, prepend=yt[:, :1])), abs(np.diff(yt, axis=0, prepend=yt[:1, :]))
                )
                > 12
            )
            from scipy.ndimage import maximum_filter

            edges = maximum_filter(edges, size=3)
            dy = e1**2 - e0**2
            diff = abs(e1) - abs(e0)
            output.append(
                dict(
                    scene=k,
                    first=anchor,
                    frame=i,
                    truth=source,
                    base=base.parent.name,
                    spp=job["total"] / (20 * 1920 * 1080),
                    seconds=job["wall"],
                    psnr_base=v0["psnr"],
                    psnr_new=v1["psnr"],
                    dpsnr=v1["psnr"] - v0["psnr"],
                    dssim=v1["ssim"] - v0["ssim"],
                    roi=float(diff[g.box].mean()),
                    edge=float(dy[edges].sum() / dy.size),
                    flat=float(dy[~edges].sum() / dy.size),
                    mae_edge=float(diff[edges].mean()),
                    mae_flat=float(diff[~edges].mean()),
                    tmae=g.avg(abs(e1 - prev1)) / g.avg(abs(e0 - prev0))
                    if i - 1 in g.ids and i > anchor
                    else "",
                )
            )
            prev0, prev1 = e0, e1
    if output:
        fields = ("seconds", "spp", "dpsnr", "dssim", "roi", "tmae", "edge", "flat", "mae_edge", "mae_flat")
        print(
            k,
            len(output),
            base.parent.name,
            "truth",
            set(j["truth"] for j in output),
            {a: round(mean([j[a] for j in output if j[a] != ""] or [0]), 5) for a in fields},
            flush=True,
        )
    return output


if __name__ == "__main__":
    for name in (a for a in sys.argv[1:] if not a.startswith("--")):
        results = [row for k in keys for row in trial(name, k, "--r5" in sys.argv)]
        g.save((p if "--r5" in sys.argv else r) / (name + "-dev.csv"), results)
