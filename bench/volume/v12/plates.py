"""Scientific plates only: RGB24 crops and integer pixel replication.
Each tile is checked against the original decoded pixels in every phase.
"""

import hashlib, sys, shutil, json
from pathlib import Path
import numpy as np
from PIL import Image
from intervals import save
from run12 import folder, root, ticket, sha
from stages import win


def arrange(top, label, rect, rows, scale, run):
    x, y, w, h = rect
    cols = len(rows[0])
    assert all(len(r) == cols for r in rows)
    out = top / (label + ".png")
    cmd = [shutil.which("ffmpeg"), "-v", "error", "-n", "-filter_complex_threads", "1"]
    tracks = []
    records = []
    for j, row in enumerate(rows):
        for k, source in enumerate(row):
            cmd += ["-threads", "1", "-i", source]
            i = cols * j + k
            tracks.append(
                f"[{i}:v]format=rgb24,crop={w}:{h}:{x}:{y},scale={scale*w}:{scale*h}:flags=neighbor,format=rgb24[t{i}]"
            )
            records.append(
                dict(
                    plate=out.name,
                    row=j + 1,
                    column=k + 1,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    scale=scale,
                    path=source.relative_to(top),
                    sha256=sha(source),
                )
            )
        tracks.append("".join(f"[t{cols*j+k}]" for k in range(cols)) + f"hstack=inputs={cols}[row{j}]")
    if len(rows) > 1:
        tracks.append("".join(f"[row{j}]" for j in range(len(rows))) + f"vstack=inputs={len(rows)}[p]")
    cmd += [
        "-filter_complex",
        ";".join(tracks),
        "-map",
        "[p]" if len(rows) > 1 else "[row0]",
        "-frames:v",
        "1",
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        out,
    ]
    run(label, cmd, root / "log" / (label + ".plate"), root / "log" / (label + ".plate.err"), {}, limit=14)
    with Image.open(out) as im:
        pixels = np.asarray(im)
    assert pixels.shape == (len(rows) * h * scale, cols * w * scale, 3)
    for j, row in enumerate(rows):
        for k, path in enumerate(row):
            with Image.open(path) as im:
                original = np.asarray(im.convert("RGB"))[y : y + h, x : x + w]
            target = pixels[scale * j * h : scale * (j + 1) * h, scale * k * w : scale * (k + 1) * w]
            assert all(
                np.array_equal(target[a::scale, b::scale], original)
                for a in range(scale)
                for b in range(scale)
            )
    return records


def plates(run, top=folder):
    records = []
    for f in (16, 36):
        src = top / "references" / f"F{f}.png"
        if not src.exists():
            shutil.copyfile(top.parent / f"NeoBlender-Volume-R10/1080p/perfume/2048/{f}.png", src)

        def path(m, k):
            return top / "images" / f"f{f}-0-{m}-{k}.png"

        rows = [
            [src, *[path(m, k) for k in ("raw", "oidn", "final")]] for m in ("fixed", "no-prior", "adaptive")
        ]
        if f == 16:
            for zone, r, s in [
                ("glints", win["glint"], 5),
                ("base", win["lower"], 2),
                ("left", win["left"], 2),
            ]:
                records += arrange(top, f"F{f}-{zone}-{s}00", r, rows, s, run)
        else:
            records += arrange(top, "F36-body-200", win["body"], rows, 2, run)
        records += arrange(
            top,
            f"F{f}-bottle",
            win["bottle"],
            [[src, path("fixed", "final"), path("adaptive", "final")]],
            1,
            run,
        )
    save(top / "proof/tiles.csv", records)


if __name__ == "__main__":
    with ticket("plates", 75) as r:
        plates(r)
