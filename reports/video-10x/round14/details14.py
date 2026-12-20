"""One common time index. Compare matching reference, encoder input and H.264 output."""

import sys
import json
from hashlib import sha256
from zipfile import ZipFile
from PIL import Image, ImageDraw
import numpy as np
from review14 import scenes, label, ink, teal, gold, white, muted, X, maximum, box, luma
from compare_dev import unpack
from score14 import keys, p, r, g, q, references, read
from stages14 import rgb


def inputs(k):
    if (p / (k + "-inputs.zip")).is_file():
        group = read(k)["groups"][10]
        with ZipFile(p / (k + "-inputs.zip")) as z:
            data = z.read(k + "/201.png")
        test = unpack(p / (k + ".mp4"), 201)
    else:
        group = json.loads((r / k / "200/receipt.json").read_text())["group"]
        data = (r / k / "201.png").read_bytes()
        stream = r / k / "200/group.mp4"
        assert q.sha(stream) == group["sha"]
        test = unpack(stream, 1)
        if (p / (k + ".json")).is_file():
            assert group == read(k)["groups"][10]
            assert np.array_equal(test, unpack(p / (k + ".mp4"), 201))
    frame = group["frames"][1]
    assert frame["frame"] == 201
    return references(k, True)[201], rgb(data, frame["sha"]), test


def run(verify):
    view = Image.new("RGB", (1920, 1456), ink)
    d = ImageDraw.Draw(view)
    label(d, (24, 40), "NEOBLENDER   /   R14     F201", 25, teal, bold=True, mono=True)
    label(d, (560, 40), "同一帧的局部细节    /    采样、降噪与视频编码", 28, white, bold=True)
    label(d, (1896, 40), "R6     200%", 25, teal, mono=True, bold=True, right=True)
    d.line((24, 75, 1896, 75), "#354853", 3)
    for x, subtitle, col in zip(
        X,
        ("独立参考    /    256 spp", "新版    /    编码前", "新版    /    H.264 解码后"),
        (teal, gold, white),
        strict=True,
    ):
        label(d, (x, 110), subtitle, 24, col, bold=True)
    rows = []
    for row, k in enumerate(keys):
        ref, img, test = inputs(k)
        loc = (919, 272) if k == "attic" else maximum(abs(luma(img) - luma(ref)))
        x0, y0, x1, y1 = rect = box(loc, 304, 177)
        top = 145 + row * 420
        region = np.s_[y0:y1, x0:x1]
        target = luma(ref[region])
        edge = np.hypot(*np.gradient(target)) > 12
        for x, role, a in zip(X, ("truth", "input", "decoded"), (ref, img, test), strict=True):
            view.paste(Image.fromarray(a).crop(rect).resize((608, 354), Image.Resampling.NEAREST), (x, top))
            text = f"{scenes[k][1]}     x {x0:04}    y {y0:04}"
            if role != "truth":
                err = luma(a[region]) - target
                mae = float(abs(err).mean(dtype="f8"))
                hard = float(abs(err[edge]).mean(dtype="f8"))
                rows.append(
                    dict(
                        shot=k,
                        frame=201,
                        x=x0,
                        y=y0,
                        step=role,
                        mae=mae,
                        strong_pixels=int(edge.sum()),
                        strong_mae=hard,
                        sha=sha256(a.tobytes()).hexdigest(),
                    )
                )
                text = f"亮度 MAE   {mae:.3f}      强边缘 MAE   {hard:.3f}"
            label(d, (x, top + 380), text, 20, white if role != "truth" else teal)
    label(
        d,
        (24, 1427),
        "Attic  /  NVIDIA      ·      Sprite Fright  /  Blender Studio      ·      Lone Monk  /  Monorender       CC BY  改编",
        16,
        muted,
    )
    label(d, (1896, 1427), "每格 304 × 177 px     /     同一位置，最近邻放大", 17, muted, right=True)
    path = p / "F201-stages-200.png"
    if verify:
        assert np.array_equal(np.asarray(Image.open(path)), np.asarray(view))
    else:
        view.save(path)
    g.store("F201-stages.csv", rows, verify)


if __name__ == "__main__":
    run("--verify" in sys.argv)
