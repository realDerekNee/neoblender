"""Compare matched R8 decoded pixels from two rounds. Never use the preview movie."""

from hashlib import sha256
import json
import sys
import numpy as np
from PIL import Image, ImageDraw
from offline15 import prior, docs, references, detail, boxes, unpack, q, g
from review15 import ink, muted, white, teal, gold, rose, label


def draw(images):
    names = ("256 spp   /   独立参考", "64 spp   /   原版", "第十四轮   /   B", "第十五轮   /   Q")
    palette = (muted, gold, rose, teal)
    x0, step = 32, 634
    sheet = Image.new("RGB", (2574, 1152), ink)
    d = ImageDraw.Draw(sheet)
    label(d, (32, 48), "黄铜望远镜     /     镜筒细槽与目镜", 38, white, bold=True)
    label(
        d,
        (2542, 48),
        "NEOBLENDER    R8    /    F201     +8.375 s    /    200%",
        27,
        teal,
        mono=True,
        right=True,
    )
    d.line((32, 93, 2542, 93), "#344955", 3)
    data = []
    for n, (tag, box) in enumerate(boxes["attic", 201].items()):
        y = 181 + n * 466
        for j, img in enumerate(images):
            x = x0 + j * step
            if n == 0:
                label(d, (x, 139), names[j], 28, palette[j], bold=True)
            src = Image.fromarray(img).crop(box)
            big = src.resize((608, 354), Image.Resampling.NEAREST)
            sheet.paste(big, (x, y))
            assert np.array_equal(
                np.asarray(big), np.repeat(np.repeat(np.asarray(src), 2, axis=0), 2, axis=1)
            )
            values = detail("attic", 201, images[0], img)[n]
            assert values["region"] == tag
            if j == 0:
                which = "镜筒" if n == 0 else "目镜"
                text = f"{which}    /    {values['edges']:,} 个边缘像素"
            else:
                text = f"边缘误差  {values['edge_mae']:.3f}       全框误差  {values['mae']:.3f}"
                data.append(dict(arm=("ref", "base", "B", "Q")[j], **values))
            label(d, (x, y + 393), text, 24, palette[j], bold=True)
    d.line((32, 1090, 2542, 1090), "#344955", 2)
    label(
        d,
        (32, 1120),
        "同版 64 spp、B、Q 成片独立解码。数值为相对 256 spp 的亮度平均绝对误差，越低越好。",
        22,
        muted,
    )
    label(d, (2542, 1120), "Attic    /    NVIDIA    /    CC BY 4.0    ·    改编", 20, muted, right=True)
    return sheet, data


def groove(images, verify):
    # Diagnostic only. Chosen after inspecting the reference, never a gate.
    # Evaluate the actual pixel grid, without resampling the tilted tube.
    from scipy.ndimage import gaussian_filter1d

    x = np.arange(875, 969)
    ys = np.rint(250 - 0.83 * (x - 920)).astype(int)
    region = (ys[None, :] + np.arange(-8, 10)[:, None], x[None, :])
    values = [g.assess6.luma(im.astype("f")).astype("d") for im in images]
    bands = [(v - gaussian_filter1d(v, 1.75, axis=0))[region] for v in values]
    output = []
    profiles = []
    for name, v, b in zip(("ref", "base", "B", "Q"), values, bands, strict=True):
        diff = v[region] - values[0][region]
        output.append(
            dict(
                arm=name,
                pixels=int(b.size),
                mae=float(np.abs(diff).mean()),
                highpass_mae=float(np.abs(b - bands[0]).mean()),
                gain=float((b * bands[0]).sum() / (bands[0] ** 2).sum()),
                correlation=float(np.corrcoef(b.ravel(), bands[0].ravel())[0, 1]),
            )
        )
        for i, level in enumerate(v[region].mean(axis=1)):
            profiles.append(dict(arm=name, offset=i - 8, mean=float(level)))
    g.store("attic-grooves.csv", output, verify)
    g.store("attic-profiles.csv", profiles, verify)
    frame = Image.new("RGB", (2024, 766), ink)
    d = ImageDraw.Draw(frame)
    label(d, (28, 42), "镜筒细槽     /     固定区域放大", 32, white, bold=True)
    label(d, (1996, 42), "R8     /     F201     /     400%", 24, teal, mono=True, right=True)
    d.line((28, 80, 1996, 80), "#344955", 3)
    for j, (subtitle, src, color, targets) in enumerate(
        zip(
            ("独立参考    256 spp", "原版    64 spp", "第十四轮    B", "第十五轮    Q"),
            images,
            (muted, gold, rose, teal),
            output,
            strict=True,
        )
    ):
        left = 28 + j * 498
        label(d, (left, 125), subtitle, 28, color, bold=True)
        section = Image.fromarray(src).crop((862, 190, 981, 309))
        frame.paste(section.resize((476, 476), Image.Resampling.NEAREST), (left, 164))
        if j:
            text = f"亮度误差  {targets['mae']:.2f}      细节误差  {targets['highpass_mae']:.2f}"
        else:
            text = "取镜筒斜带内的 1,692 个像素"
        label(d, (left, 678), text, 23, color, bold=True)
    label(d, (28, 735), "同一帧，最近邻放大。细节误差衡量去掉平滑亮度后与参考的差距。", 20, muted)
    label(d, (1996, 735), "Attic    /    NVIDIA    /    CC BY 4.0    ·    改编", 18, muted, right=True)
    target = docs / "attic-grooves-F201.png"
    if not verify:
        frame.save(target)
    saved = np.asarray(Image.open(target).convert("RGB"))
    for j, src in enumerate(images):
        left = 28 + j * 498
        roi = np.repeat(np.repeat(src[190:309, 862:981], 4, axis=0), 4, axis=1)
        assert np.array_equal(saved[164:640, left : left + 476], roi)


def compare(verify):
    assert q.sha(prior / "r8/attic-64.mp4") == q.sha(docs / "attic-64.mp4")
    images = [references("attic", True)[201]]
    for folder, tag in [(docs, "attic-64"), (prior / "r8", "attic"), (docs, "attic")]:
        movie = folder / (tag + ".mp4")
        assert q.sha(movie) == json.loads((folder / (tag + ".json")).read_text())["sha"]
        im = unpack(movie, 201)
        rows = q.table(folder / (tag + "-observed.csv"))
        assert sha256(im.tobytes()).hexdigest() == next(x["decoded_sha"] for x in rows if x["frame"] == "201")
        images.append(im)
    groove(images, verify)
    sheet, data = draw(images)
    g.store("attic-brass.csv", data, verify)
    path = docs / "attic-brass-F201.png"
    if not verify:
        sheet.save(path)
    saved = np.asarray(Image.open(path).convert("RGB"))
    for i in (181, 647):
        for j in range(32, 2568, 634):
            roi = np.s_[i : i + 354, j : j + 608]
            assert np.array_equal(saved[roi], np.asarray(sheet)[roi])
    print(path.name, "checked 8 native crops")


if __name__ == "__main__":
    compare("--verify" in sys.argv)
