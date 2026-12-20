"""Show sample allocation with padded probes. Neither timings nor passed images come from probes."""

import sys
from pathlib import Path
from run9 import base, align, slot
from locations9 import sites, reference
from evidence import table, font
from PIL import Image, ImageDraw
import numpy as np


def body(tag):
    align("perfume")
    d = base / tag / "body-80"
    d.mkdir(exist_ok=True)
    jobs = [
        (base.parent / f"vol5/edition/perfume/{i-1:03d}.nb", d / str(i), 1792, 42, 698, 668, 288, 168)
        for i in sites
        if not (d / f"{i}.samples").is_file()
    ]
    if not jobs:
        return
    path = d / "manifest"
    path.write_text("".join(" ".join(map(str, r)) + "\n" for r in jobs))
    block, _ = slot.dispatch(
        [
            next((base / tag).glob("neoblender_render-*")),
            "volume_probe",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ],
        d / "log",
        test=True,
        NB_VOLUME_PROBE=str(path),
        NB_DUMP_AOV=str(d / "tmp"),
        DENOISE="1",
        NB_CORE_PACK="1",
        NB_CORE_FOCUS="80",
        NB_ADAPTIVE=".01",
        NB_DEBUG="1",
    )
    assert block.count("PROBE ") == len(jobs)


def sample_image(tag, dest):
    # 6+18 pixel searches with one pixel dilation need at most 19px of padding.
    folder = base / tag
    img = Image.new("RGB", (1680, 1030), "#0d1015")
    draw = ImageDraw.Draw(img)

    def label(x, y, words, size=21, color="#f1f5f9"):
        draw.text((x, y), words, font=font(size, size > 24), fill=color)

    label(34, 24, "香水  /  样本去了哪里", 36)
    label(
        34,
        84,
        "同一版内核的 1080p 局部采样记录    ·    上排竖边放大两倍    ·    下排为瓶身固定窗口",
        21,
        "#b9c4d3",
    )
    colors = ["#2b4053", "#409ea3", "#f6bc61"]
    levels = [80, 320, 1792]
    for j, level in enumerate(levels):
        left = 1120 + 174 * j
        draw.rectangle((left, 43, left + 21, 64), fill=colors[j])
        label(left + 32, 39, f"{level} 样本")

    def heatmap(a, loc):
        z = Image.fromarray(np.searchsorted(levels, a).astype("uint8"))
        assert np.isin(a, levels).all()
        z.putpalette([v for c in colors for v in bytes.fromhex(c[1:])])
        img.paste(z.convert("RGB").resize((2 * z.width, 2 * z.height), Image.Resampling.NEAREST), loc)

    result = []
    for j, i in enumerate(sites):
        xx = 34 + 550 * j
        x0, y0 = 944, 384 if i == 6 else 460
        (x, y, w, h), ref, _ = reference(i)
        X, Y = x - x0, y - y0
        z = np.fromfile(folder / "sweep-80" / f"{i}-1792.samples", "<u2").reshape(192, 112)
        for cap in [1280, 1536, 2048]:
            r = np.fromfile(folder / "sweep-80" / f"{i}-{cap}.samples", "<u2").reshape(z.shape)
            assert np.array_equal(r == cap, z == 1792)
        assert min(X, Y, 112 - X - w, 192 - Y - h) >= 19
        roi = z[Y : Y + h, X : X + w]
        credited = int((roi[ref[:, 0], ref[:, 1]] == 1792).sum())
        a = np.fromfile(folder / "body-80" / f"{i}.samples", "<u2").reshape(168, 288)[22:-22, 22:-22]
        assert a.shape == (124, 244)
        for name, arr in [("line", roi), ("body", a)]:
            result.append(
                dict(
                    frame=i,
                    window=name,
                    pixels=arr.size,
                    **{f"spp_{s}": int((arr == s).sum()) for s in levels},
                    ref_peaks=len(ref) if name == "line" else "",
                    peaks_in_top=credited if name == "line" else "",
                )
            )
        label(xx, 146, f"第 {i} 帧", 27)
        with Image.open(folder / "sweep-80" / f"{i}-1792.png") as src:
            img.paste(src.convert("RGB").resize((224, 384), Image.Resampling.NEAREST), (xx, 202))
        heatmap(z, (xx + 264, 202))
        for l in (xx, xx + 264):
            draw.rectangle(
                (l + X * 2, 202 + Y * 2, l + (X + w) * 2 - 1, 202 + (Y + h) * 2 - 1), outline="#ffffff"
            )
        label(xx, 603, f"白框内 {credited} / {len(ref)} 处参考峰落在最高采样区")
        heatmap(a, (xx, 679))
        label(
            xx,
            943,
            "瓶身    {:.2%} 停在 80 样本，{:.2%} 进入最高档".format((a == 80).mean(), (a == 1792).mean()),
            20,
        )
    table(dest / "proof" / "sampling.csv", result)
    img.save(dest / "sampling.png")


if __name__ == "__main__":
    body(sys.argv[1])
    sample_image(sys.argv[1], Path(sys.argv[2]))
