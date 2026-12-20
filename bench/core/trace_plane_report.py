"""R100. One two-thread CPU tape per selection seed. No GPU measurements."""

import functools
import operator
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image, tile
from trace_allocate import SC, pilot, run_single, stat
from trace_prefix import H, W, filter_frame
from trace_prefix import read as tape


def plot(root):
    d = root / "round100"
    data = functools.reduce(
        operator.iadd,
        [read(d / (key + ".csv")) for key in ["pilot", "safe", "two"]],
        [],
    )
    if not any(r["key"] == "flat4e70c128" for r in data):
        data.extend(read(d / "extra.csv"))
    stats = []
    for key in dict.fromkeys(r["key"] for r in data):
        group = [r for r in data if r["key"] == key]
        assert tuple(int(r["seed"]) for r in group) == pm.seeds
        stats.append(
            {
                "key": key,
                **{
                    f: np.mean([float(r[f]) for r in group])
                    for f in ("spp", "sky", "floor", "back", "edge")
                },
                **{
                    f: max(abs(float(r[f])) for r in group)
                    for f in ("bias", "linear", "width")
                },
            }
        )
    save(d / "samples.csv", stats)
    seed = 365
    items = tape(seed)
    vote = pilot(items[1][1])
    ref = image(root / f"round70/cycles/{SC}_{seed}.f32", W, H).astype(float)
    pic, dr, txt = canvas(1792, 1184)
    txt(34, 49, "手机    /    把采样留给高光和轮廓", 35, FG, True)
    txt(1752, 51, "CPU 采样回放   ·   同一组光线   ·   种子 365", 21, MINT, True, "rm")
    txt(
        34,
        104,
        "上图按线性颜色统一显示。下图为每像素实际样本数，颜色越亮，采得越多。",
        21,
        SOFT,
    )
    keyframes = [
        ("base", "上轮分配"),
        ("flat4e80c128", "平面 4  •  细节 128"),
        ("flat4e85c112", "平面 4  •  细节 112"),
    ]
    nodes = np.array(
        [
            [18, 33, 48],
            [25, 84, 106],
            [27, 159, 155],
            [119, 226, 193],
            [255, 210, 104],
            [255, 129, 76],
            [255, 234, 210],
        ],
        float,
    )
    stops = np.array([1, 4, 8, 16, 32, 64, 128])
    samples = np.arange(129)
    lut = (
        np.stack([np.interp(samples, stops, x) for x in nodes.T], axis=-1)
        .round()
        .astype("uint8")
    )
    for pos, (key, title) in enumerate(
        [("cycles", "Cycles Metal  •  128 上限")] + keyframes
    ):
        x = 34 + pos * 438
        txt(x, 162, title, 23, FG, True)
        if key == "cycles":
            a = ref
            txt(x, 678, "采样图图例", 24, MINT, True)
            for i, k in enumerate(stops):
                dr.rounded_rectangle(
                    (x, 721 + i * 48, x + 94, 752 + i * 48), 6, fill=tuple(lut[k])
                )
                txt(x + 110, 736 + i * 48, f"{k} spp", 21)
            txt(x, 1104, "下方统计为三颗种子", 19, SOFT)
        else:
            r = next(r for r in data if int(r["seed"]) == seed and r["key"] == key)
            b, counts, _ = run_single(
                items,
                vote,
                int(r["cap"]),
                float(r["dim"]),
                float(r["body"]),
                float(r["rim"]),
                r["dilation"],
            )
            with TemporaryDirectory(dir=pm.work) as temp:
                a, width = filter_frame(Path(temp), b)
            assert (
                int(r["width"]) == width
                and abs(stat(a, ref)[1] - float(r["linear"])) < 1e-4
            )
            heat = Image.fromarray(lut[counts.reshape(H, W)[:, 288:1008]]).resize(
                (408, 408), Image.Resampling.NEAREST
            )
            pic.paste(heat, (x, 648))
            statrow = next(i for i in stats if i["key"] == key)
            txt(x, 1095, "平均 {:.2f} spp".format(statrow["spp"]), 22, MINT, True)
            txt(x, 1136, "最差线性误差 {:.3f}%".format(statrow["linear"]), 21, GOLD)
        pic.paste(tile(a[:, 288:1008], 408, 408), (x, 196))
    pic.save(d / "compare.png")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
