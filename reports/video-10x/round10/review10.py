"""Read-only presentation from measured mp4s. No image in this reel enters the metrics."""

import sys
import numpy as np
from PIL import Image, ImageDraw
from grade10 import p, old, g, frames, read, table, references, new, reg
from review7 import encoder
from compare import label

ink = "#0e1820"
white = "#f3f5f4"
muted = "#adc0ca"
gold = "#f1bc6e"
teal = "#6ce1bf"
rose = "#f59085"
shots = {
    "grove": (
        "01",
        "SNOW GROVE",
        "雪林横移",
        "DOGWALK   ·   Blender Studio   ·   CC BY   ·   改编",
        "树干与枝叶",
        496,
        386,
    ),
    "flacon": (
        "02",
        "METAL FLACON",
        "金属瓶棚拍",
        "Italian Flat   ·   Flavio Della Tommasa   ·   CC BY   ·   改编",
        "金属轮廓与高光",
        496,
        361,
    ),
    "carom": (
        "03",
        "HALLWYL",
        "台球室跟拍",
        "Hallwyl Museum   ·   Tommy Howell   ·   CC BY   ·   改编",
        "红球与桌面",
        496,
        470,
    ),
    "pavilion": (
        "04",
        "PAVILION",
        "展馆外景",
        "H. Cheggour & C. Andres   ·   CC BY   ·   改编",
        "近墙与最右列",
        992,
        221,
    ),
    "traffic": ("05", "NEON TOWN", "汽车跟拍", "leonkin   ·   CC0   ·   改编", "左下角新露出路面", 0, 772),
    "washer": ("06", "WASHER", "金属洗衣机", "Marek Moravec   ·   CC0   ·   改编", "滚筒与高光", 496, 391),
}


def header(key, i, caption, status, ok=True, slow=False):
    code, en, _, _, *_ = shots[key]
    sheet = Image.new("RGB", (1920, 1080), ink)
    d = ImageDraw.Draw(sheet)
    label(d, (24, 38), f"NEOBLENDER   /   10     {code}   {en}", 26, white, mono=True, bold=True)
    label(d, (685, 36), caption, 24, white, bold=True)
    label(d, (1475, 36), status, 23, teal if ok else gold, right=True, bold=True)
    stamp = f"F{i:03} / 239"
    label(d, (1896, 38), ("0.25x   " if slow else "24 fps   ") + stamp, 22, white, mono=True, right=True)
    d.line((24, 71, 1896, 71), "#334857", 3)
    d.line((24, 71, 24 + round(1872 * i / 239), 71), teal, 3)
    return sheet, d


def regular(key):
    (info,) = table(p / f"{key}-result.csv")
    _, _, title, credit, crop, u, v = shots[key]
    tag = "新盲测" if key in new else "回归"
    ok = info["accepted"] == "True"
    status = (
        "通过成片验收"
        if ok
        else ("仅作诊断  ·  重复帧" if info["continuous"] == "False" else "未通过画质验收")
    )
    meta = read(key + ".json")
    path = p / f"{key}-comparison.mp4"
    with encoder(path) as proc:
        for i, pair in enumerate(zip(frames(p / f"{key}-64.mp4"), frames(p / f"{key}.mp4"), strict=True)):
            sheet, d = header(key, i, f"{tag}    /    {title}", status, ok)
            group = meta["groups"][i // 20]
            fallback = group["route"] == "stock"
            mode = "自动回退   /   64 spp 逐帧" if fallback else "检查通过   /   光路复用"
            for side, rgb in enumerate(pair):
                x = 24 + 944 * side
                frame = Image.fromarray(rgb)
                label(
                    d,
                    (x, 106),
                    mode if side else "原版   /   64 spp 逐帧",
                    25,
                    teal if side else gold,
                    bold=True,
                )
                time = (
                    f"{float(info['wall']):.2f} s    {float(info['speed']):.2f}x"
                    if side
                    else f"{float(info['base']):.2f} s"
                )
                label(d, (x + 928, 106), time, 23, white, right=True, mono=True)
                sheet.paste(frame.resize((928, 522), Image.Resampling.LANCZOS), (x, 139))
                label(d, (x, 694), crop + "    /    原尺寸", 21, muted)
                label(
                    d,
                    (x + 928, 694),
                    f"x {u:04}    y {v:04}    928 x 308",
                    18,
                    muted,
                    right=True,
                    mono=True,
                )
                sheet.paste(frame.crop((u, v, u + 928, v + 308)), (x, 722))
            label(d, (24, 1054), credit, 18, muted)
            label(
                d,
                (1896, 1054),
                f"第 {i // 20 + 1:02} / 12 段    ·    全片回退 {info['stock_groups']} 段    ·    右侧含检查与重试",
                18,
                muted,
                right=True,
            )
            if i == dict(pavilion=16, traffic=230).get(key, 103):
                sheet.save(p / f"{key}-still.png")
            proc.stdin.write(sheet.tobytes())
    assert not proc.returncode


def detail():
    rows = []
    with encoder(p / "edges-slow.mp4") as proc:
        for key, start, u, v in [("pavilion", 0, 1616, 145), ("traffic", 210, 0, 820)]:
            truth = references(key, True)
            sel = (
                [(16, 1600, 0, "right320"), (16, 1919, 0, "last_column")]
                if key == "pavilion"
                else [(229, 0, 720, "bottom_left"), (230, 0, 720, "bottom_left")]
            )
            movies = [old / f"{key}.mp4", p / f"{key}-64.mp4", p / f"{key}.mp4"]
            for i, triple in enumerate(zip(*(frames(path) for path in movies), strict=True)):
                if not start <= i < start + 30:
                    continue
                _, _, title, credit, desc, *_ = shots[key]
                for idx, x, y, region in sel:
                    if idx != i:
                        continue
                    right = 1920 if key == "pavilion" else 640

                    def crop(a):
                        return g.assess6.luma(a[y:, x:right].astype("f"))

                    target = crop(truth[i])
                    record = dict(key=key, frame=i, region=region)
                    for name, image in zip(["before", "native", "guarded"], triple, strict=True):
                        record[name] = float(np.mean(abs(crop(image) - target), dtype="f8"))
                    record.update(
                        different_values=int(
                            np.count_nonzero(triple[1][y:, x:right] != triple[2][y:, x:right])
                        )
                    )
                    rows.append(record)
                sheet, d = header(key, i, "回归    /    " + title, desc + "   ·   两倍放大", True, True)
                for j, im in enumerate(triple):
                    x = 32 + 624 * j
                    label(
                        d,
                        (x, 108),
                        ["第九轮   /   修复前", "本轮原版   /   64 spp", "第十轮   /   自动回退"][j],
                        25,
                        [rose, gold, teal][j],
                        bold=True,
                    )
                    src = Image.fromarray(im)
                    sheet.paste(src.resize((608, 342), Image.Resampling.LANCZOS), (x, 137))
                    a = x + round(608 * u / 1920)
                    b = 137 + round(342 * v / 1080)
                    d.rectangle(
                        (a, b, min(x + 607, a + 96), min(b + 82, 478)),
                        outline=[rose, gold, teal][j],
                        width=2,
                    )
                    sheet.paste(
                        src.crop((u, v, u + 304, v + 260)).resize((608, 520), Image.Resampling.NEAREST),
                        (x, 507),
                    )
                label(d, (32, 1053), credit, 18, muted)
                label(
                    d,
                    (1888, 1053),
                    f"x {u:04}    y {v:04}    304 x 260    /    2x",
                    19,
                    muted,
                    mono=True,
                    right=True,
                )
                if i in (16, 230):
                    sheet.save(p / f"{key}-detail.png")
                proc.stdin.write(sheet.tobytes() * 4)
    assert not proc.returncode
    g.store("regions.csv", rows, False)


if __name__ == "__main__":
    for key in sys.argv[1:] or (*new, *reg, "edges"):
        if key == "edges":
            detail()
        else:
            regular(key)
        print("reviewed", key, flush=True)
