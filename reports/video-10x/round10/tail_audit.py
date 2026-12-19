"""Separate replay of the last regression GOP. The frozen first-run result is never rewritten."""

import sys
from PIL import Image, ImageDraw
from grade10 import p, read, sha, check_lock, g, frames, table, references, reg, new
from review10 import ink, white, muted, gold, teal, rose, label, encoder


def audit(tag):
    obj = read(tag + ".json")
    original = read("washer.json")
    assert obj["input"] == sha(p / "washer.mp4") == original["sha256"]
    assert obj["sha256"] == sha(p / (tag + ".mp4")) and obj["stock"] == original["stock"]
    assert obj["retained"] == [x["encoded"]["sha"] for x in original["groups"][:-1]]
    assert [x["frame"] for x in obj["encoded"]["frames"]] == list(range(220, 240))
    assert all(x["spp"] == 64 for x in obj["jobs"])
    assert abs(obj["total"] - original["wall"] - obj["locks"][0]["wall"]) < 1e-6
    (meter,) = obj["locks"]
    check_lock(meter)
    for key in new + reg:
        for suffix in ("", "-64"):
            for m in read(key + suffix + ".json")["locks"]:
                assert m["end"] <= meter["begin"] or meter["end"] <= m["begin"]
    return dict(
        scene=tag,
        base=read("washer-64.json")["wall"],
        wall=obj["total"],
        speed=obj["speed"],
        continuous=not obj["repeats"],
        official=False,
    )


def decode(path):
    return frames(p / "washer-64.mp4" if path.name == "washer-retry-64.mp4" else path)


def movie():
    motions = [table(p / (key + "-movement.csv")) for key in ["washer", "washer-retry"]]
    with encoder(p / "tail-slow.mp4") as proc:
        for i, rgb in enumerate(
            zip(
                *(frames(p / (tag + ".mp4")) for tag in ["washer", "washer-64", "washer-retry"]),
                strict=True,
            )
        ):
            if i < 220:
                assert (rgb[0] == rgb[2]).all()
                continue
            sheet = Image.new("RGB", (1920, 1080), ink)
            d = ImageDraw.Draw(sheet)
            label(d, (32, 39), "NEOBLENDER    /    10    WASHER", 26, white, mono=True, bold=True)
            label(d, (700, 38), "片尾停滞   /   故障复查", 25, white, bold=True)
            label(d, (1888, 38), f"1/12x   F{i:03} / 239", 23, white, mono=True, right=True)
            d.line((32, 71, 1888, 71), "#345264", 3)
            d.line((32, 71, 32 + round(1856 * (i - 220) / 19), 71), teal, 3)
            for j, arr in enumerate(rgb):
                x = 32 + 624 * j
                color = (rose, gold, teal)[j]
                label(
                    d, (x, 109), ("首次自动回退", "独立原版对照", "事后同参数重算")[j], 24, color, bold=True
                )
                src = Image.fromarray(arr)
                sheet.paste(src.resize((608, 342), Image.Resampling.LANCZOS), (x, 141))
                value = float(motions[int(j == 2)][i - 1]["base" if j == 1 else "new"])
                label(d, (x, 519), f"相邻帧亮度变化    {value:.4f}", 21, white)
                sheet.paste(
                    src.crop((1020, 0, 1324, 228)).resize((608, 456), Image.Resampling.NEAREST), (x, 550)
                )
            label(d, (32, 1046), "Marek Moravec   ·   CC0   ·   改编", 19, muted)
            label(
                d,
                (1888, 1046),
                "同一份 64 spp 程序    ·    右侧仅用于诊断，未替换首次结果",
                19,
                muted,
                right=True,
            )
            if i == 229:
                sheet.save(p / "washer-tail.png")
            proc.stdin.write(sheet.tobytes() * 12)
    assert not proc.returncode


if __name__ == "__main__":
    g.audit = audit
    g.frames = decode
    g.references = lambda k, v: references("washer", True)
    verify = "--verify" in sys.argv
    g.score("washer-retry", verify)
    if not verify:
        movie()
