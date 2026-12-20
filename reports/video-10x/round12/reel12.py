"""Presentation only. Compare decoded streams. The bottom crops are the actual output at 1:1."""

from pathlib import Path
import sys
import json
import subprocess as sp
from contextlib import ExitStack
import numpy as np
from PIL import Image, ImageDraw

p = Path(__file__).resolve().parent
sys.path.insert(0, str(p.parent / "round10"))
from review10 import label, encoder, table, frames, ink, white, gold, muted, teal, rose  # noqa: E402

scenes = {
    "attic": (
        "01",
        "黄铜望远镜",
        "金属高光与轮廓",
        "Attic     /     NVIDIA     /     CC BY 4.0   ·   改编",
    ),
    "cone": (
        "02",
        "松果滑移",
        "鳞片与移动阴影",
        "Sprite Fright     /     Blender Studio     /     CC BY   ·   道具改编",
    ),
    "cloister": (
        "03",
        "回廊",
        "近景石柱与远景砖墙",
        "Lone Monk     /     Carlo Bergonzini (Monorender)     /     CC BY 4.0   ·   改编",
    ),
}


def info(k):
    name = p / f"{k}-result.csv"
    if not name.exists():
        name = p / f"{k}-partial-result.csv"
    (row,) = table(name)
    return row


def caption(k, i, rate=1):
    n, title, _, _ = scenes[k]
    src = info(k)
    ok = src["accepted"] == "True"
    outcome = "成片通过" if ok else ("参考未齐，未验收" if src["accepted"] == "ungraded" else "成片未过线")
    route = "回退逐帧" if src["route"] == "ordinary" else "有序合批 64 spp"
    out = Image.new("RGB", (1920, 1080), ink)
    c = ImageDraw.Draw(out)
    label(c, (24, 34), "NEOBLENDER    /    12     " + n, 23, teal, mono=True, bold=True)
    label(c, (465, 34), title, 28, white, bold=True)
    label(
        c,
        (915, 34),
        route + "     ·     " + outcome,
        24,
        white if ok else rose,
        bold=True,
    )
    label(c, (1896, 34), f"{rate:g}x    24 fps     F{i:03} / 239", 22, white, mono=True, right=True)
    c.line((24, 69, 1896, 69), "#334857", 3)
    c.line((24, 69, 24 + round(1872 * i / 239), 69), teal, 3)
    return out, c


def regular(k):
    src = info(k)
    # Always include the worst temporal deviation, even if at an edit or the tail.
    worst = int(src["worst"])
    starts = [6, 102, 216]
    if not any(i <= worst < i + 24 for i in starts):
        slot = 0 if worst < 100 else 1
        starts[slot] = min((78, 192)[slot], max((0, 30)[slot], worst - 12))
    starts.sort()
    assert any(a <= worst < a + 24 for a in starts)
    assert len(set(i + j for i in starts for j in range(24))) == 72
    _, _, detail, credit = scenes[k]
    target = "逐帧回退" if src["fallback"] == "True" else "有序合批"
    # Matched native-resolution crops, with one time window covering worst frame.
    u, v = {"attic": (496, 200), "cone": (496, 565), "cloister": (496, 386)}[k]
    crop = (u, v, u + 928, v + 308)
    print(k, crop, flush=True)
    speed = float(src["speed"])
    outpath = p / f"{k}-comparison.mp4"
    with ExitStack() as stack:
        proc = stack.enter_context(encoder(outpath))
        slow = stack.enter_context(encoder(p / f"{k}-slow.mp4"))
        sources = [frames(p / f"{a}.mp4") for a in [k + "-64", k]]
        for i, triple in enumerate(zip(*sources, strict=True)):
            sheet, d = caption(k, i)
            images = [Image.fromarray(im) for im in triple]
            for side, x in enumerate((24, 968)):
                label(
                    d,
                    (x, 105),
                    "自动交付" if side else "对照    /    64 spp 逐帧",
                    24,
                    teal if side else gold,
                    bold=True,
                )
                wall = (
                    f"{float(src['wall']):.2f} s    {speed:.2f}x" if side else f"{float(src['base']):.2f} s"
                )
                label(d, (x + 928, 105), wall, 22, white, right=True, mono=True)
                sheet.paste(images[side].resize((928, 522), Image.Resampling.LANCZOS), (x, 138))
                label(
                    d,
                    (x, 693),
                    ("交付局部    /    " + detail) if side else "原版局部    /    " + detail,
                    22,
                    teal if side else muted,
                    bold=True,
                )
                label(d, (x + 928, 693), f"1:1    x {u:04}    y {v:04}", 18, muted, mono=True, right=True)
                sheet.paste(images[side].crop(crop), (x, 720))
            label(d, (24, 1055), credit, 18, muted)
            label(
                d,
                (1896, 1055),
                "右侧含预检、编码与全部重试     ·     下排为原尺寸",
                19,
                muted,
                right=True,
            )
            proc.stdin.write(sheet.tobytes())
            if i in (16, 103, 229, worst):
                sheet.save(p / f"{k}-F{i:03}.png")
            if not any(0 <= i - j < 24 for j in starts):
                continue
            sheet, d = caption(k, i, 0.25)
            top = max(0, min(v - 220, 1080 - 738))
            for side, x in enumerate((24, 968)):
                label(
                    d,
                    (x, 112),
                    target + "    /    64 spp" if side else "原版 64 spp",
                    26,
                    teal if side else gold,
                    bold=True,
                )
                label(d, (x + 928, 112), "1:1    /    0.25x", 22, white, mono=True, right=True)
                sheet.paste(images[side].crop((u, top, u + 928, top + 738)), (x, 155))
            label(d, (24, 932), "亮度绝对差    ×8", 22, muted, bold=True)
            # A narrow, identically positioned slice through the center of the crops.
            a = triple[0][v + 106 : v + 202, u : u + 928].astype("f")
            e = a - triple[1][v + 106 : v + 202, u : u + 928]
            val = np.abs(e[..., 0] * 0.2126 + e[..., 1] * 0.7152 + e[..., 2] * 0.0722)
            sheet.paste(Image.fromarray(np.clip(val * 8, 0, 255).astype("u1")).convert("RGB"), (968, 912))
            label(
                d, (24, 982), f"差值条取自全幅 y {v + 106} 至 {v + 201}    ·    同一帧，无插帧", 21, white
            )
            label(d, (24, 1050), credit, 18, muted)
            label(
                d,
                (1896, 1050),
                "240 帧原始像素一致   /   12 组编码一致"
                if src["identical_raw"] == "240" and src["identical_groups"] == "12"
                else f"最大相邻帧差异    F{worst:03}    /    " + ("当前帧" if i == worst else "含在慢放中"),
                19,
                muted,
                right=True,
            )
            frame = sheet.tobytes()
            for _ in range(4):
                slow.stdin.write(frame)
    assert proc.returncode == slow.returncode == 0
    return dict(crop=crop, starts=starts, worst=worst)


def join(kind, expected):
    names = [f"{k}-{kind}.mp4" for k in scenes]
    output = p / f"all-{kind}.mp4"
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            "pipe:0",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
        input="".join(f"file 'file:{p / f}'\n" for f in names).encode(),
    )
    for movie in [p / x for x in names] + [output]:
        record = sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=width,height,nb_frames,r_frame_rate",
                "-of",
                "json",
                movie,
            ]
        )
        (s,) = json.loads(record)["streams"]
        assert (s["width"], s["height"], s["r_frame_rate"], int(s["nb_frames"])) == (
            1920,
            1080,
            "24/1",
            expected * (3 if movie == output else 1),
        )
        sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", movie, "-f", "null", "-"], check=True)


if __name__ == "__main__":
    for k in scenes:
        slot = p / (k + "-crop.json")
        if (not slot.exists() or k in sys.argv[1:]) and (
            (p / f"{k}-result.csv").exists() or (p / f"{k}-partial-result.csv").exists()
        ):
            slot.write_text(json.dumps(regular(k)) + "\n")
    if any(not (p / (k + "-crop.json")).exists() for k in scenes):
        sys.exit(0)
    crops = {k: json.loads((p / (k + "-crop.json")).read_text()) for k in scenes}
    (p / "crops.json").write_text(json.dumps(crops, indent=2) + "\n")
    join("comparison", 240)
    join("slow", 288)
