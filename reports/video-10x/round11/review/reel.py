"""Presentation only. Compare decoded streams. The lower strip always shows the proposal."""

from pathlib import Path
import sys
import json
import subprocess as sp
from contextlib import ExitStack
import numpy as np
from PIL import Image, ImageDraw

p = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(p.parent / "round10"))
from review10 import label, encoder, table, frames, ink, white, gold, muted, teal, rose  # noqa: E402

scenes = {
    "pendant": (
        "01",
        "铜色灯具",
        "铜壳与边缘高光",
        "Minimal Living Room    /    Lynxsdesign    /    CC BY    ·    改编",
    ),
    "tea": (
        "02",
        "移动茶杯",
        "杯沿、接触影和桌面",
        "Cube Diorama    /    Blender Studio    /    CC0    ·    改编",
    ),
    "quay": (
        "03",
        "街景横移",
        "门窗、栏杆和远景",
        "Bistro at Night    /    Amazon Lumberyard    /    CC BY 4.0    ·    改编",
    ),
}


def info(k):
    (row,) = table(p / f"{k}-result.csv")
    return row


def data(k):
    return json.loads((p / f"{k}.json").read_text())


def caption(k, i, rate=1):
    n, title, _, _ = scenes[k]
    src = info(k)
    ok = src["accepted"] == "True"
    route = "回退逐帧" if src["route"] == "stock" else "放行复用"
    out = Image.new("RGB", (1920, 1080), ink)
    c = ImageDraw.Draw(out)
    label(c, (24, 34), "NEOBLENDER    /    11     " + n, 23, teal, mono=True, bold=True)
    label(c, (465, 34), title, 28, white, bold=True)
    label(
        c,
        (915, 34),
        route + "     ·     " + ("成片通过" if ok else "成片未过线"),
        24,
        white if ok else rose,
        bold=True,
    )
    label(c, (1896, 34), f"{rate:g}x    24 fps     F{i:03} / 239", 22, white, mono=True, right=True)
    c.line((24, 69, 1896, 69), "#334857", 3)
    c.line((24, 69, 24 + round(1872 * i / 239), 69), teal, 3)
    return out, c


def regular(k, fixed_origin=None, starts=(6, 93, 216)):
    src = info(k)
    diag = k + "-proposal" if (p / (k + "-proposal.mp4")).exists() else k
    rejected = diag != k
    stat = info(diag)
    _, _, detail, credit = scenes[k]
    # Find a fixed crop by pooling the absolute Y difference of all frames.
    # One crop per shot, never a different location for the two images.
    xy = np.zeros((108, 192), np.float64)
    for x, y in zip(frames(p / f"{k}-64.mp4"), frames(p / f"{diag}.mp4"), strict=True):
        z = x[::5, ::5].astype("f") - y[::5, ::5]
        xy += (
            np.abs(z[..., 0] * 0.2126 + z[..., 1] * 0.7152 + z[..., 2] * 0.0722)
            .reshape(108, 2, 192, 2)
            .mean((1, 3))
        )
    # Constrain the center to the middle half of the image.
    from scipy.ndimage import uniform_filter

    sm = uniform_filter(xy, (30, 92), mode="constant")
    idx = np.unravel_index(np.argmax(sm[27:81, 48:144]), (54, 96))
    u = min(992, max(0, int(idx[1] + 48) * 10 - 464))
    v = min(772, max(0, int(idx[0] + 27) * 10 - 154))
    if fixed_origin is not None:
        u, v = fixed_origin
        assert 0 <= u <= 992 and 0 <= v <= 772
    crop = (u, v, u + 928, v + 308)
    print(k, crop, flush=True)
    speed = float(src["speed"])
    outpath = p / f"{k}-comparison.mp4"
    with ExitStack() as stack:
        proc = stack.enter_context(encoder(outpath))
        slow = stack.enter_context(encoder(p / f"{k}-slow.mp4"))
        sources = [frames(p / f"{a}.mp4") for a in [k + "-64", k, diag]]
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
                    ("复用候选    /    " + ("已拦截，未交付" if rejected else "已交付"))
                    if side
                    else "原版局部    /    " + detail,
                    22,
                    (rose if rejected else teal) if side else muted,
                    bold=True,
                )
                label(d, (x + 928, 693), f"1:1    x {u:04}    y {v:04}", 18, muted, mono=True, right=True)
                sheet.paste(images[2 * side].crop(crop), (x, 720))
            label(d, (24, 1055), credit, 18, muted)
            label(
                d,
                (1896, 1055),
                "右上含全部检查和重试     ·     右下保留首次复用结果",
                19,
                muted,
                right=True,
            )
            proc.stdin.write(sheet.tobytes())
            if i in (16, 103, 229) or (fixed_origin is not None and i == 201):
                sheet.save(p / f"{k}-F{i:03}.png")
            if not any(0 <= i - j < 24 for j in starts):
                continue
            sheet, d = caption(k, i, 0.25)
            top = max(0, min(v - 220, 1080 - 738))
            for side, x in enumerate((24, 968)):
                label(
                    d,
                    (x, 112),
                    "复用候选    /    " + ("已拦截" if rejected else "已交付") if side else "原版 64 spp",
                    26,
                    rose if side and rejected else (teal if side else gold),
                    bold=True,
                )
                label(d, (x + 928, 112), "1:1    /    0.25x", 22, white, mono=True, right=True)
                sheet.paste(images[2 * side].crop((u, top, u + 928, top + 738)), (x, 155))
            label(d, (24, 932), "亮度绝对差    ×8", 22, muted, bold=True)
            # A narrow, identically positioned slice through the center of the crops.
            a = triple[0][v + 106 : v + 202, u : u + 928].astype("f")
            e = a - triple[2][v + 106 : v + 202, u : u + 928]
            val = np.abs(e[..., 0] * 0.2126 + e[..., 1] * 0.7152 + e[..., 2] * 0.0722)
            sheet.paste(Image.fromarray(np.clip(val * 8, 0, 255).astype("u1")).convert("RGB"), (968, 912))
            label(
                d, (24, 982), f"差值条取自全幅 y {v + 106} 至 {v + 201}    ·    同一帧，无插帧", 21, white
            )
            label(d, (24, 1050), credit, 18, muted)
            label(
                d,
                (1896, 1050),
                "复用候选独立验收    /    " + ("通过" if stat["accepted"] == "True" else "未通过"),
                19,
                muted,
                right=True,
            )
            frame = sheet.tobytes()
            for _ in range(4):
                slow.stdin.write(frame)
    assert proc.returncode == slow.returncode == 0
    return crop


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
    crops = {k: regular(k) for k in scenes}
    (p / "crops.json").write_text(json.dumps(crops, indent=2) + "\n")
    join("comparison", 240)
    join("slow", 288)
