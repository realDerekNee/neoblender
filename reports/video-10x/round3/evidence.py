"""Put the recovery trigger and the reflection ablations next to independent truth."""

from PIL import Image, ImageDraw
from measure import tmp, out, film, reference, movie, psnr
from compare import label, BG, WHITE, GOLD, TEAL, GREY
import numpy as np


def get(path, i):
    if path.suffix == ".png":
        return np.asarray(Image.open(path).convert("RGB"))
    return list(film(path, [i]))[0]


def make(name, title, records):
    page = Image.new("RGB", (1872, 1046), BG)
    d = ImageDraw.Draw(page)
    label(d, (26, 41), "NEOBLENDER", 25, mono=True, bold=True)
    label(d, (235, 40), title, 27, bold=True)
    label(d, (1846, 41), "1920 × 1080    /    1:1", 21, GREY, mono=True, right=True)
    d.line((26, 80, 1846, 80), "#35434d", 2)
    for j, (caption, scene, f, box, a, b) in enumerate(records):
        y = 110 + 461 * j
        label(d, (26, y), f"F{f:03}    /    {caption}", 24, bold=True)
        ref = reference(scene, f)
        for col, (desc, data) in enumerate([a, b, ("独立参考 256 spp", ref)]):
            x = 26 + 611 * col
            label(d, (x, y + 48), desc, 21, [GOLD, TEAL, WHITE][col], bold=True)
            if col != 2:
                label(
                    d,
                    (x + 594, y + 48),
                    f"RGB  {psnr(data.astype('f') - ref):.2f} dB",
                    18,
                    GREY,
                    mono=True,
                    right=True,
                )
            left, top = box
            page.paste(Image.fromarray(data[top : top + 342, left : left + 594]), (x, y + 72))
    label(d, (26, 1019), "画面取局部原始像素，PSNR 对整帧计算。两列用同一个机位和独立参考。", 17, GREY)
    page.save(out / (name + ".png"))


def panels():
    make(
        "reflectors",
        "同组视点    /    反射处理开关",
        [
            (
                "教室右下区域",
                "classroom",
                103,
                (1300, 728),
                ("只用表面位置", get(tmp / "plane/plain-103.png", 0)),
                ("反射虚像", get(tmp / "plane/virtual-103.png", 0)),
            ),
            (
                "双球窗外反光板",
                "duo",
                16,
                (662, 252),
                ("只追两颗球", get(tmp / "receiver/local-16.png", 0)),
                ("再补算窗外反光板", get(tmp / "receiver/mirror-16.png", 0)),
            ),
        ],
    )
    make(
        "recovery",
        "真实坏片    /    两种恢复路径",
        [
            (
                "只重做 F020–039",
                "duo",
                31,
                (284, 538),
                ("局部方块", get(tmp / "duo-cadence/before.mp4", 31)),
                ("分段重试后", get(movie("duo", "duo-cadence"), 31)),
            ),
            (
                "缓存视点 14 的局部亮度异常",
                "duo",
                201,
                (930, 314),
                ("复核前", get(movie("duo", "duo-window"), 201)),
                ("单视点复核后", get(tmp / "check-damaged/f201-0.mp4", 0)),
            ),
        ],
    )


def silent_frames():
    """Preserve decoded evidence when the process reported success on a bad patch."""
    from subprocess import check_output
    from measure import csvout
    from deliver import sha

    page = Image.new("RGB", (1920, 1060), BG)
    d = ImageDraw.Draw(page)
    label(d, (26, 41), "NEOBLENDER", 25, mono=True, bold=True)
    label(d, (241, 40), "教室    /    进程正常退出后检出的坏帧", 27, bold=True)
    label(d, (1894, 41), "Classroom    /    Christophe Seux    /    CC0", 18, GREY, right=True)
    d.line((26, 80, 1894, 80), "#35434d", 2)
    rows = []
    for k, (job, f, start) in enumerate([("classroom-detail", 97, 96), ("classroom-small", 226, 220)]):
        y = 111 + 458 * k
        label(d, (26, y), f"F{f:03}    /    {job}", 24, bold=True)
        for col, (desc, path, idx) in enumerate(
            [
                ("原版 64 spp", movie("classroom", "base"), f),
                ("首次输出，退出码 0", tmp / job / f"f{start:03}-0.mp4", f - start),
                ("复用视点，重做该段", tmp / job / f"f{start:03}-1.mp4", f - start),
            ]
        ):
            x = 26 + 629 * col
            data = get(path, idx)
            y8 = (
                np.frombuffer(
                    check_output(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            path,
                            "-vf",
                            "scale=320:180",
                            "-pix_fmt",
                            "gray",
                            "-f",
                            "rawvideo",
                            "-",
                        ]
                    ),
                    np.uint8,
                )
                .reshape(-1, 320 * 180)
                .astype("f")
            )
            prev, nxt = np.abs(np.diff(y8[idx - 1 : idx + 2], axis=0)).mean(axis=1)
            rows.append(
                dict(job=job, frame=f, file=path.name, sha256=sha(path), previous=prev, following=nxt)
            )
            label(d, (x, y + 44), desc, 21, [WHITE, GOLD, TEAL][col], bold=True)
            label(d, (x + 608, y + 44), f"{prev:.2f}  /  {nxt:.2f}", 19, GREY, mono=True, right=True)
            page.paste(Image.fromarray(data).resize((608, 342), Image.Resampling.LANCZOS), (x, y + 68))
    label(
        d, (26, 1025), "数值为该帧分别与前、后帧的灰度平均绝对差，按解码校验尺寸 320 × 180 计算。", 18, GREY
    )
    page.save(out / "silent.png")
    csvout(out / "silent.csv", rows)


if __name__ == "__main__":
    panels()
    silent_frames()
