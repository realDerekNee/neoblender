"""Preview only. No extrapolated time, no unrendered comparison frames."""

from review14 import q, p, read, label, mark, scenes, white, gold, muted, teal, ink, box
from score14 import r, area, uniform, lock
from PIL import Image, ImageDraw
import subprocess as sp
import numpy as np
import json


def frames(arm):
    name = "attic" + ("-64" if arm == "base" else "")
    info = (
        read(name)
        if (p / (name + ".json")).is_file()
        else json.loads((r / name / "progress.json").read_text())
    )
    assert len(info["groups"]) >= 4
    for m in info["locks"]:
        lock(m)
    if arm == "base":
        uniform(info["jobs"], 64)
    if (p / (name + ".json")).is_file():
        assert q.sha(p / (name + ".mp4")) == info["sha"]
        for i, img in enumerate(q.frames(p / (name + ".mp4"))):
            if i < 80:
                yield img
    else:
        for j, grp in enumerate(info["groups"][:4]):
            movie = r / name / f"{j * 20:03}" / "group.mp4"
            assert q.sha(movie) == grp["sha"]
            assert [x["frame"] for x in grp["frames"]] == list(range(20 * j, 20 * j + 20))
            with sp.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-i",
                    movie,
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                stdout=sp.PIPE,
            ) as src:
                for _ in range(20):
                    yield np.frombuffer(src.stdout.read(area * 3), "u1").reshape(1080, 1920, 3)
                assert not src.stdout.read(1)
            assert src.returncode == 0


def main():
    crop = box((931, 363), 464, 161)
    dest = p / "attic-F000-079-preview.mp4"
    view = Image.new("RGB", (1920, 1080), ink)
    draw = ImageDraw.Draw(view)
    label(draw, (24, 36), "NEOBLENDER    /    R14", 24, teal, mono=True, bold=True)
    label(draw, (461, 36), "黄铜望远镜    /    前 80 帧预览", 28, white, bold=True)
    label(draw, (1070, 36), "四倍慢放     /     无插帧", 22, muted)
    for x, txt, col in [
        (24, "原版    /    逐帧 64 spp", gold),
        (968, "新版    /    自适应采样与视频降噪", white),
    ]:
        label(draw, (x, 103), txt, 24, col, bold=True)
        label(draw, (x + 928, 103), "R6", 21, teal, bold=True, right=True)
        label(draw, (x, 680), "200%     /     目镜与镜筒", 21, white, bold=True)
        label(draw, (x + 928, 680), f"x {crop[0]:04}    y {crop[1]:04}", 18, muted, mono=True, right=True)
    label(draw, (24, 1052), scenes["attic"][3], 17, muted)
    label(draw, (1896, 1052), "预览只覆盖 F000–079，整片速度与画质另行验收", 18, muted, right=True)
    with sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1920x1080",
            "-pix_fmt",
            "rgb24",
            "-framerate",
            "6",
            "-i",
            "-",
            "-an",
            "-vf",
            "fps=24",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            dest,
        ],
        stdin=sp.PIPE,
    ) as proc:
        for i, pair in enumerate(zip(frames("base"), frames("new"), strict=True)):
            frame = view.copy()
            d = ImageDraw.Draw(frame)
            d.line((24, 70, 1896, 70), "#334857", 3)
            d.line((24, 70, 24 + round(i * 1872 / 79), 70), teal, 3)
            label(d, (1896, 36), f"F{i:03} / 079", 22, white, mono=True, right=True)
            for x, arr in zip((24, 968), pair, strict=True):
                image = Image.fromarray(arr)
                frame.paste(image.resize((928, 522), Image.Resampling.LANCZOS), (x, 133))
                mark(d, (x, 133), crop, 928 / 1920)
                frame.paste(image.crop(crop).resize((928, 322), Image.Resampling.NEAREST), (x, 710))
            proc.stdin.write(frame.tobytes())
    assert proc.returncode == 0 and i == 79
    data = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,width,height,r_frame_rate",
                "-of",
                "json",
                dest,
            ]
        )
    )["streams"][0]
    assert data == dict(width=1920, height=1080, r_frame_rate="24/1", nb_read_frames="320")
    print(data, q.sha(dest))


if __name__ == "__main__":
    main()
