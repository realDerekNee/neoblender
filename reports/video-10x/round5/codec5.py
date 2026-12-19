"""Post-gate codec control. Only compress the exact five published reference frames."""

import io
from statistics import mean
import subprocess as sp
from zipfile import ZipFile

import numpy as np
from PIL import Image

from score5 import cases, csvout, here, metrics, take, tmp


def encode(src, path, depth):
    opts = ["-x264-params", f"rc-lookahead={depth}:sync-lookahead=0"] if depth else []
    sp.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            "1920x1080",
            "-framerate",
            "24",
            "-i",
            "pipe:0",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            *opts,
            path,
        ],
        input=src,
        check=True,
    )
    return take(path, 0)


def measure():
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(here / "evidence.zip") as z:
        for scene, ids in cases.items():
            for i in ids:
                data = z.read(f"ref/{scene}-{i:03}.png")
                frame = Image.open(io.BytesIO(data)).convert("RGB")
                raw = frame.convert("RGBA").tobytes()
                encoded = encode(raw, tmp / f"{scene}-{i}-codec.mp4", 0)
                other = encode(raw, tmp / f"{scene}-{i}-lookahead.mp4", 16)
                stats, _ = metrics(encoded, np.asarray(frame), scene)
                rows.append(
                    dict(scene=scene, frame=i, **stats, identical=bool(np.array_equal(encoded, other)))
                )
            print(
                scene,
                [
                    round(mean(r[k] for r in rows if r["scene"] == scene), 5)
                    for k in ["psnr", "ssim", "mae"]
                ],
            )
    csvout(here / "codec.csv", rows)


if __name__ == "__main__":
    measure()
