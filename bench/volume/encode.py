"""Create silent editorial masters and an H.264 assembly. Verify files by decoding every frame."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import sys

import numpy as np
from PIL import Image

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
with Image.open(root / "phone" / "000.png") as first:
    resolution = first.size
assert resolution in [(1280, 720), (1920, 1080)]
names = ["phone", "perfume", "stage"]
common = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-threads", "3", "-filter_threads", "2"]
color_tags = [
    "-colorspace",
    "bt709",
    "-color_trc",
    "iec61966-2-1",
    "-color_primaries",
    "bt709",
]


def verify(path, n):
    rec = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "2",
                "-count_frames",
                "-show_entries",
                "stream=width,height,nb_read_frames,avg_frame_rate,codec_name,pix_fmt,duration,color_space,color_transfer,color_primaries,profile",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    print(path.name, rec)
    assert (rec["width"], rec["height"], rec["avg_frame_rate"], int(rec["nb_read_frames"])) == (
        *resolution,
        "24/1",
        n,
    )
    assert (rec["color_space"], rec["color_transfer"], rec["color_primaries"]) == (
        "bt709",
        "iec61966-2-1",
        "bt709",
    )
    if path.suffix == ".mov":
        assert (rec["codec_name"], rec["profile"], rec["pix_fmt"]) == ("prores", "HQ", "yuv422p10le")
    return rec


records = {}
assembly = root / "order.txt"
sheet = Image.new("RGB", (1440, 810))
with assembly.open("w") as concat, (out / "cadence.csv").open("w") as table:
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["name", "frame", "rgb_mean", "mean_abs_change", "sha256"])
    for j, name in enumerate(names):
        seen = set()
        prev = None
        for k in range(60):
            p = root / name / f"{k:03d}.png"
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            assert h not in seen
            seen.add(h)
            with Image.open(p) as pic:
                assert pic.size == resolution
                rgb = pic.convert("RGB")
                if k in [0, 35, 59]:
                    sheet.paste(
                        rgb.resize((480, 270), Image.Resampling.LANCZOS),
                        ([0, 35, 59].index(k) * 480, j * 270),
                    )
                a = np.array(rgb, dtype=np.int16)
                assert a.std() > 3
                writer.writerow(
                    [name, k, round(a.mean(), 4), "" if prev is None else round(abs(a - prev).mean(), 4), h]
                )
                prev = a
        for ext in ["nb", "png"]:
            shutil.copy(root / name / f"035.{ext}", out / f"{name}.{ext}")
        mov = out / f"{name}.mov"
        if not mov.exists():
            with TemporaryDirectory(dir=out) as work:
                temp = Path(work) / "frames.mov"
                subprocess.run(
                    common
                    + [
                        "-framerate",
                        "24",
                        "-i",
                        str(root / name / "%03d.png"),
                        "-vf",
                        "scale=out_color_matrix=bt709:out_range=tv",
                        *color_tags,
                        # prores_ks can leave the frame tags unspecified even with
                        # container tags set. Keep both in sync (13 = sRGB).
                        "-bsf:v",
                        "prores_metadata=color_primaries=bt709:color_trc=13:colorspace=bt709",
                        "-c:v",
                        "prores_ks",
                        "-profile:v",
                        "3",
                        "-pix_fmt",
                        "yuv422p10le",
                        "-threads",
                        "3",
                        str(temp),
                    ],
                    check=True,
                )
                # Set MOV colr separately. Some prores_ks builds reset the
                # stream tags even with correct per-frame metadata.
                subprocess.run(
                    common
                    + ["-i", str(temp), "-c:v", "copy", *color_tags, "-movflags", "+write_colr", str(mov)],
                    check=True,
                )
        records[name] = verify(mov, 60)
        print("file '" + str(mov) + "'", file=concat)
sheet.save(out / "frames.png")
mp4 = out / "light-in-motion.mp4"
if not mp4.exists():
    subprocess.run(
        common
        + [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(assembly),
            "-c:v",
            "libx264",
            *color_tags,
            "-crf",
            "13",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "3",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
records["preview"] = verify(mp4, 180)
(out / "verify.json").write_text(json.dumps(records, indent=2))
