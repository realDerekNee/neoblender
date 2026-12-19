"""Separate comparison reels for the preflight-selected developer subset."""

from pathlib import Path
import json
import sys
import subprocess as sp

here = Path(__file__).resolve().parent
p = here.parent
sys.path.insert(0, str(p / "review"))
import reel as v  # noqa: E402

v.scenes = {
    "flacon": (
        "04",
        "金属瓶  ·  开发片",
        "原尺寸高差异区域",
        "Italian Flat    /    Flavio Della Tommasa    /    CC BY    ·    改编",
    ),
    "ship": (
        "05",
        "飞船  ·  开发片",
        "座舱金属边",
        "Race Spaceship    /    Alessandro Chiffi & ONdata Studio    /    CC BY    ·    改编",
    ),
}


def execute(k):
    origin = (836, 306) if k == "ship" else None
    starts = (6, 93, 189) if k == "ship" else (6, 93, 216)
    crop = v.regular(k, origin, starts)
    (here / (k + "-crop.json")).write_text(json.dumps(dict(detail=crop, slow_start=starts)) + "\n")
    for category, count in [("comparison", 240), ("slow", 288)]:
        path = p / f"{k}-{category}.mp4"
        info = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=width,height,nb_frames,r_frame_rate",
                    "-of",
                    "json",
                    path,
                ]
            )
        )
        (z,) = info["streams"]
        assert (z["width"], z["height"], z["r_frame_rate"], int(z["nb_frames"])) == (
            1920,
            1080,
            "24/1",
            count,
        )
        sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)


if __name__ == "__main__":
    for key in sys.argv[1:] or v.scenes:
        execute(key)
