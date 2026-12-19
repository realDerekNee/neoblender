"""Decode the proof reels, independently recompute the R9 problem regions and verify evidence hashes."""

from grade10 import p, old, new, reg, read, sha, frames, references, g, table
import numpy as np
from PIL import Image
import subprocess as sp
import json


def movie(file):
    meta = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,pix_fmt,codec_name,duration,nb_frames",
                "-of",
                "json",
                file,
            ]
        )
    )
    (v,) = meta["streams"]
    assert [v[x] for x in ("width", "height", "r_frame_rate", "pix_fmt", "codec_name", "nb_frames")] == [
        1920,
        1080,
        "24/1",
        "yuv420p",
        "h264",
        "240",
    ]
    assert abs(float(v["duration"]) - 10) < 0.00001
    sp.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "3", "-xerror", "-i", file, "-f", "null", "-"],
        check=True,
    )


def regions(key):
    reference = references(key, True)
    entries = [r for r in table(p / "regions.csv") if r["key"] == key]
    count = 0
    for i, group in enumerate(
        zip(*(frames(f) for f in [old / f"{key}.mp4", p / f"{key}-64.mp4", p / f"{key}.mp4"]), strict=True)
    ):
        for row in entries:
            if i != int(row["frame"]):
                continue
            count += 1
            zone = {
                "last_column": np.s_[:, -1:],
                "right320": np.s_[:, 1600:],
                "bottom_left": np.s_[720:, :640],
            }[row["region"]]
            target = g.assess6.luma(reference[i][zone].astype("f"))
            for name, rgb in zip(("before", "native", "guarded"), group, strict=True):
                error = g.assess6.luma(rgb[zone].astype("f")) - target
                assert abs(np.mean(abs(error), dtype="f8") - float(row[name])) < 1e-6
            assert int(row["different_values"]) == np.count_nonzero(group[1][zone] != group[2][zone])
    assert count == 2


if __name__ == "__main__":
    for key in new + reg:
        movie(p / f"{key}-comparison.mp4")
        with Image.open(p / f"{key}-still.png") as im:
            assert im.size == (1920, 1080)
            im.verify()
        if key in ("traffic", "pavilion"):
            regions(key)
            with Image.open(p / f"{key}-detail.png") as im:
                assert im.size == (1920, 1080)
                im.verify()
        if key in reg:
            assert (
                read(key + ".json")["inputs"]
                == json.loads((old / "inputs.json").read_text())[key]["inputs"]
            )
        print(key, "ok", flush=True)
    movie(p / "edges-slow.mp4")
    movie(p / "flashes.mp4")
    movie(p / "tail-slow.mp4")
    print("edges-slow, flashes and tail-slow ok")
    frozen = read("freeze.json")
    for name, h in frozen["sources"].items():
        assert sha(p / name) == h
