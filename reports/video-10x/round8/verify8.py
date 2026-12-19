"""Recompute the preflights, optical ablations and film scores using only committed files."""

import json
from pathlib import Path
import subprocess as sp
import sys
from PIL import Image

p = Path(__file__).resolve().parent


def checksum(file):
    with file.open("rb") as inp:
        import hashlib

        return hashlib.file_digest(inp, "sha256").hexdigest()


def check(script, *args):
    sp.run([sys.executable, p / (script + ".py"), *args, "--verify"], check=True, cwd=p)


def video(path, n):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
        "-of",
        "json",
        path,
    ]
    (s,) = json.loads(sp.check_output(cmd))["streams"]
    assert (
        s["codec_name"],
        s["width"],
        s["height"],
        s["pix_fmt"],
        s["r_frame_rate"],
        int(s["nb_frames"]),
    ) == ("h264", 1920, 1080, "yuv420p", "24/1", n), path
    sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)


def verify():
    assert __debug__, "Do not disable Python assertions"
    manifest = (p / "SHA256SUMS").read_text().splitlines()
    names = set()
    for line in manifest:
        digest, name = line.split("  ", 1)
        assert name == Path(name).name and name not in names and checksum(p / name) == digest, name
        names.add(name)
    assert {
        f.name
        for f in p.iterdir()
        if f.is_file()
        and f.suffix in (".zip", ".npz", ".csv", ".mp4", ".png", ".json", ".jsonl", ".py", ".md")
    } == names
    check("gate8")
    check("diagnose8")
    tags = {}
    for f in sorted(p.glob("*-video.json")):
        item = json.loads(f.read_text())
        tag = item["tag"]
        tags[tag] = item
        assert f.name == tag + "-video.json" and checksum(p / (tag + ".mp4")) == item["sha256"]
        check("film8", tag)
    for item in sorted(p.glob("*-edges.csv")):
        check("edges8", item.name.removesuffix("-edges.csv"))
    check("ledger8")
    for tag in tags:
        if tag + "_retry" in tags:
            check("joins8", tag)
    reviews = set()
    for f in sorted(p.glob("*-review.json")):
        item = json.loads(f.read_text())
        name = item["file"]
        assert f.name == name + "-review.json" and item["tag"] in tags
        spans = item["restarts"]
        assert item["frames"] == (96 * len(spans) if spans else 240)
        if spans:
            saved = {x["first"] for x in tags[item["tag"]]["attempts"]}
            assert all(frame in saved and a <= frame < a + 24 for a, frame in spans)
            assert 120 in [frame for _, frame in spans]
        video(p / (name + ".mp4"), item["frames"])
        reviews.add(name)
    for still in p.glob("*.png"):
        with Image.open(still) as img:
            assert img.size == (1920, 1080)
            img.verify()
    assert set(tags) | reviews == {f.stem for f in p.glob("*.mp4")}
    print("verified", len(names), "files", len(tags), "complete deliveries", len(reviews), "comparisons")


if __name__ == "__main__":
    verify()
