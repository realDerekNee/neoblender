"""Compare every saved zoom panel with its exact source RGB pixels.

Run with Python 3.11+, Pillow and the raw output folder as the sole argument.
"""
import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SEEDS = (365, 2027, 7919)
BOUNDS = {
    "inside": (591, 354, 703, 486),
    "edge": (700, 277, 785, 489),
    "reflection": (495, 516, 785, 720),
}


def records(name):
    with (HERE / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def read(path, expected):
    with path.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == expected
    with Image.open(path) as im:
        assert im.size == (1280, 720)
        return im.convert("RGB")


def verify_sheet(path, frames, bounds):
    x0, y0, x1, y1 = bounds
    width, height = 2 * (x1 - x0), 2 * (y1 - y0)
    cell = max(170, width) + 6
    with Image.open(path) as sheet:
        assert sheet.mode == "RGB" and sheet.size == (len(frames) * cell, height + 40)
        for i, source in enumerate(frames):
            left = i * cell + (cell - width) // 2
            got = sheet.crop((left, 36, left + width, 36 + height))
            exact = source.crop(bounds).resize((width, height), Image.Resampling.NEAREST)
            assert got.tobytes() == exact.tobytes(), (path, i)


def inputs(raw, batch, code, scene):
    reference, = [r for r in records("sources.csv") if r["scene"] == scene]
    data = {"ref": read(raw / (scene + ".png"), reference["reference_png_sha"])}
    for row in records(batch + "-frames.csv"):
        if row["scene"] == scene:
            image, = (raw / batch / code / row["run"]).glob("*.png")
            data[row["run"]] = read(image, row["png_sha256"])
    return data


def check(raw):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    for batch, name in (("two", "speaker-led.png"), ("stock", "stock-led.png")):
        data = inputs(raw, batch, "s", "speaker_light")
        top = [data[arm] for arm in ("ref", "cy-0", "plain-2027", "focus-2027", "fine-2027")]
        verify_sheet(HERE / name, top, (454, 53, 650, 129))
    for variant in records("crops.csv"):
        prefix, batch, arm = (variant[k] for k in ("tag", "batch", "arm"))
        data = inputs(raw, batch, "p", "perfume_glass")
        refs = [data["ref"], data["cy-0"]]
        candidates = [data[f"{arm}-{seed}"] for seed in SEEDS]
        for name, box in BOUNDS.items():
            verify_sheet(HERE / f"{prefix}-{name}.png", refs + candidates, box)
        if variant["full"] == "yes":
            for seed, frame in zip(SEEDS, candidates):
                verify_sheet(HERE / f"{prefix}-perfume-{seed}.png",
                             refs + [data[f"base-{seed}"], frame], (490, 224, 790, 720))
        print(f"{prefix} verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    check(parser.parse_args().raw)
