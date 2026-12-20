"""An internal forced choice on the 200% crops. Independent order from the user archive.

Use prepare while long renders proceed. Record all guesses before score.
Each page is immutable and must be scored before generating the next batch.
"""

from pathlib import Path
import csv, hashlib, secrets, sys
from PIL import Image, ImageDraw
from evidence import font, table
from audit import crops
from plates import regions
from references import base, root, names, frames, key


def read(p):
    if not p.is_file():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def prepare(d, tag, finish=False):
    d.mkdir(exist_ok=True, parents=True)
    manifest = d / "assignment.csv"
    entries = read(manifest)
    guesses = read(d / "guesses.csv")
    assert len(entries) == len(guesses) and len(entries) % 3 == 0
    used = {(r["scene"], int(r["frame"])) for r in entries}
    valid = [
        (n, i)
        for n in names
        for i in frames
        if (root / "hero" / key(n, i) / "holdout.png").is_file() and (n, i) not in used
    ]
    secrets.SystemRandom().shuffle(valid)
    while len(valid) >= 3 or (finish and valid):
        page = len(entries) // 3 + 1
        rows = valid[:3]
        valid = valid[3:]
        image = Image.new("RGB", (1584, 456 * len(rows) + 46), "#16181b")
        draw = ImageDraw.Draw(image)
        for c, x in zip("AB", [406, 1183]):
            draw.text((x, 7), c, fill="#d7e0e7", font=font(24, True), anchor="ma")
        for i, (n, f) in enumerate(rows):
            pair = len(entries) + 1
            xy = regions[n][0]
            paths = [
                base / "../vol6" / tag / n / f"{f-1:03d}.png",
                root / "hero" / key(n, f) / "reference-2048.png",
            ]
            bit = secrets.randbelow(2)
            if bit:
                paths.reverse()
            for x, p in zip((23, 800), paths):
                image.paste(crops(p, xy, 384, 216), (x, 46 + i * 456))
            draw.text((1, 250 + i * 456), f"{pair:02d}", fill="#e5eaf2", font=font(14, True))
            entries.append(
                dict(pair=pair, scene=n, frame=f, cycles="AB"[1 - bit], page=page, x=xy[0], y=xy[1])
            )
        target = d / f"{page:02d}.png"
        with target.open("xb") as f:
            image.save(f, format="PNG", compress_level=3)
        print(target)
    if entries:
        table(manifest, entries)


def record(d, answers):
    p = d / "guesses.csv"
    guesses = read(p)
    for text in answers:
        side, confidence, reason = text.split("/", 2)
        assert side in ("A", "B") and confidence in ("高", "中", "低")
        guesses.append(dict(pair=len(guesses) + 1, guess=side, confidence=confidence, reason=reason))
    assert len(guesses) <= len(read(d / "assignment.csv"))
    table(p, guesses)
    print("recorded", len(guesses), hashlib.sha256(p.read_bytes()).hexdigest())


def score(d, out):
    guesses = read(d / "guesses.csv")
    entries = read(d / "assignment.csv")
    observed = read(out / "timing.csv")
    assert {(r["scene"], r["frame"]) for r in entries} == {(r["scene"], r["frame"]) for r in observed}
    assert len(guesses) == len(entries) == len(observed)
    for g, r in zip(guesses, entries):
        assert g["pair"] == r["pair"]
        r.update(**g, correct=r["cycles"] == g["guess"])
    table(out / "internal-review.csv", entries)
    for n in (*names, "all"):
        a = [r for r in entries if n == "all" or r["scene"] == n]
        print(n, sum(r["correct"] for r in a), "/", len(a))


if __name__ == "__main__":
    d = Path("target/vol6/inspection")
    if sys.argv[1] == "prepare":
        prepare(d, sys.argv[2], "finish" in sys.argv)
    elif sys.argv[1] == "record":
        record(d, sys.argv[2:])
    elif sys.argv[1] == "score":
        score(d, Path(sys.argv[2]))
