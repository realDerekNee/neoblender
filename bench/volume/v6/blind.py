"""Prepare the locked 39-frame A/B sample. Keep answers separate from sheets and archive."""

from pathlib import Path
from io import BytesIO
import csv, hashlib, sys, zipfile
from PIL import Image, ImageDraw
import review_pack
from evidence import font, table
from references import root, base, names, frames, key


def archive(out, tag, active):
    review_pack.output_folder = "../vol6/" + tag
    review_pack.pack(out, active)


def verify(out, tag, active):
    count = len(active)
    with (out / "review-key.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count * 2
    assert {(r["scene"], int(r["frame"]), r["source"]) for r in rows} == {
        (n, i, v) for n, i in active for v in ("native", "cycles")
    }
    with zipfile.ZipFile(out / f"Review-{count}.zip") as z:
        assert len(z.namelist()) == 1 + 4 * count
        for i in range(1, 1 + count):
            pair = [r for r in rows if int(r["pair"]) == i]
            assert {r["letter"] for r in pair} == set("AB")
            assert len({(r["scene"], r["frame"], r["x"], r["y"]) for r in pair}) == 1
            assert {r["source"] for r in pair} == {"native", "cycles"}
            for r in pair:
                n, j = r["scene"], int(r["frame"])
                path = (
                    root / "hero" / key(n, j) / "reference-2048.png"
                    if r["source"] == "cycles"
                    else base / "../vol6" / tag / n / f"{j-1:03d}.png"
                )
                prefix = f"{i:02d}/" + r["letter"]
                im = Image.open(path).convert("RGB")
                orig = z.read(prefix + ".png")
                assert hashlib.sha256(orig).hexdigest() == r["sha256"]
                raw = Image.open(BytesIO(orig))
                assert not raw.info and raw.size == (1920, 1080) and raw.tobytes() == im.tobytes()
                x, y = int(r["x"]), int(r["y"])
                sample = im.crop((x, y, x + 384, y + 216)).resize((768, 432), Image.Resampling.NEAREST)
                cut = Image.open(BytesIO(z.read(prefix + "-200.png")))
                assert not cut.info and cut.size == (768, 432) and sample.tobytes() == cut.tobytes()
    print(f"All {count} pairs checked against the two original full frames and 2x pixel replication.")


def sheets(out, count):
    pages = (count + 2) // 3
    d = out / "anonymous"
    d.mkdir(exist_ok=True)
    head, body, small = font(27, True), font(24, True), font(18, False)
    with zipfile.ZipFile(out / f"Review-{count}.zip") as z:
        for page in range(pages):
            rows = min(3, count - page * 3)
            canvas = Image.new("RGB", (1644, 146 + 454 * rows), "#0f1319")
            draw = ImageDraw.Draw(canvas)
            draw.text((25, 20), "匿名对照    /    200%", fill="#eef2f4", font=head)
            draw.text(
                (1616, 20), f"{page+1:02d}    /    {pages:02d}", anchor="ra", fill="#a2adb9", font=head
            )
            draw.text(
                (25, 65),
                "请按原尺寸查看。每组独立随机，选出你认为来自 Cycles 的一侧，记录信心与理由。",
                fill="#bdc5cd",
                font=small,
            )
            for row in range(rows):
                i = page * 3 + row + 1
                y = 144 + row * 454
                draw.text((16, y + 194), f"{i:02d}", font=body, fill="#a2adb9")
                for letter, x in zip("AB", (60, 850)):
                    if not row:
                        draw.text((x + 384, 102), letter, font=body, anchor="ma", fill="#98dccc")
                    img = Image.open(BytesIO(z.read(f"{i:02d}/{letter}-200.png")))
                    canvas.paste(img, (x, y))
            canvas.save(d / f"{page+1:02d}.png", compress_level=3)
    table(
        d / "scores-blank.csv",
        [dict(pair=i, cycles="", confidence="", reason="") for i in range(1, 1 + count)],
    )
    with zipfile.ZipFile(out / "Anonymous-200.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for f in sorted(d.glob("*.png")) + [d / "scores-blank.csv"]:
            z.write(f, f.name)
        assert len(z.namelist()) == pages + 1


def unblind(out, guesses):
    with (out / "review-key.csv").open() as f:
        keyrows = {int(r["pair"]): r for r in csv.DictReader(f) if r["source"] == "cycles"}
    count = len(keyrows)
    with guesses.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count and {int(r["pair"]) for r in rows} == set(range(1, 1 + count))
    for r in rows:
        ans = keyrows[int(r["pair"])]
        assert r["cycles"] in ("A", "B")
        r.update(scene=ans["scene"], frame=ans["frame"], correct=ans["letter"] == r["cycles"])
    for n in names:
        print(
            n, sum(r["correct"] for r in rows if r["scene"] == n), "/", sum(r["scene"] == n for r in rows)
        )
    print("total", sum(r["correct"] for r in rows), "/", count)
    table(out / "review-scored.csv", rows)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    tag = sys.argv[2]
    tasks = sys.argv[3:]
    active = {(n, i) for n in names for i in frames}
    if tasks and tasks[0] == "--checkpoint":
        tasks = tasks[1:]
        with (out / "proof/index.csv").open() as f:
            present = {(r["scene"], int(r["frame"])) for r in csv.DictReader(f) if r["complete"] == "True"}
        assert present and present < active
        active = present
    for task in tasks:
        if task == "archive":
            archive(out, tag, active)
        elif task == "verify":
            verify(out, tag, active)
        elif task == "sheets":
            sheets(out, len(active))
        else:
            unblind(out, Path(task))
