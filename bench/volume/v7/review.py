"""Issue a new blind packet without opening either source for visual inspection.
All assignments stay outside the archive and all image sizes are matched per pair."""

from pathlib import Path
from io import BytesIO
import csv, json, zipfile, hashlib, secrets, sys
from PIL import Image
from references import root, names
from new_refs import k, crops, times
from slot import base, v
from evidence import table, load

digest = lambda a: hashlib.sha256(a).hexdigest()


def rgb(p):
    with Image.open(p) as im:
        assert im.size == (1920, 1080)
        return Image.frombytes("RGB", im.size, im.convert("RGB").tobytes())


def encode(im):
    out = BytesIO()
    im.save(out, format="PNG", compress_level=0, optimize=False)
    return out.getvalue()


def zoom(im, x, y):
    return im.crop((x, y, x + 384, y + 216)).resize((768, 432), Image.Resampling.NEAREST)


def pair(tag, n, j):
    d = base / tag / "anonymous" / n
    ref = root / "hero" / k(n, j)
    assert (ref / (k(n, j) + ".nb")).read_bytes() == (d / f"{j:03d}.nb").read_bytes()
    assert [r["seed"] for r in load(ref / "timings.jsonl")] == [117 + i * 7919 for i in range(8)]
    return {"Cycles": ref / "reference-2048.png", "NeoBlender": d / f"{j:03d}.png"}


def write(out, tag, num):
    assert (base / tag / "freeze.json").is_file()
    items = [(n, j) for j in range(num) for n in names]
    rng = secrets.SystemRandom()
    rng.shuffle(items)
    dst = out / "Blind-200.zip"
    assert not dst.exists() and not (out / "review-key.csv").exists()
    answers = []
    with zipfile.ZipFile(dst, "x", compression=zipfile.ZIP_STORED) as z:

        def put(name, b):
            z.writestr(zipfile.ZipInfo(name), b)

        html = (v / "review.html").read_text().replace("GROUP_COUNT", str(len(items)))
        put("index.html", html.encode())
        put(
            "README.txt",
            (
                "解压后在电脑打开 index.html。离线作答，无需网络。\n"
                "每组两张来自相同机位，一张 Cycles 2048 spp，一张 NeoBlender。左右独立随机。\n"
                "先看两处 200% 局部，再看全图。难以区分可以如实选择。\n"
                "也可以用看图软件以 100% 比例打开各组 PNG。01、02 是已经放大两倍的局部，full 是原图。\n"
                "记录组号、判断、偏好和原因。请独立完成后再核对答案。\n"
            ).encode(),
        )
        for order, (n, j) in enumerate(items, 1):
            group = f"{order:02d}"
            choices = list(pair(tag, n, j).items())
            rng.shuffle(choices)
            for side, (source, path) in zip("AB", choices):
                im = rgb(path)
                payload = encode(im)
                put(f"{group}/{side}-full.png", payload)
                for t, (x, y) in enumerate(crops[n], 1):
                    put(f"{group}/{side}-{t:02d}.png", encode(zoom(im, x, y)))
                answers.append(
                    dict(
                        group=group,
                        side=side,
                        source=source,
                        scene=n,
                        set_id=j,
                        phase=times[j][n],
                        sha256=digest(payload),
                        original_sha=digest(path.read_bytes()),
                    )
                )
    table(out / "review-key.csv", answers)
    verify(out, tag, num)


def verify(out, tag, num):
    with (out / "review-key.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * len(names) * num
    assert {(r["scene"], int(r["set_id"]), r["source"]) for r in rows} == {
        (n, j, engine) for n in names for j in range(num) for engine in ("NeoBlender", "Cycles")
    }
    counts = []
    with zipfile.ZipFile(out / "Blind-200.zip") as z:
        assert len(z.namelist()) == 2 + 6 * len(names) * num and z.testzip() is None
        for i in range(1, len(names) * num + 1):
            group = f"{i:02d}"
            which = [r for r in rows if r["group"] == group]
            assert len(which) == 2 and {r["side"] for r in which} == set("AB")
            assert len({(r["scene"], r["set_id"]) for r in which}) == 1
            for r in which:
                n = r["scene"]
                side = r["side"]
                path = pair(tag, n, int(r["set_id"]))[r["source"]]
                assert digest(path.read_bytes()) == r["original_sha"]
                actual = rgb(path)
                for suf, expected in [
                    ("full", actual),
                    ("01", zoom(actual, *crops[n][0])),
                    ("02", zoom(actual, *crops[n][1])),
                ]:
                    entry = f"{group}/{side}-{suf}.png"
                    payload = z.read(entry)
                    if suf == "full":
                        assert digest(payload) == r["sha256"]
                    with Image.open(BytesIO(payload)) as im:
                        assert not im.info and im.mode == "RGB"
                        assert im.size == expected.size and im.tobytes() == expected.tobytes()
                    assert len(payload) == z.getinfo(f"{group}/A-{suf}.png").file_size
                    counts.append(len(payload))
    print(
        "verified",
        len(names) * num,
        "pairs and",
        len(counts),
        "RGB images including two exact 200% views per side",
    )


if __name__ == "__main__":
    if "--available" in sys.argv:
        # In a time-limited run a partial packet is distinct from the planned set.
        # Use every completed pair, fixed by file presence, with no score-based selection.
        out = Path(sys.argv[2])
        assert int(sys.argv[4]) == 1
        archive = out / "packet-coverage.json"
        if sys.argv[1] == "write":
            complete = [
                n
                for n in names
                if (root / "hero" / k(n, 0) / "reference-2048.png").exists()
                and (base / sys.argv[3] / "anonymous" / n / "000.png").exists()
            ]
            assert complete
            with archive.open("x") as stream:
                json.dump(dict(scenes=complete, complete_set=len(complete) == len(names)), stream, indent=2)
        names = tuple(json.loads(archive.read_text())["scenes"])
    (verify if sys.argv[1] == "verify" else write)(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
