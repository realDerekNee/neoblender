"""Score native exports in the same units as round 7. Never called by the renderer."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r8"
sys.path.insert(0, str(p.parent / "round7"))
from gate7 import compare, save, table, native  # noqa: E402,F401
import assess6  # noqa: E402


def attempt(tag, scene, i):
    runs = [
        x
        for x in map(json.loads, (p / (tag + ".jsonl")).read_text().splitlines())
        if x["scene"] == scene and x["frame"] == i
    ]
    (ok,) = [x for x in runs if not x["errors"]]
    assert ok["code"] == 0 and ok["output"]["frames"] == 1
    return ok, sum(x["wall"] for x in runs if x["errors"])


def count_paths(variant, row, emit):
    # Each job is one quadrant of one optical sheet. Classifier rays are
    # timed but do not contribute radiance to these counts.
    a, b, c, n = row
    if variant.startswith(("defer", "native", "wide", "linear", "even", "silk")):
        fallback = int("".join(k for k in variant if k.isdigit()))
        scale = fallback // 4 if emit else 0
        assert c % 4 == 0
    elif variant in ("bank", "steady", "span3"):
        scale = 3
    elif variant == "audit":
        scale = 4
    else:
        scale = 2
    assert a + 2 * b + scale * c == n and n > 0, (variant, row, emit)


def timing(tag, scene, i):
    rec, failed = attempt(tag, scene, i)
    (e,) = rec["events"]
    (o,) = e["outputs"]
    assert e["start"] == i - e["radius"] and o["frame"] == i
    paths = e["path_seconds"]
    assert len(paths) == 2 * e["radius"] + 1 == len(e["bins"]) == len(e["extras"])
    assert e["packet_bytes"] == e["primary_bytes"] + sum(e["secondary_bytes"])
    for j, ((a, b, c, n), mixed) in enumerate(zip(e["bins"], e["extras"])):
        lower = 1 if rec["variant"] in ("facet", "mesh", "tile", "span", "span3") else 2
        assert 1920 * 1080 * lower <= a + b + c - mixed <= 1920 * 1080 * 4
        allocated = e["secondary_bytes"][(e["start"] + j) % len(paths)]
        assert 0 <= allocated - 1920 * 1080 * 16 - 40 * mixed < 2**20
        count_paths(rec["variant"], (a, b, c, n), j == e["radius"])
    # A cold probe only needs fresh fallback samples at the requested output.
    # Amortize the reusable work alone. Charge a full new repair on every frame.
    refresh = sum(e.get("refresh", []))
    correction = refresh * (1 - 1 / len(paths))
    extra = 0
    if refresh:
        assert sum(t > 0 for t in e["refresh"]) == 1 and e["refresh"][e["radius"]] > 0
        a, b, c, n = e["bins"][e["radius"]]
        extra = (n - a - 2 * b) * (1 - 1 / len(paths))
    return dict(
        path=mean(paths) + correction,
        geometry=mean(e["visibility_seconds"]),
        resolve=o["resolve"],
        post=o["total"] - o["resolve"],
        fixed=rec["wall"] - sum(paths) - o["total"],
        failed=failed,
        cold=rec["wall"] + failed,
        ring=e["packet_bytes"],
        spp=(mean(b[3] for b in e["bins"]) + extra) / (1920 * 1080),
    )


def pixels(tag, scene, i, archive=False):
    rec, _ = attempt(tag, scene, i)
    file = (r / tag / rec["name"]).with_suffix(".rgba")
    if archive:
        key = tag + "/" + file.stem + ".png"
        found = []
        for archive_file in sorted(p.glob("native-*.zip")):
            with ZipFile(archive_file) as z:
                if key in z.namelist():
                    found.append(z.read(key))
        (blob,) = found
        data = Image.open(BytesIO(blob)).convert("RGBA").tobytes()
    else:
        data = file.read_bytes()
    assert sha256(data).hexdigest() == rec["rgba"]
    return np.frombuffer(data, "u1").reshape(1080, 1920, 4)[:, :, :3]


def check(tag, scene, verify=False):
    frames, result = compare(scene, tag, lambda *args: pixels(*args, archive=verify), timing)
    print("seconds", *(round(result[k], 5) for k in ("path", "resolve", "post", "estimated", "spp")))
    for path, rows in [(p / (tag + "-gate.csv"), [result]), (p / (tag + "-poses.csv"), frames)]:
        if verify:
            for a, b in zip(table(path), rows, strict=True):
                for k, v in b.items():
                    assert a[k] == str(v) or abs(float(a[k]) - v) < 1e-6
        else:
            save(path, rows)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "--pack":
        groups = [table(f)[0] for f in sorted(p.glob("*-gate.csv"))]
        groups.append(dict(scene="classroom", tag="mixed"))
        index, used = 1, 0
        for item in groups:
            scene, tag = item["scene"], item["tag"]
            for i in assess6.cases[scene]:
                frame = pixels(tag, scene, i)
                rec, _ = attempt(tag, scene, i)
                stream = BytesIO()
                Image.fromarray(frame).save(stream, "PNG")
                data = stream.getvalue()
                if used + len(data) > 38 * 1024 * 1024:
                    index += 1
                    used = 0
                with ZipFile(p / f"native-{index}.zip", "a" if used else "w") as z:
                    z.writestr(tag + "/" + Path(rec["name"]).stem + ".png", data)
                used += len(data)
    elif sys.argv[1] == "--verify":
        for i in assess6.cases["classroom"]:
            pixels("mixed", "classroom", i, True)
        for file in sorted(p.glob("*-gate.csv")):
            (item,) = table(file)
            check(item["tag"], item["scene"], True)
    else:
        for tag in sys.argv[2:]:
            check(tag, sys.argv[1])
