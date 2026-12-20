"""Compare actual output bytes across ports, separately from within-version image quality."""

import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np

docs = Path(__file__).resolve().parent
sys.path.insert(0, str(docs.parent))
from score14 import q  # noqa: E402


def stream(folder, tag):
    movie = folder / (tag + ".mp4")
    info = json.loads(movie.with_suffix(".json").read_text())
    assert q.sha(movie) == info["sha"]
    before = [f for g in info["groups"] for f in g["frames"]]
    assert [r["frame"] for r in before] == list(range(240))
    obs = q.table(folder / (tag + "-observed.csv"))
    digests = {int(r["frame"]): r["decoded_sha"] for r in obs}
    assert len(digests) == 20
    for f, rgb in zip(before, q.frames(movie), strict=True):
        assert rgb.shape == (1080, 1920, 3) and rgb.dtype == np.uint8
        i = f["frame"]
        if i in digests:
            assert sha256(rgb.tobytes()).hexdigest() == digests[i]
        yield f["sha"], rgb


def index(folder, name):
    rows = q.table(folder / ("attic-" + name + ".csv"))
    return {int(r["frame"]): r for r in rows}


def counts(folder):
    data = json.loads((folder / "attic.json").read_text())
    rows = {}
    for job in data["jobs"]:
        if not job["finished"]:
            continue
        counters = job["counters"]
        assert len(counters) == 2 * job["finished"]
        for offset, (g, image) in enumerate(zip(counters[::2], counters[1::2], strict=True)):
            assert g["kind"] == "guide" and image["kind"] == "observed"
            assert g["wrong"] == image["wrong"] == 0
            i = job["first"] + offset
            assert i not in rows
            rows[i] = (g["done"], g["hist"], image["done"], image["hist"])
        assert sum(x["done"] for x in counters) == job["paths"]
    return rows


def compare(a, b, tag):
    equal_input = equal_image = largest = errors = 0
    diff_frames = []
    for i, ((ah, ai), (bh, bi)) in enumerate(zip(stream(a, tag), stream(b, tag), strict=True)):
        equal_input += int(ah == bh)
        if np.array_equal(ai, bi):
            equal_image += 1
        else:
            delta = np.abs(ai.astype("i2") - bi)
            errors += int(delta.sum())
            largest = max(largest, int(delta.max()))
            diff_frames.append(i)
    assert equal_image + len(diff_frames) == 240
    ref_a, ref_b = index(a, "references"), index(b, "references")
    assert ref_a.keys() == ref_b.keys() and len(ref_a) == 20
    same_counts = ""
    if tag == "attic":
        ca, cb = counts(a), counts(b)
        assert set(ca) == set(cb) == set(range(240))
        same_counts = sum(ca[i] == cb[i] for i in ca)
    return dict(
        stream=tag,
        same_reference_png=sum(ref_a[i] == ref_b[i] for i in ref_a),
        same_count_rows=same_counts,
        same_source_frames=equal_input,
        same_decoded_frames=equal_image,
        first_decoded_difference=diff_frames[0] if diff_frames else "",
        max_rgb_difference=largest,
        mean_abs_rgb_difference=errors / (240 * 1920 * 1080 * 3),
    )


if __name__ == "__main__":
    pairs = (("R6", docs.parent), ("R7", docs.parent / "r7"), ("R8", docs))
    result = []
    for (prev, a), (now, b) in zip(pairs, pairs[1:]):
        for tag in ("attic-64", "attic"):
            result.append(dict(previous=prev, current=now, **compare(a, b, tag)))
            print(result[-1], flush=True)
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    output = docs / "identity.csv"
    if "--verify" in sys.argv:
        assert output.read_text() == buf.getvalue()
    else:
        output.write_text(buf.getvalue())
