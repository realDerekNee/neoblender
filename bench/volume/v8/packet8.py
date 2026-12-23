"""Use only the second prespecified non-integer camera positions. Never load development pixels."""

import session8 as s
from session8 import base, scenes
from pathlib import Path
import sys, json, hashlib, shutil, trial, review, new_refs


def freeze(tag, presets):
    d = base / tag
    stamp = (d / "source").read_text()
    assert len(stamp) == 64
    assert set(presets) == set(scenes)
    f = d / "freeze.json"
    data = dict(
        presets,
        source=stamp,
        volume_frames=hashlib.sha256((d / "volume_frames").read_bytes()).hexdigest(),
        set_id=1,
        times=new_refs.times[1],
    )
    if f.exists():
        assert json.loads(f.read_text()) == data
    else:
        with f.open("x") as fp:
            json.dump(data, fp, indent=2)


def native(tag):
    d = base / tag
    data = json.loads((d / "freeze.json").read_text())
    freeze(tag, {n: data[n] for n in scenes})
    for n in scenes:
        s.align(n)
        trial.run(tag, "anonymous", n, *data[n], 1, [2])


def issue(tag, dest):
    work = base / tag / "sealed"
    work.mkdir(exist_ok=True)
    pair = review.pair
    # review.write numbers sets from zero. Use the real file and timestamp of set 1.
    review.pair = lambda t, n, j: pair(t, n, 1)
    review.times = [new_refs.times[1]]
    if (work / "Blind-200.zip").exists():
        review.verify(work, tag, 1)
    else:
        review.write(work, tag, 1)
    package = work / "Blind-200.zip"
    assert (work / "review-key.csv").exists()
    assert not (dest / "review-key.csv").exists()
    out = dest / "Blind-R8-200.zip"
    if not out.exists():
        shutil.copyfile(package, out)
    assert out.read_bytes() == package.read_bytes()
    print("verified signature", hashlib.sha256(package.read_bytes()).hexdigest())


if __name__ == "__main__":
    mode, tag, *args = sys.argv[1:]
    if mode == "freeze":
        freeze(tag, json.loads(args[0]))
    elif mode == "render":
        native(tag)
    elif mode == "issue":
        issue(tag, Path(args[0]))
    else:
        raise ValueError(mode)
