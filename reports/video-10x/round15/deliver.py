"""Select a single immutable R8 renderer and share one measured delivery protocol with R14."""

import json
import shutil
import sys
from baseline import d, docs, work, ticket
# R14 imports this name from __main__.
from run14 import oldrun  # noqa: F401
import driver
import deliver14 as stream

stream.render = driver.render
assert stream.r == work and stream.p == docs and stream.ticket is ticket
b = d.b


def freeze(name, verify):
    assert name.isalnum()
    build = docs / f"{name}-build.json"
    info = b.read(build)
    assert info["head"] == b.read(docs / "base-build.json")["head"]
    assert info["parent"] == b.digest(docs.parent / "round14/r8/candidate-build.json")
    assert all(b.digest(docs / f) == h for f, h in info["generator"].items())
    assert info["adapter"] == b.digest(docs.parent / "round14/pre14.py")
    files = [
        "baseline.py",
        "driver.py",
        "deliver.py",
        "PLAN.md",
        "offline15.py",
        "evaluate.py",
        "base-build.json",
        "candidate-build.json",
        "../round14/run14.py",
        "../round14/deliver14.py",
        "../round14/pre14.py",
        "../round14/observed14.py",
        "../round14/score14.py",
        "../round13/counts13.py",
        "../round12/inputs.json",
        "../round10/bench.py",
        "../round9/grade9.py",
        *info["generator"],
    ]
    target, record, receipt = work / "candidate", docs / "candidate-build.json", docs / "frozen.json"
    if not verify:
        assert not any(f.exists() for f in (target, record, receipt))
        assert b.digest(work / name) == info["exe"]
        shutil.copyfile(build, record)
        shutil.copy2(work / name, target)
    assert b.read(record) == info
    entry = dict(selection=name, exe=info["exe"], code={f: b.digest(docs / f) for f in files})
    if not verify:
        with receipt.open("x") as f:
            print(json.dumps(entry, indent=2), file=f)
    assert b.read(receipt) == entry
    print(name, info["still"], info["moving"], entry["exe"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ("--freeze", "--verify"):
        freeze(sys.argv[2], sys.argv[1] == "--verify")
    else:
        freeze(b.read(docs / "frozen.json")["selection"], True)
        for key in sys.argv[1:]:
            assert key in d.keys and not (docs / (key + ".json")).exists()
            stream.film(key)
