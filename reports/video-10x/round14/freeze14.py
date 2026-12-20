"""Freeze the tested program, shared settings, delivery driver and evaluator before the first final take."""

import sys
from run14 import b, p, r, scene, keys


def freeze(pilot):
    test = b.read(p / (pilot + "-tests.json"))
    seal = b.read(p / (pilot + "-build.json"))
    source = r / pilot
    assert b.digest(source) == seal["exe"] == test["exe"]
    assert {j["k"] for j in test["cases"]} == set(keys)
    for k in keys:
        scene(k)
        assert not (r / k).exists()
    for file, h in b.read(p / "base-build.json")["src"].items():
        assert b.digest(p.parents[2] / file) == h
    code = {
        file.name: b.digest(file)
        for file in p.iterdir()
        if file.suffix in (".metal", ".rs", ".py") or file.name == "PLAN.md"
    }
    prefs = ("linear", "spatial", "variance", "quality")
    record = dict(
        exe=seal["exe"], selection=pilot, features={k: seal.get(k, False) for k in prefs}, code=code
    )
    assert not any((p / f).exists() for f in ("candidate-build.json", "frozen.json"))
    with (r / "candidate").open("xb") as file:
        file.write(source.read_bytes())
    (r / "candidate").chmod(0o755)
    b.save(p / "candidate-build.json", seal)
    b.save(p / "frozen.json", record)


if __name__ == "__main__":
    freeze(sys.argv[1])
