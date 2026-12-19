"""Pin the checked-in protocol and the two binaries before the first blind preflight."""

import subprocess as sp
from time import time
from bench import p, root, digest, stock, inputs, save, r, read
from paths import binary

files = [
    "PLAN.md",
    "SOURCES.md",
    "inputs.json",
    "scenes.py",
    "stock.sh",
    "sink.py",
    "bench.py",
    "paths.py",
    "guard.py",
    "recovery.py",
    "test_guard.py",
    "ref10.py",
    "grade10.py",
    "freeze.py",
]
keys = ["grove", "flacon", "carom"]


def verify():
    record = read(p / "freeze.json")
    assert digest(stock) == record["stock"] and digest(binary) == record["binary"]
    for file, value in record["sources"].items():
        assert digest(p / file) == value
    for key in keys:
        inputs(key)


if __name__ == "__main__":
    assert not (p / "freeze.json").exists()
    assert not any((r / f"{k}{s}").exists() for k in keys for s in ("-64", "-ref256"))
    assert not any((r / ("out-" + k)).exists() for k in keys)
    assert all(not (p / f"{k}{s}.mp4").exists() for k in keys for s in ("-64", ""))
    for f in files:
        assert (p / f).read_bytes() == sp.check_output(
            ["git", "show", "HEAD:" + str((p / f).relative_to(root))], cwd=root
        )
    sp.run(["git", "diff", "--exit-code", "HEAD", "--", "crates"], cwd=root, check=True)
    save(
        p / "freeze.json",
        dict(
            at=time(),
            commit=sp.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            stock=digest(stock),
            binary=digest(binary),
            sources={k: digest(p / k) for k in files},
        ),
    )
    verify()
