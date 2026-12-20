"""Verify patch correspondence, compare the two preset reports and publish their provenance."""

from pathlib import Path
from evidence import table
from slot import base
import json, csv, subprocess as sp, hashlib, shutil, sys


def patch(ref):
    msg = sp.check_output(["git", "show", ref, "--pretty=medium"])
    return sp.check_output(["git", "patch-id", "--stable"], input=msg, text=False).decode().split()


def port(out):
    out.mkdir(exist_ok=True, parents=True)
    data = []
    for a, b in zip(
        ("c148d0a", "1dee8a7", "dce59f8", "38aef81", "5b62725"),
        ("a8d4dc0", "c042b55", "fa35792", "5865d51", "f47e883"),
    ):
        x, src = patch(a)
        y, dst = patch(b)
        assert x == y
        data.append(dict(source=src, applied=dst, stable_patch=x))
    table(out / "ports.csv", data)
    sha = data[-1]["applied"]
    folder = base / ("accept-" + sha[:12])
    (record,) = json.loads((folder / "manifest.json").read_text())
    assert record["revision"] == sha and record["adapter"] == "native-r6"
    assert (
        hashlib.sha256((base / "upstream-r6/.audit" / record["binary"]).read_bytes()).hexdigest()
        == record["probe_sha256"]
    )
    group = folder / record["binary"]

    def read(name):
        with (group / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    scores = read("summary")
    modes = [r["profile"] for r in scores]
    assert modes in (["physics"], ["physics", "product"])
    assert all((group / m / "complete").read_text() == sha for m in modes)
    if "product" in modes:
        assert (group / "control/complete").read_text() == sha
    for name, count in [("checks", 45), ("needle", 6), ("cycles", 9)]:
        rows = read(name)
        for r in scores:
            m = r["profile"]
            results = [a for a in rows if a.get("run", a.get("profile")) == m]
            assert len(results) == count
            total = sum(x["passed"] == "True" for x in results)
            assert total == int(r[dict(checks="common", needle="stress", cycles="compared")[name]])
    for p in group.glob("*.csv"):
        shutil.copyfile(p, out / p.name)
    record.update(profiles=modes, audit="8f882a9")
    (out / "manifest.json").write_text(json.dumps([record], indent=2))
    table(
        out / "controls.csv",
        [
            dict(file=p.relative_to(folder), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted((folder / "cycles").rglob("*"))
            if p.is_file()
            and p.relative_to(folder / "cycles").parts[0]
            in modes + (["control"] if "product" in modes else [])
        ],
    )
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    port(Path(sys.argv[1]))
