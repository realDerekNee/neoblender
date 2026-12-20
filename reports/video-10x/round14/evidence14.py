"""Export or independently rescore both profiles of the R6 native probe."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import json
from tempfile import TemporaryDirectory
import sys
import shutil
import subprocess as sp
import hashlib

p = Path(__file__).resolve().parent
docs = p / "physics"
work = p.parents[2] / ".experiment"
folder = work / "r14/physics"
suite = "8f882a9382c5741920c5d0f8a4091aed58c36b8f"
sheets = ("checks", "needle", "cycles", "energy", "summary")


def receipt(path):
    (a,) = json.loads((path / "manifest.json").read_text())
    assert a["revision"] == "ac289c15c148aaeda46cf32fe8d2882dce9c17bd"
    assert a["adapter"] == "native-r6" and a["profiles"] == ["physics", "product"]
    lease = json.loads((docs / "lease.json").read_text())
    assert lease["task"] == "R14-r6-audit" and lease["exclusive"] and 0 < lease["wall"] < 240
    return path / a["binary"]


def export():
    root = folder / "accept"
    data = receipt(root)
    shutil.copy(root / "manifest.json", docs)
    for sheet in sheets:
        shutil.copy(data / (sheet + ".csv"), docs)
    with ZipFile(docs / "evidence.zip", "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.suffix != ".csv":
                z.write(file, file.relative_to(folder))
        for name in (
            "accept.py",
            "fixtures.py",
            "build.py",
            "profiles.py",
            "run.py",
            "score.py",
            "heads.txt",
        ):
            path = folder / "tools/bench/physics" / name
            assert path.read_bytes() == sp.check_output(
                ["git", "show", suite + ":bench/physics/" + name], cwd=p
            )
            z.write(path, path.relative_to(folder))
    with (docs / "SHA256SUMS").open("w") as f:
        for path in sorted(docs.iterdir()):
            if path.name != "SHA256SUMS":
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, file=f, sep="  ")


def verify():
    work.mkdir(exist_ok=True)
    for line in (docs / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        assert hashlib.sha256((docs / name).read_bytes()).hexdigest() == sha
    with TemporaryDirectory(dir=work, prefix="r6-check-") as folder:
        tmp = Path(folder)
        with ZipFile(docs / "evidence.zip") as z:
            z.extractall(tmp)
        root = tmp / "accept"
        data = receipt(root)
        assert not list(data.glob("*.csv"))
        out = sp.run(
            [sys.executable, tmp / "tools/bench/physics/accept.py", "--score", "--out", root], cwd=tmp
        )
        with (docs / "summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        assert out.returncode == int(any(x["passed"] != "True" for x in summary))
        for sheet in sheets:
            name = sheet + ".csv"
            assert (data / name).read_bytes() == (docs / name).read_bytes(), name
        for sheet, total in (("checks", 45), ("needle", 6)):
            with (docs / (sheet + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            for profile in ("physics", "product"):
                tests = [x for x in rows if x["run"] == profile]
                assert len(tests) == len({t["check"] for t in tests}) == total
                assert all(
                    (abs(float(t["value"])) <= float(t["limit"])) == (t["passed"] == "True") for t in tests
                )
                print(sheet, profile, sum(t["passed"] == "True" for t in tests), "/", total)


if __name__ == "__main__":
    if "--export" in sys.argv:
        export()
    verify()
