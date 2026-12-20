"""Offline re-score archived post-port frames. The original optional gates stay intact."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

p = Path(__file__).resolve().parent
work = p.parents[2] / ".experiment"
rev = "709a556b73725adac2d746d4da7f96a57c787128"
sheets = ("checks", "needle", "cycles", "summary", "energy")


def table(sheet):
    with (p / f"{sheet}.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    for line in (p / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        assert sha256((p / name).read_bytes()).hexdigest() == expected, name
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="physics-replay-", dir=work) as path:
        scratch = Path(path)
        with ZipFile(p / "evidence.zip") as arc:
            arc.extractall(scratch)
        root = scratch / "accept"
        (receipt,) = json.loads((root / "manifest.json").read_text())
        assert (
            receipt["revision"] == rev
            and receipt["adapter"] == "native"
            and receipt["profiles"] == ["physics"]
        )
        folder = root / receipt["binary"]
        for sheet in sheets:
            # Recompute from linear arrays, not from any pre-existing score.
            assert not (folder / f"{sheet}.csv").exists()
        lease = json.loads((folder / "physics" / receipt["binary"] / "lease.json").read_text())
        assert lease["code"] == 0 and 0 < lease["held_seconds"] < 240
        cmd = [
            sys.executable,
            str(scratch / "tools/bench/physics/accept.py"),
            "--score",
            "--out",
            str(root),
        ]
        result = subprocess.run(cmd, cwd=scratch)
        (summary,) = table("summary")
        assert result.returncode == int(summary["passed"] != "True")
        for sheet in sheets:
            fname = sheet + ".csv"
            assert (folder / fname).read_bytes() == (p / fname).read_bytes(), fname
        for sheet, total in [("checks", 45), ("needle", 6)]:
            rows = table(sheet)
            assert len({x["check"] for x in rows}) == len(rows) == total
            assert all(
                (abs(float(x["value"])) <= float(x["limit"])) == (x["passed"] == "True") for x in rows
            )
            print(sheet, sum(x["passed"] == "True" for x in rows), "/", total)
        print("All published scores reproduced. Full audit passed =", summary["passed"])


if __name__ == "__main__":
    main()
