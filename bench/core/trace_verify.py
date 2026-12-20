"""Recheck local R74–82 receipts, reference hashes, quality eligibility and report copies."""

import re
import sys
import zipfile
from pathlib import Path

import product_metal as pm
import trace_ledger as ledger
from PIL import Image
from product_linear import load
from trace_breakdown import SAFE


def main(root, copy):

    issues = []
    for base in [root, copy]:
        for n in range(74, 83):
            d = base / f"round{n}"
            assert (d / "REPORT.md").exists()
            for md in d.glob("*.md"):
                for target in re.findall(r"\]\(([^)]+)\)", md.read_text()):
                    if (
                        not target.startswith(("https://", "#", "http://"))
                        and not (d / target.split("#")[0]).exists()
                    ):
                        issues.append((str(md), target))
            for p in d.glob("*.zip"):
                with zipfile.ZipFile(p) as z:
                    assert z.testzip() is None
            for p in d.glob("*.png"):
                with Image.open(p) as im:
                    im.verify()
            if base == copy:
                for p in d.iterdir():
                    if p.is_file() and pm.digest(p) != pm.digest(
                        root / f"round{n}" / p.name
                    ):
                        issues.append((str(p), "copy mismatch"))
    print("links and artifacts", issues)
    count = 0
    for n in (74, 75, 77):
        d = root / f"round{n}"
        assert not (d / "discard.json").exists()
        secs = load(d / "lease.json")["seconds"]
        assert 0 < secs < 600
        metrics = ledger.parse(root, n)
        total = 0
        for t in ledger.read(d / "counters.csv"):
            rec = load(d / t["scene"] / t["run"] / "actual.json")
            assert (
                rec["device"] == "metal"
                and rec["limits"] == [0, 0, 0]
                and rec["drift"] == 0
                and rec["attempts"] == int(t["n"])
            )
            total += int(t["n"])
        for t in ledger.read(d / "seed.csv"):
            assert (
                pm.digest(d / t["scene"] / (t["mode"] + "_" + t["seed"]) / "linear.f32")
                == t["neo_sha256"]
            )
            assert (
                pm.digest(
                    root / "round70/cycles" / (t["scene"] + "_" + t["seed"] + ".f32")
                )
                == t["cy_sha256"]
            )
        print(n, total, secs, "s")
        count += total
    assert count == 196
    for sc in SAFE:
        for arm in ["old", "fast", "mat"]:
            r = metrics[(sc, arm)]
            assert r["single_passes"] == 3 and r["speedup"] and r["stable"]
        assert not metrics[(sc, "pilot")]["speedup"]
    d = root / "round76"
    assert (
        load(d / "discard.json")["valid_timing"] is False
        and not (d / "lease.json").exists()
    )
    for n in [76, 78, 79, 80, 81, 82]:
        for t in ledger.read(
            root / f"round{n}" / ("cross.csv" if n == 79 else "speed.csv")
        ):
            assert not t["speedup"]
    for p, nn in [("checks", 45), ("needle", 6)]:
        t = [
            r
            for r in ledger.read(root / f"round75/audit-{p}.csv")
            if r["run"] == "physics"
        ]
        print(p, len(t), sum(r["passed"] == "True" for r in t))
        assert len(t) == nn and all(r["passed"] == "True" for r in t)
    for n, nr in [(78, 42), (80, 24), (81, 48), (82, 30)]:
        assert len(ledger.read(root / f"round{n}/seed.csv")) == nr
    print("OK", count)
    assert not issues


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path("reports/renderer-core").resolve())
