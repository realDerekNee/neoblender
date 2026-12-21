"""Verify all timing and scoring cells and proof links without touching a renderer."""
from pathlib import Path
import csv
import re

here = Path(__file__).resolve().parent
report = (here / "REPORT.md").read_text()
with (here / "fourteen.csv").open(newline="") as stream:
    measurements = list(csv.DictReader(stream))
rows = [line.split("|")[1:6] for line in report.splitlines() if line.startswith("|[")]
titles = ["手机", "香水", "音箱", "Classroom", "Monster", "体积", "焦散", "六秒手机片",
          "Spring", "Junk Shop", "Lone Monk", "Barcelona Pavilion", "Racing car", "Scanlands"]
keys = "phone perfume speaker classroom monster volume water animation spring junk lone-monk barcelona-pavilion racing-car scanlands".split()
assert [item["scene"] for item in measurements] == keys
assert len(rows) == len(measurements) == len(titles)
for row, title, item in zip(rows, titles, measurements):
    assert row[0].startswith("[" + title + "](")
    assert item["main"] in report
    assert bool(item["speedup"]) == item["status"].startswith("qualified-")
    for val, key in zip(row[1:], ["cycles_ms", "neo_ms", "delta_ms", "speedup"]):
        raw = item[key]
        if raw:
            spec = {"delta_ms": "+.2f", "speedup": ".3f"}.get(key, ".2f")
            text = format(float(raw), spec).replace("-", "−")
            if key == "speedup":
                text = "**" + text + "×**"
        else:
            text = "无分" if key == "speedup" else "—"
        assert val == text, (title, key, val, text)

for md in here.glob("*.md"):
    for href in re.findall(r"\]\(([^ )]+)\)", md.read_text()):
        target = (here / href.split("#")[0]).resolve()
        assert here in target.parents and target.exists(), (md, href)

with (here / "regression.csv").open(newline="") as stream:
    changes = list(csv.DictReader(stream))
assert len(changes) == 27 and all(i["enabled"] == "no" for i in changes)
assert sum(int(i["internal_direct"]) for i in changes) == 10
print("14 scenes, 56 cells, 27 isolated changes and all local links verified")
