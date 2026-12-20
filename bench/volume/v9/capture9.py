from run9 import base, slot, here, root, key, order
from pathlib import Path
import json, sys


def capture(cap, threshold, frames, probe=False, seed=4727, tag="cy", size=3, focus=0):
    name = f"{tag}-{cap}-{threshold}"
    d = base / name
    d.mkdir(exist_ok=True)
    ledger = d / "raw.jsonl"
    while True:
        seen = (
            {j["frame"] for j in map(json.loads, ledger.read_text().splitlines())}
            if ledger.exists()
            else set()
        )
        jobs = [
            dict(
                frame=i,
                cap=cap,
                threshold=threshold / 10000,
                seed=seed,
                focus=focus,
                soft=tag.startswith("soft"),
                probe=probe,
                src=str(root / "hero" / key("perfume", i) / "scene.json"),
                out=str(d / str(i)),
                study=i in [6, 31, 36],
            )
            for i in frames
            if i not in seen
        ]
        if not jobs:
            return
        f = d / "next.json"
        f.write_text(json.dumps(jobs[:size]))
        text, cost = slot.dispatch(
            [
                slot.lease.blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                here / "cycles9.py",
                "--",
                f,
            ],
            d / "cycles.log",
        )
        got = [json.loads(s[3:]) for s in text.splitlines() if s.startswith("C9 ")]
        assert got, (name, text[-450:])
        for j, row in enumerate(got):
            assert row["frame"] == jobs[j]["frame"] and row["elapsed"] > 0
            row.update(first=not j, process=cost)
            with ledger.open("a") as w:
                print(json.dumps(row), file=w)
            print(name, row["frame"], round(row["elapsed"], 3), flush=True)


if __name__ == "__main__":
    kind, cap, th, *idx = sys.argv[1:]
    focus = int(kind[3:]) if kind.startswith("roi") else 0
    if kind.startswith("soft"):
        focus = int(kind[4:])
    capture(int(cap), int(th), list(map(int, idx)) or order, kind == "probe", tag=kind, focus=focus)
