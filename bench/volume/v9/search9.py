"""Untimed Cycles border search. Final runs always regenerate the whole film."""

from run9 import base, slot, here, root, key
from gate9 import sites, score
import json, sys
from pathlib import Path


def run(levels):
    path = base / "replay"
    path.mkdir(exist_ok=True)
    jobs = []
    for level in levels:
        for i in sites:
            dest = path / str(level) / str(i)
            jobs.append(
                dict(
                    frame=i,
                    cap=96,
                    threshold=0.01,
                    focus=level,
                    soft=True,
                    seed=4727,
                    probe=False,
                    study=False,
                    src=str(root / "hero" / key("perfume", i) / "scene.json"),
                    out=str(dest),
                    replay=str(base / "cy-96-100" / str(i) / "pilot.npz"),
                )
            )
    while todo := [j for j in jobs if not (Path(j["out"]) / "mix.png").exists()]:
        m = path / "next.json"
        m.write_text(json.dumps(todo[:6]))
        data, _ = slot.dispatch(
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
                m,
            ],
            path / "cycles.log",
        )
        assert "C9 " in data
        for level in levels:
            pairs = [(i, path / str(level) / str(i) / "mix.png") for i in sites]
            if all(p.is_file() for _, p in pairs):
                print(level, score("perfume", pairs)[0], flush=True)


if __name__ == "__main__":
    run(list(map(int, sys.argv[1:])))
