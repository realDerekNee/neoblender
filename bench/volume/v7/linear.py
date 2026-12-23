from slot import base, dispatch, v, lease
from pathlib import Path
import sys, json, numpy as np


def collect():
    d = base / "linear"
    d.mkdir(exist_ok=True)
    tasks = [
        [n, x, y, 1024, seed, str(d / f"{n}-{x}-{seed}.npz")]
        for seed in (347, 7717, 11037, 29989)
        for n, x, y in [
            ("perfume", 696, 384),
            ("perfume", 989, 547),
            ("crescent", 792, 732),
            ("rose_feet", 1320, 852),
        ]
    ]
    while todo := [r for r in tasks if not Path(r[-1]).exists()]:
        spec = d / "next.json"
        spec.write_text(json.dumps(todo[:8]))
        out, _ = dispatch(
            [
                lease.blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                v / "linear_blender.py",
                "--",
                spec,
            ],
            d / "blender.log",
        )
        print([r for r in out.splitlines() if r.startswith("FILM")], flush=True)
        assert Path(todo[0][-1]).is_file()


if __name__ == "__main__":
    collect()
