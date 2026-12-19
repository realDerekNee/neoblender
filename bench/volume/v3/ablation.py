from lease import run, blender, root
from pathlib import Path

for n, x, y in [("stage", 392, 944), ("perfume", 1208, 536), ("stage", 1376, 968)]:
    dest = Path(f"target/vol3/d{x}")
    dest.mkdir(exist_ok=True)
    print(
        n,
        run(
            [
                blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                "bench/volume/v3/probe_blender.py",
                "--",
                root / "hero" / n / "scene.json",
                dest,
                1920,
                384,
                x,
                y,
            ],
            dest / "d.log",
        )[-80:],
        flush=True,
    )
