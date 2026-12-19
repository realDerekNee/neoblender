from references import base, v
from lease import run, blender
import sys

d = base / "explicit"
d.mkdir(exist_ok=True)
for g in sys.argv[1:] or ["low", "high", "dark"]:
    assert g in ("low", "high", "dark")
    text = run(
        [
            blender,
            "-b",
            "--factory-startup",
            "-t",
            4,
            "--python-exit-code",
            1,
            "--python",
            v / "null_blender.py",
            "--",
            d,
            g,
        ],
        d / (g + ".log"),
    )
    print(g, text[-205:], flush=True)
