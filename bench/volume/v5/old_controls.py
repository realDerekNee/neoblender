"""Change one property at a time on the archived Cycles IR, *only* in the controls."""

from pathlib import Path
import json, sys
from lease import run, root, blender
from references import base, v

src = root / "hero/flask-old/scene.json"
if __name__ == "__main__":
    out = base / "old-controls"
    out.mkdir(exist_ok=True)
    for control in ("original", "solid", "no-glow"):
        data = json.loads(src.read_text())
        glass = [m for k, m in data["materials"].items() if k.startswith("clear_glass")]
        assert [m["alpha"] for m in glass] == [0.25, 0.25]
        lamp = next(i for i in data["lights"] if i["id"] == "glow")
        assert lamp["energy"] == 29
        if control == "solid":
            for m in glass:
                m["alpha"] = 1.0
        if control == "no-glow":
            lamp["energy"] = 0
        path = out / f"{control}.json"
        path.write_text(json.dumps(data))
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
                v / "old_crop_blender.py",
                "--",
                path,
            ],
            out / f"{control}.log",
        )
        print(control, flush=True)
