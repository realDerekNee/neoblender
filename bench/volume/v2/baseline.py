"""Full-HD short captures of the unmodified first edition. Run from the repository root."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import run
from shots import shot

p = Path("target/vol2/old")
p.mkdir(exist_ok=True, parents=True)
for name in ("stage", "perfume", "phone"):
    old = shot(name, 35 / 59)
    for key in (
        ["orig", "flat", "dry"]
        if name == "stage"
        else ["orig", "dry", "opaque"] if name == "perfume" else ["orig"]
    ):
        text = old
        if key in ("dry", "opaque"):
            text = 'env("dark_studio",strength=0)\n' + old.split("\n", 1)[1]
        if key == "flat":
            text = text.replace("smoke_scale=3.1", "smoke_scale=0")
        if key == "opaque":
            text = text.replace("transmission=1", "transmission=0")
        src = p / f"{name}_{key}.nb"
        src.write_text(text)
        run(
            src.stem,
            "p2start",
            16,
            src=src,
            width=1920,
            binary="target/v1-bin",
            NB_PROFILE_PASSES="1",
            NB_DEBUG="1",
        )
