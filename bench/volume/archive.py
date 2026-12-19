"""Pack plain scene sources, original 8-bit comparison images and machine-readable timing rows."""

import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from shots import shot

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
with ZipFile(out / "scenes.zip", "w", compression=ZIP_DEFLATED) as z:
    z.write("bench/volume/shots.py", "shots.py")
    for name in ("phone", "perfume", "stage"):
        for f in range(60):
            src = Path("target/film") / name / f"{f:03d}.nb"
            assert src.read_text() == shot(name, f / 59)
            z.write(src, f"{name}/{src.name}")
    for p in sorted(Path("bench/volume").glob("*.nb")):
        z.write(p, "tests/" + p.name)

with ZipFile(out / "frames.zip", "w") as z:
    for name in ("phone", "perfume", "stage"):
        for f in range(60):
            src = Path("target/film") / name / f"{f:03d}.png"
            z.write(src, f"{name}/{src.name}")

tags = """base baseden r1 r1den r2 r2nn r2q r3 r3nn r3q cy0 cy1 cyhi finalnn finalq adapt extra
glassref glassmed confirm365 confirm2027 confirm7919 cut cutad cutnn cycut cycutref
cyb0 cyb2 multi multiraw multihigh cymulti recheck recut recutad external0 external2 cyoutside cyoutsidehi outside365 outside2027 outside7919""".split()
with ZipFile(out / "comparisons.zip", "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
    for tag in tags:
        src = Path("target/vol") / tag
        rows = []
        for line in (src / "times.jsonl").read_text().splitlines():
            r = json.loads(line)
            r["png"] = Path(r["png"]).name
            p = src / r["png"]
            assert r["device"] == "metal" or (isinstance(r["device"], list) and "GPU" in r["device"][0])
            z.write(p, f"{tag}/{p.name}")
            if not r["warm_ms"]:
                r["warm_ms"] = None
            rows.append(json.dumps(r))
        z.writestr(tag + "/times.jsonl", "\n".join(rows) + "\n")
        for nb in sorted(src.glob("*.nb")):
            z.write(nb, tag + "/" + nb.name)
