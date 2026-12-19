"""CPU path collection on real materials. No timed frames are made by this tool."""

from pathlib import Path
import sys, shutil
from lease import run
from references import base, v

folder = base / "rays"
if __name__ == "__main__":
    folder.mkdir(exist_ok=True)
    exe = Path((base / "fastbin").read_text())
    bin = folder / exe.name
    shutil.copy2(exe, bin)
    for name in sys.argv[1:] or (
        "perfume",
        "crescent",
        "stage",
        "phone",
        "flask-old",
        "lantern",
        "rose_feet",
        "kite",
    ):
        path = (
            (v.parent / "v3/flask.nb") if name == "flask-old" else Path("target/vol4/film") / name / "035.nb"
        )
        text = run(
            [bin, "forward_boundaries", "--ignored", "--nocapture", "--test-threads=1"],
            folder / (name + ".txt"),
            NB_DUMP_AOV=str(folder / name),
            NB_EVENT_SCENE=str(path),
            BENCH_DEVICE="cpu",
            DENOISE="0",
        )
        print(name, [t for t in text.splitlines() if "FORWARD" in t], flush=True)
