"""Export via a private bridge, stop it, then lock for each Cycles pass."""

import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import quiet

out = Path(sys.argv[1]).resolve() / "round2" / "cycles"
out.mkdir(parents=True, exist_ok=True)
blend = Path("target/lanterns.blend").resolve()
if not blend.exists():
    env = dict(
        os.environ, NEOBLENDER_DAEMON="0", NEOBLENDER_BLENDER_SOCKET=str(Path("target/core.sock").resolve())
    )
    nb = "target/core-baseline/neoblender"
    while True:
        if not quiet.competing():
            with quiet.lease() as held:
                if held is not None and not quiet.competing() and quiet.owns(held):
                    try:
                        subprocess.run(
                            [nb, "eval", "target/lanterns.nb", "--blend", blend, "-W", "640", "-H", "360"],
                            env=env,
                            check=True,
                            stdout=subprocess.DEVNULL,
                        )
                    finally:
                        subprocess.run([nb, "blender", "shutdown"], env=env, check=True)
                    break
        time.sleep(1.3)
for name, spp in [("warm", [1, 2, 4, 8, 16, 32, 64]), ("ref", [2048])]:
    dest = out / (name + ".jsonl")
    if dest.exists():
        continue
    args = {"out": str(out), "spp": spp, "reference": name == "ref"}
    for attempt in range(4):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = quiet.main(
                [
                    "/Applications/Blender.app/Contents/MacOS/Blender",
                    "-b",
                    "--factory-startup",
                    str(blend),
                    "--python-exit-code",
                    "2",
                    "--python",
                    "bench/core/cycles.py",
                    "--",
                    json.dumps(args),
                ]
            )
        if code == 75:
            continue
        lines = [s[11:] for s in buf.getvalue().splitlines() if s.startswith("CYCLESJSON ")]
        if code or len(lines) != len(spp):
            raise RuntimeError(buf.getvalue()[-1200:])
        dest.write_text("\n".join(lines) + "\n")
        print(name, lines[-1], flush=True)
        break
    else:
        raise RuntimeError("GPU interference")
