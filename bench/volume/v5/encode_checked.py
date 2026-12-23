"""Serialize CPU-only ffmpeg jobs with the render queue and verify every ProRes frame."""

from edition import current as output_folder
from pathlib import Path
import subprocess, sys
from lease import local_slot
from references import base, v
import verification

sys.path.insert(0, "bench/core")
import quiet


def guarded(fn):
    with local_slot(), quiet.prepared_pid() as candidate, quiet.guarded_turn(candidate):
        return fn()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    verification.film = base / output_folder
    guarded(
        lambda: subprocess.run(
            [sys.executable, v.parent / "encode.py", verification.film, out / "shots"], check=True
        )
    )
    guarded(lambda: verification.decode(out))
