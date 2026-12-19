"""Replay the original temporal guard unchanged on archived decoded films."""

from pathlib import Path
import csv
import sys
import subprocess as sp
from hashlib import sha256
import numpy as np

here = Path(__file__).resolve().parent
p = here.parent
sys.path.insert(0, str(p))
import audit11  # noqa: E402


def pictures(movie):
    with sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            movie,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=sp.PIPE,
    ) as child:
        for _ in range(240):
            yield np.frombuffer(child.stdout.read(1080 * 1920 * 3), "u1").reshape(1080, 1920, 3)
        assert not child.stdout.read(1)
    assert child.returncode == 0


def cases():
    for k in ("pavilion", "traffic", "washer", "queue1"):
        yield "round9", p.parent / "round9" / f"{k}.mp4"
    for k in ("grove", "grove-64", "carom", "carom-64", "pavilion-64", "washer", "washer-retry"):
        yield "round10", p.parent / "round10" / f"{k}.mp4"
    for k in ("grove-new", "carom-new"):
        yield "pr38", p.parents[4] / "reports/metal-frame-stability" / f"{k}.mp4"
    for k in ("pendant", "tea", "quay"):
        for suff in ("", "-proposal", "-64"):
            yield "round11", p / (k + suff + ".mp4")


def screen():
    # Local process adapter. Supply decoded RGB in place of reading a raw RGBA file.
    audit11.rgb = lambda image: image
    records = []
    for phase, file in cases():
        if not file.exists() and phase == "pr38":
            print("PR38 local controls unavailable", file)
            continue
        result = audit11.inspect_sources(pictures(file))
        bright = np.asarray(result["bright"])
        changes = np.asarray(result["changes"])
        border = np.asarray(result["borders"])

        def hits(flags, bias):
            return " ".join(str(i + bias) for i in np.flatnonzero(flags))

        records.append(
            dict(
                phase=phase,
                movie=file.name,
                sha256=sha256(file.read_bytes()).hexdigest(),
                flags="|".join(result["veto"]),
                brightest=bright.max(),
                brightest_frame=bright.argmax() + 1,
                bright_frames=hits(bright > 32, 1),
                border_peak=border.max(),
                border_count=int((border > 0.03).sum()),
                border_frame=border.argmax(),
                min_change=changes.min(),
                max_change=changes.max(),
                freeze_frames=hits(changes <= max(0.002, 0.05 * result["median"]), 1),
                cut_frames=hits(changes > max(12.0, 6 * result["median"]), 1),
            )
        )
        print(phase, file.name, result["veto"], records[-1]["bright_frames"][:60], flush=True)
    with (here / "stress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    screen()
