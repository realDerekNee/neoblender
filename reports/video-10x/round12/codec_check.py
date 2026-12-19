"""Independent numerical sensitivity check. Never used in the frozen decision/score."""

from common12 import p, r, b
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import json
import hashlib
import sys
import numpy as np


def convert(raw, encoder):
    # Single-frame test isolates sensitivity, never compared against any delivered movie.
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "rgba",
        "-framerate",
        "24",
        "-i",
        "-",
        "-frames:v",
        "1",
        "-pix_fmt",
        "yuv420p",
    ]
    if encoder:
        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-x264-params",
            "rc-lookahead=8:sync-lookahead=0",
            "-f",
            "h264",
            "-",
        ]
        fmt = ["-f", "h264"]
    else:
        cmd += ["-f", "rawvideo", "-"]
        fmt = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080"]
    data = subprocess.check_output(cmd, input=raw)
    decoded = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            *fmt,
            "-i",
            "-",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        input=data,
    )
    return np.frombuffer(decoded, "u1").reshape(1080, 1920, 3)


def distance(a, b0):
    d = a.astype("i2") - b0.astype("i2")
    y = np.abs(d @ np.array([0.2126, 0.7152, 0.0722], dtype="f"))
    return dict(
        changed=int((d != 0).any(-1).sum()),
        maximum=int(np.max(abs(d))),
        rgb=float(np.mean(abs(d))),
        luma=float(y.mean()),
        central=float(y[270:810, 480:1440].mean()),
    )


def execute(verify):
    output = {}
    for k in ["attic", "cone", "cloister"]:
        path = p / (k + "-sentinels.zip")
        rows = b.read(p / (k + ".json"))["early"]
        if not verify and not path.exists():
            with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
                for row in rows:
                    for j, cmd in enumerate(["ordinary", "ordered"]):
                        take = next(x for x in row["jobs"] if x["source"].startswith(cmd) and x["finished"])
                        data = (r / ("deliver-" + k) / take["source"]).read_bytes()
                        assert hashlib.sha256(data).hexdigest() == row["sha"][j]
                        z.writestr(f"{cmd}-{row['frame']:03}.rgba", data)
        with ZipFile(path) as z:
            for row in rows:
                raw = [z.read(f"{cmd}-{row['frame']:03}.rgba") for cmd in ["ordinary", "ordered"]]
                assert [hashlib.sha256(x).hexdigest() for x in raw] == row["sha"]
                if row["frame"] == 234:
                    output[k] = {
                        "raw": distance(
                            *(np.frombuffer(x, "u1").reshape(1080, 1920, 4)[..., :3] for x in raw)
                        )
                    }
                    for option, name in [(False, "yuv420p"), (True, "isolated_I")]:
                        output[k][name] = distance(*(convert(x, option) for x in raw))
        print(k, output[k])
    info = p / "codec-check.json"
    if verify:
        assert json.loads(info.read_text()) == output
    else:
        b.save(info, output)


if __name__ == "__main__":
    execute("--verify" in sys.argv)
