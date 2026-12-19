"""Compare the two release binaries on the same tracks. Requires NumPy and FFmpeg."""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

out = Path(__file__).parent
temp = Path("target/spp-check")
temp.mkdir(exist_ok=True, parents=True)
w, h, n = 384, 216, 48


def render(exe, scene, spp, name):
    ref = spp == 256
    path = temp / (scene + "-" + name + (".rgba" if ref else ".mp4"))
    if not path.exists():
        partial = path.with_stem(path.stem + "-part")
        subprocess.run([exe, scene, str(w), str(h), str(n), str(spp),
                        "reference" if ref else "video", partial], check=True)
        partial.replace(path)
    if ref:
        return np.fromfile(path, np.uint8).reshape(n, h, w, 4)[..., :3].astype("f")
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", path, "-pix_fmt", "rgb24",
                                   "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(n, h, w, 3)


with (out / "psnr.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["scene", "spp", "before_db", "after_db"])
    for scene in ["interior", "perfume"]:
        truth = render(sys.argv[1], scene, 256, "reference")
        for spp in (1, 7, 8, 12, 64):
            results = []
            for index, label in enumerate(("before", "after")):
                # History never runs below 8 spp, so both columns share the control.
                name = ("patched" if index and spp >= 8 else "") + "d" + str(spp)
                frames = render(sys.argv[index+1], scene, spp, name)
                db = 10 * np.log10(255**2 / ((truth-frames)**2).mean(axis=(1,2,3), dtype="float64"))
                results.append(round(float(db.mean()), 3))
                if spp == 64:
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
                                    "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
                                    "-frames:v", "1", out / f"{scene}-{label}.png"],
                                   input=frames[23].tobytes(), check=True)
            writer.writerow([scene, spp, *results])
            if spp == 7:
                control = results[0]
            if spp >= 8 and results[1] < control - .3:
                raise SystemExit(f"{scene} at {spp} spp regressed against the 7 spp control")
