"""Read back 9 matched RGB frames from ProRes and H.264 to check cuts and color."""

import subprocess, sys
from pathlib import Path
from PIL import Image
import numpy as np
from evidence import table

out = Path(sys.argv[1])
rows = []
for j, n in enumerate(("phone", "perfume", "stage")):
    for filename, offset in [(n + ".mov", 0), ("light-in-motion.mp4", 60 * j)]:
        f = out / filename
        for num in (0, 35, 59):
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-nostdin",
                    "-threads",
                    "2",
                    "-filter_threads",
                    "2",
                    "-ss",
                    str((num + offset) / 24),
                    "-i",
                    str(f),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=in_color_matrix=bt709:in_range=tv:out_range=full:flags=accurate_rnd+full_chroma_int",
                    "-pix_fmt",
                    "rgb24",
                    "-threads",
                    "2",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            im = np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)
            original = np.asarray(
                Image.open(f"target/vol2/film/{n}/{num:03d}.png").convert("RGB"), dtype=np.int16
            )
            diff = im - original
            mae = float(abs(diff).mean())
            bias = diff.mean(axis=(0, 1))
            assert mae < 3, (n, num, mae)
            rows.append(
                dict(file=filename, scene=n, frame=num + 1, mae=mae, r=bias[0], g=bias[1], b=bias[2])
            )
table(out / "roundtrip.csv", rows)
for ext in [".mov", ".mp4"]:
    print(ext, max(x["mae"] for x in rows if x["file"].endswith(ext)))
