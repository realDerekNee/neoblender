"""Compare the two node runs and check whether the d110 error survives removing outliers."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

out, case = map(Path, sys.argv[1:3])
tag = sys.argv[3] if len(sys.argv) > 3 else "shipped"


def read(version):
    with (out / f"{version}-nodes.csv").open() as stream:
        return {r["case"]: r for r in csv.DictReader(stream)}


def frame(version):
    f = np.fromfile(case / f"{version}-neo-0.aov", "<u4")
    w, h = map(int, f[:2])
    return f[2:2 + w*h*3].view("<f4").reshape(h, w, 3).astype(float)


old, port = read("r6"), read(tag)
assert old.keys() == port.keys() and len(old) == 90 and "d110" in old
with (out / "nodes.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["node", "r6_mean_pct", "r6_ratio", "r6_pass", "r7_mean_pct", "r7_ratio", "r7_pass"])
    for k in sorted(old):
        writer.writerow([k, *[d[k][key] for d in [old, port] for key in ["energy_pct", "ratio", "passed"]]])
for d in [old, port]:
    print(sum(r["passed"] == "True" for k, r in d.items() if k != "d110"))

ref = np.mean([np.load(case / f"cycles{s}.npy").astype(float) for s in [42, 83]], axis=0)
parts = [("Cycles CPU", ref), ("R6", frame("r6")),
         ("R7 single scatter trial", frame("r8")), ("R7", frame(tag))]
h, w, _ = ref.shape
board = Image.new("RGB", (w*4 + 36, h*4 + 140), "#101b25")
g = ImageDraw.Draw(board)
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
with (out / "d110.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["model", "linear_mean", "mean_pct", "bright_count", "bright_share_pct",
                     "mean_excluding_bright", "difference_excluding_bright_pct"])
    for j, (key, im) in enumerate(parts):
        x, y = 12 + (j % 2)*(2*w + 12), 10 + (j // 2)*(2*h + 66)
        gain = 100*(im.mean()/ref.mean() - 1)
        pixels = np.sort(im.mean(axis=2).ravel())
        count = max(1, len(pixels) // 1000)
        trimmed = pixels[:-count].mean()
        if not j:
            base = trimmed
        writer.writerow([key, im.mean(), gain, count, 100*pixels[-count:].sum()/pixels.sum(),
                         trimmed, 100*(trimmed/base - 1)])
        g.text((x, y), key, font=font, fill="#f6f8fd")
        c = np.maximum(0, im)
        image = Image.fromarray(np.uint8(255*(c/(1 + c))**(1/2.2) + .5))
        board.paste(image.resize((2*w, 2*h), Image.Resampling.NEAREST), (x, y + 27))
        g.text((x, y + 2*h + 32), f"Linear RGB mean   {im.mean():.5f}   ({gain:+.2f}%)",
               fill="#9fc5de", font=font)
board.save(out / "d110.png")
