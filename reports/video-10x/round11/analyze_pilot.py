"""Development only. Compare the same native stock frame with a small and a full-resolution reference."""

from common11 import b, r
import guard as g
from PIL import Image
import numpy as np


def summary(k):
    q = r / ("pilot-" + k)

    def color64(path, i):
        return g.rgb((path, i))

    rows = []
    stock = color64(q / "w64", 0)
    for tag in ["stock", "16,queue1", "10,sail"]:
        a = stock if tag == "stock" else color64(q / tag / "roll.rgba", 16)
        row = dict(key=k, tag=tag)
        small = r / "calibration" / k
        if small.is_file() and small.stat().st_size == 240 * 135 * 4 * 20:
            row["low"] = g.inspect(a, np.fromfile(small, "u1").reshape(20, 135, 240, 4)[16, :, :, :3])
        for n in [128, 256]:
            truth = np.asarray(Image.open(q / f"w{n}/016.png").convert("RGB"))
            met, err = g.measure(a, truth)
            roi = float(err[270:810, 480:1440].mean())
            if tag == "stock":
                row[str(n)] = dict(**met, roi=roi)
            else:
                _, x = g.measure(stock, truth)
                row[str(n)] = dict(
                    **met,
                    roi=roi,
                    tile=float(np.max(g.tiles(err - x))),
                    edge=max(float(np.mean(e)) for e, _ in g.borders(err - x)),
                    p99=float(np.quantile(g.tiles(err - x), 0.99)),
                )
        print(
            k,
            tag,
            [round(x, 5) for x in row["128"].values()],
            [round(x, 5) for x in row["256"].values()],
            row.get("low"),
            flush=True,
        )
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = []
    for k in ["washer", "flacon"]:
        if (r / f"pilot-{k}/summary.json").exists():
            rows.extend(summary(k))
    b.save(r / "pilot-metrics.json", rows)
