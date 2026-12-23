"""Replicates explain timing variability but never change an official first take."""

from references import base, root
from variants import film
import movie
from formats import glass
from evidence import table, load
from pathlib import Path
import sys
from audit import rgb

d = base / "stability"
scene = "crescent"
if __name__ == "__main__":
    if sys.argv[1] == "render":
        movie.examples = base / "film"
        for i in range(3):
            p = d / str(i)
            assert not p.exists()
            movie.render(p, [(str(j), (film / scene / "035.nb").read_text()) for j in range(3)], glass)
    else:
        runs = load(root / "hero" / scene / "timings.jsonl")
        half = min(sum(k["net"] for k in a) for a in (runs[:4], runs[4:]))
        native = rgb(base / "film" / scene / "035.png")
        result = []
        for i in range(3):
            path = d / str(i)
            costs = load(path / "cost.jsonl")
            assert len(costs) == 3
            for r in costs:
                delta = abs(native - rgb(path / (r["name"] + ".png")))
                result.append(
                    dict(
                        batch=i,
                        **r,
                        half_ratio=half * 1000 / r["total"],
                        max_code=delta.max(),
                        mae=delta.mean()
                    )
                )
        table(Path(sys.argv[1]) / "timing-repeats.csv", result)
