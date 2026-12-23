"""Keep ablations separate from all frozen multi-frame cost measurements."""

from pathlib import Path
from pilots import analyze, tiles
from evidence import table, load
from references import base, root
import numpy as np
import sys


def save(out):
    allrows = []
    for n in ("stage", "perfume", "crescent", "lantern", "kite", "rose_feet"):
        options = (
            ["trials/strata", "trials/joint"]
            if n == "stage"
            else ["trials/air", "fwd", "proposal", "shell", "sight", "clip", "sight176", "sight160"]
        )
        rows = analyze(n, options + ["film"])
        for r in rows:
            version = r["ver"]
            if version == "r4":
                cost = Path("target/vol4/film") / n / "cost.jsonl"
            elif version == "film" or version.startswith("trials/"):
                cost = base / version / n / "cost.jsonl"
            else:
                cost = next((base / version / "study").glob(f"*/{n}.png")).parent / "cost.jsonl"
            c = next(x for x in load(cost) if x["name"] in [n, "035"])
            r.update(spp=c["spp"], first=c["first"], total_ms=c["total"], trace_ms=c["trace"])
        allrows.extend(rows)
    fields = list(dict.fromkeys(k for row in allrows for k in row))
    table(out / "trials.csv", [{k: r.get(k) for k in fields} for r in allrows])
    raw = []
    for version in ("trials/strata", "trials/joint", "trials/air", "sight176", "sight", "film"):
        for seed in ("1789", "8737"):
            for n in ("stage", "perfume", "crescent"):
                path = base / version / seed / n / "raw.aov"
                if not path.exists():
                    continue
                a = np.memmap(path, dtype="<f4", mode="r", offset=8, shape=(3, 1080, 1920, 3))[0]
                b = np.load(root / "hero" / n / "mean.npy", mmap_mode="r")[::-1]
                for x, y in tiles[n]:
                    for k in (0, 36):
                        sl = np.s_[y - k : y + 12 + k, x - k : x + 12 + k]
                        one, two = [arr[sl].mean((0, 1)) for arr in (a, b)]
                        for ch, u, v in zip("rgb", one, two):
                            raw.append(
                                dict(
                                    scene=n,
                                    version=version,
                                    seed=seed,
                                    x=x - k,
                                    y=y - k,
                                    width=k * 2 + 12,
                                    channel=ch,
                                    raw=u,
                                    reference=v,
                                    delta=u - v,
                                )
                            )
    table(out / "raw.csv", raw)


if __name__ == "__main__":
    save(Path(sys.argv[1]))
