"""Reproduce the registered cases in a fresh caustics output tree."""

import os
import sys

import glass
from glass_report import candidate, configs, size


def cases():
    yield "average:water:640"
    yield "nb:water:640:cascade.d.n1152.s3.k131072.u:st2:3072:5:42:2"
    for hd in (False, True):
        for name, (_, threshold) in configs.items():
            w = 1920 if hd else size(name)[0]
            key = f"{name}:{w}"
            tiled = hd and name in ("ring", "whisky", "water")
            if hd and name in ("ring", "whisky"):
                yield f"hd:{key}"
            if not tiled:
                yield f"full:{key}"
            if hd and name == "water":
                yield "band0:water:640"
                yield f"borders:{key}"
            tile = ("x" + str({"whisky": 256, "water": 384, "ring": 768}[name])) if tiled else ""
            if hd and name == "water":
                yield f"windowed:{key}"
            elif not (hd and name == "whisky"):
                yield f"adaptive:{key}:0.010" + tile
            if not hd:
                yield f"adaptive42:{key}:0.010"
            for limit in (1536, 3072) if hd else (1536, 3072, 6144):
                if hd and name == "whisky" and limit == 1536:
                    yield f"tier512:{key}:0.010x768"
                    continue
                if (name == "perfume_glass" and limit == 6144) or (
                    name in ("ring", "whisky", "water") and hd and limit == 3072
                ):
                    # Discarded Cycles Metal frame. Keep the failed setting off the replay list.
                    continue
                yield f"tier{limit}:{key}:0.010" + ("x768" if tiled else "")
            yield f"nb:{key}:original:fdc:3072:{threshold}:42:1"
            yield "nb:" + key + ":" + candidate(name, w).replace("-", ":")
            if name == "ring":
                yield f"nb:{key}:original:fdc:3072:6:42:1"
                for seed in (42,) if hd else (42, 171, 8107):
                    yield f"nb:{key}:studio.t:p5:3072:6:{seed}:{1 if hd else 2}"
            if name == "water" and not hd:
                for seed in (42, 171, 353):
                    yield f"nb:{key}:cascade.d.n1152.s3.k131072:p5:3072:5:{seed}:2"


if __name__ == "__main__":
    os.environ["GLASS_REPLAY_CURRENT"] = "1"
    if sys.argv[1:] == ["--list"]:
        for spec in cases():
            print(spec)
    else:
        glass.batch(cases())
