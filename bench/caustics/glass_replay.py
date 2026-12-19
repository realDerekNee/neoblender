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
            yield f"hd:{key}" if hd and name == "ring" else f"full:{key}"
            yield f"adaptive:{key}:0.010" + ("x768" if hd and name == "ring" else "")
            if not hd and name != "water":
                yield f"adaptive42:{key}:0.010"
            yield f"nb:{key}:original:fdc:3072:{threshold}:42:1"
            yield "nb:" + key + ":" + candidate(name, w).replace("-", ":")


if __name__ == "__main__":
    os.environ["GLASS_REPLAY_CURRENT"] = "1"
    for spec in cases():
        if sys.argv[1:] == ["--list"]:
            print(spec)
        else:
            glass.task(spec)
