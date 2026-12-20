"""Untimed, matched-budget linear convergence. Do not use these renders for timings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from native_gate import split_control
from native_score import require_project_compositor
from project_score import bias
from run import LIMIT, ROOT
from score import read

SEEDS = (11371, 35267, 71429, 93563)
SAMPLES = {"spring": 384, "junk": 896}


def checked_rgb(path, sha, shape):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("damaged film")
    film = np.frombuffer(data, "<f4").reshape(shape)
    if not np.isfinite(film).all():
        raise ValueError("invalid film")
    return film.astype(np.float64)


def groups(key, source, native, cycles):
    n = SAMPLES[key]
    src = read(ROOT / "r4" / source / key)
    camera = json.loads((ROOT / "r4" / source / key / "native.json").read_text())[
        "camera"
    ][6:9]
    control = read(ROOT / "r3" / (cycles + "main") / key / "cycles")
    w, h = control["transport"]["res"]
    shape = (h, w, 3)
    pairs = []
    proof = []
    for i, seed in enumerate(SEEDS):
        tag = f"{native}{i}"
        nf = ROOT / "r4" / tag / key
        pf = ROOT / "r4" / ("c" + tag) / key
        cf = ROOT / "r3" / f"{cycles}ref{i}" / key / "cycles"
        a, b, c = map(read, (nf, pf, cf))
        require_project_compositor(b)
        (row,) = c["rows"]
        (post,) = b["rows"]
        if (a["seed"], a["spp"], row["seed"], row["spp"]) != (seed, n, seed, n):
            raise ValueError("mismatched samples")
        for doc in (a, b, c):
            if not 0 < doc["footprint"] <= LIMIT or not 0 < doc[
                "compiler_inclusive_upper"
            ] <= 27 * (1 << 30):
                raise ValueError("over budget")
        if (
            a.get("border")
            or not np.array_equal(
                np.asarray(a.get("effective_controls", camera), "f4"),
                np.asarray(camera, "f4"),
            )
            or a.get("replay")
            or c["job"]["debug"]
            or c["job"]["backend"] != "cycles"
            or a["args"]["source"] != source
            or b["args"]["source"] != tag
            or c["transport"] != control["transport"]
            or not all(
                x == src["sha256"]
                for x in (
                    a["sha256"],
                    b["sha256"],
                    c["job"]["sha256"],
                    control["job"]["sha256"],
                )
            )
        ):
            raise ValueError("unexpected capture")
        if i % 2 == 0:
            pairs.append([np.zeros(shape, "f8"), np.zeros(shape, "f8")])
        pairs[-1][0] += checked_rgb(pf / "0.rgb", post["sha"], shape) * 0.5
        pairs[-1][1] += (
            checked_rgb(cf / f"{n}-{seed}.rgb", row["rgb_sha256"], shape) * 0.5
        )
        proof.append(
            {
                "seed": seed,
                "native": tag,
                "cycles": cf.parts[-3],
                "spp": n,
                "native_sha256": post["sha"],
                "cycles_sha256": row["rgb_sha256"],
            }
        )
    return pairs, proof


def measure(key, source, native, cycles):
    pairs, proof = groups(key, source, native, cycles)
    neo, cyc = zip(*pairs, strict=True)
    return {
        "scene": key,
        "groups": proof,
        "spp_per_side": 4 * SAMPLES[key],
        "linear": bias(sum(neo) * 0.5, sum(cyc) * 0.5),
        "half_gates": [bias(a, b) for a, b in pairs],
        "split_control": split_control(neo, cyc),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=SAMPLES.keys())
    ap.add_argument("source")
    ap.add_argument("native")
    ap.add_argument("cycles")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    result = measure(args.scene, args.source, args.native, args.cycles)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(args.scene, result["linear"], result["split_control"])
