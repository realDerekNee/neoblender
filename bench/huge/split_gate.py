"""R7. Separate signed residual from the noise of actual timed frames.

Both timed arms see the same independently sampled Cycles reference. The
distance to it includes bias and residual reference noise. Do not subtract
either to obtain a pass. Preserve transport review and the legacy raw gate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from audit import HALVES, SEEDS
from linear_groups import SAMPLES, checked_rgb
from linear_groups import SEEDS as REF_SEEDS
from native_gate import sweep
from run import LIMIT, ROOT
from score import read


def reference(key, prefix, control):
    width, height = control["transport"]["res"]
    shape = (height, width, 3)
    ref = np.zeros(shape, "f8")
    proof = []
    n = SAMPLES[key]
    if set(REF_SEEDS).intersection((*SEEDS, *HALVES)) or len(set(REF_SEEDS)) != 4:
        raise ValueError("overlapping reference")
    for i, seed in enumerate(REF_SEEDS):
        folder = ROOT / "r3" / f"{prefix}ref{i}" / key / "cycles"
        c = read(folder)
        (row,) = c["rows"]
        if (
            c["job"]["debug"]
            or c["job"]["backend"] != "cycles"
            or c["job"]["sha256"] != control["job"]["sha256"]
            or c["transport"] != control["transport"]
            or not 0 < c["footprint"] <= LIMIT
            or not 0 < c["compiler_inclusive_upper"] <= 27 << 30
            or (row["spp"], row["seed"]) != (n, seed)
        ):
            raise ValueError("unmatched reference")
        ref += checked_rgb(folder / f"{n}-{seed}.rgb", row["rgb_sha256"], shape) / len(
            REF_SEEDS
        )
        proof.append([n, seed, row["rgb_sha256"]])
    return ref, proof


def assess(split, linear, rows, display):
    """Preserve the sign of an unresolved cross product in the output."""
    bias_ok = (
        np.isfinite(split["signed_cross"])
        and split["signed_cross"] <= 0.06**2
        and abs(linear["energy"]) <= 2
        and max(map(abs, linear["channel"])) <= 3
        and linear["worst_block"] <= 6
    )
    noise_ok = [row["seed"] for row in rows] == list(SEEDS) and all(
        0 <= row["neo"] <= row["cycles"] < float("inf") for row in rows
    )
    return {
        "bias": bool(bias_ok),
        "noise": bool(noise_ok),
        "display": bool(display),
        "full_and_display": bool(bias_ok and noise_ok and display),
    }


def evaluate(key, snapshot, tag, controls, spp, cycles="r6", high="r6"):
    doc = sweep(
        key, snapshot, tag, tag + "r", cycles, native_spp=spp, controls=controls
    )
    cf = ROOT / "r3" / (cycles + "main") / key / "cycles"
    c = read(cf)
    ref, proof = reference(key, high, c)
    signal = np.sum(ref**2)
    if not np.isfinite(signal) or signal <= 0:
        raise ValueError("invalid signal")

    def distance(path, sha):
        error = checked_rgb(path, sha, ref.shape) - ref
        return float(100 * np.sqrt(np.sum(error**2) / signal))

    rows = []
    for seed in SEEDS:
        nf = (
            ROOT
            / "r4"
            / ("c" + (tag if seed == SEEDS[0] else tag + "r" + str(seed)))
            / key
        )
        row = next(x for x in c["rows"] if (x["spp"], x["seed"]) == (32, seed))
        ns = read(nf)["rows"][0]["sha"]
        cs = row["rgb_sha256"]
        rows.append(
            {
                "seed": seed,
                "neo": distance(nf / "0.rgb", ns),
                "cycles": distance(cf / f"32-{seed}.rgb", cs),
                "native_sha": ns,
                "cycles_sha": cs,
            }
        )
    gate = assess(doc["split_control"], doc["linear"], rows, doc["gate"]["display"])
    doc.update(
        reference=proof,
        distance_pct=rows,
        split_gate=gate,
        split_speedup=doc["raw_ratios"] if gate["full_and_display"] else None,
    )
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("key", choices=SAMPLES.keys())
    ap.add_argument("snapshot")
    ap.add_argument("tag")
    ap.add_argument("controls", help="trace prefix for the independent 128 spp halves")
    ap.add_argument("spp", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cycles", default="r6")
    ap.add_argument("--high", default="r6")
    args = vars(ap.parse_args())
    out = args.pop("out")
    doc = evaluate(**args)
    out.write_text(json.dumps(doc, allow_nan=False, indent=2))
    print(
        doc["scene"],
        doc["spp"],
        doc["split_gate"],
        doc["split_control"],
        [(v["neo"], v["cycles"]) for v in doc["distance_pct"]],
    )
