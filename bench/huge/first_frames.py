"""Check time and quality of the first complete frame. Each process produces one saved frame."""

import argparse
import json
import math
from statistics import median

from audit import SEEDS, anomalies, cross, gate, halves, hdr, linear, region
from score import ROOT, passed, quality, read, rgb


def capture(scene, seed, engine, main):
    folder = ROOT / f"r2first{seed}" / scene / engine
    record = read(folder)
    fixed = ("backend", "scene", "w", "h", "audit", "clean", "oidn", "filtered")
    if any(record[k] != main[k] for k in fixed) or record["sweep"] != [[32, seed, 1]]:
        raise ValueError(f"inconsistent capture {folder}")
    if engine == "cycles":
        if (
            record["settings"] != main["settings"]
            or record["device"] != main["device"]
            or not math.isclose(record["near"], main.get("near", 0.1), rel_tol=1e-6)
        ):
            raise ValueError(f"settings changed in {folder}")
    elif not record["precompiled"]:
        raise ValueError("unexpected runtime compilation")
    (row,) = record["rows"]
    (ms,) = row["ms"]
    if (
        row["samples"] != 32
        or row["seed"] != seed
        or not all(math.isfinite(v) and v > 0 for v in (ms, record["prep_ms"]))
    ):
        raise ValueError(f"bad timing in {folder}")
    base = folder / f"{engine[0]}32-{seed}"
    return (
        record["prep_ms"] + ms,
        rgb(base.with_suffix(".png")),
        hdr(base.with_suffix(".rgb")),
    )


def assess(scene):
    rc = ROOT / "r2ref" / scene / "cycles"
    rn = ROOT / "r2check" / scene / "neo"
    c = read(ROOT / "r2raw" / scene / "cycles")
    n = read(rn)
    main = json.loads((rn / "audit.json").read_text())
    if not (main["matched"] and main["resources_pass"]):
        raise ValueError("main reference or resource check failed")
    cy, ne = rgb(rc / "c512.png"), rgb(rn / "n512.png")
    ca, cb = halves(rc, "c", "png")
    na, nb = halves(rn, "n", "png")
    hdr_ref = sum(halves(rc, "c", "rgb")) / 2
    rows = []
    for seed in SEEDS:
        tc, x, xc = capture(scene, seed, "cycles", c)
        tn, y, yn = capture(scene, seed, "neo", n)
        base, own, common = quality(x, cy), quality(y, ne), quality(y, cy)
        ec, eo, ex = cross(x, ca, cb), cross(y, na, nb), cross(y, ca, cb)
        roi = [
            quality(region(a, scene), region(b, scene))
            for a, b in [(x, cy), (y, ne), (y, cy)]
        ]
        ok = gate(own, base, eo, ec) and gate(common, base, ex, ec)
        if scene == "groom":
            ok = ok and all(passed(q, roi[0]) for q in roi[1:])
        rows.append(
            {
                "seed": seed,
                "cycles_ms": tc,
                "neo_ms": tn,
                "ratio": tc / tn,
                "matched": bool(ok),
                "scores": [a.tolist() for a in [base, own, common]],
                "roi": [a.tolist() for a in roi],
                "cross": [ec, eo, ex],
                "linear": [linear(a, hdr_ref) for a in (xc, yn)],
                "sanity": [anomalies(a) for a in (xc, yn)],
            }
        )
    ratio = median(r["cycles_ms"] for r in rows) / median(r["neo_ms"] for r in rows)
    print(
        scene,
        "median ratio",
        round(ratio, 3),
        [(round(r["ratio"], 3), r["matched"]) for r in rows],
        flush=True,
    )
    return {
        "rows": rows,
        "ratio": ratio,
        "all_matched": all(r["matched"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=argparse.FileType("w"), required=True)
    args = parser.parse_args()
    stats = {s: assess(s) for s in ("groom", "night", "marble", "gallery")}
    json.dump(stats, args.output, indent=2, allow_nan=False)
