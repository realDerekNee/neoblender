"""Measure the response to the same single change in both path tracers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from project_score import bias
from run import LIMIT, ROOT
from transport import BORDERS, SEEDS


def response(native, cycles):
    # A pair is two independent seeds. 'on' and 'off' share the same seed.
    na, nb = native
    ca, cb = cycles
    x, y = na - nb, ca - cb
    mean = lambda a: a.mean(axis=0)
    norm = lambda v: float(np.linalg.norm(v.ravel()))
    full = norm(mean(ca))
    signal = norm(mean(y))
    if not (signal > 0 and full > 0) or any(
        not np.isfinite(a).all() for a in (na, nb, ca, cb)
    ):
        raise ValueError("no measurable response")
    diff = x - y
    noise2 = (norm(x[0] - x[1]) ** 2 + norm(y[0] - y[1]) ** 2) / 4
    signal2 = float((y[0] * y[1]).sum())
    residual2 = float((diff[0] * diff[1]).sum())
    # Half-split cross-products are signed. Do not accept a negative noise
    # subtraction as evidence of a perfect match or a zero residual.
    return {
        "on": bias(mean(na), mean(ca)),
        "off": bias(mean(nb), mean(cb)),
        "cycles_change_pct": 100 * y.mean() / ca.mean(),
        "native_change_pct": 100 * x.mean() / ca.mean(),
        "cycles_rms_pct": 100 * signal / full,
        "native_rms_pct": 100 * norm(mean(x)) / full,
        "error_pct_of_on": 100 * norm(mean(diff)) / full,
        "noise_pct_of_on": 100 * np.sqrt(noise2) / full,
        "error_pct_of_effect": 100 * norm(mean(diff)) / signal,
        "noise_pct_of_effect": 100 * np.sqrt(noise2) / signal,
        "cross_signal": signal2,
        "cross_error": residual2,
        "cross_error_pct": 100 * np.sqrt(residual2 / signal2)
        if signal2 > 0 and residual2 >= 0
        else None,
        "signed_response_gain": float((x[0] * y[1] + x[1] * y[0]).sum()) / (2 * signal2)
        if signal2 > 0
        else None,
    }


def load_pair(case, native, cycles):
    jobs = []
    images = []
    for tag, engine in [(native, "native"), (cycles, "cycles")]:
        folder = ROOT / "borders" / tag / case / engine
        doc = json.loads((folder / "result.json").read_text())
        job = doc["job"]
        job.pop("out", None)
        jobs.append(job)
        _, _, w, h = job["roi"]
        lookup = {(r["mode"], r["seed"]): r for r in doc["rows"]}
        if (
            job["name"] != case
            or (job["key"], job["probe"], job["roi"]) != BORDERS[case]
            or job["seeds"] != SEEDS
            or job["spp"] <= 0
            or len(lookup) != len(doc["rows"])
            or set(lookup) != {(m, s) for m in job["modes"] for s in SEEDS}
        ):
            raise ValueError("invalid camera or missing pair")
        if engine == "cycles":
            runs = doc["runs"]
            if set(runs) != set(job["modes"]) or any(
                r["device"] != "GPU"
                or r["rt"] != "ON"
                or r["frame"] != job["frame"]
                or (job.get("direct_only") and r["volume"] != 0)
                for r in runs.values()
            ):
                raise ValueError("unexpected Cycles settings")
            for r in doc["rows"]:
                edits = (
                    []
                    if r["mode"] == "original"
                    else (job["sss"] if job["probe"] == "sss" else ["Smoke"])
                )
                if sorted(set(r["changed"])) != edits:
                    raise ValueError("unexpected material edit")
        else:
            runs = lookup
        for rec in runs.values():
            if not 0 < rec["footprint"] <= LIMIT or not 0 < rec[
                "compiler_inclusive_upper"
            ] <= 27 * (1 << 30):
                raise ValueError("memory limits")

        def read(
            mode, seed, lookup=lookup, job=job, engine=engine, folder=folder, w=w, h=h
        ):
            row = lookup[mode, seed]
            if engine == "native" and (
                row["spp"] != job["spp"]
                or not row["metal_rt"]
                or row.get("replay") is not None
                or row["border"] != job["roi"]
                or row["seed"] != seed
            ):
                raise ValueError("wrong sampling budget")
            raw = (folder / f"{mode}-{seed}.rgb").read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha"]:
                raise ValueError("corrupt probe")
            return np.frombuffer(raw, "<f4").astype(np.float64).reshape(h, w, 3)

        images.append(
            {m: np.stack([read(m, s) for s in job["seeds"]]) for m in job["modes"]}
        )
    if jobs[0] != jobs[1] or len(set(jobs[0]["seeds"])) != 2:
        raise ValueError("mismatched probe")
    return jobs[0], images


def score(case, native, cycles):
    job, (n, c) = load_pair(case, native, cycles)
    pairs = {mode: (mode, "off") for mode in job["modes"] if mode != "off"}
    if "scatter" in pairs:
        # In both modified materials sigma_t is exactly the same pointwise.
        # Remove the absorbing render to measure only the returned light.
        pairs["scatter"] = ("scatter", "absorb")
    return {
        "job": job,
        **{
            name: response((n[first], n[base]), (c[first], c[base]))
            for name, (first, base) in pairs.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native")
    p.add_argument("cycles")
    p.add_argument("out", type=Path)
    p.add_argument("--cases", nargs="+", choices=BORDERS.keys(), default=list(BORDERS))
    args = p.parse_args()
    scores = {case: score(case, args.native, args.cycles) for case in args.cases}
    args.out.write_text(json.dumps(scores, indent=2, allow_nan=False))
