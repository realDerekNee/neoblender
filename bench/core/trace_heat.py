"""Per-frame pacing, blemish tests, physical R6 receipts, and strict nine-frame cut."""

import re
import sys
import zipfile
from pathlib import Path
from statistics import median

import numpy as np
from paired_pacing import save
from physics_r2_report import read
from product_linear import image, load
from trace_closeup import stat
from trace_frontier import assess
from trace_halo import LENS
from trace_plate import diagnostic, plate
from trace_stable import config


def archive(root, d, snap):
    actual = (
        root
        / (
            "physics-r8"
            if int(d.name[5:]) >= 137
            else "physics-r7"
            if int(d.name[5:]) >= 122
            else "physics-r6"
        )
        / snap
    )
    src = actual / f"probe-0-{snap}"
    tables = read(src / "summary.csv")
    assert {r["profile"] for r in tables} == {"physics", "product"}
    for r in tables:
        assert [
            r[k] for k in ("common", "stress", "clean", "energy_passed", "pilot_passed")
        ] == ["45", "6", "True", "True", "True"]
    (d / "recheck.csv").write_text((src / "summary.csv").read_text())
    with zipfile.ZipFile(d / "audit.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in [
            *src.glob("*.csv"),
            actual / "manifest.json",
            actual / "lease.json",
            d / "masks.log",
        ]:
            z.write(p, p.name)


def layers(f):
    x = re.search(
        r"submit overlap=(\w+) encode=([.\d]+) commit=([.\d]+) wait=([.\d]+) idle=([.\d]+)",
        f,
    )
    enc, submit, wait, idle = map(float, x.groups()[1:])
    count = int(re.search(r"trace tiles=(\d+)", f)[1])
    busy = float(re.search(r"hb: gpu kernel\s+([.\d]+) ms", f)[1])
    gaps = int(re.search(r"trace idle gaps=(\d+)", f)[1])
    return {
        "commands": count,
        "gaps": gaps,
        "gpu": busy,
        "encode": enc,
        "commit": submit,
        "wait_inclusive": wait,
        "wait_less_gpu": wait - busy,
        "idle": idle,
    }


def heat(root, n):
    snap, ids, arm, modes, _, audit = config(root, n)
    d = root / f"round{n}"
    if audit:
        archive(root, d, snap)
    records = assess(root, n)
    ref = {
        s: image(d / f"cycles/{arm['scene']}_{s}.f32", 1280, 720).astype(float)
        for s in ids
    }
    mask = plate(np.stack([c[LENS] for c in ref.values()]).mean(0))
    hot = []
    table = []
    spots = []
    cross = []
    for name, _ in modes:
        batch = next(r for r in records if r["mode"] == name)
        threshold = (
            batch["cy_ms"] / 10
            if n >= 122 and arm["scene"] == "perfume_glass"
            else 100.7
        )
        sample = []
        for s in ids:
            p = d / arm["scene"] / f"{name}_{s}"
            rec = load(p / "actual.json")
            c = image(p / "linear.f32", 1280, 720).astype(float)
            if arm["scene"] == "phone_dark":
                spots.append(diagnostic(c[LENS], ref[s][LENS], mask, s, name))
            for t in ids:
                bias, err = stat(c, ref[t])
                cross.append(
                    {
                        "mode": name,
                        "seed": s,
                        "target": t,
                        "bias": bias,
                        "nrmse": err,
                        "pass": abs(bias) <= 2 and err <= 6,
                    }
                )
            frames = (p / "gpu.log").read_text().split("hb: metal wf")[2:]
            for i, (f, ms, tr, den) in enumerate(
                zip(frames, rec["ms"], rec["trace"], rec["den"], strict=True), 1
            ):
                sample.append(
                    {
                        "mode": name,
                        "seed": s,
                        "run": i,
                        "ms": ms,
                        "trace": tr,
                        "den": den,
                        "other": ms - tr - den,
                        **layers(f),
                        "in_budget": ms <= threshold,
                    }
                )
        hot += sample
        assert len(sample) == 9
        table.append(
            {
                "mode": name,
                "ms": batch["ms"],
                "speed": batch["speed"],
                "min": min(t["ms"] for t in sample),
                "max": max(t["ms"] for t in sample),
                "pass_count": sum(t["in_budget"] for t in sample),
                "cross": sum(r["pass"] for r in cross if r["mode"] == name),
                **{
                    k: median(t[k] for t in sample)
                    for k in (
                        "trace",
                        "den",
                        "other",
                        "gpu",
                        "encode",
                        "commit",
                        "wait_inclusive",
                        "wait_less_gpu",
                        "idle",
                        "commands",
                        "gaps",
                    )
                },
            }
        )
    save(d / "hot.csv", hot)
    save(d / "robust.csv", table)
    save(d / "cross_full.csv", cross)
    if spots:
        save(d / "plate.csv", spots)
    print("lease seconds", load(d / "lease.json")["seconds"])


if __name__ == "__main__":
    heat(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
