"""R98. Separate CPU trace, OIDN output, glass resolve and guide ablations."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from physics_r2_report import read
from product_linear import image
from trace_closeup import stat
from trace_sparse_cpu import WINDOW

ROOT_BUILD = film.TARGET / "release/examples"


def filtered(inp, dest, exe, method="hdr"):
    ret = subprocess.run(
        [exe, inp, dest, "true", "true"],
        env={**film.ENV, "TRIAL_STEP": "64", "PROBE_AUX": method},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "albedo," in ret.stdout
    return [
        image(dest / (name + ".f32"), 1280, 720)
        for name in ["albedo_raw", "albedo", "local_raw", "local"]
    ]


def collect(root):
    d = root / "round98"
    d.mkdir(exist_ok=True)
    target = float(
        next(
            r["mean"]
            for r in read(root / "round97/reference.csv")
            if r["image"] == "cy8192"
        )
    )
    seen = read(root / "round95/cpu.csv")
    tracer = ROOT_BUILD / "cpu_low"
    filt = ROOT_BUILD / "cpu_filters"
    scene = pm.work / "scenes/perfume_glass.nb"
    records = []
    for first, s in (
        (96, 233),
        (96, 9941),
        (96, 365),
        (48, 233),
        (48, 9941),
        (48, 365),
    ):
        key = f"s{s}_{first}"
        dest = d / key
        dest.mkdir()
        ref = image(root / f"round70/cycles/perfume_glass_{s}.f32", 1280, 720)
        with tempfile.TemporaryDirectory(dir=pm.work) as tmp:
            p = Path(tmp)
            ret = subprocess.run(
                [tracer, "still", scene, "1280", "720", "96", "1", p],
                env={
                    **film.ENV,
                    "NB_DEBUG": "1",
                    "NB_RENDER_CORE": "1",
                    "NB_PHYSICS_REFERENCE": "1",
                    "NB_CORE_GUIDE_HDR": "1",
                    "NB_ADAPTIVE": "0.075",
                    "NB_ADAPTIVE_MIN": str(first),
                    "NB_DUMP_AOV": str(p / "raw"),
                    "SEED": str(s),
                },
                capture_output=True,
                text=True,
                check=True,
            )
            rec = json.loads(ret.stdout.splitlines()[-1])
            assert rec["device"] == "cpu" and rec["denoiser"] == "none"
            (dest / "cpu.log").write_text(ret.stderr)
            raw = p / "raw.aov"
            digest = pm.digest(raw)
            check = [
                row
                for row in seen
                if int(row["seed"]) == s
                and int(row["first"]) == first
                and row["method"] == "hdr"
            ]
            if check:
                assert digest == check[0]["raw_hash"]
            c, a, n = np.fromfile(raw, offset=8, dtype="<f4").reshape(3, 720, 1280, 3)
            filtered_rgb = filtered(p, p, filt)
            assert digest == pm.digest(raw)
            oidn, final, joint, after = filtered_rgb
            if check:
                assert (
                    abs(float(check[0]["mean"]) - final[WINDOW].astype(float).mean())
                    < 1e-7
                )
            np.savez_compressed(dest / "aov.npz", c=c, a=a, n=n, oidn=oidn, final=final)
            (dest / "source.json").write_text(
                json.dumps(
                    {
                        "seed": s,
                        "first": first,
                        "hash": digest,
                        "scene": pm.digest(scene),
                        "exe": pm.digest(tracer),
                        "filter": pm.digest(filt),
                        "spp": 96,
                        "original_match": bool(check),
                    },
                    indent=2,
                )
            )
            for m, x in zip(
                ("raw", "oidn", "resolved", "joint", "joint_resolved"),
                (c, oidn, final, joint, after),
                strict=True,
            ):
                bias, err = stat(x.astype(float), ref.astype(float))
                v = x[WINDOW].astype(float)
                r = {
                    "seed": s,
                    "min": first,
                    "stage": m,
                    "mean": v.mean(),
                    "vs_raw_pct": 100 * (v.mean() / c[WINDOW].astype(float).mean() - 1),
                    "vs_cpu8192_pct": 100 * (v.mean() / target - 1),
                    "whole_pct": err,
                    "whole_bias": bias,
                }
                records.append(r)
                print(
                    s,
                    first,
                    m,
                    *(
                        round(r[k], 5)
                        for k in ("mean", "vs_raw_pct", "vs_cpu8192_pct", "whole_pct")
                    ),
                    flush=True,
                )
            save(d / "stages.csv", records)


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve())
