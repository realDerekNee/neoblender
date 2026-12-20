"""Two-thread, fixed-network diagnostic for near-empty transmission paths. No GPU."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from product_linear import image, tile
from trace_closeup import stat
from trace_hdr_screen import probe

WINDOW = np.s_[393:462, 619:678]


def run(root):
    dest = root / "round95"
    dest.mkdir(parents=True, exist_ok=True)
    film.BUILD = pm.work / "cpu-amber95"
    film.SRC = pm.work / "source-v94"
    assert not film.BUILD.exists()
    shutil.copytree(film.SRC, film.BUILD)
    filt = film.prepare(instrument=probe)
    tracer = film.build("cpu_low")
    scene = pm.work / "scenes/perfume_glass.nb"
    rows = []
    for seed in pm.seeds[:2]:
        ref = image(
            root / f"round70/cycles/perfume_glass_{seed}.f32", 1280, 720
        ).astype(float)
        for first in (8, 48, 96):
            with tempfile.TemporaryDirectory(dir=pm.work) as tmp:
                p = Path(tmp)
                env = {
                    **film.ENV,
                    "NB_DEBUG": "1",
                    "NB_RENDER_CORE": "1",
                    "NB_PHYSICS_REFERENCE": "1",
                    "NB_CORE_GUIDE_HDR": "1",
                    "NB_ADAPTIVE": "0.075",
                    "NB_ADAPTIVE_MIN": str(first),
                    "NB_DUMP_AOV": str(p / "raw"),
                    "SEED": str(seed),
                }
                t = subprocess.run(
                    [tracer, "still", scene, "1280", "720", "96", "1", p],
                    env=env,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                rec = json.loads(t.stdout.splitlines()[-1])
                assert rec["device"] == "cpu" and rec["denoiser"] == "none"
                key = f"s{seed}_{first}"
                (dest / f"{key}.log").write_text(t.stderr)
                raw = p / "raw.aov"
                before = pm.digest(raw)
                rgb = np.fromfile(raw, offset=8, dtype="<f4").reshape(3, 720, 1280, 3)[
                    0
                ]
                refmean = ref[WINDOW].mean()
                for method in ("hdr", "peak", "small"):
                    subprocess.run(
                        [filt, p, p, "true", "true"],
                        env={**film.ENV, "TRIAL_STEP": "64", "PROBE_AUX": method},
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    assert pm.digest(raw) == before
                    out = image(p / "albedo.f32", 1280, 720).astype(float)
                    roi = out[WINDOW]
                    bias, err = stat(roi, ref[WINDOW])
                    energy, linear = stat(out, ref)
                    row = {
                        "seed": seed,
                        "first": first,
                        "method": method,
                        "paths": int(
                            (
                                re.findall(r"paths86 (\d+)", t.stderr)
                                or [1280 * 720 * 96]
                            )[0]
                        ),
                        "raw_hash": before,
                        "raw_mean": rgb[WINDOW].mean(),
                        "raw_empty": (rgb[WINDOW].mean(2) < 0.0001).mean(),
                        "cy_mean": refmean,
                        "mean": roi.mean(),
                        "bias": bias,
                        "window": err,
                        "zero": (roi.mean(2) < 0.0001).mean(),
                        "energy": energy,
                        "linear": linear,
                    }
                    rows.append(row)
                    tile(out[372:480, 544:736], 384, 216).save(
                        dest / f"{key}_{method}.png"
                    )
                    print(
                        seed,
                        first,
                        method,
                        *[
                            round(float(row[k]), 4)
                            for k in (
                                "raw_mean",
                                "raw_empty",
                                "mean",
                                "bias",
                                "window",
                                "zero",
                                "linear",
                            )
                        ],
                        flush=True,
                    )
                save(dest / "cpu.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
