"""Native-size Cycles checks separate from independently downsampled shards."""

import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, MINT, canvas
from PIL import Image
from product_linear import load
from trace_agx_check import build
from trace_closeup import stat
from trace_production_r8 import LOCAL, SCENES, SEEDS, WIDTH


def img(path, w):
    a = np.fromfile(path, "<f4").reshape(360, w, 3).astype(float)
    assert np.isfinite(a).all()
    return a


def view(exe, path, w):
    with TemporaryDirectory(dir=exe.parent) as tmp:
        f = Path(tmp) / "result.rgba"
        probe = subprocess.run(
            [exe, path],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "NB_OFFLINE_RGBA": str(f), "RAYON_NUM_THREADS": "2"},
        )
        assert int(probe.stdout.split()[1]) == 0
        return Image.frombytes("RGBA", (w, 360), f.read_bytes()).convert("RGB")


def score(root, render=True):
    d = root / "round149"
    rows = []
    hot = []
    pairs = []
    for k in SCENES:
        w = WIDTH[k]
        p = LOCAL / k
        truth = {f"shard-{i}": img(p / f"truth_{i}.f32", w) for i in range(4)}
        truth["box512"] = np.mean(list(truth.values()), 0)
        for spp in [32, 128]:
            for s in SEEDS:
                truth[f"cycles{spp}-{s}"] = img(d / f"cpu/{k}_{spp}_{s}.f32", w)
        if render:
            exe = build(False, (w, 360))
            pic, _, text = canvas(3 * w + 88, 1310)
            text(
                25,
                36,
                ("教室" if k == "classroom" else "Monster")
                + "    /    完整场景    ·    原尺寸  "
                + str(w)
                + " × 360",
                26,
                FG,
                True,
            )
            for col, label in enumerate(
                ["Cycles CPU 32", "Metal R8 32 · 早退", "Cycles CPU 128"]
            ):
                text(22 + col * (w + 22), 84, label, 21, MINT, True)
        for index, s in enumerate(SEEDS):
            checks = []
            for mode in ("late", "early"):
                tag = f"r149_{mode}_{s}"
                r = load(d / k / tag / "actual.json")
                q = {"scene": k, "seed": s, "mode": mode}
                assert r["device"] == "metal" and r["seeds"] == [s] * 5
                for j in [1, 2, 3]:
                    hot.append(
                        q
                        | {
                            "index": j,
                            "ms": r["ms"][j],
                            "trace": r["trace_ms"][j],
                            "den": r["denoise_ms"][j],
                        }
                    )
                checks.append(r)
                for ext in ("raw", "linear"):
                    path = p / f"{tag}.{ext}"
                    assert pm.digest(path) == r[ext]
                    a = img(path, w)
                    for name, b in truth.items():
                        bias, error = stat(a, b)
                        rows.append(
                            q
                            | {
                                "stage": ext,
                                "target": name,
                                "bias": bias,
                                "nrmse": error,
                                "ok": abs(bias) <= 2 and error <= 6,
                            }
                        )
            late, early = checks
            m = lambda r, t: median(r[t][1:-1])
            a, b = [m(r, "ms") for r in checks]
            x, y = [m(r, "trace_ms") for r in checks]
            pairs.append(
                {
                    "scene": k,
                    "seed": s,
                    "late_ms": a,
                    "early_ms": b,
                    "late_trace": x,
                    "early_trace": y,
                    "trace_delta": y - x,
                    "ms_delta": b - a,
                    "raw_equal": late["raw"] == early["raw"],
                    "linear_equal": late["linear"] == early["linear"],
                }
            )
            if render:
                paths = [
                    d / f"cpu/{k}_32_{s}.f32",
                    p / f"r149_early_{s}.linear",
                    d / f"cpu/{k}_128_{s}.f32",
                ]
                for col, path in enumerate(paths):
                    pic.paste(
                        view(exe, path, w), (22 + col * (w + 22), 109 + index * 396)
                    )
                text(
                    22,
                    486 + index * 396,
                    "种子 " + str(s) + "    ·    固定 AgX，曝光 0，线性值直接显示",
                    17,
                    FG,
                )
        if render:
            pic.save(d / f"{k}.png")
        for target in ["cycles32-", "cycles128-", "box512"]:
            t = [
                r
                for r in rows
                if r["scene"] == k
                and r["mode"] == "early"
                and r["stage"] == "linear"
                and r["target"].startswith(target)
            ]
            print(
                k,
                target,
                sum(r["ok"] for r in t),
                np.round(
                    [
                        min(r["bias"] for r in t),
                        max(r["bias"] for r in t),
                        max(r["nrmse"] for r in t),
                    ],
                    4,
                ),
            )
        print(
            k,
            "ms",
            np.round(
                [
                    median(t[j] for t in pairs if t["scene"] == k)
                    for j in ["late_trace", "early_trace", "late_ms", "early_ms"]
                ],
                3,
            ),
        )
    for name, data in [("pairs", pairs), ("hot", hot), ("quality", rows)]:
        save(d / (name + ".csv"), data)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve(), "quick" not in sys.argv)
