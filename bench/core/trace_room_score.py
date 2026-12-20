"""Offline reduction, without exposure matching or post-selection."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from PIL import Image
from product_linear import image, load
from trace_agx_check import build
from trace_closeup import stat
from trace_heat import archive
from trace_room import SEEDS, check, cycles, plan, tc
from trace_room_prepare import REV


def report(root):
    d = root / "round126"
    batch, spec = plan(root)
    assert (
        load(d / "batch.json") == batch and 0 < load(d / "lease.json")["seconds"] < 270
    )
    assert (d / "cycles/cycles128.py").read_text() == cycles()
    rec = tc.verify(d / "cycles", spec)
    archive(root, d, REV)
    table = []
    hot = []
    moments = []
    pic, _, text = canvas(2024, 1476)
    text(32, 49, "Classroom    /    原场景与 R7 内核", 37, FG, True)
    text(
        1992,
        49,
        "640 × 360   ·   线性原图统一 AgX   ·   无曝光匹配",
        23,
        SOFT,
        anchor="rm",
    )
    for i, cap in enumerate(
        ("Cycles Metal     128 上限", "Neo Metal     80 上限", "显示绝对差 × 3")
    ):
        text(32 + i * 660, 113, cap, 24, MINT if i == 1 else FG, True)
    refs = []
    films = []
    exe = build(False, (640, 360))
    for i, s in enumerate(SEEDS):
        p = d / f"s{s}"
        k = f"classroom_{s}"
        r = check(p, s)
        assert r == load(p / "actual.json")
        v = rec[k]
        for g, w, m in zip(v["gross"][1:], v["write"][1:], v["ms"], strict=True):
            assert abs(g - w - m) < 1e-5
        a, b = [], []
        with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
            for path in (d / "cycles" / (k + ".f32"), p / "linear.f32"):
                data = image(path, 640, 360).astype(float)
                assert np.isfinite(data).all()
                a.append(data)
                shot = Path(tmp) / "view.rgba"
                probe = subprocess.run(
                    [exe, path],
                    env={
                        **os.environ,
                        "NB_OFFLINE_RGBA": str(shot),
                        "RAYON_NUM_THREADS": "2",
                    },
                    text=True,
                    capture_output=True,
                    check=True,
                )
                assert int(probe.stdout.split()[1]) == 0
                b.append(
                    Image.frombytes("RGBA", (640, 360), shot.read_bytes()).convert(
                        "RGB"
                    )
                )
        truth, x = a
        refs.append(truth)
        films.append(x)
        bias, error = stat(x, truth)
        diff = abs(np.asarray(b[0], dtype=np.int16) - np.asarray(b[1], dtype=np.int16))
        b.append(Image.fromarray(np.minimum(diff * 3, 255).astype("u1")))
        top = 145 + 433 * i
        for col, img in enumerate(b):
            pic.paste(img, (32 + 660 * col, top))
        c = median(v["ms"])
        t = median(r["ms"])
        text(32, top + 393, f"种子 {s}     ·     {c:.2f} ms", 24, SOFT)
        text(
            692, top + 393, f"{t:.2f} ms     ·     10 倍预算 {c / 10:.2f} ms", 24, MINT
        )
        text(
            1352,
            top + 393,
            f"线性 NRMSE {error:.2f}%   ·   能量 {bias:+.2f}%",
            24,
            GOLD,
        )
        live = 640 * 360
        paths = 0
        last = 0
        for count, stop in [*r["checks"][0], (0, 80)]:
            stop = int(stop)
            assert last < stop <= 80 and 0 <= int(count) <= live
            paths += live * (stop - last)
            last, live = stop, int(count)
        for j in range(3):
            hot.append(
                {
                    "seed": s,
                    "run": j + 1,
                    "ms": r["ms"][j],
                    "cy_ms": v["ms"][j],
                    "trace_ms": r["trace"][j],
                    "gpu_ms": r["gpu"][j],
                    "denoise_ms": r["den"][j],
                    "other_ms": r["ms"][j] - r["trace"][j] - r["den"][j],
                    "commands": r["bounds"][j + 1][0],
                    "gaps": r["gaps"][j],
                    "max_ms": r["bounds"][j + 1][2],
                }
            )
        table.append(
            {
                "seed": s,
                "avg_spp": paths / (640 * 360),
                "ms": t,
                "cy_ms": c,
                "budget_ms": c / 10,
                "trace_ms": median(r["trace"]),
                "gpu_ms": median(r["gpu"]),
                "denoise_ms": median(r["den"]),
                "raw_pct": error,
                "bias_pct": bias,
                "display_mae": diff.mean(),
                "max_ms": max(float(t[2]) for t in r["bounds"]),
                "denoiser": r["denoiser"],
                "hash": r["hash"],
            }
        )
    pic.save(d / "native.png")
    save(d / "hot.csv", hot)
    save(d / "seed.csv", table)
    for i, k in enumerate((*SEEDS, "first_pair", "all")):
        for j, l in enumerate((*SEEDS, "first_pair", "all")):
            if max(i, j) > 2 and i != j:
                continue
            x = films[i] if i < 3 else np.mean(films[: i - 1], axis=0)
            y = refs[j] if j < 3 else np.mean(refs[: j - 1], axis=0)
            bias, e = stat(x, y)
            moments.append(
                {
                    "seed": k,
                    "reference": l,
                    "energy_pct": bias,
                    "linear_pct": e,
                    "pass": bool(abs(bias) <= 2 and e <= 6),
                    "sum_x": x.sum(),
                    "sum_y": y.sum(),
                    "sq": np.square(x - y).sum(),
                    "power": np.square(y).sum(),
                }
            )
    save(d / "cross.csv", moments)
    paired = np.square(np.mean(films, axis=0) - np.mean(refs, axis=0))
    component = np.var(films, axis=0) + np.var(refs, axis=0)
    total = paired + component
    rows = []
    for i in range(4):
        for j in range(4):
            region = np.s_[90 * i : 90 * i + 90, 160 * j : 160 * j + 160]
            rows.append(
                {
                    "y": 90 * i,
                    "x": 160 * j,
                    "error_share": total[region].sum() / total.sum(),
                    "mean_share": paired[region].sum() / total[region].sum(),
                }
            )
    save(d / "zones.csv", rows)
    c = median(v["cy_ms"] for v in table)
    t = median(v["ms"] for v in table)
    ok = all(v["pass"] for v in moments)
    report = {
        "ms": t,
        "cy_ms": c,
        "budget_ms": c / 10,
        "over_ms": t - c / 10,
        "qualified": ok,
        "speed": c / t if ok else None,
        "mean_error_share": paired.sum() / total.sum(),
        "neo_variance_share": np.var(films, axis=0).sum() / total.sum(),
        "cycles_variance_share": np.var(refs, axis=0).sum() / total.sum(),
        "linear": moments[-2]["linear_pct"],
        "energy": moments[-2]["energy_pct"],
        "cross": sum(v["pass"] for v in moments[:9]),
    }
    save(d / "speed.csv", [report])
    print(json.dumps(report))


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
