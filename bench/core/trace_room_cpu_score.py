"""CPU diagnostics only. The interrupted Metal lease never contributes any time."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from PIL import Image
from product_linear import image, load
from trace_agx_check import build
from trace_closeup import stat
from trace_room import SEEDS
from trace_split_report import decode


def passes(d, mask):
    parts = []
    for name in ["crop", "unlit"]:
        c = decode(d / f"cpu/cycles/{name}.exr", (96, 90))

        def read(key, c=c):
            return np.stack([c[f"interior.{key}.{ch}"] for ch in "RGB"], -1).astype(
                float
            )

        terms = {
            f"{kind} {k}": read(f"{kind} {k}") * read(f"{kind} Color")
            for kind in ["Diffuse", "Glossy", "Transmission"]
            for k in ["Direct", "Indirect"]
        }
        terms.update({t: read(t) for t in ["Emission", "Environment"]})
        total = read("Combined")
        assert np.max(abs(total - sum(terms.values()))) < 0.0001
        for key, t in {**terms, "total": total}.items():
            parts.append(
                {
                    "scene": name,
                    "term": key,
                    "mean": t[mask].mean(),
                    "share_pct": t[mask].sum() / total[mask].sum() * 100,
                }
            )
    save(d / "passes.csv", parts)


def display(exe, path):
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        shot = Path(tmp) / "view.rgba"
        probe = subprocess.run(
            [exe, path],
            env={**os.environ, "NB_OFFLINE_RGBA": str(shot), "RAYON_NUM_THREADS": "2"},
            text=True,
            capture_output=True,
            check=True,
        )
        assert int(probe.stdout.split()[1]) == 0
        return Image.frombytes("RGBA", (640, 360), shot.read_bytes()).convert("RGB")


def score(d):
    p = d / "cpu"
    assert (
        not (d / "lease.json").exists()
        and "InnocentVictim" in (d / "failure.log").read_text()
    )
    meta = load(p / "cycles/actual.json")
    assert len(meta) == 3 and all(
        meta[f"classroom_{seed}"]["evaluated_seed"] == seed for seed in SEEDS
    )
    pic, _, text = canvas(2024, 1460)
    zoom, _, label = canvas(1512, 716)
    text(32, 49, "Classroom    /    长条面灯的导入方向", 37, FG, True)
    text(
        1992,
        49,
        "CPU 诊断   ·   640 × 360   ·   统一 AgX   ·   未计速",
        23,
        SOFT,
        anchor="rm",
    )
    label(32, 49, "教室右窗    /    种子 16319   ·   原像素放大 5 倍", 32, FG, True)
    for i, cap in enumerate(
        ("Cycles CPU    128 上限", "Neo CPU    原读取器", "Neo CPU    保留长边方向")
    ):
        text(32 + 660 * i, 113, cap, 24, MINT if i == 2 else FG, True)
        label(20 + 496 * i, 111, cap, 24, MINT if i == 2 else FG, True)
    variants = ["cycles", "input", "oriented"]
    groups = {k: [] for k in variants}
    summaries = []
    metrics = []
    exe = build(False, (640, 360))
    for i, s in enumerate(SEEDS):
        row = 145 + 433 * i
        for j, path in enumerate(
            [
                p / f"cycles/classroom_{s}.f32",
                p / f"s{s}/linear.f32",
                p / f"axes/s{s}/linear.f32",
            ]
        ):
            y = image(path, 640, 360).astype(float)
            groups[variants[j]].append(y)
            truth = groups["cycles"][-1]
            mask = truth.mean(-1) > 10
            assert np.sum(mask[:90, 544:]) == np.sum(mask)
            shot = display(exe, path)
            pic.paste(shot, (32 + 660 * j, row))
            if i == 0:
                zoom.paste(
                    shot.crop((544, 0, 640, 90)).resize(
                        (480, 450), Image.Resampling.NEAREST
                    ),
                    (20 + 496 * j, 140),
                )
                label(
                    20 + 496 * j,
                    626,
                    f"高亮区线性均值   {y[mask].mean():.3f}",
                    24,
                    MINT if j == 2 else FG,
                )
            if not j:
                text(
                    32,
                    row + 390,
                    f"种子 {s}    ·    {int(mask.sum())} 个高亮像素",
                    24,
                    SOFT,
                )
                if not i:
                    passes(d, mask[:90, 544:])
                    assert len({v["evaluated_seed"] for v in meta.values()}) == 3
                continue
            log = (path.parent / "cpu.log").read_text()
            info = next(v for v in log.splitlines() if v.startswith("{"))
            assert json.loads(info)["seed"] == s and json.loads(info)["device"] == "cpu"
            active = re.findall(r"adaptive after\s+(\d+) spp:\s+([.\d]+)%", log)
            assert [int(k) for k, _ in active] == [16, 32, 48, 64]
            spp = 16 * (1 + sum(float(z) * 0.01 for _, z in active))
            bias, e = stat(y, truth)
            error = (y - truth) ** 2
            summaries.append(
                {
                    "mode": variants[j],
                    "seed": s,
                    "spp_est": spp,
                    "active64_pct": float(active[-1][1]),
                    "energy_pct": bias,
                    "nrmse_pct": e,
                    "high_pixels": int(mask.sum()),
                    "cy_mean": truth[mask].mean(),
                    "neo_mean": y[mask].mean(),
                    "sse_pct": 100 * error[mask].sum() / error.sum(),
                    "rest_nrmse": stat(y[~mask], truth[~mask])[1],
                }
            )
            text(
                32 + 660 * j,
                row + 390,
                f"线性 {e:.2f}%    ·    能量 {bias:+.2f}%    ·    约 {spp:.1f} spp",
                23,
                MINT if j == 2 else GOLD,
            )
    label(
        20,
        679,
        "遮罩只用于归因。所有画质判定均包含窗口，完整画面不做曝光匹配。",
        20,
        SOFT,
    )
    pic.save(d / "native.png")
    zoom.save(d / "window.png")
    save(d / "seed.csv", summaries)
    cross = []
    zones = []
    for arm in variants[1:]:
        pred = np.stack(groups[arm])
        target = np.stack(groups["cycles"])
        for i, k in enumerate((*SEEDS, "first_pair", "all")):
            for j, t in enumerate((*SEEDS, "first_pair", "all")):
                if max(i, j) > 2 and i != j:
                    continue
                a = pred[i] if i < 3 else pred[: i - 1].mean(0)
                b = target[j] if j < 3 else target[: j - 1].mean(0)
                bias, e = stat(a, b)
                cross.append(
                    {
                        "mode": arm,
                        "seed": k,
                        "reference": t,
                        "energy_pct": bias,
                        "linear_pct": e,
                        "passed": abs(bias) <= 2 and e <= 6,
                        "sum_x": a.sum(),
                        "sum_y": b.sum(),
                        "sq": np.square(a - b).sum(),
                        "power": np.square(b).sum(),
                    }
                )
        paired = np.square(pred.mean(0) - target.mean(0))
        total = paired + np.var(pred, 0) + np.var(target, 0)
        assert np.isclose(9 * total.sum(), sum(x["sq"] for x in cross[-11:-2]))
        for i in range(4):
            for j in range(4):
                tile = np.s_[90 * i : 90 * i + 90, 160 * j : 160 * j + 160]
                zones.append(
                    {
                        "mode": arm,
                        "y": 90 * i,
                        "x": 160 * j,
                        "error_share": total[tile].sum() / total.sum(),
                        "mean_share": paired[tile].sum() / total[tile].sum(),
                    }
                )
        metrics.append(
            {
                "mode": arm,
                "valid_metal_frames": 0,
                "speed": "",
                "cross": sum(int(x["passed"]) for x in cross[-11:-2]),
                "mean_error_share": paired.sum() / total.sum(),
                "neo_variance_share": np.var(pred, 0).sum() / total.sum(),
                "cycles_variance_share": np.var(target, 0).sum() / total.sum(),
                "linear": cross[-2]["linear_pct"],
                "energy": cross[-2]["energy_pct"],
            }
        )
    save(d / "speed.csv", metrics)
    save(d / "zones.csv", zones)
    save(d / "cross.csv", cross)
    print(metrics)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve() / "round126")
