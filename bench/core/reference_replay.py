"""Ablate fixed reference slots without editing the official audit or its flags.

Use exactly the 52 physical inputs plus the coated/material variants, and
compare linear RGB before display. No claim of audit equivalence or speedup.
"""

import json
import os
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import numpy as np
from physics_r2_report import FG, MINT, PANEL, SOFT, canvas
from PIL import Image
from score import csvout

rev = "2227d76"
binary = Path(f"target/single/physics-{rev}/core_bench").resolve()
root = Path(sys.argv[1]).resolve()
audit = (
    root / "physics-r2/c5bf6344c293/probe-0-c5bf6344c293/physics/probe-0-c5bf6344c293"
)
stage = root / "round55"
switches = {
    "base": ("0", "0"),
    "means": ("1", "0"),
    "slots": ("1", "1"),
    "fixed": ("1", "2"),
}


def inputs():
    old = json.loads((audit / "inputs.json").read_text())["cases"]
    new = json.loads((root / "round52/inputs.json").read_text())["cases"]
    assert len(old) == 52 and len(new) == 20
    return {**old, **new}


def run():
    mb.locked()
    casefile = stage / "inputs.json"
    cases = json.loads(casefile.read_text())["cases"]
    assert cases == inputs()
    for variant, (mean, slots) in switches.items():
        d = stage / variant
        d.mkdir(exist_ok=True)
        cfg = {
            "NB_RENDER_CORE": "1",
            "NB_WAVEFRONT": "1",
            "NB_PHYSICS_REFERENCE": "1",
            "NB_DEBUG": "1",
            "NB_CORE_LAYER_MEAN": mean,
            "NB_CORE_LOBES": slots,
            "RAYON_NUM_THREADS": "5",
        }
        (d / "settings.json").write_text(json.dumps(cfg, indent=2))
        data = mb.run_child(
            [str(binary), str(casefile), str(d), "metal"],
            {**os.environ, **cfg},
            d / "run.log",
        )
        runs = {
            r["name"]: r
            for r in [json.loads(x) for x in data.splitlines() if x.startswith("{")]
        }
        assert set(runs) == set(cases)
        assert all(
            r["device"] == "metal"
            and r["denoiser"] == "none"
            and r["spp"] == cases[k]["spp"]
            and r["seed"] == cases[k]["seed"]
            for k, r in runs.items()
        )
        (d / "actual.json").write_text(json.dumps(runs, indent=2))
        print(variant, len(runs), flush=True)


def score():
    assert json.loads((stage / "inputs.json").read_text())["cases"] == inputs()
    assert 0 < json.loads((stage / "lease.json").read_text())["seconds"] < 600
    dims = inputs()

    def pixels(folder, key):
        v = dims[key]
        rgb = (
            np.fromfile(folder / (key + ".f32"), "<f4")
            .reshape(v["h"], v["w"], 3)
            .astype(float)
        )
        assert np.isfinite(rgb).all()
        return rgb

    rows, summary = [], []
    stats = {s: json.loads((stage / s / "actual.json").read_text()) for s in switches}
    for a, b in [
        ("audit", "base"),
        ("base", "means"),
        ("means", "slots"),
        ("slots", "fixed"),
        ("base", "fixed"),
    ]:
        for k in dims:
            if a == "audit" and not (audit / (k + ".f32")).exists():
                continue
            x = pixels(audit if a == "audit" else stage / a, k)
            y = pixels(stage / b, k)
            diff = abs(x - y)
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "case": k,
                    "changed_pixels": int((diff.max(-1) != 0).sum()),
                    "size": diff.size // 3,
                    "max_abs": diff.max(),
                    "nrmse_pct": 100
                    * np.sqrt(np.mean(diff**2) / max(1e-24, np.mean(x * x))),
                    "energy_delta_pct": 100 * (y.sum() - x.sum()) / max(1e-12, x.sum()),
                    "a_trace_ms": stats[a][k]["trace_ms"] if a != "audit" else "",
                    "b_trace_ms": stats[b][k]["trace_ms"],
                }
            )
        subset = [r for r in rows if r["a"] == a and r["b"] == b]
        assert len(subset) == (52 if a == "audit" else 72)
        summary.append(
            {
                "a": a,
                "b": b,
                "frames": len(subset),
                "identical": sum(r["changed_pixels"] == 0 for r in subset),
                "pixels": sum(r["size"] for r in subset),
                "changed_pixels": sum(r["changed_pixels"] for r in subset),
                "max_abs": max(r["max_abs"] for r in subset),
                "peak_nrmse_pct": max(r["nrmse_pct"] for r in subset),
                "peak_energy_pct": max(abs(r["energy_delta_pct"]) for r in subset),
            }
        )
    costs = []
    for i, name in enumerate(("介质", "清漆", "混合", "变粗糙度", "无涂层对照")):
        row = {
            label + "_ms": median(records[f"m{i}_{n}"]["trace_ms"] for n in (1, 2, 3))
            for label, records in stats.items()
        }
        costs.append(
            {
                "label": name,
                **row,
                "reduced_pct": 100 * (1 - row["fixed_ms"] / row["base_ms"]),
            }
        )
    csvout(stage / "speed.csv", costs)
    csvout(stage / "raw.csv", rows)
    csvout(stage / "summary.csv", summary)
    print(*summary, sep="\n")
    panel, draw, text = canvas(1470, 1190)
    text(40, 55, "物理着色器    /    固定槽位复核", 38, FG, True)
    text(
        40,
        109,
        "同一输入和种子。线性绝对误差先放大 100 倍再转 sRGB，逐帧 NRMSE 来自完整精度 RGB。",
        23,
        SOFT,
    )
    for j, name in enumerate(["固定槽位", "共享清漆计算", "绝对差 × 100"]):
        text(467 + 382 * j, 167, name, 23, MINT, True, "mm")
    for i, (key, title) in enumerate(
        [
            ("m1_1", "清漆"),
            ("m2_1", "多层混合"),
            ("m3_1", "变粗糙度"),
            ("roughglass_233", "粗糙玻璃"),
        ]
    ):
        x, y = pixels(stage / "slots", key), pixels(stage / "fixed", key)
        pos = 304 + 244 * i
        draw.rounded_rectangle((22, pos - 116, 1448, pos + 116), radius=15, fill=PANEL)
        row = next(
            r for r in rows if (r["a"], r["b"], r["case"]) == ("slots", "fixed", key)
        )
        text(47, pos - 26, title, 25, FG, True)
        text(47, pos + 25, f"{row['nrmse_pct']:.6f}%", 21, MINT)
        for j, img in enumerate([x, y, abs(x - y) * 100]):
            v = np.clip(img * (2 if i < 3 else 1), 0, 1)
            tile = Image.fromarray(
                np.rint(
                    255
                    * np.where(
                        v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055
                    )
                ).astype(np.uint8)
            )
            tile = tile.resize(
                (round(tile.width / tile.height * 216), 216), Image.Resampling.NEAREST
            )
            panel.paste(tile, (467 + 382 * j - tile.width // 2, pos - 108))
    panel.save(stage / "compare.png")


if __name__ == "__main__":
    stage.mkdir(exist_ok=True)
    if sys.argv[2] == "run":
        assert binary.exists()
        (stage / "inputs.json").write_text(json.dumps({"cases": inputs()}))
        mb.batch(stage, str(root), "worker")
    elif sys.argv[2] == "worker":
        run()
    elif sys.argv[2] == "score":
        score()
    else:
        raise ValueError(sys.argv[2])
