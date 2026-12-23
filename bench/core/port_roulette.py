"""CPU-only ablation: defer roulette at bounce two, preserving the sampler dimension.

The instrumented source is disposable. All captured images are untimed and raw.
No part of the intervention is included in the candidate or scored as a speedup.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from port_noise import SCENES, SEEDS

REV = "c64f907"
BIN = Path(f"target/single/physics-{REV}/core_bench").resolve()
TRIAL = SEEDS[:16]


def patch(lib):
    path = lib / "src/pathtracer.rs"
    text = path.read_text()
    old = """                if s.next1() >= prob {
                    break;
                }
                tp = scale(tp, 1.0 / prob);"""
    start = text.index("// Russian roulette (Cycles: after min_bounce = 1)")
    assert text[start:].count(old) == 1
    new = """                let u = s.next1();
                static DEFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if bounce != 2 || !*DEFER.get_or_init(|| std::env::var("TEST_KEEP_B2").as_deref() == Ok("1")) {
                    if u >= prob {
                        break;
                    }
                    tp = scale(tp, 1.0 / prob);
                }"""
    path.write_text(text[:start] + text[start:].replace(old, new, 1))


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def plan(root):
    src = json.loads((root / "round60/cycles/plan.json").read_text())
    return {
        "cases": {
            f"{scene}_{seed}": {**src["cases"][scene + "_233"], "seed": seed}
            for scene in SCENES
            for seed in TRIAL
        }
    }


def render(root, d):
    d.mkdir()
    cases = plan(root)
    (d / "inputs.json").write_text(json.dumps(cases, indent=2))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NB_", "HB_", "PHYS_", "TEST_"))
    }
    for label, keep in [("original", "0"), ("keep", "1")]:
        dest = d / label
        dest.mkdir()
        cfg = {
            "NB_DEVICE": "cpu",
            "NB_OIDN_DEVICE": "cpu",
            "NB_RENDER_CORE": "1",
            "NB_PHYSICS_REFERENCE": "1",
            "NB_ADAPTIVE": "0",
            "RAYON_NUM_THREADS": "2",
            "TEST_KEEP_B2": keep,
        }
        log = subprocess.check_output(
            [str(BIN), str(d / "inputs.json"), str(dest), "cpu"],
            env={**env, **cfg},
            text=True,
        )
        actual = [json.loads(s) for s in log.splitlines() if s.startswith("{")]
        assert len(actual) == len(cases["cases"])
        receipts = {"source": REV, "hash": digest(BIN), "settings": cfg, "samples": {}}
        for r in actual:
            key = r["name"]
            assert (r["device"], r["denoiser"], r["spp"], r["seed"]) == (
                "cpu",
                "none",
                512,
                cases["cases"][key]["seed"],
            )
            receipts["samples"][key] = {**r, "sha256": digest(dest / (key + ".f32"))}
        (dest / "actual.json").write_text(json.dumps(receipts, indent=2))
        print(label, len(actual), flush=True)


def main():
    root = Path(sys.argv[1]).resolve()
    dest = root / "round64"
    if sys.argv[2] == "build":
        from physics_check import build

        build(REV, modify=patch)
    elif sys.argv[2] == "render":
        render(root, dest)
    elif sys.argv[2] == "score":
        score(root, dest)
    else:
        raise ValueError(sys.argv[2])


def score(root, d):
    import numpy as np
    from paired_pacing import save
    from physics_r2_report import FG, MINT, SOFT, canvas
    from PIL import Image

    def read(p):
        return json.loads(p.read_text())

    cases = read(d / "inputs.json")
    assert cases == plan(root)
    official = root / "physics-r2/c64f907f1cf2/cycles/physics"
    assert read(official / "plan.json") == read(root / "round60/cycles/plan.json")

    def img(path):
        x = np.fromfile(path, "<f4").reshape(40, 40, 3).astype(float)
        assert np.isfinite(x).all() and x.min() >= 0 and x.mean() > 0
        return x

    def error(a, b):
        return 100 * np.sqrt(np.mean((a - b) ** 2) / np.mean(b**2))

    rows, seeds = [], []
    panel, _, text = canvas(1750, 1030)
    text(45, 55, "玻璃接收面   /   第二跳的终止概率", 38, FG, True)
    text(1700, 59, "CPU    ·    16 个种子    ·    512 spp", 23, MINT, True, "rm")
    text(
        46,
        118,
        "两组光线使用相同的随机数。仅试验组保留第二跳原本要被随机终止的光路，同时取消该跳的存活权重补偿。",
        23,
        SOFT,
    )
    for j, title in enumerate(
        ["Cycles CPU", "Neo 原版", "第二跳全保留", "原版 16 种子", "试验 16 种子"]
    ):
        text(362 + 300 * j, 183, title, 24, FG, True, "mm")
    for i, scene in enumerate(SCENES):
        stack = {}
        for name, value in [("original", "0"), ("keep", "1")]:
            records = read(d / name / "actual.json")
            assert (
                records["hash"] == digest(BIN)
                and records["settings"]["TEST_KEEP_B2"] == value
            )
            images = []
            for seed in TRIAL:
                key = f"{scene}_{seed}"
                f = d / name / (key + ".f32")
                record = records["samples"][key]
                assert record["seed"] == seed and record["sha256"] == digest(f)
                images.append(img(f))
            stack[name] = np.stack(images)
        ctrl, alt = stack.values()
        cy = np.mean(
            [img(official / f"{scene}_{seed}.f32") for seed in TRIAL[:2]], axis=0
        )
        base = ctrl.mean(0)
        pair = ctrl[:2].mean(0)
        kept = alt[:2].mean(0)
        diff = (alt - ctrl).mean((1, 2, 3)) / base.mean() * 100

        def noise(frames, base=base):
            return 100 * np.sqrt(frames.var(0, ddof=1).mean() / 2 / np.mean(base**2))

        a, b = noise(ctrl), noise(alt)
        for seed, u, v, t in zip(TRIAL, ctrl, alt, diff):
            seeds.append(
                {
                    "scene": scene,
                    "seed": seed,
                    "original": u.mean(),
                    "keep": v.mean(),
                    "shift_pp": t,
                }
            )
        rows.append(
            {
                "scene": scene,
                "noise_2_original_pct": a,
                "noise_2_keep_pct": b,
                "noise_reduction_pct": 100 * (1 - b / a),
                "mean_change_pct": diff.mean(),
                "paired_se_pp": diff.std(ddof=1) / np.sqrt(len(TRIAL)),
                "pool_delta_pct": error(alt.mean(0), base),
                "original_pair_vs_cycles_cpu_pct": error(pair, cy),
                "keep_pair_vs_cycles_cpu_pct": error(kept, cy),
            }
        )
        white = 1.6 * np.quantile(base, 0.995)
        top = 232 + 351 * i
        text(45, top + 74, ["反照率 0.02", "反照率 0.60"][i], 23, FG, True)
        text(45, top + 134, "双种子噪声估计", 20, SOFT)
        text(45, top + 174, f"{a:.2f}% →", 26, MINT, True)
        text(45, top + 211, f"{b:.2f}%", 26, MINT, True)
        for j, x in enumerate([cy, pair, kept, base, alt.mean(0)]):
            y = np.clip(x / white, 0, 1)
            rgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)
            tile = Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).resize(
                (260, 260), Image.Resampling.NEAREST
            )
            panel.paste(tile, (232 + 300 * j, top))
            label = (
                "双种子参考"
                if j == 0
                else (
                    f"对 Cycles {error(x, cy):.2f}%"
                    if j < 3
                    else f"均值 {x.mean():.7f}"
                )
            )
            text(362 + 300 * j, top + 293, label, 22, FG, True, "mm")
    text(
        45,
        961,
        "前三列取种子 233 和 9941 的均值。噪声由各像素跨 16 个种子的样本方差估计。每行统一曝光。",
        22,
        SOFT,
    )
    text(
        45,
        997,
        "本对照只查噪声来源。未计时、未修改 Metal 正式路径，未替换原有验收结果。",
        22,
        SOFT,
    )
    panel.save(d / "compare.png")
    save(d / "noise.csv", rows)
    save(d / "seeds.csv", seeds)


if __name__ == "__main__":
    main()
