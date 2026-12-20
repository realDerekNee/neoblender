"""Diagnose the two R2 failures with disjoint seed groups. Never replace the R2 gate."""

import hashlib
import json
import sys
from pathlib import Path

import metal_batch as mb
import physical_depth as depth
import r2_timing as timed

SEEDS = (233, 9941, *(10007 + i * 997 for i in range(62)))
SCENES = ("port2", "port60")
PROGRAM = Path("target/single/paired-c64f907/core_bench").resolve()
LABELS = ("old", "fast", "cycles")
GROUPS = (2, 4, 8, 16, 32, 64)


def job(root):
    base = root / "round60"
    assert len(set(SEEDS)) == 64
    config = timed.load(base / "build.json")
    assert (
        config["sha"].startswith("c64f907")
        and hashlib.sha256(PROGRAM.read_bytes()).hexdigest() == config["binary_sha256"]
    )
    plan = timed.load(base / "cycles/plan.json")
    cases = {}
    for seed in SEEDS[2:]:
        for scene in SCENES:
            src = plan["cases"][scene + "_233"]
            assert (src["w"], src["h"], src["spp"], src["denoise"]) == (
                40,
                40,
                512,
                False,
            )
            cases[f"{scene}_{seed}"] = {**src, "seed": seed}
    return {**plan, "cases": cases}


def main():
    root = Path(sys.argv[1]).resolve()
    d = root / "round62"
    cmd = sys.argv[2]
    if cmd == "run":
        plan = job(root)
        (d / "cycles").mkdir(parents=True, exist_ok=False)
        (d / "paired_metal.py").write_text(timed.timed_script())
        depth.write(d / "cycles/plan.json", plan)
        depth.write(d / "build.json", timed.load(root / "round60/build.json"))
        mb.batch(d, str(root), "worker")
    elif cmd == "joint":
        import reject_shading as reject

        nxt = root / "round63"
        assert (
            not (d / "lease.json").exists() and not (d / "cycles/blender.log").exists()
        )
        assert timed.load(d / "cycles/plan.json") == job(root)
        inputs = (root / "round59/inputs.json").read_bytes()
        if nxt.exists():
            # Resume a cancelled queue entry only before the first render.
            assert {f.name for f in nxt.iterdir()} == {"inputs.json", "config.json"}
            assert (nxt / "inputs.json").read_bytes() == inputs
            assert timed.load(nxt / "config.json") == reject.config(nxt)
        else:
            nxt.mkdir()
            (nxt / "inputs.json").write_bytes(inputs)
            depth.write(nxt / "config.json", reject.config(nxt))
        mb.batch(d, str(root), "joint-worker")
        assert timed.load(d / "completed.json") == ["ports", "shading"]
        depth.write(
            nxt / "lease.json",
            {**timed.load(d / "lease.json"), "shared_with": "round62"},
        )
    elif cmd in ("worker", "joint-worker"):
        mb.locked()
        plan = d / "cycles/plan.json"
        assert timed.load(plan) == job(root)
        timed.worker(d, "cycles")
        for name in LABELS[:2]:
            depth.capture(
                d / name,
                PROGRAM,
                plan,
                timed.load(root / "round60" / name / "settings.json"),
            )
        mb.locked()
        if cmd == "joint-worker":
            import reject_shading as reject

            depth.write(d / "completed.json", ["ports"])
            reject.worker(root / "round63")
            depth.write(d / "completed.json", ["ports", "shading"])
    elif cmd == "score":
        score(root, d)
    else:
        raise ValueError(cmd)


def score(root, d):
    import math
    from statistics import median

    import numpy as np
    from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
    from PIL import Image

    assert timed.load(d / "cycles/plan.json") == job(root)
    assert timed.load(d / "build.json") == timed.load(root / "round60/build.json")
    sys.path.insert(0, str(timed.AUDIT))
    import accept as a

    assert tuple(a.SEEDS) == SEEDS[:2]
    base = root / "round60"
    official = json.loads(json.dumps(a.plan("physics")))
    assert timed.load(base / "cycles/plan.json") == official
    old = {r["scene"]: r for r in read(base / "matched.csv")}
    values, times = {}, []
    for folder, subset in [(base, SEEDS[:2]), (d, SEEDS[2:])]:
        assert 0 < timed.load(folder / "lease.json")["seconds"] < 600
        assert (folder / "paired_metal.py").read_text() == timed.timed_script()
        actual = {label: timed.load(folder / label / "actual.json") for label in LABELS}
        for tag in LABELS[:2]:
            assert timed.load(folder / tag / "settings.json") == timed.load(
                base / tag / "settings.json"
            )
        for seed in subset:
            for scene in SCENES:
                k = f"{scene}_{seed}"
                v = {**official["cases"][scene + "_233"], "seed": seed}
                ms = {"case": scene, "seed": seed, "spp": 512}
                for label in LABELS:
                    rec = actual[label][k]
                    if label == "cycles":
                        assert (
                            rec["devices"] == ["Apple M4 Pro (GPU - 20 cores)"]
                            and rec["blender"] == "5.3.0"
                        )
                        assert rec["settings"] == {
                            **official["cycles"],
                            "samples": 512,
                            "seed": seed,
                        }
                    else:
                        assert (
                            rec["device"],
                            rec["denoiser"],
                            rec["seed"],
                            rec["spp"],
                        ) == ("metal", "none", seed, 512)
                    assert len(rec["ms"]) == 3 and min(rec["ms"]) > 0
                    ms[label + "_ms"] = median(rec["ms"])
                    x = a.rgb(folder / label, k, v)
                    assert x.mean() > 0 and x.min() >= -1e-6
                    values[label, scene, seed] = x.astype(float)
                times.append(ms)
    a.save(d / "times.csv", times)
    metrics, blocks, shots = [], [], {}
    for scene in SCENES:
        y = np.stack([values["cycles", scene, s] for s in SEEDS])
        for tag in LABELS[:2]:
            x = np.stack([values[tag, scene, s] for s in SEEDS])
            for n in GROUPS:
                # Compare disjoint groups at the same total sample count.
                a1 = x.reshape(64 // n, n, 40, 40, 3).mean(1)
                b1 = y.reshape(64 // n, n, 40, 40, 3).mean(1)
                errors = []
                for j, (u, v) in enumerate(zip(a1, b1)):
                    err = float(a.nrmse(u, v))
                    errors.append(err)
                    blocks.append(
                        {
                            "scene": scene,
                            "path": tag,
                            "seeds": n,
                            "block": j,
                            "nrmse_pct": err,
                            "bias_pct": a.meanerr(u, v),
                        }
                    )
                u, v = a1[0], b1[0]
                noise = 100 * math.sqrt(
                    (x[:n] - y[:n]).var(0, ddof=1).mean() / n / np.mean(v**2)
                )
                if n == 2 and tag == "fast":
                    assert abs(float(old[scene]["nrmse_pct"]) - errors[0]) < 1e-5
                metrics.append(
                    {
                        "scene": scene,
                        "path": tag,
                        "seeds": n,
                        "spp_total": 512 * n,
                        "prefix_pct": errors[0],
                        "prefix_bias_pct": a.meanerr(u, v),
                        "prefix_noise_est_pct": noise,
                        "blocks": len(errors),
                        "spatial_le_6": sum(e <= 6 for e in errors),
                        "median_pct": median(errors),
                        "min_pct": min(errors),
                        "max_pct": max(errors),
                    }
                )
                shots[tag, scene, n] = u
                shots["cycles", scene, n] = v
    a.save(d / "groups.csv", blocks)
    a.save(d / "convergence.csv", metrics)
    for p in d.glob("*.csv"):
        p.write_text(p.read_text())

    panel, draw, text = canvas(1730, 1750)
    text(45, 56, "玻璃接收面   /   增加独立种子", 39, FG, True)
    text(1684, 56, "M4 PRO   ·   METAL   /   40 × 40", 24, MINT, True, "rm")
    text(
        46,
        116,
        "每个种子固定 512 spp。图与误差取最前 N 个种子平均。右侧统计全部 64 个种子按顺序分组的空间误差。",
        23,
        SOFT,
    )
    for x, title in zip(
        [135, 334, 516, 698, 886, 1090, 1321, 1550],
        [
            "反照率",
            "原路径",
            "优化内核",
            "Cycles",
            "绝对差 × 4",
            "空间误差",
            "分组中位数",
            "≤ 6% 组数",
        ],
    ):
        text(x, 190, title, 22, SOFT, True, "mm")
    for j, scene in enumerate(SCENES):
        white = np.quantile(shots["cycles", scene, 64], 0.995) * 1.6
        for i, n in enumerate([2, 8, 32, 64]):
            cy = shots["cycles", scene, n]
            fast = shots["fast", scene, n]
            row = next(
                m
                for m in metrics
                if m["path"] == "fast" and m["scene"] == scene and m["seeds"] == n
            )
            y = 313 + 181 * (4 * j + i)
            if (i + j) % 2 == 0:
                draw.rounded_rectangle(
                    (22, y - 88, 1708, y + 88), radius=14, fill=PANEL
                )
            text(56, y - 18, ["0.02", "0.60"][j], 28, FG, True)
            text(56, y + 25, f"{n} 个种子", 22, SOFT)
            for x, im in zip(
                [334, 516, 698, 886],
                [shots["old", scene, n], fast, cy, 4 * abs(fast - cy)],
            ):
                p = np.clip(im / white, 0, 1)
                p = np.where(p <= 0.0031308, 12.92 * p, 1.055 * p ** (1 / 2.4) - 0.055)
                tile = Image.fromarray(np.rint(p * 255).astype(np.uint8))
                panel.paste(
                    tile.resize((152, 152), Image.Resampling.NEAREST), (x - 76, y - 76)
                )
            for x, v in zip([1090, 1321], [row["prefix_pct"], row["median_pct"]]):
                text(x, y, f"{v:.2f}%", 30, MINT if v <= 6 else GOLD, True, "mm")
            text(
                1550, y, f"{row['spatial_le_6']} / {row['blocks']}", 27, FG, True, "mm"
            )
    text(
        44,
        1689,
        "单次验收固定为前两个种子。增加种子仅作收敛诊断，不改写原评分。两种反照率分别统一曝光，差图为优化内核与 Cycles 的线性绝对差。",
        21,
        SOFT,
    )
    panel.save(d / "compare.png")


if __name__ == "__main__":
    main()
