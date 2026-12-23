"""Untimed CPU convergence check for the two ports. Retain the original R2 evidence."""

import json
import os
import subprocess
import sys
from pathlib import Path

import metal_batch as mb
import port_roulette as rr
import r2_timing as timed
from port_noise import GROUPS, SCENES, SEEDS


def plan(root, seeds):
    ref = timed.load(root / "round60/cycles/plan.json")
    return {
        **ref,
        "cases": {
            f"{s}_{i}": {**ref["cases"][s + "_233"], "seed": i}
            for s in SCENES
            for i in seeds
        },
    }


def render(root, d):
    d.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NB_", "HB_", "PHYS_", "TEST_", "BENCH_"))
    }
    folder = d / "cycles"
    folder.mkdir()
    recipe = plan(root, SEEDS[2:])
    (folder / "plan.json").write_text(json.dumps(recipe, indent=2))
    body = (
        (timed.AUDIT / "paired_cycles.py")
        .read_text()
        .replace("s.render.threads = 5", "s.render.threads = 2")
    )
    assert "s.cycles.device = 'CPU'" in body and "s.render.threads = 2" in body
    body = body.replace(
        "    bpy.ops.render.render(write_still=True)",
        "    assert s.cycles.device == 'CPU'\n    bpy.ops.render.render(write_still=True)",
    ).replace(
        "dict(blender=bpy.app.version_string",
        "dict(device=s.cycles.device,blender=bpy.app.version_string",
    )
    (folder / "pairs.py").write_text(body)
    with (folder / "cpu.log").open("w") as f:
        subprocess.run(
            [
                mb.BLENDER,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--threads",
                "2",
                "--python-exit-code",
                "2",
                "--python",
                str(folder / "pairs.py"),
                "--",
                str(folder / "plan.json"),
            ],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    assert len(timed.load(folder / "actual.json")) == len(recipe["cases"])
    print("Cycles CPU", len(recipe["cases"]), flush=True)
    job = plan(root, SEEDS[len(rr.TRIAL) :])
    (d / "inputs.json").write_text(json.dumps(job, indent=2))
    for tag in ("original", "keep"):
        spec = timed.load(d.parent / tag / "actual.json")
        assert (
            rr.digest(rr.BIN) == spec["hash"] and spec["settings"]["NB_DEVICE"] == "cpu"
        )
        dest = d / tag
        dest.mkdir()
        log = subprocess.check_output(
            [str(rr.BIN), str(d / "inputs.json"), str(dest), "cpu"],
            env={**env, **spec["settings"]},
            text=True,
        )
        spec["samples"] = {}
        for rec in [json.loads(s) for s in log.splitlines() if s.startswith("{")]:
            key = rec["name"]
            assert (rec["device"], rec["spp"], rec["denoiser"], rec["seed"]) == (
                "cpu",
                512,
                "none",
                job["cases"][key]["seed"],
            )
            spec["samples"][key] = {**rec, "sha256": rr.digest(dest / (key + ".f32"))}
        assert set(spec["samples"]) == set(job["cases"])
        (dest / "actual.json").write_text(json.dumps(spec, indent=2))
        print(tag, len(spec["samples"]), flush=True)


def main():
    root = Path(sys.argv[1]).resolve()
    d = root / "round64/ensemble"
    if sys.argv[2] == "render":
        render(root, d)
    elif sys.argv[2] == "score":
        score(root, d)
    else:
        raise ValueError(sys.argv[2])


def score(root, d):
    import numpy as np
    from paired_pacing import save
    from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas

    official = root / "physics-r2/c64f907f1cf2/cycles/physics"
    assert timed.load(d / "inputs.json") == plan(root, SEEDS[len(rr.TRIAL) :])
    assert timed.load(d / "cycles/plan.json") == plan(root, SEEDS[2:])
    assert timed.load(d.parent / "inputs.json") == rr.plan(root)
    assert timed.load(official / "plan.json") == timed.load(
        root / "round60/cycles/plan.json"
    )
    spec = plan(root, SEEDS)
    entries = {
        p: timed.load(p / "actual.json")
        for p in [
            d / "cycles",
            official,
            *(x / name for x in (d, d.parent) for name in ("original", "keep")),
        ]
    }
    sys.path.insert(0, str(timed.AUDIT))
    import accept as a

    aggregate, blocks = [], []
    for scene in SCENES:
        stack = {}
        for mode in ("cycles", "original", "keep"):
            images = []
            for seed in SEEDS:
                key = f"{scene}_{seed}"
                case = spec["cases"][key]
                if mode == "cycles":
                    folder = official if seed in SEEDS[:2] else d / "cycles"
                    rec = entries[folder][key]
                    assert rec["settings"] == dict(
                        spec["cycles"], samples=512, seed=seed
                    )
                    if seed not in SEEDS[:2]:
                        assert rec["device"] == "CPU"
                else:
                    folder = (d.parent if seed in rr.TRIAL else d) / mode
                    info = entries[folder]
                    assert info["settings"]["TEST_KEEP_B2"] == (
                        "0" if mode == "original" else "1"
                    )
                    rec = info["samples"][key]
                    assert (
                        rec["device"],
                        rec["spp"],
                        rec["seed"],
                        rec["denoiser"],
                    ) == ("cpu", 512, seed, "none")
                    assert rec["sha256"] == rr.digest(folder / (key + ".f32"))
                images.append(a.rgb(folder, key, case))
            stack[mode] = np.stack(images)
        cy = stack["cycles"]
        for mode in ("original", "keep"):
            images = stack[mode]
            for n in GROUPS:

                def group(frames, n=n):
                    return frames.reshape(-1, n, 40, 40, 3).mean(axis=1)

                x = group(images)
                y = group(cy)
                errors = []
                for k, (left, right) in enumerate(zip(x, y)):
                    error = a.nrmse(left, right)
                    blocks.append(
                        {
                            "scene": scene,
                            "mode": mode,
                            "n": n,
                            "block": k,
                            "spatial_pct": error,
                            "energy_pct": a.meanerr(left, right),
                        }
                    )
                    errors.append(error)
                relative = np.mean(cy.mean(axis=0) ** 2)
                aggregate.append(
                    {
                        "scene": scene,
                        "mode": mode,
                        "n": n,
                        "groups": len(x),
                        "prefix_pct": errors[0],
                        "median_pct": float(np.median(errors)),
                        "max_pct": max(errors),
                        "min_pct": min(errors),
                        "under_6": sum(v <= 6 for v in errors),
                        "bias_pct": a.meanerr(x[0], y[0]),
                        "neo_estimate_pct": 100
                        * np.sqrt(images.var(axis=0, ddof=1).mean() / n / relative),
                        "cycles_estimate_pct": 100
                        * np.sqrt(cy.var(axis=0, ddof=1).mean() / n / relative),
                        "paired_estimate_pct": 100
                        * np.sqrt(
                            (images - cy).var(axis=0, ddof=1).mean() / n / relative
                        ),
                    }
                )
    save(d / "convergence.csv", aggregate)
    save(d / "groups.csv", blocks)
    panel, draw, text = canvas(1820, 1000)
    text(50, 55, "玻璃噪声   /   64 个种子交叉验证", 38, FG, True)
    text(1775, 56, "Neo CPU   ×   Cycles CPU", 23, MINT, True, "rm")
    text(
        50,
        117,
        "每张固定 512 spp。横轴为每组种子数，纵轴为组内两引擎平均图的线性 NRMSE，均使用倍数刻度。纵线为分组范围。",
        23,
        SOFT,
    )
    for j, (name, c) in enumerate(
        [
            ("原版与 Cycles", MINT),
            ("第二跳全保留与 Cycles", "#91aefa"),
            ("6% 空间上限", GOLD),
        ]
    ):
        x = 56 + j * 475
        draw.line((x, 184, x + 62, 184), fill=c, width=4)
        text(x + 77, 184, name, 22, c, True)

    def ypos(val):
        return 327 + np.log2(32 / val) * 89

    for i, scene in enumerate(SCENES):
        x0 = 37 + 880 * i
        draw.rounded_rectangle((x0, 233, x0 + 852, 854), radius=15, fill=PANEL)
        text(x0 + 33, 274, ["反照率 0.02", "反照率 0.60"][i], 27, FG, True)
        for level in (1, 2, 4, 6, 8, 16, 32):
            y = ypos(level)
            color = GOLD if level == 6 else SOFT
            draw.line(
                (x0 + 91, y, x0 + 807, y),
                fill=GOLD if level == 6 else "#324257",
                width=2,
            )
            text(x0 + 77, y, str(level) + "%", 19, color, False, "rm")
        for j, n in enumerate(GROUPS):
            text(x0 + 133 + 121 * j, 815, str(n), 21, FG, True, "mm")
        for mode, c, dx, offset in [
            ("original", MINT, -5, -22),
            ("keep", "#91aefa", 5, 25),
        ]:
            rows = [m for m in aggregate if m["scene"] == scene and m["mode"] == mode]
            coords = [
                (x0 + 133 + 121 * j + dx, ypos(r["median_pct"]))
                for j, r in enumerate(rows)
            ]
            draw.line(coords, fill=c, width=4)
            for (x, y), r in zip(coords, rows):
                draw.line(
                    (x, ypos(r["min_pct"]), x, ypos(r["max_pct"])), fill=c, width=3
                )
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=c)
                text(x, y + offset, f"{r['median_pct']:.2f}", 19, c, True, "mm")
    text(
        50,
        912,
        "曲线为所有互不重叠分组的中位数。2 个种子时有 32 组，64 个种子时仅 1 组。总样本预算随组大小增加。",
        23,
        SOFT,
    )
    text(50, 957, "只用于诊断收敛，不参与 Metal 速度或统一验收计分。", 22, GOLD)
    panel.save(d / "convergence.png")


if __name__ == "__main__":
    main()
