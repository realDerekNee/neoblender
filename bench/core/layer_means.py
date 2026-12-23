"""Paired Metal shader ablation, using the audit's raw RGB capture. No cross-engine ratios."""

import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from statistics import median

import metal_batch as mb
import numpy as np
from physics_check import build, work
from PIL import Image
from score import csvout, records, sheet

root = Path(sys.argv[1]).resolve()
stage = root / "round52"
rev = sys.argv[3]
assert rev.isalnum()
groups = ("off1", "on1", "on2", "off2")
labels = ["介质", "清漆", "混合", "变粗糙度", "无涂层对照"]
seeds = [123, 233, 9941, 91387]  # first run per material warms caches
width, height, samples = 192, 128, 32


def inputs():
    prior = (
        root
        / "physics-r2/c5bf6344c293/probe-0-c5bf6344c293/physics/probe-0-c5bf6344c293/inputs.json"
    )
    old = json.loads(prior.read_text())["cases"]
    materials = [
        {"ior": 1.5},
        {"ior": 1.5, "clearcoat": 1.0, "clearcoat_roughness": 0.35},
        {"ior": 1.44, "clearcoat": 0.5, "clearcoat_roughness": 0.21, "metallic": 0.24},
        {
            "ior": 1.58,
            "procedural": {"type": "brushed_metal", "scale": 16.0, "strength": 0.52},
        },
        {"ior": 1.0},
    ]
    cases = {}
    for i, m in enumerate(materials):
        scene = deepcopy(old["cornell_233"])
        for obj in scene["objects"].values():
            obj["material"].update(m)
        for j, seed in enumerate(seeds):
            cases[f"m{i}_{j}"] = dict(
                scene, w=width, h=height, seed=seed, spp=samples, denoise=False
            )
    return {"cases": cases}


def run(name):
    target = stage / name
    target.mkdir(exist_ok=True)
    receipt = stage / f"{name}.jsonl"
    cache = name.startswith("on")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    env.update(
        NB_RENDER_CORE="1",
        NB_WAVEFRONT="1",
        NB_PHYSICS_REFERENCE="1",
        NB_DEBUG="1",
        NB_CORE_LAYER_MEAN=str(int(cache)),
        RAYON_NUM_THREADS="5",
    )
    binary = work / ("physics-" + rev) / "core_bench"
    cmd = [str(binary), str(stage / "inputs.json"), str(target), "metal"]
    log = stage / f"{name}.log"
    mb.locked()
    start = time.strftime("%FT%T")
    output = mb.run_child(cmd, env, log)
    log.write_text(f"clear / flock + PID {os.getppid()} {start}\n" + output)
    data = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert len(data) == len(labels) * len(seeds)
    assert all(
        v["device"] == "metal" and v["denoiser"] == "none" and v["trace_ms"] > 0
        for v in data
    )
    preparations = output.count("prepared reference layer means")
    assert 4 <= preparations <= 16 if cache else preparations == 0, (
        preparations,
        output[-300:],
    )
    receipt.write_text("".join(json.dumps(x) + "\n" for x in data))
    print(name, "complete", flush=True)


def score():
    from product_metrics import audit

    assert 0 < json.loads((stage / "lease.json").read_text())["seconds"] < 600
    audit(stage)
    checks = records_by_group()
    assert set(checks) == set(groups)
    expected = inputs()["cases"]
    rows, tiles, table = [], [], []
    for i, title in enumerate(labels):
        times = {}
        frames = {}
        for group in groups:
            times[group] = []
            for j, seed in enumerate(seeds):
                key = f"m{i}_{j}"
                record = checks[group][key]
                assert (
                    expected[key]["seed"] == record["seed"] == seed
                    and record["spp"] == samples
                )
                if j:
                    times[group].append(record["trace_ms"])
                a = (
                    np.fromfile(stage / group / (key + ".f32"), "<f4")
                    .astype(float)
                    .reshape(height, width, 3)
                )
                assert np.isfinite(a).all() and a.min() >= -1e-6
                frames[group, j] = a
        for k in (1, 2):
            for j, seed in enumerate(seeds):
                ref = frames[f"off{k}", j]
                cur = frames[f"on{k}", j]
                diff = cur - ref
                rows.append(
                    {
                        "material": i,
                        "pair": k,
                        "seed": seed,
                        "warm": j != 0,
                        "off_ms": checks[f"off{k}"][f"m{i}_{j}"]["trace_ms"],
                        "on_ms": checks[f"on{k}"][f"m{i}_{j}"]["trace_ms"],
                        "changed_pixels": int((np.abs(diff).max(-1) > 0).sum()),
                        "max_abs": float(abs(diff).max()),
                        "mean_delta_pct": 100 * (cur.sum() / ref.sum() - 1),
                        "nrmse_pct": 100 * np.linalg.norm(diff) / np.linalg.norm(ref),
                    }
                )
        subset = [r for r in rows if r["material"] == i]
        table.append(
            {
                "material": i,
                "label": title,
                "off_ms": round(median(times["off1"] + times["off2"]), 4),
                "on_ms": round(median(times["on1"] + times["on2"]), 4),
                "peak_nrmse_pct": max(r["nrmse_pct"] for r in subset),
                "peak_mean_delta_pct": max(abs(r["mean_delta_pct"]) for r in subset),
                "max_abs": max(r["max_abs"] for r in subset),
            }
        )
        line = []
        for col, (img, caption) in enumerate(
            [
                (frames["off1", 1], "原积分"),
                (frames["on1", 1], "材质预计算"),
                (abs(frames["off1", 1] - frames["on1", 1]) * 100, "绝对差 × 100"),
            ]
        ):
            path = stage / f"tile-{i}-{col}.png"
            rgb = np.clip(img * 2, 0, 1)
            rgb = np.where(
                rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055
            )
            Image.fromarray(np.rint(rgb * 255).astype("uint8")).resize(
                (width * 2, height * 2), Image.Resampling.NEAREST
            ).save(path)
            line.append((path, f"{title}    /    {caption}"))
        tiles.append(line)
    csvout(stage / "raw.csv", rows)
    csvout(stage / "speed.csv", table)
    sheet(
        stage / "compare.png",
        "清漆和介质层着色    /    固定 32 spp",
        tiles,
        view="物理档局部试验    /    种子 233    /    2 倍放大，sRGB",
    )
    print(*table, sep="\n")


def records_by_group():
    return {g: {v["name"]: v for v in records(stage / (g + ".jsonl"))} for g in groups}


if __name__ == "__main__":
    action = sys.argv[2]
    if action == "build":
        build(rev, trace=True)
    else:
        stage.mkdir(exist_ok=True)
        config = stage / "recipe.json"
        params = {
            "revision": rev,
            "groups": groups,
            "seeds": seeds,
            "spp": samples,
            "w": width,
            "h": height,
            "reference": "NB_PHYSICS_REFERENCE=1",
            "switch": "NB_CORE_LAYER_MEAN",
        }
        if action == "run" and not config.exists():
            (stage / "inputs.json").write_text(json.dumps(inputs(), indent=2) + "\n")
            config.write_text(json.dumps(params, indent=2) + "\n")
        assert json.loads(config.read_text()) == json.loads(json.dumps(params))
        assert json.loads((stage / "inputs.json").read_text()) == inputs()
        if action == "run":
            mb.batch(stage, str(root), "worker", rev)
        elif action == "worker":
            for group in groups:
                run(group)
        elif action == "score":
            score()
        else:
            raise SystemExit("expected build, run or score")
