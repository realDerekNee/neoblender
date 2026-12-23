"""Reproduce R2's physical pair plan on both Metal devices, including timed images."""

import json
import os
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb

REV = "c5bf634"
AUDIT = Path(".audit/tools-r2/bench/physics").resolve()
BINARY = Path(f"target/single/paired-{REV}/core_bench").resolve()


def timed_script():
    src = (AUDIT / "paired_cycles.py").read_text()
    for before, after in [
        ("    s.cycles.device = 'CPU'", mb.ENABLE),
        ("    bpy.ops.render.render(write_still=True)", mb.TIMED),
        (
            "settings=actual,",
            "settings=actual, devices=devices, ms=ms[1:], cold_ms=ms[0], gross=gross, write=write,",
        ),
    ]:
        assert src.count(before) == 1
        src = src.replace(before, after)
    return src


def load(file):
    return json.loads(file.read_text())


def worker(out, which):
    mb.locked()
    d = out / which
    d.mkdir(exist_ok=True)
    if which == "cycles":
        script = out / "paired_metal.py"
        assert script.read_text() == timed_script()
        mb.run_child(
            [
                mb.BLENDER,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "2",
                "--python",
                str(script),
                "--",
                str(d / "plan.json"),
            ],
            os.environ,
            d / "blender.log",
        )
    else:
        assert which == "neo"
        cfg = load(d / "settings.json")
        data = mb.run_child(
            [str(BINARY), str(out / "cycles/plan.json"), str(d), "metal"],
            dict(os.environ, **cfg),
            d / "metal.log",
        )
        lines = [json.loads(line) for line in data.splitlines() if line.startswith("{")]
        assert lines and all(
            r["device"] == "metal" and r["denoiser"] == "none" for r in lines
        )
        (d / "actual.json").write_text(
            json.dumps({r["name"]: r for r in lines}, indent=2)
        )
    print(which, len(load(d / "actual.json")), "timed fixtures", flush=True)


def prepare(root, dest):
    ref = root / "physics-r2/c5bf6344c293"
    probe = ref / "probe-0-c5bf6344c293"
    neo = probe / "physics" / probe.name
    src = ref / "cycles/physics" / "plan.json"
    cfg = load(neo / "settings.json")
    cfg.pop("NB_BENCH_LOCK")
    assert cfg == {
        "NB_RENDER_CORE": "1",
        "NB_WAVEFRONT": "1",
        "NB_PHYSICS_REFERENCE": "1",
    }
    assert BINARY.exists()
    (dest / "cycles").mkdir(parents=True, exist_ok=True)
    (dest / "neo").mkdir(exist_ok=True)
    (dest / "paired_metal.py").write_text(timed_script())
    (dest / "cycles/plan.json").write_bytes(src.read_bytes())
    (dest / "neo/settings.json").write_text(json.dumps(cfg))
    # Keep a separate lease per renderer. An interrupted run can reuse the other side.
    for which in ["neo", "cycles"]:
        if not (dest / which / "lease.json").exists():
            mb.batch(dest / which, str(root), "worker", which)


def score(root, dest, *, source=None, revision=REV, save_pair=True):
    import zipfile

    import numpy as np
    from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
    from PIL import Image

    sys.path.insert(0, str(AUDIT))
    import accept as a

    audit_root = source or root / "physics-r2/c5bf6344c293"
    (rec,) = load(audit_root / "manifest.json")
    probe = audit_root / rec["binary"]
    assert rec["revision"].startswith(revision)
    folder = probe / "physics" / probe.name
    phys = next(r for r in read(probe / "summary.csv") if r["profile"] == "physics")
    assert phys["common"] == "45" and phys["stress"] == "6" and phys["compared"] == "9"
    assert all(phys[x] == "True" for x in ["energy_passed", "clean", "pilot_passed"])
    boundary = read(probe / "boundary.csv")
    assert len(boundary) == 36 and all(r["passed"] == "True" for r in boundary)
    official = {
        r["case"]: r for r in read(probe / "cycles.csv") if r["profile"] == "physics"
    }
    plan = load(dest / "cycles/plan.json")
    assert plan == json.loads(json.dumps(a.plan("physics")))
    assert (dest / "paired_metal.py").read_text() == timed_script()
    inputs = plan["cases"]
    neo, cycles = dest / "neo", dest / "cycles"
    cfg = load(folder / "settings.json")
    cfg.pop("NB_BENCH_LOCK")
    assert cfg == load(neo / "settings.json")
    for d in (neo, cycles):
        assert 0 < load(d / "lease.json")["seconds"] < 600
    x, y = load(neo / "actual.json"), load(cycles / "actual.json")
    assert set(inputs) == set(x) == set(y)
    left, right, times = {}, {}, []
    for k, v in inputs.items():
        assert (x[k]["spp"], x[k]["seed"], x[k]["device"], x[k]["denoiser"]) == (
            v["spp"],
            v["seed"],
            "metal",
            "none",
        )
        assert (
            y[k]["settings"]
            == {**plan["cycles"], "samples": v["spp"], "seed": v["seed"]}
            and y[k]["devices"]
        )
        assert len(x[k]["ms"]) == len(y[k]["ms"]) == 3
        assert all(t > 0 and np.isfinite(t) for t in x[k]["ms"] + y[k]["ms"])
        left[k] = a.rgb(neo, k, v)
        right[k] = a.rgb(cycles, k, v)
        assert np.all(right[k] >= -1e-6) and right[k].mean() > 0
        assert np.all(left[k] >= -1e-6) and not a.isolated(left[k])
        previous = a.rgb(folder, k, v)
        times.append(
            {
                "case": k,
                "width": v["w"],
                "height": v["h"],
                "spp": v["spp"],
                "neo_ms": median(x[k]["ms"]),
                "cycles_ms": median(y[k]["ms"]),
                "raw_changed": np.count_nonzero(left[k] != previous),
                "raw_nrmse_pct": a.nrmse(left[k], previous),
                "blender": y[k]["blender"],
                "metal": ",".join(y[k]["devices"]),
            }
        )
    # The paired Cornell image is also used by the common channel and
    # tile gates. Re-run those with actual Metal frames in addition to
    # checking the untouched official CPU-reference report.
    common = a.metrics(
        folder,
        selected=set(a.build()["cases"]) - {"cornell"},
        cornell_pair=(a.mean_img(left, "cornell"), a.mean_img(right, "cornell")),
        port_control=a.PORT60,
    )
    assert len(common) == 45 and all(r["passed"] for r in common)
    a.save(dest / "metal-checks.csv", common)
    a.save(dest / "times.csv", times)
    titles = [
        "康奈尔盒",
        "面光源",
        "白炉",
        "高亮白炉",
        "粗糙玻璃",
        "直接照明",
        "镜面反射",
        "玻璃焦散 · 2",
        "玻璃焦散 · 60",
    ]
    panel, draw, text = canvas(1710, 2070)
    text(44, 57, "同档双端计时    /    R2 物理档", 42, FG, True)
    text(1665, 57, "METAL   ×   METAL     /     M4 PRO", 26, MINT, True, "rm")
    text(
        44,
        118,
        "两种子平均，每行同曝光。空间误差上限 6%。小图包含渲染调用开销，不能外推到产品分辨率。",
        25,
        SOFT,
    )
    for p, t in [
        (143, "场景"),
        (386, "NeoBlender"),
        (628, "Cycles"),
        (872, "绝对差 × 4"),
        (1090, "空间误差"),
        (1290, "内核 / ms"),
        (1448, "Cycles / ms"),
        (1610, "耗时比"),
    ]:
        text(p, 188, t, 23, SOFT, True, "mm")
    rows = []
    for i, k in enumerate(a.PAIRS):
        keys = [f"{k}_{seed}" for seed in a.SEEDS]
        r = a.compare_pair("physics", k, inputs, left, right, left, right)
        ref = official[k]
        neo_ms = sum(median(x[name]["ms"]) for name in keys) / len(keys)
        cycle_ms = sum(median(y[name]["ms"]) for name in keys) / len(keys)
        changed = max(t["raw_nrmse_pct"] for t in times if t["case"] in keys)
        ok = (
            r["passed"]
            and r["spatial_passed"]
            and ref["passed"] == ref["spatial_passed"] == "True"
            and changed < 0.001
        )
        ratio = cycle_ms / neo_ms
        rows.append(
            {
                "label": titles[i],
                **r,
                "neo_ms": neo_ms,
                "cycles_ms": cycle_ms,
                "official_nrmse_pct": ref["nrmse_pct"],
                "peak_replay_pct": changed,
                "qualified": ok,
                "call_ratio": ratio if ok else "",
            }
        )
        print(
            k,
            round(neo_ms, 3),
            round(cycle_ms, 3),
            round(r["nrmse_pct"], 3),
            round(changed, 6),
            ok,
        )
        pos = 310 + 198 * i
        if not i % 2:
            draw.rounded_rectangle(
                (23, pos - 94, 1686, pos + 94), radius=13, fill=PANEL
            )
        text(48, pos - 23, titles[i], 25, FG, True)
        spec = inputs[keys[0]]
        text(48, pos + 24, f"{spec['w']}×{spec['h']}  ·  {spec['spp']} spp", 18, SOFT)
        lft, rgt = a.mean_img(left, k), a.mean_img(right, k)
        white = max(np.quantile(np.maximum(lft, rgt), 0.995), 1e-5)
        for col, img in enumerate([lft, rgt, np.abs(lft - rgt) * 4]):
            arr = np.clip(img / white, 0, 1)
            srgb = np.where(
                arr <= 0.0031308, 12.92 * arr, 1.055 * arr ** (1 / 2.4) - 0.055
            )
            tile = Image.fromarray(np.rint(srgb * 255).astype(np.uint8))
            m = min(228 / tile.width, 176 / tile.height)
            tile = tile.resize(
                (round(m * tile.width), round(m * tile.height)),
                Image.Resampling.NEAREST,
            )
            panel.paste(
                tile, (386 + 243 * col - tile.width // 2, pos - tile.height // 2)
            )
        color = MINT if ok else GOLD
        text(1090, pos, f"{r['nrmse_pct']:.2f}%", 26, color, True, "mm")
        text(1290, pos, f"{neo_ms:.2f}", 24, FG, False, "mm")
        text(1448, pos, f"{cycle_ms:.2f}", 24, FG, False, "mm")
        text(1610, pos, f"{ratio:.2f}×" if ok else "超线", 26, color, True, "mm")
    text(
        44,
        2038,
        "233 + 9941    /    每种子预热 1 次，计时 3 次取中位    /    不含磁盘读写    /    未通过项目不计倍数",
        22,
        SOFT,
    )
    panel.save(dest / "compare.png")
    a.save(dest / "speed.csv", rows)
    if not save_pair:
        return
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for d in [neo, cycles]:
            for f in sorted(d.iterdir()):
                if f.suffix in {".json", ".f32", ".log"}:
                    z.write(f, f.relative_to(dest))
        z.write(dest / "paired_metal.py", "paired_metal.py")


def main():
    root = Path(sys.argv[1]).resolve()
    dest = root / "round53"
    if sys.argv[2] == "build":
        from physics_check import build

        build(REV, timed=True)
    elif sys.argv[2] == "run":
        prepare(root, dest)
    elif sys.argv[2] == "worker":
        worker(dest, sys.argv[3])
    elif sys.argv[2] == "score":
        score(root, dest)
    else:
        raise ValueError(sys.argv[2])


if __name__ == "__main__":
    main()
