"""Full-depth wavefront regression and matched Cycles replay on the R2 fixtures.

Only compile and score off-lease. Use the official native probe, scoring
scripts, frames and parent-lease mode. Extra timings are separate jobs.
"""

import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from statistics import median

import metal_batch as mb
import r2_resume as native
import r2_timing as timed

BUNDLE = sys.argv[3:] == ["60"]
FIX = "c64f907" if BUNDLE else "2c3152e"
BIN = Path(f"target/single/paired-{FIX}/core_bench").resolve()
REPO = Path.cwd()
SHADING = {"NB_CORE_LAYER_MEAN": "1", "NB_CORE_LOBES": "2"}
EXTRA = {**SHADING, "NB_CORE_BUNDLE": "1"} if BUNDLE else SHADING
BASE = {"NB_PHYSICS_REFERENCE": "1", "NB_WAVEFRONT": "1", "NB_RENDER_CORE": "1"}


def write(file, value):
    file.write_text(json.dumps(value, indent=2))


def corridor():
    from fixtures import mat, plane, scene

    # Camera direction (1,0,1). In the unfolded geometry each wall hit is
    # at x = 0.5 + i. The lens leaves the last hit clear of the exit edge.
    cases = {}
    white = mat(1, metallic=1, roughness=0, ior=1.5)
    for depth in range(8, 15):
        walls = {
            name: plane(z, white, -1, depth)
            for name, z in [("floor", -0.5), ("roof", 0.5)]
        }
        walls["roof"]["faces"] = [[0, 2, 1], [0, 3, 2]]
        cases[f"mirrors_{depth}"] = scene(
            walls, env=1, w=12, h=12, spp=8, lens=4000, eye=(0, 0, 0), aim=(1, 0, 1)
        )
    return {"cases": cases}


def prepare(root, d, raw, rev):
    import accept as a

    d.mkdir(exist_ok=True)
    raw.mkdir(exist_ok=True, parents=True)
    for mode in ["physics", "product", "control"]:
        src = root / "physics-r2/c5bf6344c293/cycles" / mode
        assert timed.load(src / "plan.json") == json.loads(json.dumps(a.plan(mode)))
        if not (raw / "cycles" / mode).exists():
            shutil.copytree(src, raw / "cycles" / mode)
    name = f"probe-0-{rev[:12]}"
    with (native.work / "accept.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (raw / "manifest.json").exists():
            adapter = a.compile_probe(name, revision=rev, source_repo=REPO)
            assert adapter == "native"
            write(
                raw / "manifest.json",
                [
                    {
                        "ref": rev,
                        "revision": rev,
                        "binary": name,
                        "profiles": ["physics", "product"],
                        "dark": True,
                        "mirror": False,
                        "adapter": adapter,
                        "probe_sha256": hashlib.sha256(
                            (native.work / name).read_bytes()
                        ).hexdigest(),
                    }
                ],
            )
    assert BIN.exists() and timed.BINARY.exists()
    (d / "cycles").mkdir(exist_ok=True)
    (d / "paired_metal.py").write_text(timed.timed_script())
    shutil.copyfile(raw / "cycles/physics/plan.json", d / "cycles/plan.json")
    write(d / "corridor.json", corridor())
    write(
        d / "build.json",
        {"sha": rev, "binary_sha256": hashlib.sha256(BIN.read_bytes()).hexdigest()},
    )
    # CPU-only regression, never used to measure speed.
    cpu = d / "cpu"
    cpu.mkdir(exist_ok=True)
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "PHYS_"))
    }
    data = subprocess.check_output(
        [str(BIN), str(d / "corridor.json"), str(cpu), "cpu"],
        text=True,
        env={**env, **BASE, "NB_DEVICE": "cpu", "RAYON_NUM_THREADS": "2"},
    )
    assert data.count('"device":"cpu"') == 7
    write(cpu / "settings.json", dict(BASE, NB_DEVICE="cpu"))


def archive(raw, d):
    if len(list(raw.rglob("*.f32"))) != 258:
        raise ValueError("Incomplete official R2 observations")
    dest = d / "evidence.zip"
    temp = d / "evidence.zip.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for group, folder in [("audit", raw), ("paired", d)]:
            for f in sorted(folder.rglob("*")):
                if f.is_file() and f.suffix in {
                    ".py",
                    ".json",
                    ".jsonl",
                    ".log",
                    ".txt",
                    ".csv",
                    ".f32",
                }:
                    z.write(f, group + "/" + str(f.relative_to(folder)))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt R2 observations")
    temp.replace(dest)


def verify(d):
    """Offline rescore from archived float buffers, without using precomputed tables."""
    audit = "44e679e53ec85a1d907f5fd3e2ce08570ee2adff"
    tools = subprocess.check_output(["git", "archive", audit, "bench/physics"])
    (REPO / "target").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="check-r2-", dir=REPO / "target") as tmp:
        root = Path(tmp)
        # Keep the pinned Python scorer separate from the evidence. No script
        # in the submitted archive is executed, even the paired Cycles driver.
        with tarfile.open(fileobj=io.BytesIO(tools)) as source:
            source.extractall(root / "tools", filter="data")
        native.tool = timed.AUDIT = root / "tools/bench/physics"
        sys.path.insert(0, str(native.tool))
        raw, paired = root / "audit", root / "paired"
        with zipfile.ZipFile(d / "evidence.zip") as z:
            for entry in z.infolist():
                f = Path(entry.filename)
                if (
                    not f.parts
                    or f.is_absolute()
                    or ".." in f.parts
                    or f.parts[0] not in {"audit", "paired"}
                ):
                    raise ValueError(entry.filename)
                if (
                    f.suffix in {".json", ".jsonl", ".txt", ".f32"}
                    or entry.filename == "paired/paired_metal.py"
                ):
                    z.extract(entry, root)
        if len(list(raw.rglob("*.f32"))) != 258:
            raise ValueError("Incomplete official R2 observations")
        try:
            score(root, raw, paired)
        finally:
            os.chdir(REPO)  # The audit changes working directory on import.
        tables = sorted(paired.glob("*.csv"))
        for f in [
            *d.glob("*.csv"),
            d / "summary.png",
            d / "compare.png",
            d / "lease.json",
        ]:
            if f.read_bytes() != (paired / f.name).read_bytes():
                raise ValueError(f"Reproduced output differs from {f.name}")
        with zipfile.ZipFile(d / "evidence.zip") as z:
            if {
                name
                for name in z.namelist()
                if Path(name).parent == Path("paired") and name.endswith(".csv")
            } != {"paired/" + f.name for f in tables}:
                raise ValueError("Incomplete score tables")
            for table in tables:
                if z.read("paired/" + table.name) != table.read_bytes():
                    raise ValueError(f"Archived table differs from {table.name}")
        print(
            f"Verified {len(tables)} tables and both charts from {len(list(root.rglob('*.f32')))} float buffers"
        )


def main():
    root = Path(sys.argv[1]).resolve()
    assert sys.argv[3:] in ([], ["60"])
    d = root / ("round60" if BUNDLE else "round58")
    if sys.argv[2] == "verify":
        verify(d)
        return
    rev = subprocess.check_output(["git", "rev-parse", FIX], text=True).strip()
    raw = root / "physics-r2" / rev[:12]
    sys.path.insert(0, str(native.tool))
    mode = sys.argv[2]
    if mode == "prepare":
        prepare(root, d, raw, rev)
        return
    assert timed.load(d / "build.json") == {
        "sha": rev,
        "binary_sha256": hashlib.sha256(BIN.read_bytes()).hexdigest(),
    }
    if mode == "run":
        with (native.work / "accept.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            mb.batch(d, str(root), "worker", *sys.argv[3:])
        for folder in ("neo", "cycles", "old", "fast", "before", "after"):
            shutil.copyfile(d / "lease.json", d / folder / "lease.json")
    elif mode == "worker":
        worker(raw, d)
    elif mode == "score":
        score(root, raw, d)
        archive(raw, d)
    else:
        raise ValueError(mode)


def capture(folder, executable, plan, flags):
    folder.mkdir(exist_ok=True)
    write(folder / "settings.json", flags)
    log = mb.run_child(
        [str(executable), str(plan), str(folder), "metal"],
        {**os.environ, **flags},
        folder / "metal.log",
    )
    rows = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
    job = timed.load(plan)["cases"]
    assert len(rows) == len(job) and {r["name"] for r in rows} == set(job)
    assert all(
        r["device"] == "metal"
        and r["denoiser"] == "none"
        and len(r["ms"]) == 3
        and min(r["ms"]) > 0
        and (r["seed"], r["spp"]) == (job[r["name"]]["seed"], job[r["name"]]["spp"])
        for r in rows
    )
    write(folder / "actual.json", {r["name"]: r for r in rows})
    print("complete", folder.name, len(rows), flush=True)


def worker(raw, d):
    mb.locked()
    native.resume(raw)
    mb.locked()
    timed.worker(d, "cycles")
    for name, source in [("before", timed.BINARY), ("after", BIN)]:
        capture(d / name, source, d / "corridor.json", dict(BASE, NB_DEBUG="1"))
    jobs = [("old", {"NB_RENDER_CORE": "0"}), ("neo", {})]
    if BUNDLE:
        jobs.extend(
            [("shade", SHADING), ("fast", EXTRA), ("fast2", EXTRA), ("shade2", SHADING)]
        )
    else:
        jobs.append(("fast", EXTRA))
    for name, extra in jobs:
        capture(d / name, BIN, d / "cycles/plan.json", {**BASE, **extra})
    import accept as a

    (probe,) = timed.load(raw / "manifest.json")
    a.run(
        probe["binary"],
        str(d / "replay"),
        custom=a.cases(),
        settings="PHYSICS_REFERENCE=1 "
        + " ".join(k[3:] + "=" + v for k, v in EXTRA.items()),
        parent_lease=True,
    )
    mb.locked()


def score(root, raw, d):
    import numpy as np
    from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
    from PIL import Image

    for script in ("accept.py", "boundary.py"):
        result = subprocess.run(
            [sys.executable, str(native.tool / script), "--out", str(raw), "--score"],
            check=False,
            capture_output=True,
            text=True,
        )
        (d / (script + ".log")).write_text(result.stdout + result.stderr)
        if result.returncode not in (0, 1) or "Traceback" in result.stderr:
            raise RuntimeError(result.stderr[-800:])
    timed.score(root, d, source=raw, revision=FIX, save_pair=False)
    import accept as a

    (probe,) = timed.load(raw / "manifest.json")
    name = probe["binary"]
    assert (
        probe["adapter"] == "native"
        and probe["revision"] == timed.load(d / "build.json")["sha"]
    )
    for f in (raw / name).glob("*.csv"):
        shutil.copyfile(f, d / ("audit-" + f.name))
    cases = timed.load(d / "corridor.json")["cases"]
    assert cases == json.loads(json.dumps(corridor()))["cases"]
    depth = []
    for k, v in cases.items():
        row = {"mirrors": int(k.split("_")[1])}
        for label in ["cpu", "before", "after"]:
            img = a.rgb(d / label, k, v)
            row[label] = img.mean()
            if label == "after":
                assert np.allclose(img, a.rgb(d / "cpu", k, v), atol=1e-5)
        depth.append(row)
    a.save(d / "corridor.csv", depth)
    for r in depth:
        print("mirror", r)

    refdir = raw / name / "physics" / name
    replay = d / "replay" / name
    assert (replay / "revision.txt").read_text().strip() == probe["revision"]
    actual = timed.load(replay / "settings.json")
    actual.pop("NB_BENCH_LOCK", None)
    assert actual == {**BASE, **EXTRA}
    ref, fast = a.check_run(refdir), a.check_run(replay)
    raw_diff = []
    for k, x in ref.items():
        y = fast[k]
        raw_diff.append(
            {
                "case": k,
                "changed": int(np.count_nonzero(x != y)),
                "peak": float(abs(x - y).max()),
                "neg": int((y < -1e-6).sum()),
                "isolated": a.isolated(y),
            }
        )
    a.save(d / "optimized-replay.csv", raw_diff)
    plan = timed.load(d / "cycles/plan.json")["cases"]
    cy = {k: a.rgb(d / "cycles", k, v) for k, v in plan.items()}
    if BUNDLE:
        # Use the first optimized pass for the public table, a second
        # in reverse order to expose order effects and output drift.
        repeats = []
        labels = ["shade", "fast", "fast2", "shade2"]
        records = {k: timed.load(d / k / "actual.json") for k in labels}
        for label in labels:
            assert timed.load(d / label / "settings.json") == {
                **BASE,
                **(SHADING if label.startswith("shade") else EXTRA),
            }
        for scene in a.PAIRS:
            keys = [f"{scene}_{seed}" for seed in a.SEEDS]
            changed = 0
            for k in keys:
                control = a.rgb(d / "shade", k, plan[k])
                for tag in labels:
                    changed += int(
                        np.count_nonzero(control != a.rgb(d / tag, k, plan[k]))
                    )
            assert changed == 0, (scene, changed)
            ts = {
                label: sum(median(records[label][k]["ms"]) for k in keys) / 2
                for label in labels
            }
            repeats.append(
                {
                    "scene": scene,
                    "changed": changed,
                    **ts,
                    "saved_pct": 100
                    * (1 - (ts["fast"] + ts["fast2"]) / (ts["shade"] + ts["shade2"])),
                }
            )
        a.save(d / "bundle.csv", repeats)
    base = read(d / "speed.csv")
    summary = []
    alt = {}
    for label, opts in (("old", {"NB_RENDER_CORE": "0"}), ("fast", EXTRA)):
        folder = d / label
        assert timed.load(folder / "settings.json") == {**BASE, **opts}
        t = timed.load(folder / "actual.json")
        ims = {k: a.rgb(folder, k, v) for k, v in plan.items()}
        assert set(t) == set(ims)
        for k, im in ims.items():
            assert (
                len(t[k]["ms"]) == 3
                and min(t[k]["ms"]) > 0
                and t[k]["device"] == "metal"
            )
            assert t[k]["seed"] == plan[k]["seed"] and t[k]["spp"] == plan[k]["spp"]
            assert not np.any(im < -1e-6) and not a.isolated(im)
        bycase = {}
        for scene in a.PAIRS:
            data = a.compare_pair("physics", scene, plan, ims, cy, ims, cy)
            keys = [f"{scene}_{s}" for s in a.SEEDS]
            elapsed = sum(median(t[k]["ms"]) for k in keys) / len(keys)
            residual = max(a.nrmse(ims[k], ref[k]) for k in keys)
            bycase[scene] = {
                **data,
                "ms": elapsed,
                "reference_pct": residual,
                "qualified": data["passed"]
                and data["spatial_passed"]
                and residual < 0.001,
            }
        a.save(d / (label + ".csv"), list(bycase.values()))
        alt[label] = (ims, bycase)
    common = a.metrics(
        replay,
        selected=set(a.build()["cases"]) - {"cornell"},
        cornell_pair=(a.mean_img(alt["fast"][0], "cornell"), a.mean_img(cy, "cornell")),
        port_control=a.PORT60,
    )
    needle = [
        r
        for r in a.metrics(replay, selected=set(a.needle_cases()))
        if not r["check"].startswith("recip_")
    ]
    a.save(d / "optimized-checks.csv", common + needle)
    quality = (
        len(common) == 45
        and len(needle) == 6
        and all(r["passed"] for r in common + needle)
        and all(not (r["neg"] or r["isolated"]) for r in raw_diff)
    )
    panel, draw, text = canvas(1900, 2056)
    text(45, 56, "统一验收   /   完整反射深度", 41, FG, True)
    text(1853, 56, "M4 PRO   ·   METAL    /    两种子", 24, MINT, True, "rm")
    text(
        46,
        116,
        (
            "内核使用合批、材质预计算和固定槽位。"
            if BUNDLE
            else "内核开启材质预计算和固定槽位。"
        )
        + "每行同曝光，最后两列为通过逐图门槛的渲染调用耗时比。小图包含调用开销。",
        24,
        SOFT,
    )
    for x, txt in [
        (137, "场景"),
        (343, "原路径"),
        (555, "优化内核"),
        (767, "Cycles"),
        (987, "绝对差 × 4"),
        (1186, "空间误差"),
        (1350, "均值偏差"),
        (1540, "Cycles / 内核"),
        (1754, "原路径 / 内核"),
    ]:
        text(x, 185, txt, 22, SOFT, True, "mm")
    for i, item in enumerate(base):
        k = item["case"]
        old = alt["old"][1][k]
        opt = alt["fast"][1][k]
        certified = item["qualified"] == "True" and opt["qualified"] and quality
        tm = float(item["cycles_ms"])
        oc = tm / opt["ms"] if certified else ""
        oo = old["ms"] / opt["ms"] if certified and old["qualified"] else ""
        summary.append(
            {
                "scene": k,
                "label": item["label"],
                "old_ms": old["ms"],
                "base_ms": item["neo_ms"],
                "optimized_ms": opt["ms"],
                "cycles_ms": tm,
                "nrmse_pct": opt["nrmse_pct"],
                "delta_pct": opt["delta_pct"],
                "qualified": certified,
                "cycles_over_opt": oc,
                "old_over_opt": oo,
            }
        )
        pos = 302 + 195 * i
        if i % 2 == 0:
            draw.rounded_rectangle(
                (20, pos - 92, 1880, pos + 93), radius=12, fill="#19293a"
            )
        label = {"port2": "玻璃 · 0.02", "port60": "玻璃 · 0.60"}.get(k, item["label"])
        text(48, pos - 16, label, 24, FG, True)
        v = plan[k + "_233"]
        text(48, pos + 24, f"{v['w']}×{v['h']}  ·  {v['spp']} spp", 18, SOFT)
        oldim, left, right = [
            a.mean_img(x, k) for x in [alt["old"][0], alt["fast"][0], cy]
        ]
        white = max(np.quantile(np.maximum.reduce([oldim, left, right]), 0.995), 1e-5)
        for j, (img, ms) in enumerate(
            (
                (oldim, old["ms"]),
                (left, opt["ms"]),
                (right, tm),
                (4 * abs(left - right), None),
            )
        ):
            linear = np.clip(img / white, 0, 1)
            rgb = np.where(
                linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
            )
            tile = Image.fromarray(np.rint(255 * rgb).astype(np.uint8))
            mult = min(200 / tile.width, 136 / tile.height)
            tile = tile.resize(
                (round(mult * tile.width), round(mult * tile.height)),
                Image.Resampling.NEAREST,
            )
            x = [343, 555, 767, 987][j]
            panel.paste(tile, (x - tile.width // 2, pos - 16 - tile.height // 2))
            if ms:
                text(x, pos + 72, f"{ms:.2f} ms", 20, FG, False, "mm")
        color = MINT if certified else GOLD
        text(1186, pos, f"{opt['nrmse_pct']:.3f}%", 23, color, True, "mm")
        text(1350, pos, f"{opt['delta_pct']:+.3f}%", 23, FG, False, "mm")
        text(1540, pos, f"{oc:.2f}×" if oc else "未过线", 28, color, True, "mm")
        text(1754, pos, f"{oo:.2f}×" if oo else "—", 28, color, True, "mm")
    text(
        46,
        2003,
        "物理档，最高 12 跳。固定采样，关闭降噪。以线性 RGB 复核实际计时的 Cycles 图。两个玻璃接收面仍按 6% 空间误差验收。",
        23,
        SOFT,
    )
    panel.save(d / "summary.png")
    a.save(d / "matched.csv", summary)
    for file in d.glob("*.csv"):
        file.write_text(file.read_text())


if __name__ == "__main__":
    main()
