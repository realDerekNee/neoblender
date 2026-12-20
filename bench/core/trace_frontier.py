"""Price only observed, independently passing hot frames against the frozen R70 receipts."""

import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
import trace_adaptive as ta
import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load, tile
from trace_breakdown import HITS, SAFE
from trace_panels import TITLES, counters
from trace_product_report import qualify
from trace_products import reference, seed_set

N = 1280 * 720


def stages(dest, j, batch, spec):
    key = f"{j['scene']}_{j['seed']}"
    rec = load(dest / "actual.json")
    p = load(dest / "plan.json")
    flags = {**pm.common, "SEED": str(j["seed"]), **j["settings"]}
    binary = batch["before"] if j["mode"].startswith("refPrior_") else batch
    assert p["sha256"] == binary["sha"] and p["flags"] == flags
    assert p["input"] == spec["cases"][key]["sha256"]
    assert flags["NB_CORE_PACED"] == flags["BENCH_REQUIRE_GPU"] == "1"
    assert flags["NB_DENOISER"] == "quality" and flags["DENOISE"] == "1"
    assert (
        rec["device"],
        rec["w"],
        rec["h"],
        rec["spp"],
        rec["seed"],
        rec["attempts"],
    ) == ("metal", 1280, 720, j["spp"], j["seed"], 4)
    assert pm.digest(dest / "linear.f32") == rec["linear_hash"] and not any(
        rec["limits"]
    )
    assert len(rec["ms"]) == len(rec["trace"]) == len(rec["den"]) == 3
    assert 0 < min(rec["ms"]) <= median(rec["ms"]) == rec["warm_ms"]
    log = (dest / "gpu.log").read_text()
    assert "Metal retry" not in log and log.count("backoff=true") == 4
    if dest.parents[1].name in ("round103", "round104", "round105"):
        from trace_dispatch import check

        check(j, log)
    if int(dest.parents[1].name.removeprefix("round")) >= 107:
        import trace_stable

        trace_stable.validate(j, log)
    assert re.findall(HITS, log) == [("0", "0", "0")] * 4
    if int(dest.parents[1].name.removeprefix("round")) >= 88:
        ref = j["mode"].startswith("ref")
        assert flags["NB_PHYSICS_REFERENCE"] == str(int(ref))
        assert (
            log.count(
                f"nb: transport reference={str(ref).lower()} reciprocal=true unclamped=true filter_glossy=false"
            )
            == 4
        )
        core = flags["NB_RENDER_CORE"] == "1"
        assert core == (not j["mode"].startswith(("old", "refOld")))
        assert log.count("materials=true" if core else "materials=false") == 4
        assert log.count("nb: glass resolve ") == (
            4
            if j["scene"] == SAFE[1]
            and j["spp"] >= 64
            and flags.get("NB_GLASS_RESOLVE") == "1"
            else 0
        )
    else:
        assert flags["NB_PHYSICS_REFERENCE"] == "1"
    fs = log.split("hb: metal wf")[1:]
    assert len(fs) == 4
    cap = int(flags["NB_CORE_TRACE_PATHS"])
    schedules = []
    tiles = []
    budgets = []
    times = []
    widths = []
    guides = []
    for f in fs:
        changes = [
            (int(c), int(k))
            for c, k in re.findall(r"nb: active (\d+)/921600 after (\d+)", f)
        ]
        live = N
        last = paths = 0
        for count, stop in [*changes, (0, j["spp"])]:
            assert last < stop <= j["spp"] and 0 <= count <= N
            paths += (stop - last) * live
            live, last = count, stop
        schedules.append((changes, paths))
        t = re.search(
            r"nb: trace tiles=(\d+) path_cap=(\d+) final_cap=(\d+) max_paths=(\d+) max_ms=([\d.]+)",
            f,
        )
        assert (
            int(t[2]) == cap >= int(t[3]) > 0
            and 0 < int(t[4]) <= cap
            and 0 < float(t[5]) <= 20
        )
        times.append(float(t[5]))
        tiles.append(int(t[1]))
        budgets.append(int((re.findall(r"floor=(\d+) increases=", f) or [t[3]])[0]))
        g = re.findall(r"nb: guide commands=(\d+) pixel_cap=(\d+) max_ms=([\d.]+)", f)
        if g:
            assert len(g) == 1 and int(g[0][0]) > 1 and int(g[0][1]) == 32768
            guides.append(float(g[0][2]))
        region = re.search(r"network (\d+)x720 prefilter albedo=(\w+) normal=(\w+)", f)
        if region:
            widths.append(int(region[1]))
            if flags.get("NB_CORE_AUX") == "albedo":
                assert (region[2], region[3]) == ("true", "false")
        else:
            widths.append(1280)
    neighbor = flags.get("NB_CORE_NEIGHBOR") == "1"
    floor = int(flags.get("NB_CORE_GLASS_MIN", 0))
    protect = floor in (8, 48, 96)
    if floor > 8:
        assert (
            log.count(
                f"nb: primary glass protected through {min(floor, j['spp'])} samples"
            )
            == 4
        )
    else:
        assert "nb: primary glass protected through" not in log
    assert log.count("nb: neighbor allocation before split checks") == 4 * neighbor
    assert log.count("nb: glass span protected through 8 samples") == 4 * protect
    exterior = flags.get("NB_CORE_GLASS_MARGIN") == "1"
    assert log.count("nb: exterior glass pilot with padded span") == 4 * exterior
    if neighbor or protect:
        assert all(
            [k for _, k in changes[:3]]
            == ([1, 4, 8] if neighbor or exterior else [4, 8, 16])
            for changes, _ in schedules
        )
    hdr = flags.get("NB_CORE_GUIDE_HDR") == "1"
    assert log.count("nb: integrated HDR path guides") == (4 if hdr else 0)
    assert len(guides) == (4 if j["scene"] == SAFE[1] and not hdr else 0)
    if (
        flags.get("NB_CORE_AUX") == "albedo"
        and rec["denoiser"] == "oidn-packed-albedo-metal"
    ):
        assert max(widths) < 1280
    i = rec["ms"].index(rec["warm_ms"])
    frame = fs[1 + i]
    schedule, paths = schedules[1 + i]
    ms = rec["warm_ms"]
    trace, den = rec["trace"][i], rec["den"][i]
    return {
        "ms": ms,
        "trace_ms": trace,
        "denoise_ms": den,
        "other_ms": ms - trace - den,
        "gpu_ms": float(re.search(r"hb: gpu kernel\s+([\d.]+) ms", frame)[1]),
        "guide_ms": float(
            (re.findall(r"hb: gpu guide\s+([\d.]+) ms", frame) or [0])[0]
        ),
        "den_median_ms": median(rec["den"]),
        "den_peak_ms": max(rec["den"]),
        "glossy": 12 if flags["NB_PHYSICS_REFERENCE"] == "1" else 8,
        "avg_spp": paths / N,
        "first_check": schedule[0][1] if schedule else None,
        "path_cap": cap,
        "min_budget": min(budgets),
        "tiles": tiles[1 + i],
        "max_ms": max(times),
        "max_guide_ms": max(guides or [0]),
        "same_schedule": all(s == schedules[0] for s in schedules),
        "drift": rec["drift"],
        "width": widths[1 + i],
        "denoiser": rec["denoiser"],
        "hash": rec["linear_hash"],
        "checks": " ".join(f"{k}:{c}" for c, k in schedule),
    }


def assess(root, n):
    if n == 96:
        raise ValueError("Discarded batch. Use trace_sparse_report.py offline.")
    audit = (
        Path(".audit/tools-r7/bench/physics").resolve()
        if n >= 137
        else Path(".audit/tools-r6/bench/physics").resolve()
        if n >= 88
        else tm.timed.AUDIT
    )
    sys.path.insert(0, str(audit))
    import accept as a

    assert Path(a.__file__).resolve().parent == audit.resolve()

    d = root / f"round{n}"
    ids = seed_set(79) if n == 90 else pm.seeds
    cy = d / "cycles" if n == 90 else root / "round70/cycles"
    spec = reference(root, 79) if n == 90 else ta.config(root)
    if n == 99:
        import trace_refill

        ids, cy, spec = trace_refill.SEEDS, d / "cycles", trace_refill.reference(root)
    elif n == 102:
        import trace_independent

        ids, cy, spec = (
            trace_independent.SEEDS,
            d / "cycles",
            trace_independent.reference(root),
        )
    elif n in (104, 105):
        import trace_verify_dispatch

        ids, cy, spec = (
            trace_verify_dispatch.SEEDS if n == 104 else trace_verify_dispatch.TRIM,
            d / "cycles",
            trace_verify_dispatch.reference(root, n),
        )
    elif n >= 107:
        import trace_stable

        ids, cy, spec = (
            trace_stable.config(root, n)[1],
            d / "cycles",
            trace_stable.reference(root, n),
        )
    records = ta.tc.verify(cy, spec)
    assert (
        0
        < load(d / "lease.json")["seconds"]
        < (400 if n == 90 else 310 if n == 93 else 300)
        and 0 < load(cy.parent / "lease.json")["seconds"] < 600
    )
    batch = load(d / "batch.json")
    if n >= 107:
        from trace_stable import plan
    elif n == 99:
        from trace_refill import plan
    elif n == 102:
        from trace_independent import plan
    elif n == 101:
        from trace_planes import plan
    elif n == 103:
        from trace_dispatch import plan
    elif n in (104, 105):
        from trace_verify_dispatch import plan
    elif n == 83:
        from trace_products import plan
    elif n == 93:
        from trace_guarded import plan
    elif n == 90:
        import trace_holdout
    elif n == 89:
        raise ValueError("Discarded batch. Use trace_discard.py offline.")
    else:
        from trace_costs import plan
    assert batch == (
        trace_holdout.plan(root)
        if n == 90
        else plan(root, n)
        if n in (104, 105) or n >= 107
        else plan(root if n in (102, 103) else n)
    )
    if n == 90:
        assert (d / "cycles/cycles128.py").read_text() == pm.blender_script()
        assert read(d / "selection.csv") == [
            {k: str(v) for k, v in r.items()} for r in batch["selection"]
        ]
    counters(d)
    rows = []
    seeds = []
    for scene in SAFE:
        jobs = [j for j in batch["jobs"] if j["scene"] == scene]
        if not jobs:
            continue
        keys = [f"{scene}_{s}" for s in ids]
        refs = {k: image(cy / (k + ".f32"), 1280, 720).astype(float) for k in keys}
        cyc = median(median(records[k]["ms"]) for k in keys)
        for mode in dict.fromkeys(j["mode"].rsplit("_", 1)[0] for j in jobs):
            run = []
            pics = {}
            for k, s in zip(keys, ids, strict=True):
                (j,) = [item for item in jobs if item["mode"] == f"{mode}_{s}"]
                dest = d / scene / j["mode"]
                stats = stages(dest, j, batch, spec)
                rgb = pics[k] = image(dest / "linear.f32", 1280, 720).astype(float)
                assert np.isfinite(rgb).all()
                run.append(
                    dict(
                        scene=scene,
                        mode=mode,
                        seed=s,
                        spp=j["spp"],
                        **stats,
                        bias_pct=a.meanerr(rgb, refs[k]),
                        raw_pct=a.nrmse(rgb, refs[k]),
                        cy_ms=median(records[k]["ms"]),
                    )
                )
            seeds.extend(run)
            profile = "physics" if run[0]["glossy"] == 12 else "product"
            q = qualify(a, spec, scene, pics, refs, run, profile=profile)
            ok = q["qualified"] = bool(
                q["qualified"]
                and all(abs(t["bias_pct"]) <= 2 and t["raw_pct"] <= 6 for t in run)
            )
            t = sorted(run, key=lambda r: r["ms"])[1]
            ms = t["ms"]
            row = dict(
                scene=scene,
                mode=mode,
                spp=t["spp"],
                glossy=t["glossy"],
                **q,
                worst_pct=max(x["raw_pct"] for x in run),
                worst_bias_pct=max(abs(x["bias_pct"]) for x in run),
                cy_ms=cyc,
                ms=ms,
                speed=cyc / ms
                if ok and n != 85 and "cycles_baseline" not in batch
                else "",
                **(
                    {
                        "cycles_source": batch["cycles_baseline"]["round"],
                        "historical_ratio": cyc / ms if ok else "",
                    }
                    if "cycles_baseline" in batch
                    else {}
                ),
                seed=t["seed"],
                trace_ms=t["trace_ms"],
                denoise_ms=t["denoise_ms"],
                other_ms=t["other_ms"],
                gpu_ms=t["gpu_ms"],
                den_median_ms=median(x["den_median_ms"] for x in run),
                den_peak_ms=max(x["den_peak_ms"] for x in run),
                avg_spp=np.mean([x["avg_spp"] for x in run]),
                max_ms=max(x["max_ms"] for x in run),
                max_guide_ms=max(x["max_guide_ms"] for x in run),
                denoisers=" ".join(sorted({x["denoiser"] for x in run})),
            )
            rows.append(row)
            print(
                scene,
                mode,
                ok,
                *[
                    round(row[k], 3)
                    for k in (
                        "worst_pct",
                        "worst_bias_pct",
                        "ms",
                        "trace_ms",
                        "denoise_ms",
                        "avg_spp",
                        "max_ms",
                    )
                ],
                round(cyc / ms, 3)
                if ok and n != 85 and "cycles_baseline" not in batch
                else "-",
            )
    save(d / "seed.csv", seeds)
    save(d / "speed.csv", rows)
    if n < 98:
        plot(root, n, rows)
    return rows


def plot(root, n, rows):
    d = root / f"round{n}"
    show = seed_set(79)[-1] if n == 90 else pm.seeds[-1]
    cy = d / "cycles" if n == 90 else root / "round70/cycles"
    panels = list(dict.fromkeys(x["scene"] for x in rows))
    board, _, txt = canvas(1664, 156 + len(panels) * 464)
    title = (
        "未参与选档的三颗种子，按预先选定的主方案复测"
        if n == 90
        else "固定 Cycles，按通过的实测点选档"
    )
    txt(38, 46, f"第 {n} 轮    /    " + title, 37, FG, True)
    txt(1628, 46, f"检验种子 {show}    ·    1280 × 720", 24, MINT, False, "rm")
    for i, scene in enumerate(panels):
        r = [x for x in rows if x["scene"] == scene]
        if n == 90:
            selection = read(d / "selection.csv")
            names = {
                t["mode"]
                for t in selection
                if t["scene"] == scene and t["role"] == "primary"
            }
            r = [t for t in r if t["mode"] in names]
            assert len(r) == 2
        fastest = min(
            r,
            key=lambda x: (
                not x["qualified"],
                x["ms"] if x["qualified"] else x["worst_pct"],
            ),
        )
        other = min(
            [x for x in r if x is not fastest] or r, key=lambda x: x["worst_pct"]
        )
        if n >= 88:

            def select(depth, r=r):
                candidates = [x for x in r if x["glossy"] == depth]
                return min(
                    candidates or r,
                    key=lambda x: (
                        not x["qualified"],
                        x["ms"] if x["qualified"] else x["worst_pct"],
                    ),
                )

            fastest, other = select(8), select(12)
        y = 112 + 464 * i
        text = TITLES[scene]
        txt(38, y, text + "    /    Cycles Metal   128 spp", 24, FG, True)
        ref = image(cy / f"{scene}_{show}.f32", 1280, 720)
        board.paste(tile(ref, 512, 288), (38, y + 33))
        txt(38, y + 357, f"{fastest['cy_ms']:.1f} ms    ·    高质量双预滤", 24, SOFT)
        txt(
            38,
            y + 399,
            "同批次新增种子实测" if n == 90 else "同场景同设置的第 70 轮热帧计时",
            20,
            SOFT,
        )
        for col, row in enumerate([fastest, other], 1):
            x = 38 + 538 * col
            mode = row["mode"]
            pic = image(d / scene / f"{mode}_{show}" / "linear.f32", 1280, 720)
            if row is fastest and row is other and col == 2:
                board.paste(tile(5 * np.abs(pic - ref), 512, 288), (x, y + 33))
                txt(x, y, "线性绝对差 × 5", 24)
                continue
            title = (
                ("最快合格" if row["qualified"] else "未过线")
                if col == 1
                else "另一组实测"
            )
            if n >= 88:
                title = ("产品 8" if row["glossy"] == 8 else "同深度 12") + (
                    " 通过" if row["qualified"] else " 未过"
                )
            txt(
                x,
                y,
                f"Neo   /   {mode}  ·  {title}"
                if n >= 88
                else f"Neo    /    {mode}    ·    {row['spp']} spp    ·    {title}",
                23,
                FG,
                True,
            )
            board.paste(tile(pic, 512, 288), (x, y + 33))
            passed = row["qualified"]
            price = (
                (f"{row['speed']:.2f}×" if n != 85 else "R6 前") if passed else "未达标"
            )
            txt(
                x,
                y + 357,
                f"{row['ms']:.1f} ms    ·    {price}    ·    降噪 {row['denoise_ms']:.1f} ms",
                24,
                MINT if passed else GOLD,
                True,
            )
            txt(
                x,
                y + 399,
                f"最差单张    线性 {row['worst_pct']:.3f}%    能量 {row['worst_bias_pct']:.3f}%",
                21,
                SOFT,
            )
    txt(
        38,
        board.height - 30,
        "1013、2027、4051 未参与选择。逐张能量误差 ≤ 2% 且线性 NRMSE ≤ 6%。每颗取 3 张热帧中位数，再取三颗中位数。"
        if n == 90
        else "双种子统一判据，另要求 233、9941、365 逐张能量误差 ≤ 2% 且线性 NRMSE ≤ 6%。每颗取 3 张热帧中位数，再取三颗中位数。",
        21,
        SOFT,
    )
    board.save(d / "compare.png")


if __name__ == "__main__":
    assess(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
