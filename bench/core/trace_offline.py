"""Secondary checks. No Metal execution, no speedup from either diagnostic."""

import sys
from pathlib import Path
from statistics import median

import product_metal as pm
import trace_adaptive as ta
import trace_cycles as tc
import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from product_linear import image, load, tile
from trace_breakdown import SAFE
from trace_cpu_film import GUIDES, MODES
from trace_edges import ROI, grad
from trace_panels import TITLES

LABELS = {
    "albedo": "仅反照率预滤",
    "clean_probe": "跳过预滤探针",
    "local": "联合边缘滤波",
    "soft": "宽松边缘滤波",
    "cycles": "Cycles 存档",
    "full": "全幅高档双预滤",
    "packed": "分区高档双预滤",
    "balanced_guides": "分区均衡双预滤",
    "high": "分区高档单次",
    "balanced": "分区均衡单次",
    "fast": "分区快档单次",
    "fast_guides": "分区快档双预滤",
}


def rgb(path):
    return image(path, 1280, 720).astype(float)


def cpu78(root, a, local=False):
    inputs = root / "round78"
    d = root / "round80" if local else inputs
    modes = GUIDES if local else MODES
    cy = root / "round68/cycles"
    spec = tc.config(root)
    tc.verify(cy, spec)
    assert not spec["cycles"]["use_adaptive_sampling"]
    assert load(inputs / "cpu/plan.json")["engine"] == "cpu"
    panel, _, txt = canvas(1872, 1270)
    txt(
        35,
        52,
        "固定底片    /    哪个辅助图需要预滤"
        if local
        else "固定底片    /    分区与预滤",
        39,
        FG,
        True,
    )
    txt(
        1835,
        52,
        "128 spp  固定采样    ·    CPU 诊断    ·    无 Metal 速度结论",
        23,
        SOFT,
        False,
        "rm",
    )
    txt(
        35,
        113,
        "每列显示独立种子 365    ·    两行分别放大镜头和倒影    ·    百分比为全图线性误差",
        23,
        SOFT,
    )
    results, stats = [], []
    bins = set()
    show = (
        ("cycles", *GUIDES) if local else ("cycles", "full", "packed", "high", "fast")
    )
    for j, m in enumerate(show):
        txt(36 + 365 * j, 180, LABELS[m], 25, FG, True)
    for idx, sc in enumerate(SAFE):
        keys = [f"{sc}_{k}" for k in pm.seeds]
        dirs = [d / "cpu" / k for k in keys]
        refs = {k: rgb(cy / (k + ".f32")) for k in keys}
        jobs = []
        for k, p in zip(keys, dirs, strict=True):
            src = inputs / "cpu" / k
            meta = load(src / "film.json")
            assert (
                meta["device"] == "cpu" and meta["input"] == spec["cases"][k]["sha256"]
            )
            rec = load(p / "filters.json")
            assert pm.digest(src / "raw.aov") == rec["input"] == meta["aov"]
            bins.add(rec["binary"])
            jobs.append({r["mode"]: r for r in rec["records"]})
            assert tuple(jobs[-1]) == modes
        y = 213 + 495 * idx

        def add(m, frame, caption, color, y=y, idx=idx):
            x = 36 + 365 * show.index(m)
            panel.paste(tile(frame, 336, 189), (x, y))
            _, _, u, v, w, h, scale = ROI[(0, 3)[idx]]
            patch = frame[v : v + h, u : u + w] / scale
            if idx == 0:
                patch = patch[15:132]
            panel.paste(tile(patch, 336, round(336 * patch.shape[0] / w)), (x, y + 201))
            txt(x, y + 457, caption, 21, color)

        add("cycles", refs[keys[-1]], TITLES[sc] + "    /    参考", SOFT)
        for mode in modes:
            vals = []
            pics = {}
            for seed, p, k, j in zip(pm.seeds, dirs, keys, jobs, strict=True):
                r = j[mode]
                f = p / (mode + ".f32")
                assert pm.digest(f) == r["sha256"]
                out = pics[k] = rgb(f)
                target = refs[k]
                b = a.meanerr(out, target)
                e = a.nrmse(out, target)
                row = {
                    "scene": sc,
                    "seed": seed,
                    **r,
                    "energy_pct": b,
                    "nrmse_pct": e,
                    "pass": abs(b) <= 2 and e <= 6,
                    "vs_full_pct": a.nrmse(out, rgb(inputs / "cpu" / k / "full.f32")),
                    "gradient_ratio": grad(out) / grad(target),
                    "ref_sha256": pm.digest(cy / (k + ".f32")),
                }
                stats.append(row)
                vals.append(row)
            ind = a.compare_pair("physics", sc, spec["cases"], pics, refs, pics, refs)
            single = sum(bool(r["pass"]) for r in vals)
            passed = bool(ind["passed"] and ind["spatial_passed"] and single == 3)
            assert len({r["width"] for r in vals}) == 1
            t = vals[-1]
            results.append(
                {
                    "scene": sc,
                    "mode": mode,
                    "width": t["width"],
                    "cpu_filter_ms": median(r["cpu_ms"] for r in vals),
                    "bias_pct": ind["delta_pct"],
                    "spatial_pct": ind["nrmse_pct"],
                    "hold_bias_pct": t["energy_pct"],
                    "hold_pct": t["nrmse_pct"],
                    "worst_pct": max(r["nrmse_pct"] for r in vals),
                    "max_vs_full_pct": max(r["vs_full_pct"] for r in vals),
                    "single_passes": single,
                    "all_gates_cpu_only": passed,
                    "metal_ms": None,
                    "speedup": None,
                }
            )
            if mode in show:
                add(
                    mode,
                    pics[keys[-1]],
                    f"独立   {t['nrmse_pct']:.2f}%    /    {single} 张过线",
                    MINT if passed else GOLD,
                )
    assert len(bins) == 1
    save(d / "speed.csv", results)
    save(d / "seed.csv", stats)
    panel.save(d / "compare.png")


def cross79(root, a):
    d = root / "round79"
    cy = root / "round70/cycles"
    tc.verify(cy, ta.config(root))
    raw = read(root / "round77/seed.csv")
    rows = []
    panel, draw, txt = canvas(1740, 926)
    txt(34, 51, "旧种子交叉对照    /    对参考噪声有多敏感", 38, FG, True)
    txt(
        34,
        111,
        "第 77 轮材质特化和第 70 轮 Cycles 存档    ·    每格为全图线性误差    ·    对角线为原配对",
        23,
        SOFT,
    )
    for j, sc in enumerate(SAFE):
        off = 35 + j * 860
        txt(off, 181, TITLES[sc], 29, FG, True)
        records = {
            int(t["seed"]): t for t in raw if t["scene"] == sc and t["mode"] == "mat"
        }
        assert set(records) == set(pm.seeds)
        left, right = {}, {}
        for seed, r in records.items():
            path = root / f"round77/{sc}/mat_{seed}/linear.f32"
            other = cy / f"{sc}_{seed}.f32"
            assert (
                pm.digest(path) == r["neo_sha256"]
                and pm.digest(other) == r["cy_sha256"]
            )
            left[seed] = rgb(path)
            right[seed] = rgb(other)
        txt(off, 255, "Neo / Cycles", 20, SOFT)
        for i, z in enumerate(pm.seeds):
            txt(off + 182 + i * 210, 255, str(z), 24, SOFT)
            txt(off, 334 + i * 105, str(z), 25, SOFT)
            for k, l in enumerate(pm.seeds):
                b = a.meanerr(left[z], right[l])
                e = a.nrmse(left[z], right[l])
                ok = abs(b) <= 2 and e <= 6
                rows.append(
                    {
                        "scene": sc,
                        "neo": z,
                        "cycles": l,
                        "original_pair": z == l,
                        "energy_pct": b,
                        "nrmse_pct": e,
                        "in_bounds": ok,
                        "speedup": None,
                    }
                )
                if z == l:
                    assert abs(e - float(records[z]["raw_pct"])) < 1e-7
                x, y = off + 150 + 210 * k, 290 + 105 * i
                draw.rounded_rectangle(
                    (x, y, x + 198, y + 91),
                    8,
                    fill=PANEL,
                    outline=SOFT if k == i else None,
                    width=2,
                )
                txt(x + 30, y + 45, f"{e:.4f}%", 25, MINT if ok else GOLD, True)
        s = [r for r in rows if r["scene"] == sc and not r["original_pair"]]
        txt(
            off,
            652,
            f"跨种子    {sum(r['in_bounds'] for r in s)} / 6 在限值内",
            24,
            FG,
            True,
        )
        txt(off, 707, f"最大线性误差   {max(r['nrmse_pct'] for r in s):.4f}%", 22, SOFT)
        txt(
            off,
            754,
            f"最大能量偏差   {max(abs(r['energy_pct']) for r in s):.4f}%",
            22,
            SOFT,
        )
    txt(
        35,
        862,
        "这些组合复用了原图，不能算作新的独立样本。新种子 1013、2027、4051 未执行。",
        24,
        GOLD,
    )
    panel.save(d / "cross.png")
    save(d / "cross.csv", rows)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(tm.timed.AUDIT))
    import accept as a

    if sys.argv[2] == "cpu":
        cpu78(root, a)
    elif sys.argv[2] == "local":
        cpu78(root, a, True)
    elif sys.argv[2] == "cross":
        cross79(root, a)
    else:
        raise ValueError()
