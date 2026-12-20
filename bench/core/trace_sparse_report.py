"""Independent coverage check inside the fixed amber patch. Never re-rank on this result."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import product_metal as pm
import trace_adaptive as ta
import trace_sparse as sparse
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load, tile
from trace_closeup import stat
from trace_frontier import stages
from trace_panels import counters
from trace_products import seed_set
from trace_sparse import SC, SEEDS, SNAPSHOT
from trace_sparse_cpu import WINDOW
from trace_split_report import cy, decode, neo


def window_patch(a):
    return a[201:270, 107:166]


def coverage(x):
    assert x.shape == (69, 59, 3) and np.isfinite(x).all()
    return {
        "mean": float(x.mean()),
        "near_black_pct": 100 * np.mean(x.mean(axis=-1) < 0.0001),
        "red": x[:, :, 0].mean(),
        "green": x[:, :, 1].mean(),
        "blue": x[:, :, 2].mean(),
    }


def frames(root, n):
    assert n == 90
    d = root / f"round{n}"
    seeds = seed_set(79)
    films = read(d / "seed.csv")
    table = [v for v in read(d / "speed.csv") if v["scene"] == SC]
    cases = {}
    for s in seeds:
        cases[s, "cy"] = image(d / f"cycles/{SC}_{s}.f32", 1280, 720)
    entries = []
    cross = []
    for row in table:
        mode = row["mode"]
        for seed in seeds:
            (v,) = [
                x
                for x in films
                if x["scene"] == SC and x["mode"] == mode and int(x["seed"]) == seed
            ]
            p = d / SC / f"{mode}_{seed}" / "linear.f32"
            assert pm.digest(p) == v["hash"]
            a = cases[seed, mode] = image(p, 1280, 720)
            b = cases[seed, "cy"]
            w, z = a[WINDOW].astype(float), b[WINDOW].astype(float)
            bias, err = stat(w, z)
            fraction = (
                100 * np.square(w - z).sum() / np.square(a.astype(float) - b).sum()
            )
            entries.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "glossy": row["glossy"],
                    "hash": v["hash"],
                    **coverage(w),
                    "cy_mean": z.mean(),
                    "cy_near_black_pct": coverage(z)["near_black_pct"],
                    "energy_pct": bias,
                    "linear_pct": err,
                    "squared_share_pct": fraction,
                    "whole_pct": v["raw_pct"],
                    "whole_energy_pct": v["bias_pct"],
                    "local_within": abs(bias) <= 2 and err <= 6,
                }
            )
            for t in seeds:
                delta, raw = stat(a.astype(float), cases[t, "cy"].astype(float))
                if seed == t:
                    assert abs(raw - float(v["raw_pct"])) < 1e-6
                cross.append(
                    {
                        "mode": mode,
                        "neo": seed,
                        "cy": t,
                        "energy_pct": delta,
                        "linear_pct": raw,
                        "within": abs(delta) <= 2 and raw <= 6,
                    }
                )
    return cases, entries, cross


def initial(root):
    d = root / "round95"
    _cases, entries, _ = frames(root, 90)
    save(d / "observed.csv", entries)
    raw = []
    for s in pm.seeds:
        a = window_patch(cy(root / "round84", s)[0])
        b = window_patch(neo(root / "round94", s)[0])
        f = root / "round84/cy_guides" / f"{s}.exr"
        assert pm.digest(f) == load(f.parent / "meta.json")["jobs"][str(s)]["sha"]
        g = decode(f)
        c = window_patch(np.stack([g["Combined." + k] for k in "RGB"], -1))
        h = root / f"round94/nb_guides/{s}/raw.aov"
        assert pm.digest(h) == load(h.parent / "film.json")["raw"]
        e = window_patch(np.fromfile(h, "<f4", offset=8).reshape(3, 416, 256, 3)[0])
        for name, v in zip(
            ("cy512", "neo512", "cy128", "neo128"), (a, b, c, e), strict=True
        ):
            raw.append({"seed": s, "mode": name, **coverage(v)})
    save(d / "raw.csv", raw)
    rows = read(d / "cpu.csv")
    assert len(rows) == 18
    for s in pm.seeds[:2]:
        for floor in (8, 48, 96):
            rr = [r for r in rows if int(r["seed"]) == s and int(r["first"]) == floor]
            assert len(rr) == 3 and len({r["raw_hash"] for r in rr}) == 1
    board, _, txt = canvas(1678, 1100)
    txt(36, 52, "香水暗区    /    过早停采会漏掉稀少的透射路径", 36, FG, True)
    txt(1634, 52, "CPU 分析   ·   不作速度换算", 22, MINT, False, "rm")
    for i, label in enumerate(
        ["Cycles 128 成片", "Neo 首检 8", "Neo 首检 48", "Neo 固定 96"]
    ):
        txt(34 + i * 407, 122, label, 25, FG, True)
    for i, s in enumerate(pm.seeds[:2]):
        y = 165 + i * 388
        ref = image(root / f"round70/cycles/{SC}_{s}.f32", 1280, 720)
        board.paste(tile(ref[372:480, 544:736], 384, 216), (34, y))
        txt(34, y + 255, f"种子 {s}   ·   Metal 参考", 22, FG, True)
        txt(34, y + 300, f"暗区均值 {ref[WINDOW].mean():.4f}", 22, SOFT)
        from PIL import Image

        for j, first in enumerate((8, 48, 96)):
            (r,) = [
                t
                for t in rows
                if int(t["seed"]) == s
                and int(t["first"]) == first
                and t["method"] == "hdr"
            ]
            x = 441 + j * 407
            with Image.open(d / f"s{s}_{first}_hdr.png") as im:
                board.paste(im, (x, y))
            txt(x, y + 255, f"暗区均值 {float(r['mean']):.4f}", 22, FG, True)
            txt(
                x,
                y + 300,
                f"近黑 {100 * float(r['zero']):.1f}%   ·   整帧 {float(r['linear']):.3f}%",
                21,
                MINT if float(r["zero"]) <= 0.02 else GOLD,
            )
    txt(
        36,
        967,
        "三组仅改采样首检，96 上限、0.075 阈值、HDR 光路辅助图与高质量颜色网络一致。裁片以同一显示变换放大两倍。",
        22,
        SOFT,
    )
    txt(
        36,
        1027,
        "暗区为固定的 59 × 69 像素，近黑指 RGB 均值小于 0.0001。这个框在看到第 90 轮成片后选定。",
        22,
        SOFT,
    )
    board.save(d / "compare.png")
    for name in ("cy512", "neo512", "cy128", "neo128"):
        r = [x for x in raw if x["mode"] == name]
        print(
            name,
            np.mean([x["mean"] for x in r]),
            np.mean([x["near_black_pct"] for x in r]),
        )
    for r in entries:
        if r["mode"] == "refspan7s96":
            print(
                r["seed"],
                *[
                    round(r[k], 5)
                    for k in (
                        "mean",
                        "cy_mean",
                        "near_black_pct",
                        "linear_pct",
                        "squared_share_pct",
                    )
                ],
            )


def inspect_discard(root):
    d = root / "round96"
    assert not any(
        (d / x).exists() for x in ["lease.json", "speed.csv", "profile.json"]
    )
    assert (d / "PLAN.md").read_bytes() == subprocess.check_output(
        ["git", "show", "8fcfb771:reports/renderer-core/round96/PLAN.md"]
    )
    batch = load(d / "batch.json")
    assert batch == sparse.plan(96)
    spec = sparse.reference(root)
    assert (d / "cycles/cycles128.py").read_text() == pm.blender_script()
    ta.tc.verify(d / "cycles", spec)
    fail = batch["jobs"][6]
    assert fail["mode"] == "product48_7937"
    failed = d / SC / fail["mode"]
    log = (failed / "gpu.log").read_text()
    assert not (failed / "actual.json").exists()
    assert log.count("ray limits traversal=0 shadow=0 bounce=0") == 3
    assert (
        "Metal trace command 207 failed" in log
        and "kIOGPUCommandBufferCallbackErrorInnocentVictim" in log
    )
    assert "wf spp 88..96 lanes 89282 rows 60+5" in log
    assert all(not (d / SC / j["mode"]).exists() for j in batch["jobs"][7:])
    assert len(counters(d)) == 6
    incident = {
        "status": "discarded",
        "timing_eligible": False,
        "device_recovery": True,
        "reported_by_driver": "kIOGPUCommandBufferCallbackErrorInnocentVictim",
        "job": fail["mode"],
        "frame": 4,
        "revision": SNAPSHOT,
        "jobs_completed": 6,
        "jobs_planned": len(batch["jobs"]),
        "command": 207,
        "spp_half_open": [88, 96],
        "active": 89282,
        "row_start": 60,
        "rows": 5,
        "retried": False,
    }
    (d / "discard.json").write_text(json.dumps(incident, indent=2) + "\n")
    cases = {(s, "cy"): image(d / f"cycles/{SC}_{s}.f32", 1280, 720) for s in SEEDS}
    rows = []
    for job in batch["jobs"][:6]:
        path = d / SC / job["mode"]
        rec = stages(path, job, batch, spec)
        assert rec["same_schedule"] and not rec["drift"]
        seed = job["seed"]
        mode = job["mode"].rsplit("_", 1)[0]
        film = cases[seed, mode] = image(path / "linear.f32", 1280, 720)
        target = cases[seed, "cy"]
        a, b = film.astype(float), target.astype(float)
        w, z = a[WINDOW], b[WINDOW]
        delta, err = stat(w, z)
        bias, raw = stat(a, b)
        rows.append(
            {
                "mode": mode,
                "seed": seed,
                "glossy": rec["glossy"],
                "cap": job["spp"],
                "avg_spp": rec["avg_spp"],
                "max_command_ms": rec["max_ms"],
                "whole_energy_pct": bias,
                "whole_pct": raw,
                **coverage(w),
                "cy_mean": z.mean(),
                "cy_near_black_pct": coverage(z)["near_black_pct"],
                "energy_pct": delta,
                "linear_pct": err,
                "squared_share_pct": 100
                * np.square(w - z).sum()
                / np.square(a - b).sum(),
                "timing_eligible": False,
                "hash": rec["hash"],
            }
        )
    save(d / "window.csv", rows)
    with ZipFile(d / "patches.zip", "w", ZIP_DEFLATED, compresslevel=4) as z:
        for (s, m), v in sorted(cases.items()):
            z.writestr(f"{m}_{s}.f32", v[WINDOW].astype("<f4").tobytes())
    return cases, rows


def discard(root):
    d = root / "round96"
    cases, rows = inspect_discard(root)
    s = SEEDS[0]
    chosen = {v["mode"]: v for v in rows if v["seed"] == s}
    assert len(chosen) == 5
    panel, _, text = canvas(2640, 938)
    for j, (label, m) in enumerate(
        [
            ("Cycles Metal    /    128 上限", "cy"),
            ("Neo Metal    /    96 上限    ·    玻璃至少 48", "ref48"),
        ]
    ):
        x = 32 + 1296 * j
        text(x, 52, label, 34, FG, True)
        panel.paste(tile(cases[s, m], 1280, 720), (x, 102))
    text(
        32,
        872,
        "种子 1877    ·    每侧原尺寸 1280 × 720    ·    光泽上限 12    ·    同一显示变换",
        28,
        SOFT,
    )
    text(2604, 872, "仅供图像诊断    /    设备恢复，整批计时作废", 27, GOLD, True, "rm")
    panel.save(d / "perfume.png")
    board, _, txt = canvas(1708, 1204)
    txt(34, 55, "香水暗区    /    只延长玻璃区域的采样", 38, FG, True)
    txt(1670, 55, "仅一颗种子完成全部对照    ·    不计时", 24, GOLD, True, "rm")
    for j, (m, label) in enumerate(
        [
            ("cy", "Cycles    /    128 上限"),
            ("ref8", "基线    /    下限 8"),
            ("ref48", "主选    /    下限 48"),
            ("ref96", "对照    /    下限 96"),
        ]
    ):
        x = 34 + j * 415
        txt(x, 133, label, 26, FG, True)
        v = cases[s, m]
        board.paste(tile(v[248:608, 512:768], 384, 540), (x, 174))
        board.paste(tile(v[372:480, 544:736], 384, 216), (x, 730))
        stats = coverage(v[WINDOW])
        txt(
            x,
            989,
            f"暗区 {stats['mean']:.4f}    ·    近黑 {stats['near_black_pct']:.1f}%",
            22,
            FG,
            True,
        )
        if m == "cy":
            txt(x, 1035, "种子 1877    ·    光泽深度 12", 21, SOFT)
        else:
            r = chosen[m]
            txt(
                x,
                1035,
                f"局部 {r['linear_pct']:.1f}%    ·    整帧 {r['whole_pct']:.3f}%",
                21,
                SOFT,
            )
    txt(
        34,
        1103,
        "下排放大两倍。近黑按 59 × 69 像素内的单像素 RGB 均值低于 0.0001 计算。局部与整帧误差均为线性 NRMSE。",
        22,
        SOFT,
    )
    txt(
        34,
        1160,
        "后三列均为 96 上限，其余参数相同。第二颗种子遇到设备恢复，不能据此判断三种子是否过线。",
        22,
        GOLD,
    )
    board.save(d / "compare.png")
    for r in rows:
        print(
            r["seed"],
            r["mode"],
            *(
                round(r[k], 5)
                for k in (
                    "avg_spp",
                    "mean",
                    "cy_mean",
                    "near_black_pct",
                    "linear_pct",
                    "whole_pct",
                )
            ),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    {"95": initial, "96": discard}[sys.argv[2]](root)
