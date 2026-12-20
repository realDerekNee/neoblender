"""Compare every requested switch against in-bracket controls. No pooling disparate scenes."""

import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
import trace_volume_proxy as proxy
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import load
from trace_agx_sheet import convert
from trace_closeup import stat
from trace_general import PREPARED, PRODUCTS
from trace_production_r8 import LOCAL
from trace_room_grid import build, view

NAMES = dict(
    zip(
        (*PRODUCTS, *PREPARED),
        ["手机", "香水", "教室", "Monster", "Spring 缩减", "Junk 缩减"],
        strict=True,
    )
)
LABELS = {
    "id": "不透明编号直取",
    "early": "轮盘前移",
    "scan": "稀疏行",
    "slot": "稀疏行＋窄面",
    "sample": "nested 采样",
    "nested": "nested＋重建",
    "pair": "pair＋重建",
    "soft": "soft＋重建",
    "cells": "GGX 邻点表",
    "split": "原概率分层",
    "support": "邻域支持",
    "border": "画边切向估计",
    "vec": "四维 Sobol",
    "hemi": "反射半球裁剪",
    "both": "四维＋半球",
}


def read_case(d, r, hot):
    k = r["scene"]
    j = r["job"]
    studio = k in PRODUCTS
    name = j["mode"] if studio else j["tag"]
    if k == proxy.SCENE and (d.parent / "round153/surface.json").exists():
        name = proxy.PREFIX + name
    folder = d / k / name
    if not (folder / "actual.json").exists() or (folder / "invalid.json").exists():
        return None
    a = load(folder / "actual.json")
    log = (folder / "gpu.log").read_text()
    if studio:
        path = folder / "linear.f32"
        expected = a["linear_hash"]
        raw = folder / "linear.raw"
        times = list(zip(a["ms"], a["trace"], a["den"], strict=True))
        assert not a["drift"] and not any(a["limits"])
    else:
        path = (
            LOCAL
            / (proxy.NAME if name.startswith(proxy.PREFIX) else k)
            / f"{name}.linear"
        )
        raw = path.with_suffix(".raw")
        expected = a["linear"]
        if a["raw"] is None:
            assert a["denoiser"] == "metal-nn" and raw.stat().st_size == 0
        else:
            assert pm.digest(raw) == a["raw"]
        times = list(zip(a["ms"], a["trace_ms"], a["denoise_ms"], strict=True))[1:-1]
        assert len(times) == 3
    assert pm.digest(path) == expected
    assert a["device"] == "metal" and len(times) == 3
    checks = re.findall(r"ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)", log)
    assert len(checks) == j["runs"] and all(v == ("0", "0", "0") for v in checks)
    mode = r["variant"]
    active = True
    if mode in ("sample", "nested", "pair", "soft", "split"):
        active = "nb: glass strata=" in log
    if mode in ("scan", "slot", "support"):
        opts = j.get("settings", {})
        active = (
            opts.get("NB_CORE_ISLANDS") == "1"
            and opts.get("NB_CORE_ROI") == "64"
            and "nb: oidn region Layout" in log
        )
    if mode == "border":
        active = "nb: glass detail " in log
    if mode in {"vec", "hemi", "both"}:
        enabled = mode != "hemi"
        hemi = mode != "vec"
        assert f"nb: bounce sobol4={int(enabled)} support={int(hemi)}" in log
        active = enabled or "reciprocal=true" in log
    if mode == "id":
        active = "primitive identity eligible=true" in log
    if mode == "cells":
        active = "packed GGX tables offset=" in log
    common = {"scene": k, "seed": j["seed"], "mode": mode, "applicable": active}
    for i, (ms, tr, den) in enumerate(times):
        hot.append(
            common
            | {
                "frame": i + 1,
                "ms": ms,
                "trace": tr,
                "den": den,
                "other": ms - tr - den,
            }
        )
    return (
        common
        | dict(zip(["ms", "trace", "den"], map(median, zip(*times)), strict=True))
        | {
            "sha": expected,
            "path": str(path),
            "raw": pm.digest(raw) if raw.exists() and raw.stat().st_size else "",
            "checks": len(checks),
        }
    )


def diff(a, b):
    if a["sha"] == b["sha"]:
        return 0.0, 0.0
    return stat(*[np.fromfile(p["path"], "<f4").astype(float) for p in (a, b)])


def score(root, n, partial=False):
    d = root / f"round{n}"
    recs = load(d / "batch.json")
    repeat_path = d / "repeats.csv"
    repeats = (
        {(r["scene"], r["tag"]): int(r["changed_pixels"]) for r in read(repeat_path)}
        if repeat_path.exists()
        else {}
    )
    hot = []
    rows = []
    for rec in recs["cross" if n in (156, 159) else "jobs"]:
        item = read_case(d, rec, hot)
        if item:
            source = rec["job"].get("tag")
            if source and rec["scene"] == proxy.SCENE:
                source = Path(item["path"]).stem
            item["display_changed"] = repeats.get((rec["scene"], source), "")
            rows.append(item)
        elif not partial:
            raise ValueError(rec["job"])
    if not rows:
        return []
    save(d / "cases.csv", rows)
    save(d / "frames.csv", hot)
    output = []
    for a in rows:
        if a["mode"] in ("base", "end"):
            continue
        controls = [
            r
            for r in rows
            if r["scene"] == a["scene"]
            and r["seed"] == a["seed"]
            and r["mode"] in ("base", "end")
        ]
        if len(controls) < (1 if n == 158 else 2):
            assert partial
            continue
        first = next(v for v in controls if v["mode"] == "base")
        bias, err = diff(a, first)
        m = {k: np.mean([q[k] for q in controls]) for k in ["ms", "trace", "den"]}
        item = {
            k: a[k]
            for k in ["scene", "seed", "mode", "applicable", "ms", "trace", "den"]
        }
        item.update(
            {
                "equal": a["sha"] == first["sha"],
                "display_valid": all(
                    r["display_changed"] in (0, "") for r in (*controls, a)
                ),
                "raw_equal": a["raw"] == first["raw"] if first["raw"] else "",
                "bias": bias,
                "error": err,
                "control_consistent": len({u["sha"] for u in controls}) == 1,
                "drift_ms": abs(controls[-1]["ms"] - controls[0]["ms"])
                if n != 158
                else "",
            }
        )
        for k, reference in m.items():
            item["base_" + k] = reference
            item["delta_" + k] = a[k] - reference
            item["pct_" + k] = (a[k] / reference - 1) * 100 if reference else 0.0
        output.append(item)
    if not output:
        return []
    save(d / "impacts.csv", output)
    lines = [
        "| 变化，ms | " + " | ".join(NAMES.values()) + " |",
        "|---|" + "---:|" * len(NAMES),
    ]
    for mode, label in LABELS.items():
        group = [r for r in output if r["mode"] == mode]
        if not group:
            continue
        row = [label]
        for k in NAMES:
            t = [r for r in group if r["scene"] == k]
            if not t:
                row.append("待测")
                continue
            mark = "†" if not all(x["equal"] for x in t) else ""
            if not all(x["control_consistent"] for x in t):
                mark += "!"
            if not all(x["display_valid"] for x in t):
                row.append("导出不符")
                continue
            if not t[0]["applicable"]:
                row.append("未触发" + mark)
                continue
            tr = median(r["delta_trace"] for r in t)
            ms = median(r["delta_ms"] for r in t)
            row.append(f"{tr:+.2f} / {ms:+.2f}" + mark)
        lines.append("| " + " | ".join(row) + " |")
    table = "\n".join(lines)
    print(table)
    (d / "matrix.md").write_text(table + "\n")
    return rows


def overview(root, n, rows):
    d = root / f"round{n}"
    pic, _, label = canvas(1630, 1280)
    label(28, 39, "同一开关跨六景    /    " + str(n), 31, FG, True)
    label(
        28,
        83,
        "当前批次基线，按整幅缩小显示。两份缩减几何只用于回归，不计原版成绩。",
        20,
        SOFT,
    )
    for idx, (k, title) in enumerate(NAMES.items()):
        z = next((r for r in rows if r["mode"] == "base" and r["scene"] == k), None)
        x = 27 + 800 * (idx % 2)
        y = 117 + 383 * (idx // 2)
        if z is None or z["display_changed"] not in ("", 0):
            label(x + 10, y + 12, title + "   /   缺少有效对照", 21, SOFT, True)
            continue
        path = Path(z["path"])
        if k in PRODUCTS:
            exe = build(True)
            film = convert(exe, path, pm.work / "panel.rgba", str(z["seed"]))[
                0
            ].convert("RGB")
        else:
            spec = load(path.parent / "scene.json")
            w = spec["width"]
            film = view(build(False, (w, 360), exposure=spec["exposure"]), path, w)
        width, height = film.size
        film.thumbnail((766, 311), Image.Resampling.LANCZOS)
        pic.paste(film, (x + (765 - film.width) // 2, y + 43))
        label(x + 10, y + 12, title + f"    {width} × {height}", 21, MINT, True)
        label(
            x + 756,
            y + 12,
            f"追踪 {z['trace']:.1f} ms    整帧 {z['ms']:.1f} ms",
            19,
            FG,
            False,
            "rm",
        )
    pic.save(d / "overview.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[2])
    rows = score(root, n, "partial" in sys.argv)
    if "fig" in sys.argv:
        overview(root, n, rows)
