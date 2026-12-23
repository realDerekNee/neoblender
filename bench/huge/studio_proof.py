"""Verify the cold compile interruption against the warm run of the same shot."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from run import ROOT
from score import put, read
from warm_motion import shader_keys


def render(out):
    base = ROOT / "r3"
    warm = ROOT / "r4" / "motion1"
    preflight = base / "r4primed/shot/cycles"
    timed = base / "r4timed/shot/cycles"
    reference = base / "proof/shot/cpu-proof"
    check = shader_keys((preflight / "run.log").read_text(), "load")
    if check != shader_keys((warm / "run.log").read_text(), "new"):
        raise ValueError("PSO mismatch")
    p, c, prior = map(read, (preflight, timed, reference))
    if p["transport"] != c["transport"] or not all(
        prior["transport"][k] == c["transport"][k]
        for k in prior["transport"]
        if k not in ("devices", "rt", "backend", "optimization")
    ):
        raise ValueError("shot mismatch")
    if (
        c["job"]["sha256"] != prior["job"]["sha256"]
        or p["job"]["sha256"] != c["job"]["sha256"]
    ):
        raise ValueError("source mismatch")
    if (
        c["rows"][0]["spp"] != 32
        or len(c["rows"][0]["ms"]) != 2
        or p["transport"]["rt"] != "ON"
    ):
        raise ValueError("invalid shot")
    data = {}
    cost = c["rows"][0]["ms"]
    sheet = Image.new("RGB", (2020, 962), "#101923")
    d = ImageDraw.Draw(sheet)
    put(
        d,
        (40, 23),
        "BARBERSHOP    /    11_01_A     ·     139 帧     ·     Cycles 32 spp",
        35,
        bold=True,
    )
    put(d, (40, 81), "CPU 原始参考    /    上轮", 25, "#b6c8d5")
    put(d, (1020, 81), "Metal RT    /    通用管线预编译后", 25, "#67e3cd")
    for i, folder in enumerate([reference, timed]):
        frame = Image.open(folder / "32-17431.png").convert("RGB")
        sheet.paste(
            frame.resize((960, 402), Image.Resampling.LANCZOS), (40 + 980 * i, 129)
        )
    cases = [
        ("generic", "冷启动   /   原镜头"),
        ("warm", "独立预编译   /   只生成缓存"),
        ("timed", "命中缓存   /   原镜头"),
    ]
    for idx, (key, label) in enumerate(cases):
        folder = warm if key == "warm" else base / f"r4{key}/shot/cycles"
        mem = np.loadtxt(folder / "memory.csv", delimiter=",")
        sec = mem[:, 0]
        x = mem[:, 1] / 2**30
        y = mem[:, 2] / 2**30
        peak = float(max(x + y))
        data[key] = {
            "seconds": float(sec[-1]),
            "upper_GiB": peak,
            "blender_GiB": float(max(x)),
            "compiler_GiB": float(max(y)),
        }
        left = 48 + idx * 655
        put(d, (left - 7, 564), label, 25, bold=True)
        put(
            d,
            (left - 7, 606),
            f"{peak:.2f} GiB     /     {sec[-1]:.1f} s",
            23,
            "#ffc98a" if peak >= 27 else "#64e1ce",
        )

        def pts(a, left=left, sec=sec):
            return [
                (int(left + 575 * t / sec[-1]), int(870 - v * 7.4))
                for t, v in zip(sec, a)
            ]

        d.polygon(pts(x + y) + [(left + 575, 870), (left, 870)], fill="#cf9354")
        d.polygon(pts(x) + [(left + 575, 870), (left, 870)], fill="#397e95")
        d.line((left, 670, left + 575, 670), fill="#ffb295", width=2)
        d.line((left, 870, left + 575, 870), fill="#829ba8", width=2)
    put(
        d,
        (40, 901),
        "蓝色为 Blender 足迹峰值，橙色为编译服务当前占用。横线为 27 GiB 保护线。各图横轴从 0 到该次采样结束，包含加载与保存。",
        23,
        "#cbdce7",
    )
    sheet.save(out / "barbershop.png")
    shutil.copyfile(timed / "32-17431.png", out / "barbershop-metal.png")
    data.update(
        key=check,
        first_ms=c["prep_ms"] + cost[0],
        repeat_ms=cost[1],
        bvh_ms=p["bvh_ms"],
        metal=p["metal"],
        rt_config=p["transport"],
        queries=p["build_queries"],
    )
    (out / "barbershop.json").write_text(json.dumps(data, indent=2))
    print(check, data["first_ms"], data["repeat_ms"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    render(ap.parse_args().dest)
