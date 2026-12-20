"""Offline-only diagnostic of the finished images from an aborted four-panel run."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, SOFT, canvas
from product_linear import digest, image, load
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_halo import LENS
from trace_plate import diagnostic, plate
from trace_stable import validate


def partial(root):
    d = root / "round117"
    assert (
        load(d / "DISCARD.json")["status"] == "DISCARD"
        and not (d / "lease.json").exists()
    )
    seeds = (13147, 33857, 52813)
    ref = {s: image(d / f"cycles/phone_dark_{s}.f32", 1280, 720)[LENS] for s in seeds}
    mask = plate(np.mean(list(ref.values()), 0))
    records = []
    for j in load(d / "batch.json")["jobs"]:
        sub = d / "phone_dark" / j["mode"]
        r = load(sub / "actual.json")
        assert (
            digest(sub / "linear.f32") == r["linear_hash"]
            and not r["drift"]
            and not any(r["limits"])
        )
        validate(j, (sub / "gpu.log").read_text())
        film = image(sub / "linear.f32", 1280, 720)
        records.append(
            diagnostic(film[LENS], ref[j["seed"]], mask, j["seed"], j["mode"])
        )
    assert len(records) == 12
    save(d / "diagnostic.csv", records)
    exe = build(True)
    panel, _, txt = canvas(1700, 1468)
    txt(30, 44, "第 117 轮    /    仅供图像诊断", 35, FG, True)
    txt(1668, 44, "同批后续发生设备恢复，整批不计成绩", 24, GOLD, True, anchor="rm")
    for j, t in enumerate(
        ("Cycles 128", "原采样    80 / 0.085", "窄面保护    80 / 0.090")
    ):
        txt(143 + j * 513, 114, t, 24, FG)
    for i, s in enumerate(seeds):
        y = 148 + 418 * i
        txt(28, y + 200, str(s), 25, SOFT)
        with TemporaryDirectory(dir=exe.parent) as td:
            for j, m in enumerate(("cycles", "ref80e085", "ref80e090")):
                f = d / (
                    f"phone_dark/{m}_{s}/linear.f32"
                    if j
                    else f"cycles/phone_dark_{s}.f32"
                )
                pic, _ = convert(exe, f, Path(td) / "rgb", str(s))
                panel.paste(
                    pic.crop((493, 98, 657, 231)).resize((492, 399), 0),
                    (143 + j * 513, y),
                )
    txt(
        30,
        1427,
        "同一 AgX 显示转换，原像素放大 3 倍。该批不提供速度或正式画质结论。",
        22,
        SOFT,
    )
    panel.save(d / "diagnostic.png")


if __name__ == "__main__":
    partial(Path(sys.argv[1]))
