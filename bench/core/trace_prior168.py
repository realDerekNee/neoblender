"""Offline R8 transport cross-check only. Different source blend, never a score input."""

import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, GOLD, MINT, canvas, read
from PIL import Image
from trace_detail_gate import cameras, image
from trace_panels164 import display, glass
from trace_score161 import dump, load, pm, q, save
from trace_spots168 import REGIONS, detect


def check(root):
    d = root / "round162"
    path = root.parent / "integrated/r8/references/perfume_glass"
    rec = load(path / "receipt.json")
    assert rec["source"] == pm.digest(
        root.parent / "round1/eq5/blend/perfume_glass.blend"
    )
    new = load(d / "strict-plan.json")
    assert rec["source"] != new["sha"] == pm.digest(Path(new["blend"]))
    assert rec["linear"] == pm.digest(path / "common.npy")
    row = rec["row"]
    c = row["transport"]
    assert (
        c["controls"] == [0, 0, 0]
        and c["depth"] == [12, 12, 4, 12]
        and c["caustics"] == [True, True]
    )
    assert (
        not row["adaptive"]
        and row["denoiser"] == "NONE"
        and row["blender"] == new["version"]
    )
    assert rec["args"]["chunk"] == 512 and row["spp"] == 8192 and row["chunks"] == 16
    assert len(set(rec["chunks"].values())) == 16
    for j in range(16):
        key = f"chunk_{512 * j:06}_512.exr"
        assert rec["chunks"][key] == pm.digest(path / "chunks" / key)
    ref = q.load(path / "common.npy", (720, 1280, 3))
    assert abs(ref.mean() - row["mean"]) < 1e-7
    dump(
        d / "prior.json",
        {
            "file": str(path),
            "receipt": pm.digest(path / "receipt.json"),
            "eq6": new["sha"],
            "eq5": rec["source"],
            "reference": rec["linear"],
            "chunks": 16,
            "eligible": False,
            "reason": "different blend hashes, diagnostic only",
        },
    )
    imgs = cameras(root)
    results = []
    cases = read(d / "cases.csv")
    panel, _, t = canvas(2080, 1198)
    t(26, 44, "香水    /    矩形上下沿的暗点", 34, FG, True)
    t(
        2048,
        44,
        "R8 是 eq5 工程    ·    仅用于定位，不作为同质判定",
        23,
        GOLD,
        True,
        "rm",
    )
    for j, name in enumerate(
        [
            "R8    /    Cycles 8192",
            "eq6    /    Cycles 128",
            "eq6    /    A 关闭",
            "eq6    /    B 四维与半球",
        ]
    ):
        t(146 + j * 480, 109, name, 23, MINT, True)
    for i, seed in enumerate(glass.SEEDS):
        y = 144 + i * 327
        t(25, y + 132, str(seed), 23, FG, True)
        a, b = sorted(
            [r for r in cases if r["scene"] == glass.SCENE and int(r["pair"]) == i],
            key=lambda r: r["arm"],
        )
        assert int(a["seed"]) == int(b["seed"]) == seed
        for j, (tag, rgb) in enumerate(
            [
                ("r8", ref),
                ("cycles", imgs[seed]),
                ("A", image(a["file"])),
                ("B", image(b["file"])),
            ]
        ):
            source = display(rgb, seed, True)
            crop = source.crop((550, 376, 710, 480))
            panel.paste(
                crop.resize((464, 302), Image.Resampling.NEAREST), (146 + j * 480, y)
            )
            if not j:
                continue
            v = q.score(rgb, ref)
            dark = detect(rgb)[REGIONS["inner"]]
            other = ref.mean(axis=2)[REGIONS["inner"]][dark]
            results.append(
                {
                    "eligible": False,
                    "seed": seed,
                    "mode": tag,
                    "count": len(other),
                    "brighter_in_r8": np.count_nonzero(other > 0.008),
                    **v,
                }
            )
    t(
        25,
        1154,
        "取原始成片像素，统一曝光及 AgX 显示。左列为同一张旧高样本图，三次按行重复。",
        23,
        FG,
    )
    panel.save(d / "prior.png")
    save(d / "prior.csv", results)
    checks = []
    for trial in results:
        if trial["mode"] == "cycles":
            continue
        for ctrl in results:
            if ctrl["mode"] != "cycles":
                continue
            checks.append(
                {
                    "eligible": False,
                    "arm": trial["mode"],
                    "seed": trial["seed"],
                    "control": ctrl["seed"],
                    "noise": trial["noise_pct"],
                    "control_noise": ctrl["noise_pct"],
                    "margin": ctrl["noise_pct"] - trial["noise_pct"],
                    "quality_only": q.passes(trial, ctrl),
                }
            )
    assert len(checks) == 18
    save(d / "prior-cross.csv", checks)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
