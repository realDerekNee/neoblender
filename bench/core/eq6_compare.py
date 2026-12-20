"""Read only the studio's finished eq6/eq6c points. No render or interpolation."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from PIL import Image

TITLES = {"phone_dark": "手机", "perfume_glass": "香水"}


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with Image.open(p) as im:
        assert im.size == (1280, 720)
        return np.asarray(im.convert("RGB"), np.int16)


def assess(item, ref):
    a = read(item["png"])
    diff = a - ref
    psnr = -10 * np.log10(np.mean(diff.astype(float) ** 2) / (255**2))
    assert round(float(psnr), 3) == item["psnr_own"], (
        item["png"],
        psnr,
        item["psnr_own"],
    )
    return int((abs(diff).max(2) > 24).sum())


def candidates(r, prefix):
    return [(k, point) for k, seq in r.items() if k.startswith(prefix) for point in seq]


def fastest(r, prefix, target):
    return min(
        ((k, p) for k, p in candidates(r, prefix) if p["psnr_own"] >= target),
        key=lambda x: x[1]["warm_ms"],
    )


def main(root):
    out = root / "core/round65"
    out.mkdir(exist_ok=True)
    folders = [root / "round1" / tag for tag in ("eq6", "eq6c")]
    a, b = [load(folder / "results.json") for folder in folders]
    assert a["speaker_light"]["fallback"].startswith("classic")
    plan = load(root / "core/round57/cycles/plan.json")
    hashes = []
    for name in [*TITLES, "speaker_light"]:
        spec = plan["cases"][name + "_233"]
        nb = root / "round1/scenes" / (name + ".nb")
        assert digest(nb) == spec["sha256"]
        hashes.append(
            {
                "scene": name,
                "nb_sha256": digest(nb),
                "r61_blend": spec["blend_sha256"],
                "eq6_blend": digest(folders[0] / "blend" / (name + ".blend")),
            }
        )
    save(out / "sources.csv", hashes)
    rows = []
    board, _, text = canvas(1890, 1770)
    text(48, 54, "产品同档复核    /    只取实测点", 40, FG, True)
    text(1840, 54, "eq6   ·   1280 × 720   ·   Metal", 23, MINT, True, "rm")
    text(
        48,
        115,
        "固定 eq6 选中的 Cycles 图。两条 Neo 路径都要追平它对各自 8192 spp 参考的 PSNR。仅复核显示域，不能替代线性物理验收。",
        23,
        SOFT,
    )
    for x, title in [
        (365, "Cycles 实测点"),
        (802, "原路径"),
        (1239, "新内核"),
        (1669, "原路径耗时 / 新内核"),
    ]:
        text(x, 175, title, 24, FG, True, "mm")
    for j, (scene, title) in enumerate(TITLES.items()):
        aa, bb = a[scene], b[scene]
        assert [p["warm_ms"] for _, p in candidates(aa, "cyc_")] == [
            p["warm_ms"] for _, p in candidates(bb, "cyc_")
        ]
        assert aa["nbref"]["png"] == bb["nbref"]["png"]
        nb = read(aa["nbref"]["png"])
        cy = read(aa["ref"]["png"])
        for i, (ra, rb) in enumerate(zip(aa["tiers"], bb["tiers"])):
            tier = ra["tier"]
            assert rb["tier"] == tier
            (cfg, c) = fastest(aa, "cyc_", ra["target"])
            assert (
                round(c["warm_ms"], 1)
                == ra["measured"]["cyc_ms"]
                == rb["measured"]["cyc_ms"]
            )
            target = c["psnr_own"]
            ca = assess(c, cy)
            for mode in ("eq6", "cycles_point"):
                info = {
                    "scene": scene,
                    "tier": tier,
                    "gate": mode,
                    "cycles_cfg": cfg,
                    "cycles_spp": c["spp"],
                    "cycles_ms": c["warm_ms"],
                    "cycles_psnr": target,
                    "cycles_outliers": ca,
                }
                images = [c]
                for key, r, summary in [("old", bb, rb), ("new", aa, ra)]:
                    needle = summary["target"] if mode == "eq6" else target
                    tag, p = fastest(r, "nb_", needle)
                    bad = assess(p, nb)
                    m = summary["measured"]
                    if mode == "eq6":
                        assert (tag, str(p["spp"]), round(p["warm_ms"], 1)) == (
                            "nb_" + m["nb_cfg"],
                            m["nb_spp"],
                            m["nb_ms"],
                        )
                        assert round(c["warm_ms"] / p["warm_ms"], 2) == m["speedup"]
                    images.append(p)
                    info.update(
                        {
                            key + "_" + k: v
                            for k, v in {
                                "target": needle,
                                "config": tag,
                                "spp": p["spp"],
                                "psnr": p["psnr_own"],
                                "outliers": bad,
                                "summary_outliers": summary["outliers_chosen"]
                                if mode == "eq6"
                                else "",
                                "ms": p["warm_ms"],
                                "trace": p["trace_ms"],
                                "denoise": p["denoise_ms"],
                                "device": p["denoiser"],
                                "measured_cycles_ratio": (m["mark"] + str(m["speedup"]))
                                if mode == "eq6"
                                else "",
                            }.items()
                        }
                    )
                info["old_over_new"] = info["old_ms"] / info["new_ms"]
                rows.append(info)
                if mode == "eq6":
                    continue
                y = 212 + (3 * j + i) * 253
                text(35, y + 77, title, 25, FG, True)
                text(35, y + 119, f"{tier} 档", 20, SOFT)
                for k, p in enumerate(images):
                    cx = 365 + k * 437
                    with Image.open(p["png"]) as raw:
                        board.paste(
                            raw.convert("RGB").resize(
                                (368, 207), Image.Resampling.LANCZOS
                            ),
                            (cx - 184, y),
                        )
                    text(
                        cx,
                        y + 226,
                        f"{p['spp']} spp     {p['warm_ms']:.1f} ms     {p['psnr_own']:.3f} dB",
                        19,
                        SOFT,
                        False,
                        "mm",
                    )
                ratio = info["old_over_new"]
                text(
                    1669,
                    y + 74,
                    f"{ratio:.3f}×",
                    38,
                    MINT if ratio > 1 else GOLD,
                    True,
                    "mm",
                )
                text(
                    1669,
                    y + 120,
                    "新内核更快" if ratio > 1 else "原路径更快",
                    22,
                    FG,
                    True,
                    "mm",
                )
                text(
                    1669,
                    y + 167,
                    f"离群像素   {info['old_outliers']} → {info['new_outliers']}",
                    19,
                    SOFT,
                    False,
                    "mm",
                )
    save(out / "eq6.csv", rows)
    text(
        48,
        1746,
        "原路径与新内核共享同一张 Neo 参考。离群像素按任一通道与参考相差超过 24 个码值计算。音箱缺完整记录，不参与排名。",
        20,
        SOFT,
    )
    board.save(out / "compare.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
