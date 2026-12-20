"""Unfiltered R6 physical diagnostic. Same tagged CPU crop and Cycles inputs as R84."""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_raw_neo as raw
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas, read
from product_linear import image, load, tile
from trace_split_report import cy, decode, neo, rms


def check(root):
    d = root / "round94"
    meta = load(root / "round84/cycles/meta.json")
    timed = load(root / "round70/cycles/plan.json")
    known = {
        int(x["seed"]): x["hash"]
        for x in read(root / "round88/seed.csv")
        if x["mode"] == "ref128" and x["scene"] == "perfume_glass"
    }
    by_seed = []
    parts = []
    for sn in pm.seeds:
        job = meta["jobs"][str(sn)]
        key = f"perfume_glass_{sn}"
        settings = {
            **timed["cycles"],
            "use_denoising": False,
            "denoising_use_gpu": False,
            "use_adaptive_sampling": False,
            "samples": 512,
            "seed": sn,
        }
        assert job["settings"] == settings and job["device"] == "CPU"
        assert meta["input"] == timed["cases"][key]["blend_sha256"]
        receipt = load(d / "neo" / str(sn) / "film.json")
        assert (
            receipt["seed"] == sn and receipt["scene"] == timed["cases"][key]["sha256"]
        )
        assert receipt["crop"] == meta["crop"] == [512, 192, 256, 416]
        assert (receipt["device"], receipt["version"], receipt["spp"]) == (
            "cpu",
            "v94",
            512,
        )
        c, ct, ids = cy(root / "round84", sn)
        a, at, gt = neo(d, sn)
        if sn == 233:
            bottom = ids[260:406, 24:240]
        for engine, orig, recon in (
            ("Cycles", c, ct),
            ("R6", a, at),
            ("R6-glass", a, gt),
        ):
            drift = 100 * rms(orig - recon.sum(2)) / rms(orig)
            assert drift < 0.0001
            parts.append({"seed": sn, "engine": engine, "reconstruction_pct": drift})
        ref = root / f"round70/cycles/{key}.f32"
        final = root / f"round88/perfume_glass/ref128_{sn}/linear.f32"
        assert pm.digest(final) == known[sn]
        control = root / "round84/cy_guides"
        pair = load(control / "meta.json")
        record = pair["jobs"][str(sn)]
        assert pair["input"] == meta["input"] and pair["crop"] == meta["crop"]
        assert record["device"] == "CPU" and record["settings"] == {
            **settings,
            "samples": 128,
            "use_adaptive_sampling": True,
        }
        exr = control / f"{sn}.exr"
        assert pm.digest(exr) == record["sha"]
        cy_guide = decode(exr)
        probe = d / "nb_guides" / str(sn)
        info = load(probe / "film.json")
        assert (
            info["seed"] == sn and info["first"] == 16 and info["crop"] == meta["crop"]
        )
        assert (
            info["physical"]
            and info["hdr"]
            and info["adaptive"] == 0.05
            and info["spp"] == 128
        )
        assert (
            info["exe"] == receipt["exe"]
            and pm.digest(probe / "raw.aov") == info["raw"]
        )
        nbraw = (
            np.fromfile(probe / "raw.aov", "<f4", offset=8)
            .reshape(3, 416, 256, 3)
            .astype(float)
        )
        by_seed.append(
            {
                "cy128": np.stack(
                    [cy_guide["Combined." + k] for k in "RGB"], axis=-1
                ).astype(float),
                "neo128": nbraw[0],
                "Cycles": c,
                "Neo": a,
                "cr": ct[:, :, 1],
                "ct": ct[:, :, 2],
                "nr": at[:, :, 1],
                "nt": at[:, :, 2],
                "glass_t": gt[:, :, 2],
                "cy_final": image(ref, 1280, 720)[192:608, 512:768].astype(float),
                "neo_final": image(final, 1280, 720)[192:608, 512:768].astype(float),
            }
        )
    assert np.isin(bottom, [1, 5]).all()
    mean = {k: np.mean([f[k] for f in by_seed], axis=0) for k in by_seed[0]}
    rows = []
    for seed, f in zip((*pm.seeds, "mean"), [*by_seed, mean], strict=True):
        for name, mask in [
            ("bottom", bottom > 0),
            ("direct", bottom == 1),
            ("table", bottom == 5),
        ]:
            a = {k: x[260:406, 24:240][mask] for k, x in f.items()}
            for left, right in [
                ("Neo", "Cycles"),
                ("nr", "cr"),
                ("nt", "ct"),
                ("neo_final", "cy_final"),
                ("neo_final", "Cycles"),
                ("cy_final", "Cycles"),
                ("neo128", "cy128"),
                ("neo128", "Cycles"),
                ("cy128", "Cycles"),
            ]:
                x, y = a[left], a[right]
                rows.append(
                    {
                        "seed": seed,
                        "region": name,
                        "left": left,
                        "reference": right,
                        "pixels": len(x),
                        "left_mean": x.mean(),
                        "ref_mean": y.mean(),
                        "bias_pct": 100 * (x.mean() / y.mean() - 1),
                        "nrmse_pct": 100 * rms(x - y) / rms(y),
                        "linear_sse": np.sum((x - y) ** 2),
                        "first_glass_transmission_pct": 100
                        * a["glass_t"].mean()
                        / a["Neo"].mean(),
                    }
                )
    save(d / "unfiltered.csv", rows)
    save(d / "reconstruction.csv", parts)
    board, _, txt = canvas(1756, 1170)
    txt(36, 49, "R6    /    反射、透射和瓶底成片", 36, FG, True)
    txt(
        1716,
        49,
        "三颗种子均值   ·   216 × 146 裁片   ·   光泽上限 12",
        22,
        MINT,
        False,
        "rm",
    )
    for i, (label, keys) in enumerate(
        [
            ("Cycles", ("Cycles", "cr", "ct", "cy_final")),
            ("Neo", ("Neo", "nr", "nt", "neo_final")),
        ]
    ):
        y = 169 + 345 * i
        txt(36, y - 18, label, 25, MINT, True)
        for j, (key, title) in enumerate(
            zip(
                keys,
                ["512 原始合计", "512 首次反射", "512 首次透射", "128 自适应成片"],
                strict=True,
            )
        ):
            x = 36 + 425 * j
            if i == 0:
                txt(x, 104, title, 22, FG, True)
            board.paste(tile(mean[key][260:406, 24:240] / 28, 410, 277), (x, y + 7))
    for i, (label, region) in enumerate(
        [("瓶底框", "bottom"), ("直视瓶身", "direct"), ("台面倒影", "table")]
    ):
        a = [v for v in rows if v["seed"] == "mean" and v["region"] == region]
        x = 37 + 568 * i
        txt(x, 863, label, 25, FG, True)
        for j, (title, value) in enumerate(
            [("512 原始", a[0]), ("128 原始", a[6]), ("128 成片", a[3])]
        ):
            txt(
                x,
                911 + 40 * j,
                f"{title}   能量 {value['bias_pct']:+.3f}%   线性 {value['nrmse_pct']:.3f}%",
                22,
                SOFT,
            )
    txt(
        36,
        1066,
        "原始数据均来自 CPU，512 为固定采样，128 为自适应上限。成片为同种子的 Metal 输出，滤波与硬件同时变化。",
        22,
        SOFT,
    )
    txt(
        36,
        1114,
        "均按线性值除以 28 再显示。直视与倒影的区域统计沿用固定物体索引。诊断不参与计时。",
        22,
        SOFT,
    )
    board.save(d / "paths.png")
    print("max reconstruction", max(x["reconstruction_pct"] for x in parts))
    for x in rows:
        if x["seed"] == "mean":
            print(
                x["region"],
                x["left"],
                x["reference"],
                *(
                    round(x[k], 5)
                    for k in (
                        "bias_pct",
                        "nrmse_pct",
                        "linear_sse",
                        "first_glass_transmission_pct",
                    )
                ),
            )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "render":
        assert not (root / "round94/neo").exists()
        assert (
            raw.film.ENV["NB_DEVICE"] == "cpu"
            and raw.film.ENV["NB_PHYSICS_REFERENCE"] == "1"
        )
        raw.run(root, n=94, version="v94")
    elif sys.argv[2] == "score":
        check(root)
    else:
        raise ValueError(sys.argv[2])
