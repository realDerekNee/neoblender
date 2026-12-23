"""Unfiltered path diagnostics. Only accepts the exact single-part linear film layout we export."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas
from product_linear import tile


def decode(file, shape=(256, 416)):
    b = file.read_bytes()
    assert struct.unpack_from("<II", b)[0] == 20000630
    i = 8
    header = {}
    while b[i]:
        j = b.index(0, i)
        name = b[i:j].decode()
        i = b.index(0, j + 1) + 1
        n = struct.unpack_from("<I", b, i)[0]
        header[name] = b[i + 4 : i + 4 + n]
        i += 4 + n
    assert header["compression"] == b"\x00"
    x, y, x1, y1 = struct.unpack("<4i", header["dataWindow"])
    w, h = x1 - x + 1, y1 - y + 1
    assert (w, h) == shape, (w, h)
    ch = header["channels"]
    names = []
    z = 0
    while ch[z]:
        j = ch.index(0, z)
        names.append(ch[z:j].decode().removeprefix("ViewLayer."))
        assert struct.unpack_from("<I4xII", ch, j + 1) == (2, 1, 1)
        z = j + 17
    channels = np.full((h, len(names), w), np.nan, np.float32)
    for pos in struct.unpack_from(f"<{h}Q", b, i + 1):
        line, n = struct.unpack_from("<ii", b, pos)
        assert n == 4 * w * len(names) and 0 <= line - y < h
        channels[line - y] = np.frombuffer(b, "<f4", n // 4, pos + 8).reshape(-1, w)
    assert np.isfinite(channels).all()
    return {name: channels[:, i, :] for i, name in enumerate(names)}


def cy(d, s):
    path = d / "cycles" / f"{s}.exr"
    meta = json.loads((d / "cycles/meta.json").read_text())
    assert meta["jobs"][str(s)]["sha"] == pm.digest(path)
    f = decode(path)

    def three(name):
        return np.stack([f[name + "." + c] for c in "RGB"], axis=-1).astype(float)

    def lobe(name):
        return three(name + " Color") * (
            three(name + " Direct") + three(name + " Indirect")
        )

    rgb = three("Combined")
    r, t = lobe("Glossy"), lobe("Transmission")
    o = lobe("Diffuse") + three("Emission") + three("Environment")
    return rgb, np.stack([o, r, t], axis=-2), f["Object Index.X"]


def neo(d, s):
    f = d / "neo" / str(s)
    rec = json.loads((f / "film.json").read_text())
    raw = f / "raw.aov"
    path = f / "split.glass.aov"
    assert rec["split"] == pm.digest(path) and rec["raw"] == pm.digest(raw)
    assert struct.unpack_from("<4s4I", path.read_bytes()) == (
        b"NBR2",
        256,
        416,
        rec["spp"],
        3,
    )
    rgb = (
        np.fromfile(raw, dtype="<f4", offset=8).reshape(3, 416, 256, 3)[0].astype(float)
    )
    v = np.fromfile(path, dtype="<f4", offset=20).reshape(416, 256, 3, 11).astype(float)
    assert np.isfinite(v).all()
    return rgb, v[..., :3], v[..., 4:7]


def rms(x):
    return np.sqrt(np.mean(x * x))


def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def stats(root):
    from product_linear import image

    d = root / "round84"

    def region(path):
        return image(path, 1280, 720)[192:608, 512:768].astype(float)

    def adaptive(s):
        f = d / f"cy_guides/{s}.exr"
        assert (
            pm.digest(f)
            == json.loads((d / "cy_guides/meta.json").read_text())["jobs"][str(s)][
                "sha"
            ]
        )
        a = decode(f)

        def three(name):
            return np.stack([a[name + "." + k] for k in "RGB"], axis=-1).astype(float)

        p = d / "nb_guides" / str(s)
        assert (
            pm.digest(p / "raw.aov") == json.loads((p / "film.json").read_text())["raw"]
        )
        nb = (
            np.fromfile(p / "raw.aov", "<f4", offset=8)
            .reshape(3, 416, 256, 3)
            .astype(float)
        )
        return [three("Combined"), nb[0], three("Denoising Albedo"), nb[1]]

    full = {}
    recon = []
    ids = []
    for s in pm.seeds:
        c, parts, index = cy(d, s)
        n, branches, tags = neo(d, s)
        ids.append(index)
        cad, nad, ca, na = adaptive(s)
        rec = {
            "seed": s,
            "cy_pct": 100 * rms(c - parts.sum(2)) / rms(c),
            "neo_pct": 100 * rms(n - branches.sum(2)) / rms(n),
            "glass_pct": 100 * rms(n - tags.sum(2)) / rms(n),
        }
        assert max(v for k, v in rec.items() if k != "seed") < 0.0001
        recon.append(rec)
        full[s] = {
            "cy": c,
            "neo": n,
            "cr": parts[:, :, 1],
            "ct": parts[:, :, 2],
            "nr": branches[:, :, 1],
            "nt": branches[:, :, 2],
            "first_r": tags[:, :, 1],
            "first_t": tags[:, :, 2],
            "first_miss": tags[:, :, 0],
            "cy_adapt": cad,
            "nb_adapt": nad,
            "cy_a": ca,
            "nb_a": na,
            "cy_timed": region(root / f"round70/cycles/perfume_glass_{s}.f32"),
            "nb_timed": region(root / f"round77/perfume_glass/mat_{s}/linear.f32"),
        }
    save(d / "reconstruction.csv", recon)
    yy, xx = np.indices(ids[0].shape)
    roi = (yy >= 260) & (yy < 406) & (xx >= 24) & (xx < 240)
    # Label with the frozen seed-233 Cycles primary object index. A mixed
    # subpixel footprint can still contain contributions from both surfaces.
    masks = {
        "bottom": roi,
        "glass": roi & (ids[0] == 1),
        "table": roi & (ids[0] == 5),
        "strip": (yy >= 19) & (yy < 133) & (xx >= 46) & (xx < 254),
    }
    assert masks["glass"].sum() + masks["table"].sum() == roi.sum()
    avg = {k: np.mean([f[k] for f in full.values()], axis=0) for k in full[233]}
    rows = []
    routes = []
    for seed, fs in [*full.items(), ("mean", avg)]:
        for label, m in masks.items():

            def mean(k, fs=fs, m=m):
                return np.mean(fs[k][m])

            routes.append(
                dict(
                    seed=seed,
                    region=label,
                    pixels=m.sum(),
                    **{k: mean(k) for k in fs},
                    table_glass_pct=100 * mean("first_t") / mean("neo"),
                )
            )
            for case, nb, cyc in [
                ("raw512", "neo", "cy"),
                ("reflect", "nr", "cr"),
                ("transmit", "nt", "ct"),
                ("raw128adaptive", "nb_adapt", "cy_adapt"),
                ("timed", "nb_timed", "cy_timed"),
                ("neo_vs_raw", "nb_timed", "cy"),
                ("cy_vs_raw", "cy_timed", "cy"),
                ("guides", "nb_a", "cy_a"),
            ]:
                x, y = fs[nb][m], fs[cyc][m]
                rows.append(
                    {
                        "seed": seed,
                        "region": label,
                        "mode": case,
                        "neo": x.mean(),
                        "reference": y.mean(),
                        "bias": 100 * (x.mean() / y.mean() - 1),
                        "linear": 100 * rms(x - y) / rms(y),
                        "squared": float(np.sum((x - y) ** 2)),
                    }
                )
    save(d / "regions.csv", rows)
    save(d / "paths.csv", routes)

    def lookup(region, mode):
        return next(
            r
            for r in rows
            if r["region"] == region and r["mode"] == mode and r["seed"] == "mean"
        )

    for name, region in masks.items():
        vals = [lookup(name, x) for x in ["raw512", "raw128adaptive", "timed"]]
        print(
            name,
            region.sum(),
            *[f"{v['bias']:.4f}/{v['linear']:.4f}" for v in vals],
            "final %",
            round(100 * vals[-1]["squared"] / lookup("bottom", "timed")["squared"], 2),
        )
    board, _, txt = canvas(1650, 1096)
    txt(36, 52, "香水    /    先看未滤波的光路，再看成片", 39, FG, True)
    txt(1610, 52, "三颗种子的均值    ·    同一局部", 24, MINT, False, "rm")
    # Shared white per row. All differences computed before the display transform.
    for i, (title, arr) in enumerate(
        [
            ("Cycles 反射", avg["cr"]),
            ("Neo 反射", avg["nr"]),
            ("Cycles 透射", avg["ct"]),
            ("Neo 透射", avg["nt"]),
            ("原始绝对差 × 8", np.abs(avg["cy"] - avg["neo"]) * 8),
            ("成片绝对差 × 8", np.abs(avg["cy_timed"] - avg["nb_timed"]) * 8),
        ]
    ):
        x = 36 + i * 264
        txt(x, 123, title, 23, FG, True)
        board.paste(tile(arr / 10, 248, 403), (x, 155))
    txt(36, 600, "瓶底框    /    亮部包含瓶身直视与台面反射，分开统计", 28, FG, True)
    for i, (title, arr) in enumerate(
        [
            ("Cycles 原始", avg["cy"]),
            ("Neo 原始", avg["neo"]),
            ("Cycles 成片", avg["cy_timed"]),
            ("Neo 成片", avg["nb_timed"]),
        ]
    ):
        x = 36 + i * 396
        txt(x, 660, title, 22, MINT)
        board.paste(tile(arr[260:406, 24:240] / 10, 378, 255), (x, 687))
    for i, (name, label) in enumerate(
        [("bottom", "整个框"), ("glass", "瓶身"), ("table", "台面")]
    ):
        a = lookup(name, "raw512")
        b = lookup(name, "timed")
        txt(
            36 + i * 524,
            994,
            f"{label}    原始 {a['linear']:.2f}%    成片 {b['linear']:.2f}%",
            24,
            FG,
            True,
        )
    txt(
        36,
        1053,
        "线性 NRMSE。原始为 CPU 固定 512 spp。成片为第 70、77 轮 Metal 自适应 128 spp 上限。图示统一曝光与色调映射。",
        22,
        SOFT,
    )
    board.save(d / "compare.png")


if __name__ == "__main__":
    stats(Path(sys.argv[1]).resolve())
