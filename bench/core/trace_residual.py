"""Replay the fixed second diffusion step on archived films without a renderer."""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_adaptive as ta
import trace_cycles as tc
import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, tile
from trace_breakdown import SAFE
from trace_edges import ROI, grad
from trace_schedule import FILTERS, MODES

SCENE = SAFE[1]


def exchange(src):
    # All pairs use the original image, never an already filtered neighbour.
    intensity = np.maximum(src.sum(axis=-1), 0)
    out = src.copy()
    for dim in (0, 1):
        u = intensity.swapaxes(0, dim)
        total = u[1:] + u[:-1]
        delta = np.divide(
            u[1:] - u[:-1], total, out=np.zeros_like(total), where=total > 0
        )
        ratio = delta * delta
        w = np.square((1 - ratio) / (1 + 16 * ratio)) * 0.125
        w[total <= 0] = 0
        c = src.swapaxes(0, dim)
        f = (c[1:] - c[:-1]) * w[..., None]
        dest = out.swapaxes(0, dim)
        dest[:-1] += f
        dest[1:] -= f
    return out


def validate():
    rng = np.random.default_rng(433)
    for size in [(1, 1), (1, 23), (27, 1), (63, 63), (98, 73)]:
        x = rng.random((*size, 3), dtype="f") * 60
        x[::2, ::3, :] = 0
        y = exchange(x)
        assert np.isfinite(y).all() and (y >= 0).all() and (y[::2, ::3, :] == 0).all()
        assert np.allclose(
            np.sum(x, (0, 1), dtype=float), np.sum(y, (0, 1), dtype=float), rtol=1e-6
        )
        assert np.array_equal(exchange(np.ones_like(x)), np.ones_like(x))


def inside(x, j):
    _, _, a, b, w, h, scale = ROI[j]
    return x[b : b + h, a : a + w] / scale


def replay(root, a, holdout):
    validate()
    d = root / "round82"
    cy = root / "round70/cycles"
    ref = ta.config(root)
    tc.verify(cy, ref)
    plan = [("77", a, "standard") for a in ("old", "mat")]
    plan.extend(("81", m, t) for m in MODES for t in FILTERS)
    receipts = {
        (r["mode"], int(r["seed"])): r["neo_sha256"]
        for r in read(root / "round77/seed.csv")
        if r["scene"] == SCENE
    }
    cpu = {
        (r["mode"], r["filter"], int(r["seed"])): r["output"]
        for r in read(root / "round81/seed.csv")
        if r["scene"] == SCENE
    }
    ids = pm.seeds if holdout else pm.seeds[:2]
    rows, summary = [], []
    panel, _, txt = canvas(1800, 1144)
    txt(36, 48, "香水局部    /    再做一次保边滤波", 36, FG, True)
    txt(
        1760, 48, "第 77 轮特化输出    ·    离线试验    ·    365", 21, SOFT, False, "rm"
    )
    for i, t in enumerate(
        ["Cycles", "现有方案", "二次滤波", "现有误差", "二次滤波误差"]
    ):
        txt(36 + i * 352, 123, t, 23, SOFT)
    for batch, mode, arm in plan:
        outs, originals, refs = {}, {}, {}
        details = []
        for z in ids:
            k = f"{SCENE}_{z}"
            if batch == "77":
                f = root / f"round77/{SCENE}/{mode}_{z}/linear.f32"
                assert pm.digest(f) == receipts[mode, z]
            else:
                f = root / f"round81/cpu/{k}/{mode}/{arm}.f32"
                assert pm.digest(f) == cpu[mode, arm, z]
            raw = image(f, 1280, 720)
            base = originals[k] = raw.astype(float)
            post = outs[k] = exchange(raw).astype(float)
            y = refs[k] = image(cy / (k + ".f32"), 1280, 720).astype(float)
            drift = 100 * np.max(np.abs(post.sum((0, 1)) / base.sum((0, 1)) - 1))
            e = a.nrmse(post, y)
            b = a.meanerr(post, y)
            g = 100 * grad(post) / grad(y)
            pb = a.nrmse(inside(base, 3), inside(y, 3))
            pp = a.nrmse(inside(post, 3), inside(y, 3))
            details.append(
                {
                    "round": batch,
                    "mode": mode,
                    "filter": arm,
                    "seed": z,
                    "before": a.nrmse(base, y),
                    "after": e,
                    "bias": b,
                    "gradient_before": 100 * grad(base) / grad(y),
                    "gradient_after": g,
                    "strip_before": a.nrmse(inside(base, 2), inside(y, 2)),
                    "strip_after": a.nrmse(inside(post, 2), inside(y, 2)),
                    "reflection_before": pb,
                    "reflection_after": pp,
                    "drift": drift,
                    "bounds": e <= 6 and abs(b) <= 2,
                    "extra": 97 <= g <= 103 and pp <= pb and drift <= 0.001,
                }
            )
            if z == pm.seeds[-1] and mode == "mat":
                for q, (j, label) in enumerate([(2, "亮条"), (3, "瓶底倒影")]):
                    top = 175 + 440 * q
                    txt(36, top, label, 22, FG, True)
                    for i, img in enumerate(
                        [y, base, post, abs(base - y) * 8, abs(post - y) * 8]
                    ):
                        p = inside(img, j)
                        panel.paste(
                            tile(p, 324, round(324 * p.shape[0] / p.shape[1])),
                            (36 + 352 * i, top + 36),
                        )
                    for i, v in enumerate([base, post]):
                        txt(
                            36 + (3 + i) * 352,
                            top + 306,
                            f"局部误差  {a.nrmse(inside(v, j), inside(y, j)):.3f}%",
                            21,
                            SOFT,
                        )
                txt(
                    36,
                    981,
                    f"全图误差   {a.nrmse(base, y):.3f}%  →  {e:.3f}%       梯度范数对参考   {100 * grad(base) / grad(y):.2f}%  →  {g:.2f}%",
                    24,
                    MINT if details[-1]["extra"] else GOLD,
                )
                txt(
                    36,
                    1068,
                    "误差图为线性绝对差放大 8 倍。相同区域统一曝光。未重新计时。",
                    22,
                    SOFT,
                )
        rows.extend(details)
        pair = a.compare_pair("physics", SCENE, ref["cases"], outs, refs, outs, refs)
        before = a.compare_pair(
            "physics", SCENE, ref["cases"], originals, refs, originals, refs
        )
        passed = (
            all(r["bounds"] and r["extra"] for r in details)
            and pair["passed"]
            and pair["spatial_passed"]
        )
        summary.append(
            {
                "round": batch,
                "mode": mode,
                "filter": arm,
                "pair_before": before["nrmse_pct"],
                "pair_after": pair["nrmse_pct"],
                "max_before": max(r["before"] for r in details),
                "max_after": max(r["after"] for r in details),
                "min_grad": min(r["gradient_after"] for r in details),
                "max_grad": max(r["gradient_after"] for r in details),
                "in_bounds": sum(bool(r["bounds"]) for r in details),
                "extra": sum(bool(r["extra"]) for r in details),
                "passed": passed,
                "new_metal_ms": None,
                "speedup": None,
            }
        )
    if holdout:
        save(d / "seed.csv", rows)
        save(d / "speed.csv", summary)
        panel.save(d / "compare.png")
    else:
        save(d / "development.csv", summary)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(tm.timed.AUDIT))
    import accept as a

    assert sys.argv[2] in ("first", "all")
    replay(root, a, sys.argv[2] == "all")
