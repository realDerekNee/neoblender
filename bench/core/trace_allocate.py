"""R100. Re-evaluate opaque first-check and adaptive schedules on recorded prefixes."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import product_metal as pm
from paired_pacing import save
from product_linear import image
from trace_closeup import stat
from trace_prefix import FOLDER, H, W, filter_frame, read

SC = "phone_dark"
SZ = W * H


def pilot(v):
    assert len(v) == SZ
    c, _, a, n = v.reshape(H, W, 4, 3).transpose(2, 0, 1, 3)
    sl = np.s_[3:-3, 3:-3]
    ref = np.s_[3:-3, 2:-4]

    def field(x=False):
        return np.full((H, W), x)

    flat = field()
    close = field()
    flat[sl] = True
    close[sl] = True
    mx = field(np.float32(0.0))
    avg = mx.copy()
    for r in (1, 3):
        for dy in (-r, 0, r):
            for dx in (-r, 0, r):
                if dx == dy == 0:
                    continue
                j = np.s_[3 + dy : H - 3 + dy, 3 + dx : W - 3 + dx]
                u = c[j]
                v = u.max(-1)
                avg[sl] += v / 16
                mx[sl] = np.maximum(mx[sl], v)
                flat[sl] &= (
                    np.abs(a[j] - a[ref])
                    <= 0.02 + 0.03 * np.maximum(abs(a[j]), abs(a[ref]))
                ).all(-1) & (abs(n[j] - n[ref]) <= 0.045).all(-1)
                close[sl] &= (
                    abs(u - c[ref]) <= 0.001 + 0.05 * np.maximum(abs(u), abs(c[ref]))
                ).all(-1)
    return [x.ravel() for x in (flat, close, mx, avg)]


def spread(m):
    x = m.reshape(H, W)
    y = x.copy()
    y[1:] |= x[:-1]
    y[:-1] |= x[1:]
    out = y.copy()
    out[:, 1:] |= y[:, :-1]
    out[:, :-1] |= y[:, 1:]
    return out.ravel()


def run_single(tape, vote, cap, dim, th, edge, mode, pair=None):
    flat, close, mx, avg = vote
    safe = flat & (avg < 1.0) & (mx < 4.0)
    active = np.ones(SZ, bool)
    film = np.zeros((SZ, 3, 3), np.float32)
    used = np.ones(SZ, np.uint16)
    work = []
    for k, (i, v) in tape.items():
        assert np.count_nonzero(active) == np.count_nonzero(active[i])
        if k == 1:
            film[:] = v[:, [0, 2, 3]]
            active = ~(flat & (close | ((mx < dim * 6) & (avg < dim))))
            if mode.startswith("pair"):
                paired = active & safe
                if mode == "pairdark":
                    paired &= avg < 0.05
                film[paired] = pair.transpose(1, 0, 2)[paired]
                used[paired] = 2
                active &= ~paired
        else:
            keep = active[i]
            idx = i[keep]
            v = v[keep]
            used[idx] = k
            film[idx] = v[:, [0, 2, 3]] / k
            if k == cap:
                break
            c = v[:, 0]
            err = (
                abs(c - 2 * v[:, 1]).sum(-1)
                / k
                / (1.0e-4 + np.sqrt(np.maximum(c.sum(-1) / k, 0)))
            )
            hi = c.max(-1) / k
            w = np.clip((hi - 0.35) / 0.85, 0, 1)
            threshold = th + (edge - th) * w
            if mode.startswith(("flat", "axis", "narrow", "late", "thin")):
                threshold = np.where(safe[idx], th, edge)
            if mode.startswith("blend"):
                threshold = np.where(flat[idx], th, threshold)
            cont = np.zeros(SZ, bool)
            cont[idx] = err >= threshold * 5
            prop = spread(cont) & active
            if mode == "cross" and k >= 16:
                prop &= cont | ((film[:, 0].max(-1) > 0.25) | ~flat)
            if mode == "direct" and k >= 16:
                prop &= cont | (film[:, 0].max(-1) > 0.4)
            if mode == "early" and k >= 8:
                prop &= cont | ~flat
            if mode.startswith(("flat", "blend")) and k >= int(mode.strip("flatbend")):
                prop &= ~safe
            if mode.startswith(("axis", "narrow", "late", "thin")):
                if mode != "late" or k >= 16:
                    arr = cont.reshape(H, W)
                    b = arr.copy()
                    b[1:] |= arr[:-1]
                    b[:-1] |= arr[1:]
                    b[:, 1:] |= arr[:, :-1]
                    b[:, :-1] |= arr[:, 1:]
                    if mode == "thin" and k >= 32:
                        b = arr
                    prop &= b.ravel()
                prop &= ~flat
                if mode == "narrow" and k >= 64:
                    prop &= cont
            active = prop
        work.append(int(active.sum()))
    return film.transpose(1, 0, 2), used, work


OPTIONS = [
    ("base", 96, 0.0, 0.09, 0.09, "all"),
    ("quiet", 96, 0.009, 0.09, 0.09, "all"),
    ("wide", 96, 0.018, 0.09, 0.09, "all"),
    ("boost", 128, 0.012, 0.14, 0.07, "all"),
    ("peak", 128, 0.012, 0.19, 0.055, "all"),
    ("zones", 128, 0.012, 0.20, 0.065, "cross"),
    ("single", 128, 0.012, 0.17, 0.065, "direct"),
    ("early", 128, 0.012, 0.17, 0.065, "early"),
    ("fair", 112, 0.009, 0.14, 0.07, "cross"),
    ("tight", 128, 0.009, 0.105, 0.07, "cross"),
]


def run(root, options=OPTIONS, out="pilot.csv"):
    d = root / "round100"
    d.mkdir(exist_ok=True)
    rows = []
    for s in pm.seeds:
        tape = read(s)
        pair = (
            np.load(FOLDER / f"s{s}/pair.npz")["pair"]
            if any(x[-1].startswith("pair") for x in options)
            else None
        )
        vote = pilot(tape[1][1])
        ref = image(root / f"round70/cycles/{SC}_{s}.f32", W, H).astype(float)
        sky = np.abs(tape[1][1][:, 3]).sum(-1) == 0
        floor = tape[1][1][:, 3, 2] > 0.999
        back = tape[1][1][:, 3, 1] < -0.999
        with TemporaryDirectory(dir=pm.work) as temp:
            for key, cap, dim, th, edge, mode in options:
                film, used, work = run_single(
                    tape, vote, cap, dim, th, edge, mode, pair
                )
                x, width = filter_frame(Path(temp), film)
                bias, lin = stat(x, ref) if x is not None else (999.0, 999.0)
                row = {
                    "key": key,
                    "seed": s,
                    "cap": cap,
                    "dim": dim,
                    "body": th,
                    "rim": edge,
                    "dilation": mode,
                    "spp": used.mean(),
                    "sky": used[sky].mean(),
                    "floor": used[floor].mean(),
                    "back": used[back].mean(),
                    "edge": used[~(sky | floor | back)].mean(),
                    "bias": bias,
                    "linear": lin,
                    "width": width,
                    "active": " ".join(map(str, work)),
                }
                rows.append(row)
                save(d / out, rows)
                print(
                    key,
                    s,
                    round(used.mean(), 3),
                    width,
                    round(bias, 3),
                    round(lin, 3),
                    flush=True,
                )


def screen(root):
    shortlist = [
        (f"{mode}e{int(edge * 1000)}c{cap}", cap, 0.0045, 0.14, edge, mode)
        for mode in ["flat4", "flat8"]
        for cap, edge in [
            (128, 0.08),
            (128, 0.07),
            (128, 0.09),
            (112, 0.07),
            (112, 0.085),
            (96, 0.07),
        ]
    ]
    run(root, shortlist, "safe.csv")
    run(
        root,
        [
            (f"{mode}e{int(edge * 1000)}c{cap}", cap, 0.0045, edge, edge, mode)
            for mode in ["pair", "pairdark"]
            for cap, edge in [
                (128, 0.08),
                (128, 0.07),
                (128, 0.055),
                (112, 0.065),
                (96, 0.07),
            ]
        ],
        "two.csv",
    )


if __name__ == "__main__":
    if "--variants" in sys.argv:
        screen(Path(sys.argv[1]))
    else:
        run(Path(sys.argv[1]))
