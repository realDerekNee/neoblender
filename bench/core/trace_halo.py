"""Replay opaque prefix classification on a fixed CPU tape. No GPU or reference input during sampling."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from product_linear import image
from trace_allocate import pilot, run_single
from trace_closeup import stat
from trace_prefix import FOLDER, H, W, collect, filter_frame, read

SEEDS = (18427, 3041, 44119)
POINT = (170, 566)
PATCH = np.s_[166:172, 564:569]
LENS = np.s_[71:247, 488:664]


def detail(im, ref):
    out = {}
    for name, cut in [("frame", np.s_[:, :]), ("lens", LENS), ("spot", PATCH)]:
        out[name + "_mean"], out[name + "_err"] = stat(im[cut], ref[cut])
    out["point"] = im[POINT].mean()
    out["reference"] = ref[POINT].mean()
    return out


def boundary(z, v, r):
    _, _, a, n = z.transpose(1, 0, 2)
    use = np.flatnonzero(v[0] & (v[3] > 0.0045) & (v[2] < 4) & (v[3] < 1))
    x, y = use % W, use // W
    changes = np.zeros(len(n), np.int16)
    for dy in (-r, 0, r):
        for dx in (-r, 0, r):
            if not (dx or dy):
                continue
            j = np.clip(x + dx, 0, W - 1) + np.clip(y + dy, 0, H - 1) * W
            near = use - 1
            fail = (abs(n[j] - n[near]) > 0.045).any(-1) | (
                abs(a[j] - a[near]) > 0.02 + 0.03 * np.maximum(abs(a[j]), abs(a[near]))
            ).any(-1)
            changes[use] += fail
    return changes


def test(root, seed):
    if not (FOLDER / f"s{seed}/prefix128").exists():
        collect(seed)
    t = read(seed)
    d = root / "round106"
    d.mkdir(exist_ok=True)
    ref = image(root / f"round105/cycles/phone_dark_{seed}.f32", W, H).astype(float)
    z = t[1][1]
    v = pilot(z)
    r8, r16 = [boundary(z, v, r) for r in [8, 16]]
    print(
        seed, "changes at diagnostic", r8[170 * W + 566], r16[170 * W + 566], flush=True
    )
    rows = []
    for name, mask, dim, edge in [
        ("previous", r8 > 9, 0.0045, 0.09),
        ("wide", r8 > 0, 0.0045, 0.09),
        ("crowded", r16 >= 3, 0.0045, 0.09),
        ("near", (r16 >= 3) | (r8 >= 2), 0.0045, 0.09),
        ("floor", (r16 >= 3) | (r8 >= 2), 0.007, 0.09),
        ("dim", (r16 >= 3) | (r8 >= 2), 0.012, 0.09),
        ("far", r16 > 0, 0.0045, 0.09),
        ("precise", (r16 >= 3) | (r8 >= 2), 0.0045, 0.08),
    ]:
        vote = [v[0] & ~mask, *v[1:]]
        f, counts, work = run_single(t, vote, 128, dim, 0.14, edge, "flat4")
        with TemporaryDirectory(dir=FOLDER) as td:
            out, width = filter_frame(Path(td), f)
        assert out is not None
        loc = 170 * W + 566
        row = {
            "seed": seed,
            "mode": name,
            "width": width,
            "avg": counts.mean(),
            "obs": counts[loc],
            "raw": f[0, loc].mean(),
            "work": " ".join(map(str, work)),
            **detail(out, ref),
        }
        rows.append(row)
        np.savez_compressed(
            d / f"{name}-{seed}.npz",
            counts=counts.reshape(H, W)[LENS],
            den=out[LENS].astype("f4"),
            raw=f[0].reshape(H, W, 3)[LENS],
        )
        print(
            name,
            width,
            counts[loc],
            *(
                round(row[k], 4)
                for k in ("avg", "frame_err", "lens_err", "point", "spot_mean")
            ),
            flush=True,
        )
        save(d / f"test-{seed}.csv", rows)
    if seed == 18427:
        pref = []
        for stop, (ix, b) in t.items():
            ids = np.flatnonzero(ix == 170 * W + 566)
            if len(ids):
                val = b[ids[0]] / stop
                pref.append(
                    {
                        "count": stop,
                        "mean": val[0].mean(),
                        "normal_y": val[3, 1],
                        "albedo": val[2].mean(),
                    }
                )
        save(d / "point.csv", pref)


if __name__ == "__main__":
    for s in SEEDS:
        test(Path(sys.argv[1]), s)
