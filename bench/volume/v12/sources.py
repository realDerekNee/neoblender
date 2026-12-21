"""Light groups without removing or resampling emitters.
Verify summed light groups and the identity of the rerendered beauty.
A positive difference is a brighter Neo contribution."""

from run12 import *
from intervals import load, save, PARTS, welch, contrast, share
from routes import out, native, matrix, paired, cycles
from measure import body
import numpy as np, re, csv

names = ["Key", "Spot", "Area", "Sum"]


def neo_logs(files, key, reg):
    lamp = re.findall(r'light_(?:area|spot)\("([ps]\d+)"', scene(36).read_text())
    assert lamp == [f"p{i}" for i in range(108, 114)] + ["s114", "s115", "p116"]
    rows = []
    for f in sorted(files):
        seed = int(f.name.split(".")[0].split("-")[1])
        z = np.zeros((2, 4))
        with f.open() as handle:
            for a in csv.DictReader(handle):
                if a["event"] == "world":
                    assert float(a["R"]) == 0
                    continue
                index = int(a["light"])
                assert 0 <= index < 9
                choice = lamp[index]
                idx = 0 if choice == "p108" else (1 if choice.startswith("s") else 2)
                z[0, idx] += float(a["R"])
                z[1, idx] += float(a["uncapped_R"])
        z[:, 3] = z[:, :3].sum(1)
        for state, m in zip(["on", "replay"], z):
            rows.append(
                dict(
                    region=reg, mode=key, clamp=state, seed=seed, **dict(zip(names, m))
                )
            )
    return rows


def cams(files, key, reg):
    rows = []
    checks = []
    for f in sorted(files):
        seed = int(f.stem.split("-")[-1])
        with np.load(f) as g:
            channels = g["data"]
            group = {
                v.split(".")[1]: channels[..., i].astype(float)
                for i, v in enumerate(g["names"])
                if v.endswith(".R")
            }

        def access(key):
            p = group[key]
            return p if reg == "body" else p[10:22, 10:22]

        m = [access(next(k for k in group if k.endswith(n))) for n in names[:3]]
        m.append(access("Combined"))
        err = np.abs(sum(m[:3]) - m[3])
        assert np.mean(err) < 2e-5, (f, np.mean(err), list(group))
        prior = refs / ("fresh-" if reg == "tiny" else "wide-")
        diff = None
        if key == "on":
            with np.load(prior.with_name(prior.name + str(seed) + ".npz")) as b:
                c = b["data"][
                    ...,
                    next(
                        i for i, v in enumerate(b["names"]) if v.endswith(".Combined.R")
                    ),
                ]
                diff = np.max(np.abs(group["Combined"] - c))
        rows.append(
            dict(
                region=reg,
                mode="cycles",
                clamp=key,
                seed=seed,
                **dict(zip(names, [np.mean(t) for t in m])),
            )
        )
        checks.append(
            dict(
                region=reg,
                seed=seed,
                clamp=key,
                mean_residual=np.mean(err),
                max_residual=np.max(err),
                repeat_max=diff,
            )
        )
    return rows, checks


def groups():
    rows = []
    checks = []
    stats = []
    effects = []
    for reg, human, muted, n in [
        ("tiny", "groups", "unlimited", 32),
        ("body", "widegroups", "bodyfree", 6),
    ]:
        for state, label in [("on", human), ("off", muted)]:
            files = list(refs.glob(label + "-*.npz"))
            if len(files) != n:
                continue
            a, b = cams(files, state, reg)
            rows += a
            checks += b

        def gather(key, state):
            return np.array(
                [
                    [v[k] for k in names]
                    for v in rows
                    if (v["region"], v["clamp"], v["mode"]) == (reg, state, key)
                ]
            )

        m0, m1 = gather("cycles", "on"), gather("cycles", "off")
        if reg == "tiny":
            sources = {
                "stock": ["amounts"],
                "actual-off": ["uncapped"],
                "all-surfaces": ["cov1"],
                "shared-pdf": ["cov3"],
                "isolated": ["isolated"],
                "marginal": ["marginal"],
                "shared": ["shared"],
            }
        else:
            sources = {
                k: [p + str(i) for i in range(3)]
                for k, p in [
                    ("stock", "wide"),
                    ("isolated", "newwide"),
                    ("marginal", "marginalwide"),
                    ("shared", "sharedwide"),
                ]
            }
        for key, ds in sources.items():
            files = [f for d in ds for f in (root / d).glob("n-*.events.csv")]
            if len(files) != (32 if reg == "tiny" else 3):
                continue
            rows += neo_logs(files, key, reg)
            a = gather(key, "on")
            u = gather(key, "replay")
            if key == "stock":
                base = a
            tag = reg + "_" + key
            b = m1 if key == "actual-off" else m0
            if len(b):
                stats += contrast(a, b, tag, names)
            if key != "stock":
                effects += paired(a - base, tag, names)
            if key == "stock" and len(m0) and len(m1):
                stats += contrast(u, m1, reg + "_off-replay", names)
                stats += contrast(u - a, m1 - m0, reg + "_extra-clipped", names)
    for label, data in [
        ("seeds", rows),
        ("check", checks),
        ("ci", stats),
        ("paired", effects),
    ]:
        if data:
            save(out / ("groups-" + label + ".csv"), data)


def compare_arms(model="isolated"):
    prefix = "newwide" if model == "isolated" else model + "wide"
    r = []
    e = []
    c = []
    h = []
    q = []
    for reg, total, tag, n in [("tiny", 32, "fresh", 32), ("body", 3, "wide", 6)]:
        srcs = [model] if reg == "tiny" else [prefix + str(i) for i in range(3)]
        a = []
        for d in srcs:
            a += native(
                root / d, model, (12, 12) if reg == "tiny" else (body[3], body[2])
            )[0]
        if len(a) != 4 * total:
            continue
        old = load(out / (tag + "-seeds.csv"))
        b = matrix(old, "stock" if reg == "tiny" else "cpu")
        v = matrix(a, model)
        ref = matrix(old, "cycles")
        assert len(b) == len(v) == total and len(ref) == n
        c += contrast(v, ref, reg)
        e += paired(v - b, reg)
        h.append(share(v, ref, reg))
        for channel in "RGB":
            for m in ["stock" if reg == "tiny" else "cpu", model]:
                q += contrast(
                    matrix(old if m != model else a, m, channel),
                    matrix(old, "cycles", channel),
                    reg + "_" + m + "_" + channel,
                )
        r += [dict(region=reg, **z) for z in a]
    for label, rows in [
        ("seeds", r),
        ("paired", e),
        ("ci", c),
        ("share", h),
        ("rgb", q),
    ]:
        if rows:
            save(out / (model + "-" + label + ".csv"), rows)


if __name__ == "__main__":
    compare_arms()
    compare_arms("marginal")
    compare_arms("shared")
    groups()
