"""Portable checks only. No Blender, scene files, renderer or GPU required.
Use Python 3.11+, numpy, scipy and Pillow. No files are overwritten."""

from pathlib import Path
import csv, sys, hashlib, json, gzip
import numpy as np
from PIL import Image
from intervals import load, PARTS, welch, share

root = Path(
    sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
)
proof = root / "proof"


def rows(key):
    return load(proof / (key + ".csv"))


def check(a, b, eps=1e-9):
    assert abs(float(a) - float(b)) < eps, (a, b)


def stats(target, a, b, eps=1.0e-9):
    for k, v in welch(a, b).items():
        if k in ("se", "lo", "hi", "delta"):
            check(target[k], v, eps)
    check(target["A"], np.mean(a), eps)
    check(target["B"], np.mean(b), eps)


def matrix(data, arm):
    by = {(int(z["seed"]), z["branch"]): float(z["R"]) for z in data if z["arm"] == arm}
    ordered = sorted(set(k[0] for k in by))
    assert len(by) == len(ordered) * 4
    return np.array([[by[s, p] for p in PARTS] for s in ordered])


def verify_ci(key, a, b):
    d = rows(key + "-seeds")
    v = matrix(d, a)
    w = matrix(d, b)
    target = rows(key + "-ci")
    for part, aa, bb in zip(PARTS, v.T, w.T):
        row = next(z for z in target if z["component"] == part)
        stats(row, aa, bb)
        if part in ("all", "transmission"):
            print(key, part, len(aa), len(bb), row["delta"], row["lo"], row["hi"])
    return v, w


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def manifests():
    f = root / "SHA256SUMS"
    if f.exists():
        manifest = f.read_text().splitlines()
        for line in manifest:
            h, p = line.split("  ", 1)
            assert checksum(root / p) == h, p
        print("SHA-256", len(manifest))


def optics():
    obj = json.loads(gzip.decompress((proof / "settings.json.gz").read_bytes()))
    for k in ("cycles", "objects", "materials"):
        assert obj["36"][k] == obj["legacy"][k]
    assert obj["16"]["cycles"] == obj["36"]["cycles"]
    assert obj["36"]["sampling"]["samples"] == 256
    assert not obj["36"]["sampling"]["use_denoising"]
    assert not obj["36"]["sampling"]["use_adaptive_sampling"]
    for label, arms in [("fresh", ["stock", "cycles"]), ("wide", ["cpu", "cycles"])]:
        a, b = verify_ci(label, *arms)
        if label == "fresh":
            z = share(a, b, "stock")
            for k in ["ratio", "low", "high"]:
                check(z[k], rows("fresh-share")[0][k])
            print("Fieller", z["ratio"], z["low"], z["high"])
        src = sorted((root / "references").glob(label + "-*.npz"))
        assert len(src) == len(b)
        for file, v in zip(src, b):
            with np.load(file, allow_pickle=False) as npz:
                rgb = npz["data"].astype(float)
                if label == "fresh":
                    rgb = rgb[10:22, 10:22]
                channels = {
                    n.split(".")[1]: rgb[..., i]
                    for i, n in enumerate(npz["names"])
                    if n.endswith(".R")
                }

                def light(k):
                    return np.mean(
                        (channels[k + " Direct"] + channels[k + " Indirect"])
                        * channels.get(k + " Color", 1.0)
                    )

                measured = np.array(
                    [
                        light("Volume") + light("Diffuse"),
                        light("Glossy"),
                        light("Transmission"),
                        np.mean(channels["Combined"]),
                    ]
                )
                assert np.allclose(measured, v, atol=1e-8, rtol=0), file
    for r in rows("mask-ci"):
        groups = [
            [
                float(z[r["component"]])
                for z in rows("mask-seeds")
                if z["engine"] == eng and z["mask"] == r["experiment"]
            ]
            for eng in ("neo", "cycles")
        ]
        stats(r, *groups)
    for r in rows("control-ci"):
        tag = r["experiment"]
        b = PARTS.index(r["component"])
        data = rows("control-seeds")
        stats(r, matrix(data, "neo-" + tag)[:, b], matrix(data, "cy-" + tag)[:, b])
    for r in rows("endpoint-ci"):
        if (
            r["region"] == "tiny"
            and r["event"] == "surface"
            and r["when"] == "post-scatter"
            and r["branch"] == "all"
        ):
            print("after scatter surface", r["R"], r["clamp_loss"])
    if (proof / "limits-ci.csv").exists():
        for r in rows("limits-ci"):
            sz, kind = r["experiment"].split("_", 1)

            def values(engine, side):
                return np.array(
                    [
                        float(z[r["component"]])
                        for z in rows("limits-seeds")
                        if (z["engine"], z["size"], z["key"]) == (engine, sz, side)
                    ]
                )

            def choose(engine):
                if kind == "capped":
                    return values(engine, "R")
                if kind == "extra":
                    return values(engine, "without_limits") - values(engine, "R")
                if kind == "replay" and sz == "tiny" and engine == "neo":
                    return values(engine, "replay")
                return values(engine, "without_limits")

            stats(r, choose("neo"), choose("cycles"), 2e-7)


def causal():
    with np.load(proof / "single.npz", allow_pickle=False) as samples:
        original = []
        fixed = []
        shared = []
        for z in rows("sheet"):
            a = float(z["alpha"])
            analytic = min(3 * a, 1.0) if int(z["cap"]) else 3 * a
            check(analytic, z["expected"])
            check(analytic, z["cycles"], 2e-5)
            name = "single-" + "-".join(
                z[k] for k in ("build", "device", "mode", "cap", "mirror", "alpha")
            )
            value = samples[name][6:18, 6:18].mean(dtype=float)
            check(value, z["neo"])
            if z["build"] == "shared":
                shared.append(abs(analytic - value))
            if z["build"] in ("amounts", "marginal"):
                (original if z["build"] == "amounts" else fixed).append(
                    abs(analytic - value)
                )
        assert (
            len(original) == len(fixed) == 36
            and max(original) > 0.45
            and max(fixed) < 1.0e-4
            and len(shared) == 36
            and max(shared) < 1.0e-4
        )
        print("analytical sheet", len(fixed), max(original), max(fixed))
    grouped = rows("groups-seeds")
    for row in rows("groups-ci"):
        tag, arm = row["experiment"].split("_", 1)

        def column(mode, state):
            v = {
                int(z["seed"]): float(z[row["component"]])
                for z in grouped
                if (z["mode"], z["region"], z["clamp"]) == (mode, tag, state)
            }
            assert len(v) == (32 if tag == "tiny" else (6 if mode == "cycles" else 3))
            return np.array([v[k] for k in sorted(v)])

        if arm == "extra-clipped":
            a = column("stock", "replay") - column("stock", "on")
            b = column("cycles", "off") - column("cycles", "on")
        elif arm == "off-replay":
            a, b = column("stock", "replay"), column("cycles", "off")
        else:
            a = column(arm, "on")
            b = column("cycles", "off" if arm == "actual-off" else "on")
        stats(row, a, b)
    if (proof / "selection-ci.csv").exists():
        v = rows("selection-seeds")
        for row in rows("selection-ci"):
            tag, arm = row["experiment"].split("_", 1)

            def extract(key, t):
                values = {
                    int(z["seed"]): float(z[row["component"]])
                    for z in v
                    if z["arm"] == key and z["tree"] == t
                }
                assert len(values) == 32
                return np.array([values[s] for s in sorted(values)])

            def effect(arm):
                if tag == "change":
                    return extract(arm, "flat") - extract(arm, "on")
                return extract(arm, tag)

            stats(row, effect(arm), effect("cycles"))
    for model in ("isolated", "marginal", "shared"):
        if not (proof / (model + "-ci.csv")).exists():
            continue
        v = rows(model + "-seeds")
        for row in rows(model + "-ci"):
            reg = row["experiment"]
            source = "fresh" if reg == "tiny" else "wide"
            k = PARTS.index(row["component"])
            q = matrix([z for z in v if z["region"] == reg], model)
            ref = matrix(rows(source + "-seeds"), "cycles")
            stats(row, q[:, k], ref[:, k])
        print("paired energy", model, len(v) // 4)
    lookup = {
        (z["frame"], z["region"], z["stage"], z["mode"], z["seed"]): z
        for z in rows("stage-seeds")
    }
    for name in ["candidate", "marginal-comparison", "shared-comparison"]:
        if not (proof / (name + ".csv")).exists():
            continue
        for row in rows(name):
            mode = "material" if name == "candidate" else name.split("-")[0]
            fields = tuple(row[k] for k in ("frame", "region", "stage"))

            def data(k):
                return {
                    q[-1]: float(z[row["metric"]])
                    for q, z in lookup.items()
                    if q[:4] == fields + (k,)
                }

            a, b = data("fixed"), data(mode)
            paired = sorted(set(a) & set(b))
            assert len(paired) == int(row["n"])
            check(row["base"], np.mean([a[s] for s in paired]))
            check(row["candidate"], np.mean([b[s] for s in paired]))
            m = welch([b[s] - a[s] for s in paired])
            for k in ("delta", "lo", "hi"):
                check(m[k], row[k])


def audit_pair(row, probe, data):
    # R8 accept.compare_pair: the per-case limit is for the mean only.
    profile, case = row["profile"], row["case"]
    off = "control" if profile == "product" else profile

    def samples(key, group):
        stem = f"{group}/{probe}" if key == "neo" else f"cycles/{group}"
        return np.stack(
            [data[f"{stem}/{case}_{seed}.f32"] for seed in (233, 9941)]
        ).astype(float)

    a, b = [samples(k, profile) for k in ("neo", "cycles")]
    x, y = a.mean(0), b.mean(0)
    check(x.mean(), row["neo"])
    check(y.mean(), row["cycles"])
    energy = 100 * (x.mean() / y.mean() - 1)
    check(energy, row["delta_pct"])
    spatial = 100 * np.sqrt(np.mean((x - y) ** 2) / np.mean(y**2))
    check(spatial, row["nrmse_pct"])
    clipped = []
    for key, pair in (("neo", a), ("cycles", b)):
        half = 50 * np.sqrt(np.mean((pair[0] - pair[1]) ** 2) / np.mean(y**2))
        check(half, row[key + "_half_error_pct"])
        fraction = 100 * (1 - pair.mean(0).sum() / samples(key, off).mean(0).sum())
        check(fraction, row[key + "_clip_pct"])
        clipped.append(fraction)
    gap = abs(clipped[0] - clipped[1])
    check(gap, row["clip_gap_pp"])
    limit = 5 if case in ("port2", "port60", "bounce") else 2
    check(limit, row["limit_pct"])
    assert (abs(energy) <= limit and gap <= 1) == (row["passed"] == "True")
    assert (spatial <= 6) == (row["spatial_passed"] == "True")


def controls():
    def img(p):
        with Image.open(p) as value:
            a = np.array(value.convert("RGB"))
            assert a.shape == (1080, 1920, 3)
            return a

    def error(x, y):
        return np.sqrt(np.square(x.astype("f8") - y).mean())

    if (proof / "cross.csv").exists():
        cases = rows("cross")
        assert len(cases) == len(
            set((r["scene"], r["build"], r["stage"]) for r in cases)
        )
        for r in cases:
            p = root / "cross"
            key, stage = r["scene"], r["stage"]
            src = p / f"{key}-{r['build']}-{stage}.png"
            gold = p / f"{key}-cycles-2048.png"
            assert checksum(src) == r["png"] and checksum(gold) == r["target"]
            a = img(src)
            b = img(p / f"{key}-amounts-{stage}.png")
            check(error(a, img(gold)), r["rmse"])
            check(error(a, b), r["vs_base_rmse"])
            assert (a != b).any(2).sum() == int(r["changed_pixels"])
            check(float(r["frame_R"]) - float(r["ref_R"]), r["dR"])
        print("cross-scene", len(cases))
    for name in ("marginal", "shared"):
        if not (proof / ("null-" + name + ".csv")).exists():
            continue
        neg = rows("null-" + name)
        keys = {(z["arm"], z["seed"], z["ext"]) for z in neg}
        assert len(keys) == len(neg) == 96
        for arm, n in (("uncapped", 32), ("opaque-alpha", 16)):
            seeds = {seed for k, seed, _ in keys if k == arm}
            assert len(seeds) == n
            for seed in seeds:
                for ext in ("aov", "glass.aov"):
                    assert (arm, seed, ext) in keys
        assert all(z["base"] == z["new"] and z["equal"] == "1" for z in neg)
        print("negative controls", name, len(neg))
    signatures = []
    data = {}
    if (proof / "audit").exists():
        with np.load(proof / "audit/films.npz", allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive}
        assert len(data) == 366
    for path in sorted((proof / "audit").glob("probe-*")):
        config = json.loads((path / "manifest.json").read_text())
        assert config["binary"] == path.name
        films = {}
        for line in (path / "film-hashes.txt").read_text().splitlines():
            digest, src = line.split()
            group, rev, filename = src.split("/")
            assert rev == path.name and len(digest) == 64
            assert (group, filename) not in films
            assert hashlib.sha256(data[src].tobytes()).hexdigest() == digest
            films[group, filename] = digest
        assert len(films) == 156
        signatures.append((config["fixture"], films))
        for row in load(path / "summary.csv"):
            tag = row["profile"]
            spatial = [z for z in load(path / "cycles.csv") if z["profile"] == tag]
            assert len(spatial) == 9 and len({z["case"] for z in spatial}) == 9
            assert sum(z["passed"] == "True" for z in spatial) == int(row["compared"])
            for z in spatial:
                audit_pair(z, path.name, data)
            assert sum(z["spatial_passed"] == "True" for z in spatial) == int(
                row["spatial"]
            )
            for part, field, expected in [
                ("checks", "common", 45),
                ("needle", "stress", 6),
            ]:
                c = [z for z in load(path / (part + ".csv")) if z["run"] == tag]
                assert len(c) == expected and sum(
                    z["passed"] == "True" for z in c
                ) == int(row[field])
            print(
                path.name,
                tag,
                row["common"],
                row["stress"],
                row["compared"],
                row["spatial"],
            )
    if signatures:
        assert len(signatures) == 2 and signatures[0] == signatures[1]
        print("unchanged audit films", len(signatures[0][1]))
    obs = rows("pixel-cases")
    for z in obs:
        if z["frame"] != "16" or z["region"] != "glint" or z["test"] != "stop":
            continue
        a, b = [
            img(root / f"images/f16-{z['seed']}-{mode}-{z['stage']}.png")[
                811:839, 1032:1128
            ].astype(int)
            for mode in ("adaptive", "no-prior")
        ]
        assert (a != b).any(2).sum() == int(z["different"]) and abs(a - b).max() == int(
            z["max_abs"]
        )


def film():
    def tile(path, x, y, w, h):
        with Image.open(root / path) as im:
            return np.asarray(im.convert("RGB").crop((x, y, x + w, y + h)))

    for z in rows("glints"):
        if z["threshold"] != "165":
            continue
        name = z["mode"]
        if name == "cycles-2048":
            path = "references/F16.png"
        elif name.startswith("r11-"):
            path = "references/" + name + ".png"
        else:
            path = f"images/f16-{z['seed']}-{name}-{z['stage']}.png"
        y = tile(path, 1032, 811, 96, 28) @ np.array([0.2126, 0.7152, 0.0722])
        active = y.max(0) >= 165
        d = np.diff(np.r_[0, active.astype(int), 0])
        begin = np.flatnonzero(d == 1)
        end = np.flatnonzero(d == -1)
        assert int(z["runs"]) == len(begin) and int(z["longest"]) == max(
            end - begin, default=0
        ), z
        assert int(z["lit"]) == active.sum()
    for r in rows("stage-means"):
        q = [
            float(z["R"])
            for z in rows("linear-reference")
            if z["frame"] == r["frame"] and z["region"] == r["region"]
        ]
        check(np.mean(q), r["cycles"])
        check(float(r["linear_R"]) - np.mean(q), r["dR"], 2e-6)
    plates = 0
    for path in [proof / "tiles.csv", *sorted(proof.glob("*-tiles.csv"))]:
        if not path.exists():
            continue
        for z in load(path):
            s, x, y, w, h, j, k = map(
                int, [z[c] for c in ("scale", "x", "y", "w", "h", "row", "column")]
            )
            a = tile(z["path"], x, y, w, h)
            b = tile(z["plate"], (k - 1) * w * s, (j - 1) * h * s, w * s, h * s)
            assert checksum(root / z["path"]) == z["sha256"]
            assert np.array_equal(a.repeat(s, axis=0).repeat(s, axis=1), b), z
            plates += 1
    print("verified tiles", plates)


if __name__ == "__main__":
    manifests()
    optics()
    causal()
    controls()
    film()
    print("OK")
