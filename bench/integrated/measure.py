"""Compute only against Cycles. Run each in a separate process (the suites have modules with identical names)."""

import csv
import json
import statistics as stats
import sys

from locked import REPORT, ROOT
from release_policy import require_fresh_guides
from stills import SCENES, digest, reference


def save(name, data):
    if not data:
        return
    with (folder / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def load(file):
    return json.loads(file.read_text())


def result(p, ref):
    from scene_profile import flag, from_file
    record = load(p)
    require_fresh_guides(record["flags"])
    if record["head"] != (folder / "revision.txt").read_text().strip():
        raise ValueError("mixed revision")
    if record["flags"] and (record["flags"].get("NB_PHYSICS_REFERENCE") != 0
            or record["flags"].get("NB_SCENE_TRANSPORT") != flag(from_file(folder, record['row']['scene']))):
        raise ValueError(f"mixed physical modes in {p}")
    row = record["row"]
    assert row["device"].lower() == "metal" and row["warm_ms"] > 0
    assert digest(row["png"]) == record["png_sha256"] and digest(ref) == record["ref_sha256"]
    return row


def require_control(rows, label, keys, lower=()):
    """Qualify only at the actual measured Cycles score, including the source gate."""
    ctrl = next((r for r in rows if r["trial"] == label), None)
    for row in rows:
        row["original_ok"] = row["ok"]
        misses = (
            [
                k
                for k in keys
                if not (float(row[k]) <= float(ctrl[k]) if k in lower else float(row[k]) >= float(ctrl[k]))
            ]
            if ctrl
            else ["no_control"]
        )
        row["vs_cycles_misses"] = ",".join(misses)
        row["ok"] = row["original_ok"] and not misses
    return rows


def product():
    sys.path.insert(0, str(ROOT / "bench/core"))
    from product_score import Ref, gate, rows_of

    data = []
    for s in SCENES:
        target = next(
            t
            for t in rows_of(REPORT / "core/round13/classic.csv")
            if t["scene"] == s and t["setting"] == "nb_auto" and int(t["spp"]) == 128
        )
        if not any((folder / "stills").glob(s + "-*/result.json")):
            continue
        refpath = reference(folder / "stills", s)
        ref = Ref(refpath)
        print(s, {k: target[k] for k in ("psnr", "ssim", "edge_db")})
        for path in sorted((folder / "stills").glob(s + "-*/result.json")):
            r = result(path, refpath)
            if path.parent.name == s + "-cycles":
                reference(folder / "stills", s, r)
            m = ref.measure(r["png"])
            ok = gate(m, target)
            print(path.parent.name, r["warm_ms"], m, ok, flush=True)
            data.append(
                dict(
                    scene=s,
                    trial=path.parent.name,
                    spp=r["spp"],
                    ms=r["warm_ms"],
                    trace=r.get("trace_ms"),
                    denoise=r.get("denoise_ms"),
                    **m,
                    ok=ok,
                )
            )
    for scene in SCENES:
        require_control(
            [r for r in data if r["scene"] == scene],
            scene + "-cycles",
            ("psnr", "ssim", "edge_db", "outliers"),
            ("outliers",),
        )
    save("products.csv", data)


def water():
    sys.path.insert(0, str(ROOT / "bench/caustics"))
    import os
    os.environ["INTEGRATED_WATER_REF"] = str(folder / "reference/water")
    from transport_score import load as pixels
    from transport_score import score

    target = next(
        x
        for x in csv.DictReader((REPORT / "caustics/transport/scores.csv").open())
        if x["tag"] == "independent"
    )
    checks = [
        "PSNR",
        "SSIM",
        "edge",
        "subject",
        "secondary",
        "filtered",
        "table_lp",
        "glass_lp",
        "streak_lp",
        "table_p99",
        "glass_p99",
    ]
    data = []
    for path in sorted((folder / "stills").glob("water-*/result.json")):
        r = result(path, folder / "reference/water/ref.png")
        m = score(pixels(r["png"]))
        misses = [k for k in checks if (m[k] - float(target[k])) * (-1 if k.endswith("_p99") else 1) < 0]
        print(path.parent.name, r["warm_ms"], m["PSNR"], misses)
        data.append(
            dict(trial=path.parent.name, ms=r["warm_ms"], **m, misses=",".join(misses), ok=not misses)
        )
    require_control(data, "water-cycles", checks, ("table_p99", "glass_p99"))
    save("water.csv", data)


def production():
    sys.path.insert(0, str(ROOT / "bench/production"))
    import numpy as np
    from PIL import Image
    from score import independent_mse, passes_gate, quality
    from scene_profile import from_file, require_saved, require_parts

    data = []
    for s in ("classroom", "monster"):
        p = ROOT / "target/production" / s / ("int" + folder.name[1:])
        if not (p / "cycles_512r.json").exists():
            continue
        meta = load(p / "cycles_512r.json")
        assert (
            meta["ref"]
            and meta["chunks"] * meta["spp"] == 512
            and not meta.get("denoise")
            and len(set(meta["seeds"])) == meta["chunks"]
        )
        ref = Image.open(p / "cycles_512r.png")
        a, b = [
            np.asarray(Image.open(p / f"cycles_512r.{k}.png").convert("RGB"), np.float32) for k in ("a", "b")
        ]
        saved = from_file(folder, s)
        require_parts(saved, p, meta)
        require_saved(saved, meta, load(p / "cycles_32.json"))
        cy = Image.open(p / "cycles_32.png")
        gate = quality(cy, ref)
        control = independent_mse(cy, a, b)
        for path in sorted([*p.glob("neo_[0-9]*.json"), p / "cycles_32.json"]):
            r = load(path)
            if r["ref"] or len(r["ms"]) < 3:
                continue
            require_saved(saved, meta, r)
            assert r["seed"] not in meta["seeds"] and r["height"] == ref.height
            im = Image.open(path.with_suffix(".png"))
            q = quality(im, ref)
            err = independent_mse(im, a, b)
            row = {
                "scene": s,
                "trial": path.stem,
                "ms": stats.median(r["ms"][1:]),
                "psnr": q[0],
                "ssim": q[1],
                "detail": q[2],
                "split_mse": err,
                "ok": passes_gate(q, gate) and 0 < err <= control,
            }
            print(row, flush=True)
            data.append(row)
    save("production.csv", data)


if __name__ == "__main__":
    folder = REPORT / "integrated" / sys.argv[1]
    {"product": product, "water": water, "production": production}[sys.argv[2]]()
