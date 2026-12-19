"""Reduce complete evidence to a single workload, leaving an unmatched result blank."""

import csv
import json
import math
import statistics
import sys

from locked import REPORT
from stills import SCENES, SEEDS

NAMES = (*SCENES, "classroom", "monster", "volume", "water", "film")


def read_csv(path):
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def best_seed_set(rows, scene, seeds):
    """A recipe must pass as a unit. Never cherry-pick the best seed at each setting."""
    by = {}
    for item in rows:
        tag = item["trial"].removeprefix(scene + "-")
        if tag.startswith("cycles"):
            continue
        group, seed = tag.rsplit("-", 1)
        pool = by.setdefault(group, {})
        if int(seed) in pool:
            raise ValueError("duplicate seed")
        pool[int(seed)] = item
    choices = []
    for name, group in by.items():
        if set(group) == set(seeds):
            passes = sum(row["ok"] == "True" for row in group.values())
            ms = statistics.median(float(row["ms"]) for row in group.values())
            choices.append((len(seeds) - passes, ms, name))
    if not choices:
        return None, None, ""
    misses, ms, name = min(choices)
    return ms / 1000, misses == 0, name


def best_one(rows, prefix):
    times = [
        (row["ok"] != "True", float(row["ms"]), row["trial"])
        for row in rows
        if row["trial"].startswith(prefix)
    ]
    if not times:
        return None, None, ""
    miss, ms, tag = min(times)
    return ms / 1000, not miss, tag


def result(name, neo, cycles, neo_ok, cy_ok, recipe=""):
    for t in (neo, cycles):
        if t is not None and not (t > 0 and math.isfinite(t)):
            raise ValueError("invalid timing")
    qualified = bool(neo and cycles and neo_ok and cy_ok)
    return {
        "scene": name,
        "recipe": recipe,
        "neo_s": neo,
        "cycles_s": cycles,
        "neo_ok": neo_ok,
        "cycles_ok": cy_ok,
        "qualified": qualified,
        "speedup": cycles / neo if qualified else None,
        "gap_to_10x_s": neo - cycles / 10 if qualified else None,
    }


def score(base):
    products = read_csv(base / "products.csv")
    prod = read_csv(base / "production.csv")
    water = read_csv(base / "water.csv")
    for name in NAMES:
        if name in SCENES or name == "water":
            rows = water if name == "water" else [x for x in products if x["scene"] == name]
            neo, ok, recipe = best_seed_set(rows, name, (42, 171, 353) if name == "water" else SEEDS)
            cy, c_ok, _ = best_one(rows, name + "-cycles")
        elif name in ("monster", "classroom"):
            rows = [r for r in prod if r["scene"] == name]
            neo, ok, recipe = best_one(rows, "neo_")
            if not ok:
                # For an unmatched scene report the highest tried quality budget explicitly.
                last = max(
                    (int(r["trial"][4:]) for r in rows if r["trial"].startswith("neo_")), default=None
                )
                if last:
                    neo, ok, recipe = best_one(rows, f"neo_{last}")
            cy, c_ok, _ = best_one(rows, "cycles_")
        elif name == "volume":
            params = read(base / "volume/native.json")
            q = read(base / "volume/score.json")
            neo = params["ms"] / 1000 if params else None
            cy = min(q["seconds"]) if q else None
            ok = q.get("ok")
            c_ok = True if q else None
            recipe = "80-640"
        else:
            movie = read(base / "film/temporal.json")
            mid = read(base / "film/mid.json")
            neo = movie["artifacts"][0]["details"]["ms"] / 1000 if movie else None
            recipe = "temporal64"
            ok = False if mid.get("mid_ok") is False else None
            cy, c_ok = None, None
            for path in sorted((base / "film").glob("cycles[0-9]*.json")):
                ctrl = read(path)
                if len(ctrl["times"]) != 181:
                    continue
                cy = ctrl["seconds"]
                if not mid:
                    continue
                c_ok = False if ctrl["psnr90"] < mid["gate"] else None
                parity = read_csv(base / f"film/parity-{ctrl['spp']}.csv")
                if [int(x["frame"]) for x in parity] == list(range(181)):
                    ok = (
                        mid["mid_ok"]
                        and mid["temporal"] >= ctrl["psnr90"]
                        and all(
                            float(x["neo"]) >= max(float(x["control"]), float(x["cycles"])) for x in parity
                        )
                    )
                    c_ok = ctrl["psnr90"] >= mid["gate"] and all(
                        float(x["cycles"]) >= float(x["control"]) for x in parity
                    )
                    if ok and c_ok:
                        break
        yield result(name, neo, cy, ok, c_ok, recipe)


def aggregate(rows, physics=None, stability=None):
    if sorted(r["scene"] for r in rows) != sorted(NAMES):
        raise ValueError("require one row per workload")
    selected = [r for r in rows if r["qualified"]]
    neo = sum(r["neo_s"] for r in selected)
    cy = sum(r["cycles_s"] for r in selected)
    return {
        "matched": len(selected),
        "count": len(NAMES),
        "subset_neo_s": neo,
        "subset_cycles_s": cy,
        "subset_speedup": cy / neo if selected else None,
        "linear_gate": physics,
        "temporal_gate": stability,
        "full_speedup": cy / neo if len(selected) == len(NAMES) and physics and stability else None,
    }


def main(base):
    rows = list(score(base))
    with (base / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    checks = read_csv(base / "physics/metal.csv")
    energy = all(c["passed"] == "True" for c in checks) if len(checks) == 45 else None
    motion = read(base / "physics/motion/video-denoise/summary.json")
    film = read(base / "film/stability.json")
    diagnostic = read(base / "film/stability-native.json")
    stable = motion.get("ok") and film.get("ok")
    if diagnostic.get("ok") is False:
        stable = False
    totals = aggregate(rows, energy, stable)
    (base / "totals.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    main(REPORT / "integrated" / sys.argv[1])
