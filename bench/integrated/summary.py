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


def volume_passes(data):
    """Check both disjoint halves and match the faster actual half against the shared image."""
    high = ("psnr", "ssim", "detail")
    try:
        times, halves = data["seconds"], data["controls2048"]
        if len(times) != 2 or len(halves) != 2 or not all(math.isfinite(t) and t > 0 for t in times):
            return False
        if not all(data[a][k] >= data[b][k] for a, b in (("NB_A", "B_A"), ("NB_B", "A_B")) for k in high):
            return False
        neo, cy = data["vs2048"], halves[times.index(min(times))]
        if not all(math.isfinite(row[k]) for row in (neo, cy) for k in (*high, "outliers")):
            return False
        return all(neo[k] >= cy[k] for k in high) and 0 <= neo["outliers"] <= cy["outliers"]
    except (KeyError, IndexError, TypeError, ValueError):
        return False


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
            ok = volume_passes(q) if q else None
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
        "subset_speedup": cy / neo if selected and len(selected) < len(NAMES) else None,
        "linear_gate": physics,
        "temporal_gate": stability,
        "full_speedup": cy / neo if len(selected) == len(NAMES) and physics and stability else None,
    }


def energy_passes(x):
    """Recheck the individual channels and means if provided by the linear probe."""
    try:
        mean = float(x["mean_pct"])
        worst = abs(float(x["worst_pct"]))
        if int(x["nonfinite"]) or not (abs(mean) <= 2 and worst <= 3):
            return False
        rgb = ("red_pct", "green_pct", "blue_pct")
        if any(k in x for k in rgb):
            errors = [abs(float(x[k])) for k in rgb]
            if not all(e <= 3 for e in errors) or not math.isclose(max(errors), worst, abs_tol=1e-9):
                return False
        if "mean" in x or "ref_mean" in x:
            actual, target = float(x["mean"]), float(x["ref_mean"])
            if not (math.isfinite(actual) and math.isfinite(target) and target > 0):
                return False
            if not math.isclose(100 * (actual / target - 1), mean, abs_tol=1e-9):
                return False
        return True
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def reference_checks(base, rows):
    probes = read_csv(base / "physics/metal-reference.csv")
    if len(probes) != 45 or len({r["check"] for r in probes}) != 45:
        return None
    if not all(r["passed"] == "True" and r["run"] == "metal-reference" for r in probes):
        return False
    # Require signed energy reports for every selected still. A missing
    # probe or a replay made with a different setting cannot certify it.
    evidence = read_csv(base / "linear/energy.csv")
    energy = {x["trial"]: x for x in evidence}
    if len(energy) != len(evidence):
        return False
    for r in rows:
        scene = r["scene"]
        if scene == "film":
            continue
        if scene in SCENES or scene == "water":
            seeds = (42, 171, 353) if scene == "water" else SEEDS
            keys = [f"{scene}-{r['recipe']}-{seed}" for seed in seeds]
        elif scene == "volume":
            keys = ["volume"]
        else:
            keys = [scene + r["recipe"].removeprefix("neo_")]
        for key in keys:
            x = energy.get(key)
            if not x:
                return None
            if (base / "saved-controls.json").exists():
                from hashlib import sha256
                source = base / ("volume-controls.json" if scene == "volume" else "saved-controls.json")
                if not source.exists() or not (base / "revision.txt").exists():
                    return None
                if (x.get("NB_PHYSICS_REFERENCE") != "0" or x.get("profile_sha256") != sha256(source.read_bytes()).hexdigest()
                        or x.get("head") != (base / "revision.txt").read_text().strip()):
                    return False
            elif x.get("NB_PHYSICS_REFERENCE") != "1":
                return None
            if not energy_passes(x):
                return False
    return True


def certify(base, rows, stable):
    """Keep the two times for diagnostics, but publish only certified comparisons."""
    for row in rows:
        row["display_pair_ok"] = row["qualified"]
        row["linear_ok"] = reference_checks(base, [row])
        row["temporal_ok"] = stable if row["scene"] == "film" else None
        if row["linear_ok"] is not True or (row["scene"] == "film" and stable is not True):
            row.update(qualified=False, speedup=None, gap_to_10x_s=None)


def main(base):
    rows = list(score(base))
    energy = reference_checks(base, rows)
    motion = read(base / "physics/motion/video-denoise/summary.json")
    film = read(base / "film/stability.json")
    diagnostic = read(base / "film/stability-native.json")
    stable = motion.get("ok") and film.get("ok")
    if diagnostic.get("ok") is False:
        stable = False
    certify(base, rows, stable)
    with (base / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    totals = aggregate(rows, energy, stable)
    (base / "totals.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    main(REPORT / "integrated" / sys.argv[1])
