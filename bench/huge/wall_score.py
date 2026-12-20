"""Score a live exposure against fixed, same-pose references before releasing scratch films."""

import json

import numpy as np

from audit import HALVES, SEEDS
from linear_groups import SAMPLES, checked_rgb
from linear_groups import SEEDS as HIGH
from motion import clip_range
from native_gate import split_control
from official import PINNED
from project_score import bias, match, scores
from run import ROOT
from score import rgb
from split_gate import assess
from wall_take import digest, pair


def read(p):
    return json.loads(p.read_text())


def exposures(dest, doc, high_prefix, *, keep=False):
    """Only called after Render Result has returned for the entire take."""
    w, h = doc["transport"]["res"]
    shape = h, w, 3
    out = []
    discard = []
    regions = {
        "full": (0, 0, 2164, 1080),
        "autumn": (1080, 469, 990, 358),
        "scarf": (1420, 664, 152, 92),
        "face": (816, 208, 160, 192),
    }
    previous = None
    for i, row in enumerate(doc["rows"]):
        stem = dest / f"{i}-{row['spp']}-{row['seed']}"
        image = stem.with_suffix(".rgb")
        film = checked_rgb(image, row["rgb_sha256"], shape)
        discard.append(image)
        if i == 0:
            continue
        ref = np.zeros(shape, "f8")
        hashes = []
        for seed in HIGH:
            base, sha = cycles_reference(doc, i, high_prefix, seed, SAMPLES["spring"])
            ref += checked_rgb(base.with_suffix(".rgb"), sha, shape) / len(HIGH)
            hashes.append(sha)

        residual = film - ref
        windows = {}
        for name, (x, y, width, height) in regions.items():
            region = np.s_[y : y + height, x : x + width]
            current = {
                "relative": float(
                    100 * np.linalg.norm(residual[region]) / np.linalg.norm(ref[region])
                )
            }
            if previous is not None:
                prior, prior_ref = previous
                current["temporal"] = float(
                    100
                    * np.linalg.norm(residual[region] - prior[region])
                    / np.linalg.norm(ref[region] - prior_ref[region])
                )
            windows[name] = current
        previous = residual, ref
        out.append(
            {
                "step": i,
                "relative": windows["full"]["relative"],
                "windows": windows,
                "scarf": windows["scarf"]["relative"],
                "sha": row["rgb_sha256"],
                "high": hashes,
            }
        )
    path = dest / "distances.json"
    path.write_text(json.dumps(out, allow_nan=False, indent=2))
    if read(path) != out:
        raise ValueError("could not save exposure scores")
    if not keep:
        for f in discard:
            f.unlink()
    return out


def cycles_reference(doc, step, prefix, seed, budget):
    first = clip_range(seed, step).start
    loc = ROOT / "r3" / f"{prefix}r{seed}f{first}" / "spring/cycles"
    data = read(loc / "result.json")
    (row,) = [r for r in data["rows"] if r["step"] == step]
    if not (
        data["job"]["sha256"] == PINNED["spring"]
        and data["job"]["skeletal"]
        and data["transport"] == doc["transport"]
        and data["configured"] == doc["configured"]
        and data["job"]["backend"] == "cycles"
        and data["job"]["queue"] == "default"
        and row["pose"] == doc["rows"][step]["pose"]
        and row["seed"] == seed
        and row["spp"] == budget
    ):
        raise ValueError("different reference, pose or transport")
    return loc / f"{step}-{budget}-{seed}", row["rgb_sha256"]


def display(path, doc, i):
    r = doc["rows"][i]
    png = path / f"{i}-{r['spp']}-{r['seed']}.png"
    if digest(png) != r["png_sha256"]:
        raise ValueError("display film no longer matches timed exposure")
    return rgb(png)


def score(shots, controls, cycles_prefix="roll13"):
    if tuple(shots) != SEEDS or tuple(controls) != HALVES:
        raise ValueError("require the complete registered seed groups")
    trials = {}
    for seed, base in shots.items():
        cd, nd = base / "cycles", base / "neo"
        c, n = [read(path / "result.json") for path in (cd, nd)]
        distances = [read(path / "distances.json") for path in (cd, nd)]
        timing = pair(c, n)
        if (
            len(timing) != 24
            or c["job"]["seed"] != seed
            or not read(base / "batch.json")["ok"]
            or n["live"]["renderer"].get("minimum_spp") != 8
            or n["live"]["renderer"]["spp"] != 24
        ):
            raise ValueError("invalid pair")
        if trials:
            ref, prev = trials[SEEDS[0]][:2]
            if (
                ref["transport"] != c["transport"]
                or prev["job"]["signature"] != n["job"]["signature"]
                or prev["live"]["renderer"]["camera_samples"]
                != n["live"]["renderer"]["camera_samples"]
                or any(
                    a["pose"] != b["pose"]
                    for a, b in zip(c["rows"], ref["rows"], strict=True)
                )
            ):
                raise ValueError("different engine, pose or sampling allocation")
        trials[seed] = (c, n, distances, timing)
    primary = trials[SEEDS[0]][0]
    w, h = primary["transport"]["res"]
    frames = []
    for i in range(1, 25):
        nlin = []
        clin = []
        own = []
        common = []
        hashes = []
        for seed, folder in controls.items():
            post = read(folder / "result.json")
            if "live" in post:
                n = post["rows"][i]
                if (
                    n["pose"] != primary["rows"][i]["pose"]
                    or n["spp"] != 128
                    or n["seed"] != seed
                    or post["live"]["renderer"].get("minimum_spp") is not None
                ):
                    raise ValueError("different fresh controls")
                nstem = folder / f"{i}-128-{seed}"
                sha = n["rgb_sha256"]
            else:
                raw = read(
                    folder.parents[1]
                    / folder.parent.name.removeprefix("c")
                    / "spring/result.json"
                )
                packet = read(ROOT / "takes" / raw["args"]["take"] / "result.json")[
                    "rows"
                ][i]
                if (
                    raw["spp"] != 128
                    or raw["seed"] != seed
                    or raw["sha256"] != PINNED["spring"]
                    or raw.get("minimum_spp") is not None
                    or packet["pose"] != primary["rows"][i]["pose"]
                    or post["configured"] != primary["configured"]
                    or post["rows"][i]["frame"] != i + 5
                ):
                    raise ValueError("different archived control")
                nstem = folder / str(i)
                sha = post["rows"][i]["sha"]
            cstem, csha = cycles_reference(primary, i, cycles_prefix, seed, 128)
            hashes.append([sha, csha])
            nlin.append(checked_rgb(nstem.with_suffix(".rgb"), sha, (h, w, 3)))
            clin.append(checked_rgb(cstem.with_suffix(".rgb"), csha, (h, w, 3)))
            own.append(rgb(nstem.with_suffix(".png")))
            common.append(rgb(cstem.with_suffix(".png")))
        estimate = split_control(nlin, clin)
        linear = bias(sum(nlin) / 2, sum(clin) / 2)
        del nlin, clin
        rows = []
        timings = []
        high = None
        for seed, folder in shots.items():
            c, n, distances, timing = trials[seed]
            a, b = [x[i - 1] for x in distances]
            if not (
                a["sha"] == c["rows"][i]["rgb_sha256"]
                and b["sha"] == n["rows"][i]["rgb_sha256"]
                and i == a["step"] == b["step"]
                and a["high"] == b["high"]
                and (high is None or high == a["high"])
            ):
                raise ValueError("exposure or reference mismatch")
            high = a["high"]
            baseline = scores("spring", display(folder / "cycles", c, i), common)
            test = display(folder / "neo", n, i)
            rows.append(
                {
                    "seed": seed,
                    "neo": b["relative"],
                    "cycles": a["relative"],
                    "scarf": [b["scarf"], a["scarf"]],
                    "sha": [b["sha"], a["sha"]],
                    "common": bool(match(scores("spring", test, common), baseline)),
                    "own": bool(match(scores("spring", test, own), baseline)),
                }
            )
            timings.append(dict(seed=seed, **timing[i - 1]))
        gate = assess(
            estimate, linear, rows, all(x["common"] and x["own"] for x in rows)
        )
        frames.append(
            {
                "frame": i + 5,
                "gate": gate,
                "split": estimate,
                "linear": linear,
                "noise": rows,
                "timing": timings,
                "high": high,
                "controls": hashes,
                "scarf": all(x["scarf"][0] <= x["scarf"][1] for x in rows),
                "all_5x": gate["full_and_display"]
                and min(x["ratio"] for x in timings) >= 5,
            }
        )
        print(
            "FRAME",
            i + 5,
            gate["full_and_display"],
            round(timings[0]["ratio"], 4),
            flush=True,
        )
    return frames
