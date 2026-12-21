"""Re-evaluate reported totals from wall receipts, linear errors and integer RGB8 products.

Run with Python 3.10+ from any path. Recomputing pixels additionally requires
the local captures, atlas.py, detail.py and evidence.py. No GPU calls here.
"""
import ast
import csv
import json
import math
import statistics
from pathlib import Path
from collections import defaultdict
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
BOXES = json.loads((ROOT / "regions.json").read_text())["boxes"]


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def value(row, column):
    n = float(row[column])
    assert math.isfinite(n), (row["run"], column)
    return n


def same(row, key, expected):
    assert row[key] == str(expected), (row["run"], key, row[key], expected)


def serialise(data):
    return sha256(data.read_bytes()).hexdigest()


def gates(path, all_draws):
    name = path.name.removesuffix("-gates.csv")
    rows = read(path)
    pairs = read(name + "-regions.csv")
    controls = {r["box"]: r for r in pairs if r["arm"] == "Cycles"}
    assert controls.keys() == BOXES.keys()
    cy, = [r for r in rows if r["arm"] == "Cycles"]
    scored = defaultdict(list)
    for r in pairs:
        assert r["ticket"] == cy["ticket"]
        ref = controls[r["box"]]
        n, c, d = int(r["grad_num"]), int(ref["grad_num"]), int(r["grad_den"])
        assert d > 0 and d == int(ref["grad_den"])
        assert value(r, "grad") == n / d and value(r, "cycles_grad") == c / d
        absolute = n * 10 >= 9 * d
        gradient = absolute or 50 * (c - n) <= d
        assert value(r, "cycles_error") == value(ref, "error")
        error = value(r, "error") <= value(ref, "error")
        same(r, "absolute90", absolute)
        same(r, "gradient_ok", gradient)
        same(r, "rmse_ok", error)
        same(r, "both", gradient and error)
        scored[r["run"]].append(r)
    assert len(pairs) == len(rows) * len(BOXES)
    for r in rows:
        checks = scored[r["run"]]
        assert len(checks) == len(BOXES) and {b["box"] for b in checks} == BOXES.keys()
        for key, label in [("local_both", "both"), ("local_err", "rmse_ok"), ("local_grad", "gradient_ok")]:
            same(r, key, sum(b[label] == "True" for b in checks))
        whole = value(r, "noise") <= value(cy, "noise") and all(
            abs(value(z, "bias")) <= 2 and abs(value(z, "worst")) <= 3 for z in (r, cy))
        detail = whole and int(r["local_both"]) == len(BOXES) and all(
            value(r, col) <= value(cy, col) for col in ("outside", "p99"))
        same(r, "whole_pass", whole)
        same(r, "detail_pass", detail)
        if name != "r4":
            key = r["ticket"], r["run"], r["linear"], r["display"], r["first"], r["last"]
            assert key in all_draws, (name, key)
    return len(pairs), len(rows)


# Four historical windows in the unified catalog, rounded out at 720p by plan.regions().
WINDOWS = {
    "顶缘与控制条": (516, 55, 172, 129),
    "织物网面": (574, 266, 171, 129),
    "底缘与曲面": (694, 454, 171, 128),
    "额外高频区": (693, 85, 171, 129),
    **{k: (x, y, u-x, v-y) for k, (x, y, u, v) in BOXES.items()},
}


def display_checks(rows):
    assert len(rows) == len(WINDOWS) and {v["name"] for v in rows} == set(WINDOWS)
    for v in rows:
        coordinates = tuple(int(v[t]) for t in ("x", "y", "w", "h"))
        assert coordinates == WINDOWS[v["name"]]
        n, c, d = (int(v[k]) for k in ("neo_dot", "cycles_dot", "reference_dot"))
        assert d > 0 and float(v["neo_projection"]) == n / d and float(v["cycles_projection"]) == c / d
        sharp = 10 * n >= 9 * d or 50 * (c - n) <= d
        for side in ("neo", "cycles"):
            pixels = coordinates[2] * coordinates[3]
            assert math.sqrt(int(v[side + "_sse"]) / (pixels * 3)) == float(v[side + "_rmse"])
        error = int(v["neo_sse"]) <= int(v["cycles_sse"])
        assert v["sharpness_pass"] == str(sharp) and v["rmse_pass"] == str(error)
        assert v["passed"] == str(sharp and error)
    return sum(v["passed"] == "True" for v in rows)


def display():
    count = 0
    for path in sorted(ROOT.glob("*-display.csv")):
        batch = path.name.removesuffix("-display.csv")
        scores = read(batch + "-gates.csv")
        cy, = (q for q in scores if q["arm"] == "Cycles")
        rows = read(path)
        for q in scores:
            if q == cy:
                continue
            group = [r for r in rows if r["run"] == q["run"]]
            assert all(v["ticket"] == q["ticket"] and v["neo"] == q["display"] and
                       v["cycles"] == cy["display"] and v["seed"] == q["seed"] for v in group)
            display_checks(group)
        assert len(rows) == len(WINDOWS) * (len(scores) - 1)
        count += len(rows)
    print("unified display comparisons", count)


def camera():
    for row in read("camera.csv"):
        cap = int(row["cap"])
        assert int(row["pilot"]) == 4
        assert (cap, round(float(row["target"]), 4)) == {
            "": (48, .17), "strict48": (48, .03), "strict80": (80, .03)}[row["study"]]
        hist = {n: int(row["spp" + str(n)]) for n in range(4, 81, 4)}
        assert all(v >= 0 and (not v or n <= cap) for n, v in hist.items())
        assert sum(hist.values()) == 1280 * 720
        assert float(row["mean"]) == sum(n * v for n, v in hist.items()) / (1280 * 720)


def paired(prefix, *, cold=False, rect=False):
    """Independently bind all three clocks or one isolated first draw to each score."""
    films = read(prefix + ".csv")
    crops = read(prefix + "-boxes.csv")
    hist = read(prefix + "-camera.csv")
    expected_arms = {"A", "B"} if rect or cold else {"A", "B", "C", "D"}
    expected_seeds = {"1709", "8867"} if cold else {"365", "2027", "7919", "1709", "8867", "3209"}
    assert {v["seed"] for v in films} == expected_seeds
    assert {v["reference"] for v in films} == {read("speaker-source.csv")[0]["reference_raw_rgb_sha"]}
    assert len({v["ref_png"] for v in films}) == 1
    assert len(films) == len(expected_arms) * len(expected_seeds) * (2 if cold else 1)
    artifacts = {row["variant"]: row for row in read("R22-binaries.csv")
                 if row["example"] == "gpu_bench"}
    camera_sha = read("speaker-source.csv")[0]["camera_source_sha"]
    by_pair = defaultdict(list)
    for v in films:
        label = v["arm"]
        seed = v["seed"]
        assert v["build"] == "e8b7fe175f6f" and 0 < float(v["lease"]) < 600
        assert v["cap"] == "48" and float(v["target"]) == .17
        assert v["features"] == ("1111" if rect or cold else
                                 {"A": "0000", "B": "1000", "C": "1000", "D": "1111"}[label])
        assert (v["rect"] == "1") == (rect and label == "B")
        embedded = rect or (label == "B" if cold else label in ("C", "D"))
        assert v["embedded"] == str(embedded)
        variant = "r5portrect" if rect else ("r5portlive" if embedded else "r5native")
        assert v["binary"] == artifacts[variant]["sha"]
        assert artifacts[variant]["applied_camera"] == camera_sha
        assert artifacts[variant]["revision"] == "028641c35c841e794cd58a94bfdc1b9d4212fd9b"
        assert bool(v["libs"]) == embedded and bool(v["source"]) != embedded
        for side in ("neo", "cy"):
            first = float(v[side + "_first"])
            last = float(v[side + "_saved"])
            assert math.isfinite(first) and first > 0 and math.isfinite(last) and last > 0
            if cold:
                assert last == first and not v[side + "_hot"] and not v[side + "_2"]
                field = "" if side == "neo" else "cy_"
                assert (int(v[field + "files_before"]) == 0) == (v["phase"] == "empty")
                assert int(v[field + "files_after"]) > 0
                assert len(v[field + "inventory"]) == 64
            else:
                assert float(v[side + "_2"]) > 0
                assert float(v[side + "_hot"]) == (float(v[side + "_2"]) + last) / 2
        for k in ("reference", "neo", "cycles", "neo_png", "cy_png", "ref_png", "neo_log",
                  "cy_log", "display_log", "binary", "cy_bin"):
            assert len(v[k]) == 64 and int(v[k], 16) > 0
        def match(r):
            return all(v[k] == r[k] for k in ("ticket", "seed", "arm", "phase"))
        shots = [r for r in hist if match(r)]
        assert len(shots) == (1 if cold else 3)
        for i, h in enumerate(shots, 1):
            assert int(h["call"]) == i and not h["study"] and int(h["pilot"]) == 4
            assert int(h["cap"]) == 48 and abs(float(h["target"]) - .17) < 1e-6
            counts = {n: int(h["spp" + str(n)]) for n in range(4, 81, 4)}
            assert all(t >= 0 and (not t or n <= 48) for n, t in counts.items())
            assert sum(counts.values()) == 1280 * 720
            assert sum(k * n for k, n in counts.items()) / (1280 * 720) == float(h["mean"])
        assert v["spp"] == shots[-1]["mean"]
        rows = [r for r in crops if match(r)]
        n = display_checks(rows)
        assert int(v["display12"]) == n
        count = sum(float(r["linear"]) <= float(r["linear_cy"]) and r["sharpness_pass"] == "True"
                    for r in rows if r["name"] in BOXES)
        assert int(v["linear8"]) == count
        whole = float(v["neo_noise"]) <= float(v["cy_noise"]) and all(
            abs(float(v[k + "bias"])) <= 2 and float(v[k + "worst"]) <= 3 for k in ("", "cy_"))
        assert v["whole"] == str(whole) and v["unified"] == str(whole and n == 12)
        by_pair[seed, v["phase"]].append(v)
    for members in by_pair.values():
        assert {v["arm"] for v in members} == expected_arms and len(members) == len(expected_arms)
        if not rect:
            # Shading and precompilation preserve the scored frames.
            for field in ("neo", "neo_png"):
                assert len({v[field] for v in members if v["arm"] != "D"}) == 1
        for field in ("cy_first", "cy_saved", "cy_hot", "cycles", "cy_png", "cy_noise", "ticket"):
            assert len({v[field] for v in members}) == 1
    assert len(crops) == len(films) * len(WINDOWS)
    assert len(hist) == len(films) * (1 if cold else 3)
    print(prefix, "controls", len(by_pair), "Neo outputs", len(films), "matched boxes", len(crops))


def validate():
    display()
    camera()
    landing = read("R22-landing.csv")
    assert len(landing) == 9 and sum(row["identical"] == "True" for row in landing) == 8
    expected = {row["path"]: row["file_sha"] for row in read("R22-check.csv")}
    for row in landing:
        assert row["tested"] == expected[row["path"]]
        assert (row["tested"] == row["integrated"]) == (row["identical"] == "True")
    paired("matched")
    paired("matched-cold", cold=True)
    paired("matched-rect", rect=True)
    draws = set()
    total = 0
    leases = set()
    for path in sorted(ROOT.glob("*-wall.csv")):
        rows = read(path)
        ticket, = {r["ticket"] for r in rows}
        leases.add(ticket)
        assert len({r["ref"] for r in rows}) == 1
        for r in rows:
            times = list(map(float, r["times"].split()))
            assert len(times) in (1, 4) and all(math.isfinite(t) and t > 0 for t in times)
            assert value(r, "first") == times[0] and value(r, "saved") == times[-1]
            assert all(len(r[f]) == 64 for f in ("ref", "log", "request", "binary", "linear", "png"))
            if len(times) == 1:
                assert not r["hot"] and len(r["inventory"]) == 64
                assert (int(r["files_before"]) == 0) == (r["cache"] == "empty")
            else:
                assert value(r, "hot") == statistics.median(times[1:])
            if r["arm"] != "Cycles":
                assert "NB_STILL_EXACT_GUIDES=0" in r["flags"].split()
                assert "NB_STILL_EMITTER_COVERAGE=1" not in r["flags"].split()
            c, = [q for q in rows if q["arm"] == "Cycles" and all(
                q.get(k) == r.get(k) for k in ("order", "cache"))]
            assert r["cy_first"] == c["first"] and r["cy_result"] == c["linear"]
            assert r["cy_hot"] == c["hot"] and r["cy_saved"] == c["saved"]
            draws.add((ticket, r["run"], r["linear"], r["png"], r["first"], r["saved"]))
            total += 1
    pairs, count = zip(*(gates(p, draws) for p in sorted(ROOT.glob("*-gates.csv"))))
    crops = 0
    for f in ROOT.glob("*-audit.csv"):
        for r in read(f):
            assert (ROOT / r["chart"]).is_file() and r["byte_exact"] == "True"
            x, y, a, b = ast.literal_eval(r["original"])
            assert [x, y, a, b] == BOXES[r["box"]]
            u, v, w, h = ast.literal_eval(r["placed"])
            assert (a-x, b-y) == (w-u, h-v)
            crops += 1
    for p in read("R22-check.csv"):
        assert serialise(ROOT / p["patch"]) == p["patch_sha"]
    print("tickets", len(leases), "timed outputs", total, "score rows incl. controls", sum(count),
          "box comparisons incl. controls", sum(pairs), "native crops", crops)


if __name__ == "__main__":
    validate()
