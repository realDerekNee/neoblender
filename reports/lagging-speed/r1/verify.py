"""Validate the draw receipts in a *-frames.csv. Optional --raw DIR re-scores local linear outputs."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recompute(row, root):
    import numpy as np

    scene = row["scene"]
    key = dict(speaker_light="s", perfume_glass="p", phone_dark="h", classroom="c", monster="m")[scene]
    ref_path = root / (scene + ".npy")
    folder = root / row["batch"] / key / row["run"]
    frame, = [f for f in folder.iterdir() if f.suffix in (".f32", ".rgb")]
    assert digest(frame) == row["output"] and digest(ref_path) == row["ref"]
    if row["png_sha256"]:
        png, = folder.glob("*.png")
        assert digest(png) == row["png_sha256"]
    request = json.loads((folder / "request.json").read_text())
    assert request["owner"] == row["owner"] and request["sha"] == row["sha256"]
    assert json.dumps(request["flags"]).replace(str(root.resolve()), "$INPUT") == row["flags"]
    log = (folder / "log").read_text(errors="replace")
    assert log.count("nb: specialized directional BSDF") == int(row["specialization"])
    assert log.count("nb: tracking camera-visible emitters") == int(row["coverage"])
    ref = np.load(ref_path, allow_pickle=False).astype(np.float64)
    assert ref.shape == {"m": (1080, 1080, 3), "c": (1080, 1920, 3)}.get(key, (720, 1280, 3))
    out = np.fromfile(frame, dtype="<f4").reshape(ref.shape).astype(np.float64)
    assert np.isfinite(ref).all() and np.isfinite(out).all()
    diff = out - ref
    rgb = diff.mean((0, 1))
    noise = 100 * np.sqrt(((diff - rgb) ** 2).mean() / (ref ** 2).mean())
    bias = 100 * diff.mean() / ref.mean()
    worst = 100 * np.max(np.abs(rgb / ref.mean((0, 1))))
    for key, actual in [("noise_pct", noise), ("bias_pct", bias), ("worst_pct", worst)]:
        assert math.isclose(float(row[key]), actual, abs_tol=1e-8), (key, row[key], actual)
    if scene == "perfume_glass":
        for field, x, y, right, bottom in (("dark", 619, 393, 678, 462), ("right", 710, 304, 775, 475),
                                         ("reflection", 495, 525, 785, 720)):
            roi = np.s_[y:bottom, x:right]
            value = 100 * (out[roi].mean() / ref[roi].mean() - 1)
            assert math.isclose(value, float(row[field]), abs_tol=1e-8)


def check_adaptive(row):
    # Before a checkpoint, use the live count from the preceding checkpoint.
    width, height = 1280, 720
    total = width * height
    last, live, paths = 0, total, 0
    cap = int(row["spp"])
    for step, count, pixels in json.loads(row["active"]):
        assert total == pixels and 0 <= count <= live and last < step <= cap
        paths += live * (step - last)
        last, live = step, count
    paths += live * (cap - last)
    assert math.isclose(paths / total, float(row["avg_spp"]), abs_tol=1e-9)


def check(path, raw):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    grouped = defaultdict(lambda: defaultdict(list))
    batch = path.name.removesuffix("-frames.csv")
    assert batch in ("one", "two", "high", "trim", "repeat", "stock")
    with path.with_name("tickets.csv").open(newline="") as handle:
        owners = {r["owner"] for r in csv.DictReader(handle)
                  if r["taken"] and r["released"] and 0 < float(r["seconds"]) <= 600}
    with path.with_name("sources.csv").open(newline="") as handle:
        references = {r["scene"]: r["reference_sha"] for r in csv.DictReader(handle)}
    with path.with_name("builds.csv").open(newline="") as handle:
        builds = {(r["name"], r["binary"]): r["sha256"] for r in csv.DictReader(handle)}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            assert len(row["ref"]) == len(row["output"]) == len(row["sha256"]) == 64
            assert row["owner"] in owners and row["batch"] == batch
            assert row["ref"] == references[row["scene"]]
            times = json.loads(row["wall_series"])
            assert min(times) > 0 and all(math.isfinite(v) for v in times)
            assert float(row["first_ms"]) > 0 and times[-1] == float(row["timed_frame_ms"])
            assert math.isclose(median(times), float(row["warm_ms"]), abs_tol=1e-8)
            if raw:
                recompute(row, raw)
            grouped[row["scene"]][row["run"].split("-")[0]].append(row)
    subset = {"high": {"perfume_glass"}, "trim": {"perfume_glass"}, "repeat": {"speaker_light"}}
    # R16 device resets. Only complete pre-alert sets are eligible.
    subset["two"] = set(references) - {"perfume_glass"}
    subset["stock"] = {"speaker_light"}
    assert set(grouped) == subset.get(batch, set(references))
    for scene, arms in sorted(grouped.items()):
        expected = {"base", "cy"}
        if batch == "one":
            expected.add("spec")
        elif batch == "high":
            expected.add("fine")
        elif batch == "trim":
            expected.update(("quarter", "loose"))
        elif batch in ("repeat", "stock"):
            expected.update(("plain", "focus", "fine"))
        else:
            expected.update(("focus", "joined"))
            if scene == "speaker_light":
                expected.update(("plain", "fine"))
        assert set(arms) == expected, (scene, set(arms))
        all_rows = [r for arm in arms.values() for r in arm]
        for key in ("owner", "ref", "batch"):
            assert len({r[key] for r in all_rows}) == 1, (scene, key)
        cy, = arms["cy"]
        project = scene in ("monster", "classroom")
        assert int(cy["seed"]) == (17431 if project else 0)
        assert int(cy["spp"]) == {"perfume_glass": 512, "phone_dark": 256}.get(scene, 32)
        cy_flags = json.loads(cy["flags"])
        if project or batch == "stock":
            assert all(not key.startswith("CYCLES_METAL_") for key in cy_flags)
        else:
            assert cy_flags == {"CYCLES_METAL_SPECIALIZATION_LEVEL": 0, "CYCLES_METAL_DISABLE_BINARY_ARCHIVES": 1}
        assert "base" in arms
        for label, trials in arms.items():
            if label == "cy":
                continue
            build = {"base": "bare", "spec": "spec", "plain": "bare"}.get(label, "emit")
            if batch == "repeat" and label == "plain":
                build = "emit"
            if batch == "stock" and label != "base":
                build = "bound"
            assert all(r["sha256"] == builds[build, "production" if project else "gpu_bench"] for r in trials)
            for r in trials:
                if not project:
                    check_adaptive(r)
                    opts = json.loads(r["flags"])
                    assert opts["SEED"] == int(r["seed"]) and opts["DENOISE"] == 1
                    assert opts["NB_DENOISER"] == "quality" and opts["NB_OIDN_PREFILTER"] == "accurate"
                    assert opts["NB_OIDN_DEVICE"] == "metal" and opts["BENCH_REQUIRE_GPU"] == 1
                    if scene == "speaker_light" and label in ("plain", "focus", "fine", "joined"):
                        assert int(r["spp"]) == 192 and opts["NB_ADAPTIVE"] == float(r["adaptive"]) == 0.12
                        minimum = 32 if label == "fine" else 16
                        assert opts["NB_ADAPTIVE_MIN"] == minimum and json.loads(r["active"])[0][0] == minimum + 16
                        assert bool(opts.get("NB_STILL_EMITTER_COVERAGE")) == (label != "plain")
                    assert len(r["png_sha256"]) == 64
                    assert int(r["specialization"]) in (0, 4) and int(r["coverage"]) in (0, 4)
                    assert int(r["coverage"]) == 0 or label in ("focus", "joined", "fine")
                    assert int(r["specialization"]) == 0 or label in ("spec", "joined")
                    assert scene != "perfume_glass" or int(r["coverage"]) == 0
                    if scene == "speaker_light" and label in ("focus", "joined", "fine"):
                        assert int(r["coverage"]) == 4
            seeds = [10001, 10002, 10003] if batch == "repeat" else [365, 2027, 7919]
            assert sorted(int(r["seed"]) for r in trials) == ([17431] if project else seeds)
            assert all(len(json.loads(r["wall_series"])) == (2 if project else 3) for r in trials)
            assert len(json.loads(cy["wall_series"])) == 3
            assert len({(r["spp"], r["adaptive"], r["sha256"]) for r in trials}) == 1
            energy = all(abs(float(r["bias_pct"])) <= 2 and float(r["worst_pct"]) <= 3 for r in trials + [cy])
            noise = all(float(r["noise_pct"]) <= float(cy["noise_pct"]) for r in trials)
            wall = median(float(r["warm_ms"]) for r in trials)
            ratio = float(cy["warm_ms"]) / wall
            print(f"{scene:15} {label:8} {wall:9.2f} ms  {ratio:.3f}x  energy={energy} noise={noise}")
    print("Perfume still requires visual inspection. Speed is evaluated separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--raw", type=Path)
    arguments = parser.parse_args()
    check(arguments.frames, arguments.raw)
