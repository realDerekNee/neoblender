"""Score motion and geometry changes, never substitute a neighboring frame."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from audit import HALVES, SEEDS
from linear_groups import SAMPLES, checked_rgb
from linear_groups import SEEDS as HIGH
from native_gate import split_control
from native_score import require_project_compositor, require_transport
from official import PINNED
from project_score import bias, match, scores
from run import LIMIT, ROOT
from score import read, rgb
from split_gate import assess


def verify_take(take, baseline):
    reference = read(baseline)
    packet = read(take)
    skeletal = packet.get("skeletal", False)
    frames = list(range(5, 30)) if skeletal else [5, 6, 7, 8, 8]
    if (
        skeletal != reference.get("skeletal", False)
        or reference["controls"]
        or not packet["controls"]
        or [r["frame"] for r in packet["rows"]] != frames
    ):
        raise ValueError("need evaluated controls and a full graph comparison")
    proof = {}
    for i, (first, second) in enumerate(
        zip(reference["rows"], packet["rows"], strict=True)
    ):
        if (
            first["frame"] != second["frame"]
            or first["pose"] != second["pose"]
            or first["meshes"] != second["meshes"]
        ):
            raise ValueError(("pose or geometry changed", i))
        if (
            skeletal
            and i
            and (
                len(first["pose"].get("deform", {})) != 3
                or first["pose"]["deform"] == reference["rows"][i - 1]["pose"]["deform"]
                or first["moved"] != 18
                or len(first["meshes"]) != 1
                or first["changed"] <= 0
                or first.get("radial_delta", 0) <= 1.0e-6
                or first["radial_delta"] != second["radial_delta"]
            )
        ):
            raise ValueError(("missing skeletal deformation", i))
        for key in ("camera", "character"):
            if i and (first["pose"][key] == reference["rows"][i - 1]["pose"][key]) != (
                not skeletal and i == 4
            ):
                raise ValueError(("wrong keyframe", i, key))
        for f in [f"{i}.json"] + [f"{i}-{s}.bin" for s in first["meshes"]]:
            data = (take / f).read_bytes()
            if data != (baseline / f).read_bytes():
                raise ValueError(("inconsistent export", f))
            proof[f] = hashlib.sha256(data).hexdigest()
            if (
                skeletal
                and f.endswith(".bin")
                and not (
                    proof[f] == first["sha"] == second["sha"]
                    and first["changed"] == second["changed"]
                )
            ):
                raise ValueError(("unverified geometry", f))
    if skeletal:
        if (
            reference["rows"][0]["meshes"]
            or len({r["sha"] for r in packet["rows"][1:]}) != 24
        ):
            raise ValueError("reused mesh")
        return proof
    if (
        reference["rows"][-1].get("changed", 0) <= 0
        or reference["rows"][-1].get("changed") != packet["rows"][-1].get("changed")
        or len(packet["rows"][-1]["meshes"]) != 1
        or any(x["meshes"] for x in packet["rows"][:-1])
    ):
        raise ValueError("missing mesh change")
    return proof


def checked(path):
    row = read(path)
    job = row.get("job", {})
    spring = (
        job.get("scene") == "spring"
        and job.get("backend") == "cycles"
        and "queue" in job
    )
    if (
        not 0 < row["footprint"] <= ((28 << 30) if spring else LIMIT)
        or not 0 < row["compiler_inclusive_upper"] <= (30 if spring else 27) << 30
    ):
        raise ValueError("memory limit")
    records = [
        json.loads(l[7:])
        for l in (path / "run.log").read_text().splitlines()
        if l.startswith("RESULT ")
    ]
    if len(records) != 1 or any(row[k] != v for k, v in records[0].items()):
        raise ValueError("execution evidence mismatch")
    return row


def queue_limits(job):
    # Early captures applied a process environment override without
    # recording it. Missing metadata can be compared only with its cohort.
    keys = ("max_states", "growth_percent")
    if not any(k in job for k in keys):
        return None
    if (
        any(k not in job for k in keys)
        or job["max_states"] <= 0
        or job["growth_percent"] < 0
    ):
        raise ValueError("incomplete Cycles queue limits")
    return {k: job[k] for k in keys}


def camera_budget(rec, count):
    """Record source ray counts before lens-filter reconstruction."""
    minimum = rec["args"].get("min_spp")
    if minimum != rec.get("minimum_spp"):
        raise ValueError("missing or inconsistent coverage policy")
    ceiling = rec["spp"]
    samples = rec.get("camera_samples")
    if samples is None and minimum is None:  # Historical uniform render.
        return None
    if minimum is not None and not (
        0 < minimum < ceiling
        and minimum % 4 == ceiling % 4 == 0
        and rec["sample_group"] == 4
        and rec["shared_filter"]
        and rec["border"] is None
    ):
        raise ValueError("unsupported camera sample budget")
    floor = minimum or ceiling
    area = rec["width"] * rec["height"]
    if (
        not samples
        or len(samples) != count
        or any(
            not isinstance(n, int)
            or not area * floor <= n <= area * ceiling
            or (minimum is not None and (n - area * floor) % (ceiling - floor))
            for n in samples
        )
    ):
        raise ValueError("invalid camera sample totals")
    return {
        "min": floor,
        "max": ceiling,
        "paths": samples,
        "mean": [n / area for n in samples],
    }


def require_timed_session(reference, other):
    """Compare complete runs. Do not splice fast frames or borrow their pixels."""
    job = other["job"]
    labels = ("lock", "transport", "configured", "project_device")
    if (
        any(other[k] != reference[k] for k in labels)
        or other["configured"] != other["project_device"]
        or not other.get("persistent")
        or other.get("untimed")
        or job.get("pixels_only")
        or job.get("debug")
        or job.get("software_bvh")
        or job.get("compositor") != "project"
        or job.get("backend") != "cycles"
        or job.get("queue") != ("fixed" if queue_limits(job) else "default")
        or job["sha256"] != reference["job"]["sha256"]
        or job.get("skeletal", False) != reference["job"].get("skeletal", False)
        or job["take"] != list(range(len(reference["rows"])))
        or len(other["rows"]) != len(reference["rows"])
    ):
        raise ValueError("different timed session")
    for i, (a, b) in enumerate(zip(reference["rows"], other["rows"], strict=True)):
        if (
            a["pose"] != b["pose"]
            or b["step"] != i
            or (b["seed"], b["spp"]) != (SEEDS[0], 32)
            or len(b["ms"]) != 1
            or not np.isfinite(b["ms"][0])
            or b["ms"][0] <= 0
        ):
            raise ValueError("invalid timed frame")


def cohort(native, controls, seed):
    if seed not in (*SEEDS, *HALVES):
        raise ValueError("unexpected exposure")
    if seed == SEEDS[0]:
        return native
    prefix = controls if seed in HALVES and controls is not None else native
    return prefix + "r" + str(seed)


def check_exposure(path, seed, trace, post, expected):
    if seed in SEEDS and (trace.get("untimed") or post.get("untimed")):
        raise ValueError("untimed frame in timing series")
    if expected is not None:
        signature = (path / "signature").read_text().strip()
        if len(bytes.fromhex(signature)) != 32 or signature != expected:
            raise ValueError("reference film came from a different renderer")


def run(native, cycles, take, full, spp, timed=None, controls=None):
    base = ROOT / "takes"
    capture_log = checked(base / take)
    baseline_log = checked(base / full)
    steps = capture_log["rows"]
    out = {
        "packets": verify_take(base / take, base / full),
        "steps": steps,
        "full_export": [row["ms"] for row in baseline_log["rows"]],
        "spp": spp,
        "frames": [],
    }
    cbase = ROOT / "r3" / cycles / "spring/cycles"
    current = checked(cbase)
    out["reference_queue"] = queue_limits(current["job"])
    source = read(base / take)["source"]
    if source != read(base / full)["source"]:
        raise ValueError("export source mismatch")
    graph = json.loads((ROOT / "r4" / source / "spring/native.json").read_text())
    cfg = current["transport"]
    snapshot = checked(ROOT / "r4" / source / "spring")
    require_transport(graph["camera"], cfg)
    if (
        snapshot["sha256"] != PINNED["spring"]
        or snapshot["stats"] != graph["stats"]
        or snapshot["args"]["action"] != "capture"
        or snapshot["args"].get("edits")
        or capture_log["assets"] != baseline_log["assets"]
        or current["lock"] != capture_log["lock"]
        or current["lock"] != snapshot["lock"]
        or current.get("untimed")
        or cfg["use_denoising"]
        or cfg["use_adaptive_sampling"]
        or cfg["res"] != [graph["width"], graph["height"]]
    ):
        raise ValueError("unmatched source or transport")
    skeletal = capture_log.get("skeletal", False)
    total = len(steps)
    if skeletal and (
        not current["job"].get("skeletal")
        or not current.get("persistent")
        or current["job"].get("queue") != "default"
        or out["reference_queue"] is not None
    ):
        raise ValueError("clip must use the unrestricted persistent Cycles session")
    if current["job"]["take"] != list(range(total)) or len(current["rows"]) != total:
        raise ValueError("a continuous Cycles session is required")
    for key in ["camera", "character"]:
        if any(
            r["pose"][key] != p["pose"][key]
            for r, p in zip(current["rows"], steps, strict=True)
        ):
            raise ValueError("unmatched animation")
    competitor = current
    if timed:
        timed_path = ROOT / "r3" / timed / "spring/cycles"
        competitor = checked(timed_path)
        require_timed_session(current, competitor)
    # The exposure cohorts keep their own queue even when another complete
    # session wins the performance comparison. Never mix their primary films.
    out["cycles_queue"] = queue_limits(competitor["job"])
    out["timed_session"] = timed or cycles
    out["control_session"] = cycles
    w, h = cfg["res"]
    shape = (h, w, 3)

    def control(i, seed, budget):
        if timed and seed == SEEDS[0]:
            row = competitor["rows"][i]
            if row["pose"] != steps[i]["pose"] or row["spp"] != budget:
                raise ValueError("timed pose or samples changed")
            return timed_path / f"{i}-{budget}-{seed}", row["rgb_sha256"]
        first = i
        if skeletal:
            from motion import clip_range

            first = clip_range(seed, i).start
        folder = (
            cbase
            if seed == SEEDS[0]
            else ROOT / "r3" / (cycles + f"r{seed}f{first}") / "spring/cycles"
        )
        c = checked(folder)
        if (
            c["lock"] != current["lock"]
            or c["job"].get("skeletal", False) != skeletal
            or queue_limits(c["job"]) != out["reference_queue"]
            or c["transport"] != cfg
            or c["job"]["sha256"] != PINNED["spring"]
            or c["configured"] != current["project_device"]
            or c["job"]["debug"]
            or c["job"]["backend"] != "cycles"
        ):
            raise ValueError("different Cycles setup")
        (row,) = [r for r in c["rows"] if r["step"] == i]
        if (
            row["pose"] != steps[i]["pose"]
            or row["spp"] != budget
            or row["seed"] != seed
        ):
            raise ValueError(("different motion", i, seed))
        name = folder / f"{i}-{budget}-{seed}"
        return name, row["rgb_sha256"]

    pairs = {}
    out["budgets"] = {}
    expected = None
    if controls is not None:
        expected = (ROOT / "r4" / native / "spring" / "signature").read_text().strip()
        out["native_control_session"] = controls
        out["renderer_sha256"] = expected
    for seed in (*SEEDS, *HALVES):
        name = cohort(native, controls, seed)
        path = ROOT / "r4" / name / "spring"
        post = ROOT / "r4" / ("c" + name) / "spring"
        a, b = checked(path), checked(post)
        check_exposure(path, seed, a, b, expected)
        require_project_compositor(b)
        if not (
            a["lock"] == b["lock"] == current["lock"]
            and a["args"]["tag"] == name
            and b["args"]["tag"] == "c" + name
            and all(b[field] == cfg[field] for field in ("view", "look"))
            and b["args"]["take"] == take
            and a["args"]["source"] == source
            and b["args"]["source"] == name
            and a["args"]["take"] == take
            and a["shared_film"]
            and a["metal_rt"]
            and a["border"] is None
            and a["replay"] is None
            and a["seed"] == seed
            and a["spp"] == (128 if seed in HALVES else spp)
            and a["sha256"] == b["sha256"] == PINNED["spring"]
            and b["passes"] == [0]
            and b["configured"] == current["project_device"]
            and len(a["ms"])
            == len(a["handoff_ms"])
            == len(b["rows"])
            == len(a["frame_updates"])
            == total
            and np.array_equal(
                np.array(a["effective_controls"], "f4"),
                np.array(graph["camera"][6:9], "f4"),
            )
        ):
            raise ValueError(("different native setup", seed))
        for i, step in enumerate(steps):
            packet = a["frame_updates"][i]
            if (
                step["moved"] != packet["moved"]
                or step["meshes"] != packet["meshes"]
                or b["rows"][i]["frame"] != step["frame"]
            ):
                raise ValueError("wrong updates")
        budget = camera_budget(a, total)
        if seed in HALVES and a.get("minimum_spp") is not None:
            raise ValueError("controls must use all 128 samples")
        if seed in SEEDS[1:] and budget != out["budgets"][SEEDS[0]]:
            raise ValueError("sample allocation must be independent of the seed")
        out["budgets"][seed] = budget
        pairs[seed] = a, b, post
    a, b, _ = pairs[SEEDS[0]]
    out["transport"] = cfg
    out["resources"] = {
        "cycles": competitor["footprint"],
        "neo": max(a["footprint"], b["footprint"], read(base / take)["footprint"]),
        "metal": a["metal"],
        "initial_as_ms": a["bvh_ms"],
    }
    for i in range(1, total):
        j = steps[i]

        def capture(seed, i=i):
            _n, p, folder = pairs[seed]
            path, sha = control(i, seed, 128 if seed in HALVES else 32)
            return ((folder / str(i), p["rows"][i]["sha"]), (path, sha))

        def linear(pair):
            return checked_rgb(pair[0].with_suffix(".rgb"), pair[1], shape)

        def display(pair):
            return rgb(pair[0].with_suffix(".png"))

        half = [capture(s) for s in HALVES]
        n, c = ([linear(x[k]) for x in half] for k in (0, 1))
        estimate = split_control(n, c)
        linear_check = bias(sum(n) / 2, sum(c) / 2)
        del n, c
        own, common = ([display(x[k]) for x in half] for k in (0, 1))
        ref = np.zeros(shape, "f8")
        proofs = []
        for seed in HIGH:
            pair = control(i, seed, SAMPLES["spring"])
            ref += linear(pair) / len(HIGH)
            proofs.append(pair[1])
        signal = np.sum(ref**2)

        def distance(pair, ref=ref, signal=signal):
            return float(100 * np.sqrt(np.sum((linear(pair) - ref) ** 2) / signal))

        rows = []
        scarf = []
        roi = np.s_[664:756, 1420:1572]
        for seed in SEEDS:
            n, c = capture(seed)
            scarf.append(
                {
                    "seed": seed,
                    **{
                        key: 100
                        * float(
                            np.linalg.norm(linear(pair)[roi] - ref[roi])
                            / np.linalg.norm(ref[roi])
                        )
                        for key, pair in (("neo", n), ("cycles", c))
                    },
                }
            )
            baseline = scores("spring", display(c), common)
            test = display(n)
            rows.append(
                {
                    "seed": seed,
                    "neo": distance(n),
                    "cycles": distance(c),
                    "sha": [n[1], c[1]],
                    "common": bool(match(scores("spring", test, common), baseline)),
                    "own": bool(match(scores("spring", test, own), baseline)),
                }
            )
        gate = assess(
            estimate, linear_check, rows, all(r["common"] and r["own"] for r in rows)
        )
        neo = j["ms"] + a["ms"][i] + a["handoff_ms"][i] + b["rows"][i]["ms"]
        seconds = competitor["rows"][i]["ms"][0]
        speed = seconds / neo
        t = {
            "export": j["ms"],
            "trace_and_update": a["ms"][i],
            "gpu": a["trace_ms"][i],
            "update": a["frame_updates"][i],
            "readback": a["handoff_ms"][i],
            "post": b["rows"][i]["ms"],
            "neo": neo,
            "cycles": seconds,
            "cycles_evaluation": competitor["rows"][i]["frame_ms"],
            "speed": speed,
        }
        entry = {
            "index": i,
            "frame": j["frame"],
            "timing_ms": t,
            "linear": linear_check,
            "split": estimate,
            "high": proofs,
            "reference_spp": SAMPLES["spring"] * len(HIGH),
            "noise": rows,
            "scarf": scarf,
            "gate": gate,
            "pass_5x": bool(gate["full_and_display"] and speed >= 5),
        }
        print(i, speed, gate, flush=True)
        out["frames"].append(entry)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["native", "cycles", "take", "full"]:
        p.add_argument(arg)
    p.add_argument("spp", type=int)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--timed",
        help="separate full persistent Cycles session for the timed seed and its quality and noise checks",
    )
    p.add_argument(
        "--controls",
        help="use the same binary's independent uniform 128-sample halves from this tag",
    )
    args = p.parse_args()
    result = run(
        args.native,
        args.cycles,
        args.take,
        args.full,
        args.spp,
        args.timed,
        args.controls,
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
