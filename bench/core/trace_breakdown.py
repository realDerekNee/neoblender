"""Paced stills under the Mac FIFO, with one fail-closed speaker render."""

import json
import os
import re
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import product_metal as pm

PROGRAM = pm.work / "v66/gpu_bench"
SMALL = pm.subjects[2]
SAFE = pm.subjects[:2]
CONTACT = "alpha-contact"
HITS = r"nb: ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)"
PASS = r"queue/raygen/resolve=([\d.]+)ms traversal=([\d.]+)ms \(fast=([\d.]+)ms exact=([\d.]+)ms\) shading=([\d.]+)ms shadow traversal=([\d.]+)ms"
NAMES = ["queue", "hit", "fast", "exact", "shade", "shadow"]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def execute(
    d, scene, mode, settings, w=512, spp=8, runs=4, seed=233, program=PROGRAM, raw=False
):
    mb.locked()
    assert scene in (*SAFE, SMALL, CONTACT)
    folder = d / scene / mode
    folder.mkdir(exist_ok=False, parents=True)
    src = (Path("bench/contact") if scene == CONTACT else pm.work / "scenes") / (
        scene + ".nb"
    )
    flags = {**pm.common, "DENOISE": "0", "SEED": str(seed), **settings}
    if scene == SMALL:
        assert (w, spp, runs, mode, program) == (256, 4, 1, "profile_core", PROGRAM)
        assert (
            d.name == "round66"
            and flags["DENOISE"] == "0"
            and flags["NB_RENDER_CORE"] == "1"
        )
        # Persistent one-shot fence, including interrupted and rejected attempts.
        with (d / "speaker.once").open("x") as marker:
            marker.write("256x144 4 spp one invocation, no recovery, no fallback\n")
    assert flags["NB_CORE_PACED"] == flags["BENCH_REQUIRE_GPU"] == "1"
    assert flags["BENCH_DEVICE"] == "gpu"
    eq6 = d.name in ("round69", "round71", "round73") and scene in SAFE
    product = (
        d.name
        in {
            "round88",
            "round89",
            "round90",
            "round91",
            "round92",
            "round93",
            "round94",
            "round96",
        }
        and scene in SAFE
        and not mode.startswith("ref")
    )
    assert flags["NB_PHYSICS_REFERENCE"] == ("0" if eq6 or product else "1")
    h = w * 9 // 16
    cmd = [
        str(program),
        "still",
        str(src),
        str(w),
        str(h),
        str(spp),
        str(runs),
        str(folder),
    ]
    dump(
        folder / "plan.json",
        {
            "sha256": pm.digest(program),
            "input": pm.digest(src),
            "cmd": cmd,
            "flags": flags,
        },
    )
    env = {**os.environ, **flags}
    if raw:
        env["BENCH_DUMP_LINEAR"] = str(folder / "linear.f32")
    data = mb.run_child(cmd, env, folder / "gpu.log")
    (r,) = [json.loads(x) for x in data.splitlines() if x.startswith("{")]
    assert (r["device"], r["w"], r["h"], r["spp"], r["seed"]) == (
        "metal",
        w,
        h,
        spp,
        seed,
    )
    assert (
        len(r["ms"]) == runs - 1
        and "Metal retry" not in data
        and "region denoise failed" not in data
    )
    assert data.count("backoff=true") == runs
    expected = "oidn-quality-metal"
    if flags["DENOISE"] == "0":
        expected = "none"
    elif flags.get("NB_DENOISER") == "metal-nn":
        expected = "metal-nn"
    elif flags.get("NB_CORE_AUX") == "albedo":
        expected = "oidn-packed-albedo-metal"
    elif "NB_CORE_NET" in flags:
        assert flags["NB_CORE_AUX"] == "packed"
        expected = "oidn-packed-" + flags["NB_CORE_NET"] + "-metal"
    if (
        flags.get("NB_CORE_LOW_AUX") == "1"
        and flags.get("NB_CORE_AUX") in ("albedo", "packed")
        and "nb: oidn region" not in data
    ):
        expected = (
            "oidn-quality-metal"  # no eligible band, record the actual full-frame plan
        )
    assert r["denoiser"] == expected, (expected, r["denoiser"])
    limits = [[int(n) for n in row] for row in re.findall(HITS, data)]
    assert len(limits) == runs, data[-650:]
    r["limits"] = [sum(x) for x in zip(*limits)]
    r["attempts"] = runs
    if "NB_PROFILE_PASSES" in flags:
        p = [[float(n) for n in row] for row in re.findall(PASS, data)]
        assert len(p) == runs
        r["passes"] = dict(zip(NAMES, map(median, zip(*(p[1:] or p)))))
    if raw:
        assert (folder / "linear.f32").stat().st_size == w * h * 12
        r["linear_hash"] = pm.digest(folder / "linear.f32")
    r["mode"] = mode
    dump(folder / "actual.json", r)
    print(
        scene,
        mode,
        seed,
        r["limits"],
        round(r["trace_ms"], 2),
        r.get("passes", ""),
        flush=True,
    )
    if "BENCH_TINY_LIMITS" not in flags:
        assert not any(r["limits"]), r
    return r


def worker(d):
    mb.locked()
    for wf in ["0", "1"]:
        pos = execute(
            d,
            CONTACT,
            "positive" + wf,
            {"NB_WAVEFRONT": wf, "BENCH_TINY_LIMITS": "1"},
            w=96,
            spp=3,
            runs=1,
        )
        neg = execute(
            d, CONTACT, "normal" + wf, {"NB_WAVEFRONT": wf}, w=96, spp=3, runs=1
        )
        assert sum(pos["limits"]) > 0 and not any(neg["limits"])
    # The same fixed sampling, path scheduler and single-flight pacing on both sides.
    for scene in SAFE:
        for mode, opts in (
            ("old", pm.flags["reference"]),
            ("core", {}),
            ("fixed", pm.flags["fixed"]),
        ):
            execute(
                d, scene, "profile_" + mode, {**opts, "NB_PROFILE_PASSES": "1"}, spp=4
            )
        for mode, opts in (
            ("core", {}),
            ("old", pm.flags["reference"]),
            ("fixed", pm.flags["fixed"]),
        ):
            execute(d, scene, "trace_" + mode, opts, spp=16, runs=6, raw=True)
    # Last in the batch. No subsequent speaker work even if this fails.
    execute(d, SMALL, "profile_core", {"NB_PROFILE_PASSES": "1"}, w=256, spp=4, runs=1)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round66"
    if sys.argv[2] == "run":
        assert not (d / "speaker.once").exists() and not (d / CONTACT).exists()
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "worker":
        worker(d)
    else:
        raise SystemExit(2)
