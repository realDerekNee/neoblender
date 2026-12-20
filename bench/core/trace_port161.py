"""Paired replay of the original phone kernel and the integrated executable."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import metal_batch as mb
import product_metal as pm
import trace_cycles as tc
import trace_timed_film as capture
from product_linear import load
from trace_breakdown import dump

BASE = pm.work / "port161"
SCENE = "phone_dark"
SEEDS = (365, 2027, 7919)
REV = "84a1fb1494cf695273b486915d14d8a2294d4406"
CAPS = {
    "fast": (80, "0.085"),
    "t55": (80, "0.055"),
    "t35": (80, "0.035"),
    "t25": (80, "0.025"),
    "t20": (128, "0.020"),
    "t12": (128, "0.012"),
}


def prepare(root, app):
    import shutil

    receipt = root.parent / "integrated/r13/bench.sha256"
    assert pm.digest(app) + "  target/int13/gpu_bench" in receipt.read_text()
    BASE.mkdir(exist_ok=False)
    shutil.copy2(app, BASE / "gpu_bench")
    (BASE / "version").write_text(REV + "\n")
    (BASE / "equal_noise.py").write_bytes(
        subprocess.check_output(
            ["git", "show", REV + ":bench/integrated/equal_noise.py"]
        )
    )


def plan(root):
    r = root.parent / "integrated/r13"
    previous = load(root / "round156/phone_dark/refOld_16319/plan.json")
    binary = pm.work / "v156/gpu_bench"
    inp = pm.work / "scenes/phone_dark.nb"
    head = (r / "revision.txt").read_text().strip()
    assert (BASE / "version").read_text().strip() == REV
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            head,
            REV,
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "crates",
        ],
        check=True,
    )
    assert (
        pm.digest(binary) == previous["sha256"] and pm.digest(inp) == previous["input"]
    )
    integrated = BASE / "gpu_bench"
    sha = pm.digest(integrated)
    assert sha + "  target/int13/gpu_bench" in (r / "bench.sha256").read_text()
    assert (
        subprocess.check_output(
            ["git", "show", REV + ":bench/integrated/equal_noise.py"]
        )
        == (BASE / "equal_noise.py").read_bytes()
    )

    def old(t):
        a = load(r / f"stills/phone_dark/{t}-80-365/record.json")
        assert a["input"] == previous["input"]
        return {k: str(v) for k, v in a["flags"].items()}

    opt = previous["flags"]
    specs = []

    def add(name, tag, seed, cap, flags):
        app = integrated if name == "int" else binary
        specs.append(
            {
                "label": name + "-" + tag + "-" + str(seed),
                "seed": seed,
                "spp": cap,
                "program": str(app),
                "source": str(inp),
                "flags": flags | {"SEED": str(seed)},
            }
        )

    for i, s in enumerate(SEEDS):
        for name in ("int", "core") if i % 2 == 0 else ("core", "int"):
            add(name, "fast", s, 80, opt)
    for k in ("diag-fixed", "diag-trace", "auto0.085"):
        add("int", k, 365, 80, old(k))
    add(
        "int",
        "strict-hq",
        365,
        80,
        {
            k: v
            for k, v in opt.items()
            if k
            not in (
                "NB_CORE_NET",
                "NB_CORE_AUX",
                "NB_CORE_LOW_AUX",
                "NB_CORE_OIDN_BATCH",
            )
        }
        | {"NB_OIDN_PREFILTER": "accurate"},
    )
    for i, s in enumerate(SEEDS):
        order = list(CAPS)[1:]
        for name in order[i:] + order[:i]:
            cap, t = CAPS[name]
            add("core", name, s, cap, opt | {"NB_ADAPTIVE": t})
    src = load(root / "round129/cycles/plan.json")
    template = next(iter(src["cases"].values()))
    assert (
        pm.digest(Path(template["blend"])) == template["blend_sha256"]
        and template["sha256"] == previous["input"]
    )
    src["cases"] = {f"{SCENE}_{s}": template | {"seed": s} for s in SEEDS}
    return {
        "integrated": REV,
        "runtime": head,
        "int_sha": sha,
        "core_sha": pm.digest(binary),
        "input": previous["input"],
        "specs": specs,
        "cycles": src,
    }


def run_one(d, j):
    folder = d / j["label"]
    folder.mkdir()
    source = Path(j["source"])
    integrated = j["label"].startswith("int-")
    cap = j["spp"]
    linear = folder / (f"{source.stem}_{cap}spp.f32" if integrated else "linear.f32")
    flags = j["flags"] | {"NB_BENCH_STOP_ON_RESET": "1"}
    flags.update(
        {"NB_BENCH_LINEAR": "1"} if integrated else {"BENCH_DUMP_LINEAR": str(linear)}
    )
    env = {**os.environ, **flags}
    assert env["BENCH_REQUIRE_GPU"] == "1" and env["BENCH_DEVICE"] == "gpu"
    cmd = [
        j["program"],
        "still",
        str(source),
        "1280",
        "720",
        str(cap),
        "4",
        str(folder),
    ]
    dump(
        folder / "receipt.json",
        {
            "cmd": cmd,
            "flags": flags,
            "sha": pm.digest(Path(j["program"])),
            "input": pm.digest(source),
        },
    )
    log = mb.run_child(cmd, env, folder / "gpu.log")
    (a,) = [json.loads(l) for l in log.splitlines() if l.startswith("{")]
    assert a["device"] == "metal" and a["spp"] == cap and "Metal retry" not in log
    if integrated:
        (hot,) = [
            json.loads(l[10:]) for l in log.splitlines() if l.startswith("BENCH_HOT ")
        ]
        assert (
            hot["seed"] == j["seed"]
            and hot["cap"] == cap
            and abs(median(hot["ms"]) - a["warm_ms"]) < 0.001
        )
        a.update(ms=hot["ms"], trace=hot["trace"], den=hot["denoise"])
    assert len(a["ms"]) == 3 and linear.stat().st_size == 1280 * 720 * 12
    a["film"] = linear.name
    a["hash"] = pm.digest(linear)
    a["limits"] = re.findall(
        r"ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)", log
    )
    assert all(x == ("0", "0", "0") for x in a["limits"])
    dump(folder / "actual.json", a)
    print(
        j["label"], round(median(a["ms"]), 2), round(median(a["trace"]), 2), flush=True
    )
    return a


def cycles(d, spec):
    d.mkdir()
    script = d / "cycles128.py"
    script.write_text(pm.blender_script())
    dump(d / "plan.json", spec)
    assert all(s["seed"] != 37447 for s in spec["cases"].values())
    mb.run_child(
        [
            mb.BLENDER,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            "--python",
            str(script),
            "--",
            str(d / "plan.json"),
        ],
        os.environ,
        d / "blender.log",
    )
    tc.verify(d, spec)


def main(root, action):
    d = root / "round161"
    p = plan(root)
    if action == "check":
        return
    assert (d / "PLAN.md").exists()
    if action == "run":
        assert not (d / "batch.json").exists()
        dump(d / "batch.json", p)
        mb.quiet.MAX_JOB_SECONDS = 520
        mb.batch(d, str(root), "worker")
        return
    mb.locked()
    assert action == "worker" and load(d / "batch.json") == p
    t = time.monotonic()
    for j in p["specs"][:10]:
        run_one(d, j)
    print("building matching terminal capture", flush=True)
    exe = capture.build(root, 156)
    cycles(d / "cycles", p["cycles"])
    from trace_common161 import reconstruct

    reconstruct(root, d, SCENE)
    for j in [r for r in p["specs"][:6] if r["label"].startswith("core-")] + p["specs"][
        10:
    ]:
        if time.monotonic() - t > 450:
            dump(d / "pending.json", {"next": j["label"]})
            break
        measured = j | {
            "program": str(exe),
            "label": j["label"].replace("core-", "timed-"),
        }
        a = run_one(d, measured)
        assert "NB_TIMED_LINEAR 4" in (d / measured["label"] / "gpu.log").read_text()
        if a["drift"]:
            dump(d / measured["label"] / "drift.json", {"rgba": a["drift"]})
    # Diagnostics only. Separate pass timings force synchronization.
    if time.monotonic() - t < 400:
        for j in p["specs"][:2]:
            run_one(
                d,
                j
                | {
                    "spp": 4,
                    "label": j["label"].replace("-fast-", "-profile-"),
                    "flags": j["flags"]
                    | {"NB_PROFILE_PASSES": "1", "NB_ADAPTIVE": "0", "DENOISE": "0"},
                },
            )
    mb.locked()
    dump(d / "done.json", {"elapsed": time.monotonic() - t})
    # Optional next-ticket setup in this same FIFO, only after all measurements.
    out = root / "round162"
    if (out / "PLAN.md").exists() and time.monotonic() - t < 280:
        from trace_port_huge import build

        for name, job in [
            ("instanced", lambda: build(root)),
            ("paired", lambda: capture.build(root, 160)),
        ]:
            if time.monotonic() - t > 382:
                break
            try:
                job()
            except (subprocess.CalledProcessError, OSError, AssertionError) as exc:
                dump(out / (name + "-setup.json"), {"error": str(exc)})
            mb.locked()


if __name__ == "__main__":
    if sys.argv[2] == "prepare":
        prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[3]))
    else:
        main(Path(sys.argv[1]).resolve(), sys.argv[2])
