"""Recheck the audit profiles locally on the same probe used by the caustics regression.

The reference renderer here is CPU Cycles. Nothing from this run is a speed measurement.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import run

audit = "90dd5dd1cb329dc25ccb1713502bbf6e622c8960"
folder = Path("target/caustics-r3").resolve()
source = folder / "bench/physics"
probe = Path("target/audit/physics_probe").resolve()
name = "renderer-caustics"
profiles = ("physics", "product", "control")


def location(version):
    if len(version) < 7 or not probe.with_suffix(".sha").read_text().strip().startswith(version):
        raise ValueError("Probe revision mismatch")
    return run.out / "glass/physics" / version / "uniform"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))


def prepare(version):
    dest = location(version)
    folder.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(["git", "archive", audit, "bench/physics"])
    subprocess.run(["tar", "-xf", "-", "-C", folder], input=archive, check=True)
    for reader in ("probe.rs", "closure.rs", "fixtures.py"):
        if (source / reader).read_bytes() != (probe.parent / "bench/physics" / reader).read_bytes():
            raise ValueError("Different R1 and R3 probe inputs")
    sys.path.insert(0, str(source))
    from fixtures import build

    from profiles import FLAGS, cases, plan

    revision = probe.with_suffix(".sha").read_text().strip()
    inputs = dict(build(), cases=cases())
    if not all(0 < v["spp"] <= 2048 and not v["denoise"] for v in inputs["cases"].values()):
        raise ValueError("Unexpected audit workload")
    record = {
        "binary": name,
        "revision": revision,
        "profiles": ["physics", "product"],
        "dark": False,
        "audit": audit,
    }
    if (dest / "record.json").exists():
        if json.loads((dest / "record.json").read_text()) != record:
            raise ValueError("Existing audit belongs to a different build")
        return
    for profile in profiles:
        path = dest / name / profile / name
        settings = {"NB_RENDER_CORE": "1", "NB_WAVEFRONT": "1"}
        for entry in FLAGS[profile].split():
            k, v = entry.split("=")
            settings["NB_" + k] = v
        dump(path / "inputs.json", inputs)
        dump(path / "settings.json", settings)
        (path / "revision.txt").write_text(revision)
        dump(dest / "cycles" / profile / "plan.json", plan(profile))
    dump(dest / "record.json", record)
    print("Audit cases per profile", len(inputs["cases"]))


def measure(profile, version):
    if profile not in profiles:
        raise ValueError(profile)
    dest = location(version)
    path = dest / name / profile / name
    settings = json.loads((path / "settings.json").read_text())
    if any(k.startswith(("NB_PHYSICS_", "NB_CAUSTICS_", "NB_CORE_", "HB_")) for k in os.environ):
        raise ValueError("Use a fresh session with no transport overrides")
    if not (path / "data.jsonl").exists():
        run.quiet.ALLOWED.add(probe.name)
        try:
            lines = run.guarded(path / "run.log", [probe, path / "inputs.json", path, "metal"], **settings)
        finally:
            run.quiet.ALLOWED.discard(probe.name)
        rows = [json.loads(s) for s in lines if s.startswith("{")]
        if not rows or not all(r.get("device", "metal") == "metal" for r in rows):
            raise RuntimeError("Incomplete device output")
        (path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ref = dest / "cycles" / profile
    done = ref / "verified.json"
    if not done.exists():
        run.guarded(
            ref / "blender.log",
            [
                run.blender,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "2",
                "--python",
                source / "paired_cycles.py",
                "--",
                ref / "plan.json",
            ],
        )
        job = json.loads((ref / "plan.json").read_text())
        actual = json.loads((ref / "actual.json").read_text())
        for k, c in job["cases"].items():
            if actual[k]["settings"] != dict(job["cycles"], samples=c["spp"], seed=c["seed"]):
                raise ValueError("Cycles settings mismatch")
            if (ref / (k + ".f32")).stat().st_size != c["w"] * c["h"] * 12:
                raise ValueError("Incomplete Cycles capture")
        dump(done, {"profile": profile, "pairs": len(actual)})


def report(version):
    dest = location(version)
    if not all((dest / "cycles" / p / "verified.json").exists() for p in profiles):
        raise ValueError("Missing Cycles captures")
    # The audit imports modules named run and score and changes cwd. Isolate it.
    script = """import sys,json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from accept import report
root = Path(sys.argv[2])
report(root, json.loads((root/'record.json').read_text()))
"""
    subprocess.run([sys.executable, "-c", script, source, dest], check=True)


if __name__ == "__main__":
    action, revision = sys.argv[1:]
    if action == "prepare":
        prepare(revision)
    elif action == "score":
        report(revision)
    else:
        with run.serial_worker():
            measure(action, revision)
