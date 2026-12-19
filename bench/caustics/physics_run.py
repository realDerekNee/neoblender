"""Replay the fixed physics-audit P1/P5 inputs on the current local build."""

import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import run

directory = Path("target/audit").resolve()
sys.path.insert(0, str(directory / "bench/physics"))
import fixtures

sys.path.pop(0)

base = run.out / "glass/physics"
seeds = [17431, 69061, 91387]
variants = {"tiny": 0.04, "area": 0.8, "rotated": 0.04, "blocked": 0.04, "screen": 0.04, "middle": 0.17}
extra = [7, 19, 127, 463, 1777, 3991, 8311, 30011, 79987]


def cases(kind):
    src = fixtures.build()["cases"]
    records = {}
    if kind in ("general", "delta"):
        for key in ("matched", "clearChannel", "meters1", "meters2", "millimeters1", "millimeters2"):
            records[key] = src[key]
        for rough in (0.3, 0.8):
            c = deepcopy(src["matched"])
            c["objects"]["slab"]["material"]["roughness"] = rough
            records[f"matched{round(rough * 10)}"] = c
        return records
    for mode, side in variants.items():
        if kind == "off" and mode != "tiny":
            continue
        for key in ("direct", "bounce"):
            q = deepcopy(src[key])
            q["spp"] = 128
            q["lights"] = [fixtures.lamp(1, 0, 2, side, math.pi * 0.64)]
            if mode == "rotated":

                def turn(v):
                    x, y, z = v
                    return [-y, x, z]

                for o in q["objects"].values():
                    o["vertices"] = [turn(v) for v in o["vertices"]]
                for block, items in [
                    (q["camera"], ["position", "target", "up"]),
                    (q["lights"][0]["kind"], ["position", "target"]),
                ]:
                    for k in items:
                        block[k] = turn(block[k])
            if mode == "screen":
                # A black screen blocks the leg between receiver and mirror.
                q["objects"]["block"] = fixtures.quad(
                    [[0.05, -6, 0], [0.05, 6, 0], [0.05, 6, 0.92], [0.05, -6, 0.92]], fixtures.mat(0)
                )
            if mode == "blocked":
                # Above the mirror, between the mirror and the light.
                q["objects"]["block"] = fixtures.plane(1.45, fixtures.mat(0), 0, 0.745, -6, 6)
            for seed in seeds + (extra if mode == "tiny" and kind == "on" else []):
                records[f"{mode}{key}_{seed}"] = dict(q, seed=seed)
    return records


def results(version=""):
    if version:
        revision = (directory / "physics_probe.sha").read_text().strip()
        if len(version) < 7 or not revision.startswith(version):
            raise ValueError("Identify the probe with its build commit")
        return base / version
    return base


def measure(kind, device="metal", version=""):
    data = json.loads(json.dumps(cases(kind)))
    path = results(version) / (kind + "-" + device)
    path.mkdir(parents=True, exist_ok=True)
    inputs = path / "inputs.json"
    record = path / "record.json"
    binary = directory / "physics_probe"
    revision = binary.with_suffix(".sha").read_text().strip()
    if record.is_file():
        r = json.loads(record.read_text())
        assert r["revision"] == revision and json.loads(inputs.read_text())["cases"] == data
        return
    inputs.write_text(json.dumps({"cases": data, "reciprocity": {}}))
    flags = {"NB_RENDER_CORE": "1", "NB_WAVEFRONT": "1"}
    if kind != "general":
        flags.update(NB_CAUSTICS_SHARP="1", NB_CAUSTICS_DELTA="1")
    if kind == "off":
        flags["NB_CAUSTICS_MIRROR"] = "0"
    args = [str(binary), str(inputs), str(path), device]
    log = path / "render.log"
    if device == "metal":
        run.quiet.ALLOWED.add("physics_probe")
        try:
            lines = run.guarded(log, args, **flags)
        finally:
            run.quiet.ALLOWED.remove("physics_probe")
    else:
        assert device == "cpu" and kind in ("general", "delta")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
        r = subprocess.run(args, capture_output=True, text=True, check=True, env=dict(env, **flags))
        log.write_text(r.stderr)
        lines = r.stdout.splitlines()
    diag = log.read_text().split("clear / flock + PID")[-1]
    assert not any(w in diag for w in ("InnocentVictim", "GPU Hang", "Metal retry", "DISCARD"))
    used = diag.count("caustic-eye: mirror")
    expected = sum("bounce" in k for k in data) if kind == "on" else 0
    parsed = [json.loads(line) for line in lines if line.startswith("{")]
    assert {r["name"] for r in parsed} == set(data)
    assert all(r["device"] == device and r["spp"] == data[r["name"]]["spp"] for r in parsed)
    assert used == expected, (used, expected, path)
    record.write_text(
        json.dumps({"revision": revision, "settings": flags, "mirrors": used, "frames": parsed}, indent=2)
    )
    print(kind, device, len(parsed), used, flush=True)


if __name__ == "__main__":
    measure(*sys.argv[1:])
