"""Paired fixed, compiled and interpreted graph measurements on the same Metal device."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from demo import BLENDER
from render import BINARY, HERE
from speed import observation, quiet


def timed(binary, path, compiled, side, tag):
    env = dict(
        os.environ,
        NB_RENDER_CORE="1",
        NB_ADAPTIVE="0",
        NB_COMPILE_NODES="quality" if compiled == "quality" else str(int(compiled)),
        NB_DEBUG="1",
    )
    job = dict(out=str(path), height=side, spp=64, seed=117, ref=True, runs=6, tag=tag)
    log = subprocess.check_output([binary, json.dumps(job)], env=env, text=True, stderr=subprocess.STDOUT)
    if compiled and "material nodes: specialized" not in log:
        raise RuntimeError("specialization missing: " + log[-800:])
    if "Metal retry" in log:
        raise RuntimeError(log[-800:])
    (result,) = [json.loads(l[7:]) for l in log.splitlines() if l.startswith("RESULT ")]
    assert result["device"] == "metal" and result["denoiser"] == "none" and result["seeds"] == [117] * 6
    return dict(
        **result,
        name=tag,
        spp=64,
        compiled=bool(compiled),
        mode=env["NB_COMPILE_NODES"],
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        sha256=hashlib.sha256((path / (tag + ".png")).read_bytes()).hexdigest(),
    )


def fixed_comparison(frame):
    """Same geometry, lighting and BRDF parameters with the animated color fixed at ramp midpoint."""
    spec = json.loads((frame / "scene.json").read_text())
    (material,) = spec["materials"].values()
    g = material["node_graph"]
    ((kind, version, sockets),) = g["leaves"]
    assert kind == 0 and version == 1
    op, _, _, stops = g["ops"][sockets[1]]
    assert op == "ramp" and len(stops) == 4
    material.clear()
    material["base_color"] = [(a + b) * 0.5 for a, b in zip(stops[1][:3], stops[3][:3])]
    for name, idx in [("roughness", 3), ("metallic", 5), ("ior", 4)]:
        op, _, _, v = g["ops"][sockets[idx]]
        assert op == "constant"
        material[name] = v[0][0]
    spec["node_attributes"] = 0
    control = frame.parent / "midpoint"
    control.mkdir(exist_ok=True)
    for file in ("geometry.bin", "geometry.bin.gz", "environment.bin", "overlay.bin"):
        if (frame / file).is_file():
            shutil.copyfile(frame / file, control / file)
    (control / "scene.json").write_text(json.dumps(spec))
    return control


def measure(a):
    if quiet.LOCK.read_text().strip() != str(os.getppid()):
        raise RuntimeError("missing lock")
    pre = observation()
    if not a.under_load and any(
        exe != "ffmpeg" or not state.startswith("S") for exe, state, _ in pre.values()
    ):
        return 75
    frame = a.frames / "000001"
    simple = Path("target/cases/Simple")
    flat = Path("target/expanded/ConstantGraph")
    records = []
    if a.group == "cycles":
        with (frame / "cycles-metal.log").open("w") as f:
            subprocess.run(
                [
                    BLENDER,
                    "-b",
                    "--factory-startup",
                    "-Y",
                    "-t",
                    "4",
                    "--python-exit-code",
                    "1",
                    a.source,
                    "-P",
                    HERE / "timed_cycles.py",
                    "--",
                    frame,
                    "64",
                    "6",
                ],
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        records.append(dict(name="Cycles Metal", **json.loads((frame / "cycles-metal-64.json").read_text())))
    else:
        jobs = (
            [
                (a.baseline, simple, False, 128, "previous"),
                (BINARY, simple, False, 128, "simple"),
                (BINARY, flat, False, 128, "constant"),
            ]
            if a.group == "fixed"
            else [
                (BINARY, fixed_comparison(frame), False, 192, "midpoint"),
                (BINARY, frame, False, 192, "interpreted"),
                (BINARY, frame, True, 192, "specialized"),
                (BINARY, frame, "quality", 192, "quality"),
            ]
        )
        jobs = jobs[a.index % len(jobs) :] + jobs[: a.index % len(jobs)]
        for job in jobs:
            records.append(timed(*job))
        if a.group == "fixed":
            assert len({r["sha256"] for r in records if r["name"] != "previous"}) == 1
    post = observation()
    if not a.under_load and pre != post:
        return 75
    (a.frames / f"{a.group}-{a.index}.json").write_text(
        json.dumps(dict(before=pre, after=post, under_load=a.under_load, measurements=records))
    )
    print(a.group, a.index, [(r["name"], r["ms"]) for r in records], flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("frames", type=Path)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--group")
    p.add_argument("--index", type=int)
    p.add_argument(
        "--under-load", action="store_true", help="Label a separate exploratory run under contention"
    )
    a = p.parse_args()
    if a.group:
        sys.exit(measure(a))
    outer = quiet.LOCK.exists() and quiet.LOCK.read_text().strip() == str(os.getppid())
    for i in range(3):
        for group in ["fixed", "graph", "cycles"] if i == 0 else ["fixed", "graph"]:
            cmd = [HERE / "lock.sh", sys.executable, *sys.argv, "--index", str(i), "--group", group]
            for _ in range(60):
                if outer:
                    a.index, a.group = i, group
                    code = measure(a)
                    if code == 75:
                        sys.exit(code)
                else:
                    code = subprocess.run(cmd).returncode
                if code != 75:
                    if code:
                        raise RuntimeError((code, group))
                    break
                time.sleep(2)
            else:
                raise RuntimeError("no quiet window")
