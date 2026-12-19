"""Alternating release executables, identical fixed-material snapshots, no denoising."""

from pathlib import Path
import json
import os
import shutil
import sys
import subprocess
import hashlib

from render import HERE, ROOT, BINARY

sys.path.insert(0, str(HERE.parent / "core"))
import quiet


def check_competition():
    """Tolerate a sleeping ffmpeg only when its CPU clock is unchanged throughout a pair."""
    busy = quiet.competing()
    if any(name != "ffmpeg" for pid, name in busy):
        raise RuntimeError(f"competing renderer {busy}")
    idle = {}
    for pid, name in busy:
        state, cpu = subprocess.check_output(["ps", "-p", pid, "-o", "state=,time="], text=True).split()
        if not state.startswith("S"):
            raise RuntimeError(f"active {name}")
        idle[pid] = cpu
    return idle


def main():
    if not quiet.LOCK.exists() or quiet.LOCK.read_text().strip() != str(os.getppid()):
        raise RuntimeError("run under bench/material_nodes/lock.sh")
    base = Path("target/baseline")
    assert base.exists()
    temp = Path("target/simple_bench")
    temp.mkdir(exist_ok=True)
    src = ROOT / "Simple"
    shutil.copyfile(src / "geometry.bin", temp / "geometry.bin")
    rows = []
    for name, params in [
        ("dielectric", {}),
        ("metal", {"metallic": 1.0}),
        ("glass", {"transmission": 1.0, "roughness": 0.18}),
    ]:
        spec = json.loads((src / "scene.json").read_text())
        spec.update(width=512, height=512)
        mat = next(iter(spec["materials"].values()))
        assert "node_graph" not in mat
        mat.update(params)
        (temp / "scene.json").write_text(json.dumps(spec))
        digest = None
        for pair in range(4):
            for binary in [base, BINARY] if pair % 2 == 0 else [BINARY, base]:
                job = dict(out=str(temp), height=512, seed=117, spp=32, ref=True, runs=4, tag="speed")
                env = dict(os.environ, NB_ADAPTIVE="0", NB_RENDER_CORE="1")
                idle = check_competition()
                log = subprocess.check_output(
                    [binary, json.dumps(job)], env=env, text=True, stderr=subprocess.STDOUT
                )
                assert not quiet.discard_reason(log) and check_competition() == idle
                (result,) = [json.loads(l[7:]) for l in log.splitlines() if l.startswith("RESULT ")]
                assert result["device"] == "metal" and result["denoiser"] == "none"
                image = hashlib.sha256((temp / "speed.png").read_bytes()).hexdigest()
                if digest:
                    assert digest == image
                digest = image
                rows.append(dict(name=name, pair=pair, binary=binary.name, idle=idle, sha256=image, **result))
                print(name, pair, binary.name, result["ms"], flush=True)
                (temp / "timing.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
