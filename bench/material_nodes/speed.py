"""Compare production binaries in alternating pairs. Claim the GPU per pair."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from render import HERE, ROOT, BINARY

sys.path.insert(0, str(HERE.parent / "core"))
import quiet

BASE = Path("target/baseline")
TEMP = Path("target/simple_bench")
MATERIALS = {
    "dielectric": {},
    "metal": {"metallic": 1.0},
    "glass": {"transmission": 1.0, "roughness": 0.18},
}
PAIRS = 8


def observation():
    """Record process state without command arguments. Allow a fully sleeping encoder."""
    result = {}
    for pid, name in quiet.competing():
        try:
            state, cpu = subprocess.check_output(["ps", "-p", pid, "-o", "state=,time="], text=True).split()
        except (ValueError, subprocess.CalledProcessError):
            continue
        result[pid] = [name, state, cpu]
    return result


def run_pair(name, pair):
    if not quiet.LOCK.exists() or quiet.LOCK.read_text().strip() != str(os.getppid()):
        raise RuntimeError("a timed pair must run under lock.sh")
    before = observation()
    if any(exe != "ffmpeg" or not state.startswith("S") for exe, state, _ in before.values()):
        print("busy", before, flush=True)
        return 75
    spec = json.loads((ROOT / "Simple" / "scene.json").read_text())
    spec.update(width=512, height=512)
    (mat,) = spec["materials"].values()
    assert "node_graph" not in mat
    mat.update(MATERIALS[name])
    (TEMP / "scene.json").write_text(json.dumps(spec))
    rows = []
    for binary in [BASE, BINARY] if pair % 2 == 0 else [BINARY, BASE]:
        job = dict(out=str(TEMP), height=512, seed=117, spp=32, ref=True, runs=6, tag="speed")
        env = dict(os.environ, NB_ADAPTIVE="0", NB_RENDER_CORE="1")
        log = subprocess.check_output([binary, json.dumps(job)], env=env, text=True, stderr=subprocess.STDOUT)
        assert not quiet.discard_reason(log), log[-1024:]
        after = observation()
        if before != after:
            print("discard", before, after, flush=True)
            return 75
        (result,) = [json.loads(l[7:]) for l in log.splitlines() if l.startswith("RESULT ")]
        assert result["device"] == "metal" and result["denoiser"] == "none" and result["seeds"] == [117] * 6
        image = hashlib.sha256((TEMP / "speed.png").read_bytes()).hexdigest()
        rows.append(dict(name=name, pair=pair, binary=binary.name, idle=before, sha256=image, **result))
    (TEMP / "pair.json").write_text(json.dumps(rows))
    return 0


def main():
    assert BASE.exists() and BINARY.exists()
    TEMP.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "Simple" / "geometry.bin", TEMP / "geometry.bin")
    rows = []
    for pair in range(PAIRS):
        for name in MATERIALS:
            start = time.monotonic()
            while True:
                status = subprocess.run(
                    [HERE / "lock.sh", sys.executable, __file__, name, str(pair)]
                ).returncode
                if status != 75:
                    if status:
                        raise RuntimeError(f"timing pair failed: {status}")
                    break
                if time.monotonic() - start > 180:
                    raise RuntimeError("no uncontended window")
                time.sleep(2)
            rows.extend(json.loads((TEMP / "pair.json").read_text()))
            assert len({r["sha256"] for r in rows if r["name"] == name}) == 1, "fixed-material image changed"
            print(name, pair, [(r["binary"], r["ms"]) for r in rows[-2:]], flush=True)
            (TEMP / "timing.json").write_text(json.dumps(rows, indent=2))
            time.sleep(0.2)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(run_pair(sys.argv[1], int(sys.argv[2])))
    main()
