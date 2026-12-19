"""Locked 64 spp first-frame comparison for a previously scored official demo."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import render
from demo import BLENDER, HERE
from gates import assess
from performance import timed
from speed import observation, quiet


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(source, scored, output):
    if quiet.LOCK.read_text().strip() != str(os.getppid()):
        raise RuntimeError("run inside lock.sh")
    manifest = json.loads((scored / "source.json").read_text())
    meta = json.loads((scored / "run.json").read_text())
    spec = json.loads((scored / "scene.json").read_text())
    assert spec["frame"] == 1 and spec["height"] == manifest["height"] and manifest["spp"] == 64
    assert manifest["sha256"] == digest(source)
    same_build = meta["sha256"]["production"] == digest(render.BINARY)
    (a, b, x), (_, noise, _, _) = render.score(scored)
    output.mkdir(exist_ok=True, parents=True)
    before = observation()
    with tempfile.TemporaryDirectory(dir=Path("target")) as tmp:
        frame = Path(tmp)
        for name in ("reference.json", "cycles42.npy", "cycles83.npy"):
            shutil.copyfile(scored / name, frame / name)

        def blender(script, args, log):
            cmd = [
                BLENDER,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "4",
                "--python-exit-code",
                "1",
                source,
                "-P",
                HERE / script,
                "--",
                *args,
            ]
            start = time.perf_counter()
            with (output / log).open("w") as f:
                subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, timeout=150)
            return 1000 * (time.perf_counter() - start)

        capture = blender("external.py", ["capture", frame, "64", str(spec["height"])], "snapshot.log")
        snap = json.loads((frame / "scene.json").read_text())
        assert all(
            spec[k] == snap[k] for k in ("width", "height", "frame", "triangles", "materials", "camera")
        )
        render.tiles(frame, spec["tiles"])
        neo = timed(render.BINARY, frame, False, spec["height"], "general")
        render.render(frame, leased=True)
        (_, _, repeat), _ = render.score(frame)
        diff = float(np.max(np.abs(repeat - x)))
        if same_build:
            np.testing.assert_allclose(repeat, x, atol=1.0e-5, rtol=1.0e-5)
        shutil.copyfile(frame / "neo-0.aov", output / "neo-0.aov")
        shutil.copyfile(frame / "run.json", output / "run.json")
        blender("timed_cycles.py", [output, "64", "6", str(spec["height"])], "cycles.log")
    after = observation()
    busy = before != after or any(
        exe != "ffmpeg" or not state.startswith("S") for exe, state, _ in before.values()
    )
    cycles = json.loads((output / "cycles-metal-64.json").read_text())
    assert cycles["samples"] == 64 and cycles["seed"] == 117 and cycles["devices"]
    y = np.load(output / "cycles-metal-64.npy", allow_pickle=False)
    assert a.shape == b.shape == x.shape == y.shape

    def summary(data, img):
        assert len(data["ms"]) == 6 and min(data["ms"]) > 0
        return dict(
            first_ms=data["ms"][0],
            warm_ms=statistics.median(data["ms"][1:]),
            error=float(np.mean((img - a) ** 2) ** 0.5),
            **assess(a, b, img),
        )

    record = {
        "source": manifest,
        "neo": neo,
        "cycles": cycles,
        "competing": busy,
        "before": before,
        "after": after,
        "noise": noise,
        "capture_ms": capture,
        "same_build": same_build,
        "repeat_max": diff,
        "summary": {"Neo": summary(neo, repeat), "Cycles": summary(cycles, y)},
    }
    (output / "demo-timing.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record["summary"]), "competing", busy, "noise", noise, "repeat", diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "scored", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    main(args.source, args.scored, args.output)
