"""Render the same camera/sample budget on Metal. Each process gets a fresh shlock lease."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from gates import assess
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = Path("target/cases")
BINARY = Path("target/release/examples/production")


def tiles(d, count):
    index = 0
    while count:
        with Image.open(d / f"tiles{index}.tga") as im:
            side = im.width // 384
            assert side * 384 == im.width == im.height
            for j in range(min(count, side * side)):
                x, y = 384 * (j % side), 384 * (side - 1 - j // side)
                im.crop((x, y, x + 384, y + 384)).save(
                    d / f"map{index * side * side + j}.png", compress_level=1
                )
        count -= min(count, side * side)
        index += 1


def score(d, tag="neo"):
    a, b = (np.load(d / f"cycles{seed}.npy").astype(float) for seed in (42, 83))
    f = np.fromfile(d / f"{tag}-0.aov", "<u4")
    w, h = map(int, f[:2])
    assert f.size == 2 + w * h * 9 and a.shape == b.shape == (h, w, 3)
    x = f[2 : 2 + w * h * 3].view("<f4").reshape(a.shape).astype(float)
    assert np.isfinite(x).all() and np.isfinite(a).all() and np.isfinite(b).all()
    rms = lambda y: float(np.mean(y * y) ** 0.5)
    error, noise = rms(x - a), rms(b - a)
    # Keep failed black renders visible in the denominator of the gallery.
    # A zero result cannot establish parity, even for a very noisy reference.
    if noise == 0 or (x.max() <= 0 and error < noise):
        raise ValueError("zero reference noise or inconclusive black output")
    return (a, b, x), (error, noise, rms(x - b), rms((x - a).mean((0, 1))))


def render(d, leased=False):
    spec = json.loads((d / "scene.json").read_text())
    ref = json.loads((d / "reference.json").read_text())
    if "view_layer" in ref and ref["view_layer"] != spec.get("view_layer"):
        raise ValueError("reference and snapshot have different view layers")
    tiles(d, spec["tiles"])
    job = dict(
        out=str(d), spp=ref["spp"], seed=117, ref=True, probe=True, tag="neo", height=spec["height"], runs=1
    )
    env = dict(os.environ, NB_ADAPTIVE="0", NB_RENDER_CORE="1", NB_DUMP_AOV=str(d.resolve() / "probe"))
    command = [BINARY, json.dumps(job)]
    if not leased:
        command.insert(0, HERE / "lock.sh")
    proc = subprocess.run(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (d / "metal.log").write_text(proc.stdout)
    if proc.returncode or "Metal retry" in proc.stdout:
        raise RuntimeError(proc.stdout[-2500:])
    (result,) = [json.loads(l[7:]) for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert result["device"] == "metal" and result["denoiser"] == "none" and result["seeds"] == [117]
    digests = {}
    for file in [BINARY, d / "scene.json", d / "cycles42.npy", d / "cycles83.npy", d / "neo-0.aov"]:
        with file.open("rb") as stream:
            digests[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (d / "run.json").write_text(json.dumps(dict(job=job, result=result, sha256=digests)))
    images, _ = score(d)
    result = assess(*images)
    print(
        f"{d.name:18} {result['ratio_42']:.5f} / {result['ratio_83']:.5f} mean {result['energy_pct']:+.3f}% RGB {result['channel_pct']:.3f}% pass {result['passed']}",
        flush=True,
    )
    time.sleep(0.3)


if __name__ == "__main__":
    for name in sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if (p / "scene.json").exists()):
        render(ROOT / name)
