"""Metal checks for instance queries, mixed closures, shadow depth and bump scale.

Run under the shared GPU FIFO. An optional older binary runs against the
same freshly exported programs and geometry to check equivalence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sysconfig

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
CURRENT = ROOT / "target/release/examples/instanced"
WIDTH, HEIGHT, SPP = 320, 180, 8


def check(folder, blender, baseline=None):
    folder.mkdir(parents=True, exist_ok=False)
    inputs = folder / "inputs"
    inputs.mkdir()
    command = [blender, "-b", "--factory-startup", "-Y", "-t", "4", "--python-exit-code", "1"]
    env = dict(os.environ, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1",
               NB_CLAMP_INDIRECT="1", NB_PHYSICS_REFERENCE="0", INTEGRATED_FOOTPRINT="1")

    def run(name, args):
        path = folder / (name + ".log")
        with path.open("x") as log:
            subprocess.run(args, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        output = path.read_text()
        if "Metal retry" in output or "GPU Hang" in output:
            raise RuntimeError("GPU recovery during query test")
        return [json.loads(line[7:]) for line in output.splitlines() if line.startswith("RESULT ")]

    run("build", command + ["-P", BENCH / "integrated/instance_query_fixture.py", "--", inputs])
    results, films = {}, {}
    mixed = ("toward", "away", "short", "wide")
    budgets = ("budget2", "budget3")
    scaled = ("bump1", "bump4")
    for name in ("global", "local", "narrow", "paired", "alpha", *mixed, *budgets, *scaled):
        out = folder / name
        out.mkdir()
        cfg = dict(scene=name, blend=str(inputs / f"{name}.blend"), height=HEIGHT, out=str(out),
                   profile="scene", view_layer="ViewLayer", bulk_mesh=True, edits=None, seal=False,
                   pillow=sysconfig.get_paths()["purelib"])
        capture, = run(name + "-capture", command + [
            "-P", BENCH / "integrated/compat/instance_entry.py", "-P", BENCH / "huge/instanced.py",
            "--", json.dumps(cfg),
        ])

        def trace(binary, tag):
            data, = run(name + "-" + tag, [binary, out, str(SPP), "17431", "1", tag])
            if not (data["metal_rt"] and data["spp"] == SPP and data["seed"] == 17431):
                raise ValueError("invalid query test configuration")
            if name not in (*mixed, "alpha", *budgets, *scaled) and not data["material_queries"]:
                raise ValueError("missing instance material queries")
            raw = np.fromfile(out / f"{tag}-0.film", "<f4").reshape(HEIGHT, WIDTH, -1) / SPP
            if not np.isfinite(raw).all() or (name != "budget2" and raw[:, :, :3].max() <= 0):
                raise ValueError("empty or nonfinite test output")
            return raw

        pixels = trace(CURRENT, "current")
        films[name] = pixels[:, :, 8:11] if name in ("toward", "away") else pixels[:, :, :3]
        row = dict(sha256=hashlib.sha256(pixels).hexdigest(), stats=capture["stats"])
        results[name] = row
        if name == "alpha":
            checks = pixels[8:-8, 8:-8][:, :, [0, 3, 4, 8, 9, 10]]
            np.testing.assert_allclose(checks, 0.25, atol=2e-5)
            row["max_coverage_error"] = float(abs(checks - 0.25).max())
        elif name in budgets:
            center = films[name][8:-8, 8:-8]
            row["mean"] = float(center.mean())
            if name == "budget2":
                np.testing.assert_allclose(center, 0.0, atol=2e-5)
            elif row["mean"] < 0.1:
                raise ValueError("transparent shadow lost the last allowed crossing")
        elif baseline and name not in (*mixed, *scaled):
            old = trace(baseline, "baseline")
            row["max_change"] = float(abs(old - pixels).max())
            np.testing.assert_allclose(pixels, old, rtol=1e-5, atol=2e-5)
    for x, y in (("toward", "away"), ("short", "wide"), scaled):
        if np.ptp(films[x]) <= 0:
            raise ValueError(f"empty signal for {x}")
        np.testing.assert_allclose(films[x], films[y], rtol=1e-5, atol=2e-5)
        results[x + "-" + y] = float(abs(films[x] - films[y]).max())
    for x, y in (("global", "local"), ("local", "narrow"), ("global", "paired")):
        delta = float(abs(films[x] - films[y]).mean())
        if delta < 1e-5:
            raise ValueError(f"{x} and {y} should differ")
        results[x + "-" + y] = delta
    (folder / "checks.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.output.resolve(), args.blender, args.baseline), indent=2))
