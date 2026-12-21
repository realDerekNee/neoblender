"""Tiny Metal ideal-guide regression. Use the shared FIFO, never a product scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

SCENE = Path(__file__).with_name("guide_layers.nb").resolve()
SIZES = {"api": (257, 259), "shader": (89, 69)}
BAD = re.compile(
    r"MTLCommandBufferError|GPU hang|kIOGPU|Metal retry|CPU fallback|"
    r"validation (?:error|failure)|out.of.bounds|invalid (?:resource|buffer)|"
    r"faulted|GPU reset|assertion .* failed", re.I
)


def flags(level, lanes, bounded):
    values = dict(
        MTL_DEBUG_LAYER=1, NB_GUIDE_COMPACT=lanes, NB_RENDER_CORE=0, NB_CORE_TRACE=0,
        NB_WAVEFRONT=1, NB_DEBUG=1, NB_ADAPTIVE=0, NB_DEVICE="gpu", BENCH_REQUIRE_GPU=1,
        BENCH_DEVICE="gpu", DENOISE=1, NB_BENCH_LINEAR=1, NB_DENOISER="quality",
        NB_OIDN_DEVICE="metal", NB_OIDN_PREFILTER="accurate", SEED=9181,
        NB_SCENE_TRANSPORT="0.0,10.0,1.0,12,4,4,12,0,8",
    )
    if level == "shader":
        values.update(
            MTL_SHADER_VALIDATION=1, MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1,
            MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1, MTL_SHADER_VALIDATION_DUMP_PIPELINES=1,
        )
    if bounded:
        values["NB_GUIDE_BOUNDED"] = 1
    return values


def inspect(folder, level, lanes, bounded):
    # Recheck both cold and warm dispatches. A green exit without a guide
    # (e.g. a material or renderer fallback) is not a useful regression.
    w, h = SIZES[level]
    log = (folder / "log").read_text(errors="replace")
    request = json.loads((folder / "request.json").read_text())
    args = request["args"]
    if (len(args) != 8 or args[1] != "still" or Path(args[2]).name != SCENE.name
            or args[3:7] != [str(w), str(h), "4", "2"]):
        raise ValueError(f"{folder}: unexpected scene or draw parameters")
    if request["flags"] != flags(level, lanes, bounded) or BAD.search(log):
        raise ValueError(f"{folder}: validation failure or wrong controls")
    if not re.search(r"Metal API Validation Enabled", log, re.I):
        raise ValueError(f"{folder}: Metal debug layer not confirmed")
    # MTL_SHADER_VALIDATION reports "Metal GPU Validation Enabled" on this
    # runtime. The API banner alone must not qualify a shader-validation test.
    if level == "shader" and not re.search(r"Metal (GPU|Shader) Validation Enabled", log, re.I):
        raise ValueError(f"{folder}: Metal shader validation not confirmed")
    summaries = (json.loads(line) for line in log.splitlines() if line.startswith("{"))
    summary, = [s for s in summaries if s.get("mode") == "still"]
    if (summary["device"], summary["w"], summary["h"], summary["spp"], summary["denoiser"]) != (
        "metal", w, h, 4, "oidn-quality-metal"
    ):
        raise ValueError(f"{folder}: wrong device, image or denoiser")
    cap = 8192 if bounded else 32768
    rows = cap // w
    expected = (h + rows - 1) // rows
    pattern = f"nb: guide commands={expected} pixel_cap={cap} "
    if log.count(pattern) != 2 or log.count("nb: guide commands=") != 2:
        raise ValueError(f"{folder}: expected {expected} guide commands per draw")
    if log.count("nb: bounded guides") != 2 * bounded or (
        bounded and log.count(f"nb: bounded guides samples=8 lanes={lanes} inflight=1") != 2
    ):
        raise ValueError(f"{folder}: wrong guide mode")
    path, = folder.glob("*.f32")
    data = np.fromfile(path, dtype="<f4").reshape(h, w, 3)
    if not np.isfinite(data).all() or data.max() <= 0:
        raise ValueError(f"{folder}: empty or non-finite image")
    return data, hashlib.sha256(path.read_bytes()).hexdigest()


def draw(binary, folder, level, lanes, bounded):
    from locked import locked

    w, h = SIZES[level]
    folder.mkdir(parents=True)
    opts = flags(level, lanes, bounded)
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("NB_", "HB_", "MTL_", "BENCH_", "DENOISE", "SEED")
    )}
    env.update({k: str(v) for k, v in opts.items()})
    env.update(NEOBLENDER_DAEMON="0", NB_BENCH_STOP_ON_RESET="1")
    args = list(map(str, (binary, "still", SCENE, w, h, 4, 2, folder)))
    request = dict(args=args, flags=opts, sha=hashlib.sha256(binary.read_bytes()).hexdigest())
    (folder / "request.json").write_text(json.dumps(request, indent=2))
    with (folder / "log").open("w") as stream:
        result = locked(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
    result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if bool(args.before) != bool(args.candidate):
        parser.error("supply both binaries to run, or neither to verify existing logs")
    for level in SIZES:
        for lanes in (0, 4):
            images = []
            for tag, binary in (("before", args.before), ("after", args.candidate)):
                folder = args.out.resolve() / tag / f"{level}-{lanes}"
                if binary:
                    draw(binary.resolve(), folder, level, lanes, tag == "after")
                image, digest = inspect(folder, level, lanes, tag == "after")
                print(tag, level, lanes, digest, flush=True)
                images.append(image)
            # Compare within the same lane count. The two reductions have
            # different floating point addition orders.
            np.testing.assert_allclose(*images, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    main()
