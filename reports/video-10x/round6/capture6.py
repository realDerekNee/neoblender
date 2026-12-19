"""Measure serial cold probe exports. No reference pixels are available to the renderer."""

from pathlib import Path
import hashlib
import json
import os
import subprocess as sp
import sys
from time import perf_counter, strftime

here = Path(__file__).resolve().parent
root = here.parents[2]
tmp = root / ".experiment/r6"
cases = {"classroom": (103, 16, 229), "blind": (16, 201)}
dirs = {"classroom": root / ".experiment/r2/classroom", "blind": root / ".experiment/r4/blind"}
stock = root / ".experiment/r4/original"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(tag, scene, i, spp, radius, variant):
    folder = tmp / tag
    folder.mkdir(exist_ok=True)
    binary = stock if variant == "stock" else tmp / "transport"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env["NB_CACHE_DIR"] = str(tmp / "cache")
    args = [binary, dirs[scene], "1920", "1080", str(spp)]
    if variant == "stock":
        args += ["fine", str(i), "1"]
    else:
        env.update(NB_ANIM_TRANSPORT=f"{radius},{variant}", NB_ANIM_SHOT_SPAN=f"{i},1")
        args += ["video", "0", "240"]
    ledger = here / (tag + ".jsonl")
    history = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    earlier = [row for row in history if row["scene"] == scene and row["frame"] == i]
    assert all(row["errors"] for row in earlier)
    for attempt in range(len(earlier), 5):
        dest = folder / f"{scene}-{i:03}-{attempt}.mp4"
        log = dest.with_suffix(".log")
        rgba = dest.with_suffix(".rgba")
        if variant != "stock":
            env["NB_ANIM_TRANSPORT_RGBA"] = str(rgba)
        assert not log.exists()
        print(strftime("%T"), tag, dest.name, flush=True)
        t0 = perf_counter()
        with log.open("w") as f:
            job = sp.run(args + [dest], stdout=sp.PIPE, stderr=f, text=True, env=env, cwd=root)
        elapsed = perf_counter() - t0
        lines = log.read_text().splitlines()

        def entries(prefix):
            return [json.loads(line[len(prefix) :]) for line in lines if line.startswith(prefix)]

        result = json.loads(job.stdout) if job.returncode == 0 else {}
        events = entries("transport ")
        errors = [
            s[:500]
            for s in lines
            if any(
                k in s.lower()
                for k in [
                    "panicked",
                    "render failed",
                    "gpu hang",
                    "metal error",
                    "fallback",
                    "transport error",
                    "err` value:",
                ]
            )
        ]
        if job.returncode or result.get("frames") != 1 or (variant != "stock" and len(events) != 1):
            errors.append("incomplete export")
        row = dict(
            tag=tag,
            scene=scene,
            frame=i,
            attempt=attempt,
            variant=variant,
            spp=spp,
            radius=radius,
            program=sha(binary),
            name=dest.name,
            seconds=elapsed,
            code=job.returncode,
            errors=errors,
            output=result,
            events=events,
        )
        if not errors:
            raw = sp.check_output(
                ["ffmpeg", "-v", "error", "-xerror", "-i", dest, "-pix_fmt", "gray", "-f", "rawvideo", "-"]
            )
            if len(raw) != 1920 * 1080 or max(raw) - min(raw) < 10:
                errors.append("invalid image")
            row["sha256"] = sha(dest)
            if variant != "stock":
                assert rgba.stat().st_size == 1920 * 1080 * 4
                row["rgba"] = sha(rgba)
        row["wall"] = perf_counter() - t0
        with (here / (tag + ".jsonl")).open("a") as f:
            print(json.dumps(row), file=f)
        print("TIME", round(row["wall"], 3), errors[:2], events[-1:] if events else "", flush=True)
        if not errors:
            return
        if not any("kIOGPU" in line or "command buffer" in line.lower() for line in lines):
            raise RuntimeError(log)
    raise RuntimeError("too many failures")


if __name__ == "__main__":
    tag, spp, radius, variant = sys.argv[1:5]
    assert tag.isidentifier()
    subset = sys.argv[5] if len(sys.argv) > 5 else "all"
    assert subset in ("all", "first", "rest", "retry")
    assert (here / (tag + ".jsonl")).exists() == (subset in ("rest", "retry"))
    for scene, ids in cases.items():
        for i in ids:
            if (subset == "first" and i != 103) or (subset == "rest" and i == 103):
                continue
            record(tag, scene, i, int(spp), int(radius), variant)
