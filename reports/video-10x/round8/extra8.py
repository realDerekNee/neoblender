"""Produce eight previously missing reference frames with the same fixed stock executable."""

import hashlib
import json
import os
import subprocess as sp
from time import perf_counter
from pathlib import Path
from PIL import Image
import numpy as np

p = Path(__file__).resolve().parent
e = p.parents[2] / ".experiment"
r = e / "r8"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def reference():
    exe = e / "r2/original"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env["NB_CACHE_DIR"] = str(r / "cache")
    ledger = p / "reference.jsonl"
    for i in [30, 76, 134, 201]:
        for j in range(6):
            dest = r / f"ref-{i}-{j}"
            if ledger.exists() and any(
                row["start"] == i and row["ok"] for row in map(json.loads, ledger.read_text().splitlines())
            ):
                break
            if dest.exists():
                continue
            t = perf_counter()
            job = sp.run(
                [exe, e / "r2/classroom", "1920", "1080", "256", "ref", str(i), "2", dest],
                env=env,
                capture_output=True,
                text=True,
            )
            errors = [
                line[:240]
                for line in job.stderr.splitlines()
                if any(
                    k in line.lower()
                    for k in ("gpu hang", "fallback", "panicked", "metal error", "render failed")
                )
            ]
            ok = not errors and not job.returncode
            hashes = {}
            if ok:
                files = [dest / f"{x:03}.png" for x in (i, i + 1)]
                images = [np.array(Image.open(f).convert("RGB"), "f") for f in files]
                assert all(a.shape == (1080, 1920, 3) and a.std() > 2 for a in images)
                assert np.mean(abs(images[0] - images[1])) > 0.06
                hashes = {f.name: sha(f) for f in files}
            item = dict(
                start=i,
                name=dest.name,
                attempt=j,
                seconds=perf_counter() - t,
                ok=ok,
                code=job.returncode,
                errors=errors,
                program=sha(exe),
                hashes=hashes,
            )
            with ledger.open("a") as out:
                print(json.dumps(item), file=out)
            print(i, j, ok, round(item["seconds"], 3), flush=True)
            if ok:
                break
            if "command buffer" not in job.stderr.lower() and "kIOGPU" not in job.stderr:
                raise RuntimeError(job.stderr[-500:])
        else:
            raise RuntimeError("exhausted reference attempts")


if __name__ == "__main__":
    reference()
