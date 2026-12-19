"""Bounded, leased frame batches for the three product clips. Run from the repo root."""

import os
from pathlib import Path
import subprocess
import sys
import time
from shots import shot


def frames(folder, items, width, spp):
    folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for label, name, t in items:
        path = folder / f"{label}.nb"
        src = shot(name, t)
        if path.exists() and path.read_text() != src:
            raise ValueError(f"Changed scene {path}, choose a new output directory")
        path.write_text(src)
        if not path.with_suffix(".png").exists():
            pending.append(path)
    env = dict(
        os.environ,
        RAYON_NUM_THREADS="4",
        NB_WAVEFRONT="1",
        NB_ADAPTIVE="0",
        NB_RENDER_CORE="1",
        NB_DENOISER="quality",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="55",
    )
    for i in range(0, len(pending), 6):
        batch = pending[i : i + 6]
        print(batch[0], flush=True)
        for _ in range(4):
            job = subprocess.run(
                [
                    sys.executable,
                    "bench/core/quiet.py",
                    "target/release/examples/volume_frames",
                    str(width),
                    str(spp),
                    *batch,
                ],
                env=env,
            )
            if job.returncode != 75:
                break
            time.sleep(1)
        job.check_returncode()
        time.sleep(1)


if __name__ == "__main__":
    names = ["phone", "perfume", "stage"]
    dest = Path(sys.argv[1])
    if sys.argv[2] == "test":
        frames(dest, [(n + str(i), n, t) for n in names for i, t in enumerate([0.0, 0.6, 1.0])], 640, 48)
    else:
        for n in sys.argv[2:]:
            assert n in names
            frames(dest / n, [(f"{i:03d}", n, i / 59) for i in range(60)], 1280, 64)
