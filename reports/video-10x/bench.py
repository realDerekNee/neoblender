"""Run from the repository root. See README.md for builds and the full protocol."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / ".experiment"
BASE = SCRATCH / "stock-v1"
NEW = ROOT / "target/release/examples/shot_bench"
W, H, N = 768, 432, 240


def clean():
    return {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_", "REF_FRAME"))}


def reference(scene):
    return SCRATCH / f"{scene}-reference.rgba"


def mp4(scene, key):
    return SCRATCH / f"{scene}-{key}.mp4"


def run(scene, key, label):
    env = clean()
    mode = "video"
    program = BASE
    if key == "ref":
        mode, spp = "reference", 256
    elif key.startswith("k"):
        k, spp, scale = key[1:].split("-")
        env.update(NB_ANIM_SHOT=k, NB_ANIM_SHOT_SCALE=scale)
        program = NEW
    else:
        assert key[0] in "dic"
        if key.startswith("c"):  # New build with shot rendering disabled
            program = NEW
        mode = "independent" if key[0] == "i" else "video"
        spp = int(key[1:])
    dest = reference(scene) if mode == "reference" else mp4(scene, key)
    stress = label.startswith("stress")
    if stress:
        dest = dest.with_name("stress-" + dest.name)
    partial = dest.with_stem(dest.stem + "-partial")
    args = [str(program), scene, str(W), str(H), str(N), str(spp), mode, str(partial)]
    start = time.perf_counter_ns()
    proc = sp.run(args, env=env, capture_output=True, cwd=ROOT, text=True)
    ms = (time.perf_counter_ns() - start) * 1e-6
    if proc.returncode:
        print(scene, key, proc.stderr, file=sys.stderr, flush=True)
        if "GPU" in proc.stderr and key != "ref":
            with (SCRATCH / "failed-trials.log").open("a") as f:
                print(scene, label, key, ms, proc.stderr, file=f)
            return False
        raise RuntimeError(proc.stderr)
    partial.replace(dest)
    row = dict(json.loads(proc.stdout), key=key, label=label, process_ms=ms)
    for line in proc.stderr.splitlines():
        if line.startswith("shot "):
            row.update(json.loads(line[5:]))
        else:
            print(line, file=sys.stderr)
    assert ("anchors" in row) == key.startswith("k")
    assert row["frames"] == N and row["static_reuse"] == 0
    row["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(scene, label, key, round(ms), "ms", round(row["export_ms"]), "export",
          row.get("misses", "-"), "misses", flush=True)
    with (SCRATCH / ("stress.jsonl" if stress else "runs.jsonl")).open("a") as f:
        print(json.dumps(row), file=f)
    return True


def truth(scene):
    import numpy as np
    file = reference(scene)
    assert file.stat().st_size == W * H * 4 * N
    return np.memmap(file, "uint8", "r", shape=(N, H, W, 4))[..., :3]


def decode(file):
    import numpy as np
    out = sp.check_output(["ffmpeg", "-v", "error", "-i", file, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(out, dtype=np.uint8).reshape(N, H, W, 3)


def luma(rgb):
    return .2126 * rgb[..., 0] + .7152 * rgb[..., 1] + .0722 * rgb[..., 2]


def ssim(x, y):
    from scipy.ndimage import gaussian_filter
    def blur(a):
        return gaussian_filter(a, 1.5, radius=5)[5:-5, 5:-5]
    u, v = blur(x), blur(y)
    a, b = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    contrast = 2 * (blur(x*y) - u*v) + b
    spread = blur(x*x) - u*u + blur(y*y) - v*v + b
    return (((2*u*v + a) * contrast) / ((u*u + v*v + a) * spread)).mean(dtype="float64")


def measure(scene, key):
    import numpy as np
    raw = truth(scene)
    frames = decode(mp4(scene, key))
    records = []
    prev = None
    # All frames, unrounded RGB, full range. Mean of per-frame PSNRs.
    for i in range(N):
        rgb, ref = frames[i].astype("f"), raw[i].astype("f")
        x, y = luma(rgb), luma(ref)
        residual = x - y
        mse = ((rgb - ref)**2).mean(dtype=np.float64)
        db = 10 * np.log10(255**2 / mse)
        tm = np.abs(residual - prev).mean(dtype=np.float64) if i else None
        records.append([i, db, ssim(x, y), tm, np.abs(residual).mean(dtype=np.float64)])
        prev = residual
    dst = SCRATCH / f"{scene}-{key}.csv"
    with dst.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "psnr_db", "ssim_y", "temporal_mae_y", "mae_y"])
        writer.writerows(records)
    scores = np.array(records, dtype=np.float64)
    _, db, sim, tm, mae = scores.T
    summary = dict(scene=scene, key=key, psnr=db.mean(), ssim=sim.mean(),
                   tmae=tm[1:].mean(), p95_tmae=np.percentile(tm[1:], 95),
                   min_psnr=db.min(), min_frame=int(db.argmin()), min_ssim=sim.min(),
                   mae=mae.mean(), unique=len({hash(f.tobytes()) for f in frames}))
    (SCRATCH / f"{scene}-{key}.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    SCRATCH.mkdir(exist_ok=True)
    action, scene, *keys = sys.argv[1:]
    if action == "stress":
        assert scene == "both"
        for i in range(20):
            for s, k in [("interior", "k3-10-1.3"), ("perfume", "k1-12-1.0")]:
                run(s, k, f"stress{i+1}")
    elif action == "measure":
        for key in keys:
            measure(scene, key)
    elif action in ("run", "trials"):
        for i in range(3 if action == "trials" else 1):
            label = f"trial{i+1}" if action == "trials" else "sweep"
            for key in (keys if i % 2 == 0 else reversed(keys)):
                for attempt in range(3):
                    if run(scene, key, label):
                        break
                else:
                    raise RuntimeError(f"{scene} {key} failed repeatedly")
    else:
        raise SystemExit("use run, trials, measure or stress")
