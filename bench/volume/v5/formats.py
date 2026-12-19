"""Batch a few independent full-resolution comparisons under one short lease."""

from pathlib import Path
import shutil, sys, os
from references import base, frames, names
from lease import run, examples
from variants import film
from evidence import load
import movie

counts = dict(phone=640, stage=112)
glass = 176
batch = dict(phone=6, stage=5, perfume=3)


def forward():
    exe = Path((base / "fastbin").read_text())
    d = base / "rays"
    log = run(
        [exe, "consume_forward_rays", "--ignored", "--nocapture", "--test-threads=1"],
        d / "comparison.log",
        NB_EVENT_FOLDER=str(d),
        BENCH_DEVICE="cpu",
        DENOISE="0",
    )
    print(log[-500:], flush=True)


def save(name):
    folder = base / name
    folder.mkdir(exist_ok=True, parents=True)
    for f in ("gpu_bench", "volume_frames", "volume_ir"):
        assert not (folder / f).exists()
        shutil.copy2(examples / f, folder / f)
    shutil.copy2("crates/neoblender-render/src/metal_pt.metal", folder / "metal_pt.metal")


def study(name, group, spp=208):
    d = base / name
    movie.examples = d
    if not group:
        group = ["perfume", "crescent", "lantern", "kite", "rose_feet", "flask"]

    def source(n):
        return (Path("target/vol3/film") if n == "flask" else film) / n / "035.nb"

    for i in range(0, len(group), 3):
        sub = group[i : i + 3]
        target = d / "study" / sub[0]
        if not (target / "cost.jsonl").is_file():
            movie.render(target, [(n, source(n).read_text()) for n in sub], spp)
        rows = load(target / "cost.jsonl")
        assert [k["name"] for k in rows] == sub
        for n in sub:
            out = d / n
            out.mkdir(exist_ok=True)
            assert (target / f"{n}.nb").read_bytes() == source(n).read_bytes()
            for ext in ("nb", "png"):
                shutil.copy2(target / f"{n}.{ext}", out / ("035." + ext))


def take(name, scenes, all_frames=False):
    d = base / name
    movie.examples = d
    for n in scenes:
        folder = d / n
        costs = folder / "cost.jsonl"
        prev = load(costs) if costs.exists() else []
        done = {int(x["name"]) + 1 for x in prev}
        assert all(
            x["spp"] == counts.get(n, glass) and (folder / (x["name"] + ".png")).exists() for x in prev
        )
        indices = [i for i in (range(1, 61) if all_frames else frames) if i not in done]
        for i in range(0, len(indices), batch[n]):
            items = [
                (f"{j-1:03d}", (film / n / f"{j-1:03d}.nb").read_text()) for j in indices[i : i + batch[n]]
            ]
            movie.render(folder, items, counts.get(n, glass), n == "phone", minimum=80)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "forward":
        forward()
    elif mode == "save":
        save(sys.argv[2])
    elif mode == "regression":
        movie.examples = base / sys.argv[2]
        for n in ("crescent", "lantern", "kite", "rose_feet"):
            target = movie.examples / n
            if not (target / "cost.jsonl").exists():
                movie.render(target, [("035", (film / n / "035.nb").read_text())], glass)
    elif mode == "study":
        study(sys.argv[2], sys.argv[3:], int(os.getenv("STUDY_SPP", 208)))
    elif mode in ("frames", "all"):
        take(sys.argv[2], sys.argv[3:] or names, mode == "all")
    else:
        raise ValueError(mode)
