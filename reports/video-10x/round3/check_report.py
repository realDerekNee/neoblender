"""Read-only audit of the published tables and movies, without scene caches or a GPU."""

import csv
import hashlib
from math import isclose
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
jobs = {
    "classroom-fast": "classroom-new.mp4",
    "classroom-detail": "classroom-detail.mp4",
    "monster-film": "monster-new.mp4",
    "duo-check": "duo-new.mp4",
}
pairs = {"main": [16, 59, 103, 146, 187, 229], "extra": [30, 76, 134, 201]}


def read(name):
    with (here / name).open() as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matches(actual, expected):
    assert isclose(actual, float(expected), abs_tol=1e-8), (actual, expected)


def images(scene, method):
    records = read(f"{scene}-frames.csv")
    scores = read(f"{scene}-quality.csv")
    groups = ["main"] if scene == "classroom" else ["main", "extra"]
    good = True
    for group in groups:
        ids = sorted(i + j for i in pairs[group] for j in (0, 1))
        for k in ["base", method]:
            subset = [r for r in records if r["method"] == k and r["group"] == group]
            assert sorted(int(r["frame"]) for r in subset) == ids
            second = [int(r["frame"]) for r in subset if r["tmae"]]
            assert sorted(second) == ids[1::2]
            (row,) = [r for r in scores if r["method"] == k and r["group"] == group]
            quality = {}
            for field in ("psnr", "ssim", "tmae"):
                quality[field] = mean(float(r[field]) for r in subset if r[field])
                matches(quality[field], row[field])
            if k == "base":
                base = quality
        passed = (
            quality["psnr"] >= max(38.51 if scene == "classroom" else 0, base["psnr"] - 0.30)
            and quality["ssim"] >= base["ssim"] - 0.003
            and quality["tmae"] <= base["tmae"] * 1.10
        )
        assert passed == (row["meets"] == "True")
        good &= passed
    return good


def verify():
    media = read("media.csv")
    assert sorted(str(f.relative_to(here)) for f in here.rglob("*.mp4")) == sorted(r["path"] for r in media)
    for row in media:
        path = here / row["path"]
        assert (path.stat().st_size, digest(path)) == (int(row["bytes"]), row["sha256"]), path
        assert [int(row[k]) for k in ("width", "height", "nb_frames")] == [1920, 1080, 240]
        assert row["avg_frame_rate"] == "24/1" and float(row["duration"]) == 10
    originals = {r["scene"]: r for r in read("stock.csv")}
    for scene, r in originals.items():
        src = (
            here / "sources/duo-64.mp4"
            if scene == "duo"
            else here.parent / "production/sources" / f"{scene}-fine64.mp4"
        )
        assert digest(src) == r["sha256"]
    deliveries = {r["method"]: r for r in read("deliveries.csv")}
    attempts = read("attempts.csv")
    passes = []
    for key, file in jobs.items():
        job = deliveries[key]
        scene = job["scene"]
        assert digest(here / "sources" / file) == job["sha256"]
        rows = [r for r in attempts if r["method"] == key]
        accepted = [r for r in rows if r["accepted"] == "True"]
        failed = [r for r in rows if r["accepted"] == "False"]
        frames = [int(r["frame"]) + i for r in accepted for i in range(int(r["count"]))]
        assert sorted(frames) == list(range(240))
        assert len(failed) == int(job["retries"])
        matches(sum(float(r["clock"]) for r in failed), job["failed"])
        matches(sum(float(r["process"]) for r in accepted), job["render"])
        assert sum(float(r["clock"]) for r in rows) <= float(job["wall"])
        for r in failed:
            (retry,) = [v for v in accepted if v["frame"] == r["frame"]]
            assert r["content"] == retry["content"]
            assert int(retry["reused"]) >= int(r["saved"])
        ratio = float(originals[scene]["wall"]) / float(job["wall"])
        clean = float(originals[scene]["success"]) / float(job["wall"])
        matches(ratio, job["ratio"])
        matches(clean, job["ratio_vs_clean"])
        quality = images(scene, key)
        if quality and ratio >= 10:
            passes.append(scene)
        print(f"{key:18} {len(failed)} retries   {ratio:.3f}x   clean {clean:.3f}x   quality {quality}")
    print(f"{len(set(passes))} / {len(originals)} scenes pass. {len(media)} media hashes verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Re-run without -O: verification needs assertions.")
    verify()
