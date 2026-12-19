"""Check all delivered frames and their temporal residuals. Diagnostic references are never timed."""

import csv
import json
import subprocess as sp
import sys
from contextlib import ExitStack

import numpy as np
from locked import ROOT
from phone import control, out, psnr, rgb
from stills import digest


def video(ctx, movie):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        movie,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    return ctx.enter_context(sp.Popen(cmd, stdout=sp.PIPE))


def get(reader):
    return (
        np.frombuffer(reader.stdout.read(1920 * 1080 * 3), np.uint8)
        .reshape(1080, 1920, 3)
        .astype(np.float32)
    )


def main(source):
    common = source == "cycles"
    refs = out / "r256" if common else ROOT.parent / "nb-video-denoise/target/.data/gt-256-phone"
    meta = out / "temporal.json"
    assert digest(out / "temporal.mp4") == json.loads(meta.read_text())["movie_sha256"]
    if not common:
        rows = [
            json.loads(x) for x in refs.with_suffix(".log").read_text().splitlines() if x.startswith("{")
        ]
        assert sorted(x["frame"] for x in rows) == list(range(181))
        assert all(
            (x["device"], x["seed"], x["spp"], x["denoiser"]) == ("metal", 587, 256, "none") for x in rows
        )
    with ExitStack() as ctx:
        readers = {"still": video(ctx, control), "neo": video(ctx, out / "temporal.mp4")}
        if common:
            ctrl = json.loads((out / "cycles96.json").read_text())
            assert digest(ctrl["movie"]) == ctrl["movie_sha256"]
            readers["cycles"] = video(ctx, ctrl["movie"])
        last = None
        prev = {}
        result = []
        for i in range(181):
            ref = rgb(refs / f"{i:03d}.png")
            mask = np.max(np.abs(ref - last), axis=2) > 16 if i else None
            row = {"frame": i}
            for tag, reader in readers.items():
                x = get(reader)
                err = x - ref
                row[tag + "_db"] = psnr(x, ref)
                row[tag + "_centre"] = float(np.mean(abs(err[270:810, 480:1440]), dtype=float))
                row[tag + "_moving"] = (
                    float(np.mean(abs(err[mask]), dtype=float)) if i and mask.any() else ""
                )
                row[tag + "_mse_delta"] = float(np.mean((err - prev[tag]) ** 2, dtype=float)) if i else ""
                prev[tag] = err
            row["match"] = row["neo_db"] >= max(row["still_db"], row.get("cycles_db", 0.0))
            result.append(row)
            last = ref
        for reader in readers.values():
            assert not reader.stdout.read(1) and reader.wait() == 0
    name = "stability" if common else "stability-native"
    with (out / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0].keys())
        w.writeheader()
        w.writerows(result)

    def rms(tag):
        return float(np.sqrt(np.mean([r[tag + "_mse_delta"] for r in result[1:]])))

    data = {
        "ref": str(refs),
        "matched": sum(r["match"] for r in result),
        "frames": len(result),
        "rms": {tag: rms(tag) for tag in readers},
        "psnr": {tag: float(np.mean([r[tag + "_db"] for r in result])) for tag in readers},
        "centre": {tag: float(np.mean([r[tag + "_centre"] for r in result])) for tag in readers},
        "moving": {
            tag: float(np.mean([r[tag + "_moving"] for r in result if r[tag + "_moving"] != ""]))
            for tag in readers
        },
    }
    data["rms_ratio"] = rms("neo") / rms("still")
    data["ok"] = bool(data["matched"] == 181 and data["rms_ratio"] <= 1.1)
    print(data)
    (out / (name + ".json")).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main(sys.argv[2])
