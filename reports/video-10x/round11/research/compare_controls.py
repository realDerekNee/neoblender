"""Standalone scoring of the four developer-only preflights and one-factor changes."""

from probe import here, b, r, w, WITNESS
from guard import measure
import csv
import sys
import numpy as np
from hashlib import sha256
from PIL import Image
from zipfile import ZipFile, ZIP_DEFLATED


def summarize(pack, extra):
    inputs = b.read(here / "probes.json")
    alt = b.read(here / "density.json")["cases"] if extra else {}
    output = []
    for k, x in inputs["cases"].items():
        watches = x["witness"]
        entries = {**x["variants"], **alt.get(k, {})}
        archive = here / (k + "-probes.zip")
        if pack:
            files = {
                "native": w / k / f"sentinel-{WITNESS:03}-0.rgba",
                "reference": w / k / "truth-111-0/111.png",
                "judge": w / k / "judge/111.png",
            }
            for tag, v in entries.items():
                if not v["valid"]:
                    continue
                folder = w if tag in x["variants"] else r / "density-run"
                files[tag] = folder / k / tag / "one.rgba"
            with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
                for name, file in files.items():
                    z.write(file, name + file.suffix)
        with ZipFile(archive) as z:

            def rgba(name, digest):
                raw = z.read(name + ".rgba")
                assert sha256(raw).hexdigest() == digest
                return np.frombuffer(raw, "u1").reshape(1080, 1920, 4)[:, :, :3]

            def png(name, digest):
                assert sha256(z.read(name + ".png")).hexdigest() == digest
                with z.open(name + ".png") as f:
                    return np.asarray(Image.open(f).convert("RGB"))

            truth = png("reference", x["truth_sha"])
            judge = png("judge", watches["independent_sha"])
            control = rgba("native", watches["stock_sha"])
            for tag, record in [("native", dict(valid=True, paths_per_pixel=64)), *entries.items()]:
                if not record["valid"]:
                    continue
                frame = control if tag == "native" else rgba(tag, record["hash"])
                metrics, err = measure(frame, truth)
                roi = float(err[270:810, 480:1440].mean(dtype="f8"))
                if tag == "native":
                    base = metrics
                    original = roi
                if tag in ("native", "standard"):
                    state = measure(frame, judge)[0]
                    assert (
                        abs(state["psnr"] - watches["native" if tag == "native" else "paths"]["psnr"])
                        < 1e-6
                    )
                dp = metrics["psnr"] - base["psnr"]
                ds = metrics["ssim"] - base["ssim"]
                dr = roi - original
                row = dict(
                    scene=k,
                    variant=tag,
                    psnr=metrics["psnr"],
                    ssim=metrics["ssim"],
                    mae=metrics["mae"],
                    roi=roi,
                    delta_psnr=dp,
                    delta_ssim=ds,
                    delta_roi=dr,
                    passed=int(dp >= -0.30 and ds >= -0.003 and dr <= 0),
                    fresh_paths=record["paths_per_pixel"],
                    slots=record.get("slots", ""),
                    seconds_full_window=record.get("seconds", ""),
                    signal=record.get("cap", [""])[0] if record.get("cap") else "",
                    early_decision_seconds=x["decision_s"] if tag == "standard" else "",
                    early_pass=int(not x["veto"]) if tag == "standard" else "",
                )
                output.append(row)
                print(k, tag, round(dp, 4), round(dr, 5), row["passed"], row["signal"], flush=True)
    name = "control-metrics.csv" if extra else "initial-controls.csv"
    if not pack:
        with (here / name).open() as f:
            for result, prior in zip(output, csv.DictReader(f), strict=True):
                for field, value in result.items():
                    assert str(value) == prior[field] or abs(float(value) - float(prior[field])) < 1e-6
    else:
        with (here / name).open("w", newline="") as f:
            rows = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
            rows.writeheader()
            rows.writerows(output)


if __name__ == "__main__":
    summarize("--pack" in sys.argv, "--initial" not in sys.argv)
