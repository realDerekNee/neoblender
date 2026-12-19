"""Measure F111 and time drift across previously selected development streams."""

from grade_positive import a, g, dev, p
from ship import roi, motion, highlight_pairs
from zipfile import ZipFile
from statistics import mean
from PIL import Image
from hashlib import sha256
from io import BytesIO
import numpy as np
import sys


def stage_analysis(k, verify):
    data = a.read("research/probes")["cases"][k]
    out, stock = a.read(k), a.read(k + "-64")
    assert out["route"] == "ring"

    with ZipFile(p / "research" / (k + "-probes.zip")) as z:
        raw = z.read("reference.png")
        assert sha256(raw).hexdigest() == data["truth_sha"]
        ref = np.array(Image.open(BytesIO(raw)).convert("RGB"))
    crops = []
    rows = []
    for i, pair in enumerate(zip(g.frames(p / (k + "-64.mp4")), g.frames(p / (k + ".mp4")), strict=True)):
        if i == 111:
            truth = g.assess6.luma(ref.astype("f"))
            for tag, x, receipt, pre in zip(
                ("base", "new"),
                pair,
                (stock["native"], out["proposal"]),
                (data["witness"]["stock_sha"], data["variants"]["standard"]["hash"]),
                strict=True,
            ):
                m = g.assess6.metrics(x, ref, k)[0]
                err = abs(g.assess6.luma(x.astype("f")) - truth)
                entry = receipt["groups"][5]["frames"][11]
                assert entry["frame"] == 111
                rows.append(
                    dict(
                        scene=k,
                        method=tag,
                        same_preflight_pixels=entry["sha"] == pre,
                        psnr=m["psnr"],
                        ssim=m["ssim"],
                        central=g.avg(err[g.box]),
                    )
                )
        if k == "ship":
            crops.append(tuple(g.assess6.luma(x[roi].astype("f")) for x in pair))
    assert len(rows) == 2
    g.store(f"research/{k}-decoded111.csv", rows, verify)
    print(k, "F111 diff", rows[1]["psnr"] - rows[0]["psnr"], rows[1]["central"] - rows[0]["central"])
    samples = a.q.table(p / (k + "-frames.csv"))
    diffs = []
    for lo, hi in [(0, 119), (120, 239), (0, 199), (200, 239)]:
        values = [r for r in samples if lo <= int(r["frame"]) <= hi]
        diff = dict(scene=k, start=lo, end=hi, frames=len(values) // 2)
        for key in ("psnr", "roi", "ssim"):
            x, y = [mean(float(v[key]) for v in values if v["method"] == m) for m in ("base", "new")]
            diff[key] = y - x
        diffs.append(diff)
    g.store(f"research/{k}-time.csv", diffs, verify)
    if k == "ship":
        assert len(crops) == 240
        records = motion(crops)
        assert len(records) == 238
        g.store("research/ship-highlights.csv", records, verify)
        sampled = highlight_pairs(crops, a.q.reference_reader(k, True))
        g.store("research/ship-highlight-pairs.csv", sampled, verify)
        projected = sum(t["cross"] * t["highlights"] for t in records) / sum(
            t["power"] * t["highlights"] for t in records
        )
        print(
            "ship", sum(t["same"] < min(t["prior"], t["next"]) for t in records), "of 238; lag", projected
        )
        print("pulses", *[mean(t[k] for t in records) for k in ("old_pulse", "new_pulse")])
        for tag in ["base", "new"]:
            print("highlight", tag, mean(t["tmae"] for t in sampled if t["method"] == tag))


if __name__ == "__main__":
    for k in [k for k in dev if k in sys.argv] or dev:
        stage_analysis(k, "--verify" in sys.argv)
