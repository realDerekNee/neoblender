"""R54 is quality-only. Reject the entire Neo time window after either GPU fault."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from linear_residual import inspect
from product_metal import digest, seeds, subjects


def read(file):
    return json.loads(file.read_text())


def score(d):
    assert (
        "kIOGPUCommandBufferCallbackErrorHang"
        in (d / "discarded/queued/speaker_light_233/gpu.log").read_text()
    )
    assert (
        "kIOGPUCommandBufferCallbackErrorHang"
        in (d / "core/speaker_light_233/gpu.log").read_text()
    )
    assert (
        not (d / "candidate/lease.json").exists()
        and not (d / "core/lease.json").exists()
    )
    cp = read(d / "cycles/plan.json")
    np_ = read(d / "neo-plan.json")
    assert cp["cases"] == np_["cases"] and cp["cycles"] == np_["cycles"]
    assert np_["common"]["NB_CORE_PACED"] == "1" and np_["rev"] == "71b8f62"
    assert read(d / "cycles/lease.json")["shared"] == ["product_cycles"]
    assert read(d / "discarded/completed.json") == ["product_candidate"]
    assert (d / "queued/speaker_light_365/actual.json").stat().st_mtime_ns < (
        d / "core/speaker_light_233/gpu.log"
    ).stat().st_mtime_ns
    actual = read(d / "cycles/actual.json")
    for k, v in cp["cases"].items():
        assert (v["w"], v["h"], v["spp"]) == (1280, 720, 128)
        rec = read(d / "queued" / k / "actual.json")
        assert (
            rec["seed"],
            rec["spp"],
            rec["device"],
            rec["denoiser"],
            rec["drift"],
        ) == (v["seed"], 128, "metal", "oidn-quality-metal", 0)
        assert rec["file_sha256"] == digest(d / "queued" / k / "linear.f32")
        assert actual[k]["devices"] and actual[k]["settings"] == {
            **cp["cycles"],
            "samples": 128,
            "seed": v["seed"],
        }
        log = (d / "queued" / k / "gpu.log").read_text()
        assert (
            "Metal retry" not in log
            and "Metal failure" not in log
            and log.count("backoff=true") == 4
        )
    inspect(d, "queued")
    with (d / "residual.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["scene"] for r in rows] == list(subjects)
    for r in rows:
        scene = r["scene"]
        k = scene + "_" + str(seeds[-1])
        x, y = [
            np.fromfile(file, "<f4").astype(float)
            for file in [d / "queued" / k / "linear.f32", d / "cycles" / (k + ".f32")]
        ]
        q = 100 * np.sqrt(np.mean((x - y) ** 2) / np.mean(y**2))
        ms = median(median(actual[f"{scene}_{seed}"]["ms"]) for seed in seeds)
        r.update(
            third_nrmse_pct=q, cycles_ms=ms, neo_ms="DISCARDED", timing_accepted=False
        )
        print(
            scene,
            *(
                round(float(r[k]), 4)
                for k in ["full_bias_pct", "nrmse_pct", "third_nrmse_pct", "cycles_ms"]
            ),
        )
    with (d / "quality.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve() / "round54")
